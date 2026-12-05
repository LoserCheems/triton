import pytest
import torch

from triton._internal_testing import get_current_target
from triton.experimental import gluon
import triton.experimental.gluon.language as gl


def is_hygon_gfx938():
    try:
        return get_current_target().arch.split(":")[0] == "gfx938"
    except RuntimeError:
        return False


@gluon.jit
def mmac_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    load_layout: gl.constexpr,
    store_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, load_layout))
    offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, load_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, load_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, load_layout))
    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)

    for k_start in range(0, K, BLOCK_K):
        a_offsets = offs_m[:, None] * K + k_start + offs_ak[None, :]
        b_offsets = (k_start + offs_bk[:, None]) * N + offs_n[None, :]
        a = gl.amd.cdna3.buffer_load(a_ptr, a_offsets)
        b = gl.amd.cdna3.buffer_load(b_ptr, b_offsets)
        a = gl.convert_layout(a, dot_a_layout)
        b = gl.convert_layout(b, dot_b_layout)
        acc = gl.amd.cdna3.mfma(a, b, acc)

    out = gl.convert_layout(acc, store_layout).to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
    out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, store_layout))
    gl.amd.cdna3.buffer_store(out, c_ptr, out_m[:, None] * N + out_n[None, :])


@pytest.mark.skipif(not is_hygon_gfx938(), reason="Requires Hygon gfx938")
@pytest.mark.parametrize(
    "dtype,instruction",
    [
        (torch.bfloat16, "v_mmac_f32_16x16x16_bf16"),
        (torch.float16, "v_mmac_f32_16x16x16_f16"),
    ],
)
def test_mmac_gemm(dtype, instruction):
    m = n = k = 64
    block_m = block_n = 64
    block_k = 32
    load_layout = gl.BlockedLayout([4, 4], [4, 16], [4, 1], [1, 0])
    store_layout = gl.BlockedLayout([4, 4], [4, 16], [4, 1], [1, 0])
    mmac_layout = gl.amd.AMDMFMALayout(
        version=3,
        instr_shape=[16, 16, 16],
        transposed=False,
        warps_per_cta=[4, 1],
        mmac_layout=1,
    )

    torch.manual_seed(0)
    a = torch.randn((m, k), device="cuda", dtype=dtype)
    b = torch.randn((k, n), device="cuda", dtype=dtype)
    c = torch.empty((m, n), device="cuda", dtype=dtype)

    program = mmac_gemm_kernel[(1, )](
        a,
        b,
        c,
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        load_layout,
        store_layout,
        mmac_layout,
        num_warps=4,
    )

    torch.testing.assert_close(c, torch.mm(a, b), atol=0.5, rtol=5e-2)
    assert instruction in program.asm["amdgcn"]
