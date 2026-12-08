# Copyright (c) 2026, Jingze Shi.
"""Packed LDS operands for the gfx938 128x256x16 GEMM tile."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


RHS_SHARED = gl.constexpr(gl.SharedLinearLayout([
    [32, 0], [1, 0], [2, 0], [4, 0], [8, 0], [64, 0],
    [128, 0], [16, 0], [0, 2], [64, 1], [0, 4], [0, 8],
]))
LHS_SHARED = gl.constexpr(gl.SharedLinearLayout([
    [1, 0], [2, 0], [4, 0], [8, 0],
    [0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128],
]))


@gluon.jit
def rhs_offsets(N: gl.constexpr, WARPS: gl.constexpr, tile_n):
    copy: gl.constexpr = gl.BlockedLayout([8], [64], [WARPS], [0])
    i = gl.arange(0, 4096, layout=copy)
    lane, warp = i // 8 % 64, (i // 512) % WARPS
    hw = warp * 2 + lane // 32
    k = (hw & 1) * 2 + ((hw >> 1) & 1) + (hw >> 2) * 4
    return (k * N + tile_n * 256 + (lane % 32) * 8 + i % 8).reshape([256, 16])


@gluon.jit
def lhs_offsets(K: gl.constexpr, tile_m):
    copy: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])
    i = gl.arange(0, 4096, layout=copy)
    lane, warp = i // 8 % 64, (i // 512) % 4
    m = (lane & 7) // 2 + (lane // 8) * 16 + warp * 4
    return ((tile_m * 128 + m) * K + (lane & 1) * 8 + i % 8).reshape([16, 256])


@gluon.jit
def lhs_dup_offsets(K: gl.constexpr, tile_m):
    i = gl.arange(0, 4096, layout=gl.BlockedLayout([8], [64], [8], [0]))
    lane, warp = i // 8 % 64, i // 512
    m = ((lane & 7) // 2 + (lane // 8) * 32 + warp * 4) % 128
    return ((tile_m * 128 + m) * K + (lane & 1) * 8 + i % 8).reshape([16, 256])


@gluon.jit
def fill_rhs(smem, desc, offsets, N: gl.constexpr, WARPS: gl.constexpr, start_k, STAGE: gl.constexpr = 0):
    low = smem.slice(STAGE * 3, 2, dim=0).reinterpret(desc.dtype, [256, 16], RHS_SHARED)
    gl.amd.cdna4.buffer.load_to_shared(low, desc, offsets, soffset=start_k * N)
    if WARPS == 4:
        # The 4-wave gfx938 lowering consumes just the first 8 elements
        # per thread and writes only the low 4 KiB of its 8 KiB view.
        high = smem.slice(STAGE * 3 + 1, 2, dim=0).reinterpret(desc.dtype, [256, 16], RHS_SHARED)
        gl.amd.cdna4.buffer.load_to_shared(high, desc, offsets, soffset=(start_k + 8) * N)


@gluon.jit
def fill_lhs(smem, desc, offsets, start_k, STAGE: gl.constexpr = 0):
    lhs = smem.slice(STAGE * 3 + 2, 2, dim=0).reinterpret(desc.dtype, [16, 256], LHS_SHARED)
    gl.amd.cdna4.buffer.load_to_shared(lhs, desc, offsets, soffset=start_k)


@gluon.jit
def read_rhs(smem, WARPS: gl.constexpr, OFFSET: gl.constexpr = 0):
    threads: gl.constexpr = gl.BlockedLayout([1], [64], [WARPS], [0])
    frag: gl.constexpr = gl.BlockedLayout([16], [64], [WARPS], [0])
    t = gl.arange(0, 64 * WARPS, layout=threads)
    lane, warp_n = t % 64, (t // 64) % 2
    word_base = (
        (lane % 4) * 8 + ((lane // 4) % 2) * 544 + ((lane // 8) % 2) * 256
        + (lane // 16) * 1024 + warp_n * 128
    )
    base = word_base * 2
    wrap = (warp_n == 1) & ((lane // 4) % 4 == 3)
    return gl.inline_asm(
        "HCU_DS_READ_M32X16_B16_ALT_PACKED_A "
        "$0, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, "
        f"$16, $17, $18, $19, $20 offset:{OFFSET}",
        ("=&v", "v", "v", "v", "v", "v"),
        [smem, base, base + 64, base + 128, base - wrap.to(gl.int32) * 1024],
        gl.distributed_type(gl.uint32, [64 * WARPS * 16], frag),
        is_pure=False,
    )


@gluon.jit
def lhs_lds_bases(smem):
    threads: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    t = gl.arange(0, 256, layout=threads)
    lane = t % 64
    copy_warp = lane % 16 // 4
    sub = (lane % 4) * 16 + (t // 128) * 256 + copy_warp * 8 + (lane // 16) * 4
    base = copy_warp * 512 + sub
    # For the fourth M16 fragment, wrap within the issuing copy wave's
    # 1 KiB region on crossing the physical end of the region.
    wrapped = base - (sub + 192 >= 512).to(gl.int32) * 512
    ty: gl.constexpr = gl.distributed_type(gl.uint32, [256], threads)
    addr0 = gl.inline_asm("v_add_u32 $0, $1, $2", "=&v,v,v", [smem, base * 2], ty, is_pure=False)
    addr3 = gl.inline_asm("v_add_u32 $0, $1, $2", "=&v,v,v", [smem, wrapped * 2], ty, is_pure=False)
    return addr0, addr3


@gluon.jit
def read_lhs(addr0, addr3, OFFSET: gl.constexpr = 0):
    ty: gl.constexpr = gl.distributed_type(gl.uint64, [256], gl.BlockedLayout([1], [64], [4], [0]))
    return gl.inline_asm(
        f"ds_read_b64 $0, $4 offset:{OFFSET}\n"
        f"ds_read_b64 $1, $4 offset:{OFFSET + 128}\n"
        f"ds_read_b64 $2, $4 offset:{OFFSET + 256}\n"
        f"ds_read_b64 $3, $5 offset:{OFFSET + 384}",
        "=&v,=&v,=&v,=&v,v,v", [addr0, addr3], (ty, ty, ty, ty), is_pure=False,
    )


@gluon.jit
def lhs_dup_base(smem):
    threads: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
    t = gl.arange(0, 512, layout=threads)
    lane, warp_m = t % 64, t // 128
    copy_warp = lane % 16 // 4
    sub = ((lane % 4) * 16 + copy_warp * 8 + (lane // 16) * 4
           + (warp_m // 2) * 128 + (warp_m % 2) * 64)
    base = copy_warp * 512 + sub % 512
    ty: gl.constexpr = gl.distributed_type(gl.uint32, [512], threads)
    return gl.inline_asm("v_add_u32 $0, $1, $2", "=&v,v,v", [smem, base * 2], ty, is_pure=False)


@gluon.jit
def read_lhs_dup(addr, OFFSET: gl.constexpr = 0):
    ty: gl.constexpr = gl.distributed_type(gl.uint64, [512], gl.BlockedLayout([1], [64], [8], [0]))
    return gl.inline_asm(
        f"ds_read_b64 $0, $2 offset:{OFFSET}\n"
        f"ds_read_b64 $1, $2 offset:{OFFSET + 4096}",
        "=&v,=&v,v", [addr], (ty, ty), is_pure=False,
    )
