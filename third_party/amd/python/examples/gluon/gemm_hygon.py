# Copyright (c) 2026, Jingze Shi.
"""Correctness and performance harness for gfx938 Gluon GEMM.

This intentionally starts with a register-staged kernel.  It provides a clean
baseline for separating MMAC, global-memory, register-pressure, and lowering
effects before introducing an LDS pipeline.
"""

import argparse
import json
import os
import re
import subprocess
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import triton
import triton.language as tl

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@dataclass(frozen=True)
class GemmConfig:
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    warps_n: int

    @property
    def name(self):
        return (
            f"m{self.block_m}n{self.block_n}k{self.block_k}"
            f"w{self.num_warps}x{self.num_warps // self.warps_n}y{self.warps_n}"
        )


PACKED_WIDE_CONFIG = GemmConfig(256, 256, 16, 8, 2)
PACKED_NARROW_CONFIG = GemmConfig(128, 256, 16, 8, 4)


CONFIGS = (
    GemmConfig(64, 64, 32, 4, 1),
    GemmConfig(64, 128, 32, 4, 1),
    GemmConfig(64, 128, 32, 4, 2),
    GemmConfig(128, 64, 32, 4, 1),
    GemmConfig(128, 64, 32, 4, 2),
    GemmConfig(128, 128, 32, 4, 1),
    GemmConfig(128, 128, 32, 4, 2),
    GemmConfig(128, 128, 32, 4, 4),
    GemmConfig(128, 128, 32, 8, 2),
    GemmConfig(128, 128, 32, 8, 4),
    GemmConfig(128, 128, 16, 4, 2),
    GemmConfig(128, 128, 16, 8, 4),
    GemmConfig(256, 128, 16, 4, 2),
    GemmConfig(256, 128, 16, 8, 2),
    GemmConfig(128, 256, 16, 4, 2),
    PACKED_NARROW_CONFIG,
    GemmConfig(64, 128, 64, 4, 1),
    GemmConfig(64, 128, 64, 4, 2),
    GemmConfig(128, 64, 64, 4, 1),
    GemmConfig(128, 64, 64, 4, 2),
    GemmConfig(128, 128, 64, 4, 1),
    GemmConfig(128, 128, 64, 4, 2),
    GemmConfig(128, 128, 64, 4, 4),
    GemmConfig(128, 128, 64, 8, 2),
    GemmConfig(128, 128, 64, 8, 4),
    GemmConfig(128, 64, 128, 4, 1),
    GemmConfig(128, 64, 128, 4, 2),
    GemmConfig(128, 128, 128, 4, 2),
    GemmConfig(256, 64, 64, 8, 1),
    GemmConfig(64, 256, 64, 8, 4),
    GemmConfig(256, 64, 128, 8, 1),
    PACKED_WIDE_CONFIG,
    GemmConfig(256, 256, 16, 8, 4),
    GemmConfig(256, 256, 32, 8, 2),
    GemmConfig(256, 256, 32, 8, 4),
)

_PACK_BF16_PAIR_CONSTRAINTS = gl.constexpr(",".join(
    ["=v"] * 64 + [str(index) for index in range(64)] + ["v"] * 64
))

@gluon.jit
def buffer_load_packed_16bit_to_shared(packed_smem, src_ptr, packed_offsets):
    """Issue a gfx938 direct-to-LDS copy in packed 32-bit units."""
    src_ptr32 = src_ptr.to(gl.pointer_type(gl.float32))
    gl.amd.cdna4.async_copy.buffer_load_to_shared(packed_smem, src_ptr32, packed_offsets)


@gluon.jit
def reinterpret_packed_16bit_shared(packed_smem, dtype: gl.constexpr, shape: gl.constexpr,
                                    layout: gl.constexpr):
    """Return a zero-copy 16-bit view of a packed 32-bit LDS tile."""
    return packed_smem.reinterpret(dtype, shape, layout)


@gluon.constexpr_function
def _packed_ab_mmac_tile_marker(outputs, inputs):
    rep_m = len(inputs[0]) // 2
    rep_n = 4
    packed_b = tuple(group[0] for group in inputs[1:5])
    operands = outputs[0] + inputs[0] + packed_b + inputs[5]
    return f"HCU_PACKED_AB_MMAC_TILE_M{rep_m}_N{rep_n} " + ", ".join(operands)


@gluon.constexpr_function
def _packed_ab3_mmac_tile_marker(outputs, inputs):
    packed_b = tuple(group[0] for group in inputs[1:5])
    operands = outputs[0] + inputs[0] + packed_b + inputs[5]
    return "HCU_PACKED_AB3_MMAC_TILE_M8_N4 " + ", ".join(operands)


@gluon.constexpr_function
def _packed_ab3a_mmac_tile_marker(outputs, inputs):
    packed_b = tuple(group[0] for group in inputs[1:5])
    operands = outputs[0] + inputs[0] + packed_b + inputs[5]
    return "HCU_PACKED_AB3A_MMAC_TILE_M8_N4 " + ", ".join(operands)


@gluon.constexpr_function
def _packed_a_mmac_tile_marker(outputs, inputs):
    rep_m = len(inputs[0]) // 2
    rep_n = len(inputs[1]) // 4
    operands = outputs[0] + inputs[0] + inputs[1] + inputs[2]
    return f"HCU_PACKED_A_MMAC_TILE_M{rep_m}_N{rep_n} " + ", ".join(operands)


@gluon.constexpr_function
def _ds_read_b64x4_wait0(outputs, inputs):
    address, = inputs
    lines = [
        f"ds_read_b64 {out[0]}, {address[0]} offset:{index * 2048}"
        for index, out in enumerate(outputs)
    ]
    lines.append("s_waitcnt lgkmcnt(0)")
    return "\n".join(lines)


@gluon.constexpr_function
def _ds_read_b64x4(outputs, inputs):
    address, = inputs
    return "\n".join(
        f"ds_read_b64 {out[0]}, {address[0]} offset:{index * 2048}"
        for index, out in enumerate(outputs)
    )


@gluon.constexpr_function
def _ds_read_b64x4_two_base_wait0(outputs, inputs):
    address0, address1 = inputs
    return "\n".join([
        f"ds_read_b64 {outputs[3][0]}, {address1[0]} offset:4096",
        f"ds_read_b64 {outputs[2][0]}, {address1[0]}",
        f"ds_read_b64 {outputs[1][0]}, {address0[0]} offset:4096",
        f"ds_read_b64 {outputs[0][0]}, {address0[0]}",
        "s_waitcnt lgkmcnt(0)",
    ])


@gluon.constexpr_function
def _ds_read_b64x4_two_base(outputs, inputs):
    address0, address1 = inputs
    return "\n".join([
        f"ds_read_b64 {outputs[3][0]}, {address1[0]} offset:4096",
        f"ds_read_b64 {outputs[2][0]}, {address1[0]}",
        f"ds_read_b64 {outputs[1][0]}, {address0[0]} offset:4096",
        f"ds_read_b64 {outputs[0][0]}, {address0[0]}",
    ])


@gluon.constexpr_function
def _unpack_packed_b_marker(outputs, inputs):
    packed = tuple(group[0] for group in inputs)
    return "HCU_UNPACK_PACKED_B " + ", ".join(outputs[0] + packed)


@gluon.constexpr_function
def _accumulator_wait_marker(outputs, inputs):
    return "s_nop 8"


@gluon.constexpr_function
def _accumulator_schedule_marker(outputs, inputs):
    return "s_nop 0"


@gluon.constexpr_function
def _reverse_four_register_groups(outputs, inputs):
    out = outputs[0]
    src = inputs[0]
    group_size = len(out) // 4
    return "\n".join(
        f"v_mov_b32 {out[index]}, "
        f"{src[(3 - index // group_size) * group_size + index % group_size]}"
        for index in range(len(out))
    )


@gluon.constexpr_function
def _materialize_packed_b_marker(outputs, inputs):
    return "; packed carry"


@gluon.constexpr_function
def _materialize_packed_b64_marker(outputs, inputs):
    return "; packed b64 carry"


@gluon.constexpr_function
def _zero_packed_accumulator_marker(outputs, inputs):
    return "\n".join(f"v_mov_b32 {out}, 0" for out in outputs[0])


@gluon.constexpr_function
def _pack_bf16_pairs_marker(outputs, inputs):
    return "\n".join(
        f"v_cvt_pk_bf16_f32 {out}, {lo}, {hi}"
        for out, lo, hi in zip(outputs[0], inputs[0], inputs[1])
    )


@gluon.jit
def wait_for_packed_accumulator(acc):
    """Keep the packed-MMAC result live through an explicit completion delay."""
    gl.inline_asm(
        _accumulator_wait_marker,
        ("v",),
        [acc],
        is_pure=False,
    )


@gluon.jit
def anchor_packed_accumulator(acc):
    """Keep a complete MMAC group ahead of following synchronization."""
    gl.inline_asm(
        _accumulator_schedule_marker,
        ("v",),
        [acc],
        is_pure=False,
    )


@gluon.jit
def set_mmac_priority(HIGH: gl.constexpr):
    """Match the vendor wave-priority window around a complete MMAC tile."""
    gl.inline_asm("s_setprio 1" if HIGH else "s_setprio 0", (), [], is_pure=False)


@gluon.jit
def reverse_four_packed_register_groups(packed):
    """Compensate the current gfx938 loop-carried fragment group order."""
    result_type: gl.constexpr = packed.type
    return gl.inline_asm(
        _reverse_four_register_groups,
        ("=&v", "v"),
        [packed],
        result_type,
        is_pure=False,
    )


@gluon.jit
def materialize_packed_registers(packed):
    """Materialize a packed fragment before an aggregate loop backedge."""
    result_type: gl.constexpr = packed.type
    return gl.inline_asm(
        _materialize_packed_b_marker,
        "=v,=v,=v,=v,=v,=v,=v,=v,=v,=v,=v,=v,=v,=v,=v,=v,"
        "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15",
        [packed],
        result_type,
        is_pure=False,
    )


@gluon.jit
def materialize_packed_b64(packed):
    """Materialize one packed uint64 operand before a loop backedge."""
    result_type: gl.constexpr = packed.type
    return gl.inline_asm(
        _materialize_packed_b64_marker,
        "=v,0",
        [packed],
        result_type,
        is_pure=False,
    )


@gluon.jit
def zero_packed_accumulator(shape: gl.constexpr, layout: gl.constexpr):
    """Materialize zero in every physical gfx938 MMAC accumulator VGPR."""
    result_type: gl.constexpr = gl.distributed_type(gl.float32, shape, layout)
    return gl.inline_asm(
        _zero_packed_accumulator_marker,
        ("=&v",),
        [],
        result_type,
        is_pure=False,
    )


@gluon.jit
def wait_for_lds_reads():
    gl.inline_asm("s_waitcnt lgkmcnt(0)", (), [], is_pure=False)


@gluon.jit
def vendor_pipeline_barrier(
    SPLIT_WAVE_JOIN: gl.constexpr, FOLD_DTL_OFFSETS: gl.constexpr, COMPACT_WAVE: gl.constexpr,
):
    """Match the partial wait and barrier sequence of vendor gfx938 GEMM."""
    marker: gl.constexpr = "; hcu.split_wave_join\n" if SPLIT_WAVE_JOIN else ""
    fold: gl.constexpr = "; hcu.fold_dtl_offsets\n" if FOLD_DTL_OFFSETS else ""
    compact: gl.constexpr = "; hcu.compact_wave\n" if COMPACT_WAVE else ""
    gl.inline_asm(compact + fold + marker + "s_waitcnt lgkmcnt(8)\ns_waitcnt vmcnt(4)\ns_barrier", (), [], is_pure=False)


@gluon.jit
def two_stage_pipeline_barrier():
    gl.inline_asm("s_waitcnt vmcnt(0) lgkmcnt(0)\ns_barrier", (), [], is_pure=False)


@gluon.jit
def load_matrix_a_packed_256x16_w8n4(
    smem, WARP_INTERLEAVED: gl.constexpr = False, LDS_OFFSET: gl.constexpr = 0,
):
    """Load a gfx938 256x16 A tile as sixteen packed VGPRs per thread."""
    thread_layout: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
    packed_layout: gl.constexpr = gl.BlockedLayout([16], [64], [8], [0])
    thread = gl.arange(0, 512, layout=thread_layout)
    lane = thread % 64
    warp = thread // 64
    warp_m = warp % 2 if WARP_INTERLEAVED else warp // 4
    address_units = (
        (lane % 4) * 8
        + ((lane // 4) % 2) * 544
        + ((lane // 8) % 2) * 256
        + (lane // 16) * 1024
        + warp_m * 128
    )
    address0 = address_units * 2
    wrap = (warp_m == 1) & (((lane // 4) % 4) == 3)
    address3 = (address_units - wrap.to(gl.int32) * 512) * 2
    address1 = address0 + 64
    address2 = address0 + 128
    result_type: gl.constexpr = gl.distributed_type(gl.uint32, [8192], packed_layout)
    return gl.inline_asm(
        "HCU_DS_READ_M32X16_B16_ALT_PACKED_A "
        "$0, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, "
        f"$16, $17, $18, $19, $20 offset:{LDS_OFFSET}",
        ("=&v", "v", "v", "v", "v", "v"),
        [smem, address0, address1, address2, address3],
        result_type,
        is_pure=False,
    )


@gluon.jit
def load_matrix_b_packed_16x256_w8n4(smem):
    """Load a gfx938 16x256 B tile as four packed MMAC operands per thread."""
    thread_layout: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
    packed_layout: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
    thread = gl.arange(0, 512, layout=thread_layout)
    lane = thread % 64
    warp_n = (thread // 64) % 4
    byte_offset = (warp_n * 16 + lane % 16) * 32 + (lane // 16) * 8
    address_type: gl.constexpr = gl.distributed_type(gl.uint32, [512], thread_layout)
    address = gl.inline_asm(
        "v_add_u32 $0, $1, $2",
        ("=&v", "v", "v"),
        [smem, byte_offset],
        address_type,
        is_pure=False,
    )
    packed_type: gl.constexpr = gl.distributed_type(gl.uint64, [512], packed_layout)
    return gl.inline_asm(
        _ds_read_b64x4_wait0,
        ("=&v", "=&v", "=&v", "=&v", "v"),
        [address],
        (packed_type, packed_type, packed_type, packed_type),
        is_pure=False,
    )


@gluon.jit
def load_matrix_b_packed_16x256_w8n4_nowait(smem):
    """Issue four packed B LDS reads without waiting for their completion."""
    thread_layout: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
    packed_layout: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
    thread = gl.arange(0, 512, layout=thread_layout)
    lane = thread % 64
    warp_n = (thread // 64) % 4
    byte_offset = (warp_n * 16 + lane % 16) * 32 + (lane // 16) * 8
    address_type: gl.constexpr = gl.distributed_type(gl.uint32, [512], thread_layout)
    address = gl.inline_asm(
        "v_add_u32 $0, $1, $2",
        ("=&v", "v", "v"),
        [smem, byte_offset],
        address_type,
        is_pure=False,
    )
    packed_type: gl.constexpr = gl.distributed_type(gl.uint64, [512], packed_layout)
    return gl.inline_asm(
        _ds_read_b64x4,
        ("=&v", "=&v", "=&v", "=&v", "v"),
        [address],
        (packed_type, packed_type, packed_type, packed_type),
        is_pure=False,
    )


@gluon.jit
def matrix_b_linear_lds_bases(smem, WARP_INTERLEAVED: gl.constexpr):
    """Compute the two per-lane base addresses of a packed B fragment."""
    thread_layout: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
    thread = gl.arange(0, 512, layout=thread_layout)
    lane = thread % 64
    warp = thread // 64
    warp_n = warp // 2 if WARP_INTERLEAVED else warp % 4
    lane_group = (lane % 16) // 4
    address0_units = (
        (lane % 4) * 16
        + lane_group * 8
        + lane_group * 512
        + (lane // 16) * 4
        + warp_n * 128
    )
    address1_units = address0_units + 64
    wrap_threshold = lane_group * 512 + 512
    address1_units -= (address1_units >= wrap_threshold).to(gl.int32) * 512
    address_type: gl.constexpr = gl.distributed_type(gl.uint32, [512], thread_layout)
    address0 = gl.inline_asm(
        "v_add_u32 $0, $1, $2",
        ("=&v", "v", "v"),
        [smem, address0_units * 2],
        address_type,
        is_pure=False,
    )
    address1 = gl.inline_asm(
        "v_add_u32 $0, $1, $2",
        ("=&v", "v", "v"),
        [smem, address1_units * 2],
        address_type,
        is_pure=False,
    )
    return address0, address1


@gluon.jit
def load_matrix_b_linear_transposed_16x256_w8n4(
    smem,
    WAIT: gl.constexpr = True,
    WARP_INTERLEAVED: gl.constexpr = False,
):
    """Load packed B from a linear column-major 16x256 gfx938 LDS tile."""
    address0, address1 = matrix_b_linear_lds_bases(smem, WARP_INTERLEAVED)
    packed_layout: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
    packed_type: gl.constexpr = gl.distributed_type(gl.uint64, [512], packed_layout)
    return gl.inline_asm(
        _ds_read_b64x4_two_base_wait0 if WAIT else _ds_read_b64x4_two_base,
        ("=&v", "=&v", "=&v", "=&v", "v", "v"),
        [address0, address1],
        (packed_type, packed_type, packed_type, packed_type),
        is_pure=False,
    )


@gluon.jit
def load_matrix_b_linear_stage(address0, address1, LDS_OFFSET: gl.constexpr):
    """Read a packed B tile using fixed lane bases and an immediate stage offset."""
    packed_layout: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
    packed_type: gl.constexpr = gl.distributed_type(gl.uint64, [512], packed_layout)
    return gl.inline_asm(
        f"ds_read_b64 $3, $5 offset:{LDS_OFFSET + 4096}\n"
        f"ds_read_b64 $2, $5 offset:{LDS_OFFSET}\n"
        f"ds_read_b64 $1, $4 offset:{LDS_OFFSET + 4096}\n"
        f"ds_read_b64 $0, $4 offset:{LDS_OFFSET}",
        ("=&v", "=&v", "=&v", "=&v", "v", "v"),
        [address0, address1],
        (packed_type, packed_type, packed_type, packed_type),
        is_pure=False,
    )


@gluon.jit
def unpack_matrix_b_packed_16x256_w8n4(packed, dot_b_layout: gl.constexpr):
    """Expose four packed B operands as a regular MMAC DotOperand."""
    result_type: gl.constexpr = gl.distributed_type(gl.bfloat16, [16, 256], dot_b_layout)
    return gl.inline_asm(
        _unpack_packed_b_marker,
        ("=&v", "v", "v", "v", "v"),
        [packed[0], packed[1], packed[2], packed[3]],
        result_type,
        is_pure=False,
    )


@gluon.jit
def packed_mmac_tile_packed_ab(packed_a, packed_b0, packed_b1, packed_b2, packed_b3,
                               acc, REP_N: gl.constexpr,
                               NUM_WARPS: gl.constexpr, TRIPLE_BANK: gl.constexpr = False,
                               TRIPLE_A_ONLY: gl.constexpr = False):
    """Consume native packed A and B fragments through gfx938 MMAC."""
    return gl.inline_asm(
        _packed_ab3a_mmac_tile_marker if TRIPLE_A_ONLY else (
            _packed_ab3_mmac_tile_marker if TRIPLE_BANK else _packed_ab_mmac_tile_marker
        ),
        ("=&v", "v", "v", "v", "v", "v", "v"),
        [packed_a, packed_b0, packed_b1, packed_b2, packed_b3, acc],
        acc.type,
        is_pure=False,
    )


@gluon.jit
def packed_mmac_tile_packed_a(packed_a, b, acc, REP_N: gl.constexpr,
                              NUM_WARPS: gl.constexpr):
    """Consume a native packed A fragment and a regular B DotOperand."""
    return gl.inline_asm(
        _packed_a_mmac_tile_marker,
        ("=&v", "v", "v", "v"),
        [packed_a, b, acc],
        acc.type,
        is_pure=False,
    )


@gluon.jit
def gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    USE_AGPR: gl.constexpr,
    load_layout: gl.constexpr,
    store_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, load_layout))
    offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, load_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, load_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, load_layout))
    m_idx = pid_m * BLOCK_M + offs_m
    n_idx = pid_n * BLOCK_N + offs_n

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for k_start in range(0, K, BLOCK_K):
        a_offsets = m_idx[:, None] * K + k_start + offs_ak[None, :]
        b_offsets = (k_start + offs_bk[:, None]) * N + n_idx[None, :]
        a = gl.amd.cdna3.buffer_load(a_ptr, a_offsets)
        b = gl.amd.cdna3.buffer_load(b_ptr, b_offsets)
        a = gl.convert_layout(a, dot_a_layout)
        b = gl.convert_layout(b, dot_b_layout)
        if USE_AGPR:
            acc = gl.amd.cdna3.mfma(a, b, acc, cd_regclass="a")
        else:
            acc = gl.amd.cdna3.mfma(a, b, acc)

    out = gl.convert_layout(acc, store_layout).to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
    out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, store_layout))
    out_offsets = (pid_m * BLOCK_M + out_m[:, None]) * N + pid_n * BLOCK_N + out_n[None, :]
    gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)


@gluon.jit
def _store_acc_quadrant(acc, smem, c_ptr, pid_m, pid_n, N: gl.constexpr, BLOCK_M: gl.constexpr,
                        BLOCK_N: gl.constexpr, QUAD_M: gl.constexpr, QUAD_N: gl.constexpr,
                        store_layout: gl.constexpr):
    half_m: gl.constexpr = BLOCK_M // 2
    half_n: gl.constexpr = BLOCK_N // 2
    smem.store(acc.to(c_ptr.dtype.element_ty))
    gl.barrier()
    out = smem.load(store_layout)
    out_m = gl.arange(0, half_m, layout=gl.SliceLayout(1, store_layout))
    out_n = gl.arange(0, half_n, layout=gl.SliceLayout(0, store_layout))
    out_offsets = (
        (pid_m * BLOCK_M + QUAD_M * half_m + out_m[:, None]) * N
        + pid_n * BLOCK_N
        + QUAD_N * half_n
        + out_n[None, :]
    )
    gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)
    gl.barrier()


@gluon.jit
def _store_acc_quadrant_direct(
    acc,
    c_ptr,
    pid_m,
    pid_n,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    QUAD_M: gl.constexpr,
    QUAD_N: gl.constexpr,
):
    """Store one native gfx938 accumulator quadrant without a full-tile temporary."""
    half_m: gl.constexpr = BLOCK_M // 2
    half_n: gl.constexpr = BLOCK_N // 2
    layout: gl.constexpr = acc.type.layout
    out = acc.to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, half_m, layout=gl.SliceLayout(1, layout))
    out_n = gl.arange(0, half_n, layout=gl.SliceLayout(0, layout))
    out_offsets = (
        (pid_m * BLOCK_M + QUAD_M * half_m + out_m[:, None]) * N
        + pid_n * BLOCK_N
        + QUAD_N * half_n
        + out_n[None, :]
    )
    gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)


@gluon.jit
def _store_acc_n_parity(
    acc,
    c_ptr,
    pid_m,
    pid_n,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    PARITY: gl.constexpr,
):
    """Store one N-parity half of the native gfx938 accumulator fragment."""
    layout: gl.constexpr = acc.type.layout
    out = acc.to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, layout))
    out_n = gl.arange(0, BLOCK_N // 2, layout=gl.SliceLayout(0, layout))
    out_offsets = (
        (pid_m * BLOCK_M + out_m[:, None]) * N
        + pid_n * BLOCK_N
        + out_n[None, :] * 2
        + PARITY
    )
    gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)


@gluon.jit
def _store_acc_n_pairs(
    acc_even,
    acc_odd,
    c_ptr,
    pid_m,
    pid_n,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    """Pack adjacent BF16 columns and store one aligned dword per pair."""
    layout: gl.constexpr = acc_even.type.layout
    packed_type: gl.constexpr = gl.distributed_type(
        gl.uint32, [BLOCK_M, BLOCK_N // 2], layout
    )
    packed = gl.inline_asm(
        _pack_bf16_pairs_marker,
        _PACK_BF16_PAIR_CONSTRAINTS,
        [acc_even, acc_odd],
        packed_type,
        is_pure=False,
    )
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, layout))
    out_n = gl.arange(0, BLOCK_N // 2, layout=gl.SliceLayout(0, layout))
    out_offsets = (
        (pid_m * BLOCK_M + out_m[:, None]) * (N // 2)
        + pid_n * (BLOCK_N // 2)
        + out_n[None, :]
    )
    c_ptr32 = c_ptr.to(gl.pointer_type(gl.uint32))
    gl.amd.cdna3.buffer_store(packed, c_ptr32, out_offsets)


@gluon.jit
def gemm_direct_store_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    USE_GENERIC_LOAD: gl.constexpr,
    USE_QUADRANT_EPILOGUE: gl.constexpr,
    load_layout: gl.constexpr,
    store_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """Store from the MMAC layout without an output LDS round trip."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, load_layout))
    offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, load_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, load_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, load_layout))
    m_idx = pid_m * BLOCK_M + offs_m
    n_idx = pid_n * BLOCK_N + offs_n

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for k_start in range(0, K, BLOCK_K):
        a_offsets = m_idx[:, None] * K + k_start + offs_ak[None, :]
        b_offsets = (k_start + offs_bk[:, None]) * N + n_idx[None, :]
        if USE_GENERIC_LOAD:
            a = gl.load(a_ptr + a_offsets)
            b = gl.load(b_ptr + b_offsets)
        else:
            a = gl.amd.cdna3.buffer_load(a_ptr, a_offsets)
            b = gl.amd.cdna3.buffer_load(b_ptr, b_offsets)
        a = gl.convert_layout(a, dot_a_layout)
        b = gl.convert_layout(b, dot_b_layout)
        acc = gl.amd.cdna3.mfma(a, b, acc)

    if USE_QUADRANT_EPILOGUE:
        half_m: gl.constexpr = BLOCK_M // 2
        half_n: gl.constexpr = BLOCK_N // 2
        shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        smem = gl.allocate_shared_memory(c_ptr.dtype.element_ty, [half_m, half_n], shared_layout)
        acc_4d = acc.reshape([2, half_m, 2, half_n]).permute([1, 3, 0, 2])
        acc_n0, acc_n1 = acc_4d.split()
        acc_00, acc_10 = acc_n0.split()
        acc_01, acc_11 = acc_n1.split()
        _store_acc_quadrant(acc_00, smem, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 0, 0, store_layout)
        _store_acc_quadrant(acc_01, smem, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 0, 1, store_layout)
        _store_acc_quadrant(acc_10, smem, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 1, 0, store_layout)
        _store_acc_quadrant(acc_11, smem, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 1, 1, store_layout)
    else:
        out = acc.to(c_ptr.dtype.element_ty)
        out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, mmac_layout))
        out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, mmac_layout))
        out_offsets = (pid_m * BLOCK_M + out_m[:, None]) * N + pid_n * BLOCK_N + out_n[None, :]
        gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)


@gluon.jit
def gemm_generic_load_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    load_layout: gl.constexpr,
    store_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """Use generic loads so the standard AMD loop pipeliner can see them."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, load_layout))
    offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, load_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, load_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, load_layout))
    m_idx = pid_m * BLOCK_M + offs_m
    n_idx = pid_n * BLOCK_N + offs_n

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for k_start in range(0, K, BLOCK_K):
        a_ptrs = a_ptr + m_idx[:, None] * K + k_start + offs_ak[None, :]
        b_ptrs = b_ptr + (k_start + offs_bk[:, None]) * N + n_idx[None, :]
        a = gl.load(a_ptrs)
        b = gl.load(b_ptrs)
        a = gl.convert_layout(a, dot_a_layout)
        b = gl.convert_layout(b, dot_b_layout)
        acc = gl.amd.cdna3.mfma(a, b, acc)

    out = gl.convert_layout(acc, store_layout).to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
    out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, store_layout))
    out_ptrs = c_ptr + (pid_m * BLOCK_M + out_m[:, None]) * N + pid_n * BLOCK_N + out_n[None, :]
    gl.store(out_ptrs, out)


@gluon.jit
def gemm_runtime_k_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    load_layout: gl.constexpr,
    store_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """Keep the K loop dynamic so LLVM can interleave successive tiles."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, load_layout))
    offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, load_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, load_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, load_layout))
    m_idx = pid_m * BLOCK_M + offs_m
    n_idx = pid_n * BLOCK_N + offs_n

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for k_start in range(0, K, BLOCK_K):
        a_offsets = m_idx[:, None] * K + k_start + offs_ak[None, :]
        b_offsets = (k_start + offs_bk[:, None]) * N + n_idx[None, :]
        a = gl.amd.cdna3.buffer_load(a_ptr, a_offsets)
        b = gl.amd.cdna3.buffer_load(b_ptr, b_offsets)
        a = gl.convert_layout(a, dot_a_layout)
        b = gl.convert_layout(b, dot_b_layout)
        acc = gl.amd.cdna3.mfma(a, b, acc)

    out = gl.convert_layout(acc, store_layout).to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
    out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, store_layout))
    out_offsets = (pid_m * BLOCK_M + out_m[:, None]) * N + pid_n * BLOCK_N + out_n[None, :]
    gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)


@gluon.jit
def gemm_warp_pipeline_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    UNROLL: gl.constexpr,
    load_layout: gl.constexpr,
    store_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """Annotate the register/LDS preparation and MMAC as separate stages."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, load_layout))
    offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, load_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, load_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, load_layout))
    m_idx = pid_m * BLOCK_M + offs_m
    n_idx = pid_n * BLOCK_N + offs_n

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for k_start in tl.range(0, K, BLOCK_K, loop_unroll_factor=UNROLL):
        with gl.amd.warp_pipeline_stage("load", priority=1):
            a_offsets = m_idx[:, None] * K + k_start + offs_ak[None, :]
            b_offsets = (k_start + offs_bk[:, None]) * N + n_idx[None, :]
            a = gl.amd.cdna3.buffer_load(a_ptr, a_offsets)
            b = gl.amd.cdna3.buffer_load(b_ptr, b_offsets)
            a = gl.convert_layout(a, dot_a_layout)
            b = gl.convert_layout(b, dot_b_layout)
        with gl.amd.warp_pipeline_stage("compute", priority=0):
            acc = gl.amd.cdna3.mfma(a, b, acc)

    out = gl.convert_layout(acc, store_layout).to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
    out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, store_layout))
    out_offsets = (pid_m * BLOCK_M + out_m[:, None]) * N + pid_n * BLOCK_N + out_n[None, :]
    gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)


@gluon.jit
def gemm_register_prefetch_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    load_layout: gl.constexpr,
    store_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """One-stage register prefetch with a peeled final K tile."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, load_layout))
    offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, load_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, load_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, load_layout))
    m_idx = pid_m * BLOCK_M + offs_m
    n_idx = pid_n * BLOCK_N + offs_n

    a_offsets = m_idx[:, None] * K + offs_ak[None, :]
    b_offsets = offs_bk[:, None] * N + n_idx[None, :]
    a = gl.amd.cdna3.buffer_load(a_ptr, a_offsets)
    b = gl.amd.cdna3.buffer_load(b_ptr, b_offsets)
    a = gl.convert_layout(a, dot_a_layout)
    b = gl.convert_layout(b, dot_b_layout)

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for k_start in range(0, K - BLOCK_K, BLOCK_K):
        acc = gl.amd.cdna3.mfma(a, b, acc)
        next_k = k_start + BLOCK_K
        a_offsets = m_idx[:, None] * K + next_k + offs_ak[None, :]
        b_offsets = (next_k + offs_bk[:, None]) * N + n_idx[None, :]
        a = gl.amd.cdna3.buffer_load(a_ptr, a_offsets)
        b = gl.amd.cdna3.buffer_load(b_ptr, b_offsets)
        a = gl.convert_layout(a, dot_a_layout)
        b = gl.convert_layout(b, dot_b_layout)
    acc = gl.amd.cdna3.mfma(a, b, acc)

    out = gl.convert_layout(acc, store_layout).to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
    out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, store_layout))
    out_offsets = (pid_m * BLOCK_M + out_m[:, None]) * N + pid_n * BLOCK_N + out_n[None, :]
    gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)


@gluon.jit
def gemm_direct_dot_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    store_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """Load global operands directly in their MMAC register layouts."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, dot_a_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, dot_a_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, dot_b_layout))
    offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, dot_b_layout))
    m_idx = pid_m * BLOCK_M + offs_m
    n_idx = pid_n * BLOCK_N + offs_n

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for k_start in range(0, K, BLOCK_K):
        a_offsets = m_idx[:, None] * K + k_start + offs_ak[None, :]
        b_offsets = (k_start + offs_bk[:, None]) * N + n_idx[None, :]
        a = gl.amd.cdna3.buffer_load(a_ptr, a_offsets)
        b = gl.amd.cdna3.buffer_load(b_ptr, b_offsets)
        acc = gl.amd.cdna3.mfma(a, b, acc)

    out = gl.convert_layout(acc, store_layout).to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
    out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, store_layout))
    out_offsets = (pid_m * BLOCK_M + out_m[:, None]) * N + pid_n * BLOCK_N + out_n[None, :]
    gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)


@gluon.jit
def gemm_lds_pipeline_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    copy_layout: gl.constexpr,
    store_layout: gl.constexpr,
    packed_shared_layout: gl.constexpr,
    mma_shared_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """Double-buffered global-to-LDS pipeline for gfx938 MMAC."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    a_linear = gl.arange(0, BLOCK_M * BLOCK_K // 2, layout=copy_layout)
    b_linear = gl.arange(0, BLOCK_K * BLOCK_N // 2, layout=copy_layout)
    a_row = a_linear // (BLOCK_K // 2)
    a_col2 = a_linear % (BLOCK_K // 2)
    b_row = b_linear // (BLOCK_N // 2)
    b_col2 = b_linear % (BLOCK_N // 2)
    a_offsets = (pid_m * BLOCK_M + a_row) * (K // 2) + a_col2
    b_offsets = b_row * (N // 2) + pid_n * (BLOCK_N // 2) + b_col2
    a_step = BLOCK_K // 2
    b_step = BLOCK_K * (N // 2)

    s_a0_32 = gl.allocate_shared_memory(
        gl.float32, [BLOCK_M * BLOCK_K // 2], packed_shared_layout
    )
    s_a1_32 = gl.allocate_shared_memory(
        gl.float32, [BLOCK_M * BLOCK_K // 2], packed_shared_layout
    )
    s_b0_32 = gl.allocate_shared_memory(
        gl.float32, [BLOCK_K * BLOCK_N // 2], packed_shared_layout
    )
    s_b1_32 = gl.allocate_shared_memory(
        gl.float32, [BLOCK_K * BLOCK_N // 2], packed_shared_layout
    )
    s_a0 = reinterpret_packed_16bit_shared(
        s_a0_32, a_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K], mma_shared_layout
    )
    s_a1 = reinterpret_packed_16bit_shared(
        s_a1_32, a_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K], mma_shared_layout
    )
    s_b0 = reinterpret_packed_16bit_shared(
        s_b0_32, b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N], mma_shared_layout
    )
    s_b1 = reinterpret_packed_16bit_shared(
        s_b1_32, b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N], mma_shared_layout
    )

    # Prologue: keep two global-to-LDS groups in flight.
    buffer_load_packed_16bit_to_shared(s_a0_32, a_ptr, a_offsets)
    buffer_load_packed_16bit_to_shared(s_b0_32, b_ptr, b_offsets)
    gl.amd.cdna4.async_copy.commit_group()
    buffer_load_packed_16bit_to_shared(s_a1_32, a_ptr, a_offsets + a_step)
    buffer_load_packed_16bit_to_shared(s_b1_32, b_ptr, b_offsets + b_step)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.wait_group(1)
    a_regs = gl.amd.cdna4.async_copy.load_shared_relaxed(s_a0, dot_a_layout)
    b_regs = gl.amd.cdna4.async_copy.load_shared_relaxed(s_b0, dot_b_layout)

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for tile in range(0, K // BLOCK_K - 2, 2):
        # Refill buffer 0, then consume the ready tile in buffer 1.
        buffer_load_packed_16bit_to_shared(s_a0_32, a_ptr, a_offsets + (tile + 2) * a_step)
        buffer_load_packed_16bit_to_shared(s_b0_32, b_ptr, b_offsets + (tile + 2) * b_step)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(1)
        a_next = gl.amd.cdna4.async_copy.load_shared_relaxed(s_a1, dot_a_layout)
        b_next = gl.amd.cdna4.async_copy.load_shared_relaxed(s_b1, dot_b_layout)
        acc = gl.amd.cdna3.mfma(a_regs, b_regs, acc)

        # Refill buffer 1, then consume the ready tile in buffer 0.
        buffer_load_packed_16bit_to_shared(s_a1_32, a_ptr, a_offsets + (tile + 3) * a_step)
        buffer_load_packed_16bit_to_shared(s_b1_32, b_ptr, b_offsets + (tile + 3) * b_step)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(1)
        a_regs = gl.amd.cdna4.async_copy.load_shared_relaxed(s_a0, dot_a_layout)
        b_regs = gl.amd.cdna4.async_copy.load_shared_relaxed(s_b0, dot_b_layout)
        acc = gl.amd.cdna3.mfma(a_next, b_next, acc)

    # Epilogue: drain the two tiles already in the pipeline.
    gl.amd.cdna4.async_copy.wait_group(0)
    a_next = gl.amd.cdna4.async_copy.load_shared_relaxed(s_a1, dot_a_layout)
    b_next = gl.amd.cdna4.async_copy.load_shared_relaxed(s_b1, dot_b_layout)
    acc = gl.amd.cdna3.mfma(a_regs, b_regs, acc)
    acc = gl.amd.cdna3.mfma(a_next, b_next, acc)

    out = gl.convert_layout(acc, store_layout).to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
    out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, store_layout))
    out_offsets = (pid_m * BLOCK_M + out_m[:, None]) * N + pid_n * BLOCK_N + out_n[None, :]
    gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)


@gluon.jit
def gemm_async_pipeline_tb_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    store_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """Two-buffer direct-to-LDS pipeline with K-contiguous transposed B."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    # gfx938 direct-to-LDS currently supports 32-bit transactions. A flat copy
    # view gives every warp one contiguous range of two BF16 values per lane;
    # the zero-copy 2-D views below provide the layouts consumed by MMAC.
    copy_layout: gl.constexpr = gl.BlockedLayout([2], [64], [4], [0])
    raw_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    shared_a: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    shared_b: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0, 1])
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    s_a0_raw = gl.allocate_shared_memory(a_ptr.dtype.element_ty, [BLOCK_M * BLOCK_K], raw_shared)
    s_a1_raw = gl.allocate_shared_memory(a_ptr.dtype.element_ty, [BLOCK_M * BLOCK_K], raw_shared)
    s_b0_raw = gl.allocate_shared_memory(b_ptr.dtype.element_ty, [BLOCK_N * BLOCK_K], raw_shared)
    s_b1_raw = gl.allocate_shared_memory(b_ptr.dtype.element_ty, [BLOCK_N * BLOCK_K], raw_shared)
    s_a0 = s_a0_raw.reinterpret(a_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K], shared_a)
    s_a1 = s_a1_raw.reinterpret(a_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K], shared_a)
    s_b0 = s_b0_raw.reinterpret(b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N], shared_b)
    s_b1 = s_b1_raw.reinterpret(b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N], shared_b)

    a_linear = gl.arange(0, BLOCK_M * BLOCK_K, layout=copy_layout)
    b_linear = gl.arange(0, BLOCK_N * BLOCK_K, layout=copy_layout)
    a_offsets = (pid_m * BLOCK_M + a_linear // BLOCK_K) * K + a_linear % BLOCK_K
    b_offsets = (pid_n * BLOCK_N + b_linear // BLOCK_K) * K + b_linear % BLOCK_K

    gl.amd.cdna4.async_copy.buffer_load_to_shared(s_a0_raw, a_ptr, a_offsets)
    gl.amd.cdna4.async_copy.buffer_load_to_shared(s_b0_raw, b_ptr, b_offsets)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(s_a1_raw, a_ptr + BLOCK_K, a_offsets)
    gl.amd.cdna4.async_copy.buffer_load_to_shared(s_b1_raw, b_ptr + BLOCK_K, b_offsets)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.wait_group(1)
    a_regs = s_a0.load(dot_a)
    b_regs = s_b0.load(dot_b)

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for tile in range(0, gl.cdiv(K, BLOCK_K) - 2, 2):
        gl.amd.cdna4.async_copy.buffer_load_to_shared(s_a0_raw, a_ptr + (tile + 2) * BLOCK_K, a_offsets)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(s_b0_raw, b_ptr + (tile + 2) * BLOCK_K, b_offsets)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(1)
        a_next = s_a1.load(dot_a)
        b_next = s_b1.load(dot_b)
        acc = gl.amd.cdna3.mfma(a_regs, b_regs, acc)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(s_a1_raw, a_ptr + (tile + 3) * BLOCK_K, a_offsets)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(s_b1_raw, b_ptr + (tile + 3) * BLOCK_K, b_offsets)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(1)
        a_regs = s_a0.load(dot_a)
        b_regs = s_b0.load(dot_b)
        acc = gl.amd.cdna3.mfma(a_next, b_next, acc)

    gl.amd.cdna4.async_copy.wait_group(0)
    a_next = s_a1.load(dot_a)
    b_next = s_b1.load(dot_b)
    acc = gl.amd.cdna3.mfma(a_regs, b_regs, acc)
    acc = gl.amd.cdna3.mfma(a_next, b_next, acc)

    out = gl.convert_layout(acc, store_layout).to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
    out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, store_layout))
    out_offsets = (pid_m * BLOCK_M + out_m[:, None]) * N + pid_n * BLOCK_N + out_n[None, :]
    gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)


@gluon.jit
def gemm_register_pipeline_tb_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    copy_a_layout: gl.constexpr,
    copy_b_layout: gl.constexpr,
    store_layout: gl.constexpr,
    shared_a_layout: gl.constexpr,
    shared_b_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """Register-prefetch pipeline with B physically stored as [N, K]."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    offs_am = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, copy_a_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, copy_a_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, copy_b_layout))
    offs_bn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, copy_b_layout))
    a_offsets = (pid_m * BLOCK_M + offs_am[:, None]) * K + offs_ak[None, :]
    # Logical B is [K, N], while its physical allocation is [N, K].
    b_offsets = offs_bk[:, None] + (pid_n * BLOCK_N + offs_bn[None, :]) * K

    s_a = gl.allocate_shared_memory(a_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K], shared_a_layout)
    s_b = gl.allocate_shared_memory(b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N], shared_b_layout)

    s_a.store(gl.amd.cdna3.buffer_load(a_ptr, a_offsets))
    s_b.store(gl.amd.cdna3.buffer_load(b_ptr, b_offsets))
    gl.barrier()

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for k_start in range(BLOCK_K, K, BLOCK_K):
        # Prefetch the next global tile before consuming the current LDS tile.
        a_next = gl.amd.cdna3.buffer_load(a_ptr + k_start, a_offsets)
        b_next = gl.amd.cdna3.buffer_load(b_ptr + k_start, b_offsets)
        a_regs = s_a.load(dot_a_layout)
        b_regs = s_b.load(dot_b_layout)
        acc = gl.amd.cdna3.mfma(a_regs, b_regs, acc)
        gl.barrier()
        s_a.store(a_next)
        s_b.store(b_next)
        gl.barrier()

    acc = gl.amd.cdna3.mfma(s_a.load(dot_a_layout), s_b.load(dot_b_layout), acc)

    out = gl.convert_layout(acc, store_layout).to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
    out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, store_layout))
    out_offsets = (pid_m * BLOCK_M + out_m[:, None]) * N + pid_n * BLOCK_N + out_n[None, :]
    gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)


@gluon.jit
def gemm_register_double_buffer_tb_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    copy_a_layout: gl.constexpr,
    copy_b_layout: gl.constexpr,
    store_layout: gl.constexpr,
    shared_a_layout: gl.constexpr,
    shared_b_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """Two-LDS-buffer register-prefetch pipeline with B stored as [N, K]."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    offs_am = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, copy_a_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, copy_a_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, copy_b_layout))
    offs_bn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, copy_b_layout))
    a_offsets = (pid_m * BLOCK_M + offs_am[:, None]) * K + offs_ak[None, :]
    b_offsets = offs_bk[:, None] + (pid_n * BLOCK_N + offs_bn[None, :]) * K

    s_a0 = gl.allocate_shared_memory(a_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K], shared_a_layout)
    s_a1 = gl.allocate_shared_memory(a_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K], shared_a_layout)
    s_b0 = gl.allocate_shared_memory(b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N], shared_b_layout)
    s_b1 = gl.allocate_shared_memory(b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N], shared_b_layout)

    s_a0.store(gl.amd.cdna3.buffer_load(a_ptr, a_offsets))
    s_b0.store(gl.amd.cdna3.buffer_load(b_ptr, b_offsets))
    s_a1.store(gl.amd.cdna3.buffer_load(a_ptr + BLOCK_K, a_offsets))
    s_b1.store(gl.amd.cdna3.buffer_load(b_ptr + BLOCK_K, b_offsets))
    gl.barrier()

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for tile in range(0, K // BLOCK_K - 2, 2):
        a_next0 = gl.amd.cdna3.buffer_load(a_ptr + (tile + 2) * BLOCK_K, a_offsets)
        b_next0 = gl.amd.cdna3.buffer_load(b_ptr + (tile + 2) * BLOCK_K, b_offsets)
        acc = gl.amd.cdna3.mfma(s_a0.load(dot_a_layout), s_b0.load(dot_b_layout), acc)
        gl.barrier()
        s_a0.store(a_next0)
        s_b0.store(b_next0)

        a_next1 = gl.amd.cdna3.buffer_load(a_ptr + (tile + 3) * BLOCK_K, a_offsets)
        b_next1 = gl.amd.cdna3.buffer_load(b_ptr + (tile + 3) * BLOCK_K, b_offsets)
        acc = gl.amd.cdna3.mfma(s_a1.load(dot_a_layout), s_b1.load(dot_b_layout), acc)
        gl.barrier()
        s_a1.store(a_next1)
        s_b1.store(b_next1)

    gl.barrier()
    acc = gl.amd.cdna3.mfma(s_a0.load(dot_a_layout), s_b0.load(dot_b_layout), acc)
    acc = gl.amd.cdna3.mfma(s_a1.load(dot_a_layout), s_b1.load(dot_b_layout), acc)

    out = gl.convert_layout(acc, store_layout).to(c_ptr.dtype.element_ty)
    out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
    out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, store_layout))
    out_offsets = (pid_m * BLOCK_M + out_m[:, None]) * N + pid_n * BLOCK_N + out_n[None, :]
    gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)


@gluon.jit
def gemm_explicit_register_pipeline_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    copy_a_layout: gl.constexpr,
    copy_b_layout: gl.constexpr,
    store_layout: gl.constexpr,
    shared_a_layout: gl.constexpr,
    shared_b_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """Register-prefetch the next global tile around an explicit LDS stage."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    offs_am = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, copy_a_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, copy_a_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, copy_b_layout))
    offs_bn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, copy_b_layout))
    a_offsets = (pid_m * BLOCK_M + offs_am[:, None]) * K + offs_ak[None, :]
    b_offsets = offs_bk[:, None] * N + pid_n * BLOCK_N + offs_bn[None, :]

    s_a = gl.allocate_shared_memory(a_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K], shared_a_layout)
    s_b = gl.allocate_shared_memory(b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N], shared_b_layout)
    s_a.store(gl.amd.cdna3.buffer_load(a_ptr, a_offsets))
    s_b.store(gl.amd.cdna3.buffer_load(b_ptr, b_offsets))
    gl.barrier()

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for k_start in range(BLOCK_K, K, BLOCK_K):
        a_next = gl.amd.cdna3.buffer_load(a_ptr + k_start, a_offsets)
        b_next = gl.amd.cdna3.buffer_load(b_ptr + k_start * N, b_offsets)
        a = s_a.load(dot_a_layout)
        b = s_b.load(dot_b_layout)
        acc = gl.amd.cdna3.mfma(a, b, acc)
        gl.barrier()
        s_a.store(a_next)
        s_b.store(b_next)
        gl.barrier()
    acc = gl.amd.cdna3.mfma(s_a.load(dot_a_layout), s_b.load(dot_b_layout), acc)

    half_m: gl.constexpr = BLOCK_M // 2
    half_n: gl.constexpr = BLOCK_N // 2
    epilogue_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    s_out = gl.allocate_shared_memory(c_ptr.dtype.element_ty, [half_m, half_n], epilogue_layout)
    acc_4d = acc.reshape([2, half_m, 2, half_n]).permute([1, 3, 0, 2])
    acc_n0, acc_n1 = acc_4d.split()
    acc_00, acc_10 = acc_n0.split()
    acc_01, acc_11 = acc_n1.split()
    _store_acc_quadrant(acc_00, s_out, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 0, 0, store_layout)
    _store_acc_quadrant(acc_01, s_out, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 0, 1, store_layout)
    _store_acc_quadrant(acc_10, s_out, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 1, 0, store_layout)
    _store_acc_quadrant(acc_11, s_out, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 1, 1, store_layout)


@gluon.jit
def gemm_explicit_double_buffer_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    DOT_K_WIDTH: gl.constexpr,
    SPLIT_N: gl.constexpr,
    B_TRANSPOSED_SMEM: gl.constexpr,
    B_PAIR_SMEM: gl.constexpr,
    copy_a_layout: gl.constexpr,
    copy_b_layout: gl.constexpr,
    store_layout: gl.constexpr,
    shared_a_layout: gl.constexpr,
    shared_b_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """Double-buffer LDS so one barrier closes each steady-state K tile."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, DOT_K_WIDTH)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, DOT_K_WIDTH)

    offs_am = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, copy_a_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, copy_a_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, copy_b_layout))
    offs_bn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, copy_b_layout))
    a_offsets = (pid_m * BLOCK_M + offs_am[:, None]) * K + offs_ak[None, :]
    b_offsets = offs_bk[:, None] * N + pid_n * BLOCK_N + offs_bn[None, :]

    s_a0 = gl.allocate_shared_memory(a_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K], shared_a_layout)
    s_a1 = gl.allocate_shared_memory(a_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K], shared_a_layout)
    if B_PAIR_SMEM:
        s_b0 = gl.allocate_shared_memory(b_ptr.dtype.element_ty, [BLOCK_K // 2, BLOCK_N, 2], shared_b_layout)
        s_b1 = gl.allocate_shared_memory(b_ptr.dtype.element_ty, [BLOCK_K // 2, BLOCK_N, 2], shared_b_layout)
    elif B_TRANSPOSED_SMEM:
        s_b0 = gl.allocate_shared_memory(b_ptr.dtype.element_ty, [BLOCK_N, BLOCK_K], shared_b_layout)
        s_b1 = gl.allocate_shared_memory(b_ptr.dtype.element_ty, [BLOCK_N, BLOCK_K], shared_b_layout)
    else:
        s_b0 = gl.allocate_shared_memory(b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N], shared_b_layout)
        s_b1 = gl.allocate_shared_memory(b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N], shared_b_layout)
    s_a0.store(gl.amd.cdna3.buffer_load(a_ptr, a_offsets))
    b0_global = gl.amd.cdna3.buffer_load(b_ptr, b_offsets)
    if B_PAIR_SMEM:
        s_b0.store(b0_global.reshape([BLOCK_K // 2, 2, BLOCK_N]).permute([0, 2, 1]))
    else:
        s_b0.store(b0_global.permute([1, 0]) if B_TRANSPOSED_SMEM else b0_global)
    s_a1.store(gl.amd.cdna3.buffer_load(a_ptr + BLOCK_K, a_offsets))
    b1_global = gl.amd.cdna3.buffer_load(b_ptr + BLOCK_K * N, b_offsets)
    if B_PAIR_SMEM:
        s_b1.store(b1_global.reshape([BLOCK_K // 2, 2, BLOCK_N]).permute([0, 2, 1]))
    else:
        s_b1.store(b1_global.permute([1, 0]) if B_TRANSPOSED_SMEM else b1_global)
    gl.barrier()

    if SPLIT_N:
        acc_n0 = gl.zeros([BLOCK_M, BLOCK_N // 2], gl.float32, mmac_layout)
        acc_n1 = gl.zeros([BLOCK_M, BLOCK_N // 2], gl.float32, mmac_layout)
    else:
        acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    for tile in range(0, K // BLOCK_K - 2, 2):
        a_next0 = gl.amd.cdna3.buffer_load(a_ptr + (tile + 2) * BLOCK_K, a_offsets)
        b_next0 = gl.amd.cdna3.buffer_load(b_ptr + (tile + 2) * BLOCK_K * N, b_offsets)
        a0 = s_a0.load(dot_a_layout)
        if B_PAIR_SMEM:
            b0 = s_b0.permute([0, 2, 1]).reshape([BLOCK_K, BLOCK_N]).load(dot_b_layout)
        else:
            b0 = s_b0.permute([1, 0]).load(dot_b_layout) if B_TRANSPOSED_SMEM else s_b0.load(dot_b_layout)
        gl.barrier()
        s_a0.store(a_next0)
        if B_PAIR_SMEM:
            s_b0.store(b_next0.reshape([BLOCK_K // 2, 2, BLOCK_N]).permute([0, 2, 1]))
        else:
            s_b0.store(b_next0.permute([1, 0]) if B_TRANSPOSED_SMEM else b_next0)
        if SPLIT_N:
            acc_n0 = gl.amd.cdna3.mfma(a0, s_b0.slice(0, BLOCK_N // 2, dim=1).load(dot_b_layout), acc_n0)
            acc_n1 = gl.amd.cdna3.mfma(
                a0, s_b0.slice(BLOCK_N // 2, BLOCK_N // 2, dim=1).load(dot_b_layout), acc_n1
            )
        else:
            acc = gl.amd.cdna3.mfma(a0, b0, acc)

        a_next1 = gl.amd.cdna3.buffer_load(a_ptr + (tile + 3) * BLOCK_K, a_offsets)
        b_next1 = gl.amd.cdna3.buffer_load(b_ptr + (tile + 3) * BLOCK_K * N, b_offsets)
        a1 = s_a1.load(dot_a_layout)
        if B_PAIR_SMEM:
            b1 = s_b1.permute([0, 2, 1]).reshape([BLOCK_K, BLOCK_N]).load(dot_b_layout)
        else:
            b1 = s_b1.permute([1, 0]).load(dot_b_layout) if B_TRANSPOSED_SMEM else s_b1.load(dot_b_layout)
        gl.barrier()
        s_a1.store(a_next1)
        if B_PAIR_SMEM:
            s_b1.store(b_next1.reshape([BLOCK_K // 2, 2, BLOCK_N]).permute([0, 2, 1]))
        else:
            s_b1.store(b_next1.permute([1, 0]) if B_TRANSPOSED_SMEM else b_next1)
        if SPLIT_N:
            acc_n0 = gl.amd.cdna3.mfma(a1, s_b1.slice(0, BLOCK_N // 2, dim=1).load(dot_b_layout), acc_n0)
            acc_n1 = gl.amd.cdna3.mfma(
                a1, s_b1.slice(BLOCK_N // 2, BLOCK_N // 2, dim=1).load(dot_b_layout), acc_n1
            )
        else:
            acc = gl.amd.cdna3.mfma(a1, b1, acc)

    gl.barrier()
    if B_PAIR_SMEM:
        b0 = s_b0.permute([0, 2, 1]).reshape([BLOCK_K, BLOCK_N]).load(dot_b_layout)
        b1 = s_b1.permute([0, 2, 1]).reshape([BLOCK_K, BLOCK_N]).load(dot_b_layout)
    else:
        b0 = s_b0.permute([1, 0]).load(dot_b_layout) if B_TRANSPOSED_SMEM else s_b0.load(dot_b_layout)
        b1 = s_b1.permute([1, 0]).load(dot_b_layout) if B_TRANSPOSED_SMEM else s_b1.load(dot_b_layout)
    if SPLIT_N:
        a0 = s_a0.load(dot_a_layout)
        acc_n0 = gl.amd.cdna3.mfma(a0, s_b0.slice(0, BLOCK_N // 2, dim=1).load(dot_b_layout), acc_n0)
        acc_n1 = gl.amd.cdna3.mfma(
            a0, s_b0.slice(BLOCK_N // 2, BLOCK_N // 2, dim=1).load(dot_b_layout), acc_n1
        )
        a1 = s_a1.load(dot_a_layout)
        acc_n0 = gl.amd.cdna3.mfma(a1, s_b1.slice(0, BLOCK_N // 2, dim=1).load(dot_b_layout), acc_n0)
        acc_n1 = gl.amd.cdna3.mfma(
            a1, s_b1.slice(BLOCK_N // 2, BLOCK_N // 2, dim=1).load(dot_b_layout), acc_n1
        )
    else:
        acc = gl.amd.cdna3.mfma(s_a0.load(dot_a_layout), b0, acc)
        acc = gl.amd.cdna3.mfma(s_a1.load(dot_a_layout), b1, acc)

    half_m: gl.constexpr = BLOCK_M // 2
    half_n: gl.constexpr = BLOCK_N // 2
    epilogue_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    s_out = gl.allocate_shared_memory(c_ptr.dtype.element_ty, [half_m, half_n], epilogue_layout)
    if SPLIT_N:
        acc_n0_3d = acc_n0.reshape([2, half_m, half_n]).permute([1, 2, 0])
        acc_n1_3d = acc_n1.reshape([2, half_m, half_n]).permute([1, 2, 0])
        acc_00, acc_10 = acc_n0_3d.split()
        acc_01, acc_11 = acc_n1_3d.split()
    else:
        acc_4d = acc.reshape([2, half_m, 2, half_n]).permute([1, 3, 0, 2])
        acc_n0, acc_n1 = acc_4d.split()
        acc_00, acc_10 = acc_n0.split()
        acc_01, acc_11 = acc_n1.split()
    _store_acc_quadrant(acc_00, s_out, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 0, 0, store_layout)
    _store_acc_quadrant(acc_01, s_out, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 0, 1, store_layout)
    _store_acc_quadrant(acc_10, s_out, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 1, 0, store_layout)
    _store_acc_quadrant(acc_11, s_out, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 1, 1, store_layout)


@gluon.jit
def gemm_explicit_ring_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    PEEL_TAIL: gl.constexpr,
    USE_PACKED_MMAC: gl.constexpr,
    USE_PACKED_B: gl.constexpr,
    UNPACK_PACKED_B: gl.constexpr,
    FORCE_RESIDENCY1: gl.constexpr,
    DIRECT_STORE: gl.constexpr,
    REP_M: gl.constexpr,
    REP_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    copy_a_layout: gl.constexpr,
    copy_b_layout: gl.constexpr,
    store_layout: gl.constexpr,
    shared_a_layout: gl.constexpr,
    shared_b_layout: gl.constexpr,
    mmac_layout: gl.constexpr,
):
    """LDS ring with one K tile in the steady-state loop body."""
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(0, mmac_layout, 4)
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(1, mmac_layout, 4)

    offs_am = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, copy_a_layout))
    offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, copy_a_layout))
    offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, copy_b_layout))
    offs_bn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, copy_b_layout))
    a_offsets = (pid_m * BLOCK_M + offs_am[:, None]) * K + offs_ak[None, :]
    b_offsets = offs_bk[:, None] * N + pid_n * BLOCK_N + offs_bn[None, :]

    s_a = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_M, BLOCK_K], shared_a_layout
    )
    s_b = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_K, BLOCK_N], shared_b_layout
    )
    if FORCE_RESIDENCY1:
        residency_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        residency_padding = gl.allocate_shared_memory(gl.uint8, [32768], residency_layout)
        gl.inline_asm("s_nop 0 // $0", ("s",), [residency_padding], is_pure=False)
    for init_stage in gl.static_range(0, NUM_STAGES):
        s_a.index(init_stage).store(gl.amd.cdna3.buffer_load(a_ptr + init_stage * BLOCK_K, a_offsets))
        s_b.index(init_stage).store(gl.amd.cdna3.buffer_load(b_ptr + init_stage * BLOCK_K * N, b_offsets))
    gl.barrier()

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mmac_layout)
    if PEEL_TAIL:
        for tile in range(0, K // BLOCK_K - NUM_STAGES):
            ring_stage = tile % NUM_STAGES
            a_next = gl.amd.cdna3.buffer_load(a_ptr + (tile + NUM_STAGES) * BLOCK_K, a_offsets)
            b_next = gl.amd.cdna3.buffer_load(b_ptr + (tile + NUM_STAGES) * BLOCK_K * N, b_offsets)
            s_a_stage = s_a.index(ring_stage)
            s_b_stage = s_b.index(ring_stage)
            a = (
                load_matrix_a_packed_256x16_w8n4(s_a_stage)
                if USE_PACKED_MMAC else s_a_stage.load(dot_a_layout)
            )
            b = (
                load_matrix_b_packed_16x256_w8n4(s_b_stage)
                if USE_PACKED_B else s_b_stage.load(dot_b_layout)
            )
            if UNPACK_PACKED_B:
                b = unpack_matrix_b_packed_16x256_w8n4(b, dot_b_layout)
            gl.barrier()
            s_a_stage.store(a_next)
            s_b_stage.store(b_next)
            acc = (
                gl.amd.cdna3.mfma(a, b, acc)
                if UNPACK_PACKED_B else
                packed_mmac_tile_packed_ab(a, b[0], b[1], b[2], b[3], acc, REP_N, NUM_WARPS)
                if USE_PACKED_B else packed_mmac_tile_packed_a(a, b, acc, REP_N, NUM_WARPS)
                if USE_PACKED_MMAC else gl.amd.cdna3.mfma(a, b, acc)
            )

        gl.barrier()
        for tail_stage in gl.static_range(0, NUM_STAGES):
            s_a_tail = s_a.index(tail_stage)
            s_b_tail = s_b.index(tail_stage)
            a = (
                load_matrix_a_packed_256x16_w8n4(s_a_tail)
                if USE_PACKED_MMAC else s_a_tail.load(dot_a_layout)
            )
            b = (
                load_matrix_b_packed_16x256_w8n4(s_b_tail)
                if USE_PACKED_B else s_b_tail.load(dot_b_layout)
            )
            if UNPACK_PACKED_B:
                b = unpack_matrix_b_packed_16x256_w8n4(b, dot_b_layout)
            acc = (
                gl.amd.cdna3.mfma(a, b, acc)
                if UNPACK_PACKED_B else
                packed_mmac_tile_packed_ab(a, b[0], b[1], b[2], b[3], acc, REP_N, NUM_WARPS)
                if USE_PACKED_B else packed_mmac_tile_packed_a(a, b, acc, REP_N, NUM_WARPS)
                if USE_PACKED_MMAC else gl.amd.cdna3.mfma(a, b, acc)
            )
    else:
        for tile in range(0, K // BLOCK_K):
            ring_stage = tile % NUM_STAGES
            s_a_stage = s_a.index(ring_stage)
            s_b_stage = s_b.index(ring_stage)
            a = (
                load_matrix_a_packed_256x16_w8n4(s_a_stage)
                if USE_PACKED_MMAC else s_a_stage.load(dot_a_layout)
            )
            b = (
                load_matrix_b_packed_16x256_w8n4(s_b_stage)
                if USE_PACKED_B else s_b_stage.load(dot_b_layout)
            )
            if UNPACK_PACKED_B:
                b = unpack_matrix_b_packed_16x256_w8n4(b, dot_b_layout)
            prefetch_mask = tile < K // BLOCK_K - NUM_STAGES
            a_next = gl.amd.cdna3.buffer_load(
                a_ptr + (tile + NUM_STAGES) * BLOCK_K, a_offsets, mask=prefetch_mask, other=0.0
            )
            b_next = gl.amd.cdna3.buffer_load(
                b_ptr + (tile + NUM_STAGES) * BLOCK_K * N, b_offsets, mask=prefetch_mask, other=0.0
            )
            gl.barrier()
            s_a_stage.store(a_next)
            s_b_stage.store(b_next)
            acc = (
                gl.amd.cdna3.mfma(a, b, acc)
                if UNPACK_PACKED_B else
                packed_mmac_tile_packed_ab(a, b[0], b[1], b[2], b[3], acc, REP_N, NUM_WARPS)
                if USE_PACKED_B else packed_mmac_tile_packed_a(a, b, acc, REP_N, NUM_WARPS)
                if USE_PACKED_MMAC else gl.amd.cdna3.mfma(a, b, acc)
            )

    if DIRECT_STORE:
        out = gl.convert_layout(acc, store_layout).to(c_ptr.dtype.element_ty)
        out_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
        out_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, store_layout))
        out_offsets = (
            (pid_m * BLOCK_M + out_m[:, None]) * N
            + pid_n * BLOCK_N
            + out_n[None, :]
        )
        gl.amd.cdna3.buffer_store(out, c_ptr, out_offsets)
    else:
        half_m: gl.constexpr = BLOCK_M // 2
        half_n: gl.constexpr = BLOCK_N // 2
        epilogue_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        s_out = gl.allocate_shared_memory(c_ptr.dtype.element_ty, [half_m, half_n], epilogue_layout)
        acc_4d = acc.reshape([2, half_m, 2, half_n]).permute([1, 3, 0, 2])
        acc_n0, acc_n1 = acc_4d.split()
        acc_00, acc_10 = acc_n0.split()
        acc_01, acc_11 = acc_n1.split()
        _store_acc_quadrant(acc_00, s_out, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 0, 0, store_layout)
        _store_acc_quadrant(acc_01, s_out, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 0, 1, store_layout)
        _store_acc_quadrant(acc_10, s_out, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 1, 0, store_layout)
        _store_acc_quadrant(acc_11, s_out, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N, 1, 1, store_layout)


@gluon.jit
def gemm_explicit_packed_pipeline_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    REP_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    CTA_GROUP_M: gl.constexpr,
    PIPE_STAGES: gl.constexpr,
    SPLIT_WAVE_JOIN: gl.constexpr,
    PIPE_UNROLL: gl.constexpr,
    FOLD_DTL_OFFSETS: gl.constexpr,
    COMPACT_WAVE: gl.constexpr,
    shared_a_layout: gl.constexpr,
    shared_b_layout: gl.constexpr,
):
    """gfx938 pipeline with packed LDS operands."""
    NUM_STAGES: gl.constexpr = min(PIPE_STAGES, K // BLOCK_K)
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    if CTA_GROUP_M > 0:
        grid_m: gl.constexpr = M // BLOCK_M
        grid_n: gl.constexpr = N // BLOCK_N
        linear_id = pid_m + pid_n * grid_m
        group: gl.constexpr = min(CTA_GROUP_M, grid_m)
        stripe = linear_id // (group * grid_n) * group
        stripe_size = group if grid_m % group == 0 else gl.minimum(group, grid_m - stripe)
        local_id = linear_id % (group * grid_n)
        pid_m = stripe + local_id % stripe_size
        pid_n = local_id // stripe_size
    vendor_acc_layout: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[
            [4, 0], [8, 0], [0, 1], [0, 32], [0, 64], [16, 0], [32, 0],
        ],
        lane_bases=[
            [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0],
        ],
        warp_bases=[[0, 128], [64, 0], [128, 0]],
        block_bases=[],
        shape=[BLOCK_M, BLOCK_N],
    )

    STAGE_A_ELEMENTS: gl.constexpr = BLOCK_M * BLOCK_K
    STAGE_B_ELEMENTS: gl.constexpr = BLOCK_K * BLOCK_N
    STAGE_ELEMENTS: gl.constexpr = STAGE_A_ELEMENTS + STAGE_B_ELEMENTS
    ring_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    copy_linear_layout: gl.constexpr = gl.BlockedLayout(
        [8], [64], [NUM_WARPS], [0]
    )
    copy_linear = gl.arange(
        0, STAGE_A_ELEMENTS, layout=copy_linear_layout
    )
    thread = copy_linear // 8
    vector_element = copy_linear % 8
    lane = thread % 64
    warp = thread // 64

    # Match the vendor direct-to-LDS source distribution exactly.  Deriving
    # this from the physical thread id avoids a second implicit permutation by
    # a two-dimensional BlockedLayout before lowering extracts the vector base.
    half_wave = warp * 2 + lane // 32
    vendor_bk = (
        (half_wave & 1) * 2
        + ((half_wave >> 1) & 1)
        + (half_wave >> 2) * 4
    )
    b_to_a_offsets = (
        vendor_bk * N
        + pid_n * BLOCK_N
        + (lane % 32) * 8
        + vector_element
    ).reshape([BLOCK_M, BLOCK_K])

    vendor_m = (
        ((lane & 7) // 2)
        + (lane // 8) * 32
        + warp * 4
    )
    a_to_b_offsets = (
        (pid_m * BLOCK_M + vendor_m) * K
        + (lane & 1) * 8
        + vector_element
    ).reshape([BLOCK_K, BLOCK_N])
    desc_a = gl.amd.cdna4.buffer.make_buffer_descriptor(
        a_ptr, M * K * a_ptr.dtype.element_ty.primitive_bitwidth // 8
    )
    desc_b = gl.amd.cdna4.buffer.make_buffer_descriptor(
        b_ptr, K * N * b_ptr.dtype.element_ty.primitive_bitwidth // 8
    )

    s_ab = gl.allocate_shared_memory(
        gl.float32, [NUM_STAGES, STAGE_ELEMENTS // 2], ring_layout
    )
    for init_stage in gl.static_range(0, NUM_STAGES):
        s_stage = s_ab.index(init_stage)
        s_a_stage = s_stage.slice(0, STAGE_A_ELEMENTS // 2).reinterpret(
            dtype=a_ptr.dtype.element_ty,
            shape=[BLOCK_M, BLOCK_K],
            layout=shared_a_layout,
        )
        s_b_stage = s_stage.slice(STAGE_A_ELEMENTS // 2, STAGE_B_ELEMENTS // 2).reinterpret(
            dtype=b_ptr.dtype.element_ty,
            shape=[BLOCK_K, BLOCK_N],
            layout=shared_b_layout,
        )
        gl.amd.cdna4.buffer.load_to_shared(
            s_a_stage,
            desc_b,
            b_to_a_offsets,
            soffset=init_stage * BLOCK_K * N,
        )
        gl.amd.cdna4.buffer.load_to_shared(
            s_b_stage,
            desc_a,
            a_to_b_offsets,
            soffset=init_stage * BLOCK_K,
        )
        gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()

    current_a = load_matrix_a_packed_256x16_w8n4(s_ab, WARP_INTERLEAVED=True)
    b_address0, b_address1 = matrix_b_linear_lds_bases(
        s_ab.index(0).slice(STAGE_A_ELEMENTS // 2, STAGE_B_ELEMENTS // 2),
        WARP_INTERLEAVED=True,
    )
    current_b = load_matrix_b_linear_stage(b_address0, b_address1, 0)
    wait_for_lds_reads()
    # The first recycled stage can only be overwritten once every wave has
    # captured its stage-0 fragments.  Later iterations reuse the barrier at
    # the loop tail for the same purpose.
    gl.barrier()

    # Keep the physical accumulator fragment resident from the first MMAC.
    # gfx938's vendor schedule explicitly zeros every destination VGPR so each
    # instruction remains a destructive ``dest == C`` accumulation across K.
    acc = zero_packed_accumulator([BLOCK_M, BLOCK_N], vendor_acc_layout)

    # Prefetch the next LDS operands while MMAC consumes the current fragments.
    # Amortize the dynamic backedge while keeping stage offsets constexpr.
    if PIPE_UNROLL != 4:
        gl.static_assert((K // BLOCK_K - NUM_STAGES) % PIPE_UNROLL == 0)
    for tile_group in range(0, (K // BLOCK_K - NUM_STAGES) // PIPE_UNROLL):
        for step in gl.static_range(0, PIPE_UNROLL):
            tile = tile_group * PIPE_UNROLL + step
            next_a = load_matrix_a_packed_256x16_w8n4(
                s_ab, WARP_INTERLEAVED=True,
                LDS_OFFSET=((step + 1) % NUM_STAGES) * STAGE_ELEMENTS * 2,
            )
            next_b = load_matrix_b_linear_stage(
                b_address0, b_address1, ((step + 1) % NUM_STAGES) * STAGE_ELEMENTS * 2,
            )
            recycle_stage = tile % NUM_STAGES
            s_recycle = s_ab.index(recycle_stage)
            s_a_recycle = s_recycle.slice(0, STAGE_A_ELEMENTS // 2).reinterpret(
                dtype=a_ptr.dtype.element_ty,
                shape=[BLOCK_M, BLOCK_K],
                layout=shared_a_layout,
            )
            s_b_recycle = s_recycle.slice(
                STAGE_A_ELEMENTS // 2, STAGE_B_ELEMENTS // 2
            ).reinterpret(
                dtype=b_ptr.dtype.element_ty,
                shape=[BLOCK_K, BLOCK_N],
                layout=shared_b_layout,
            )
            gl.amd.cdna4.buffer.load_to_shared(
                s_a_recycle,
                desc_b,
                b_to_a_offsets,
                soffset=(tile + NUM_STAGES) * BLOCK_K * N,
            )
            gl.amd.cdna4.buffer.load_to_shared(
                s_b_recycle,
                desc_a,
                a_to_b_offsets,
                soffset=(tile + NUM_STAGES) * BLOCK_K,
            )
            gl.amd.cdna4.async_copy.commit_group()
            if PIPE_STAGES == 4:
                vendor_pipeline_barrier(SPLIT_WAVE_JOIN, FOLD_DTL_OFFSETS and step == 0, COMPACT_WAVE and step == 0)
            acc = packed_mmac_tile_packed_ab(
                current_a,
                current_b[0],
                current_b[1],
                current_b[2],
                current_b[3],
                acc,
                REP_N,
                NUM_WARPS,
            )
            if PIPE_STAGES == 2:
                # Current operands are ready from the preceding iteration.
                # Let this tile's MMAC overlap the refill before the join.
                # Drain the writes and reads before another wave uses or
                # recycles either of the two LDS stages.
                two_stage_pipeline_barrier()
            current_a, current_b = next_a, next_b

        # Fixed-register MMAC lowering keeps the two operand banks stable at
        # the dynamic backedge.  Do not materialize here: HCU otherwise emits
        # an lgkmcnt(0) that drains the next bank before the following trip.

    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    for tail_stage in gl.static_range(0, NUM_STAGES):
        s_stage = s_ab.index(tail_stage)
        s_a_stage = s_stage.slice(0, STAGE_A_ELEMENTS // 2).reinterpret(
            dtype=a_ptr.dtype.element_ty, shape=[BLOCK_M, BLOCK_K], layout=shared_a_layout
        )
        s_b_stage = s_stage.slice(STAGE_A_ELEMENTS // 2, STAGE_B_ELEMENTS // 2).reinterpret(
            dtype=b_ptr.dtype.element_ty, shape=[BLOCK_K, BLOCK_N], layout=shared_b_layout
        )
        a = load_matrix_a_packed_256x16_w8n4(s_a_stage, WARP_INTERLEAVED=True)
        b = load_matrix_b_linear_transposed_16x256_w8n4(
            s_b_stage, WARP_INTERLEAVED=True
        )
        acc = packed_mmac_tile_packed_ab(
            a, b[0], b[1], b[2], b[3], acc, REP_N, NUM_WARPS,
        )

    # The prototype HCU MMAC intrinsic does not yet expose its result latency
    # to the scheduler.  Keep the final fragment live through the hardware
    # completion window before BF16 packing reads it.
    wait_for_packed_accumulator(acc)
    acc_pairs = acc.reshape([BLOCK_M, BLOCK_N // 2, 2])
    acc_even, acc_odd = acc_pairs.split()
    _store_acc_n_pairs(
        acc_even, acc_odd, c_ptr, pid_m, pid_n, N, BLOCK_M, BLOCK_N
    )


def make_layouts(config, mmac_layout_kind=1):
    warps_m = config.num_warps // config.warps_n
    load_layout = gl.BlockedLayout([4, 4], [4, 16], [warps_m, config.warps_n], [1, 0])
    store_layout = gl.BlockedLayout([4, 4], [4, 16], [warps_m, config.warps_n], [1, 0])
    mmac_layout = gl.amd.AMDMFMALayout(
        version=3,
        instr_shape=[16, 16, 16],
        transposed=False,
        warps_per_cta=[warps_m, config.warps_n],
        mmac_layout=mmac_layout_kind,
    )
    return load_layout, store_layout, mmac_layout


_PACKED_SHARED_A_LAYOUT = gl.SharedLinearLayout([
    [32, 0], [1, 0], [2, 0], [4, 0], [8, 0], [64, 0],
    [128, 0], [16, 0], [0, 2], [64, 1], [0, 4], [0, 8],
])
_PACKED_SHARED_B_LAYOUT = gl.SharedLinearLayout([
    [1, 0], [2, 0], [4, 0], [8, 0],
    [0, 1], [0, 2], [0, 4], [0, 8],
    [0, 16], [0, 32], [0, 64], [0, 128],
])


def _launch_packed_pipeline(a, b, c, m, n, k, config, split_wave_join, launch_options):
    # At 8192^3, grouped traversal and two resident CTAs are faster on
    # BW1100. Smaller grids do not hide the short ring's refill latency.
    use_resident_ring = (m, n, k) == (8192, 8192, 8192)
    cta_group_m = 2 if use_resident_ring else 0
    pipe_stages = 2 if use_resident_ring else 4
    # Fully divide the steady K tiles so extra unrolling never adds a
    # cold residual refill. The 2048 cube keeps the four-step loop.
    unroll = {1024: 20, 4096: 36}.get(m, pipe_stages) if m == n == k else pipe_stages
    unroll_tune = os.getenv("GFX938_GEMM_UNROLL_TUNE")
    pipe_unroll = int(unroll_tune or unroll) if pipe_stages == 4 else pipe_stages
    assert pipe_unroll in (2, 4, 12, 20, 28, 36)
    if split_wave_join is None:
        split_wave_join = (
            os.getenv("GFX938_GEMM_WAVE_JOIN", "1") == "1"
            and m == n == k and m in (1024, 2048, 4096)
        )
    exact = (m, n, k) == (4096, 4096, 4096) and config == PACKED_WIDE_CONFIG
    fold_enabled = os.getenv("GFX938_GEMM_DTL_IMMEDIATE", "1") == "1"
    # This shorter split-wave loop held up when other GEMM sizes were
    # loaded first. Leave all other shapes and explicit unrolls alone.
    compact_wave = (
        exact and split_wave_join and fold_enabled and unroll_tune is None
        and os.getenv("GFX938_GEMM_COMPACT_WAVE", "1") == "1"
    )
    if compact_wave:
        pipe_unroll = 28
    # Fold the per-stage DTL source offsets only for the verified
    # split-wave schedule. Other shapes keep their original addressing.
    fold_dtl_offsets = (
        fold_enabled and exact and split_wave_join and (pipe_unroll == 36 or compact_wave)
    )
    return gemm_explicit_packed_pipeline_kernel[(m // config.block_m, n // config.block_n)](
        a, b, c, m, n, k, config.block_m, config.block_n, config.block_k,
        config.block_n // (16 * config.warps_n), config.num_warps,
        cta_group_m, pipe_stages, split_wave_join, pipe_unroll, fold_dtl_offsets, compact_wave,
        _PACKED_SHARED_A_LAYOUT, _PACKED_SHARED_B_LAYOUT, **launch_options,
    )


def launch(a, b, c, config, variant, schedule_hint=None, auto_pipeline=False, num_stages=2, hygon_mllvm=None,
           mmac_layout_kind=1, dot_k_width=4, *, split_wave_join=None):
    m, k = a.shape
    transpose_b = variant in ("async-pipeline-tb", "register-pipeline-tb", "register-double-buffer-tb")
    n = b.shape[0] if transpose_b else b.shape[1]
    assert m % config.block_m == 0
    assert n % config.block_n == 0
    assert k % config.block_k == 0
    if variant == "explicit-ring4-packed-narrow":
        if (m, n, k) != (1024, 1024, 1024) or config != PACKED_NARROW_CONFIG:
            raise ValueError("the packed narrow variant is tuned only for 1024³ with m128n256k16w8x2y4")
        if schedule_hint or auto_pipeline or hygon_mllvm or mmac_layout_kind != 1 or dot_k_width != 4:
            raise ValueError("the packed narrow variant uses a fixed schedule and MMAC layout")
        from hcu_packed_narrow_gemm import packed_narrow_gemm

        if split_wave_join is None:
            split_wave_join = os.getenv("GFX938_GEMM_WAVE_JOIN", "1") == "1"
        return packed_narrow_gemm[(m // config.block_m, n // config.block_n)](
            a, b, c, n, 4, config.num_warps, 20, split_wave_join, num_warps=config.num_warps,
        )
    launch_options = {"num_warps": config.num_warps}
    if schedule_hint is not None:
        launch_options["schedule_hint"] = schedule_hint
    if auto_pipeline:
        launch_options["gluon_auto_pipeline"] = True
        launch_options["num_stages"] = num_stages
    if hygon_mllvm:
        launch_options["hygon_clang_mllvm"] = hygon_mllvm
    if variant == "explicit-ring4-packed-pipeline":
        return _launch_packed_pipeline(a, b, c, m, n, k, config, split_wave_join, launch_options)

    load_layout, store_layout, mmac_layout = make_layouts(config, mmac_layout_kind)
    if variant.endswith("nsplit"):
        mmac_layout = gl.amd.AMDMFMALayout(
            version=3,
            instr_shape=[16, 16, 16],
            transposed=False,
            warps_per_cta=[config.num_warps, 1],
            mmac_layout=mmac_layout_kind,
        )
    if variant in ("direct-store", "generic-load-direct-store", "quadrant-epilogue"):
        kernel = gemm_direct_store_kernel
        layouts = [
            variant == "generic-load-direct-store",
            variant == "quadrant-epilogue",
            load_layout,
            store_layout,
            mmac_layout,
        ]
    elif variant == "generic-load":
        kernel = gemm_generic_load_kernel
        layouts = [load_layout, store_layout, mmac_layout]
    elif variant in ("runtime-k", "register-prefetch"):
        kernel = gemm_register_prefetch_kernel if variant == "register-prefetch" else gemm_runtime_k_kernel
        layouts = [load_layout, store_layout, mmac_layout]
    elif variant in ("warp-pipeline", "warp-pipeline-u2"):
        kernel = gemm_warp_pipeline_kernel
        layouts = [2 if variant == "warp-pipeline-u2" else 1, load_layout, store_layout, mmac_layout]
    elif variant == "async-pipeline-tb":
        kernel = gemm_async_pipeline_tb_kernel
        layouts = [store_layout, mmac_layout]
    elif variant == "direct-dot":
        kernel = gemm_direct_dot_kernel
        layouts = [store_layout, mmac_layout]
    elif variant == "lds-pipeline":
        kernel = gemm_lds_pipeline_kernel
        copy_layout = gl.BlockedLayout([1], [64], [config.num_warps], [0])
        packed_shared_layout = gl.SwizzledSharedLayout(1, 1, 1, [0])
        mma_shared_layout = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        layouts = [
            copy_layout,
            store_layout,
            packed_shared_layout,
            mma_shared_layout,
            mmac_layout,
        ]
    elif variant in ("register-pipeline-tb", "register-double-buffer-tb"):
        kernel = (
            gemm_register_double_buffer_tb_kernel
            if variant == "register-double-buffer-tb"
            else gemm_register_pipeline_tb_kernel
        )
        warps_m = config.num_warps // config.warps_n
        copy_a_layout = gl.BlockedLayout(
            [1, 8], [8, 8], [warps_m, config.warps_n], [1, 0]
        )
        copy_b_layout = gl.BlockedLayout(
            [8, 1], [8, 8], [config.warps_n, warps_m], [0, 1]
        )
        shared_a_layout = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        shared_b_layout = gl.SwizzledSharedLayout(1, 1, 1, [0, 1])
        layouts = [
            copy_a_layout,
            copy_b_layout,
            store_layout,
            shared_a_layout,
            shared_b_layout,
            mmac_layout,
        ]
    elif variant in (
        "explicit-register-pipeline",
        "explicit-double-buffer",
        "explicit-double-buffer-b-t1",
        "explicit-double-buffer-b-t2",
        "explicit-double-buffer-b-t4",
        "explicit-double-buffer-b-t8",
        "explicit-double-buffer-b-physical-transpose",
        "explicit-double-buffer-b-r2",
        "explicit-double-buffer-b-r4",
        "explicit-double-buffer-b-r8",
        "explicit-double-buffer-b-padded",
        "explicit-double-buffer-a-r2-b-r8",
        "explicit-double-buffer-a-r4-b-r8",
        "explicit-double-buffer-a-r8-b-r8",
        "explicit-double-buffer-a-r8-b-r8-nsplit",
        "explicit-double-buffer-b-pair",
        "explicit-ring4",
        "explicit-ring2",
        "explicit-ring2-a-r4",
        "explicit-ring2-a-r8",
        "explicit-ring2-packed-a",
        "explicit-ring2-packed-b-unpack",
        "explicit-ring2-packed-mmac",
        "explicit-ring2-packed-mmac-direct-store",
        "explicit-ring2-packed-mmac-residency1",
        "explicit-ring2-unpeeled",
    ):
        kernel = (
            gemm_explicit_ring_kernel
            if variant.startswith("explicit-ring")
            else
            gemm_explicit_double_buffer_kernel
            if variant != "explicit-register-pipeline"
            else gemm_explicit_register_pipeline_kernel
        )
        elements_per_thread = config.block_m * config.block_k // (config.num_warps * 64)
        vector = 8
        threads_k = config.block_k // vector
        copy_a_layout = gl.BlockedLayout(
            [elements_per_thread // vector, vector],
            [64 // threads_k, threads_k],
            [config.num_warps, 1],
            [1, 0],
        )
        copy_b_layout = gl.BlockedLayout(
            [elements_per_thread // vector, vector],
            [2, 32],
            [config.num_warps, 1],
            [1, 0],
        )
        if variant == "explicit-ring2-a-r8":
            shared_a_layout = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
        elif variant == "explicit-ring2-a-r4":
            shared_a_layout = gl.SwizzledSharedLayout(4, 1, 8, [1, 0])
        elif variant == "explicit-ring2-packed-a" or variant.startswith("explicit-ring2-packed-mmac"):
            shared_a_layout = _PACKED_SHARED_A_LAYOUT
        elif variant.startswith("explicit-ring"):
            shared_a_layout = gl.SwizzledSharedLayout(2, 1, 8, [1, 0])
        elif "a-r2" in variant:
            shared_a_layout = gl.SwizzledSharedLayout(2, 1, 8, [1, 0])
        elif "a-r4" in variant:
            shared_a_layout = gl.SwizzledSharedLayout(4, 1, 8, [1, 0])
        elif "a-r8" in variant:
            shared_a_layout = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
        else:
            shared_a_layout = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        if variant.startswith("explicit-ring2-packed-mmac") or variant == "explicit-ring2-packed-b-unpack":
            shared_b_layout = _PACKED_SHARED_B_LAYOUT
        elif variant.startswith("explicit-ring"):
            shared_b_layout = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
        elif variant.endswith("b-pair"):
            shared_b_layout = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
        elif variant.endswith("b-physical-transpose"):
            shared_b_layout = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        elif variant.endswith("b-r2"):
            shared_b_layout = gl.SwizzledSharedLayout(2, 1, 8, [1, 0])
        elif variant.endswith("b-r4"):
            shared_b_layout = gl.SwizzledSharedLayout(4, 1, 8, [1, 0])
        elif "b-r8" in variant:
            shared_b_layout = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
        elif variant.endswith("b-padded"):
            shared_b_layout = gl.PaddedSharedLayout(
                [[512, 16]],
                [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128],
                 [8, 0], [1, 0], [2, 0], [4, 0]],
                [],
                [config.block_k, config.block_n],
            )
        elif variant.endswith("b-t1"):
            shared_b_layout = gl.SwizzledSharedLayout(1, 1, 1, [0, 1])
        elif variant.endswith("b-t2"):
            shared_b_layout = gl.SwizzledSharedLayout(2, 1, 8, [0, 1])
        elif variant.endswith("b-t4"):
            shared_b_layout = gl.SwizzledSharedLayout(4, 1, 8, [0, 1])
        elif variant.endswith("b-t8"):
            shared_b_layout = gl.SwizzledSharedLayout(8, 1, 8, [0, 1])
        else:
            shared_b_layout = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        layouts = [
            *(
                [2 if variant.startswith("explicit-ring2") else 4,
                 variant != "explicit-ring2-unpeeled",
                 variant == "explicit-ring2-packed-a" or variant.startswith("explicit-ring2-packed-mmac"),
                 variant.startswith("explicit-ring2-packed-mmac") or variant == "explicit-ring2-packed-b-unpack",
                 variant == "explicit-ring2-packed-b-unpack",
                 variant.endswith("residency1"),
                 variant.endswith("direct-store"),
                 config.block_m // (16 * (config.num_warps // config.warps_n)),
                 config.block_n // (16 * config.warps_n),
                 config.num_warps]
                if variant.startswith("explicit-ring")
                else []
            ),
            *(
                [
                    dot_k_width,
                    variant.endswith("nsplit"),
                    variant.endswith("b-physical-transpose"),
                    variant.endswith("b-pair"),
                ]
                if variant != "explicit-register-pipeline" and not variant.startswith("explicit-ring")
                else []
            ),
            copy_a_layout,
            copy_b_layout,
            store_layout,
            shared_a_layout,
            shared_b_layout,
            mmac_layout,
        ]
    elif variant in ("blocked", "blocked-agpr"):
        kernel = gemm_kernel
        layouts = [variant == "blocked-agpr", load_layout, store_layout, mmac_layout]
    else:
        raise ValueError(f"unsupported variant: {variant}")
    return kernel[(m // config.block_m, n // config.block_n)](
        a,
        b,
        c,
        m,
        n,
        k,
        config.block_m,
        config.block_n,
        config.block_k,
        *layouts,
        **launch_options,
    )


def _asm_int(asm, pattern):
    match = re.search(pattern, asm)
    return int(match.group(1)) if match else None


def resource_summary(program):
    asm = program.asm["amdgcn"]
    metadata = program.metadata
    return {
        "vgpr": _asm_int(asm, r"\.amdhsa_next_free_vgpr\s+(\d+)"),
        "sgpr": _asm_int(asm, r"\.amdhsa_next_free_sgpr\s+(\d+)"),
        "lds_bytes": getattr(metadata, "shared", None),
        "scratch_bytes": _asm_int(asm, r"\.amdhsa_private_segment_fixed_size\s+(\d+)"),
        "mmac": asm.count("v_mmac_f32_16x16x16_bf16"),
        "buffer_load": len(re.findall(r"\bbuffer_load_", asm)),
        "buffer_store": len(re.findall(r"\bbuffer_store_", asm)),
        "waitcnt": asm.count("s_waitcnt"),
        "barrier": asm.count("s_barrier"),
        "asm_lines": len(asm.splitlines()),
    }


def bench(fn, warmup, rep):
    return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep))


def dump_artifacts(program, output_dir, stem):
    output_dir.mkdir(parents=True, exist_ok=True)
    for key in ("ttgir", "llir", "amdgcn"):
        value = program.asm.get(key)
        if value is not None:
            (output_dir / f"{stem}.{key}").write_text(str(value))


def git_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def torch_baseline(a, b, out, warmup, rep, transpose_b=False):
    rhs = b.T if transpose_b else b
    torch.mm(a, rhs, out=out)
    torch.cuda.synchronize()
    return bench(lambda: torch.mm(a, rhs, out=out), warmup, rep)


def run_config(size, config, variant, schedule_hint, auto_pipeline, num_stages, hygon_mllvm, mmac_layout_kind,
               dot_k_width, a, b, ref, torch_ms, warmup, rep, output_dir):
    out = torch.empty_like(ref)
    program = launch(a, b, out, config, variant, schedule_hint, auto_pipeline, num_stages, hygon_mllvm,
                     mmac_layout_kind, dot_k_width)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, atol=0.5, rtol=5e-2)
    gluon_ms = bench(
        lambda: launch(a, b, out, config, variant, schedule_hint, auto_pipeline, num_stages, hygon_mllvm,
                       mmac_layout_kind, dot_k_width), warmup, rep)
    flop = 2.0 * size**3
    schedule_name = schedule_hint or (f"auto-pipeline-s{num_stages}" if auto_pipeline else "default")
    stem = f"s{size}-{variant}-{schedule_name}-mmac{mmac_layout_kind}-{config.name}"
    dump_artifacts(program, output_dir, stem)
    return {
        "size": size,
        "config": config.name,
        "variant": variant,
        "schedule_hint": schedule_hint,
        "auto_pipeline": auto_pipeline,
        "num_stages": num_stages,
        "hygon_mllvm": hygon_mllvm,
        "mmac_layout": mmac_layout_kind,
        "dot_k_width": dot_k_width,
        "config_fields": asdict(config),
        "gluon_ms": gluon_ms,
        "torch_ms": torch_ms,
        "speedup_vs_torch": torch_ms / gluon_ms,
        "gluon_tflops": flop / (gluon_ms * 1e-3) / 1e12,
        "torch_tflops": flop / (torch_ms * 1e-3) / 1e12,
        "resources": resource_summary(program),
        "artifact_stem": stem,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024])
    parser.add_argument("--shape", type=int, nargs=3, metavar=("M", "N", "K"))
    parser.add_argument("--config", action="append")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--rep", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--torch-only", action="store_true")
    parser.add_argument("--schedule-hint", choices=("mfma-schedule",))
    parser.add_argument("--auto-pipeline", action="store_true")
    parser.add_argument("--num-stages", type=int, default=2)
    parser.add_argument("--hygon-mllvm")
    parser.add_argument("--mmac-layout", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--dot-k-width", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument(
        "--variant",
        choices=(
            "blocked",
            "blocked-agpr",
            "direct-store",
            "generic-load-direct-store",
            "quadrant-epilogue",
            "generic-load",
            "runtime-k",
            "register-prefetch",
            "warp-pipeline",
            "warp-pipeline-u2",
            "async-pipeline-tb",
            "direct-dot",
            "lds-pipeline",
            "register-pipeline-tb",
            "register-double-buffer-tb",
            "explicit-register-pipeline",
            "explicit-double-buffer",
            "explicit-double-buffer-b-t1",
            "explicit-double-buffer-b-t2",
            "explicit-double-buffer-b-t4",
            "explicit-double-buffer-b-t8",
            "explicit-double-buffer-b-physical-transpose",
            "explicit-double-buffer-b-r2",
            "explicit-double-buffer-b-r4",
            "explicit-double-buffer-b-r8",
            "explicit-double-buffer-b-padded",
            "explicit-double-buffer-a-r2-b-r8",
            "explicit-double-buffer-a-r4-b-r8",
            "explicit-double-buffer-a-r8-b-r8",
            "explicit-double-buffer-a-r8-b-r8-nsplit",
            "explicit-double-buffer-b-pair",
            "explicit-ring4",
            "explicit-ring2",
            "explicit-ring2-a-r4",
            "explicit-ring2-a-r8",
            "explicit-ring2-packed-a",
            "explicit-ring2-packed-b-unpack",
            "explicit-ring2-packed-mmac",
            "explicit-ring2-packed-mmac-direct-store",
            "explicit-ring2-packed-mmac-residency1",
            "explicit-ring4-packed-pipeline",
            "explicit-ring4-packed-narrow",
            "explicit-ring2-unpeeled",
        ),
        default="blocked",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    selected = CONFIGS if args.sweep else (CONFIGS[0],)
    if args.config:
        requested = set(args.config)
        selected = tuple(config for config in CONFIGS if config.name in requested)
        missing = requested - {config.name for config in selected}
        if missing:
            raise ValueError(f"unknown configs: {sorted(missing)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    header = {
        "kind": "environment",
        "git_revision": git_revision(),
        "device": torch.cuda.get_device_name(),
        "device_properties": str(torch.cuda.get_device_properties(0)),
        "torch": torch.__version__,
        "triton": triton.__version__,
    }
    print(json.dumps(header), flush=True)
    results = []
    if args.shape:
        m, n, k = args.shape
        torch.manual_seed(0)
        a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
        b = torch.randn((k, n), device="cuda", dtype=torch.bfloat16)
        ref = torch.mm(a, b)
        for config in selected:
            out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
            program = launch(
                a, b, out, config, args.variant, args.schedule_hint, args.auto_pipeline,
                args.num_stages, args.hygon_mllvm, args.mmac_layout, args.dot_k_width,
            )
            torch.cuda.synchronize()
            mismatch = ~torch.isclose(out, ref, atol=0.5, rtol=5e-2)
            warp_remapped = None
            if config.block_m == 256 and config.block_n == 256 and config.num_warps == 8:
                out_warp_tiles = out.reshape(
                    m // 256, 2, 128, n // 256, 4, 64
                )
                warp_remapped_tiles = torch.empty_like(out_warp_tiles)
                for warp in range(8):
                    gluon_m, gluon_n = warp // 4, warp % 4
                    vendor_m, vendor_n = warp % 2, warp // 2
                    warp_remapped_tiles[:, vendor_m, :, :, vendor_n, :] = (
                        out_warp_tiles[:, gluon_m, :, :, gluon_n, :]
                    )
                warp_remapped = warp_remapped_tiles.reshape(m, n)
                warp_remapped = int((~torch.isclose(
                    warp_remapped, ref, atol=0.5, rtol=5e-2
                )).sum())
            out_blocks = out[:256, :256].reshape(16, 16, 16, 16)
            out_blocks = out_blocks.permute(0, 2, 1, 3).reshape(256, 256).float()
            ref_blocks = ref[:256, :256].reshape(16, 16, 16, 16)
            ref_blocks = ref_blocks.permute(0, 2, 1, 3).reshape(256, 256).float()
            block_distance = (out_blocks[:, None, :] - ref_blocks[None, :, :]).abs().amax(-1)
            best_distance, best_block = block_distance.min(dim=1)
            tile_mismatches = mismatch.reshape(
                m // config.block_m, config.block_m,
                n // config.block_n, config.block_n,
            ).sum(dim=(1, 3))
            dump_artifacts(program, args.output_dir, f"shape-{m}x{n}x{k}-{args.variant}-{config.name}")
            print(json.dumps({
                "shape": [m, n, k],
                "config": config.name,
                "variant": args.variant,
                "mismatches": int(mismatch.sum()),
                "transpose_mismatches": int((~torch.isclose(
                    out, ref.T, atol=0.5, rtol=5e-2
                )).sum()) if m == n else None,
                "warp_remapped_mismatches": warp_remapped,
                "permuted_16x16_exact_blocks": int((best_distance <= 0.5).sum()),
                "permuted_16x16_best_max_abs": float(best_distance.min()),
                "permuted_16x16_mapping_head": best_block[:32].cpu().tolist(),
                "nan_count": int(torch.isnan(out).sum()),
                "mismatches_per_quadrant": mismatch.reshape(2, m // 2, 2, n // 2).sum(dim=(1, 3)).cpu().tolist(),
                "bad_tiles": int((tile_mismatches != 0).sum()),
                "tile_mismatches": tile_mismatches.cpu().tolist(),
                "max_abs": float((out.float() - ref.float()).abs().max()),
                "resources": resource_summary(program),
            }), flush=True)
        return
    if args.torch_only:
        for size in args.sizes:
            torch.manual_seed(0)
            a = torch.randn((size, size), device="cuda", dtype=torch.bfloat16)
            b = torch.randn((size, size), device="cuda", dtype=torch.bfloat16)
            out = torch.empty_like(a)
            torch_ms = torch_baseline(a, b, out, args.warmup, args.rep)
            flop = 2.0 * size**3
            result = {
                "size": size,
                "a_ptr": hex(a.data_ptr()),
                "b_ptr": hex(b.data_ptr()),
                "torch_ms": torch_ms,
                "torch_tflops": flop / (torch_ms * 1e-3) / 1e12,
            }
            results.append(result)
            print(json.dumps(result), flush=True)
        (args.output_dir / "results.json").write_text(
            json.dumps({"environment": header, "results": results}, indent=2)
        )
        return

    for size in args.sizes:
        torch.manual_seed(0)
        a = torch.randn((size, size), device="cuda", dtype=torch.bfloat16)
        b = torch.randn((size, size), device="cuda", dtype=torch.bfloat16)
        ref = torch.empty_like(a)
        transpose_b = args.variant in ("async-pipeline-tb", "register-pipeline-tb", "register-double-buffer-tb")
        torch_ms = torch_baseline(a, b, ref, args.warmup, args.rep, transpose_b)
        for config in selected:
            try:
                result = run_config(
                    size,
                    config,
                    args.variant,
                    args.schedule_hint,
                    args.auto_pipeline,
                    args.num_stages,
                    args.hygon_mllvm,
                    args.mmac_layout,
                    args.dot_k_width,
                    a,
                    b,
                    ref,
                    torch_ms,
                    args.warmup,
                    args.rep,
                    args.output_dir,
                )
            except Exception as exc:
                traceback.print_exc()
                result = {
                    "size": size,
                    "config": config.name,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            results.append(result)
            print(json.dumps(result), flush=True)
    (args.output_dir / "results.json").write_text(json.dumps({"environment": header, "results": results}, indent=2))


if __name__ == "__main__":
    main()
