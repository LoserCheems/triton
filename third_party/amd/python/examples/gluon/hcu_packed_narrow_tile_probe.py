# Copyright (c) 2026, Jingze Shi.
"""Measure physical m0 copy permutations for a native packed 128x256 tile."""

import argparse
import json
from pathlib import Path

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from gemm_hygon import wait_for_lds_reads
from gfx938_packed_tiles import (
    LHS_SHARED, RHS_SHARED, fill_lhs, fill_rhs, lhs_dup_base, lhs_dup_offsets,
    lhs_lds_bases, lhs_offsets, read_lhs, read_lhs_dup, read_rhs, rhs_offsets,
)


@gluon.jit
def dtl_tags(src, out, WARPS: gl.constexpr, RHS: gl.constexpr, LDS_BASE: gl.constexpr = 0):
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    copy: gl.constexpr = gl.BlockedLayout([8], [64], [WARPS], [0])
    if RHS:
        shape: gl.constexpr = [256, 16]
        shared: gl.constexpr = RHS_SHARED
    else:
        shape: gl.constexpr = [16, 256]
        shared: gl.constexpr = LHS_SHARED
    WORDS: gl.constexpr = 16384 if LDS_BASE else 8192
    smem = gl.allocate_shared_memory(gl.uint16, [WORDS], flat)
    smem.store(gl.full([WORDS], 65535, gl.uint16, copy))
    gl.barrier()
    tile = smem.slice(LDS_BASE, 4096).reinterpret(gl.uint16, shape, shared)
    col = gl.arange(0, 4096, layout=copy).reshape(shape)
    desc = gl.amd.cdna4.buffer.make_buffer_descriptor(src, 8192)
    gl.amd.cdna4.buffer.load_to_shared(tile, desc, col)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    gl.amd.cdna3.buffer_store(smem.load(copy), out, gl.arange(0, WORDS, layout=copy))


@gluon.jit
def packed_tile_tags(src_lhs, src_rhs, lhs_out, rhs_out, flat_out, WARPS: gl.constexpr, DUP_LHS: gl.constexpr = False):
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    copy: gl.constexpr = gl.BlockedLayout([8], [64], [WARPS], [0])
    smem = gl.allocate_shared_memory(gl.uint16, [4, 2048], flat)
    for i in gl.static_range(4):
        smem.index(i).store(gl.full([2048], 65535, gl.uint16, copy))
    gl.barrier()
    rb = gl.amd.cdna4.buffer.make_buffer_descriptor(src_rhs, 8192)
    fill_rhs(smem, rb, rhs_offsets(256, WARPS, 0), 256, WARPS, 0)
    if WARPS == 4:
        ra = gl.amd.cdna4.buffer.make_buffer_descriptor(src_lhs, 4096)
        fill_lhs(smem, ra, lhs_offsets(16, 0), 0)
    elif DUP_LHS:
        ra = gl.amd.cdna4.buffer.make_buffer_descriptor(src_lhs, 4096)
        dest = smem.slice(2, 2, dim=0).reinterpret(gl.uint16, [16, 256], LHS_SHARED)
        gl.amd.cdna4.buffer.load_to_shared(dest, ra, lhs_dup_offsets(16, 0))
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    if WARPS == 4:
        addr0, addr3 = lhs_lds_bases(smem.index(2))
        lhs = read_lhs(addr0, addr3)
        wait_for_lds_reads()
        t = gl.arange(0, 256, layout=gl.BlockedLayout([1], [64], [4], [0]))
        for j in gl.static_range(4):
            gl.amd.cdna3.buffer_store(lhs[j], lhs_out, j * 256 + t)
    elif DUP_LHS:
        lhs = read_lhs_dup(lhs_dup_base(smem.index(2)))
        wait_for_lds_reads()
        t = gl.arange(0, 512, layout=gl.BlockedLayout([1], [64], [8], [0]))
        for j in gl.static_range(2):
            gl.amd.cdna3.buffer_store(lhs[j], lhs_out, j * 512 + t)
    rhs = read_rhs(smem.index(0), WARPS)
    wait_for_lds_reads()
    rhs_i = gl.arange(0, 64 * WARPS * 16, layout=gl.BlockedLayout([16], [64], [WARPS], [0]))
    gl.amd.cdna3.buffer_store(rhs, rhs_out, rhs_i)
    for i in gl.static_range(4):
        gl.amd.cdna3.buffer_store(smem.index(i).load(copy), flat_out, gl.arange(0, 2048, layout=copy) + i * 2048)


def lhs_tag_from_copy(copy_id):
    lane, warp, vec = copy_id // 8 % 64, copy_id // 512, copy_id % 8
    m = (lane & 7) // 2 + (lane // 8) * 32 + warp * 4
    return m * 16 + (lane & 1) * 8 + vec


def compact_lhs(full, narrow):
    assert sorted(full[:4096]) == list(range(4096))
    assert sorted(narrow[:2048]) == list(range(2048))
    assert full[4096:] == [65535] * 4096 and narrow[2048:] == [65535] * 6144
    lhs_full = [lhs_tag_from_copy(copy_id) for copy_id in full[:4096]]
    cut = {i for i in range(4096) if lhs_full[i] >= 128 * 16}
    compact_bits = [bit for bit in range(12) if all(bool(i & (1 << bit)) == (i in cut) for i in range(4096))]
    logical = [
        (((i // 8 % 64) & 7) // 2 + ((i // 8 % 64) // 8) * 16 + (i // 512) * 4) * 16
        + ((i // 8) & 1) * 8 + i % 8 for i in narrow[:2048]
    ]
    for m in range(128):
        warp = m // 4 % 4
        for k in range(16):
            physical = warp * 512 + ((m % 4) * 16 + (m // 16) * 64 + warp * 8 + k) % 512
            assert logical[physical] == m * 16 + k
    return {
        "candidate_drop_bits": compact_bits,
        "lhs_compact_address_words_verified": 2048,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, required=True)
    args = cli.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    src = torch.arange(4096, device="cuda", dtype=torch.int32).to(torch.uint16)
    out = torch.empty((8192,), device="cuda", dtype=torch.uint16)
    maps = {}
    for rhs in (False, True):
        operand = "rhs" if rhs else "lhs"
        for warps in (4, 8):
            name = f"{operand}{warps}"
            program = dtl_tags[(1,)](src, out, warps, rhs, num_warps=warps)
            maps[name] = out.cpu().tolist()
            for ext in ("amdgcn", "llir", "ttgir"):
                (args.output_dir / f"{name}.{ext}").write_text(program.asm[ext])
    (args.output_dir / "physical_tags.json").write_text(json.dumps(maps))
    report = compact_lhs(maps["lhs8"], maps["lhs4"])
    assert maps["rhs4"][2048:] == [65535] * 6144
    assert sorted(maps["rhs8"][:4096]) == list(range(4096))
    report["rhs_first_half_matches"] = maps["rhs4"][:2048] == maps["rhs8"][:2048]
    report["rhs_second_half_matches"] = [tag + 2048 for tag in maps["rhs4"][:2048]] == maps["rhs8"][2048:4096]
    src_lhs = src[:2048]
    n = torch.arange(256, device="cuda", dtype=torch.int32)[None, :]
    k = torch.arange(16, device="cuda", dtype=torch.int32)[:, None]
    src_rhs = (n * 16 + k).to(torch.uint16).contiguous()
    out_lhs = torch.empty((1024,), device="cuda", dtype=torch.uint64)
    out_rhs = torch.empty((8192,), device="cuda", dtype=torch.uint32)
    results = {}
    for warps in (8, 4):
        program = packed_tile_tags[(1,)](src_lhs, src_rhs, out_lhs, out_rhs, out, warps, num_warps=warps)
        results[warps] = out_rhs.cpu().tolist()[:warps * 1024]
        (args.output_dir / f"packed{warps}.amdgcn").write_text(program.asm["amdgcn"])
        (args.output_dir / f"packed{warps}.llir").write_text(program.asm["llir"])
    packed = out_lhs.cpu().tolist()
    for j in range(4):
        for t in range(256):
            m = (t // 128) * 64 + (t % 16) + j * 16
            k0 = (t % 64 // 16) * 4
            expect = sum((m * 16 + k0 + i) << (16 * i) for i in range(4))
            assert packed[j * 256 + t] == expect, (j, t, packed[j * 256 + t], expect)
    assert results[4] == results[8][:4096]
    for warp in range(4):
        tags = results[4][warp * 1024:(warp + 1) * 1024]
        values = sorted(t for q in tags for t in (q & 65535, q >> 16))
        begin = (warp % 2) * 2048
        assert values == list(range(begin, begin + 2048))
    assert out.cpu().tolist()[6144:] == [65535] * 2048
    report.update(lhs_packed_tags_verified=4096, rhs_packed_tags_verified=8192, guard_words_verified=2048)
    dup = packed_tile_tags[(1,)](src_lhs, src_rhs, out_lhs, out_rhs, out, 8, True, num_warps=8)
    (args.output_dir / "packed_dup8.amdgcn").write_text(dup.asm["amdgcn"])
    (args.output_dir / "packed_dup8.llir").write_text(dup.asm["llir"])
    dup_lhs = out_lhs.cpu().tolist()
    for j in range(2):
        for t in range(512):
            m = (t // 128) * 32 + t % 16 + j * 16
            k0 = (t % 64 // 16) * 4
            expect = sum((m * 16 + k0 + i) << (16 * i) for i in range(4))
            assert dup_lhs[j * 512 + t] == expect, (j, t)
    assert out_rhs.cpu().tolist() == results[8]
    report["lhs_duplicated_eight_wave_tags_verified"] = 4096
    (args.output_dir / "results.json").write_text(json.dumps(report))
    print(json.dumps({key: val for key, val in report.items() if key not in ("lhs_source_offsets", "lhs_expected_reads")}))


if __name__ == "__main__":
    main()
