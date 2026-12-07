# Copyright (c) 2026, Jingze Shi.
"""Native 128x256x16 gfx938 BF16 GEMM and its four-/eight-wave benchmark."""

import argparse
import json
import traceback
from pathlib import Path

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from gemm_hygon import (
    CONFIGS,
    _pack_bf16_pairs_marker,
    _store_acc_n_pairs,
    bench,
    launch,
    packed_mmac_tile_packed_ab,
    resource_summary,
    torch_baseline,
    two_stage_pipeline_barrier,
    wait_for_lds_reads,
    wait_for_packed_accumulator,
    zero_packed_accumulator,
)
from gfx938_packed_tiles import (
    LHS_SHARED, RHS_SHARED, fill_lhs, fill_rhs, lhs_dup_base, lhs_dup_offsets,
    lhs_lds_bases, lhs_offsets, read_lhs, read_lhs_dup, read_rhs, rhs_offsets,
)


@gluon.constexpr_function
def _packed_ab2_marker(outputs, inputs):
    packed_b = tuple(group[0] for group in inputs[1:3])
    operands = outputs[0] + inputs[0] + packed_b + inputs[3]
    return "HCU_PACKED_AB_MMAC_TILE_M8_N2 " + ", ".join(operands)


@gluon.jit
def _mma(a, b, acc, WARPS: gl.constexpr):
    if WARPS == 4:
        return packed_mmac_tile_packed_ab(a, b[0], b[1], b[2], b[3], acc, 4, 4)
    else:
        return gl.inline_asm(
            _packed_ab2_marker, ("=&v", "v", "v", "v", "v"), [a, b[0], b[1], acc], acc.type,
            is_pure=False,
        )


@gluon.jit
def _fill_tile(smem, ra, rb, a_offsets, b_offsets, N: gl.constexpr, WARPS: gl.constexpr,
               start_k, STAGE: gl.constexpr):
    if WARPS == 4:
        fill_rhs(smem, rb, b_offsets, N, 4, start_k, STAGE)
        fill_lhs(smem, ra, a_offsets, start_k, STAGE)
    else:
        rhs = smem.slice(STAGE * 4, 2, dim=0).reinterpret(rb.dtype, [256, 16], RHS_SHARED)
        lhs = smem.slice(STAGE * 4 + 2, 2, dim=0).reinterpret(ra.dtype, [16, 256], LHS_SHARED)
        gl.amd.cdna4.buffer.load_to_shared(rhs, rb, b_offsets, soffset=start_k * N)
        gl.amd.cdna4.buffer.load_to_shared(lhs, ra, a_offsets, soffset=start_k)
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _read_lhs(addr0, addr3, WARPS: gl.constexpr, OFFSET: gl.constexpr = 0):
    if WARPS == 4:
        return read_lhs(addr0, addr3, OFFSET)
    else:
        return read_lhs_dup(addr0, OFFSET)


PACK_N2 = gl.constexpr(",".join(["=v"] * 32 + [str(i) for i in range(32)] + ["v"] * 32))


@gluon.jit
def _store_output(acc, c_ptr, tile_m, tile_n, N: gl.constexpr, WARPS: gl.constexpr):
    even, odd = acc.reshape([128, 128, 2]).split()
    if WARPS == 4:
        _store_acc_n_pairs(even, odd, c_ptr, tile_m, tile_n, N, 128, 256)
    else:
        layout: gl.constexpr = even.type.layout
        t: gl.constexpr = gl.distributed_type(gl.uint32, [128, 128], layout)
        packed = gl.inline_asm(_pack_bf16_pairs_marker, PACK_N2, [even, odd], t, is_pure=False)
        m = gl.arange(0, 128, layout=gl.SliceLayout(1, layout))
        n = gl.arange(0, 128, layout=gl.SliceLayout(0, layout))
        off = (tile_m * 128 + m[:, None]) * (N // 2) + tile_n * 128 + n[None, :]
        gl.amd.cdna3.buffer_store(packed, c_ptr.to(gl.pointer_type(gl.uint32)), off)


@gluon.jit
def packed_narrow_gemm(a_ptr, b_ptr, c_ptr, N: gl.constexpr, STAGES: gl.constexpr,
                       WARPS: gl.constexpr, UNROLL: gl.constexpr, SPLIT_JOIN: gl.constexpr = False):
    tile_m, tile_n = gl.program_id(0), gl.program_id(1)
    if WARPS == 4:
        acc_layout: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[4, 0], [8, 0], [0, 1], [0, 32], [0, 64], [16, 0], [32, 0]],
            lane_bases=[[0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0]],
            warp_bases=[[0, 128], [64, 0]], block_bases=[], shape=[128, 256],
        )
    else:
        acc_layout: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[4, 0], [8, 0], [0, 1], [0, 32], [0, 64], [16, 0]],
            lane_bases=[[0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0]],
            warp_bases=[[0, 128], [32, 0], [64, 0]], block_bases=[], shape=[128, 256],
        )
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    # Each unit is 4 KiB. A stage uses two RHS units and one LHS unit.
    # The last unit backs the overlaid DTL view of the final LHS unit.
    UNITS: gl.constexpr = 3 if WARPS == 4 else 4
    BYTES: gl.constexpr = UNITS * 4096
    smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES * UNITS + (1 if WARPS == 4 else 0), 2048], flat)
    ra = gl.amd.cdna4.buffer.make_buffer_descriptor(a_ptr, N * N * 2)
    rb = gl.amd.cdna4.buffer.make_buffer_descriptor(b_ptr, N * N * 2)
    a_offsets = lhs_offsets(N, tile_m) if WARPS == 4 else lhs_dup_offsets(N, tile_m)
    b_offsets = rhs_offsets(N, WARPS, tile_n)
    for stage in gl.static_range(STAGES):
        _fill_tile(smem, ra, rb, a_offsets, b_offsets, N, WARPS, stage * 16, stage)
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    rhs_base = smem.index(0)
    if WARPS == 4:
        addr0, addr3 = lhs_lds_bases(smem.index(2))
    else:
        addr0 = lhs_dup_base(smem.index(2))
        addr3 = addr0
    curr_a = read_rhs(rhs_base, WARPS)
    curr_b = _read_lhs(addr0, addr3, WARPS)
    wait_for_lds_reads()
    gl.barrier()

    acc = zero_packed_accumulator([128, 256], acc_layout)
    gl.static_assert(UNROLL % STAGES == 0 and (N // 16 - STAGES) % UNROLL == 0)
    for group in range((N // 16 - STAGES) // UNROLL):
        for step in gl.static_range(UNROLL):
            next_a = read_rhs(rhs_base, WARPS, ((step + 1) % STAGES) * BYTES)
            next_b = _read_lhs(addr0, addr3, WARPS, ((step + 1) % STAGES) * BYTES)
            start_k = (group * UNROLL + step + STAGES) * 16
            _fill_tile(smem, ra, rb, a_offsets, b_offsets, N, WARPS, start_k, step % STAGES)
            if STAGES == 4:
                # Three VM instructions per K tile. Keep the newest two
                # tiles pending, preserving ready data at distance one.
                if WARPS == 4:
                    gl.inline_asm(
                        ("; hcu.split_wave_join_narrow4\n" if SPLIT_JOIN else "")
                        + "s_waitcnt lgkmcnt(8)\ns_waitcnt vmcnt(6)\ns_barrier", (), [], is_pure=False,
                    )
                else:
                    gl.inline_asm(
                        ("; hcu.split_wave_join_narrow8\n" if SPLIT_JOIN else "")
                        + "s_waitcnt vmcnt(4) lgkmcnt(6)\ns_barrier", (), [], is_pure=False,
                    )
            acc = _mma(curr_a, curr_b, acc, WARPS)
            if STAGES == 2:
                two_stage_pipeline_barrier()
            curr_a, curr_b = next_a, next_b
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    for stage in gl.static_range(STAGES):
        a = read_rhs(rhs_base, WARPS, stage * BYTES)
        b = _read_lhs(addr0, addr3, WARPS, stage * BYTES)
        wait_for_lds_reads()
        acc = _mma(a, b, acc, WARPS)
    wait_for_packed_accumulator(acc)
    _store_output(acc, c_ptr, tile_m, tile_n, N, WARPS)


def main():
    from hcu_wave_join_replay import replay, split_join

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sizes", nargs="+", type=int, default=[4096])
    cli.add_argument("--stages", nargs="+", type=int, choices=(2, 4), default=[2, 4])
    cli.add_argument("--warps", type=int, choices=(4, 8), default=4)
    cli.add_argument("--unroll", type=int)
    cli.add_argument("--split", action="store_true", help="replay the S4 split join")
    cli.add_argument("--native-split", action="store_true", help="lower the split join in the backend")
    cli.add_argument("--sweep-small", action="store_true", help="screen both warp counts and exact unrolls on 1024")
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--no-control", action="store_true")
    cli.add_argument("--profile-stage", type=int, choices=(2, 4))
    args = cli.parse_args()
    if (args.split or args.native_split) and (args.stages != [4] or args.profile_stage not in (None, 4)):
        cli.error("a split join requires the four-stage kernel")
    if args.split and args.native_split:
        cli.error("--split and --native-split are mutually exclusive")
    if args.sweep_small and (args.sizes != [1024] or args.profile_stage):
        cli.error("--sweep-small requires --sizes 1024 and no profiler mode")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    control_cfg = next(c for c in CONFIGS if c.name == "m256n256k16w8x4y2")
    records = []
    for n in args.sizes:
        assert n % 256 == 0
        torch.manual_seed(0)
        a = torch.randn((n, n), dtype=torch.bfloat16, device="cuda")
        b = torch.randn_like(a)
        ref = torch.empty_like(a)
        out = torch.empty_like(a)
        if args.profile_stage:
            torch.mm(a, b, out=ref)
            torch_ms = None
        else:
            torch_ms = torch_baseline(a, b, ref, 30, 80)
        modes = [(f"narrow_s{s}", s, args.warps, args.unroll or s, args.split) for s in args.stages]
        if args.sweep_small:
            modes = [
                ("narrow_s4", 4, w, u, s)
                for w in (4, 8) for u in (4, 12, 20) for s in (False, True)
            ]
        if not args.no_control:
            modes.insert(0, ("production", 0, 8, 0, False))
        if args.profile_stage:
            stage = args.profile_stage
            modes = [(f"narrow_s{stage}", stage, args.warps, args.unroll or stage, args.split)]
        for name, stages, warps, unroll, use_split in modes:
            grid = (n // 128, n // 256)

            def run():
                if stages:
                    return packed_narrow_gemm[grid](
                        a, b, out, n, stages, warps, unroll, args.native_split, num_warps=warps,
                    )
                return launch(a, b, out, control_cfg, "explicit-ring4-packed-pipeline")

            row = {"size": n, "mode": name, "warps": warps, "unroll": unroll,
                   "split": use_split or (args.native_split and stages > 0)}
            try:
                out.fill_(float("nan"))
                prog = run()
                torch.cuda.synchronize()
                for ext in ("amdgcn", "llir", "ttgir"):
                    (args.output_dir / f"s{n}-{name}-w{warps}-u{unroll}.{ext}").write_text(prog.asm[ext])
                torch.testing.assert_close(out, ref, atol=0.5, rtol=5e-2)
                if use_split and stages:
                    if warps == 4:
                        text = split_join(prog.asm["amdgcn"], "split", wave_bit=7, vm_wait=6)
                    else:
                        asm = prog.asm["amdgcn"].replace(
                            "s_waitcnt vmcnt(4) lgkmcnt(6)", "s_waitcnt lgkmcnt(6)\n\ts_waitcnt vmcnt(4)",
                        )
                        text = split_join(asm, "split", lgkm_wait=6, mmac_per_tile=16)
                    prog = replay(prog, text, args.output_dir / f"s{n}-{name}-w{warps}-u{unroll}-split")
                    fn = prog[(*grid, 1)]

                    def run():
                        return fn(a, b, out)

                    out.fill_(float("nan"))
                    run()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(out, ref, atol=0.5, rtol=5e-2)
                    row["mode"] += "_split"
                if args.profile_stage:
                    for _ in range(30):
                        run()
                    torch.cuda.synchronize()
                else:
                    ms = bench(run, 30, 80)
                    row.update(
                        torch_ms=torch_ms, gluon_ms=ms, speedup_vs_torch=torch_ms / ms,
                        gluon_tflops=2 * n**3 / (ms * 1e9), resources=resource_summary(prog),
                    )
            except Exception as exc:
                traceback.print_exc()
                row["error"] = str(exc)
            records.append(row)
            print(json.dumps(row), flush=True)
            (args.output_dir / "results.json").write_text(json.dumps(records, indent=2))
    assert all("error" not in row for row in records), "at least one kernel failed"


if __name__ == "__main__":
    main()
