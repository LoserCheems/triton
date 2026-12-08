"""Compare gfx938 packed GEMM CTA join placement with a zero-edit replay."""

import argparse
import hashlib
import json
import os
import re
from copy import copy
from pathlib import Path

import torch
from triton.backends.amd.compiler import _assemble_hygon_hsaco, _get_target_triple
from triton.compiler.compiler import CompiledKernel

from gemm_hygon import CONFIGS, bench, launch, resource_summary, torch_baseline


def reorder_refill(loop, mode):
    """Change issue order within each four-stage ring refill."""
    lds = re.compile(r"^[ \t]*ds_read_(?:m32x16_b16_alt|b64) [^\n]*\n", re.M)
    raw = re.compile(r"^[ \t]*buffer_load_dwordx4 v\d+, [^\n]* offen lds[ \t]*\n", re.M)
    waits = list(re.finditer(r"^[ \t]*s_waitcnt lgkmcnt\(8\)[ \t]*$", loop, re.M))
    if len(waits) != 4:
        raise ValueError("expected four refill groups")
    for i in reversed(range(4)):
        start = waits[i - 1].end() if i else 0
        end = waits[i].start()
        group = loop[start:end]
        reads, loads = list(lds.finditer(group)), list(raw.finditer(group))
        if len(reads) != 8 or len(loads) != 1 or loads[0].start() < reads[-1].end():
            raise ValueError("unexpected refill issue order")
        if mode == "split-lds-b64-first":
            if any("m32x16" not in r[0] for r in reads[:4]) or any("b64" not in r[0] for r in reads[4:]):
                raise ValueError("unexpected LDS read order")
            order = [*reads[4:], *reads[:4]]
            for dest, src in reversed(list(zip(reads, order))):
                group = group[:dest.start()] + src[0] + group[dest.end():]
        else:
            load = loads[0]
            pos = reads[0 if mode == "split-raw-ahead" else 4].start()
            # m0 must be unchanged for the moved raw copy.
            if re.search(r"\bm0\b|\b(?:s_barrier|s_waitcnt)\b", group[pos:load.start()]):
                raise ValueError("cannot move the raw refill across an m0 change or wait")
            group = group[:pos] + load[0] + group[pos:load.start()] + group[load.end():]
        loop = loop[:start] + group + loop[end:]
    return loop


def split_join(asm, mode, *, wave_bit=8, vm_wait=4, lgkm_wait=8, mmac_per_tile=32):
    """Change the position, not the number, of dynamic CTA joins per wave."""
    use_vcc = mode.endswith("-vcc")
    if use_vcc:
        mode = mode.removesuffix("-vcc")
    head = asm.index(".LBB0_1:")
    branch = asm.index("s_cbranch_scc1 .LBB0_1", head)
    tail = asm.index("\n", branch) + 1
    prologue, loop, epilogue = asm[:head], asm[head:tail], asm[tail:]
    if mode in ("split-raw-ahead", "split-raw-mid", "split-lds-b64-first"):
        loop = reorder_refill(loop, mode)
        mode = "split"
    if use_vcc and re.search(
        r"^\s+(?:v_cndmask|v_cmp|v_(?:add|sub).*_co|v_addc|v_subb)|\bvcc(?:_(?:lo|hi))?\b",
        loop + epilogue.partition(".amdhsa_kernel")[0], re.M,
    ):
        raise ValueError("VCC may be live after the loop entry")
    # The pre-existing lane-0 read of the linear workitem id has bit 8 set on
    # the upper four waves. Refuse replay if codegen reused that register.
    workitem = list(re.finditer(r"^\s*v_readfirstlane_b32 (s\d+), v0\s*$", prologue, re.M))
    if len(workitem) != 1:
        raise ValueError("expected exactly one live scalar workitem-id source")
    read = workitem[0]
    reg = read[1]
    uses = re.compile(rf"^\s*\w+\s+{reg}\s*,", re.M)
    writes = [
        m[0] for m in uses.finditer(asm[read.end():tail])
        if not re.match(r"\s*s_(?:cmp|bitcmp)", m[0])
    ]
    # Reject a paired scalar write that could also overwrite this register.
    reg_id = int(reg[1:])
    pairs = re.finditer(r"^\s*\w+\s+s\[(\d+):(\d+)\]\s*,", asm[read.end():tail], re.M)
    if writes or any(int(m[1]) <= reg_id <= int(m[2]) for m in pairs):
        raise ValueError(f"workitem-id register {reg} was overwritten")
    loop_dispatch = mode.startswith("duplicate")
    priority = mode.endswith("-prio")
    phase = {
        "split-flip": 0, "split-alternate": 1, "split-pair": 2, "split-triplet": 3, "split-quad": 4,
    }.get(mode)
    late_mmac = {"split-at8": 8, "split-at16": 16, "split-at24": 24}.get(mode, 32)
    predicate = {
        "split": f"s_bitcmp1_b32 {reg}, {wave_bit}",
        "split-prio": f"s_bitcmp1_b32 {reg}, 8",
        "split-setup-late": f"s_bitcmp1_b32 {reg}, 8",
        "split-setup-ahead": f"s_bitcmp1_b32 {reg}, 8",
        "split-hoist-scc": f"s_bitcmp1_b32 {reg}, 8",
        "split-share-scc": f"s_bitcmp1_b32 {reg}, 8",
        "split-at8": f"s_bitcmp1_b32 {reg}, 8",
        "split-at16": f"s_bitcmp1_b32 {reg}, 8",
        "split-at24": f"s_bitcmp1_b32 {reg}, 8",
        "split-bit7": f"s_bitcmp1_b32 {reg}, 7",
        "split-bit6": f"s_bitcmp1_b32 {reg}, 6",
        "split-late2": f"s_cmp_ge_u32 {reg}, 384",
        "split-late6": f"s_cmp_ge_u32 {reg}, 128",
        "all-late": None,
        "duplicate": None,
        "duplicate-prio": None,
    }["split" if phase is not None else mode]
    join = re.compile(
        rf"^\s*s_waitcnt lgkmcnt\({lgkm_wait}\)\s*\n\s*s_waitcnt vmcnt\({vm_wait}\)\s*\n\s*s_barrier\s*$",
        re.M,
    )
    mmac = re.compile(r"^\s*v_mmac_f32_16x16x16_bf16 [^\n]+$", re.M)
    joins = list(join.finditer(loop))
    if len(joins) not in (4, 8, 12, 16, 20, 24, 28, 32, 36):
        raise ValueError(f"unexpected number of joins: {len(joins)}")
    early = loop
    for i in range(len(joins) - 1, -1, -1):
        j = joins[i]
        next_join = joins[i + 1].start() if i + 1 < len(joins) else len(loop)
        ops = list(mmac.finditer(loop, j.end(), next_join))
        if len(ops) != mmac_per_tile:
            raise ValueError(f"stage {i} does not have {mmac_per_tile} MMACs")
        begin = f"\n\ts_waitcnt lgkmcnt({lgkm_wait})"
        end = f"\n\ts_waitcnt vmcnt({vm_wait})\n\ts_barrier"
        if predicate is not None:
            flipped = phase == 0 or (phase is not None and i // phase % 2 != 0)
            early_scc, late_scc = (0, 1) if flipped else (1, 0)
            branch_early = f"{predicate}\n\ts_cbranch_scc{early_scc}" if not use_vcc else "s_cbranch_vccnz"
            branch_late = f"{predicate}\n\ts_cbranch_scc{late_scc}" if not use_vcc else "s_cbranch_vccz"
            if mode == "split-share-scc":
                branch_late = "s_cbranch_scc0"
            begin += (
                f"\n\t{branch_early} .Lmmac_{i}\n\ts_waitcnt vmcnt({vm_wait})\n"
                f"\ts_barrier\n.Lmmac_{i}:"
            )
            end = f"\n\t{branch_late} .Ljoined_{i}" + end + f"\n.Ljoined_{i}:"
        setup = ""
        mma_start = j.end()
        hoisted = ""
        if mode in ("split-hoist-scc", "split-share-scc"):
            mma_start = ops[0].start()
            gap = loop[j.end():mma_start]
            writes_scc = re.compile(r"^[ \t]*s_(?:add|sub)_i32 s\d+, [^\n]+\n", re.M)
            new_gap = writes_scc.sub("", gap)
            kept = re.findall(r"^[ \t]*([sv]_\w+)\b", new_gap, re.M)
            if any(op not in ("v_add_u32_e32", "v_subrev_u32_e32", "v_mov_b32_e32", "s_mov_b32") for op in kept):
                raise ValueError(f"unexpected SCC use in address setup: {kept}")
            hoisted = "".join(writes_scc.findall(gap))
            begin += new_gap
        elif mode in ("split-setup-late", "split-setup-ahead"):
            mma_start = ops[0].start()
            setup = loop[j.end():mma_start]
            insts = [
                line.strip() for line in setup.splitlines()
                if re.match(r"\s+[sv]_", line)
            ]
            if any(not line.startswith(("v_add_u32", "v_subrev_u32", "v_mov_b32", "s_mov_b32 m0,", "s_add_i32"))
                   for line in insts):
                raise ValueError(f"unexpected instruction in pre-MMAC address setup: {insts}")
            if mode == "split-setup-ahead":
                hoisted = "".join(f"\t{line}\n" for line in insts)
                # Keep non-instruction lines in the original position.
                begin += "\n" + "\n".join(
                    line for line in setup.splitlines() if not re.match(r"\s+[sv]_", line)
                ) + "\n"
                setup = ""
        first, last = ops[0].end(), ops[min(late_mmac, mmac_per_tile) - 1].end()
        first_prio = "\n\ts_setprio 1" if priority else ""
        last_prio = "\n\ts_setprio 0" if priority else ""
        loop = (loop[:j.start()] + "\n" + hoisted + begin + loop[mma_start:first] + first_prio
                + loop[first:last] + last_prio + end + setup + loop[last:])
        if loop_dispatch and priority:
            early = early[:first] + first_prio + early[first:last] + last_prio + early[last:]
    if loop_dispatch:
        # Vendor structure: select a whole loop once per wave, so there is
        # no extra scalar branch adjacent to every steady-state MMAC.
        if len(re.findall(r"\bs_cbranch", early)) != 1:
            raise ValueError("unexpected additional control flow in early loop")
        late = re.sub(r"^\.Ltmp\d+:\s*\n", "", loop, flags=re.M).replace(".LBB0_1", ".Lwave_late")
        dispatch = f"\ts_bitcmp1_b32 {reg}, 8\n\ts_cbranch_scc1 .Lwave_late\n"
        return prologue + dispatch + early + "\ts_branch .Lwave_done\n" + late + ".Lwave_done:\n" + epilogue
    if use_vcc:
        prologue += f"\ts_bitcmp1_b32 {reg}, 8\n\ts_cselect_b64 vcc, -1, 0\n"
    return prologue + loop + epilogue


def reorder_mmac(asm, mode):
    """Reorder independent accumulator updates inside a split-join window."""
    instruction = re.compile(
        r"^[ \t]*v_mmac_f32_16x16x16_bf16 v\[(\d+):\d+\], [^\n]+$", re.M,
    )
    order = {
        "mmac-n-fast": sorted(range(32), key=lambda i: (i % 8, i // 8)),
        "mmac-m2n": sorted(range(32), key=lambda i: (i % 8 // 2, i // 8, i % 2)),
        "mmac-n2m": sorted(range(32), key=lambda i: (i // 16, i % 8, i // 8)),
        "mmac-serpentine": sorted(range(32), key=lambda i: (i // 8, i % 8 if i // 8 % 2 == 0 else -(i % 8))),
    }[mode]
    for stage in range(4):
        start = asm.index(f".Lmmac_{stage}:")
        end = asm.index(f".Ljoined_{stage}:", start)
        ops = list(instruction.finditer(asm, start, end))
        if len(ops) != 32 or len({int(op[1]) for op in ops}) != 32:
            raise ValueError("expected 32 independent MMAC accumulator updates")
        for i in reversed(range(32)):
            dst, src = ops[i], ops[order[i]]
            asm = asm[:dst.start()] + src[0] + asm[dst.end():]
    return asm


def replay(program, text, path):
    asm_path = path.with_suffix(".amdgcn")
    binary_path = path.with_suffix(".hsaco")
    asm_path.write_text(text)
    binary = _assemble_hygon_hsaco(text, _get_target_triple(program.metadata.target.arch))
    binary_path.write_bytes(binary)
    files = dict(program.metadata_group)
    for key in files:
        if key.endswith(".amdgcn"):
            files[key] = str(asm_path)
        elif key.endswith(".hsaco"):
            files[key] = str(binary_path)
    src = copy(program.src)
    src.signature = {k: v for k, v in src.signature.items() if v != "constexpr"}
    return CompiledKernel(src, files, hashlib.sha256(binary).hexdigest())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", required=True, type=Path)
    cli.add_argument("--sizes", nargs="+", type=int, default=[1024, 2048, 4096])
    cli.add_argument(
        "--mode", action="append",
        choices=("identity", "split", "split-bit7", "split-bit6", "split-late2", "split-late6",
                 "all-late", "split-prio", "split-setup-late", "split-setup-ahead", "split-hoist-scc", "split-share-scc",
                 "split-raw-ahead", "split-raw-mid", "split-lds-b64-first", "split-at8", "split-at16", "split-at24",
                 "duplicate", "duplicate-prio", "split-vcc", "split-at8-vcc", "split-at16-vcc",
                 "split-at24-vcc", "mmac-n-fast", "mmac-m2n", "mmac-n2m", "mmac-serpentine",
                 "split-flip", "split-alternate", "split-pair", "split-triplet", "split-quad",
                 "loop-align64", "loop-align128", "loop-align256", "loop-shift4", "loop-shift16"),
    )
    cli.add_argument("--profile", action="store_true", help="launch verified replay without timing")
    cli.add_argument(
        "--loop-offset", type=int, action="append", default=[],
        help="byte offset from a 64-byte loop entry alignment",
    )
    args = cli.parse_args()
    if any(offset < 0 or offset >= 64 or offset % 4 != 0 for offset in args.loop_offset):
        cli.error("--loop-offset requires a multiple of four in [0, 64)")
    if os.getenv("GFX938_GEMM_RING_RESIDENCY", "0") != "0":
        raise ValueError("replay requires the production ring4 kernel")
    if 8192 in args.sizes:
        raise ValueError("8192 uses the two-stage production kernel; measure it separately")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = next(c for c in CONFIGS if c.name == "m256n256k16w8x4y2")
    results = []
    for n in args.sizes:
        torch.manual_seed(0)
        a = torch.randn((n, n), device="cuda", dtype=torch.bfloat16)
        b = torch.randn_like(a)
        c = torch.empty_like(a)
        ref = torch.empty_like(a)
        base = launch(a, b, c, cfg, "explicit-ring4-packed-pipeline", split_wave_join=False)
        if args.profile:
            torch.mm(a, b, out=ref)
            torch_ms = None
        else:
            torch_ms = torch_baseline(a, b, ref, 30, 80)
        torch.testing.assert_close(c, ref, atol=0.5, rtol=5e-2)
        modes = (args.mode or (["split"] if args.loop_offset else ["identity", "split"])) + [
            f"loop-offset{offset}" for offset in args.loop_offset
        ]
        for mode in modes:
            original = base.asm["amdgcn"]
            if mode == "identity":
                text = original
            elif mode.startswith("mmac-"):
                text = reorder_mmac(split_join(original, "split"), mode)
            elif mode.startswith("loop-"):
                # Padding is before the backedge target, so steady-state
                # instructions and branch count are unchanged.
                if mode.startswith("loop-offset"):
                    offset = int(mode.removeprefix("loop-offset"))
                    prefix = "\t.p2align 6\n" + "\ts_nop 0\n" * (offset // 4)
                else:
                    prefix = {
                        "loop-align64": "\t.p2align 6\n",
                        "loop-align128": "\t.p2align 7\n",
                        "loop-align256": "\t.p2align 8\n",
                        "loop-shift4": "\ts_nop 0\n",
                        "loop-shift16": "\ts_nop 0\n" * 4,
                    }[mode]
                text = split_join(original, "split").replace(".LBB0_1:", prefix + ".LBB0_1:", 1)
            else:
                text = split_join(original, mode)
            prog = replay(base, text, args.output_dir / f"s{n}-{mode}")
            fn = prog[(n // cfg.block_m, n // cfg.block_n, 1)]
            c.fill_(float("nan"))
            fn(a, b, c)
            torch.cuda.synchronize()
            torch.testing.assert_close(c, ref, atol=0.5, rtol=5e-2)
            if args.profile:
                for _ in range(32):
                    fn(a, b, c)
                torch.cuda.synchronize()
                continue
            ms = bench(lambda: fn(a, b, c), 30, 80)
            result = {
                "size": n, "mode": mode, "gluon_ms": ms, "torch_ms": torch_ms,
                "speedup_vs_torch": torch_ms / ms, "gluon_tflops": 2 * n**3 / ms / 1e9,
                "resources": resource_summary(prog),
            }
            print(json.dumps(result), flush=True)
            results.append(result)
            (args.output_dir / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
