# Copyright (c) 2026, Jingze Shi.
"""Fold gfx938 U36 structured DTL offsets after checking the exact ISA."""

import argparse
import json
import os
from pathlib import Path

import torch
from triton.backends.amd.gfx938_gemm_schedule import fold_hygon_dtl_offsets

from gemm_hygon import CONFIGS, bench, launch, resource_summary, torch_baseline
from hcu_wave_join_replay import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold-group", nargs="+", type=int, choices=(4, 12, 36), default=[36])
    parser.add_argument("--profile", choices=("torch", "identity", "fold36"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    n = 4096
    torch.manual_seed(0)
    a = torch.randn((n, n), device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    out, ref = torch.empty_like(a), torch.empty_like(a)
    if args.profile:
        torch.mm(a, b, out=ref)
        if args.profile == "torch":
            for _ in range(30):
                torch.mm(a, b, out=ref)
            torch.cuda.synchronize()
            return
    else:
        torch_ms = torch_baseline(a, b, ref, 50, 100)
    cfg = next(c for c in CONFIGS if c.name == "m256n256k16w8x4y2")
    # Replay always starts from the unmodified address chain.
    os.environ["GFX938_GEMM_DTL_IMMEDIATE"] = "0"
    program = launch(a, b, out, cfg, "explicit-ring4-packed-pipeline")
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, atol=0.5, rtol=5e-2)
    asm = program.asm["amdgcn"]
    rows = []
    variants = [("identity", asm)] + [(f"fold{group}", fold_hygon_dtl_offsets(asm, group)) for group in args.fold_group]
    if args.profile:
        variants = [(name, isa) for name, isa in variants if name == args.profile]
        assert len(variants) == 1
    for name, isa in variants:
        binary = replay(program, isa, args.output_dir / name)
        run = binary[(n // 256, n // 256, 1)]
        out.fill_(float("nan"))
        run(a, b, out)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, atol=0.5, rtol=5e-2)
        if args.profile:
            for _ in range(30):
                run(a, b, out)
            torch.cuda.synchronize()
            return
        ms = bench(lambda: run(a, b, out), 50, 100)
        row = {
            "mode": name, "torch_ms": torch_ms, "gluon_ms": ms,
            "speedup_vs_torch": torch_ms / ms,
            "gluon_tflops": 2 * n**3 / (ms * 1e9),
            "resources": resource_summary(binary),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        (args.output_dir / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
