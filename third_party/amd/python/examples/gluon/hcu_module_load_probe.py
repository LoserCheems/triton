# Copyright (c) 2026, Jingze Shi.
"""Separate compiling, loading, and dispatching the folded GEMM control."""

import argparse
import hashlib
import json
import os
import re
import statistics
import time
from copy import copy
from pathlib import Path
from unittest.mock import patch

import torch
from triton.compiler.compiler import CompiledKernel
from triton.testing import do_bench

import gemm_hygon as gemm
from hcu_lds_pair_replay import duplicate_folded_loop, pair_lds, partial_prologue
from hcu_wave_join_replay import replay


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _instructions(asm):
    return [line.strip() for line in asm.splitlines() if re.match(r"^\s*(?:[sv]_|ds_|buffer_)", line)]


def _sample(fun):
    times = do_bench(fun, warmup=50, rep=100, return_mode="all")
    ordered = sorted(times)
    return dict(mean=statistics.mean(times), median=statistics.median(times),
                p95=ordered[int(.95 * (len(times) - 1))], min=ordered[0], max=ordered[-1],
                samples=times)


def _input(n, seed, delayed_out=False):
    torch.manual_seed(seed)
    a = torch.randn((n, n), dtype=torch.bfloat16, device="cuda")
    b = torch.randn_like(a)
    out = None if delayed_out else torch.empty_like(a)
    return a, b, out, torch.empty_like(a)


def _compile_without_loading(a, b, out, cfg):
    kernel = gemm.gemm_explicit_packed_pipeline_kernel
    original_run = kernel.run
    # Reuse the production launch's full signature and grid. JIT warmup
    # compiles with the real tensor arguments but never accesses .run on
    # the resulting CompiledKernel (that access would load the module).
    with patch.object(kernel, "run", side_effect=lambda *args, **kw: original_run(
        *args, **{**kw, "warmup": True},
    )):
        program = gemm.launch(a, b, out, cfg, "explicit-ring4-packed-pipeline")
    assert program.module is None and program.function is None
    return program


def _read_candidate(control, source):
    path = Path(source)
    files = dict(control.metadata_group)
    for key in files:
        if key.endswith(".hsaco"):
            files[key] = str(path.with_suffix(".hsaco"))
        elif key.endswith(".amdgcn"):
            files[key] = str(path.with_suffix(".amdgcn"))
    src = copy(control.src)
    src.signature = {k: v for k, v in src.signature.items() if v != "constexpr"}
    return CompiledKernel(src, files, _digest(path.with_suffix(".hsaco").read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=("compile", "load", "dispatch"))
    parser.add_argument("--preload", type=int, nargs="+", default=[])
    parser.add_argument("--candidate", type=Path, help="Reuse the exact reference HSACO and ISA")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--production-order", action="store_true",
                        help="Time the vendor and allocate its output before allocating Gluon's output")
    parser.add_argument("--dispatch-paths", action="store_true",
                        help="Compare eager launch and prebound dispatch on the same loaded kernel object")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    os.environ["GFX938_GEMM_COMPACT_WAVE"] = "0"
    if args.dispatch_paths and (args.mode != "compile" or args.profile or not args.candidate):
        parser.error("--dispatch-paths needs the frozen candidate, compile-only control, and timing")
    outdir = args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = next(c for c in gemm.CONFIGS if c.name == "m256n256k16w8x4y2")
    seq = []

    def note(action, **kwargs):
        event = dict(action=action, **kwargs)
        print(json.dumps(event), flush=True)
        seq.append(event)
        (outdir / "sequence.json").write_text(json.dumps(seq, indent=2))

    for n in args.preload:
        a, b, out, ref = _input(n, args.seed, args.production_order)
        gemm.torch_baseline(a, b, ref, 50, 100)
        if out is None:
            out = torch.empty_like(ref)
        prog = gemm.launch(a, b, out, cfg, "explicit-ring4-packed-pipeline")
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, atol=0.5, rtol=5e-2)
        ms = gemm.bench(lambda: gemm.launch(a, b, out, cfg, "explicit-ring4-packed-pipeline"), 50, 100)
        note("prelude", size=n, mean_ms=ms, module=hex(prog.module), function=hex(prog.function))

    n = 4096
    a, b, out, ref = _input(n, args.seed, args.production_order)
    if args.production_order:
        ms = gemm.torch_baseline(a, b, ref, 50, 100)
        note("vendor-preceding-benchmark", mean_ms=ms)
        out = torch.empty_like(ref)
    else:
        torch.mm(a, b, out=ref)
        torch.cuda.synchronize()
    note("inputs", **{k: hex(t.data_ptr()) for k, t in (("a", a), ("b", b), ("out", out), ("ref", ref))})
    control = _compile_without_loading(a, b, out, cfg)
    note("compile-control", code_hash=_digest(control.kernel), loaded=(control.module is not None))
    if args.mode != "compile":
        control._init_handles()  # load without launching until the next branch
        note("load-control", module=hex(control.module), function=hex(control.function))
    if args.mode == "dispatch":
        control[(16, 16, 1)](a, b, out)
        torch.cuda.synchronize()
        note("dispatch-control")

    asm = duplicate_folded_loop(pair_lds(partial_prologue(control.asm["amdgcn"], 4), 36), chunk=9)
    if args.candidate:
        candidate = _read_candidate(control, args.candidate)
        assert _instructions(asm) == _instructions(candidate.asm["amdgcn"]), "replayed instructions changed"
    else:
        candidate = replay(control, asm, outdir / "candidate")
    assert candidate.module is None
    if args.mode == "compile":
        assert control.module is None
    if args.dispatch_paths:
        # Replace only the code of this process-local JIT cache entry,
        # before handle initialization. Both Python paths now dispatch
        # the exact same kernel handle with the same tensor pointers.
        control.kernel = candidate.kernel
        control.hash = candidate.hash
        control.asm["amdgcn"] = candidate.asm["amdgcn"]
        candidate = control
    run = candidate[(16, 16, 1)]
    note("load-candidate", code_hash=_digest(candidate.kernel), module=hex(candidate.module),
         function=hex(candidate.function))

    out.fill_(float("nan"))
    fun = lambda: run(a, b, out)
    fun()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, atol=0.5, rtol=5e-2)
    note("validate-candidate", resources=gemm.resource_summary(candidate))
    if args.profile:
        for _ in range(30):
            fun()
        torch.cuda.synchronize()
        return

    rows = []
    vendor = lambda: torch.mm(a, b, out=ref)
    if args.dispatch_paths:
        def public_launch():
            launched = gemm.launch(a, b, out, cfg, "explicit-ring4-packed-pipeline")
            assert launched is candidate

        public_launch()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, atol=0.5, rtol=5e-2)
        for name, fn in (("prebound", fun), ("public", public_launch)):
            tick = time.perf_counter()
            for _ in range(32):
                fn()
            enqueue_us = (time.perf_counter() - tick) / 32 * 1e6
            torch.cuda.synchronize()
            note("dispatch-overhead", path=name, enqueue_us=enqueue_us)
        for i in range(args.rounds):
            order = (("torch", vendor), ("prebound", fun), ("public", public_launch))
            offset = i % len(order)
            samples = {name: _sample(fn) for name, fn in order[offset:] + order[:offset]}
            row = dict(round=i, samples=samples)
            for name in ("prebound", "public"):
                row[f"{name}_ratio"] = samples["torch"]["mean"] / samples[name]["mean"]
                row[f"{name}_median_ratio"] = samples["torch"]["median"] / samples[name]["median"]
            rows.append(row)
            (outdir / "results.json").write_text(json.dumps(rows, indent=2))
            note("measure-paths", **{k: v for k, v in row.items() if k != "samples"},
                 timings={k: {name: value for name, value in v.items() if name != "samples"}
                          for k, v in samples.items()})
        return

    for i in range(args.rounds):
        # Report both directions to expose timing/event submission effects.
        order = (("torch", vendor), ("candidate", fun))
        if i % 2:
            order = order[::-1]
        samples = {name: _sample(fn) for name, fn in order}
        sample = samples["candidate"]
        ratio = samples["torch"]["mean"] / sample["mean"]
        row = dict(mode=args.mode, prelude=args.preload, round=i, ratio=ratio,
                   median_ratio=samples["torch"]["median"] / sample["median"],
                   tflops=2 * n**3 / (1e9 * sample["mean"]), samples=samples)
        rows.append(row)
        (outdir / "results.json").write_text(json.dumps(rows, indent=2))
        note("measure", ratio=ratio, median_ratio=row["median_ratio"],
             candidate={k: v for k, v in sample.items() if k != "samples"},
             torch={k: v for k, v in samples["torch"].items() if k != "samples"})


if __name__ == "__main__":
    main()
