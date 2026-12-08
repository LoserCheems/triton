# Copyright (c) 2026, Jingze Shi.
"""Measure whether gfx938 DTL immediates offset global input or also LDS."""

import argparse
import json
import re
from pathlib import Path
from subprocess import CalledProcessError

import torch

from hcu_packed_narrow_tile_probe import dtl_tags
from hcu_wave_join_replay import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    src = torch.arange(8192, dtype=torch.int32, device="cuda").to(torch.uint16)
    dst = torch.empty((16384,), dtype=src.dtype, device=src.device)
    rows = []
    for rhs in (True, False):
        operand = "raw-rhs" if rhs else "structured-lhs"
        program = dtl_tags[(1,)](src, dst, 8, rhs, LDS_BASE=4096, num_warps=8)
        baseline = dst.to(torch.int32)
        asm = program.asm["amdgcn"]
        pattern = re.compile(r"(?m)^([ \t]*buffer_load_dwordx4 [^\n]*?) lds[ \t]*$")
        assert len(pattern.findall(asm)) == 1, f"{operand}: unexpected DTL instruction"
        (args.output_dir / f"{operand}-original.amdgcn").write_text(asm)
        for offset in (16, 32, 1120):
            # Offset a reference tensor's base instead of its instruction,
            # preserving its LDS destination and per-lane source mapping.
            dtl_tags[(1,)](src[offset // 2:], dst, 8, rhs, LDS_BASE=4096, num_warps=8)
            shifted = dst.to(torch.int32)
            candidate = pattern.sub(rf"\g<1> offset:{offset} lds", asm)
            try:
                kernel = replay(program, candidate, args.output_dir / f"{operand}-imm{offset}")
            except CalledProcessError:
                row = {"operand": operand, "bytes": offset, "assembler_rejected": True}
                rows.append(row)
                print(json.dumps(row), flush=True)
                continue
            kernel[(1, 1, 1)](src, dst)
            actual = dst.to(torch.int32)
            # The descriptor bounds are relative to each base, so ignore
            # source vectors crossing the original 8192-byte bound here.
            interior = baseline < 4096 - offset // 2
            guard = baseline == 65535
            row = {
                "operand": operand, "bytes": offset,
                "interior_words": int(interior.sum()),
                "matches_global_only": int((interior & (actual == shifted)).sum()),
                "matches_unshifted_source": int((interior & (actual == baseline)).sum()),
                "changed_guard_words": int((guard & (actual != baseline)).sum()),
                "first_words": actual[:32].tolist(),
                "first_shifted_words": shifted[:32].tolist(),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            compensated = pattern.sub(rf"\ts_sub_u32 m0, m0, {offset}\n\g<1> offset:{offset} lds", asm)
            kernel = replay(program, compensated, args.output_dir / f"{operand}-compensated{offset}")
            kernel[(1, 1, 1)](src, dst)
            actual = dst.to(torch.int32)
            row = {
                "operand": operand, "bytes": offset, "compensate_m0": True,
                "interior_words": int(interior.sum()),
                "matches_global_only": int((interior & (actual == shifted)).sum()),
                "changed_guard_words": int((guard & (actual != baseline)).sum()),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    (args.output_dir / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
