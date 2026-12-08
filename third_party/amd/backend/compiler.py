from triton.backends.compiler import BaseBackend, GPUTarget, Language
from triton._C.libtriton import ir, passes, llvm, amd
from triton import knobs
from triton._instrumentation import instrument as _instrument, is_enabled
from .gfx938_gemm_schedule import lower_hygon_gemm_schedule
from dataclasses import dataclass
import ctypes
from typing import Any, Dict, Tuple
from types import ModuleType
import os
import sys
import hashlib
import tempfile
import re
import functools
import warnings
import subprocess
from pathlib import Path

instrument = functools.partial(_instrument, backend="amd")

_HYGON_TARGET_TRIPLE = "amdgcn-amd-amdhsa"
_HYGON_DATA_LAYOUT = (
    "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-"
    "p6:32:32-p7:160:256:256:32-p8:128:128:128:48-i64:64-v16:16-"
    "v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-"
    "v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9-"
    "p9:192:256:256:32"
)
_HYGON_UNSUPPORTED_ADDRSPACE_RE = re.compile(r"addrspace\((?:1[0-5])\)")
_HYGON_MMAC_INTRINSICS = {
    "llvm.amdgcn.mfma.f32.16x16x16bf16.1k": "llvm.hcu.mmac.f32.16x16x16.bf16",
    "llvm.amdgcn.mfma.f32.16x16x16f16": "llvm.hcu.mmac.f32.16x16x16.f16",
}
_HYGON_DS_READ_M32X16_MARKER = "HCU_DS_READ_M32X16_B16_ALT $0, $4, $5"
_HYGON_DS_READ_M32X16_DOT_A_MARKER = (
    "HCU_DS_READ_M32X16_B16_ALT_DOT_A $0, $32, $33, $34"
)
_HYGON_DS_READ_M32X16_PACKED_A_MARKER = (
    "HCU_DS_READ_M32X16_B16_ALT_PACKED_A "
    + ", ".join(f"${index}" for index in range(21))
)
_HYGON_PACKED_MMAC_16X16_BF16_MARKER = (
    "HCU_PACKED_MMAC_16X16_BF16 $0, $1, $2, $3, $4, $5, $6, $7, "
    "$8, $9, $10, $11"
)
_HYGON_UNPACK_PACKED_B_MARKER = (
    "HCU_UNPACK_PACKED_B " + ", ".join(f"${index}" for index in range(20))
)


def _lower_hygon_ds_read_markers(llir: str) -> str:
    """Lower the gfx938 matrix-read prototype marker to the HCU intrinsic."""
    marker = re.escape(_HYGON_DS_READ_M32X16_MARKER)
    pattern = re.compile(
        rf'^(?P<indent>\s*)(?P<result>%[-a-zA-Z$._0-9]+) = (?:tail )?call '
        rf'\{{ i32, i32, i32, i32 \}} asm sideeffect "{marker}", '
        r'"=&v,=&v,=&v,=&v,v,v"\(i32 (?P<base>[^,]+), i32 (?P<offset>[^)]+)\)'
        r'[^\n]*$',
        flags=re.MULTILINE,
    )
    count = 0

    def lower(match):
        nonlocal count
        index = count
        count += 1
        indent = match.group("indent")
        result = match.group("result")
        base = match.group("base")
        offset = match.group("offset")
        stem = f"%hcu.dsread.{index}"
        struct_ty = "{ i32, i32, i32, i32 }"
        lines = [
            f"{indent}{stem}.addr = add i32 {base}, {offset}",
            f"{indent}{stem}.ptr = inttoptr i32 {stem}.addr to ptr addrspace(3)",
            f"{indent}{stem}.vec = call <4 x i32> "
            "@llvm.hcu.ds.read.m32x16.b16.alt.v4i32.p3("
            f"ptr addrspace(3) {stem}.ptr, i32 0)",
        ]
        previous = "poison"
        for element in range(4):
            elem = f"{stem}.e{element}"
            current = result if element == 3 else f"{stem}.s{element}"
            lines.append(
                f"{indent}{elem} = extractelement <4 x i32> {stem}.vec, i32 {element}"
            )
            lines.append(
                f"{indent}{current} = insertvalue {struct_ty} {previous}, "
                f"i32 {elem}, {element}"
            )
            previous = current
        return "\n".join(lines)

    llir = pattern.sub(lower, llir)

    dot_marker = re.escape(_HYGON_DS_READ_M32X16_DOT_A_MARKER)
    bf16_struct = "{ " + ", ".join(["bfloat"] * 32) + " }"
    dot_pattern = re.compile(
        rf'^(?P<indent>\s*)(?P<result>%[-a-zA-Z$._0-9]+) = (?:tail )?call '
        rf'{re.escape(bf16_struct)} asm sideeffect "{dot_marker}", '
        rf'"{re.escape(",".join(["=&v"] * 32 + ["v", "v", "v"]))}"'
        r'\(i32 (?P<base>[^,]+), i32 (?P<address0>[^,]+), i32 (?P<address3>[^)]+)\)'
        r'[^\n]*$',
        flags=re.MULTILINE,
    )

    def lower_dot_a(match):
        nonlocal count
        index = count
        count += 1
        indent = match.group("indent")
        result = match.group("result")
        base = match.group("base")
        address0 = match.group("address0")
        address3 = match.group("address3")
        stem = f"%hcu.dsread.{index}"
        lines = []
        values = []
        for read in range(4):
            address = address3 if read == 3 else address0
            lines.extend([
                f"{indent}{stem}.addr{read} = add i32 {base}, {address}",
                f"{indent}{stem}.ptr{read} = inttoptr i32 {stem}.addr{read} to ptr addrspace(3)",
                f"{indent}{stem}.vec{read} = call <4 x i32> "
                "@llvm.hcu.ds.read.m32x16.b16.alt.v4i32.p3("
                f"ptr addrspace(3) {stem}.ptr{read}, i32 {read * 64})",
                f"{indent}{stem}.bf16{read} = bitcast <4 x i32> {stem}.vec{read} to <8 x bfloat>",
            ])
            for element in range(8):
                value = f"{stem}.v{read}_{element}"
                lines.append(
                    f"{indent}{value} = extractelement <8 x bfloat> {stem}.bf16{read}, i32 {element}"
                )
                values.append(value)
        previous = "poison"
        for element, value in enumerate(values):
            current = result if element == 31 else f"{stem}.s{element}"
            lines.append(
                f"{indent}{current} = insertvalue {bf16_struct} {previous}, "
                f"bfloat {value}, {element}"
            )
            previous = current
        return "\n".join(lines)

    llir = dot_pattern.sub(lower_dot_a, llir)
    packed_marker = re.escape(_HYGON_DS_READ_M32X16_PACKED_A_MARKER)
    packed_struct = "{ " + ", ".join(["i32"] * 16) + " }"
    packed_constraints = ",".join(["=&v"] * 16 + ["v"] * 5)
    packed_pattern = re.compile(
        rf'^(?P<indent>\s*)(?P<result>%[-a-zA-Z$._0-9]+) = (?:tail )?call '
        rf'{re.escape(packed_struct)} asm sideeffect "{packed_marker}(?: offset:(?P<stage>\d+))?", '
        rf'"{re.escape(packed_constraints)}"'
        r'\(i32 (?P<base>[^,]+), i32 (?P<address0>[^,]+), '
        r'i32 (?P<address1>[^,]+), i32 (?P<address2>[^,]+), '
        r'i32 (?P<address3>[^)]+)\)'
        r'[^\n]*$',
        flags=re.MULTILINE,
    )

    def lower_packed_a(match):
        nonlocal count
        index = count
        count += 1
        indent = match.group("indent")
        result = match.group("result")
        base = match.group("base")
        address0 = match.group("address0")
        address3 = match.group("address3")
        addresses = [address0, address0, address0, address3]
        stage = int(match.group("stage") or 0)
        immediate_offsets = [stage + read * 64 for read in range(4)]
        stem = f"%hcu.dsread.{index}"
        lines = []
        values = []
        for read in range(4):
            lines.extend([
                f"{indent}{stem}.addr{read} = add i32 {base}, {addresses[read]}",
                f"{indent}{stem}.ptr{read} = inttoptr i32 {stem}.addr{read} to ptr addrspace(3)",
                f"{indent}{stem}.vec{read} = call <4 x i32> "
                "@llvm.hcu.ds.read.m32x16.b16.alt.v4i32.p3("
                f"ptr addrspace(3) {stem}.ptr{read}, i32 {immediate_offsets[read]})",
            ])
            for element in range(4):
                value = f"{stem}.v{read}_{element}"
                lines.append(
                    f"{indent}{value} = extractelement <4 x i32> "
                    f"{stem}.vec{read}, i32 {element}"
                )
                values.append(value)
        previous = "poison"
        for element, value in enumerate(values):
            current = result if element == 15 else f"{stem}.packed{element}"
            lines.append(
                f"{indent}{current} = insertvalue {packed_struct} {previous}, "
                f"i32 {value}, {element}"
            )
            previous = current
        return "\n".join(lines)

    llir = packed_pattern.sub(lower_packed_a, llir)
    if count:
        declaration = (
            "declare <4 x i32> "
            "@llvm.hcu.ds.read.m32x16.b16.alt.v4i32.p3("
            "ptr addrspace(3), i32 immarg)\n"
        )
        insert_at = llir.find("\nattributes #")
        if insert_at < 0:
            insert_at = llir.find("\n!llvm.")
        if insert_at < 0:
            llir += "\n" + declaration
        else:
            llir = llir[:insert_at] + "\n" + declaration + llir[insert_at:]
    return llir


def _lower_hygon_packed_mmac_markers(llir: str) -> str:
    """Lower a packed gfx938 16x16x16 BF16 MMAC prototype marker."""
    marker = re.escape(_HYGON_PACKED_MMAC_16X16_BF16_MARKER)
    result_ty = r"\{ float, float, float, float \}"
    constraints = re.escape(
        "=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v"
    )
    pattern = re.compile(
        rf'^(?P<indent>\s*)(?P<result>%[-a-zA-Z$._0-9]+) = (?:tail )?call '
        rf'{result_ty} asm sideeffect "{marker}", "{constraints}"\('
        r'i32 (?P<a0>[^,]+), i32 (?P<a1>[^,]+), '
        r'i32 (?P<b0>[^,]+), i32 (?P<b1>[^,]+), '
        r'float (?P<c0>[^,]+), float (?P<c1>[^,]+), '
        r'float (?P<c2>[^,]+), float (?P<c3>[^)]+)\)'
        r'[^\n]*$',
        flags=re.MULTILINE,
    )
    count = 0

    def lower(match):
        nonlocal count
        index = count
        count += 1
        indent = match.group("indent")
        result = match.group("result")
        stem = f"%hcu.packed.mmac.{index}"
        lines = []

        for operand in ("a", "b"):
            vector = "poison"
            for element in range(2):
                current = f"{stem}.{operand}.i32.{element}"
                lines.append(
                    f"{indent}{current} = insertelement <2 x i32> {vector}, "
                    f"i32 {match.group(f'{operand}{element}')}, i32 {element}"
                )
                vector = current
            lines.append(
                f"{indent}{stem}.{operand}.pair = bitcast <2 x i32> "
                f"{vector} to <4 x i16>"
            )

        acc = "poison"
        for element in range(4):
            current = f"{stem}.acc.{element}"
            lines.append(
                f"{indent}{current} = insertelement <4 x float> {acc}, "
                f"float {match.group(f'c{element}')}, i32 {element}"
            )
            acc = current
        lines.append(
            f"{indent}{stem}.result = call <4 x float> "
            "@llvm.hcu.mmac.f32.16x16x16.bf16("
            f"<4 x i16> {stem}.a.pair, <4 x i16> {stem}.b.pair, "
            f"<4 x float> {acc}, i1 false, i1 false)"
        )

        struct_ty = "{ float, float, float, float }"
        packed = "poison"
        for element in range(4):
            value = f"{stem}.value.{element}"
            current = result if element == 3 else f"{stem}.packed.{element}"
            lines.append(
                f"{indent}{value} = extractelement <4 x float> "
                f"{stem}.result, i32 {element}"
            )
            lines.append(
                f"{indent}{current} = insertvalue {struct_ty} {packed}, "
                f"float {value}, {element}"
            )
            packed = current
        return "\n".join(lines)

    llir = pattern.sub(lower, llir)
    if count and "declare <4 x float> @llvm.hcu.mmac.f32.16x16x16.bf16" not in llir:
        declaration = (
            "declare <4 x float> @llvm.hcu.mmac.f32.16x16x16.bf16("
            "<4 x i16>, <4 x i16>, <4 x float>, i1, i1)\n"
        )
        insert_at = llir.find("\nattributes #")
        if insert_at < 0:
            insert_at = llir.find("\n!llvm.")
        if insert_at < 0:
            llir += "\n" + declaration
        else:
            llir = llir[:insert_at] + "\n" + declaration + llir[insert_at:]
    return llir


def _lower_hygon_unpack_packed_b_markers(llir: str) -> str:
    """Expose four packed B operands as one regular DotOperand for validation."""
    result_ty = r"\{ " + ", ".join(["bfloat"] * 16) + r" \}"
    constraints = re.escape(",".join(["=&v"] * 16 + ["v"] * 4))
    pattern = re.compile(
        rf'^(?P<indent>\s*)(?P<result>%[-a-zA-Z$._0-9]+) = (?:tail )?call '
        rf'(?P<result_ty>{result_ty}) asm sideeffect "HCU_UNPACK_PACKED_B [^"]+", "{constraints}"\('
        r'(?P<args>[^\n]+)\)[^\n]*$',
        flags=re.MULTILINE,
    )
    count = 0

    def lower(match):
        nonlocal count
        index = count
        count += 1
        indent = match.group("indent")
        result = match.group("result")
        args = [arg.strip() for arg in match.group("args").split(",")]
        if len(args) != 4:
            raise RuntimeError(f"packed B unpack expected 4 args, found {len(args)}")
        values = []
        lines = []
        stem = f"%hcu.unpack.b.{index}"
        for operand, arg in enumerate(args):
            ty, separator, value = arg.partition(" ")
            if not separator or ty != "i64":
                raise RuntimeError(f"packed B unpack expected i64, found {arg!r}")
            vector = f"{stem}.vec.{operand}"
            lines.append(f"{indent}{vector} = bitcast i64 {value} to <4 x bfloat>")
            for element in range(4):
                scalar = f"{stem}.value.{operand}.{element}"
                lines.append(
                    f"{indent}{scalar} = extractelement <4 x bfloat> {vector}, i32 {element}"
                )
                values.append(scalar)
        struct_ty = "{ " + ", ".join(["bfloat"] * 16) + " }"
        previous = "poison"
        for element, value in enumerate(values):
            current = result if element == 15 else f"{stem}.result.{element}"
            lines.append(
                f"{indent}{current} = insertvalue {struct_ty} {previous}, "
                f"bfloat {value}, {element}"
            )
            previous = current
        return "\n".join(lines)

    return pattern.sub(lower, llir)


def _lower_hygon_packed_mmac_tile_markers(llir: str) -> str:
    """Lower packed gfx938 MMAC tile markers without scalarizing operands."""
    float_struct = r"\{ float(?:, float)+ \}"
    pattern = re.compile(
        rf'^(?P<indent>\s*)(?P<result>%[-a-zA-Z$._0-9]+) = (?:tail )?call '
        rf'(?P<result_ty>{float_struct}) asm sideeffect '
        r'"HCU_PACKED(?P<mode>_AB3A|_AB3|_AB|_A)?_MMAC_TILE_M(?P<rep_m>\d+)_N(?P<rep_n>\d+) [^"]+", '
        r'"[=&v0-9,]+"\((?P<args>[^\n]+)\)[^\n]*$',
        flags=re.MULTILINE,
    )
    count = 0

    def lower(match):
        nonlocal count
        index = count
        count += 1
        indent = match.group("indent")
        result = match.group("result")
        result_ty = match.group("result_ty")
        rep_m = int(match.group("rep_m"))
        rep_n = int(match.group("rep_n"))
        mode = match.group("mode")
        regular_b = mode == "_A"
        packed_b64 = mode in ("_AB", "_AB3", "_AB3A")
        num_acc = rep_m * rep_n * 4
        args = [arg.strip() for arg in match.group("args").split(",")]
        num_a = rep_m * 2
        num_b = rep_n * (4 if regular_b else 1 if packed_b64 else 2)
        expected = num_a + num_b + num_acc
        if len(args) != expected:
            raise RuntimeError(
                f"packed MMAC M{rep_m} N{rep_n} expected {expected} args, "
                f"found {len(args)}"
            )

        def value(arg, expected_ty):
            ty, separator, operand = arg.partition(" ")
            if not separator or ty != expected_ty:
                raise RuntimeError(
                    f"packed MMAC expected {expected_ty} operand, found {arg!r}"
                )
            return operand

        a = [value(arg, "i32") for arg in args[:num_a]]
        b_type = "bfloat" if regular_b else "i64" if packed_b64 else "i32"
        b = [value(arg, b_type) for arg in args[num_a:num_a + num_b]]
        c = [value(arg, "float") for arg in args[num_a + num_b:]]
        # SCF-to-LLVM currently scalarizes a loop-carried distributed tensor
        # with its four physical register groups in reverse order.  The TTGIR
        # iter_args/yield order is correct, but the packed marker sees the
        # reversed %.pn* phi list.  Restore the native gfx938 fragment order at
        # this lowering boundary instead of materializing moves in the kernel.
        loop_carried = packed_b64 and any(operand.startswith("%.pn") for operand in a)
        if loop_carried:
            group_size = len(a) // 4
            a = [
                a[group * group_size + element]
                for group in range(3, -1, -1)
                for element in range(group_size)
            ]
            b = list(reversed(b))
        stem = f"%hcu.packed.tile.{index}"
        lines = []

        def make_operand(name, values, rep):
            vectors = []
            for tile in range(rep):
                vector = "poison"
                for element in range(2):
                    current = f"{stem}.{name}.{tile}.i32.{element}"
                    lines.append(
                        f"{indent}{current} = insertelement <2 x i32> {vector}, "
                        f"i32 {values[tile * 2 + element]}, i32 {element}"
                    )
                    vector = current
                packed = f"{stem}.{name}.{tile}.packed"
                lines.append(
                    f"{indent}{packed} = bitcast <2 x i32> {vector} to <4 x i16>"
                )
                vectors.append(packed)
            return vectors

        a_vectors = make_operand("a", a, rep_m)
        if packed_b64:
            b_vectors = []
            for tile in range(rep_n):
                lo = f"{stem}.b.{tile}.lo"
                hi_shift = f"{stem}.b.{tile}.hi.shift"
                hi = f"{stem}.b.{tile}.hi"
                pair0 = f"{stem}.b.{tile}.pair.0"
                pair1 = f"{stem}.b.{tile}.pair.1"
                packed = f"{stem}.b.{tile}.packed"
                lines.append(f"{indent}{lo} = trunc i64 {b[tile]} to i32")
                lines.append(f"{indent}{hi_shift} = lshr i64 {b[tile]}, 32")
                lines.append(f"{indent}{hi} = trunc i64 {hi_shift} to i32")
                lines.append(
                    f"{indent}{pair0} = insertelement <2 x i32> poison, "
                    f"i32 {lo}, i32 0"
                )
                lines.append(
                    f"{indent}{pair1} = insertelement <2 x i32> {pair0}, "
                    f"i32 {hi}, i32 1"
                )
                lines.append(
                    f"{indent}{packed} = bitcast <2 x i32> {pair1} to <4 x i16>"
                )
                b_vectors.append(packed)
        elif regular_b:
            b_vectors = []
            for tile in range(rep_n):
                vector = "poison"
                for element in range(4):
                    current = f"{stem}.b.{tile}.bf16.{element}"
                    lines.append(
                        f"{indent}{current} = insertelement <4 x bfloat> {vector}, "
                        f"bfloat {b[tile * 4 + element]}, i32 {element}"
                    )
                    vector = current
                packed = f"{stem}.b.{tile}.packed"
                lines.append(
                    f"{indent}{packed} = bitcast <4 x bfloat> {vector} to <4 x i16>"
                )
                b_vectors.append(packed)
        else:
            b_vectors = make_operand("b", b, rep_n)
        results = [None] * num_acc
        acc_vectors = []
        for tile in range(rep_m * rep_n):
            acc = "poison"
            for element in range(4):
                current = f"{stem}.acc.{tile}.{element}"
                lines.append(
                    f"{indent}{current} = insertelement <4 x float> {acc}, "
                    f"float {c[tile * 4 + element]}, i32 {element}"
                )
                acc = current
            acc_vectors.append(acc)
        # The vendor packed-AB path loads the first MMAC operand from the
        # logical RHS and the second operand from the logical LHS.  Its eight
        # first-operand fragments therefore span output N, while the four
        # second-operand fragments span output M.  Preserve the regular
        # AMDMFMALayout accumulator order (M-major, then N) by reversing the
        # fragment nesting only for this path.
        if (packed_b64 and rep_m == 8 and rep_n == 4
                and os.environ.get("TRITON_HYGON_MMAC_VENDOR_ORDER") == "1"):
            # With the native gfx938 packed-A fragment, logical M fragments
            # allocate as [140, 142, 136, 138, 128, 130, 132, 134].  Visit
            # them in physical-register order to match the vendor MMAC issue
            # sequence and avoid asymmetric operand-port conflicts.
            m_order = (4, 5, 6, 7, 2, 3, 0, 1)
            n_order = (3, 2, 1, 0)
            tile_coordinates = (
                (m, n) for n in n_order for m in m_order
            )
        else:
            tile_coordinates = (
                ((m, n) for n in range(rep_n) for m in range(rep_m))
                if packed_b64
                else ((m, n) for m in range(rep_m) for n in range(rep_n))
            )
        fixed_registers = os.environ.get("TRITON_HYGON_MMAC_FIXED_REGS") == "1"
        two_n = mode == "_AB" and rep_n == 2 and fixed_registers
        if (packed_b64 and rep_m == 8 and (rep_n == 4 or two_n)
                and os.environ.get("TRITON_HYGON_MMAC_TILE_ASM") == "1"):
            # The aggregate result slots currently allocate to physical
            # accumulator groups in this order.  Bind logical tiles to those
            # slots so the emitted MMACs match the tuned gfx938 sequence:
            # destination v0..v127, A v128..v143, then B v160..v167.
            tiles = rep_m * rep_n
            physical_output_slots = (
                tuple(range(tiles)) if fixed_registers else (
                    30, 28, 26, 24, 22, 20, 18, 16,
                    14, 12, 10, 8, 6, 4, 2, 0,
                    31, 29, 27, 25, 23, 21, 19, 17,
                    15, 13, 11, 9, 7, 5, 3, 1,
                )
            )
            physical_m_order = (
                tuple(range(8)) if fixed_registers else (0, 1, 6, 7, 2, 3, 4, 5)
            )
            physical_n_order = range(rep_n - 1, -1, -1)
            coordinates = [
                (m, n) for n in physical_n_order for m in physical_m_order
            ]
            storage_to_tile = [None] * tiles
            asm_lines = []
            set_priority = os.environ.get("TRITON_HYGON_MMAC_TILE_SETPRIO") == "1"
            priority_at = int(os.environ.get("TRITON_HYGON_MMAC_TILE_SETPRIO_AT", "0"))
            if not 0 <= priority_at < tiles:
                raise ValueError("TRITON_HYGON_MMAC_TILE_SETPRIO_AT must be in [0, 31]")
            for instruction, (output_slot, (m, n)) in enumerate(
                    zip(physical_output_slots, coordinates)):
                tile = n * rep_m + m
                storage_to_tile[output_slot] = tile
                asm_lines.append(
                    "v_mmac_f32_16x16x16_bf16 "
                    f"${output_slot}, ${tiles + m}, ${tiles + rep_m + n}, "
                    f"${output_slot}"
                )
                if set_priority and instruction == priority_at:
                    asm_lines.append("s_setprio 1")
            if set_priority:
                asm_lines.append("s_setprio 0")
            asm_text = r"\0A".join(asm_lines)
            asm_result_ty = "{ " + ", ".join(["<4 x float>"] * tiles) + " }"
            if fixed_registers:
                a_bank = index % (3 if mode in ("_AB3", "_AB3A") else 2)
                b_bank = index % (3 if mode == "_AB3" else 2)
                a_base = (128, 144, 176)[a_bank]
                b_base = (160, 168, 192)[b_bank]
                if two_n:
                    # M128/N256 over eight waves holds half the per-wave
                    # accumulator, still keeping the operands in two banks.
                    a_base = 64 + a_bank * 16
                    b_base = 96 + b_bank * 4
                output_constraints = [
                    f"=&{{v[{4 * slot}:{4 * slot + 3}]}}"
                    for slot in range(tiles)
                ]
                a_constraints = [
                    f"{{v[{a_base + 2 * m}:{a_base + 2 * m + 1}]}}"
                    for m in range(rep_m)
                ]
                b_constraints = [
                    f"{{v[{b_base + 2 * (rep_n - 1 - n)}:"
                    f"{b_base + 2 * (rep_n - 1 - n) + 1}]}}"
                    for n in range(rep_n)
                ]
            else:
                output_constraints = ["=&v"] * tiles
                a_constraints = ["v"] * rep_m
                b_constraints = ["v"] * rep_n
            constraints = ",".join(
                output_constraints + a_constraints + b_constraints
                + [str(tile) for tile in range(tiles)]
            )
            asm_args = (
                [f"<4 x i16> {operand}" for operand in a_vectors]
                + [f"<4 x i16> {operand}" for operand in b_vectors]
                + [
                    f"<4 x float> {acc_vectors[storage_to_tile[output_slot]]}"
                    for output_slot in range(tiles)
                ]
            )
            asm_result = f"{stem}.mma.tile"
            lines.append(
                f'{indent}{asm_result} = call {asm_result_ty} asm sideeffect '
                f'"{asm_text}", "{constraints}"({", ".join(asm_args)})'
            )
            for output_slot in range(tiles):
                tile = storage_to_tile[output_slot]
                mma = f"{stem}.mma.{tile}"
                lines.append(
                    f"{indent}{mma} = extractvalue {asm_result_ty} "
                    f"{asm_result}, {output_slot}"
                )
                for element in range(4):
                    scalar = f"{stem}.value.{tile}.{element}"
                    lines.append(
                        f"{indent}{scalar} = extractelement <4 x float> {mma}, "
                        f"i32 {element}"
                    )
                    results[tile * 4 + element] = scalar
        else:
            for m, n in tile_coordinates:
                tile = n * rep_m + m if packed_b64 else m * rep_n + n
                acc = acc_vectors[tile]
                mma = f"{stem}.mma.{tile}"
                if os.environ.get("TRITON_HYGON_MMAC_INLINE_ASM") == "1":
                    lines.append(
                        f'{indent}{mma} = call <4 x float> asm sideeffect '
                        '"v_mmac_f32_16x16x16_bf16 $0, $1, $2, $3", '
                        '"=v,v,v,0"('
                        f"<4 x i16> {a_vectors[m]}, <4 x i16> {b_vectors[n]}, "
                        f"<4 x float> {acc})"
                    )
                else:
                    lines.append(
                        f"{indent}{mma} = call <4 x float> "
                        "@llvm.hcu.mmac.f32.16x16x16.bf16("
                        f"<4 x i16> {a_vectors[m]}, <4 x i16> {b_vectors[n]}, "
                        f"<4 x float> {acc}, i1 false, i1 false)"
                    )
                for element in range(4):
                    scalar = f"{stem}.value.{tile}.{element}"
                    lines.append(
                        f"{indent}{scalar} = extractelement <4 x float> {mma}, "
                        f"i32 {element}"
                    )
                    results[tile * 4 + element] = scalar

        packed = "poison"
        for element, scalar in enumerate(results):
            current = result if element == len(results) - 1 else f"{stem}.result.{element}"
            lines.append(
                f"{indent}{current} = insertvalue {result_ty} {packed}, "
                f"float {scalar}, {element}"
            )
            packed = current
        return "\n".join(lines)

    llir = pattern.sub(lower, llir)
    if count and "declare <4 x float> @llvm.hcu.mmac.f32.16x16x16.bf16" not in llir:
        declaration = (
            "declare <4 x float> @llvm.hcu.mmac.f32.16x16x16.bf16("
            "<4 x i16>, <4 x i16>, <4 x float>, i1, i1)\n"
        )
        insert_at = llir.find("\nattributes #")
        if insert_at < 0:
            insert_at = llir.find("\n!llvm.")
        if insert_at < 0:
            llir += "\n" + declaration
        else:
            llir = llir[:insert_at] + "\n" + declaration + llir[insert_at:]
    return llir


def _lower_hygon_structured_dtl_diag(llir: str) -> str:
    """Prototype a register-allocated structured direct-to-LDS load."""
    make_pattern = re.compile(
        r"^(?P<indent>\s*)(?P<desc>%[-a-zA-Z$._0-9]+) = (?:tail )?call "
        r"ptr addrspace\(8\) @llvm\.amdgcn\.make\.buffer\.rsrc\.p8\.p1\("
        r"ptr addrspace\(1\) (?P<base>[^,]+), i16 0, i64 (?P<bound>[^,]+), "
        r"i32 (?P<flags>[^)]+)\)(?P<suffix>.*)$",
        flags=re.MULTILINE,
    )
    descriptor = make_pattern.search(llir)
    if descriptor is None:
        raise RuntimeError("structured DTL diagnostic could not find the input descriptor")
    desc = descriptor.group("desc")
    replacement = descriptor.group(0).replace("i16 0,", "i16 8192,", 1)
    llir = llir[:descriptor.start()] + replacement + llir[descriptor.end():]

    raw_name = "llvm.amdgcn.raw.ptr.buffer.load.async.lds"
    struct_name = "llvm.amdgcn.struct.ptr.buffer.load.async.lds"
    call_pattern = re.compile(
        rf"^(?P<indent>\s*)(?P<tail>tail )?call void @{re.escape(raw_name)}\("
        rf"ptr addrspace\(8\) {re.escape(desc)}, "
        r"ptr addrspace\(3\) (?P<dst>[^,]+), i32 (?P<width>[^,]+), "
        r"i32 (?P<voffset>[^,]+), i32 (?P<soffset>[^,]+), "
        r"i32 (?P<imm>[^,]+), i32 (?P<aux>[^)]+)\)(?P<suffix>.*)$",
        flags=re.MULTILINE,
    )
    count = 0

    def lower_call(match):
        nonlocal count
        index = count
        count += 1
        indent = match.group("indent")
        idx = f"%hygon.struct.idx.{index}"
        offset_base = f"%hygon.struct.offset.base.{index}"
        offset = f"%hygon.struct.offset.{index}"
        lines = [
            f"{indent}{idx} = lshr i32 {match.group('voffset')}, 13",
            f"{indent}{offset_base} = and i32 {match.group('voffset')}, 8191",
        ]
        soffset = match.group("soffset")
        if soffset == "0":
            offset = offset_base
        else:
            lines.append(f"{indent}{offset} = add i32 {offset_base}, {soffset}")
        lines.append(
            f"{indent}{match.group('tail') or ''}call void @{struct_name}("
            f"ptr addrspace(8) {desc}, ptr addrspace(3) {match.group('dst')}, "
            f"i32 {match.group('width')}, i32 {idx}, i32 {offset}, i32 0, "
            f"i32 {match.group('imm')}, i32 {match.group('aux')})"
            f"{match.group('suffix')}"
        )
        return "\n".join(lines)

    llir = call_pattern.sub(lower_call, llir)
    if count == 0:
        raise RuntimeError("structured DTL diagnostic found no loads for the descriptor")
    declaration = (
        f"declare void @{struct_name}(ptr addrspace(8) readonly captures(none), "
        "ptr addrspace(3) writeonly captures(none), i32 immarg, i32, i32, i32, "
        "i32 immarg, i32 immarg) #3\n"
    )
    insert_at = llir.find(f"declare void @{raw_name}")
    if insert_at < 0:
        raise RuntimeError("structured DTL diagnostic could not find the raw declaration")
    llir = llir[:insert_at] + declaration + llir[insert_at:]
    return llir


def _is_hygon_arch(arch: str) -> bool:
    return arch.split(':')[0] == "gfx938"


def _get_target_triple(processor: str) -> str:
    # gfx938 is an AMDGCN-compatible Hygon target which is not registered in
    # upstream LLVM. HCU codegen handles the processor itself.
    if _is_hygon_arch(processor):
        return _HYGON_TARGET_TRIPLE
    return amd.get_target_triple(processor)


def _get_llvm_processor(processor: str) -> str:
    # Use the corresponding upstream CDNA3 processor for target-independent
    # LLVM lowering, then restore gfx938 before HCU code generation.
    return "gfx942" if _is_hygon_arch(processor) else processor


def _get_hygon_clang_path() -> str:
    return os.environ.get("TRITON_HIP_CLANG_PATH", "/opt/dtk/aillvm/bin/clang")


def _adapt_llir_for_hygon(llir: str) -> str:
    # LLVM 24's AMDGPU data layout adds address spaces 10-15, which HCU LLVM
    # 22 does not model. Refuse to silently reinterpret one of those pointers,
    # then use the exact layout carried by HCU's gfx938 device bitcode.
    unsupported_addrspace = _HYGON_UNSUPPORTED_ADDRSPACE_RE.search(llir)
    if unsupported_addrspace is not None:
        raise RuntimeError(f"HCU LLVM 22 does not support {unsupported_addrspace.group(0)}")
    llir, num_data_layouts = re.subn(
        r'^target datalayout = "[^"]+"$',
        f'target datalayout = "{_HYGON_DATA_LAYOUT}"',
        llir,
        count=1,
        flags=re.MULTILINE,
    )
    if num_data_layouts != 1:
        raise RuntimeError(f"expected one LLVM target data layout, found {num_data_layouts}")
    llir, num_target_triples = re.subn(
        r'^target triple = "[^"]+"$',
        f'target triple = "{_HYGON_TARGET_TRIPLE}"',
        llir,
        count=1,
        flags=re.MULTILINE,
    )
    if num_target_triples != 1:
        raise RuntimeError(f"expected one LLVM target triple, found {num_target_triples}")
    llir = llir.replace("gfx942", "gfx938")
    llir = _lower_hygon_ds_read_markers(llir)
    llir = _lower_hygon_packed_mmac_markers(llir)
    llir = _lower_hygon_unpack_packed_b_markers(llir)
    llir = _lower_hygon_packed_mmac_tile_markers(llir)
    for amd_intrinsic, hcu_intrinsic in _HYGON_MMAC_INTRINSICS.items():
        llir = llir.replace(amd_intrinsic, hcu_intrinsic)
    mmac_lines = []
    for line in llir.splitlines(keepends=True):
        if "@llvm.hcu.mmac." in line:
            line = line.replace(
                ", i32 0, i32 0, i32 0)", ", i1 false, i1 false)"
            ).replace(
                ", i32 immarg, i32 immarg, i32 immarg)", ", i1, i1)"
            )
        mmac_lines.append(line)
    llir = "".join(mmac_lines)
    # LLVM 24 adds the final argument type to the intrinsic mangling and uses
    # i32 for the buffer size. HCU LLVM 22 implements the same operation under
    # the older name with an i64 buffer-size argument.
    llir = llir.replace("llvm.amdgcn.make.buffer.rsrc.p8.p1.i32", "llvm.amdgcn.make.buffer.rsrc.p8.p1")
    llir = llir.replace("i16 0, i32 2147483646, i32 159744", "i16 0, i64 2147483646, i32 159744")
    llir = re.sub(
        r"(call ptr addrspace\(8\) @llvm\.amdgcn\.make\.buffer\.rsrc\.p8\.p1\("
        r"ptr addrspace\(1\) [^,]+, i16 0, )i32 ([^,]+)(, i32 159744\))",
        r"\1i64 \2\3",
        llir,
    )
    if os.environ.get("TRITON_HYGON_STRUCTURED_DTL_LLIR_DIAG") == "1":
        llir = _lower_hygon_structured_dtl_diag(llir)
    if os.environ.get("TRITON_HYGON_VENDOR_RSRC_CONFIG") == "1":
        # The tuned gfx938 BLAS kernel uses an unformatted buffer resource
        # descriptor with config word 0x20000.  Keep this diagnostic opt-in
        # until its cache and bounds behavior has been validated broadly.
        llir = llir.replace(", i32 159744)", ", i32 131072)")
    llir = llir.replace("ptr addrspace(1) readnone, i16, i32, i32)",
                        "ptr addrspace(1) readnone, i16, i64, i32)")
    # LLVM 24 alias-scope domains carry a self-reference flag which predates
    # HCU LLVM 22's parser contract.
    return llir.replace('!"amdg.AsyncOps", i1 false, ', '!"amdg.AsyncOps", ')


def _compile_hygon_amdgcn(llir: str, target_triple: str,
                          mllvm_options: Tuple[Tuple[str, str], ...]) -> str:
    dump_llir = os.environ.get("TRITON_HYGON_DUMP_LLIR")
    if dump_llir:
        Path(dump_llir).write_text(llir)
    with tempfile.TemporaryDirectory() as tmp_dir:
        llir_file = Path(tmp_dir) / "kernel.ll"
        asm_file = Path(tmp_dir) / "kernel.s"
        llir_file.write_text(llir)
        opt_level = os.environ.get("TRITON_HYGON_CLANG_OPT_LEVEL", "3")
        if opt_level not in {"0", "1", "2", "3", "s", "z"}:
            raise ValueError(f"invalid TRITON_HYGON_CLANG_OPT_LEVEL={opt_level!r}")
        command = [
                _get_hygon_clang_path(),
                "-x", "ir",
                "-target", target_triple,
                "-mcpu=gfx938:xnack-",
                f"-O{opt_level}",
                "-mllvm=-support-768-vgprs=true",
                "-mllvm=-enable-hcu-approx-func-fp-math=true",
                "-mllvm=-hcu-update-wait-by-reverse-search=true",
        ]
        command.extend(f"-mllvm=-{name}={value}" for name, value in mllvm_options)
        command.extend([
                str(llir_file),
                "-S",
                "-o", str(asm_file),
        ])
        subprocess.run(command, check=True)
        amdgcn = asm_file.read_text()
        return lower_hygon_gemm_schedule(amdgcn)


def _assemble_hygon_hsaco(amdgcn: str, target_triple: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp_dir:
        asm_file = Path(tmp_dir) / "kernel.s"
        hsaco_file = Path(tmp_dir) / "kernel.hsaco"
        asm_file.write_text(amdgcn)
        subprocess.run(
            [
                _get_hygon_clang_path(),
                "-target", target_triple,
                "-mcpu=gfx938:xnack-",
                "-mllvm=-check-valu-data-forward-hazards=0",
                "-mllvm=-disable-cluster-lds-memops=true",
                "-mllvm=-hcu-pre-emit-load-store-opt=false",
                "-mllvm=-support-768-vgprs=true",
                "-x", "assembler",
                str(asm_file),
                "-o", str(hsaco_file),
            ],
            check=True,
        )
        return hsaco_file.read_bytes()


def get_amd_codegen_path() -> str:
    if knobs.amd.codegen_path is not None:
        return knobs.amd.codegen_path
    if os.name == "nt":
        library = "triton_amd_codegen.dll"
    elif sys.platform == "darwin":
        library = "libtriton_amd_codegen.dylib"
    else:
        library = "libtriton_amd_codegen.so"
    return str(Path(__file__).parent / "lib" / library)


def get_amd_bitcode_path(name: str) -> str:
    libdir = Path(knobs.amd.bitcode_path) if knobs.amd.bitcode_path else Path(__file__).parent / "lib"
    return str(libdir / f"{name}.bc")


class _AMDGPUCodegenOptions(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("triple", ctypes.c_char_p),
        ("processor", ctypes.c_char_p),
        ("features", ctypes.c_char_p),
        ("abi", ctypes.c_char_p),
        ("flags", ctypes.c_char_p),
        ("disabled_passes", ctypes.c_char_p),
        ("enable_fp_fusion", ctypes.c_uint8),
        ("disable_optimization", ctypes.c_uint8),
        ("canonicalize_gep", ctypes.c_uint8),
        ("dump_ir", ctypes.c_uint8),
        ("enable_timing", ctypes.c_uint8),
        # Read only by triton_amdgpu_translate_mir_to_asm.
        ("enable_misched", ctypes.c_uint8),
        ("emit_object", ctypes.c_uint8),
    ]


@functools.lru_cache()
def _load_amd_codegen(path: str):
    mode = getattr(os, "RTLD_LOCAL", 0) | getattr(os, "RTLD_NOW", 0)
    library = ctypes.CDLL(path, mode=mode)
    library.triton_amdgpu_compile.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_AMDGPUCodegenOptions),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_compile.restype = ctypes.c_int
    library.triton_amdgpu_assemble.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_assemble.restype = ctypes.c_int
    library.triton_amdgpu_translate_to_mir.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_AMDGPUCodegenOptions),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_translate_to_mir.restype = ctypes.c_int
    library.triton_amdgpu_translate_mir_to_asm.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_AMDGPUCodegenOptions),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_translate_mir_to_asm.restype = ctypes.c_int
    library.triton_amdgpu_free.argtypes = [ctypes.c_void_p]
    library.triton_amdgpu_free.restype = None
    library.triton_amdgpu_revision.argtypes = []
    library.triton_amdgpu_revision.restype = ctypes.c_char_p
    return library


def get_amd_codegen_revision() -> str:
    return _load_amd_codegen(get_amd_codegen_path()).triton_amdgpu_revision().decode("utf-8")


def _serialize_for_amd_codegen(src: str, enable_fp_fusion: bool) -> bytes:
    # Express fusion permission in the IR because newer LLVM versions no
    # longer honor TargetOptions::AllowFPOpFusion during code generation.
    return llvm.to_bitcode(src, enable_fp_fusion)


def _codegen_options(triple: str, processor: str, features: str, *, flags: list[str], enable_fp_fusion: bool,
                     disable_optimization: bool = False, canonicalize_gep: bool = False, disabled_passes: str = "",
                     dump_ir: bool = False, enable_timing: bool = False, enable_misched: bool = False,
                     emit_object: bool = False) -> _AMDGPUCodegenOptions:
    return _AMDGPUCodegenOptions(
        # Must match codegenABIVersion in
        # third_party/amd/backend/codegen/amdgpu_codegen.cc.
        2,
        triple.encode("utf-8"),
        processor.encode("utf-8"),
        features.encode("utf-8"),
        b"",
        ",".join(flags).encode("utf-8"),
        disabled_passes.encode("utf-8"),
        enable_fp_fusion,
        disable_optimization,
        canonicalize_gep,
        dump_ir,
        enable_timing,
        enable_misched,
        emit_object,
    )


def _raise_codegen_error(library, error: ctypes.c_void_p, fallback: str):
    message = ctypes.string_at(error).decode("utf-8") if error.value else fallback
    if error.value:
        library.triton_amdgpu_free(error)
    revision = library.triton_amdgpu_revision().decode("utf-8")
    raise RuntimeError(f"AMD LLVM {revision}: {message}")


def compile_amdgpu(src: str, triple: str, processor: str, features: str, *, flags: list[str], enable_fp_fusion: bool,
                   disable_optimization: bool, canonicalize_gep: bool, disabled_passes: str, dump_ir: bool,
                   enable_timing: bool) -> str:
    library = _load_amd_codegen(get_amd_codegen_path())
    llvm_ir = _serialize_for_amd_codegen(src, enable_fp_fusion)
    options = _codegen_options(
        triple,
        processor,
        features,
        flags=flags,
        enable_fp_fusion=enable_fp_fusion,
        disable_optimization=disable_optimization,
        canonicalize_gep=canonicalize_gep,
        disabled_passes=disabled_passes,
        dump_ir=dump_ir,
        enable_timing=enable_timing,
    )
    assembly = ctypes.c_void_p()
    assembly_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_compile(llvm_ir, len(llvm_ir), ctypes.byref(options), ctypes.byref(assembly),
                                           ctypes.byref(assembly_size), ctypes.byref(error))
    if status:
        _raise_codegen_error(library, error, "unknown AMD code-generation failure")
    try:
        return ctypes.string_at(assembly, assembly_size.value).decode("utf-8")
    finally:
        library.triton_amdgpu_free(assembly)


# Separates the MIR body from the scheduling DAG in a dumped MIR file. The
# marker is preceded by a bare `---`, which opens the YAML document the DAG text
# occupies; neither belongs to the MIR.
MIR_DAG_MARKER = "\n========== SCHEDULING DAG ==========\n"


def _strip_dag_section(text: str) -> str:
    """Return just the MIR body of a dumped MIR file."""
    body = text.split(MIR_DAG_MARKER, 1)[0]
    return body[:-len("---")] if body.endswith("---") else body


def translate_to_mir(src: str, triple: str, processor: str, features: str, flags: list[str], enable_fp_fusion: bool,
                     dump_file_id: str, dump_dir: str, disabled_passes: str, dump_ir: bool) -> str:
    """Dump the pre-machine-scheduler MIR and its scheduling DAG.

    Runs on the AMD code generator's LLVM, the same one that produces the
    shipped AMDGCN, so the dumped MIR describes what actually gets compiled.
    """
    library = _load_amd_codegen(get_amd_codegen_path())
    llvm_ir = _serialize_for_amd_codegen(src, enable_fp_fusion)
    options = _codegen_options(triple, processor, features, flags=flags, enable_fp_fusion=enable_fp_fusion,
                               disabled_passes=disabled_passes, dump_ir=dump_ir)
    mir = ctypes.c_void_p()
    mir_size = ctypes.c_size_t()
    dag = ctypes.c_void_p()
    dag_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_translate_to_mir(llvm_ir, len(llvm_ir), ctypes.byref(options), ctypes.byref(mir),
                                                    ctypes.byref(mir_size), ctypes.byref(dag), ctypes.byref(dag_size),
                                                    ctypes.byref(error))
    if status:
        _raise_codegen_error(library, error, "unknown AMD MIR translation failure")
    try:
        mir_text = ctypes.string_at(mir, mir_size.value).decode("utf-8")
        dag_text = ctypes.string_at(dag, dag_size.value).decode("utf-8")
    finally:
        library.triton_amdgpu_free(mir)
        library.triton_amdgpu_free(dag)

    dump_filename = os.path.join(dump_dir, dump_file_id + ".txt")
    with open(dump_filename, "w") as dump_file:
        dump_file.write(mir_text)
        dump_file.write("---")
        dump_file.write(MIR_DAG_MARKER)
        dump_file.write(dag_text)
    print(f"MIR dumped to: {dump_filename}", file=sys.stderr)
    return mir_text


def translate_mir_to_asm(mir_path: str, triple: str, processor: str, features: str, flags: list[str],
                         enable_fp_fusion: bool, is_object: bool, enable_misched: bool, dump_ir: bool) -> str:
    """Resume code generation from a dumped (and possibly rescheduled) MIR file."""
    library = _load_amd_codegen(get_amd_codegen_path())
    with open(mir_path, "r") as mir_file:
        mir_text = mir_file.read()
    # Drop the scheduling DAG section translate_to_mir appended; it is our own
    # annotation, not MIR.
    source = _strip_dag_section(mir_text).encode("utf-8")
    options = _codegen_options(
        triple,
        processor,
        features,
        flags=flags,
        enable_fp_fusion=enable_fp_fusion,
        enable_misched=enable_misched,
        emit_object=is_object,
        dump_ir=dump_ir,
    )
    output = ctypes.c_void_p()
    output_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_translate_mir_to_asm(source, len(source), ctypes.byref(options),
                                                        ctypes.byref(output), ctypes.byref(output_size),
                                                        ctypes.byref(error))
    if status:
        _raise_codegen_error(library, error, "unknown AMD MIR code-generation failure")
    try:
        return ctypes.string_at(output, output_size.value).decode("utf-8")
    finally:
        library.triton_amdgpu_free(output)


def assemble_amdgcn(assembly: str, processor: str, features: str) -> bytes:
    library = _load_amd_codegen(get_amd_codegen_path())
    source = assembly.encode("utf-8")
    object_file = ctypes.c_void_p()
    object_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_assemble(
        source,
        len(source),
        _get_target_triple(processor).encode("utf-8"),
        processor.encode("utf-8"),
        features.encode("utf-8"),
        ctypes.byref(object_file),
        ctypes.byref(object_size),
        ctypes.byref(error),
    )
    if status:
        message = ctypes.string_at(error).decode("utf-8") if error.value else "unknown AMD assembly failure"
        if error.value:
            library.triton_amdgpu_free(error)
        revision = library.triton_amdgpu_revision().decode("utf-8")
        raise RuntimeError(f"AMD LLVM {revision}: {message}")
    try:
        return ctypes.string_at(object_file, object_size.value)
    finally:
        library.triton_amdgpu_free(object_file)


def get_min_dot_size(target: GPUTarget):
    # We fallback to use FMA and cast arguments if certain configurations is
    # not supported natively by matrix core units.
    return lambda lhs_type, rhs_type: (1, 1, 1)


def is_pingpong_schedule_enabled(arch, use_async_copy):
    return (arch == "gfx942" or (arch == "gfx950" and use_async_copy is True)) \
        if knobs.amd.use_block_pingpong is None else knobs.amd.use_block_pingpong


def is_in_thread_transpose_enabled(arch):
    return (arch == "gfx942" or "gfx110" in arch or "gfx115" in arch or "gfx117" in arch or "gfx120" in arch) \
        if knobs.amd.use_in_thread_transpose is None else knobs.amd.use_in_thread_transpose


def is_async_copy_enabled(base_arch):
    return (base_arch in ["gfx950", "gfx1250"]) if knobs.amd.use_async_copy is None else knobs.amd.use_async_copy


def is_coexec_scheduler_enabled(base_arch):
    if knobs.amd.use_coexec_scheduler is not None:
        return knobs.amd.use_coexec_scheduler
    return base_arch == "gfx1250"


def is_expert_scheduling_enabled(base_arch):
    if knobs.amd.use_expert_scheduling is not None:
        return knobs.amd.use_expert_scheduling
    return base_arch == "gfx1250"


def get_llvm_flags(options):
    """LLVM command line flags for every LLVM pipeline run of a compilation.

    Each flag is either a bare option name, which is set to true, or
    "name=value". These are process-wide LLVM options: compilations sharing a
    process can only run in parallel while they use identical flags. Prefer
    per-function LLVM attributes (see make_llir) whenever LLVM offers one.
    """
    flags = []
    # InstCombine folds an extractelement/insertelement chain into a single
    # shufflevector only if SimplifyDemandedVectorElts can walk the whole
    # chain, and its depth limit defaults to 10. 32 covers the chain without
    # deepening the recursion further than needed.
    flags.append("instcombine-simplify-vector-elts-depth=32")
    # Discourage VGPR reuse that creates VALU-to-DS WAR hazards and requires
    # s_wait_alu va_vdst waits in expert scheduling mode.
    if options.arch == "gfx1250" and is_expert_scheduling_enabled(options.arch):
        flags.append("amdgpu-anti-hints-for-va-vdst")
    # User-requested options come last so they override the defaults above.
    flags.extend(f"{name}={value}" for name, value in options.llvm_cl_opts)
    return flags


def is_fpsan_supported(base_arch):
    return base_arch in ["gfx942", "gfx950", "gfx1250"]


def is_consan_supported(base_arch):
    return base_arch == "gfx1250"


def _parse_llvm_key_values(attrs, bare_value=""):
    if not isinstance(attrs, str):
        return tuple(attrs)
    parsed = []
    for attr in attrs.split(","):
        name, sep, value = attr.partition("=")
        name = name.strip()
        if name:
            parsed.append((name, value.strip() if sep else bare_value))
    return tuple(parsed)


@functools.lru_cache(None)
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@dataclass(frozen=True)
class HIPOptions:
    num_warps: int = 4
    waves_per_eu: int = 0
    num_stages: int = 2
    num_ctas: int = 1
    extern_libs: dict = None
    debug: bool = False
    sanitize_overflow: bool = True
    arch: str = None
    # We have native support for OCP fp8 variants since CDNA4/RDNA4. For earlier generations,
    # we software emulate the support for them.
    # UZ fp8 variants (fp8e4b8 and fp8e5b16) are natively supported for CDNA3. For other
    # architectures they are software emulated.
    supported_fp8_dtypes: Tuple[str] = ("fp8e4nv", "fp8e5", "fp8e5b16", "fp8e4b8")
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: Tuple[str] = ("ieee", 'bf16x3', 'bf16x6')
    enable_fp_fusion: bool = False
    launch_cooperative_grid: bool = False
    matrix_instr_nonkdim: int = 0
    kpack: int = 1
    allow_flush_denorm: bool = False
    max_num_imprecise_acc_default: int = 0
    backend_name: str = 'hip'
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False
    # WGP/CU execution mode for gfx11 and gfx120x; ignored on other targets.
    wgp_cu_mode: str = "wgp"

    # Experimental hint for how the AMD backend schedules a kernel's instructions. The only
    # recognized value is "mfma-schedule" (gfx942 and gfx950): run the MFMA scheduler on the optimized
    # LLVM IR. It interleaves the MFMAs of each hot loop with the memory operations that are
    # independent of them, keeping the matrix unit busy, and pins that order with
    # llvm.amdgcn.sched.barrier so LLVM's machine schedulers preserve it. Kernels without an
    # eligible loop are left untouched. MFMA accumulators pinned with `cd_regclass` keep their
    # pins next to the moved MFMAs.
    schedule_hint: str = ''

    # Experimental: run Triton's AMD loop scheduler/pipeliner on Gluon IR.
    # Gluon normally relies on explicit pipelines and skips these passes.
    gluon_auto_pipeline: bool = False

    # Experimental: intended for development and debugging; may change or be removed without notice.
    # Comma-separated LLVM function attributes; bare names are emitted as valueless attributes.
    # Example: llvm_fn_attrs="amdgpu-sched-strategy=iterative-ilp,noinline"
    llvm_fn_attrs: str | Tuple[Tuple[str, str], ...] = ""

    # Experimental: intended for development and debugging; may change or be removed without notice.
    # Comma-separated LLVM command line options applied to every LLVM pipeline run of this kernel;
    # bare names are set to true. Option names omit the leading dash.
    # Example: llvm_cl_opts="amdgpu-use-amdgpu-trackers,unroll-threshold=150"
    llvm_cl_opts: str | Tuple[Tuple[str, str], ...] = ""

    # Experimental: LLVM options forwarded only to the external HCU clang
    # codegen used by gfx938. This is separate from llvm_cl_opts because DTK
    # exposes target-specific options that upstream LLVM does not recognize.
    hygon_clang_mllvm: str | Tuple[Tuple[str, str], ...] = ""

    def __post_init__(self):
        if self.wgp_cu_mode not in ("wgp", "cu"):
            raise ValueError("wgp_cu_mode must be 'wgp' or 'cu'")
        # The arch without the "-strict" suffix.
        base_arch = self.arch.removesuffix("-strict")
        object.__setattr__(self, 'base_arch', base_arch)
        gfx_major = int(base_arch[3:-2])  # Drop "gfx" prefix and minor/patch number
        warp_size = 32 if gfx_major >= 10 else 64
        object.__setattr__(self, 'warp_size', warp_size)
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
            "num_warps must be a power of 2"

        if (self.arch == 'gfx950') and (self.kpack != 1):
            warnings.warn(
                f"kpack is deprecated starting from gfx950 and will be removed in later releases. So for now kpack = {self.kpack} will be overwritten to 1 to make transitioning easier."
            )
            object.__setattr__(self, 'kpack', 1)

        object.__setattr__(self, 'llvm_fn_attrs', _parse_llvm_key_values(self.llvm_fn_attrs))
        object.__setattr__(self, 'llvm_cl_opts', _parse_llvm_key_values(self.llvm_cl_opts, bare_value="true"))
        object.__setattr__(self, 'hygon_clang_mllvm',
                           _parse_llvm_key_values(self.hygon_clang_mllvm, bare_value="true"))

        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        for lib in ["ocml", "ockl"]:
            extern_libs[lib] = get_amd_bitcode_path(lib)
        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))

    def hash(self):
        hash_dict = dict(self.__dict__)
        # Linking is order-sensitive when libraries provide overlapping symbols.
        hash_dict["extern_libs"] = tuple((k, file_hash(v)) for k, v in hash_dict["extern_libs"])
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class HIPBackend(BaseBackend):
    supports_native_tensor_specialization = False

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'hip'

    def __init__(self, target: GPUTarget) -> None:
        if not isinstance(target.warp_size, int):
            try:
                warp_size = int(target.warp_size)
            except ValueError:
                raise ValueError(f"HIP backend expects a numeric warp_size, got '{target.warp_size}'")
            target = GPUTarget(target.backend, target.arch, warp_size)

        super().__init__(target)
        assert isinstance(target.arch, str)
        self.binary_ext = "hsaco"

    def get_target_name(self, options) -> str:
        return f"hip:{options.arch}"

    def parse_options(self, opts) -> Any:
        # Enable debug mode for ConSan, so device-side assertions are not optimized out
        if is_enabled(opts, "consan"):
            opts["debug"] = True
            opts["sanitize_overflow"] = False

        args = {'arch': knobs.runtime.override_arch or self.target.arch}
        if opts.get("schedule_hint", "") not in ("", "mfma-schedule"):
            raise ValueError(f"schedule_hint: unknown value {opts['schedule_hint']!r}; supported: 'mfma-schedule'")

        if opts.get("num_ctas", 1) > 1 and not amd.supports_multi_cta_launch(self.target.arch):
            raise ValueError(f"num_ctas > 1 not supported on {self.target.arch}")

        # Enable XF32 (TF32) for CDNA3 GPUs
        if self.target.arch == 'gfx942':
            allowed_dot_input_precisions = set(HIPOptions.allowed_dot_input_precisions)
            allowed_dot_input_precisions.update({'tf32'})
            args["allowed_dot_input_precisions"] = tuple(sorted(allowed_dot_input_precisions))

        if "supported_fp8_dtypes" not in opts:
            args["supported_fp8_dtypes"] = tuple(sorted(HIPOptions.supported_fp8_dtypes))

        if self.target.arch == 'gfx950':
            deprecated_fp8_dot_operand_dtypes = set(HIPOptions.deprecated_fp8_dot_operand_dtypes)
            deprecated_fp8_dot_operand_dtypes.update({"fp8e5b16", "fp8e4b8"})
            args["deprecated_fp8_dot_operand_dtypes"] = tuple(sorted(deprecated_fp8_dot_operand_dtypes))

        args.update({k: opts[k] for k in HIPOptions.__dataclass_fields__.keys() if k in opts and opts[k] is not None})
        args["enable_fp_fusion"] = knobs.language.fp_fusion_enabled(args.get("enable_fp_fusion"))
        return HIPOptions(**args)

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
        )

    def get_codegen_implementation(self, options):
        return {"min_dot_size": get_min_dot_size(self.target)}

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.hip import libdevice

        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        amd.load_dialects(ctx)
        instrument(ctx, point="load-dialects")

    @staticmethod
    def is_within_2gb(arg):
        MAX_INT_32 = 2**31 - 1
        if hasattr(arg, "ptr_range"):
            return arg.ptr_range() <= MAX_INT_32
        # Recognize torch.Tensor subclasses without importing torch during compilation.
        is_torch_tensor = any(cls.__module__ == "torch" and cls.__qualname__ == "Tensor" for cls in type(arg).__mro__)
        if is_torch_tensor and hasattr(arg, "untyped_storage"):
            return arg.untyped_storage().size() <= MAX_INT_32
        return False

    @staticmethod
    def parse_attr(desc):
        ret = BaseBackend.parse_attr(desc)
        if "S" in desc:
            ret += [["tt.pointer_range", 32]]
        return ret

    @staticmethod
    def get_tensor_specialization(arg, **kwargs):
        ret = BaseBackend.get_tensor_specialization(arg, **kwargs)
        if knobs.amd.use_buffer_ops and HIPBackend.is_within_2gb(arg):
            ret += "S"
        return ret

    @staticmethod
    def make_ttir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        if not amd.supports_tdm(options.arch):
            passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_unroll(pm)
        pm.run(mod, 'make_ttir')
        return mod

    @staticmethod
    def make_ttgir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.ttir.add_convert_to_ttgpuir(pm, f"hip:{options.arch}", options.num_warps, options.warp_size,
                                           options.num_ctas)
        pm.run(mod, 'make_ttgir_early')
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        emuTF32 = False
        passes.ttgpuir.add_coalesce(pm)
        passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_thread_locality(pm)
        amd.passes.ttgpuir.add_accelerate_matmul(pm, options.arch, options.matrix_instr_nonkdim, options.kpack)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        amd.passes.ttgpuir.add_optimize_epilogue(pm)
        amd.passes.ttgpuir.add_optimize_dot_operands(pm, options.arch)
        amd.passes.ttgpuir.add_hoist_layout_conversions(pm)
        amd.passes.ttgpuir.add_sink_layout_conversions(pm)

        passes.ttgpuir.add_fuse_nested_loops(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_canonicalizer(pm)

        use_async_copy = is_async_copy_enabled(options.base_arch)
        use_block_pingpong = is_pingpong_schedule_enabled(options.arch, use_async_copy)
        amd.passes.ttgpuir.add_optimize_descriptor_encoding(pm)
        amd.passes.ttgpuir.add_schedule_loops(pm, options.num_stages)
        amd.passes.ttgpuir.add_pipeline(pm, use_async_copy, use_block_pingpong)
        if use_async_copy:
            amd.passes.ttgpuir.add_coalesce_async_copy(pm, options.arch)
        amd.passes.ttgpuir.add_convert_to_tensor_ops(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_reduce_data_duplication(pm)
        if is_in_thread_transpose_enabled(options.arch):
            amd.passes.ttgpuir.add_in_thread_transpose(pm)
            passes.ttgpuir.add_remove_layout_conversions(pm)
        if use_block_pingpong and options.num_stages > 1:
            amd.passes.ttgpuir.add_block_pingpong(pm, options.num_stages)

        if knobs.amd.use_buffer_ops:
            amd.passes.ttgpuir.add_canonicalize_pointers(pm)
            passes.common.add_canonicalizer(pm)
            amd.passes.ttgpuir.add_convert_to_buffer_ops(
                pm,
                options.arch,
                knobs.amd.use_buffer_atomics,
                knobs.amd.buffer_ops_analyze_small_tensor_range,
            )
            amd.passes.ttgpuir.add_optimize_buffer_op_ptr(pm)

        amd.passes.ttgpuir.add_fold_true_cmpi(pm)
        amd.passes.ttgpuir.add_prepare_if_combining(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        if is_enabled(options, "fpsan") and is_fpsan_supported(options.base_arch):
            amd.passes.ttgpuir.add_fp_sanitizer(pm)
            passes.ttgpuir.add_fp_sanitizer(pm, options.fpsan_homomorphic_casts)
        pm.run(mod, 'make_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def gluon_to_ttgir(src, metadata, options):
        mod = src
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.gluon.add_inliner(pm)
        passes.gluon.add_infer_coalesced_encodings(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        passes.common.add_sccp(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.ttir.add_loop_unroll(pm)
        if options.gluon_auto_pipeline:
            amd.passes.ttgpuir.add_schedule_loops(pm, options.num_stages)
            amd.passes.ttgpuir.add_pipeline(pm, False, False)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)
        if is_enabled(options, "fpsan") and is_fpsan_supported(options.base_arch):
            passes.common.add_symbol_dce(pm)
        amd.passes.ttgpuir.add_warp_pipeline(pm)
        passes.ttgpuir.add_allocate_warp_groups(pm)

        if is_enabled(options, "fpsan") and is_fpsan_supported(options.base_arch):
            amd.passes.ttgpuir.add_fp_sanitizer(pm)
            passes.ttgpuir.add_fp_sanitizer(pm, options.fpsan_homomorphic_casts)

        pm.run(mod, 'gluon_to_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def make_llir(src, metadata, options):
        mod = src
        # TritonGPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        amd.passes.ttgpuir.add_update_async_wait_count(pm, options.arch)
        amd.passes.ttgpuir.add_warp_pipeline_conversion(pm, options.arch)
        passes.convert.add_scf_to_cf(pm)
        passes.gluon.add_inliner(pm)
        passes.convert.add_index_to_llvmir(pm)

        # Reserve LDS space for ConSan captures before allocation computes offsets.
        if is_enabled(options, "consan") and is_consan_supported(options.base_arch):
            passes.ttgpuir.add_prepare_consan_captures(pm, "amd")
        amd.passes.ttgpuir.add_allocate_shared_memory(pm, options.arch)
        # Instrumentation point here so an extension can override IRs above (e.g., ttir and ttgir).
        instrument(pm, point="ttgpuir-to-llvmir", context=mod.context)
        amd.passes.ttgpuir.add_membar(pm, options.arch)
        if is_enabled(options, "consan") and is_consan_supported(options.base_arch):
            passes.ttgpuir.add_concurrency_sanitizer(pm)
            passes.gluon.add_canonicalizer(pm)
            passes.common.add_cse(pm)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        ## __HIP_FTZ is used to control the denorm flushing behavior of exp2 op as follows:
        ## 1. If __HIP_FTZ = 1, exp2 flushes denorms in input and output regardless
        ##    of the value of kernel arg `allow_flush_denorm`.
        ## 2. If __HIP_FTZ = 0, whether exp2 flushes denorms in input and output
        ##    depends on the value of kernel arg `allow_flush_denorm`.
        ## 3. __HIP_FTZ is default to 1 and not exposed as a kernel argument.
        ##    For now it is used as a controller for developers only.
        __HIP_FTZ = True
        amd.passes.ttgpuir.add_to_llvmir(pm, options.arch, __HIP_FTZ, options.wgp_cu_mode == "cu")
        # Lower Proton segment values before warp specialization captures partition operands.
        instrument(pm, point="llvmir-to-llvm", context=mod.context)
        amd.passes.ttgpuir.add_warp_specialize_to_llvm(pm, options.arch)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)

        passes.convert.add_cf_to_llvmir(pm)
        passes.convert.add_arith_to_llvmir(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)

        if not knobs.compilation.disable_line_info and not knobs.compilation.dump_ir_extract_di_local_variables:
            passes.llvmir.add_di_scope(pm)

        amd.passes.ttgpuir.add_builtin_func_to_llvmir(pm, options.arch, __HIP_FTZ)
        # Cleanup leftover unrealized_conversion_casts before converted to LLVM.
        passes.convert.add_reconcile_unrealized_casts(pm)
        pm.run(mod, 'make_llir')

        if knobs.compilation.dump_ir_extract_di_local_variables:
            # comments below on why separate it
            if not knobs.compilation.disable_line_info:
                pm = ir.pass_manager(mod.context)
                pm.enable_debug()
                passes.llvmir.add_di_scope(pm)
                pm.run(mod, 'make_llir.disable_line_info')

            # insert dbg intrinsic with several DI Attribute including source
            # var name and type info note: unknown reason for now, but this
            # pass and add_di_scope has to be run separately, otherwise if we
            # put them into previous pipeline, it trigger a segmentfault without
            # any error message; could be due to a bug in mlir or pybind11
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            passes.llvmir.add_di_local_variable(pm)
            pm.run(mod, 'make_llir.dump_ir_extract_di_local_variables')

        # LLVM-IR (MLIR) -> LLVM-IR (LLVM)
        llvm.init_targets()
        context = llvm.context()
        llvm_mod = llvm.to_module(mod, context)
        llvm_processor = _get_llvm_processor(options.arch)
        target_triple = _get_target_triple(llvm_processor)
        amd.attach_target_triple(llvm_mod, llvm_processor)
        target_features = ''
        if knobs.compilation.enable_asan:
            target_features = '+xnack'
        llvm.attach_datalayout(llvm_mod, target_triple, llvm_processor, target_features, get_llvm_flags(options))

        # Set various control constants on the LLVM module so that device
        # libraries can resolve references to them.
        amd.set_isa_version(llvm_mod, llvm_processor)
        amd.set_abi_version(llvm_mod, 500)
        amd.set_bool_control_constant(llvm_mod, "__oclc_finite_only_opt", False)
        amd.set_bool_control_constant(llvm_mod, "__oclc_correctly_rounded_sqrt32", True)
        amd.set_bool_control_constant(llvm_mod, "__oclc_unsafe_math_opt", False)
        amd.set_bool_control_constant(llvm_mod, "__oclc_wavefrontsize64", options.warp_size == 64)

        # Set kernel attributes first given this may affect later optimizations.
        # The kernel is the only non-declaration function with external linkage;
        # instrumentation helpers (e.g. ConSan) use internal linkage.
        kernel_fn = next(
            (fn for fn in llvm_mod.get_functions() if not fn.is_declaration() and fn.is_external_linkage()), None)
        if not kernel_fn:
            raise RuntimeError("Could not find kernel function")
        kernel_fn.set_calling_conv(amd.CALLING_CONV_AMDGPU_KERNEL)

        cluster_dim = metadata["num_ctas"]
        kernel_fn.add_fn_attr("amdgpu-cluster-dims", f"{cluster_dim},1,1")
        # warp-specialization mutates num_warps
        total_warps_num = options.num_warps
        total_num_warps = src.get_int_attr("ttg.total-num-warps")
        if total_num_warps is not None:
            total_warps_num = total_num_warps
        kernel_fn.add_fn_attr("amdgpu-flat-work-group-size", f"1,{total_warps_num*options.warp_size}")
        kernel_fn.add_fn_attr("uniform-work-group-size", "true")
        # "amdgpu-waves-per-eu"="<min>[,<max>]" allows controlling the minimal and (optional)
        # maximal number of waves per SIMD. If <max> is omitted, then no restriction other than
        # whatever allowed by the hardware for occupancy.
        # Specifying "N,N" forces LLVM to focus on a single register budget, simplifies some
        # heuristics and may improve scheduling.
        if options.waves_per_eu != 0:
            kernel_fn.add_fn_attr("amdgpu-waves-per-eu", f"{options.waves_per_eu},{options.waves_per_eu}")

        if is_coexec_scheduler_enabled(options.base_arch) and options.num_warps <= 4:
            kernel_fn.add_fn_attr("amdgpu-sched-strategy", "coexec")

        denormal_mode = "preserve-sign" if options.allow_flush_denorm else "ieee"
        kernel_fn.add_fn_attr("denormal-fp-math-f32", denormal_mode)

        if knobs.compilation.enable_asan:
            kernel_fn.add_fn_target_feature("+xnack")
            kernel_fn.add_fn_asan_attr()
        if options.wgp_cu_mode == "cu":
            if knobs.compilation.enable_asan:
                raise ValueError("wgp_cu_mode='cu' is not supported together with TRITON_ENABLE_ASAN")
            if any(name == "target-features" for name, _ in options.llvm_fn_attrs):
                raise ValueError("llvm_fn_attrs cannot override 'target-features' when wgp_cu_mode='cu'")
            kernel_fn.add_fn_target_feature("+cumode")

        # Hint the compiler that we'd like the firmware to set the kernel arguments
        # to user SGPRs so that the kernel does not need to s_load its arguments
        # from memory.
        amd.set_all_fn_arg_inreg(kernel_fn)

        # Builtin device libraries are compiled for a generic target, so give
        # them the kernel's final target settings. User-provided attributes are
        # applied to the kernel after linking, so honor their override here.
        target_cpu = kernel_fn.get_fn_attr('target-cpu') or ''
        target_features = kernel_fn.get_fn_attr('target-features') or ''
        for name, value in options.llvm_fn_attrs:
            if name == 'target-cpu':
                target_cpu = value
            elif name == 'target-features':
                target_features = value
        # An absent or empty per-function CPU uses the target-machine default.
        target_cpu = target_cpu or llvm_processor

        if knobs.compilation.enable_asan:
            llvm.link_extern_libs(llvm_mod, [get_amd_bitcode_path("asanrtl")])
            libraries = [(name, get_amd_bitcode_path(name)) for name in ("ocml", "ockl")]
        else:
            libraries = [(name, path) for (name, path) in options.extern_libs if amd.need_extern_lib(llvm_mod, name)]
        bundled_libdir = Path(__file__).parent / 'lib'
        for name, path in libraries:
            # Only retarget the ocml/ockl bitcode that ships with Triton as it
            # is built for a generic target, so it is safe to stamp the kernel's
            # target-cpu/target-features onto it. Libraries from anywhere else
            # are linked as-is, keeping their own target attributes.
            if name in ('ocml', 'ockl') and Path(path).resolve() == (bundled_libdir / f'{name}.bc').resolve():
                llvm.link_extern_libs(llvm_mod, [path], target_cpu=target_cpu, target_features=target_features)
            else:
                llvm.link_extern_libs(llvm_mod, [path])

        if is_expert_scheduling_enabled(options.base_arch):
            # LLVM reads this attribute per function. Apply it after linking so
            # external device-library definitions are covered as well.
            for fn in llvm_mod.get_functions():
                if not fn.is_declaration():
                    fn.add_fn_attr("amdgpu-expert-scheduling-mode", "true")

        # Apply user-provided attributes after every attribute managed above so
        # that they take precedence.
        for name, value in options.llvm_fn_attrs:
            kernel_fn.remove_fn_attr(name)
            kernel_fn.add_fn_attr(name, value)

        llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3, llvm_processor, '', get_llvm_flags(options),
                             options.enable_fp_fusion, disable_vector_combine=True)

        # Architectures with architected SGPRs store the workgroup id in ttmp9 (X) and ttmp7 (Y[15:0], Z[31:16]).
        # These attributes are used to determine if Z should be masked out when loading Y. They are inferred during
        # optimize_module from calls to @llvm.amdgcn.workgroup.id.x/y/z(). We cannot rely on this because a
        # dispatch dimensions might be used even if there is no program_id() call for it.
        # Attributes provided through llvm_fn_attrs are kept.
        if amd.has_architected_sgprs(llvm_processor):
            user_attrs = {name for name, _ in options.llvm_fn_attrs}
            for dim in "xyz":
                attr = f"amdgpu-no-workgroup-id-{dim}"
                if attr not in user_attrs:
                    kernel_fn.remove_fn_attr(attr)

        # Opt-in MFMA scheduler, see the schedule_hint option (validated in parse_options).
        if options.schedule_hint == "mfma-schedule" and options.arch in ("gfx938", "gfx942", "gfx950"):
            # gfx938 follows the gfx942/CDNA3 execution and LDS throughput
            # model while LLVM lowering still uses upstream gfx942 intrinsics.
            schedule_arch = "gfx942" if _is_hygon_arch(options.arch) else options.arch
            amd.add_mfma_mem_schedule_pass(kernel_fn, schedule_arch)
        if options.arch == "gfx950":
            amd.add_mfma_valu_schedule_pass(kernel_fn)

        # Get some metadata
        metadata["num_warps"] = total_warps_num
        metadata["shared"] = src.get_int_attr("ttg.shared")
        metadata["global_scratch_size"] = src.get_int_attr("ttg.global_scratch_memory_size")
        metadata["global_scratch_align"] = src.get_int_attr("ttg.global_scratch_memory_alignment")
        metadata["profile_scratch_size"] = src.get_int_attr("ttg.profile_scratch_memory_size") or 0
        metadata["profile_scratch_align"] = src.get_int_attr("ttg.profile_scratch_memory_alignment") or 1

        amd.cleanup_bitcode_metadata(llvm_mod)
        # Add Triton and LLVM versions to the dumped IR.
        if knobs.compilation.dump_ir:
            llvm.add_version_info(llvm_mod)
        # Disable inlining of print related functions,
        # because inlining of these function could slow down compilation significantly
        amd.disable_print_inline(llvm_mod)
        llir = str(llvm_mod)
        return _adapt_llir_for_hygon(llir) if _is_hygon_arch(options.arch) else llir

    @staticmethod
    def make_amdgcn(src, metadata, options):
        # Find kernel names (there should only be one)
        # We get the name at the last possible step to accommodate `triton.compile`
        # on user-provided LLVM
        names = re.findall(r"define amdgpu_kernel void @([a-zA-Z_][a-zA-Z0-9_]*)", src)
        assert len(names) == 1
        metadata["name"] = names[0]
        # llvm -> hsaco
        flags = get_llvm_flags(options)
        features = ''
        target_triple = _get_target_triple(options.arch)
        ir_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()
        dump_file_id = names[0] + '_' + ir_hash

        disable_llvm_opt = knobs.getenv_bool("DISABLE_LLVM_OPT", False)
        disabled_passes = ""
        if not disable_llvm_opt:
            requested_passes = os.environ.get("DISABLE_LLVM_OPT", "")
            if requested_passes.lower() not in {"0", "false", "off"}:
                disabled_passes = requested_passes
        dump_llvm_ir = knobs.getenv_bool("LLVM_IR_ENABLE_DUMP", False)

        if _is_hygon_arch(options.arch) and (knobs.amd.dump_mir or knobs.amd.swap_mir):
            raise ValueError("MIR dump/swap is not supported by the external HCU codegen path")

        if knobs.amd.dump_mir:
            # translate_to_mir dumps both the pre-machine-scheduler MIR and, built
            # from that same MachineFunction, the scheduling DAG (a (bb, position)
            # edge list appended after the SCHEDULING DAG marker).
            _ = translate_to_mir(src, target_triple, options.arch, features, flags, options.enable_fp_fusion,
                                 dump_file_id, knobs.amd.dump_mir, disabled_passes, dump_llvm_ir)
        if knobs.amd.swap_mir_enable_misched and not knobs.amd.swap_mir:
            raise ValueError("TRITON_SWAP_MIR_ENABLE_MISCHED requires TRITON_SWAP_MIR to be set")
        if _is_hygon_arch(options.arch):
            amdgcn = _compile_hygon_amdgcn(src, target_triple, options.hygon_clang_mllvm)
        elif knobs.amd.swap_mir:
            amdgcn = translate_mir_to_asm(os.path.join(knobs.amd.swap_mir, dump_file_id + '.txt'), target_triple,
                                          options.arch, features, flags, options.enable_fp_fusion, False,
                                          knobs.amd.swap_mir_enable_misched, dump_llvm_ir)
        else:
            amdgcn = compile_amdgpu(
                src,
                target_triple,
                options.arch,
                features,
                flags=flags,
                enable_fp_fusion=options.enable_fp_fusion,
                disable_optimization=disable_llvm_opt,
                canonicalize_gep=False,
                disabled_passes=disabled_passes,
                dump_ir=dump_llvm_ir,
                enable_timing=knobs.getenv_bool("LLVM_ENABLE_TIMING", False),
            )
        if knobs.amd.dump_amdgcn:
            print("// -----// AMDGCN Dump //----- //")
            print(amdgcn)
        return amdgcn

    @staticmethod
    def make_hsaco(src, metadata, options):
        if _is_hygon_arch(options.arch):
            return _assemble_hygon_hsaco(src, _get_target_triple(options.arch))
        target_features = []
        if knobs.compilation.enable_asan:
            target_features.append('+xnack')
        hsaco = assemble_amdgcn(src, options.arch, ','.join(target_features))
        with tempfile.NamedTemporaryFile() as tmp_out:
            with tempfile.NamedTemporaryFile() as tmp_in:
                with open(tmp_in.name, "wb") as fd_in:
                    fd_in.write(hsaco)
                amd.link_hsaco(tmp_in.name, tmp_out.name)
            with open(tmp_out.name, "rb") as fd_out:
                ret = fd_out.read()
        return ret

    def add_stages(self, stages, options, language):
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options)
        elif language == Language.GLUON:
            stages["glir"] = lambda src, metadata: src
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)
        stages["amdgcn"] = lambda src, metadata: self.make_amdgcn(src, metadata, options)
        stages["hsaco"] = lambda src, metadata: self.make_hsaco(src, metadata, options)
        if knobs.runtime.add_stages_inspection_hook is not None:
            knobs.runtime.add_stages_inspection_hook(self, stages, options, language, None)

    @functools.lru_cache()
    def hash(self):
        codegen = get_amd_codegen_revision()
        if _is_hygon_arch(self.target.arch):
            # The final two compilation stages use HCU clang instead of the
            # bundled upstream AMD codegen library. Keep their caches isolated.
            return f'{self.target}-{codegen}-hcu-clang-{_get_hygon_clang_path()}'
        return f'{self.target}-{codegen}'
