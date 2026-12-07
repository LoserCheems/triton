# Copyright (c) 2026, Jingze Shi.
"""Validate and screen paired stride-64 LHS reads on gfx938 hardware."""

import argparse
import json
import os
import re
import statistics
from pathlib import Path

import torch
from triton.runtime import driver
from triton.testing import do_bench, do_bench_cudagraph
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from gemm_hygon import CONFIGS, bench, launch, resource_summary, torch_baseline
from hcu_wave_join_replay import replay


@gluon.jit
def _tags(out_ptr, STAGE: gl.constexpr, REVERSE: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    i = gl.arange(0, 8192, layout=layout)
    smem = gl.allocate_shared_memory(gl.uint64, [8192], shared)
    # Distinguish every word and both halves of every 64-bit result.
    tags = ((131072 + i.to(gl.uint64)) << 32) | (i.to(gl.uint64) + 1)
    smem.store(tags)
    gl.barrier()
    lane = gl.arange(0, 512, layout=layout)
    lane_offset = (511 - lane if REVERSE else lane) * 8
    addr_ty: gl.constexpr = gl.distributed_type(gl.uint32, [512], layout)
    base = gl.inline_asm("v_add_u32 $0, $1, $2", "=&v,v,v", [smem, lane_offset], addr_ty, is_pure=False)
    ty: gl.constexpr = gl.distributed_type(gl.uint64, [512], layout)
    a, b = gl.inline_asm(
        "; pair_tags_begin\n"
        f"ds_read_b64 $0, $2 offset:{STAGE * 16384 + 4096}\n"
        f"ds_read_b64 $1, $2 offset:{STAGE * 16384}\n"
        "s_waitcnt lgkmcnt(0)\n; pair_tags_end",
        "=&v,=&v,v", [base], (ty, ty), is_pure=False,
    )
    gl.amd.cdna3.buffer_store(a, out_ptr, lane)
    gl.amd.cdna3.buffer_store(b, out_ptr, lane + 512)


_READ = r"ds_read_b64 v\[(\d+):(\d+)\], (v\d+)(?: offset:(\d+))?"
_PAIR = re.compile(r"(?m)^[ \t]*" + _READ + r"[ \t]*\n[ \t]*" + _READ + r"[ \t]*$")
_WAIT = re.compile(r"(?m)^[ \t]*s_waitcnt lgkmcnt\(8\)[ \t]*$")


def _pair_line(first, last, addr, off0, off1):
    assert off0 - off1 == 4096 and off1 % 16384 == 0 and off0 < 65536
    return f"\tds_read2st64_b64 v[{first}:{last}], {addr} offset0:{off0 // 512} offset1:{off1 // 512}"


def _tag_isa(asm, pair, wait):
    start, end = (asm.index(f"; pair_tags_{which}") for which in ("begin", "end"))
    m = _PAIR.search(asm, start, end)
    assert m is not None
    lo, hi, addr0, off0, lo1, hi1, addr1, off1 = m.groups()
    assert addr0 == addr1
    old = [int(lo), int(hi), int(lo1), int(hi1)]
    assert old[0] + 1 == old[1] and old[2] + 1 == old[3] and len(set(old)) == 4
    next_v = re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm)
    assert next_v is not None
    scratch = (int(next_v[1]) + 3) // 4 * 4
    zero = "\n".join(f"\tv_mov_b32_e32 v{scratch + i}, 0" for i in range(4))
    if pair:
        load = _pair_line(scratch, scratch + 3, addr0, int(off0), int(off1 or 0))
    else:
        load = (
            f"\tds_read_b64 v[{scratch}:{scratch + 1}], {addr0} offset:{int(off0)}\n"
            f"\tds_read_b64 v[{scratch + 2}:{scratch + 3}], {addr0} offset:{int(off1 or 0)}"
        )
    snapshot = "\n".join(f"\tv_mov_b32_e32 v{dest}, v{scratch + i}" for i, dest in enumerate(old))
    body = f"{zero}\n{load}\n\ts_waitcnt lgkmcnt({wait})\n{snapshot}\n\ts_waitcnt lgkmcnt(0)\n"
    asm = asm[:m.start()] + body + asm[end:]
    return re.sub(r"(\.amdhsa_next_free_vgpr\s+)\d+", rf"\g<1>{scratch + 4}", asm, count=1)


def tag_probe(output):
    rows = []
    dst = torch.zeros(1024, device="cuda", dtype=torch.int64)
    i = torch.arange(512, device="cuda", dtype=torch.int64)
    for stage in range(4):
        for reverse in (False, True):
            control = _tags[(1,)](dst, stage, reverse, num_warps=8)
            position = (511 - i if reverse else i) + stage * 2048
            position = torch.cat((position + 512, position))
            expected = ((131072 + position) << 32) | (position + 1)
            torch.testing.assert_close(dst, expected, atol=0, rtol=0)
            for paired in (False, True):
                for wait in (0, 1, 2):
                    isa = _tag_isa(control.asm["amdgcn"], paired, wait)
                    binary = replay(control, isa, output / f"tag-s{stage}-r{int(reverse)}-p{int(paired)}-w{wait}")
                    # Early snapshots at nonzero thresholds are diagnostics, not
                    # a legal replacement for a fully drained tag load.
                    run = binary[(1, 1, 1)]
                    run(dst)
                    matches = ((dst == expected).reshape(2, 512).sum(dim=1)).tolist()
                    row = dict(stage=stage, reverse=reverse, paired=paired, wait=wait, matches=matches)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    if not wait:
                        assert matches == [512, 512], row
    (output / "tags.json").write_text(json.dumps(rows, indent=2))
    # If lgkmcnt(1) allowed any stale paired result, the single paired
    # instruction can remain outstanding at count 1. Conservative 6 for
    # two such reads plus four unchanged matrix reads in the new refill.
    assert any(row["paired"] and row["wait"] == 1 and row["matches"] != [512, 512] for row in rows)


def _stage_loop(asm, unroll):
    start = asm.index(".LBB0_1:")
    end = asm.index("s_cbranch_scc1 .LBB0_1", start)
    loop = asm[start:end]
    joins = list(_WAIT.finditer(loop))
    assert len(joins) == unroll
    assert len(re.findall(r"(?m)^\s*s_waitcnt vmcnt\(4\)\s*$", loop)) == unroll * 2
    return start, end, loop, joins


def pair_lds(asm, unroll, lhs_first=False):
    start, end, loop, joins = _stage_loop(asm, unroll)
    edits = [(m.start(), m.end(), "\ts_waitcnt lgkmcnt(6)") for m in joins]
    for step, join in enumerate(joins):
        left = joins[step - 1].end() if step else 0
        stage = loop[left:join.start()]
        pairs = list(_PAIR.finditer(stage))
        assert len(pairs) == 2 and stage.count("ds_read_m32x16_b16_alt") == 4
        assert len(re.findall(r"(?m)^\s*ds_read_b64\b", stage)) == 4
        paired = []
        for m in pairs:
            lo0, hi0, addr0, off0, lo1, hi1, addr1, off1 = m.groups()
            lo0, hi0, lo1, hi1 = map(int, (lo0, hi0, lo1, hi1))
            assert (hi0, lo1, hi1) == (lo0 + 1, lo0 + 2, lo0 + 3) and addr0 == addr1
            text = _pair_line(lo0, hi1, addr0, int(off0), int(off1 or 0))
            paired.append(text)
            edits.append((left + m.start(), left + m.end(), "" if lhs_first else text))
        if lhs_first:
            first = re.search(r"(?m)^[ \t]*ds_read_m32x16_b16_alt ", stage)
            assert first is not None and first.start() < pairs[0].start()
            assert not re.search(r"(?m)^[ \t]*(?:s_\w+|v_\w+|buffer_\w+) ",
                                 stage[first.start():pairs[-1].end()])
            point = left + first.start()
            edits.append((point, point, "\n".join(paired) + "\n"))
    for left, right, string in sorted(edits, reverse=True):
        loop = loop[:left] + string + loop[right:]
    return asm[:start] + loop + asm[end:]


def _early_vm_wait(asm, combined):
    """Wait for the same dependencies, in different order, on early waves."""
    pattern = re.compile(
        r"(?m)^[ \t]*s_waitcnt lgkmcnt\((\d+)\)[ \t]*\n"
        r"([ \t]*s_bitcmp1_b32 s\d+, 8)[ \t]*\n"
        r"[ \t]*s_cbranch_scc1 (\.Lhcu_wave_mmac_(\d+))[ \t]*\n"
        r"[ \t]*s_waitcnt vmcnt\(4\)[ \t]*\n[ \t]*s_barrier[ \t]*$"
    )

    def change(m):
        lgkm, compare, mma, step = m.groups()
        late = f".Lhcu_wait_lgkm_{step}"
        if not combined:
            return (f"{compare}\n\ts_cbranch_scc1 {late}\n\ts_waitcnt vmcnt(4)\n"
                    f"{late}:\n\ts_waitcnt lgkmcnt({lgkm})\n\ts_cbranch_scc1 {mma}\n\ts_barrier")
        return (f"{compare}\n\ts_cbranch_scc1 {late}\n\ts_waitcnt vmcnt(4) lgkmcnt({lgkm})\n"
                f"\ts_barrier\n\ts_branch {mma}\n{late}:\n\ts_waitcnt lgkmcnt({lgkm})")

    updated, count = pattern.subn(change, asm)
    assert count == 36
    return updated


def partial_prologue(asm, vm_wait):
    """Start on tiles 0 and 1 while the trailing ring slots fill."""
    end = asm.index(".LBB0_1:")
    entry = asm[:end]
    wait = list(re.finditer(r"(?m)^[ \t]*s_waitcnt vmcnt\(0\)[ \t]*$", entry))
    assert len(wait) == 1
    m = wait[0]
    copies = re.findall(r"(?m)^[ \t]*buffer_load_dwordx4 \S+, [^\n]* lds$", entry[:m.start()])
    assert len(copies) == 8
    assert len(re.findall(r"(?m)^[ \t]*s_barrier[ \t]*$", entry[m.end():])) == 2
    assert len(re.findall(r"(?m)^[ \t]*ds_read_", entry[m.end():])) == 8
    return asm[:m.start()] + f"\ts_waitcnt vmcnt({vm_wait})" + asm[m.end():]


def schedule_stores(asm, chunk):
    """Overlap the fixed BF16 packing and address arithmetic with stores."""
    match = re.compile(r"(?m)^[ \t]*([a-z][a-z0-9_]+)[ \t]+([^\n]+)$")
    instructions = list(match.finditer(asm))
    start = next(i for i, m in enumerate(instructions) if m[1] == "v_cvt_pk_bf16_f32")
    end = max(i for i, m in enumerate(instructions) if m[1] == "buffer_store_dword")
    epilogue = instructions[start:end + 1]
    store_positions = [i for i, m in enumerate(epilogue) if m[1] == "buffer_store_dword"]
    assert len(store_positions) == 64
    assert sum(m[1] == "v_cvt_pk_bf16_f32" for m in epilogue) == 64
    assert {m[1] for m in epilogue} <= {
        "v_cvt_pk_bf16_f32", "v_add_u32_e32", "v_or_b32_e32", "v_lshlrev_b32_e32", "s_mov_b32",
        "buffer_store_dword",
    }

    def regs(operands):
        for m in re.finditer(r"\b([vs])(?:(\d+)|\[(\d+):(\d+)\])", operands):
            prefix, single, lo, hi = m.groups()
            for index in [int(single)] if single else range(int(lo), int(hi) + 1):
                yield prefix, index

    writers, readers = {}, {}
    deps = []
    last_store = None
    for i, m in enumerate(epilogue):
        assert not re.search(r"\b(?:exec|vcc|scc)\b", m[2])
        if m[1] == "buffer_store_dword":
            reads, writes = set(regs(m[2])), set()
            ordering = {last_store} if last_store is not None else set()
            last_store = i
        else:
            dst, src = m[2].split(",", 1)
            reads, writes = set(regs(src)), set(regs(dst))
            assert len(writes) == 1
            ordering = set()
        ordering.update(writers[r] for r in reads | writes if r in writers)
        for w in writes:
            ordering.update(readers.get(w, set()))
        deps.append(ordering)
        for w in writes:
            writers[w] = i
            readers[w] = set()
        for r in reads - writes:
            readers.setdefault(r, set()).add(i)

    emitted = set()
    order = []

    def collect(i, pending):
        if i in emitted or i in pending:
            return
        for dep in deps[i]:
            collect(dep, pending)
        pending.add(i)

    for j in range(0, len(store_positions), chunk):
        pending = set()
        for i in store_positions[j:j + chunk]:
            collect(i, pending)
        order.extend(sorted(pending))
        emitted.update(pending)
    order.extend(i for i in range(len(epilogue)) if i not in emitted)
    ranks = {i: rank for rank, i in enumerate(order)}
    assert all(ranks[dep] < ranks[i] for i, required in enumerate(deps) for dep in required)
    for match, i in reversed(list(zip(epilogue, order))):
        asm = asm[:match.start()] + epilogue[i][0] + asm[match.end():]
    return asm


def tail_schedule(asm, carry, delay):
    """Consume the two ready ring slots before draining the final copies."""
    head = asm.index("s_cbranch_scc1 .LBB0_1")
    tail = asm[head:]
    drain = re.search(r"(?m)^[ \t]*s_waitcnt vmcnt\(0\) lgkmcnt\(0\)\n[ \t]*s_barrier[ \t]*$", tail)
    assert drain is not None
    mmac = list(re.finditer(r"(?m)^[ \t]*v_mmac_f32_16x16x16_bf16 ", tail))
    assert len(mmac) == 4 * 32
    reads = re.compile(r"(?m)^[ \t]*ds_read_(?:m32x16_b16_alt|b64) (v\[\d+:\d+\]),[^\n]*$")
    first = list(reads.finditer(tail, drain.end(), mmac[0].start()))
    third = list(reads.finditer(tail, mmac[63].end(), mmac[64].start()))
    assert len(first) == len(third) == 8
    edits = []
    if carry:
        last_join = list(_WAIT.finditer(asm, 0, head))
        assert len(last_join) == 36
        final_refill = asm[last_join[-2].end():last_join[-1].start()]
        # Last steady iteration already reads the tile at ring slot 0.
        # Preserve its physical operand bank and skip only the identical
        # tail reload, not address computations that other tail steps use.
        pending = list(reads.finditer(final_refill))
        assert len(pending) == 8 and [r[1] for r in pending] == [r[1] for r in first]
        assert not re.search(r"(?m)^[ \t]*(?:s_load|ds_write|buffer_load)", tail[drain.end():mmac[0].start()])
        edits.extend((r.start(), r.end(), "") for r in first)
        waits = re.finditer(r"(?m)^[ \t]*s_waitcnt lgkmcnt\(0\)[ \t]*$", tail)
        edits.extend((r.start(), r.end(), "") for r in waits if drain.end() < r.start() < mmac[0].start())
    if delay:
        edits += [
            (drain.start(), drain.end(), "\ts_waitcnt lgkmcnt(0)"),
            (third[0].start(), third[0].start(), "\ts_waitcnt vmcnt(0)\n\ts_barrier\n"),
        ]
    for left, right, code in sorted(edits, reverse=True):
        tail = tail[:left] + code + tail[right:]
    return asm[:head] + tail


def pipeline_tail(asm, unroll=36):
    """Reuse steady LDS addresses and overlap the final three reads."""
    head, branch, loop, joins = _stage_loop(asm, unroll)
    op = re.compile(r"(?m)^[ \t]*([a-z][a-z0-9_]+)[ \t]+([^\n]+)$")
    lds = re.compile(r"(?m)^[ \t]*ds_read_(?:m32x16_b16_alt|b64) "
                     r"(v\[\d+:\d+\]), (v\d+)(?: offset:(\d+))?[ \t]*$")
    fragments = []
    for step in range(3):
        left = joins[step - 1].end() if step else 0
        reads = list(lds.finditer(loop, left, joins[step].start()))
        assert len(reads) == 8
        assert all(int(m[3] or 0) // 16384 == step + 1 for m in reads)
        fragments.append(reads)
    live_bases = {m[2] for part in fragments for m in part}
    for m in op.finditer(loop):
        # First operand is a def for the vector instructions used by this
        # loop. Neither the MMAC nor its refill can change an LDS base.
        if m[1].startswith(("v_", "ds_")):
            dst = m[2].split(",", 1)[0]
            if dst.startswith("v["):
                lo, hi = map(int, dst[2:-1].split(":"))
                assert not live_bases & {f"v{i}" for i in range(lo, hi + 1)}
            else:
                assert dst not in live_bases

    end = asm.index("s_cbranch_scc1 .LBB0_1", head)
    tail = asm[end:]
    ready = re.search(r"(?m)^[ \t]*s_waitcnt vmcnt\(0\) lgkmcnt\(0\)\n[ \t]*s_barrier[ \t]*$", tail)
    assert ready is not None and end == branch
    mmacs = [m for m in op.finditer(tail, ready.end()) if m[1] == "v_mmac_f32_16x16x16_bf16"]
    assert len(mmacs) == 128
    original_tail = list(op.finditer(tail, ready.end(), mmacs[-1].end()))
    preserved = [
        m for m in original_tail
        if m[2] in ("v176, s16, v184", "s1, s1, 0xffff", "v176, 0x4f, v176")
    ]
    assert len(preserved) == 3
    remaining = [m for m in original_tail if m not in preserved and not m[1].startswith(("ds_read_", "v_mmac_"))]
    assert {m[1] for m in remaining} <= {"s_waitcnt", "v_add_u32_e32", "v_add_u32", "v_mov_b32_e32"}
    assert all(m[2].startswith(("v128,", "v129,", "v130,", "v136,", "v140,", "v144,", "v145,",
                               "v146,", "v152,", "lgkmcnt(0)")) for m in remaining)
    tail_banks = list(lds.finditer(tail, ready.end(), mmacs[-1].end()))
    assert len(tail_banks) == 32
    previous = list(lds.finditer(loop, joins[-2].end(), joins[-1].start()))
    assert [m[1] for m in previous] == [m[1] for m in tail_banks[:8]]
    assert all(int(m[3] or 0) < 16384 for m in previous)
    for step, reads in enumerate(fragments):
        assert [m[1] for m in reads] == [m[1] for m in tail_banks[(step + 1) * 8:(step + 2) * 8]]
    code = ["\t" + m[0].strip() for m in preserved]
    for i in range(4):
        if i < 3:
            code.extend("\t" + m[0].strip() for m in fragments[i])
        code.extend("\t" + m[0].strip() for m in mmacs[i * 32:(i + 1) * 32])
        if i < 3:
            code.append("\ts_waitcnt lgkmcnt(0)")
    for i, m in reversed(list(enumerate(original_tail))):
        tail = tail[:m.start()] + ("\n".join(code) if not i else "") + tail[m.end():]
    return asm[:end] + tail


def fold_store_offsets(asm, packed_registers=None, row_override=None):
    """Use 16 row bases and dword store immediates for the 64 packed columns."""
    match = re.compile(r"(?m)^[ \t]*([a-z][a-z0-9_]+)[ \t]+([^\n]+)$")
    instructions = list(match.finditer(asm))
    last_pack = max(i for i, m in enumerate(instructions) if m[1] == "v_cvt_pk_bf16_f32")
    last_store = max(i for i, m in enumerate(instructions) if m[1] == "buffer_store_dword")
    epilogue = instructions[last_pack + 1:last_store + 1]
    first_add = re.fullmatch(r"v\d+, 0x2000, (v\d+)", epilogue[0][2])
    lane = next(m for m in epilogue if m[1] == "v_or_b32_e32" and ", 16, " in m[2])
    lane_reg = lane[2].split(", ")[2]
    row_reg = first_add[1]
    assert row_reg != lane_reg and re.fullmatch(r"v\d+", lane_reg)
    # Tuple: row root, lane root, row displacement, column displacement, shift.
    syms = {row_reg: (1, 0, 0, 0, 0), lane_reg: (0, 1, 0, 0, 0)}
    stores, desc, clobbers = {}, [], set()
    for m in epilogue:
        op, text = m.groups()
        dst, *parts = text.split(", ")
        if op == "buffer_store_dword":
            assert len(parts) == 3 and parts[1:] == ["s[0:3]", "0 offen"]
            row, lane, delta_r, delta_c, shift = syms[parts[0]]
            assert (row, lane, shift) == (1, 1, 2) and (delta_r, delta_c) not in stores
            stores[delta_r, delta_c] = dst
            continue
        if op == "s_mov_b32":
            assert dst in ("s2", "s3") and not stores
            desc.append(m[0])
            continue
        clobbers.add(dst)
        a, b = parts
        if op == "v_add_u32_e32":
            delta = int(a, 0)
            row, lane, dr, dc, shift = syms[b]
            assert (row, lane, dc, shift) == (1, 0, 0, 0) and delta % 8192 == 0
            value = (row, lane, dr + delta, dc, shift)
        elif op == "v_or_b32_e32":
            if a.isdecimal():
                row, lane, dr, dc, shift = syms[b]
                assert (row, lane, dr, dc, shift) == (0, 1, 0, 0, 0) and int(a) in (16, 32, 48)
                value = (0, 1, 0, int(a), 0)
            else:
                row, no_lane, dr, zero, shift = syms[a]
                no_row, lane, zero2, dc, shift2 = syms[b]
                assert (row, no_lane, no_row, lane, zero, zero2, shift, shift2) == (1, 0, 0, 1, 0, 0, 0, 0)
                value = (row, lane, dr, dc, 0)
        else:
            assert op == "v_lshlrev_b32_e32" and a == "2"
            *expr, shift = syms[b]
            assert shift == 0
            value = (*expr, 2)
        syms[dst] = value
    expected = {(row, col) for row in range(0, 16 * 8192, 8192) for col in (0, 16, 32, 48)}
    assert stores.keys() == expected and len(set(stores.values())) == 64 and len(desc) == 2
    assert re.match(r"\s*s_endpgm\b", re.sub(r"(?m)^\s*(?:[.;]|\.loc)[^\n]*$", "", asm[epilogue[-1].end():]))
    # Reuse registers already overwritten by the original address code.
    # Neither scratch is a live output value or an input address root.
    if packed_registers is not None:
        assert packed_registers.keys() == set(stores.values()) and row_override is not None
        stores = {offset: packed_registers[reg] for offset, reg in stores.items()}
        row_reg = row_override
    dead = clobbers - set(stores.values()) - {row_reg, lane_reg}
    base, addr = sorted(dead, key=lambda r: int(r[1:]))[:2]
    code = [*desc, f"\tv_or_b32_e32 {base}, {row_reg}, {lane_reg}", f"\tv_lshlrev_b32_e32 {base}, 2, {base}"]
    for row in range(0, 16 * 8192, 8192):
        if row:
            code.append(f"\tv_add_u32_e32 {addr}, {row * 4}, {base}")
        for col in (0, 16, 32, 48):
            offset = f" offset:{col * 4}" if col else ""
            data = stores[row, col]
            code.append(f"\tbuffer_store_dword {data}, {addr if row else base}, s[0:3], 0 offen{offset}")
    # Preserve all labels/debug directives, but take the instruction body
    # from the symbolic rewrite. None of these blocks has control flow.
    patches = [(m.start(), m.end(), "\n".join(code) if i == 0 else "") for i, m in enumerate(epilogue)]
    for left, right, new in reversed(patches):
        asm = asm[:left] + new + asm[right:]
    return asm


def direct_pack_store(asm):
    """Read all physical MMAC accumulators in place, eliminating pack moves."""
    match = re.compile(r"(?m)^[ \t]*([a-z][a-z0-9_]+)[ \t]+([^\n]+)$")
    ins = list(match.finditer(asm))
    last_mmac = max(i for i, m in enumerate(ins) if m[1] == "v_mmac_f32_16x16x16_bf16")
    pack = [m for m in ins[last_mmac + 1:] if m[1] == "v_cvt_pk_bf16_f32"]
    assert len(pack) == 64
    prep = [m for m in ins[last_mmac + 1:] if m.start() < pack[0].start()]
    assert {m[1] for m in prep} <= {
        "v_lshl_or_b32", "v_lshl_add_u32", "v_mov_b32_e32", "v_and_b32_e32",
        "s_lshl_b32", "v_or_b32_e32", "s_nop",
    }
    row = [m for m in prep if m[1] == "v_lshl_add_u32"]
    assert len(row) == 1
    row_base = row[0][2].split(", ", 1)[0]
    assert row_base in ("v0", "v1") and row[0][2] == f"{row_base}, v169, 11, s2"
    assert sum(m[1] == "s_nop" for m in prep) == 1
    moves = [m for m in prep if m[1] == "v_mov_b32_e32"]
    origins = {}
    for m in moves:
        clone, original = m[2].split(", ")
        assert int(clone[1:]) >= 128 and int(original[1:]) < 128 and clone not in origins
        origins[clone] = original
    addr_regs = {r for m in prep if m[1] != "v_mov_b32_e32" for r in re.findall(r"\bv\d+\b", m[2])}
    assert not origins.keys() & addr_regs
    assert addr_regs - {row_base} <= {"v169", "v178"}

    used, packed_regs, cvts = [], {}, []
    for m in pack:
        dest, lo, hi = m[2].split(", ")
        assert dest == lo
        left, right = origins.get(lo, lo), origins.get(hi, hi)
        assert row_base not in (lo, hi)  # the accumulator must come through a copy.
        packed_regs[dest] = left
        used.extend((left, right))
        cvts.append(f"\tv_cvt_pk_bf16_f32 {left}, {left}, {right}")
    assert sorted(int(v[1:]) for v in used) == list(range(128))
    # Rewrite stores first (all their positions are after the original packs).
    # Preserve the old row-base expression in the dead high register v169.
    asm = fold_store_offsets(asm, packed_regs, row_override="v169")
    edits = [(m.start(), m.end(), "") for m in moves]
    edits.append((row[0].start(), row[0].end(), row[0][0].replace(f"{row_base},", "v169,", 1)))
    edits.extend((m.start(), m.end(), cvt) for m, cvt in zip(pack, cvts))
    for left, right, code in sorted(edits, reverse=True):
        asm = asm[:left] + code + asm[right:]
    return asm


def duplicate_folded_loop(asm, late_pad=0, chunk=36, unroll=36):
    """Dispatch once per wave without changing the folded refill setup."""
    start = asm.index(".LBB0_1:")
    end = asm.index("\n", asm.index("s_cbranch_scc1 .LBB0_1", start)) + 1
    loop = asm[start:end]
    joins = [
        re.compile(
            rf"(?m)^[ \t]*s_bitcmp1_b32 (s\d+), 8\n[ \t]*s_cbranch_scc{bit} \.Lhcu_wave_{label}_\d+[ \t]*\n"
            rf"([ \t]*s_waitcnt vmcnt\(4\)[ \t]*\n[ \t]*s_barrier[ \t]*\n)\.Lhcu_wave_{label}_\d+:[ \t]*\n"
        )
        for bit, label in ((1, "mmac"), (0, "joined"))
    ]
    predicates = [m[1] for joint in joins for m in joint.finditer(loop)]
    assert len(predicates) == 2 * unroll and len(set(predicates)) == 1
    if chunk != unroll:
        assert unroll % chunk == 0 and late_pad == 0
        head = loop.index("\n") + 1
        stage_ends = [m.end() for m in joins[1].finditer(loop)]
        assert len(stage_ends) == unroll
        parts = [loop[:head]]
        for step in range(0, unroll, chunk):
            begin = stage_ends[step - 1] if step else head
            block = loop[begin:stage_ends[step + chunk - 1]]
            early = joins[1].sub("", joins[0].sub(r"\g<2>", block))
            late = joins[1].sub(r"\g<2>", joins[0].sub("", block))
            assert all(s.count("s_barrier") == chunk and "s_cbranch_" not in s for s in (early, late))
            late = re.sub(r"(?m)^\.Ltmp\d+:[ \t]*\n", "", late)
            tail_label, exit_label = f".Lhcu_chunk_late_{step}", f".Lhcu_chunk_join_{step}"
            parts.extend((
                f"\ts_bitcmp1_b32 {predicates[0]}, 8\n\ts_cbranch_scc1 {tail_label}\n",
                early, f"\ts_branch {exit_label}\n{tail_label}:\n", late, f"{exit_label}:\n",
            ))
        rest = loop[stage_ends[-1]:]
        assert rest.count("s_cbranch_scc1 .LBB0_1") == 1 and "s_cmp_" in rest
        return asm[:start] + "".join(parts) + rest + asm[end:]
    early = joins[1].sub("", joins[0].sub(r"\g<2>", loop))
    late = joins[1].sub(r"\g<2>", joins[0].sub("", loop))
    assert all(s.count("s_barrier") == unroll and s.count("s_cbranch_") == 1 for s in (early, late))
    late = re.sub(r"(?m)^\.Ltmp\d+:[ \t]*\n", "", late).replace(".LBB0_1", ".Lhcu_wave_late_folded")
    dispatch = f"\ts_bitcmp1_b32 {predicates[0]}, 8\n\ts_cbranch_scc1 .Lhcu_wave_late_folded\n"
    assert late_pad % 4 == 0
    pad = "\ts_nop 0\n" * (late_pad // 4)
    return asm[:start] + dispatch + early + "\ts_branch .Lhcu_wave_done_folded\n" + pad + late + (
        ".Lhcu_wave_done_folded:\n" + asm[end:]
    )


def shift_entry(asm, padding, alignment=8):
    """Shift the entry PC by an aligned amount without executing padding."""
    assert padding % 256 == 0
    pattern = r"(?m)^gemm_explicit_packed_pipeline_kernel:"
    if alignment != 8:
        entry = re.search(pattern, asm)
        assert entry is not None
        prefix, count = re.subn(r"(?m)^[ \t]*\.p2align[ \t]+8[ \t]*$",
                                f"\t.p2align {alignment}", asm[:entry.start()])
        assert count == 1
        asm = prefix + asm[entry.start():]
    padded, count = re.subn(pattern, f"\t.space {padding}, 0\ngemm_explicit_packed_pipeline_kernel:", asm)
    assert count == 1
    return padded


def swap_refills(asm, reorder):
    """Isolate DTL order with a matched extra-m0 control."""
    start, end, loop, joins = _stage_loop(asm, 36)
    raw = re.compile(r"(?m)^[ \t]*buffer_load_dwordx4 v\d+, [^\n]* offen lds$")
    structured = re.compile(r"(?m)^[ \t]*buffer_load_dwordx4 v\[\d+:\d+\], [^\n]* idxen offen(?: offset:\d+)? lds$")
    m0 = re.compile(r"(?m)^[ \t]*s_(?:mov_b32|sub_u32) m0, [^\n]+$")
    edits = []
    for step, join in enumerate(joins):
        left = joins[step - 1].end() if step else 0
        stage = loop[left:join.start()]
        raw_copies, structured_copies = list(raw.finditer(stage)), list(structured.finditer(stage))
        writes = list(m0.finditer(stage))
        assert len(raw_copies) == len(structured_copies) == 1 and len(writes) == 2
        raw_cp, structured_cp = raw_copies[0], structured_copies[0]
        assert writes[0].end() < raw_cp.start() < writes[1].start() < structured_cp.start()
        assert "s_mov_b32" in writes[0][0]
        gap = stage[raw_cp.end():structured_cp.start()]
        ops = re.findall(r"(?m)^\s*([a-z]\w+)[ \t]", gap)
        assert ops in (["s_mov_b32"], ["s_sub_u32"]), ops
        if reorder:
            body = f"{writes[1][0]}\n{structured_cp[0]}\n{writes[0][0]}\n{raw_cp[0]}"
            edits.append((left + raw_cp.start(), left + structured_cp.end(), body))
        else:
            edits.append((left + raw_cp.start(), left + raw_cp.start(), writes[0][0] + "\n"))
    for l, r, string in reversed(edits):
        loop = loop[:l] + string + loop[r:]
    return asm[:start] + loop + asm[end:]


def _paired_measure(fns, graph):
    """Alternate per dispatch so every mode sees the same event/clock jitter."""
    di = driver.active.get_device_interface()
    cache = driver.active.get_empty_cache_for_benchmark()
    names = list(fns)
    for fun in fns.values():
        for _ in range(128):  # >50 ms at the measured 4096 latency.
            fun()
    di.synchronize()
    events = {
        name: [(di.Event(enable_timing=True), di.Event(enable_timing=True)) for _ in range(256)]
        for name in names
    }
    for i in range(256):
        phase = i % len(names)
        for name in names[phase:] + names[:phase]:
            start, end = events[name][i]
            driver.active.clear_cache(cache)
            start.record()
            fns[name]()
            end.record()
    di.synchronize()
    rows = []
    for name in names:
        samples = [start.elapsed_time(end) for start, end in events[name]]
        ms = sorted(samples)
        row = dict(mode=name, samples=samples, mean_ms=statistics.mean(samples), median_ms=statistics.median(samples),
                   min_ms=ms[0], p95_ms=ms[int(0.95 * (len(ms) - 1))], max_ms=ms[-1])
        if graph:
            row["graph_ms"] = do_bench_cudagraph(fns[name], rep=100, return_mode="median")
        rows.append(row)
    return rows


def _benchmark(output, sizes, modes, profile=False, interleave=0, paired=0, graph=False, offsets_mib=(0, 0, 0),
               sweep_input=None, prewarm=False, seed=0):
    cfg = next(c for c in CONFIGS if c.name == "m256n256k16w8x4y2")
    rows = []
    os.environ["GFX938_GEMM_DTL_IMMEDIATE"] = "1"
    if "native" not in modes:
        os.environ["GFX938_GEMM_COMPACT_WAVE"] = "0"
    for n in sizes:
        torch.manual_seed(seed)
        if any(offsets_mib):
            def alloc(mib):
                skip = mib * 1024**2 // 2
                buf = torch.empty(n * n + skip, device="cuda", dtype=torch.bfloat16)
                return buf.narrow(0, skip, n * n).view(n, n)

            a, b, out = (alloc(mib) for mib in offsets_mib)
            a.normal_()
            b.normal_()
        else:
            a = torch.randn((n, n), device="cuda", dtype=torch.bfloat16)
            b = torch.randn_like(a)
            out = torch.empty_like(a)
        ref = torch.empty_like(a)
        if sweep_input:
            # Allocate once so executable handles and the other two data
            # pointers stay fixed; the selected buffer changes page color.
            initial = {"a": a, "b": b, "c": out}[sweep_input]
            backing = torch.empty(n * n + 4 * 1024**2, dtype=a.dtype, device=a.device)
            shifted = backing.narrow(0, 0, n * n).view(n, n)
            if sweep_input == "a":
                a = shifted.copy_(initial)
            elif sweep_input == "b":
                b = shifted.copy_(initial)
            else:
                out = shifted
        if profile or interleave or paired:
            torch.mm(a, b, out=ref)
        else:
            torch_ms = torch_baseline(a, b, ref, 50, 100)
        program = launch(a, b, out, cfg, "explicit-ring4-packed-pipeline")
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, atol=0.5, rtol=5e-2)
        asm = program.asm["amdgcn"]
        runs = {}
        for mode in modes:
            if mode in ("pair", "pair-first", "pair-combined"):
                if n == 8192:
                    continue  # ring2 is intentionally untouched.
                isa = pair_lds(asm, {1024: 20, 2048: 4, 4096: 36}[n], lhs_first=mode == "pair-first")
                if mode == "pair-combined":
                    isa = _early_vm_wait(isa, combined=True)
            elif mode in ("vm-first", "combined"):
                if n != 4096:
                    continue
                isa = _early_vm_wait(asm, combined=mode == "combined")
            elif mode in ("warmup2", "warmup4", "warmup4-pair"):
                if n == 8192:
                    continue
                isa = partial_prologue(asm, 2 if mode == "warmup2" else 4)
                if mode == "warmup4-pair":
                    isa = pair_lds(isa, {1024: 20, 2048: 4, 4096: 36}[n])
            elif mode in ("duplicate-folded-quarters", "duplicate-folded-quarters-epilogue"):
                if n != 4096:
                    continue
                unroll = int(os.getenv("GFX938_GEMM_UNROLL_TUNE", "36"))
                assert unroll in (12, 28, 36)
                prefix = asm
                if mode.endswith("-epilogue"):
                    prefix = direct_pack_store(pipeline_tail(asm, unroll=unroll))
                isa = duplicate_folded_loop(pair_lds(partial_prologue(prefix, 4), unroll), chunk=unroll // 4,
                                             unroll=unroll)
            elif mode.startswith("duplicate-folded"):
                if n != 4096:
                    continue
                if "-max" in mode:
                    optimized = tail_schedule(fold_store_offsets(asm), carry=True, delay=False)
                    asm_to_duplicate = pair_lds(partial_prologue(optimized, 4), 36)
                elif mode != "duplicate-folded":
                    asm_to_duplicate = pair_lds(partial_prologue(asm, 4), 36)
                else:
                    asm_to_duplicate = asm
                suffix = mode.partition("-pad")[2]
                chunk = mode.partition("-chunk")[2]
                isa = duplicate_folded_loop(asm_to_duplicate, late_pad=int(suffix) if suffix else 0,
                                            chunk=int(chunk) if chunk else 36)
                if "-pc" in mode:
                    isa = shift_entry(isa, int(mode.partition("-pc")[2]))
                elif "-align" in mode:
                    isa = shift_entry(isa, 512, alignment=int(mode.partition("-align")[2]))
            elif mode.startswith("direct-pack"):
                if n != 4096:
                    continue
                isa = direct_pack_store(asm)
                if mode.endswith("-combined"):
                    isa = tail_schedule(isa, carry=True, delay=False)
                    isa = pair_lds(partial_prologue(isa, 4), 36)
            elif mode.startswith("store-offset"):
                if n != 4096:
                    continue
                isa = fold_store_offsets(asm)
                if mode.endswith("-combined"):
                    isa = pair_lds(partial_prologue(isa, 4), 36)
                elif mode.endswith("-carry"):
                    isa = tail_schedule(isa, carry=True, delay=False)
                    isa = pair_lds(partial_prologue(isa, 4), 36)
            elif mode.startswith("store"):
                if n != 4096:
                    continue
                head, _, combo = mode.partition("-")
                isa = schedule_stores(asm, int(head.removeprefix("store")))
                if combo:
                    isa = pair_lds(partial_prologue(isa, 4), 36)
            elif mode in ("tail-pipeline", "tail-pipeline-combined"):
                if n != 4096:
                    continue
                isa = pipeline_tail(asm)
                if mode.endswith("-combined"):
                    isa = pair_lds(partial_prologue(direct_pack_store(isa), 4), 36)
            elif mode.startswith("tail"):
                if n != 4096:
                    continue
                isa = tail_schedule(asm, carry=mode != "tail-drain", delay=mode != "tail-carry")
                if mode == "tail-combined":
                    isa = pair_lds(partial_prologue(isa, 4), 36)
            elif mode in ("duplicate-m0", "structured-first"):
                if n != 4096:
                    continue
                isa = swap_refills(asm, reorder=mode == "structured-first")
            else:
                isa = asm
            if mode == "native":
                binary = program
                (output / f"s{n}-native.amdgcn").write_text(asm)
            else:
                binary = replay(program, isa, output / f"s{n}-{mode}")
            run = binary[(n // 256, n // 256, 1)]
            out.fill_(float("nan"))
            run(a, b, out)
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, atol=0.5, rtol=5e-2)
            if interleave or paired:
                runs[mode] = (run, resource_summary(binary))
                continue
            if profile:
                for _ in range(30):
                    run(a, b, out)
                torch.cuda.synchronize()
                continue
            ms = bench(lambda: run(a, b, out), 50, 100)
            row = dict(size=n, mode=mode, torch_ms=torch_ms, gluon_ms=ms, ratio=torch_ms / ms,
                       tflops=2 * n**3 / (1e9 * ms), resources=resource_summary(binary))
            rows.append(row)
            print(json.dumps(row), flush=True)
            (output / "results.json").write_text(json.dumps(rows, indent=2))
        if interleave or paired:
            (output / "addresses.json").write_text(json.dumps({
                label: hex(tensor.data_ptr()) for label, tensor in (("a", a), ("b", b), ("out", out), ("ref", ref))
            }, indent=2))
            times = []
            names = ["torch", *runs]
            order = names[:]
            if prewarm:
                # Stabilize the benchmark/event submission path equally for
                # every kernel before any measurement is reported.
                do_bench(lambda: torch.mm(a, b, out=ref), warmup=50, rep=100)
                for run, _ in runs.values():
                    do_bench(lambda: run(a, b, out), warmup=50, rep=100)
            for trial in range(interleave or paired):
                if sweep_input:
                    shift_mib = (trial % 5) * 2
                    shifted = backing.narrow(0, shift_mib * 1024**2 // 2, n * n).view(n, n)
                    if sweep_input == "a":
                        a = shifted.copy_(initial)
                    elif sweep_input == "b":
                        b = shifted.copy_(initial)
                    else:
                        out = shifted
                    for name, (run, _) in runs.items():
                        out.fill_(float("nan"))
                        run(a, b, out)
                        torch.cuda.synchronize()
                        torch.testing.assert_close(out, ref, atol=0.5, rtol=5e-2, msg=f"{name} offset {shift_mib}")
                trial_rows = []
                fns = {mode: ((lambda: torch.mm(a, b, out=ref)) if mode == "torch" else
                              (lambda mode=mode: runs[mode][0](a, b, out))) for mode in order}
                if paired:
                    trial_rows = _paired_measure(fns, graph)
                else:
                    for mode, fun in fns.items():
                        samples = do_bench(fun, warmup=50, rep=100, return_mode="all")
                        sorted_ms = sorted(samples)
                        n_sample = len(samples)
                        data = dict(mode=mode, samples=samples, mean_ms=statistics.mean(samples),
                                    median_ms=statistics.median(samples), p95_ms=sorted_ms[int((n_sample - 1) * 0.95)],
                                    min_ms=min(samples), max_ms=max(samples))
                        trial_rows.append(data)
                torch_ms = next(r["mean_ms"] for r in trial_rows if r["mode"] == "torch")
                torch_median = next(r["median_ms"] for r in trial_rows if r["mode"] == "torch")
                for data in trial_rows:
                    row = {k: v for k, v in data.items() if k != "samples"}
                    row.update(size=n, trial=trial, ratio=torch_ms / data["mean_ms"],
                               median_ratio=torch_median / data["median_ms"],
                               tflops=2 * n**3 / (1e9 * data["mean_ms"]))
                    if sweep_input:
                        row.update(pointer_axis=sweep_input, pointer_shift_mib=shift_mib,
                                   shifted_ptr=hex(shifted.data_ptr()))
                    print(json.dumps(row), flush=True)
                    rows.append(row)
                times.append(trial_rows)
                order = order[1:] + order[:1]
                (output / "samples.json").write_text(json.dumps(times))
                (output / "results.json").write_text(json.dumps(rows, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tags", action="store_true")
    parser.add_argument("--sizes", nargs="+", type=int, default=[4096])
    parser.add_argument("--modes", nargs="+", choices=(
        "identity", "native", "pair", "pair-first", "pair-combined", "vm-first", "combined",
        "duplicate-m0", "structured-first",
        "warmup2", "warmup4", "warmup4-pair",
        "store4", "store8", "store16", "store32", "store8-combined", "store16-combined",
        "store-offset", "store-offset-combined", "store-offset-carry",
        "direct-pack", "direct-pack-combined",
        "duplicate-folded", "duplicate-folded-combined", "duplicate-folded-pad4",
        "duplicate-folded-pad16", "duplicate-folded-pad32",
        "duplicate-folded-chunk2", "duplicate-folded-chunk3", "duplicate-folded-chunk4",
        "duplicate-folded-chunk6", "duplicate-folded-chunk9", "duplicate-folded-chunk12",
        "duplicate-folded-chunk18",
        "duplicate-folded-quarters", "duplicate-folded-quarters-epilogue",
        "duplicate-folded-max", "duplicate-folded-max-pc256", "duplicate-folded-max-pc512",
        "duplicate-folded-max-pc1024", "duplicate-folded-max-pc2048",
        "duplicate-folded-max-align12", "duplicate-folded-max-align16",
        "tail-carry", "tail-drain", "tail-both", "tail-combined",
        "tail-pipeline", "tail-pipeline-combined",
    ),
                        default=["identity", "pair"])
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--interleave", type=int, default=0, help="rotate modes and save per-dispatch latency")
    parser.add_argument("--paired", type=int, default=0, help="alternate every dispatch in each measurement round")
    parser.add_argument("--graph", action="store_true", help="also measure warmed CUDA Graph batches")
    parser.add_argument("--offsets-mib", type=int, nargs=3, default=(0, 0, 0), metavar=("A", "B", "C"))
    parser.add_argument("--sweep-input", choices=("a", "b", "c"), help="vary one buffer without reloading the kernels")
    parser.add_argument("--prewarm", action="store_true", help="warm the measurement path equally before sampling")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preload", nargs="+", type=int, default=[],
                        help="run the standard kernel on earlier shapes in this process")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.tags:
        tag_probe(args.output_dir)
    else:
        assert all(offset >= 0 for offset in args.offsets_mib)
        assert not args.sweep_input or args.interleave or args.paired
        assert "native" not in args.modes or args.modes == ["native"]
        if args.preload:
            prelude = args.output_dir / "preload"
            prelude.mkdir(exist_ok=True)
            _benchmark(prelude, args.preload, ["native"], seed=args.seed)
        _benchmark(args.output_dir, args.sizes, args.modes, args.profile, args.interleave, args.paired, args.graph,
                   args.offsets_mib, args.sweep_input, args.prewarm, args.seed)


if __name__ == "__main__":
    main()
