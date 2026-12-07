# Copyright (c) 2026, Jingze Shi.
"""Post-scheduling rewrite for the tuned gfx938 U28 packed GEMM."""

import re


_READ = r"ds_read_b64 v\[(\d+):(\d+)\], (v\d+)(?: offset:(\d+))?"
_PAIR = re.compile(r"(?m)^[ \t]*" + _READ + r"[ \t]*\n[ \t]*" + _READ + r"[ \t]*$")
_WAIT = re.compile(r"(?m)^[ \t]*s_waitcnt lgkmcnt\(8\)[ \t]*$")


def _expect(condition, reason):
    if not condition:
        raise ValueError(f"unexpected gfx938 U28 schedule: {reason}")


def _pair_line(first, last, addr, off0, off1):
    _expect(off0 - off1 == 4096 and off1 % 16384 == 0 and off0 < 65536, "LDS offsets")
    return f"\tds_read2st64_b64 v[{first}:{last}], {addr} offset0:{off0 // 512} offset1:{off1 // 512}"


def _stage_loop(asm, unroll):
    start = asm.index(".LBB0_1:")
    end = asm.index("s_cbranch_scc1 .LBB0_1", start)
    loop = asm[start:end]
    joins = list(_WAIT.finditer(loop))
    _expect(len(joins) == unroll, "LGKM waits")
    _expect(len(re.findall(r"(?m)^\s*s_waitcnt vmcnt\(4\)\s*$", loop)) == unroll * 2, "split VM waits")
    return start, end, loop, joins


def _pair_lds(asm, unroll):
    start, end, loop, joins = _stage_loop(asm, unroll)
    edits = [(m.start(), m.end(), "\ts_waitcnt lgkmcnt(6)") for m in joins]
    for step, join in enumerate(joins):
        left = joins[step - 1].end() if step else 0
        stage = loop[left:join.start()]
        pairs = list(_PAIR.finditer(stage))
        _expect(len(pairs) == 2 and stage.count("ds_read_m32x16_b16_alt") == 4, "LDS read roles")
        _expect(len(re.findall(r"(?m)^\s*ds_read_b64\b", stage)) == 4, "LDS read counts")
        for m in pairs:
            lo0, hi0, addr0, off0, lo1, hi1, addr1, off1 = m.groups()
            lo0, hi0, lo1, hi1 = map(int, (lo0, hi0, lo1, hi1))
            _expect((hi0, lo1, hi1) == (lo0 + 1, lo0 + 2, lo0 + 3) and addr0 == addr1, "pair register layout")
            text = _pair_line(lo0, hi1, addr0, int(off0), int(off1 or 0))
            edits.append((left + m.start(), left + m.end(), text))
    for left, right, string in sorted(edits, reverse=True):
        loop = loop[:left] + string + loop[right:]
    return asm[:start] + loop + asm[end:]


def _partial_prologue(asm):
    """Start on tiles 0 and 1 while the trailing ring slots fill."""
    end = asm.index(".LBB0_1:")
    entry = asm[:end]
    wait = list(re.finditer(r"(?m)^[ \t]*s_waitcnt vmcnt\(0\)[ \t]*$", entry))
    _expect(len(wait) == 1, "entry VM wait")
    m = wait[0]
    copies = re.findall(r"(?m)^[ \t]*buffer_load_dwordx4 \S+, [^\n]* lds$", entry[:m.start()])
    _expect(len(copies) == 8, "ring warm-up copies")
    _expect(len(re.findall(r"(?m)^[ \t]*s_barrier[ \t]*$", entry[m.end():])) == 2, "entry barriers")
    _expect(len(re.findall(r"(?m)^[ \t]*ds_read_", entry[m.end():])) == 8, "first operand reads")
    return asm[:m.start()] + "\ts_waitcnt vmcnt(4)" + asm[m.end():]


def _dispatch_chunks(asm, unroll, chunk):
    """Dispatch once per chunk without changing the folded refill setup."""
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
    _expect(len(predicates) == 2 * unroll and len(set(predicates)) == 1, "wave predicates")
    head = loop.index("\n") + 1
    stage_ends = [m.end() for m in joins[1].finditer(loop)]
    _expect(len(stage_ends) == unroll, "wave join boundaries")
    parts = [loop[:head]]
    for step in range(0, unroll, chunk):
        begin = stage_ends[step - 1] if step else head
        block = loop[begin:stage_ends[step + chunk - 1]]
        early = joins[1].sub("", joins[0].sub(r"\g<2>", block))
        late = joins[1].sub(r"\g<2>", joins[0].sub("", block))
        _expect(all(s.count("s_barrier") == chunk and "s_cbranch_" not in s for s in (early, late)),
                "per-wave CTA rendezvous")
        late = re.sub(r"(?m)^\.Ltmp\d+:[ \t]*\n", "", late)
        tail_label, exit_label = f".Lhcu_chunk_late_{step}", f".Lhcu_chunk_join_{step}"
        parts.extend((
            f"\ts_bitcmp1_b32 {predicates[0]}, 8\n\ts_cbranch_scc1 {tail_label}\n",
            early, f"\ts_branch {exit_label}\n{tail_label}:\n", late, f"{exit_label}:\n",
        ))
    rest = loop[stage_ends[-1]:]
    _expect(rest.count("s_cbranch_scc1 .LBB0_1") == 1 and "s_cmp_" in rest, "backedge")
    return asm[:start] + "".join(parts) + rest + asm[end:]


def lower_hygon_compact_wave(asm: str) -> str:
    """Group the split-wave waits into four seven-tile sections."""
    return _dispatch_chunks(_pair_lds(_partial_prologue(asm), 28), 28, 7)
