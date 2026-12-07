"""Post-scheduling assembly rewrites for the gfx938 GEMM examples."""

import os
import re

from .gfx938_compact_wave import lower_hygon_compact_wave


def _lower_hygon_split_wave_joins(amdgcn: str) -> str:
    """Divide each marked four-stage ring join across two equal groups of waves."""
    marker = "; hcu.split_wave_join"
    if marker not in amdgcn:
        return amdgcn

    # This is a deliberately narrow post-scheduling transform. The single
    # original join keeps the refill and its address setup in the scheduler's
    # window. Preserve all allocations and the order of non-join instructions.
    head = amdgcn.index(".LBB0_1:")
    tail = amdgcn.index("s_cbranch_scc1 .LBB0_1", head)
    loop = amdgcn[head:tail]
    reads = list(re.finditer(r"^[ \t]*v_readfirstlane_b32 (s\d+), v0[ \t]*$", amdgcn[:head], re.M))
    marks = re.findall(r"^[ \t]*; hcu\.split_wave_join(_narrow4|_narrow8)?[ \t]*$", amdgcn, re.M)
    marked_joins = len(marks)
    if len(reads) != 1 or marked_joins not in (4, 12, 20, 28, 36) or re.search(r"\bs_(?:c?branch\w*)\b", loop):
        raise ValueError("unexpected gfx938 split-join loop or workitem ID")
    if len(set(marks)) != 1:
        raise ValueError("gfx938 split-join loop needs identical per-stage markers")
    kind = marks[0]
    wave_bit, lgkm_wait, vm_wait, mmacs = {
        "": (8, 8, 4, 32),
        "_narrow4": (7, 8, 6, 32),
        "_narrow8": (8, 6, 4, 16),
    }[kind]

    def check_live(reg, instructions):
        reg_id = int(reg[1:])
        dests = re.finditer(r"^[ \t]*(\w+)[ \t]+(?:s(\d+)|s\[(\d+):(\d+)\]),", instructions, re.M)
        for op, single, lo, hi in (dest.groups() for dest in dests):
            if op.startswith(("s_cmp", "s_bitcmp")):
                continue
            if (single and int(single) == reg_id) or (lo and int(lo) <= reg_id <= int(hi)):
                raise ValueError("gfx938 split-join workitem ID was reassigned")

    waits = (
        rf"[ \t]*s_waitcnt vmcnt\({vm_wait}\) lgkmcnt\({lgkm_wait}\)[ \t]*\n"
        if kind == "_narrow8" else
        rf"[ \t]*s_waitcnt lgkmcnt\({lgkm_wait}\)[ \t]*\n[ \t]*s_waitcnt vmcnt\({vm_wait}\)[ \t]*\n"
    )
    join = re.compile(
        rf"^[ \t]*; hcu\.split_wave_join{kind}[ \t]*\n" + waits + r"[ \t]*s_barrier[ \t]*$",
        re.M,
    )
    mmac = re.compile(r"^[ \t]*v_mmac_f32_16x16x16_bf16 [^\n]+$", re.M)
    joins = list(join.finditer(loop))
    if len(joins) != marked_joins:
        raise ValueError("expected all marked gfx938 joins in one steady-state loop")
    reg = reads[0][1]
    start = reads[0].end()
    try:
        check_live(reg, amdgcn[start:tail])
    except ValueError:
        # The epilogue can keep wave_id << 6 live after the original
        # workitem register has been repurposed for a buffer descriptor.
        # This exact extract-and-shift chain preserves bit 8.
        prologue = amdgcn[start:head]
        bits = "[23]" if wave_bit == 7 else "3"
        extract = re.search(rf"^[ \t]*s_bfe_u32 (s\d+), {reg}, 0x{bits}0006[ \t]*$", prologue, re.M)
        if extract is None:
            raise
        restore = re.compile(rf"^[ \t]*s_lshl_b32 (s\d+), {extract[1]}, 6[ \t]*$", re.M).search(
            prologue, extract.end(),
        )
        if restore is None:
            raise
        check_live(reg, prologue[:extract.start()])
        check_live(extract[1], prologue[extract.end():restore.start()])
        check_live(restore[1], amdgcn[start + restore.end():tail])
        reg = restore[1]
    for i in reversed(range(marked_joins)):
        current = joins[i]
        limit = joins[i + 1].start() if i + 1 < marked_joins else len(loop)
        ops = list(mmac.finditer(loop, current.end(), limit))
        if len(ops) != mmacs:
            raise ValueError(f"expected {mmacs} gfx938 MMACs per marked join")
        first, last = ops[0].start(), ops[-1].end()
        setup_asm = loop[current.end():first]
        setup = re.findall(r"^[ \t]*([a-z]\w+)[ \t]+", setup_asm, re.M)
        if (any(op not in {"v_add_u32_e32", "v_subrev_u32_e32", "v_mov_b32_e32", "s_mov_b32",
                           "s_add_i32", "s_sub_i32"} for op in setup)
                or len(re.findall(r"^[ \t]*[a-z]\w+[ \t]+", loop[first:last], re.M)) != mmacs):
            raise ValueError(f"gfx938 split-join MMAC window contains unexpected operations: {setup}")
        # Select half the wave64s. All waves still execute one barrier, and
        # no wave reaches the next stage's LDS reads before it.
        before = (
            f"\ts_waitcnt lgkmcnt({lgkm_wait})\n\ts_bitcmp1_b32 {reg}, {wave_bit}\n"
            f"\ts_cbranch_scc1 .Lhcu_wave_mmac_{i}\n\ts_waitcnt vmcnt({vm_wait})\n"
            f"\ts_barrier\n.Lhcu_wave_mmac_{i}:"
        )
        after = (
            f"\n\ts_bitcmp1_b32 {reg}, {wave_bit}\n\ts_cbranch_scc0 .Lhcu_wave_joined_{i}\n"
            f"\ts_waitcnt vmcnt({vm_wait})\n\ts_barrier\n.Lhcu_wave_joined_{i}:"
        )
        loop = loop[:current.start()] + before + setup_asm + loop[first:last] + after + loop[last:]
    return amdgcn[:head] + loop + amdgcn[tail:]


def fold_hygon_dtl_offsets(asm: str, group: int = 36) -> str:
    """Use one vector base per group; compensate each LDS destination in m0."""
    start = asm.index(".LBB0_1:")
    end = asm.index("s_cbranch_scc1 .LBB0_1", start)
    loop = asm[start:end]
    copies = re.compile(
        r"(?m)^[ \t]*buffer_load_dwordx4 v\[(\d+):(\d+)\], s\[\d+:\d+\], 0 idxen offen lds[ \t]*$"
    )
    loads = list(copies.finditer(loop))
    unroll = len(loads)
    if unroll not in (28, 36) or len({m.groups() for m in loads}) != 1:
        raise ValueError("expected 28 or 36 identical structured DTL operands")
    vaddr_idx, vaddr_off = map(int, loads[0].groups())
    if vaddr_off != vaddr_idx + 1:
        raise ValueError("expected adjacent buffer index and offset")
    voffset = f"v{vaddr_off}"
    value_pattern = re.compile(
        rf"(?m)^[ \t]*v_(?:(add_u32|subrev_u32)_e32 {voffset}, (0x[\da-f]+|\d+),"
        rf"|mov_b32_e32 {voffset},) (v\d+)[ \t]*$"
    )
    moves = list(value_pattern.finditer(loop))
    if len(moves) != unroll or len({m[3] for m in moves}) != 1:
        raise ValueError("expected one affine vector-offset producer per structured DTL")
    uses = re.findall(rf"(?m)^[ \t]*(?![;.])[a-z]\w*.*\b{voffset}\b", loop)
    if len(uses) != unroll:
        raise ValueError("unexpected scalar/vector use of the folded offset")
    for line in loop.splitlines():
        if copies.fullmatch(line) or not re.match(r"^[ \t]*[a-z]\w*[ \t]", line):
            continue
        pairs = re.findall(r"\bv\[(\d+):(\d+)\]", line)
        if any(int(lo) <= vaddr_off <= int(hi) for lo, hi in pairs):
            raise ValueError("the folded offset has another live packed-register use")
    first_epilogue_use = re.search(rf"(?m)^[ \t]*[a-z]\w*[^\n]*\b{voffset}\b[^\n]*", asm[end:])
    if first_epilogue_use and not re.match(rf"[ \t]*v_mov_b32_e32 {voffset}, (?!{voffset}\b)", first_epilogue_use[0]):
        raise ValueError("the steady vector offset is live in the epilogue")
    constants = [0 if not m[2] else int(m[2], 0) for m in moves]
    constants = [(-i if m[1] == "subrev_u32" else i) & 0xffffffff for m, i in zip(moves, constants)]
    if constants != [(constants[0] + i * 32) & 0xffffffff for i in range(unroll)]:
        raise ValueError("non-affine vector offsets")
    m0_pattern = re.compile(r"(?m)^[ \t]*s_mov_b32 m0, (s\d+)[ \t]*$")
    patches = []
    for i, (producer, load) in enumerate(zip(moves, loads)):
        before = loads[i - 1].end() if i else 0
        writes = list(m0_pattern.finditer(loop, before, load.start()))
        if not before <= producer.start() < load.start() or len(writes) < 2:
            raise ValueError("unexpected scheduled DTL producer order")
        m0 = writes[-1]
        if re.search(r"(?m)^[ \t]*(?:s_|v_|ds_|buffer_)\w+", loop[m0.end():load.start()]):
            raise ValueError("m0 compensation would change an intervening instruction's SCC")
        tail = loop[load.end():]
        first_scc = re.search(r"(?m)^[ \t]*s_(?:bitcmp\w*|cmp\w*|cbranch_scc\w*|cselect\w*)", tail)
        if first_scc is None or "cmp" not in first_scc[0]:
            raise ValueError("m0 compensation would clobber live SCC")
        if i % group:
            offset = i % group * 32
            # m0 already encodes the stage base; the immediate adds this
            # offset back in LDS while also advancing the global source.
            patches.extend((
                (producer.start(), producer.end(), ""),
                (m0.start(), m0.end(), f"\ts_sub_u32 m0, {m0[1]}, {offset}"),
                (load.start(), load.end(), load[0].removesuffix("lds") + f"offset:{offset} lds"),
            ))
    for left, right, replacement in sorted(patches, reverse=True):
        loop = loop[:left] + replacement + loop[right:]
    return asm[:start] + loop + asm[end:]


def _apply_asm_options(amdgcn: str) -> str:
    """Apply existing wait/cache options before the marker-driven schedule."""
    relaxed_wait = os.environ.get("TRITON_HYGON_RELAX_PIPELINE_WAITCNT")
    if relaxed_wait in {"1", "2", "4", "8"}:
        # Diagnostic for the gfx938 vendor-style LDS pipeline.  HCU LLVM
        # conservatively inserts per-register lgkm waits after the explicit
        # partial wait + barrier sequence, serializing the fragments that
        # the vendor kernel intentionally consumes in issue order.
        start = amdgcn.find("\ts_waitcnt lgkmcnt(8)")
        end = amdgcn.find("\t; packed carry", start)
        if start >= 0 and end > start:
            window = amdgcn[start:end]
            window = re.sub(
                r"^(?P<indent>\s*)s_waitcnt lgkmcnt\([01]\)\s*$",
                rf"\g<indent>s_waitcnt lgkmcnt({relaxed_wait})",
                window,
                flags=re.MULTILINE,
            )
            amdgcn = amdgcn[:start] + window + amdgcn[end:]
    if os.environ.get("TRITON_HYGON_DROP_PINGPONG_WAITS") == "1":
        loop_start = amdgcn.find(".LBB0_1:")
        loop_end = amdgcn.find("s_cbranch_scc1 .LBB0_1", loop_start)
        if loop_start >= 0 and loop_end > loop_start:
            window = amdgcn[loop_start:loop_end]
            window = re.sub(
                r"^\s*s_waitcnt lgkmcnt\([0-7]\)\s*$\n?",
                "",
                window,
                flags=re.MULTILINE,
            )
            amdgcn = amdgcn[:loop_start] + window + amdgcn[loop_end:]
    pipeline_vmcnt = os.environ.get("TRITON_HYGON_PIPELINE_VMCNT")
    if pipeline_vmcnt in {str(value) for value in range(16)}:
        amdgcn = amdgcn.replace(
            "\ts_waitcnt vmcnt(4)\n",
            f"\ts_waitcnt vmcnt({pipeline_vmcnt})\n",
        )
    if os.environ.get("TRITON_HYGON_STRUCTURED_CACHE_SWIZZLE_DIAG") == "1":
        # ``make.buffer.rsrc`` materializes the structured stride but does
        # not expose gfx938's CACHE_SWIZZLE bit.  Set bit 30 while keeping
        # the IR-generated index/offset pair and normal register allocation.
        amdgcn = re.sub(
            r"(?m)^(\s*s_or_b32\s+s\d+,\s+s\d+,\s+)0x20000000\s*$",
            r"\g<1>0x60000000",
            amdgcn,
        )
    if os.environ.get("TRITON_HYGON_DROP_PIPELINE_BARRIER_DIAG") == "1":
        amdgcn = re.sub(
            r"(?m)^(\s*s_waitcnt lgkmcnt\(8\)\s*\n"
            r"\s*s_waitcnt vmcnt\(\d+\)\s*)\n\s*s_barrier\s*$",
            r"\1",
            amdgcn,
        )
    if os.environ.get("TRITON_HYGON_STRUCTURED_DTL_DIAG") == "1":
        # Diagnostic for the gfx938 256x256x16 packed GEMM.  The vendor
        # kernel keeps the row-major operand as a structured buffer load:
        # index selects the matrix row and offset selects the K vector.
        # Current Gluon lowering flattens both into a raw offset, which
        # loses essentially all Vector-L1 hits on BW1100.  Rewrite the
        # known diagnostic fragment after register allocation so we can
        # measure that hypothesis before adding a first-class IR API.
        amdgcn = re.sub(
            r"^(?P<indent>\s*)s_and_b32 (?P<reg>s\d+), (?P=reg), 0xffff\s*$",
            r"\g<indent>s_and_b32 \g<reg>, \g<reg>, 0xffff\n"
            # Descriptor word 1 stores STRIDE in bits [29:16].  gfx938's
            # structured idxen path also requires SWIZZLE_ENABLE (bit 30),
            # matching the vendor descriptor construction.  For an 8192
            # byte row this is (0x2000 << 16) | (1 << 30).
            r"\g<indent>s_or_b32 \g<reg>, \g<reg>, 0x60000000",
            amdgcn,
            count=2,
            flags=re.MULTILINE,
        )
        dtl_regs = [
            int(reg)
            for reg in re.findall(
                r"^\s*buffer_load_dwordx4 v(\d+), .* offen lds\s*$",
                amdgcn,
                flags=re.MULTILINE,
            )
        ]
        if dtl_regs:
            structured_reg = max(dtl_regs)
            # Do not use ``structured_reg + 1`` here: that register is live
            # as an LDS address after the direct load.  Reserve v198:v199
            # above the compiler-assigned packed-GEMM state (U4 currently
            # ends at v195) until this experiment becomes a first-class
            # lowering with normal register allocation.
            index_reg = 198
            offset_reg = 199
            amdgcn = re.sub(
                rf"^(?P<indent>\s*)buffer_load_dwordx4 v{structured_reg}, "
                r"(?P<desc>s\[\d+:\d+\]), (?P<soffset>\S+) offen lds\s*$",
                rf"\g<indent>v_lshrrev_b32_e32 v{index_reg}, 13, v{structured_reg}\n"
                rf"\g<indent>v_and_b32_e32 v{offset_reg}, 0x1fff, v{structured_reg}\n"
                rf"\g<indent>buffer_load_dwordx4 v[{index_reg}:{offset_reg}], \g<desc>, "
                r"\g<soffset> idxen offen lds",
                amdgcn,
                flags=re.MULTILINE,
            )
            if os.environ.get("TRITON_HYGON_STRUCTURED_VOFFSET_DIAG") == "1":
                # Structured buffer ``soffset`` is excluded from cache
                # swizzling.  Fold the K-tile scalar offset into voffset
                # so the cache sees the complete in-record address, while
                # preserving the exact global byte address.
                structured_load = re.compile(
                    rf"^(?P<indent>\s*)buffer_load_dwordx4 "
                    rf"v\[{index_reg}:{offset_reg}\], (?P<desc>s\[\d+:\d+\]), "
                    r"(?P<soffset>\S+) idxen offen lds\s*$",
                    flags=re.MULTILINE,
                )

                def fold_soffset_into_voffset(match):
                    soffset = match.group("soffset")
                    if soffset == "0":
                        return match.group(0)
                    indent = match.group("indent")
                    return (
                        f"{indent}v_add_u32_e32 v{offset_reg}, {soffset}, v{offset_reg}\n"
                        f"{indent}buffer_load_dwordx4 v[{index_reg}:{offset_reg}], "
                        f"{match.group('desc')}, 0 idxen offen lds"
                    )

                amdgcn = structured_load.sub(fold_soffset_into_voffset, amdgcn)
            amdgcn = re.sub(
                r"(?m)^(\s*\.amdhsa_next_free_vgpr\s+)\d+\s*$",
                rf"\g<1>{offset_reg + 1}",
                amdgcn,
            )
            if os.environ.get("TRITON_HYGON_STRUCTURED_DTL_BOTH_DIAG") == "1":
                raw_reg = min(dtl_regs)
                index_reg = raw_reg - 2
                raw_offset_reg = raw_reg - 1
                amdgcn = re.sub(
                    rf"^(?P<indent>\s*)buffer_load_dwordx4 v{raw_reg}, "
                    r"(?P<desc>s\[\d+:\d+\]), (?P<soffset>\S+) offen lds\s*$",
                    rf"\g<indent>v_and_b32_e32 v{raw_offset_reg}, 0x1fff, v{raw_reg}\n"
                    rf"\g<indent>v_lshrrev_b32_e32 v{index_reg}, 13, v{raw_reg}\n"
                    rf"\g<indent>buffer_load_dwordx4 v[{index_reg}:{raw_offset_reg}], \g<desc>, "
                    r"\g<soffset> idxen offen lds",
                    amdgcn,
                    flags=re.MULTILINE,
                )
    if os.environ.get("TRITON_HYGON_HOIST_BARRIER_SETUP_DIAG") == "1":
        # The HCU scheduler places the next direct-to-LDS m0/soffset setup
        # after the CTA barrier, directly on the MMAC issue path.  It is
        # independent once the second load has issued, so use it to fill
        # the copy-completion window before the partial waits instead.
        amdgcn = re.sub(
            r"(?P<load>^\s*buffer_load_dwordx4 v\[\d+:\d+\], .* "
            r"idxen offen lds\s*$\n)"
            r"(?P<sync>^\s*s_waitcnt lgkmcnt\(8\)\s*$\n"
            r"^\s*s_waitcnt vmcnt\(\d+\)\s*$\n"
            r"^\s*s_barrier\s*$\n)"
            r"(?P<setup>^\s*s_mov_b32 m0, s\d+\s*$\n"
            r"^\s*s_(?:add|sub)_i32 s\d+, [^\n]+$\n)"
            r"(?=^\s*v_mmac_f32_16x16x16_bf16)",
            r"\g<load>\g<setup>\g<sync>",
            amdgcn,
            flags=re.MULTILINE,
        )
    return amdgcn


def lower_hygon_gemm_schedule(amdgcn: str) -> str:
    """Apply the split, DTL fold, and compact-wave transforms in order."""
    amdgcn = _apply_asm_options(amdgcn)
    amdgcn = _lower_hygon_split_wave_joins(amdgcn)
    marker = r"^[ \t]*; hcu\.fold_dtl_offsets[ \t]*$"
    amdgcn, folds = re.subn(marker, "", amdgcn, flags=re.M)
    if folds:
        if folds != 1:
            raise ValueError("expected one gfx938 DTL folding request")
        amdgcn = fold_hygon_dtl_offsets(amdgcn)
    marker = r"^[ \t]*; hcu\.compact_wave[ \t]*$"
    amdgcn, compact = re.subn(marker, "", amdgcn, flags=re.M)
    if compact:
        if compact != 1 or folds != 1:
            raise ValueError("compact wave dispatch requires one folded loop")
        amdgcn = lower_hygon_compact_wave(amdgcn)
    return amdgcn
