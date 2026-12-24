#!/usr/bin/env python3
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
"""Writes Rdna2InstructionForms.txt, the encodings InstructionFormSweepTests translates.

usage: rdna2_instruction_forms.py [path/to/llvm-mc]

Every opcode number of every encoding is laid out in many operand forms, and LLVM says which of them exist: what it
disassembles, reassembles and does not warn about. gfx1030 is asked first; gfx1013 adds the instructions only it has.
The full set is about 114,000 encodings, so the table keeps each instruction in its plainest form plus the forms its
encoding has seen least, every form at least four times. Lines are wave (* for both), encoding, hex words, assembly.
"""
import collections
import pathlib
import re
import subprocess
import sys

MC = sys.argv[1] if len(sys.argv) > 1 else "/opt/homebrew/opt/llvm/bin/llvm-mc"
MARK = 0xBF807A5C  # s_nop 0x7a5c, between the instructions of a disassembly
LIT = 0x3F9D70A4
SRC8 = dict(sgpr=2, vcc=106, m0=124, null=125, exec=126, int5=133, neg1=193, half=240, scc=253, vccz=251, execz=252,
            lit=255, ttmp=108, shbase=235, shlimit=236, prbase=237, prlimit=238, pops=239, inv2pi=248)
SRC9 = dict(vgpr=257, **SRC8)
DST7 = dict(sgpr=4, vcc=106, m0=124, null=125, exec=126, ttmp=110)
SCALAR_DESTINATION = {0x128, 0x129, 0x12A, 0x16D, 0x16E, 0x176, 0x177, 0x30F, 0x310, 0x319}  # VOP3B

forms = []


def add(family, form, *words):
    forms.append((family, form, [word & 0xFFFFFFFF for word in words]))


def lit(source):
    return [LIT] if source == 255 else []


def scalar():
    for op in range(0x4A):
        base = 0xBE800000 | op << 8
        for name, s in SRC8.items(): add("SOP1", "src-" + name, base | 4 << 16 | s, *lit(s))
        for name, d in DST7.items(): add("SOP1", "dst-" + name, base | d << 16 | 2)
    for op in range(0x37):
        base = 0x80000000 | op << 23
        for name, s in SRC8.items():
            add("SOP2", "s0-" + name, base | 4 << 16 | 2 << 8 | s, *lit(s))
            add("SOP2", "s1-" + name, base | 4 << 16 | s << 8 | 2, *lit(s))
        for name, d in DST7.items(): add("SOP2", "dst-" + name, base | d << 16 | 2 << 8 | 6)
    for op in range(0x14):
        base = 0xBF000000 | op << 16
        for name, s in SRC8.items():
            add("SOPC", "s0-" + name, base | 2 << 8 | s, *lit(s))
            add("SOPC", "s1-" + name, base | s << 8 | 2, *lit(s))
    for op in range(0x1D):
        for imm in (0, 5, 0xFFFF, 0x1234):
            for name, d in DST7.items():
                add("SOPK", f"{name}-{imm:x}", 0xB0000000 | op << 23 | d << 16 | imm, *([LIT] if op == 0x15 else []))
    for register in range(1, 30):
        for size, offset in ((32, 0), (8, 0), (2, 4)):
            imm = register | offset << 6 | (size - 1) << 11
            add("SOPK", f"getreg{register}", 0xB0000000 | 0x12 << 23 | 4 << 16 | imm)
            add("SOPK", f"setreg{register}", 0xB0000000 | 0x13 << 23 | 4 << 16 | imm)
            add("SOPK", f"setregimm{register}", 0xB0000000 | 0x15 << 23 | imm, 0)
    for op in range(0x29):
        for imm in (0, 1, 3): add("SOPP", f"imm{imm}", 0xBF800000 | op << 16 | imm)
    for imm in (0, 1, 2, 3, 4, 9, 0xA, 0x12, 0x22, 0x32, 0xF, 0x80): add("SOPP", f"msg{imm:x}", 0xBF900000 | imm)
    for op in range(0x30):
        base = 0xF4000000 | op << 18 | 4
        for name, offset, register in (("imm0", 0, 125), ("imm16", 16, 125), ("immneg", 0x1FFFF0, 125), ("sgpr", 0, 2),
                                       ("sgpr+imm", 8, 2), ("m0", 0, 124), ("vccoff", 0, 106)):
            for target, d in (("s", 32), ("vcc", 106)):
                add("SMEM", f"{name}-{target}", base | d << 6, register << 25 | offset)
        add("SMEM", "glc", base | 32 << 6 | 1 << 16, 125 << 25 | 4)
        add("SMEM", "dlc", base | 32 << 6 | 1 << 14, 125 << 25 | 4)


def sdwa():
    for d, unused, s0, s1 in ((6, 0, 0, 6), (0, 0, 1, 2), (1, 1, 2, 3), (2, 2, 3, 0), (3, 0, 4, 5), (4, 2, 5, 4),
                              (5, 2, 4, 5), (5, 0, 6, 1)):
        yield f"sel{d}{unused}{s0}{s1}", d << 8 | unused << 11 | s0 << 16 | s1 << 24
    yield "sext", 6 << 8 | 1 << 19 | 1 << 24 | 1 << 27
    yield "negabs", 6 << 8 | 6 << 16 | 3 << 20 | 6 << 24 | 3 << 28
    yield "negw", 6 << 8 | 5 << 16 | 1 << 20 | 5 << 24 | 1 << 29
    for name, bits in (("clamp", 1 << 13), ("omod", 1 << 14), ("s0sgpr", 1 << 23), ("s1sgpr", 1 << 31)):
        yield name, 6 << 8 | 6 << 16 | 6 << 24 | bits


SDWA_COMPARE = dict(sel=6 << 24, sels=5 << 16 | 1 << 19 | 4 << 24 | 1 << 27, neg=6 << 16 | 1 << 20 | 6 << 24 | 1 << 29,
                    sd=6 << 16 | 6 << 24 | 1 << 15 | 4 << 8, sdvcc=6 << 16 | 6 << 24 | 1 << 15 | 106 << 8,
                    s0sgpr=6 << 16 | 1 << 23 | 6 << 24)


def dpp():
    for name, control in dict(quad=0xE4, quad1=0x1B, shl1=0x101, shr3=0x113, ror5=0x125, rrev=0x140, hrev=0x141,
                              share3=0x153, xmask5=0x165).items():
        yield name, control << 8 | 0xFF << 24
        yield name + "-bc", control << 8 | 1 << 19 | 0x53 << 24
    yield "fi", 0x101 << 8 | 1 << 18 | 0xFF << 24
    yield "neg", 0xE4 << 8 | 5 << 20 | 0xFF << 24
    yield "abs", 0xE4 << 8 | 10 << 20 | 0xFF << 24


def vector_short(family, base):
    for name, s in SRC9.items(): add(family, "s0-" + name, base | s, *lit(s))
    for name, control in SDWA_COMPARE.items() if family == "VOPC" else sdwa():
        if family == "VOP1": control &= 0xFFFFFF
        add(family + "-SDWA", name, base | 0xF9, control | (2 if name == "s0sgpr" else 1))
    for name, control in dpp(): add(family + "-DPP", name, base | 0xFA, control | 1)
    add(family + "-DPP", "dpp8", base | 0xE9, 0x05A3C9 << 8 | 1)
    add(family + "-DPP", "dpp8fi", base | 0xEA, 0x05A3C9 << 8 | 1)


def sources(a, b, c):
    return a | b << 9 | c << 18


def vop3(op):
    scalar_destination = op in SCALAR_DESTINATION
    compare = op < 0x100
    base = 0xD4000000 | op << 16 | (4 if compare else 5)
    plain = base | (4 << 8 if scalar_destination else 0)
    # Three sources, two, and two with a mask in VCC: llvm-mc keeps the form the instruction has.
    three, two, mask = sources(257, 259, 261), sources(257, 259, 0), sources(257, 259, 106)

    def put(form, *words): add("VOP3", form, *words)

    put("vvv", plain, three)
    put("vv0", plain, two)
    for s in (106, 2, 125): put(f"vv-s{s}", plain, sources(257, 259, s))
    for name, s in SRC8.items():
        put("s0-" + name, plain, sources(s, 259, 261), *lit(s))
        put("s1-" + name, plain, sources(257, s, 261), *lit(s))
        put("s2-" + name, plain, sources(257, 259, s), *lit(s))
        for suffix, last in (("b", 0), ("v", 106)):
            put(f"s0-{name}{suffix}", plain, sources(s, 259, last), *lit(s))
            put(f"s1-{name}{suffix}", plain, sources(257, s, last), *lit(s))
    for bits in (1, 2, 4, 7):
        put(f"neg{bits}", plain, three | bits << 29)
        put(f"neg{bits}b", plain, two | (bits & 3) << 29)
        if scalar_destination: continue
        put(f"abs{bits}", plain | bits << 8, three)
        put(f"abs{bits}b", plain | (bits & 3) << 8, two)
        put(f"nabs{bits}", plain | bits << 8, three | bits << 29)
    for scale in (1, 2, 3):
        put(f"omod{scale}", plain, three | scale << 27)
        put(f"omod{scale}b", plain, two | scale << 27)
    for form, words in (("clamp", three), ("clampb", two), ("clampv", mask)): put(form, plain | 1 << 15, words)
    if not scalar_destination:
        for bits in (1, 2, 4, 8, 15, 9):
            put(f"opsel{bits}", plain | bits << 11, three)
            put(f"opsel{bits}b", plain | (bits & 0xB) << 11, two)
            put(f"opsel{bits}c", plain | (bits & 9) << 11, sources(257, 0, 0))
    for name, d in dict(vcc=106, null=125, exec=126, m0=124, ttmp=110).items():
        if scalar_destination:
            for suffix, words in (("", three), ("v", mask), ("0", two)): put(f"sd-{name}{suffix}", base | d << 8, words)
        if compare or op == 0x360: put("d-" + name, 0xD4000000 | op << 16 | d, sources(257, 259 if compare else 133, 0))
    for lane in (133, 2, 124, 106):
        put(f"lane{lane}", 0xD4000000 | op << 16 | 4, sources(257, lane, 0))
        put(f"wlane{lane}", base, sources(6, lane, 0))
    put("perm-ss", base, sources(257, 2, 133))
    put("perm-ss2", base, sources(257, 2, 6))
    if not scalar_destination and not compare: put("perm-fi", base | 3 << 11, sources(257, 2, 6))


def vop3p(op):
    base = 0xCC000000 | op << 16 | 5
    three, two, high = sources(257, 259, 261), sources(257, 259, 0), 3 << 27
    for name, (select, high2, high01, negate) in dict(default=(0, 1, 3, 0), lo=(0, 0, 0, 0), hi=(7, 1, 3, 0),
                                                       mix=(2, 0, 1, 0), neglo=(0, 1, 3, 7), neg1=(0, 1, 3, 1)).items():
        add("VOP3P", name, base | select << 11 | high2 << 14, three | high01 << 27 | negate << 29)
        add("VOP3P", name + "2", base | (select & 3) << 11 | high2 << 14, two | high01 << 27 | (negate & 3) << 29)
    base |= 1 << 14
    for name, bits, bits2 in (("neghi", 7 << 8, 3 << 8), ("clamp", 1 << 15, 1 << 15)):
        add("VOP3P", name, base | bits, three | high)
        add("VOP3P", name + "2", base | bits2, two | high)
    for name, s in SRC8.items():
        for position in range(3):
            operands = [257, 259, 261]
            operands[position] = s
            add("VOP3P", f"s{position}-{name}", base, sources(*operands) | high, *lit(s))
            operands[2] = 0
            if position < 2: add("VOP3P", f"s{position}-{name}2", base, sources(*operands) | high, *lit(s))


def vector():
    for op in range(0x69): vector_short("VOP1", 0x7E000000 | op << 9 | 5 << 17)
    for op in range(1, 0x3D):
        base = op << 25 | 5 << 17 | 3 << 9
        if op in (0x20, 0x21, 0x2C, 0x2D, 0x37, 0x38):  # with a literal of their own
            for name, s in SRC9.items(): add("VOP2", "s0-" + name, base | s, LIT)
        else:
            vector_short("VOP2", base)
    for op in range(0x100): vector_short("VOPC", 0x7C000000 | op << 17 | 3 << 9)
    for op in range(0x400): vop3(op)
    for op in range(0x23): vop3p(op)
    for op in range(3):
        for source, attribute, channel in ((0, 0, 0), (1, 3, 2), (2, 31, 3)):
            add("VINTRP", f"{source}{attribute}{channel}",
                0xC8000000 | 5 << 18 | op << 16 | attribute << 10 | channel << 8 | source)


def memory():
    for op in range(0x100):
        for family, base in (("DS", 0xD8000000 | op << 18), ("GDS", 0xD8020000 | op << 18)):
            for offset in (0, 4, 0x1234): add(family, f"off{offset:x}", base | offset, 0x08030201)
            for name, offset, registers in (("nodata", 0, 0x08000001), ("noaddr", 4, 0x08000000), ("onedata", 0, 0x08000201),
                                            ("store", 0, 0x201), ("store2", 0, 0x30201), ("gws", 0, 1), ("none", 0, 0)):
                add(family, name, base | offset, registers)
    for op in range(0x80):
        for segment, family in enumerate(("FLAT", "SCRATCH", "GLOBAL")):
            base = 0xDC000000 | op << 18 | segment << 14
            for offset in (0, 16, 0xFF0) if segment else (0,):
                for saddr in (125, 6):
                    for glc in (0, 1):
                        form, first = f"o{offset:x}s{saddr}g{glc}", base | offset | glc << 16
                        add(family, form, first, 2 | 8 << 8 | saddr << 16 | 12 << 24)
                        add(family, form + "st", first, 2 | 8 << 8 | saddr << 16)
                        add(family, form + "ld", first, 2 | saddr << 16 | 12 << 24)
                        if segment == 1: add(family, form + "noaddr-st", first, 8 << 8 | saddr << 16)
            if segment == 1: add(family, "st-none", base | 8, 8 << 8 | 127 << 16)
    for op in range(0x90):
        base, registers = 0xE0000000 | (op & 0x7F) << 18 | (op >> 7) << 25, 2 | 12 << 8 | 2 << 16
        for name, mode, offset in (("off", 0, 128), ("offen", 1 << 12, 128), ("idxen", 1 << 13, 128), ("both", 3 << 12, 128),
                                   ("sgpr", 1 << 12, 3), ("m0", 0, 124), ("int5", 0, 133), ("null", 0, 125)):
            add("MUBUF", name, base | mode | 16, registers | offset << 24)
        registers |= 128 << 24
        add("MUBUF", "glc", base | 1 << 14 | 16, registers)
        add("MUBUF", "slc", base | 16, registers | 1 << 22)
        add("MUBUF", "dlc", base | 1 << 15, registers)
        add("MUBUF", "tfe", base, registers | 1 << 23)
        add("MUBUF", "tfeidx", base | 1 << 13, registers | 1 << 23)
        add("MUBUF", "lds", base | 1 << 16, registers & ~0xFF00)
    for op in range(16):
        base, registers = 0xE8000000 | (op & 7) << 16, 2 | 12 << 8 | 2 << 16 | (op >> 3) << 21 | 128 << 24
        for number in range(1, 128): add("MTBUF", f"fmt{number}", base | number << 19 | 1 << 13, registers)
        for name, mode in (("off", 0), ("offen", 1 << 12), ("both", 3 << 12), ("glc", 1 << 14)):
            add("MTBUF", name, base | 77 << 19 | mode | 8, registers)
        add("MTBUF", "tfe", base | 77 << 19, registers | 1 << 23)
    for op in range(0x100):
        for dimension in range(8):
            base, registers = 0xF0000000 | (op & 0x7F) << 18 | op >> 7 | dimension << 3, 1 | 12 << 8 | 2 << 16 | 4 << 21
            for mask in (1, 0xF, 3, 4):
                add("MIMG", f"d{dimension}m{mask:x}", base | mask << 8, registers)
                if mask not in (0xF, 1): continue
                for name, first, second in (("glc", 1 << 13, 0), ("a16", 0, 1 << 30), ("d16", 0, 1 << 31), ("unrm", 1 << 12, 0),
                                            ("tfe", 1 << 16, 0), ("lwe", 1 << 17, 0), ("r128", 1 << 15, 0)):
                    add("MIMG", f"d{dimension}m{mask:x}{name}", base | mask << 8 | first, registers | second)
            addresses = (0x09070503, 0x1F1D1B19, 0x27252321)
            for count in (1, 2, 3):
                add("MIMG", f"d{dimension}nsa{count + 1}", base | 0xF << 8 | count << 1, registers, *addresses[:count])
    for target in (*range(10), *range(12, 16), 20, 32, 33, 63):
        for enable in (0, 1, 3, 0xF):
            for name, bits in (("", 0), ("compr", 1 << 10), ("done", 1 << 11), ("vm", 1 << 12), ("all", 7 << 10)):
                add("EXP", f"t{target}e{enable:x}{name}", 0xF8000000 | enable | target << 4 | bits, 0x04030201)


def run(cpu, wave, lines, *options):
    size = f"+wavefrontsize{wave},-wavefrontsize{96 - wave}"
    return subprocess.run([MC, "-triple=amdgcn", "-mcpu=" + cpu, "-mattr=" + size, "-show-encoding", *options],
                          input="\n".join(lines) + "\n", capture_output=True, text=True)


def faulty(errors, kind):
    return {int(line) - 1 for line in re.findall(r"<stdin>:(\d+):\d+: " + kind, errors)}


def exist(cpu, wave):
    """The (family, form, hex, asm) of the forms that are instructions."""
    def bytes_of(words): return ",".join(f"0x{byte:02x}" for word in words for byte in word.to_bytes(4, "little"))

    items = forms
    while True:
        result = run(cpu, wave, [bytes_of([*words, MARK]) for _, _, words in items], "-disassemble")
        bad = faulty(result.stderr, "warning")
        if not bad: break
        items = [item for index, item in enumerate(items) if index not in bad]
    groups = [[]]
    for line in result.stdout.splitlines():
        match = re.match(r"^\s*(.*?)\s*[;/]+ encoding: \[(.*?)\]", line)
        if not match: continue
        if match.group(1).startswith("s_nop 0x7a5c"): groups.append([])
        else: groups[-1].append(match.groups())
    groups.pop()
    assert len(groups) == len(items)
    good = [(family, form, words, *group[0]) for (family, form, words), group in zip(items, groups) if len(group) == 1]
    bad = faulty(run(cpu, wave, [asm for *_, asm, _ in good]).stderr, "error")
    seen = set()
    for index, (family, form, words, asm, encoding) in enumerate(good):
        if index in bad or asm in seen: continue
        seen.add(asm)
        yield family, form, " ".join(f"{word:08X}" for word in words[:len(encoding.split(",")) // 4]), asm


def reduce(waves):
    """waves: (family, form, hex, asm) -> the waves it exists in."""
    families = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for (family, form, words, asm), sizes in waves.items(): families[family][asm.split(" ")[0]][form].append((sizes, words, asm))
    for family, instructions in families.items():
        count = collections.Counter()
        distinct = {form for by_form in instructions.values() for form in by_form}
        extra = max(1, -(-4 * len(distinct) // len(instructions)))
        for by_form in instructions.values():
            first, *rest = by_form
            for form in [first, *sorted(rest, key=lambda form: count[form])[:extra]]:
                count[form] += 1
                for sizes, words, asm in by_form[form]: yield "*" if len(sizes) == 2 else str(sizes[0]), family, words, asm


scalar()
vector()
memory()
waves, known = {}, set()
for cpu in ("gfx1030", "gfx1013"):
    found = [(wave, item) for wave in (32, 64) for item in exist(cpu, wave) if item[3].split(" ")[0] not in known]
    known |= {item[3].split(" ")[0] for _, item in found}
    for wave, item in found: waves.setdefault(item, []).append(wave)
rows = list(reduce(waves))
with open(pathlib.Path(__file__).with_name("Rdna2InstructionForms.txt"), "w") as table:
    table.write("# Generated by rdna2_instruction_forms.py with llvm-mc: wave (* for both), encoding, hex words, assembly.\n")
    table.writelines("\t".join(row) + "\n" for row in rows)
print(f"{sum(map(len, waves.values()))} encodings exist, {len(rows)} rows kept")
