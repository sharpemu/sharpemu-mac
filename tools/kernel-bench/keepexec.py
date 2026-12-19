# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
# Exact rewrite: an 'if (exec) { ... }' whose body is only pure declarations and register
# assignments becomes unguarded declarations plus 'vN = exec ? X : vN;' selects.
import re, sys
src = open(sys.argv[1]).read(); KEEP = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None; k = src.index('kernel void'); head, body = src[:k], src[k:].split('\n')
DECL = re.compile(r'^\s*(?:uint|int|float|bool|uint2|uint4|float2|float4|vec<\w+, \d>|ulong) t\d+ = [^;]*;$')
ASSIGN = re.compile(r'^(\s*)([vs]\d+|ml\d+|vcc|scc) = ([^;]*);$')
ONE = re.compile(r'^(\s*)if \(exec\) \{ ([vs]\d+) = ([^;]*); \}$')
IMPURE = re.compile(r'\.write\(|atomic|sharpemu_store|threadgroup|wave_scratch|simd_|sharpemu_ballot|step_report|lds')
out = []; i = 0; done = kept = 0
while i < len(body):
    line = body[i]
    m = ONE.match(line)
    if m and not IMPURE.search(m.group(3)):
        out.append(f'{m.group(1)}{m.group(2)} = exec ? ({m.group(3)}) : {m.group(2)};' if KEEP is None or m.group(2) in KEEP else f'{m.group(1)}{m.group(2)} = {m.group(3)};'); done += 1; i += 1; continue
    if line.strip() == 'if (exec)' and i + 1 < len(body) and body[i + 1].strip() == '{':
        j = i + 2; inner = []
        while j < len(body) and body[j].strip() != '}':
            inner.append(body[j]); j += 1
        ok = all((DECL.match(l) or ASSIGN.match(l)) and not IMPURE.search(l) for l in inner) and inner
        if ok:
            for l in inner:
                a = ASSIGN.match(l)
                out.append((f'{a.group(1)}{a.group(2)} = exec ? ({a.group(3)}) : {a.group(2)};' if KEEP is None or a.group(2) in KEEP else f'{a.group(1)}{a.group(2)} = {a.group(3)};') if a else l)
            done += 1; i = j + 1; continue
        kept += 1
    out.append(line); i += 1
open(sys.argv[2], 'w').write(head + '\n'.join(out))
print(f'{sys.argv[1]}: {done} guards as selects, {kept} kept', file=sys.stderr)
