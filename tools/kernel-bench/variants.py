# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
# Writes one-pattern-at-a-time variants of a translated kernel: <out>/<stem>.<variant>.metal
import re, sys, os
src = open(sys.argv[1]).read(); out = sys.argv[2]; stem = os.path.basename(sys.argv[1]).split('.')[0]
FLUSH = re.compile(r'(static inline float sharpemu_flush_f32_denorm\(float value\)\n\{\n)(.*?)(\n\})', re.S)
def denorm(s): return FLUSH.sub(lambda m: m.group(1) + '    return value;' + m.group(3), s)
def fast(s): return '// kbench:mathmode=fast\n' + denorm(s).replace('#pragma clang fp contract(off)', '#pragma clang fp contract(fast)')
SAMPLE = re.compile(r'^(\s*)((?:vec<(?:float|uint|int), 4>|float4|float|uint4)) (t\d+) = (t\d+\.(?:sample|sample_compare|gather|read)\(.*\));$', re.M)
def execsample(s):
    k = s.index('kernel void')
    return s[:k] + SAMPLE.sub(lambda m: f'{m.group(1)}{m.group(2)} {m.group(3)} = exec ? {m.group(4)} : {m.group(2)}(0);', s[k:])
def nochk(s):
    s = s.replace('    uint value = b[index > last ? last : index];\n    return index < words ? value : 0u;', '    return b[index];')
    s = s.replace('        uint value = b[index > last ? last : index];\n        result[i] = index < words ? value : 0u;', '        result[i] = b[index];')
    return s
V = {'base': lambda s: s, 'denorm': denorm, 'fast': fast, 'execsample': execsample, 'nochk': nochk,
     'all': lambda s: nochk(execsample(fast(s)))}
for name, f in V.items():
    r = f(src)
    if name != 'base' and r == src: print(f'{stem}.{name}: no change', file=sys.stderr)
    n = len(SAMPLE.findall(src[src.index('kernel void'):])) if name == 'execsample' else 0
    open(f'{out}/{stem}.{name}.metal', 'w').write(r)
    if n: print(f'{stem}.execsample: {n} sites', file=sys.stderr)
