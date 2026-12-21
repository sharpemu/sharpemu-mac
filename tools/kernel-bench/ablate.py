#!/usr/bin/env python3
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
"""Attribution variants of a translated Gen5 compute kernel, for kreplay on a captured dispatch.

Doubling variants run every operation of one class twice, the second copy on an operand offset by a runtime zero
(kreplay binds a zero word at buffer index 2) so the compiler can neither fold nor merge it, and keep the first result
exactly (the second's bits are masked by that zero). Data and control flow stay the game's, so
time(variant) - time(base) is the marginal cost of that class on the real inputs:
  dupsample  texture sample / sample_compare / gather / read
  dupload    buffer loads (sharpemu_load_*, sharpemu_format_fetch*)
  dupstore   buffer stores (sharpemu_store_*) and texture writes
  dupcross   cross-lane operations (simd_shuffle*, simd_ballot via sharpemu_ballot, quad_*, simd_* reductions)
  dupbarrier threadgroup barriers (the wave64 emulation's exchanges through threadgroup memory)
Removal variant (unsound, outputs differ):
  noguard    every "if (exec) { ... }" guard dropped (keepexec.py none)
Counting variant (outputs equal, timing meaningless):
  count      per-site dynamic counts of the classes above (active threads), into kreplay's counter buffer (index 3);
             <out>/<hash8>.sites.tsv maps counter index -> class, statement, texture/buffer expression.
Usage: ablate.py kernel.metal outdir [variant ...]   (default: all)
"""
import os
import re
import sys

KEEP_HELPERS = r'''
// kbench ablation helpers: keep a exactly, b's bits masked by a runtime zero.
#define SHARPEMU_KEEP_BITS(T, U) static inline T sharpemu_keep(T a, T b, uint z) { return as_type<T>(U(as_type<U>(a) | (as_type<U>(b) & U(z)))); }
SHARPEMU_KEEP_BITS(float, uint) SHARPEMU_KEEP_BITS(float2, uint2) SHARPEMU_KEEP_BITS(float3, uint3) SHARPEMU_KEEP_BITS(float4, uint4)
SHARPEMU_KEEP_BITS(half, ushort) SHARPEMU_KEEP_BITS(half2, ushort2) SHARPEMU_KEEP_BITS(half4, ushort4)
SHARPEMU_KEEP_BITS(int, uint) SHARPEMU_KEEP_BITS(int2, uint2) SHARPEMU_KEEP_BITS(int4, uint4)
static inline uint sharpemu_keep(uint a, uint b, uint z) { return a | (b & z); }
static inline uint2 sharpemu_keep(uint2 a, uint2 b, uint z) { return a | (b & uint2(z)); }
static inline uint4 sharpemu_keep(uint4 a, uint4 b, uint z) { return a | (b & uint4(z)); }
static inline ushort sharpemu_keep(ushort a, ushort b, uint z) { return ushort(a | (b & ushort(z))); }
static inline bool sharpemu_keep(bool a, bool b, uint z) { return a || (b && z != 0u); }
'''

SAMPLE = re.compile(r'^(\s*)((?:vec<\w+, \d>|\w+)) (t\d+) = (t\d+)\.(sample_compare|sample|gather_compare|gather|read)\((.*)\);\s*$')
LOAD = re.compile(r'^(\s*)((?:vec<\w+, \d>|\w+)) (t\d+) = (sharpemu_(?:load_\w+|format_fetch\w*))\((.*)\);\s*$')
STORE = re.compile(r'^(\s*)(sharpemu_store_\w+)\((.*)\);\s*$')
TWRITE = re.compile(r'^(\s*)(t\d+)\.write\((.*)\);\s*$')
CROSS = re.compile(r'^(\s*)((?:vec<\w+, \d>|\w+)) (t\d+) = ((?:simd_shuffle\w*|sharpemu_ballot|simd_ballot|quad_\w+|simd_(?:sum|max|min|or|and|xor|prefix\w*)))\((.*)\);\s*$')
BARRIER = re.compile(r'^(\s*)(threadgroup_barrier\(.*\);)\s*$')
TEXDEF = re.compile(r'^\s*(?:texture\w*|depth\w*)<[^>]*> (t\d+) = (sharpemu_resources\.\w+\[\w+\]);')


def split_args(text):
    out, depth, cur = [], 0, ''
    angle = 0
    for ch in text:
        if ch in '([{' or (ch == '<' and re.search(r'(vec|array)$', cur)):
            depth += 1
            angle += ch == '<'
        elif ch in ')]}' or (ch == '>' and angle > 0 and not cur.endswith('-')):
            depth -= 1
            angle -= ch == '>' 
        if ch == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
            continue
        cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def perturb(expr, kind):
    # kind: 'f' a float coordinate vector, 'u' an integer coordinate / address
    z = 'sharpemu_abl_zf' if kind == 'f' else 'sharpemu_abl_z'
    return f'(({expr}) + {z})'


def body_range(lines):
    start = next(i for i, l in enumerate(lines) if 'kernel void gen5_cs(' in l)
    return start


def transform(src, variant):
    lines = src.split('\n')
    k = body_range(lines)
    # kernel parameters: a zero word and the counters
    sig_end = next(i for i in range(k, len(lines)) if lines[i].strip() == '{')
    lines[sig_end - 1] = lines[sig_end - 1].rstrip()
    assert lines[sig_end - 1].endswith(')'), lines[sig_end - 1]
    lines[sig_end - 1] = lines[sig_end - 1][:-1] + ',\n    constant uint& sharpemu_abl_zero [[buffer(2)]],\n    device atomic_uint* sharpemu_abl_count [[buffer(3)]])'
    lines.insert(sig_end + 1, '    uint sharpemu_abl_z = sharpemu_abl_zero; float sharpemu_abl_zf = as_type<float>(sharpemu_abl_z);')
    out, sites = [], []
    texdefs = {}
    n = [0]

    def count(indent, cls, what):
        idx = len(sites)
        sites.append((cls, what))
        return f'{indent}{{ uint sharpemu_c = simd_sum(1u); if (simd_is_first()) atomic_fetch_add_explicit(&sharpemu_abl_count[{idx}], sharpemu_c, memory_order_relaxed); }}'

    for i, line in enumerate(lines):
        if i <= sig_end + 1:
            out.append(line)
            continue
        m = TEXDEF.match(line)
        if m:
            texdefs[m.group(1)] = m.group(2)
        m = SAMPLE.match(line)
        if m:
            ind, ty, dst, tex, op, args = m.groups()
            a = split_args(args)
            ci = 0 if op == 'read' else 1
            if variant == 'dupsample':
                b = list(a)
                b[ci] = perturb(a[ci], 'u' if op == 'read' else 'f')
                out += [line, f'{ind}{ty} {dst}_d = {tex}.{op}({", ".join(b)});', f'{ind}{dst} = sharpemu_keep({dst}, {dst}_d, sharpemu_abl_z);']
                continue
            if variant == 'count':
                out += [count(ind, op, texdefs.get(tex, tex)), line]
                continue
        m = LOAD.match(line)
        if m:
            ind, ty, dst, fn, args = m.groups()
            a = split_args(args)
            if variant == 'dupload':
                b = list(a)
                b[2] = perturb(a[2], 'u')
                out += [line, f'{ind}{ty} {dst}_d = {fn}({", ".join(b)});', f'{ind}{dst} = sharpemu_keep({dst}, {dst}_d, sharpemu_abl_z);']
                continue
            if variant == 'count':
                out += [count(ind, fn, a[0] + ' ' + a[1]), line]
                continue
        m = STORE.match(line)
        if m and variant in ('dupstore', 'count'):
            ind, fn, args = m.groups()
            a = split_args(args)
            if variant == 'dupstore':
                b = list(a)
                b[2] = perturb(a[2], 'u')
                out += [line, f'{ind}{fn}({", ".join(b)});']
            else:
                out += [count(ind, fn, a[0] + ' ' + a[1]), line]
            continue
        m = TWRITE.match(line)
        if m and variant in ('dupstore', 'count'):
            ind, tex, args = m.groups()
            a = split_args(args)
            if variant == 'dupstore':
                b = list(a)
                b[1] = perturb(a[1], 'u')
                out += [line, f'{ind}{tex}.write({", ".join(b)});']
            else:
                out += [count(ind, 'write', texdefs.get(tex, tex)), line]
            continue
        m = CROSS.match(line)
        if m and variant in ('dupcross', 'count'):
            ind, ty, dst, fn, args = m.groups()
            a = split_args(args)
            if variant == 'dupcross':
                b = list(a)
                if fn == 'sharpemu_ballot' or fn == 'simd_ballot':
                    b[0] = f'(({a[0]}) != (sharpemu_abl_z != 0u))'
                else:
                    b[0] = f'sharpemu_keep({a[0]}, {a[0]}, sharpemu_abl_z)' if len(a) == 1 else perturb(a[0], 'u') if ty.startswith('uint') else a[0]
                    if len(b) > 1:
                        b[1] = f'({b[1]} ^ (ushort)sharpemu_abl_z)' if '(ushort)' in b[1] else perturb(b[1], 'u')
                out += [line, f'{ind}{ty} {dst}_d = {fn}({", ".join(b)});', f'{ind}{dst} = sharpemu_keep({dst}, {dst}_d, sharpemu_abl_z);']
            else:
                out += [count(ind, fn, ''), line]
            continue
        m = BARRIER.match(line)
        if m and variant in ('dupbarrier', 'count'):
            ind, stmt = m.groups()
            out += [line, f'{ind}{stmt}'] if variant == 'dupbarrier' else [count(ind, 'barrier', ''), line]
            continue
        if variant == 'count' and line.strip().startswith('if (exec)'):
            out += [count(line[:len(line) - len(line.lstrip())], 'guard', ''), line]
            continue
        out.append(line)
    text = '\n'.join(out)
    # helpers go right before the kernel
    pos = text.index('[[max_total_threads_per_threadgroup') if '[[max_total_threads_per_threadgroup' in text else text.index('kernel void gen5_cs(')
    text = text[:pos] + KEEP_HELPERS + '\n' + text[pos:]
    return text, sites


def main():
    src_path, out_dir = sys.argv[1], sys.argv[2]
    variants = sys.argv[3:] or ['base', 'dupsample', 'dupload', 'dupstore', 'dupcross', 'dupbarrier', 'noguard', 'count']
    src = open(src_path).read()
    os.makedirs(out_dir, exist_ok=True)
    for v in variants:
        if v == 'noguard':
            body = re.sub(r'if \(exec\) \{ (.*?) \}$', r'\1', src, flags=re.M)
            text, _ = transform(body, 'base')
        else:
            text, sites = transform(src, v)
        path = os.path.join(out_dir, f'{v}.metal')
        open(path, 'w').write(text)
        if v == 'count':
            with open(os.path.join(out_dir, 'count.sites.tsv'), 'w') as f:
                for i, (cls, what) in enumerate(sites):
                    f.write(f'{i}\t{cls}\t{what}\n')
        print(path)


if __name__ == '__main__':
    main()
