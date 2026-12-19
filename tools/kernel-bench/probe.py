# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
# Inserts block-entry counters (step_report[1+N]) after selected lines of a kernel; prints the map.
import re, sys
src = open(sys.argv[1]).read().split('\n'); out = []; n = 0; k = False
pat = re.compile(sys.argv[3])
for i, line in enumerate(src):
    out.append(line)
    if 'kernel void' in line: k = True
    if k and pat.search(line) and line.rstrip().endswith(';'):
        n += 1
        out.append(f'atomic_fetch_add_explicit(&sharpemu_resources.step_report[{n}], 1u, memory_order_relaxed);')
        print(f'probe {n}: line {i+1}: {line.strip()[:90]}', file=sys.stderr)
open(sys.argv[2], 'w').write('\n'.join(out))
