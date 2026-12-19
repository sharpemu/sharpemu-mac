# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
# Counts lanes with exec set after each 'exec = tN;' in a line range (step_report[1+N]).
import re, sys
src = open(sys.argv[1]).read().split('\n'); out = []; n = 0
lo, hi = int(sys.argv[3]), int(sys.argv[4])
for i, line in enumerate(src):
    out.append(line)
    if lo <= i + 1 <= hi and re.search(r'^\s*(exec = t\d+;|uint t\d+ = sharpemu_load_dword\(b2)', line):
        n += 1
        out.append(f'if (exec) atomic_fetch_add_explicit(&sharpemu_resources.step_report[{n}], 1u, memory_order_relaxed);')
        print(f'probe {n}: line {i+1}: {line.strip()[:80]}', file=sys.stderr)
open(sys.argv[2], 'w').write('\n'.join(out))
