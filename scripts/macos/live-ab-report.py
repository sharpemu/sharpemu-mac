#!/usr/bin/env python3
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
"""Summarise the live A/B windows of one run (SHARPEMU_LIVE_AB / SHARPEMU_LIVE_CONTROL, docs/macos/testing.md).

usage: live-ab-report.py <run dir | game.log> [--metric mean_ms|median_ms|p95_ms]

Reads the `[LIVE-AB]` lines both processes write and prints, per process and per scheduled switch set:
the mean of the A windows, the mean of the B windows, B - A, and B - A of every pair (A1/B1 and A2/B2 of
each A B B A round), so a reader sees whether every pair agrees. A sequence schedule (NAME=v0/v1/...)
prints the mean per value instead. With a delay switch (delay.<site>) it also prints the slope: frame-time
change per millisecond of delay per frame (about 1.0 = the site is on the critical path, about 0 = it is not).

A window is refused, and left out of every mean, when a switch it sets was not acknowledged (`ack ... ok=1`)
by a process that owns it, when an acknowledgement came after the settle time (`ok=0`), when a process reports
`acked=0`, or when a delay above zero was applied zero times. Refused windows are listed with the reason.
"""
from __future__ import annotations

import os
import re
import statistics
import sys
from collections import defaultdict

TAG = '[LIVE-AB]'
FIELD = re.compile(r'(?<![\w.])([a-z_]+)=(\[[^\]]*\]|"[^"]*"|\S+)')


def fields(line: str) -> dict[str, str]:
    body = line[line.index(TAG) + len(TAG):]
    return {key: value for key, value in FIELD.findall(body)}


def parse_values(text: str) -> dict[str, str]:
    inner = text.strip('[]')
    out = {}
    for item in filter(None, inner.split(',')):
        name, _, value = item.partition('=')
        out[name] = value
    return out


def parse_delays(text: str) -> dict[str, float]:
    """delay_per_frame=[site:count@us,...] -> site -> count per frame."""
    out = {}
    for item in filter(None, text.strip('[]').split(',')):
        site, _, rest = item.partition(':')
        count, _, _ = rest.partition('@')
        out[site] = float(count)
    return out


def read(path: str):
    windows = []          # one dict per window line
    acks = defaultdict(lambda: defaultdict(list))   # w -> name -> [ok flags]
    with open(path, errors='replace') as handle:
        for line in handle:
            if TAG not in line:
                continue
            body = line[line.index(TAG) + len(TAG):].lstrip()
            kind = body.split(' ', 1)[0]
            if kind == 'ack':
                f = fields(line)
                m = re.search(r' set (\S+?)=(\S+) ok=([01])', body)
                if m:
                    acks[f.get('w', '?')][m.group(1)].append(m.group(3) == '1')
            elif kind == 'window':
                f = fields(line)
                f['values_map'] = parse_values(f.get('values', '[]'))
                windows.append(f)
    return windows, acks


def refusal(window: dict, acks, all_lines: list[dict]) -> str | None:
    w = window.get('w')
    if window.get('round', '-') == '-':
        return None  # a manual measure window sets nothing
    for name, value in window['values_map'].items():
        flags = acks.get(w, {}).get(name, [])
        if not flags:
            return f'{name} was never acknowledged (no process committed it)'
        if not all(flags):
            return f'{name} was acknowledged late (after the settle time)'
    same = [line for line in all_lines if line.get('w') == w]
    if any(line.get('acked') == '0' for line in same):
        return 'a process reports acked=0'
    for name, value in window['values_map'].items():
        if name.startswith('delay.') and float(value) > 0:
            site = name[len('delay.'):]
            applied = max((parse_delays(line.get('delay_per_frame', '[]')).get(site, 0.0) for line in same), default=0.0)
            if applied == 0:
                return f'{name}={value} was applied zero times in the window'
    return None


def mean(values):
    return statistics.fmean(values) if values else float('nan')


def fmt(value: float) -> str:
    return 'nan' if value != value else f'{value:.3f}'


def report(path: str, metric: str = 'mean_ms', out=sys.stdout) -> int:
    windows, acks = read(path)
    if not windows:
        print(f'{path}: no [LIVE-AB] window lines', file=out)
        return 1

    refused = []
    good = []
    for window in windows:
        why = refusal(window, acks, windows)
        (refused if why else good).append((window, why))

    for window, why in refused:
        print(f"REFUSED proc={window.get('proc')} w={window.get('w')} label={window.get('label')}: {why}", file=out)

    # Group by process and by the set of switch names the windows assign.
    groups = defaultdict(list)
    for window, _ in good:
        if window.get('round', '-') == '-':
            print(f"measure proc={window.get('proc')} w={window.get('w')} label={window.get('label')} "
                  f"{metric}={window.get(metric)} frames={window.get('frames')}", file=out)
            continue
        names = tuple(sorted(window['values_map']))
        groups[(window.get('proc'), names)].append(window)

    for (proc, names), members in sorted(groups.items()):
        print(f'\nproc={proc} switches={",".join(names)} metric={metric} windows={len(members)}', file=out)
        extra_keys = [key for key in ('worker_busy_ms', 'gpu_ms', 'draws', 'delay_ms_per_frame') if key in members[0]]
        by_slot = defaultdict(list)
        for window in members:
            by_slot[window['slot']].append(window)
        delay_names = [name for name in names if name.startswith('delay.')]

        def slot_line(slot, items):
            values = ','.join(f'{k}={v}' for k, v in sorted(items[0]['values_map'].items()))
            text = f'  {slot:>3} [{values}] n={len(items)} {metric}={fmt(mean([float(i[metric]) for i in items]))}'
            for key in extra_keys:
                text += f' {key}={fmt(mean([float(i[key]) for i in items]))}'
            return text

        for slot in sorted(by_slot):
            print(slot_line(slot, by_slot[slot]), file=out)

        if set(by_slot) == {'A', 'B'}:
            a = mean([float(w[metric]) for w in by_slot['A']])
            b = mean([float(w[metric]) for w in by_slot['B']])
            print(f'  B - A = {fmt(b - a)} ms', file=out)
            # Pairs: in each round A1 B1 B2 A2 -> (A1, B1) and (A2, B2).
            rounds = defaultdict(dict)
            for window in members:
                rounds[window['round']].setdefault(window['slot'], []).append(window)
            pair_diffs = []
            for rnd in sorted(rounds, key=lambda r: int(r)):
                slots = rounds[rnd]
                a_list = sorted(slots.get('A', []), key=lambda w: int(w['w']))
                b_list = sorted(slots.get('B', []), key=lambda w: int(w['w']))
                # A1 with B1 (first of each), A2 with B2 (second of each).
                for index, (wa, wb) in enumerate(zip(a_list, b_list)):
                    diff = float(wb[metric]) - float(wa[metric])
                    pair_diffs.append(diff)
                    print(f'  round {rnd} pair {index + 1}: A w={wa["w"]} {fmt(float(wa[metric]))} '
                          f'B w={wb["w"]} {fmt(float(wb[metric]))} B-A={fmt(diff)}', file=out)
            if pair_diffs:
                agree = all(d > 0 for d in pair_diffs) or all(d < 0 for d in pair_diffs)
                print(f'  pairs: {len(pair_diffs)} B-A=[{" ".join(fmt(d) for d in pair_diffs)}] '
                      f'{"all agree" if agree else "DISAGREE"}', file=out)
            if delay_names and 'delay_ms_per_frame' in members[0]:
                da = mean([float(w['delay_ms_per_frame']) for w in by_slot['A']])
                db = mean([float(w['delay_ms_per_frame']) for w in by_slot['B']])
                if db != da:
                    print(f'  slope = (B - A) / delay change = {fmt((b - a) / (db - da))} '
                          f'(delay {fmt(da)} -> {fmt(db)} ms/frame)', file=out)
        elif delay_names and 'delay_ms_per_frame' in members[0]:
            zero = [w for w in members if float(w['delay_ms_per_frame']) == 0]
            base = mean([float(w[metric]) for w in zero])
            for slot in sorted(by_slot):
                items = by_slot[slot]
                delay = mean([float(w['delay_ms_per_frame']) for w in items])
                if delay > 0 and zero:
                    slope = (mean([float(w[metric]) for w in items]) - base) / delay
                    print(f'  slope {slot}: ({metric} - zero-delay mean {fmt(base)}) / {fmt(delay)} ms delay = {fmt(slope)}',
                          file=out)
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    path = argv[1]
    if os.path.isdir(path):
        path = os.path.join(path, 'game.log')
    metric = 'mean_ms'
    if '--metric' in argv:
        metric = argv[argv.index('--metric') + 1]
    return report(path, metric)


if __name__ == '__main__':
    sys.exit(main(sys.argv))
