#!/usr/bin/env python3
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
"""GPU time per encoder of the arms of a replay (docs/macos/frame-replay.md, called by replay-frames.sh).

usage: replay-encoders.py <output folder of replay-frames.sh> [rows to print, default 25]

Reads the pass profile (SHARPEMU_METAL_V2_PROFILE_PASSES=1) in the logs <arm><round>.log. An encoder is known by its frame, its
kind, its shaders and which of its like it is in the frame. Its figure is the least over the passes that count, then the mean over the arm's
runs: what makes a pass slow is mostly the clock, and equal runs agree better on the least than on the median. Where one encoder ends and the next begins depends in part on the timing, and on the switch an arm sets. Those of
which not every run has the same number, in three of four passes at least, are therefore compared as one sum, and the report says
how much that is. So are the encoders without a shader.
"""

import collections
import pathlib
import re
import statistics
import sys

ENCODER = re.compile(r"\[PASS-PROF\] f=(\d+) s=(\d+) i=(\d+) k=(\S+) us=([\d.]+) .*?\bsh=\[(.*?)\]")
PRESENT = re.compile(r"\[PASS-PROF\] present f=(\d+) ")
PASS = re.compile(r"\[FRAME-REPLAY\] pass (\d+)( \(warm-up\))?:")
CUT, BARE = "encoders cut differently from pass to pass or run to run, all together", "encoders without a shader, all together"
LARGE = 1.0  # ms: below, the profile's own resolution shows
# Two equal processes with --keep-busy on a quiet machine, encoders of 1 ms and more that both had: the middle one, the 90th of 100.
KNOWN = "0.7% apart in the middle, 4.2% at the 90th of 100"


def passes_of(log):
    """The passes that count: for each, (frame of the pass, kind, shaders) -> times in ms, in the order of the submissions."""
    passes, counted, presents, lines = 0, [], 0, collections.defaultdict(list)
    with open(log, errors="replace") as file:
        for line in file:
            if end := PASS.search(line):
                passes += 1
                if not end[2]:
                    counted.append(int(end[1]) - 1)
            elif shown := PRESENT.search(line):
                presents = int(shown[1]) + 1
            elif made := ENCODER.search(line):
                lines[int(made[1])].append((int(made[2]), int(made[3]), made[4], re.sub(r"\*\d+", "", made[6]), float(made[5]) / 1000))
    if not counted or not lines:
        sys.exit(f"replay-encoders: no pass that counts, or no pass profile, in {log}")
    # The profile's lines come into the log late, a frame or so behind the pass they belong to. Its frame numbers tell.
    if presents == 0 or presents % passes:
        sys.exit(f"replay-encoders: {presents} pictures in {passes} passes: which pass an encoder belongs to cannot be told in {log}")
    frames = presents // passes
    found = []
    for number in counted:
        one = collections.defaultdict(list)
        for frame in range(frames):
            for _, _, kind, shaders, ms in sorted(lines[number * frames + frame]):
                one[frame, kind, shaders].append(ms)
        found.append(one)
    return found


def usual(run, key):
    return statistics.median_low([len(one.get(key, ())) for one in run])


def same_everywhere(runs, key):
    count = usual(runs[0], key)
    return count > 0 and all(sum(len(one.get(key, ())) == count for one in run) >= len(run) * 0.75 for run in runs)


def figures(runs):
    """For each run: ((frame, kind, shaders), number of its like), CUT or BARE -> ms, the least over the passes."""
    keys = {key for run in runs for one in run for key in one}
    bare = {key for key in keys if key[2] == "-"}
    alike = {key for key in keys - bare if same_everywhere(runs, key)}
    results = []
    for run in runs:
        result = {}
        for key in alike:
            count = usual(run, key)
            fitting = [one[key] for one in run if len(one.get(key, ())) == count]
            for number in range(count):
                result[key, number] = min(times[number] for times in fitting)
        for name, summed in ((CUT, keys - bare - alike), (BARE, bare)):
            result[name] = min(sum(sum(one.get(key, ())) for key in summed) for one in run)
        results.append(result)
    return results


def spread(runs, encoders):
    """How far an encoder's runs of one arm are apart, in percent, sorted."""
    return sorted(100 * (max(run[e] for run in runs) - min(run[e] for run in runs)) / statistics.mean(run[e] for run in runs)
                  for e in encoders if any(run[e] for run in runs))


def at(ordered, part):
    return ordered[min(int(len(ordered) * part), len(ordered) - 1)]


def name(encoder, full):
    if isinstance(encoder, str):
        return encoder
    (frame, kind, shaders), number = encoder
    if not full and len(names := shaders.split(";")) > 1:
        shaders = f"{names[0]} and {len(names) - 1} more"
    return f"frame {frame + 1} {kind} {shaders} #{number + 1}"


def report(folder, rows):
    logs = collections.defaultdict(list)
    for log in sorted(folder.glob("*.log")):
        if re.fullmatch(r"[A-Z]\d+", log.stem):
            logs[log.stem[0]].append(log)
    if not logs:
        sys.exit(f"replay-encoders: no logs of arms in {folder}")
    names = [(arm, log) for arm in sorted(logs) for log in logs[arm]]
    results = figures([passes_of(log) for _, log in names])
    arms = {arm: [result for (of, _), result in zip(names, results) if of == arm] for arm in sorted(logs)}
    encoders = list(results[0])
    mean = {arm: {e: statistics.mean(run[e] for run in runs) for e in encoders} for arm, runs in arms.items()}
    first, *others = arms
    alone = [e for e in encoders if not isinstance(e, str)]
    large = [e for e in alone if max(mean[arm][e] for arm in arms) >= LARGE]
    small = [e for e in alone if e not in set(large)]

    full, short = [], []

    def say(line, brief=None):
        full.append(line)
        short.append(line if brief is None else brief)

    say("encoders, ms of a whole pass: the least over the passes, the mean over an arm's runs")
    for arm, runs in arms.items():
        change = "" if arm == first else f", {percent(sum(mean[first].values()), sum(mean[arm].values()))} against {first}"
        say(f"  {arm}: {sum(mean[arm].values()):.1f} in all{change} (runs: {' '.join(f'{sum(run.values()):.1f}' for run in runs)})")
    # What the machine alone makes of equal work, from this very comparison where an arm ran twice.
    own = {arm: found for arm, runs in arms.items() if len(runs) > 1 and (found := spread(runs, large))}
    for arm, found in own.items():
        say(f"  {arm} against itself: {len(found)} encoders of {LARGE:.0f} ms and more, {at(found, .5):.1f}% apart in the middle, "
            f"{at(found, .9):.1f}% at the 90th of 100")
    if not own:
        say(f"  no arm ran twice, so nothing here says what chance makes; on a quiet machine equal runs were {KNOWN}")
    if (cut := sum(mean[first][e] for e in encoders if e == CUT)) > 0:
        say(f"  {cut:.1f} ms of {first} are in {CUT.removesuffix(', all together')}: these have one row")
    noise = max((at(found, .9) for found in own.values()), default=None)

    for arm in others:
        a, b = mean[first], mean[arm]

        def certain(e):
            one, other = [run[e] for run in arms[first]], [run[e] for run in arms[arm]]
            return noise is not None and min(len(one), len(other)) > 1 and abs(b[e] - a[e]) * 100 > noise * a[e] and \
                (max(one) < min(other) or max(other) < min(one))

        say(f"{first} against {arm}: {len(large)} encoders of {LARGE:.0f} ms and more, the largest differences first"
            + ("; * more than chance makes here" if noise is not None else ""))
        say(f"  {first:>8} {arm:>8} {'ms':>8} {'':>8}")
        for row, e in enumerate(sorted(large, key=lambda e: -abs(b[e] - a[e]))):
            line = f"  {a[e]:8.2f} {b[e]:8.2f} {b[e] - a[e]:+8.2f} {percent(a[e], b[e]):>8} {'*' if certain(e) else ' '} "
            full.append(line + name(e, True))
            if row < rows:
                short.append(line + name(e, False))
        for e, line in ((small, f"the {len(small)} smaller ones, all together"), ([CUT], CUT), ([BARE], BARE)):
            one, other = sum(a[key] for key in e), sum(b[key] for key in e)
            say(f"  {one:8.2f} {other:8.2f} {other - one:+8.2f} {percent(one, other):>8}   {line}")
    if not others:
        for row, e in enumerate(sorted(large, key=lambda e: -mean[first][e])):
            full.append(f"  {mean[first][e]:8.2f} {name(e, True)}")
            if row < rows:
                short.append(f"  {mean[first][e]:8.2f} {name(e, False)}")
    (folder / "encoders.txt").write_text("\n".join(full) + "\n")
    if len(large) > rows:
        short.append(f"  all {len(large)}, with every shader: {folder / 'encoders.txt'}")
    print("\n".join(short))


def percent(a, b):
    return f"{100 * (b / a - 1):+.1f}%" if a else "new" if b else ""


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    report(pathlib.Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) == 3 else 25)
