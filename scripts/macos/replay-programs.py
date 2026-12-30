#!/usr/bin/env python3
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
"""GPU time per compute program of a replay in which every dispatch had an encoder of its own (docs/macos/frame-replay.md).

usage: replay-programs.py <output folder, split> [<output folder, normal pass profile>]

The first folder comes from replay-frames.sh --keep-busy with SHARPEMU_METAL_V2_PROFILE_PASSES=1 SHARPEMU_METAL_V2_PROFILE_SPLIT_COMPUTE=1
SHARPEMU_METAL_V2_PROFILE_PASSES_MIN_US=0; the second from --encoders. The normal profile names only the six most frequent programs of an
encoder, so it cannot say what a program costs. Splitting changes the scheduling: these are weights, no frame times.

A use is one dispatch of the frames. Over the passes that count it has a least time and a median; a program's figures are the means over its
uses, and its ms a frame are those of the least times. Every number is as measured: "empty" below is what an encoder costs by itself, and is not taken off.
"""

import collections
import pathlib
import re
import statistics
import sys

PASS = re.compile(r"\[FRAME-REPLAY\] pass (\d+)( \(warm-up\))?:")
FRAMES = re.compile(r"\[FRAME-REPLAY\] .*?\b(\d+) frames, \d+ submissions,")
PRESENT = re.compile(r"\[PASS-PROF\] present f=(\d+) ")
ENCODER = re.compile(r"\[PASS-PROF\] f=(\d+) s=(\d+) i=(\d+) k=(\S+) us=(\?|[\d.]+) .*?\bsh=\[(.*?)\]")
PROGRAM = re.compile(r"\b(?:cs|vs)=0x([0-9A-F]{16})")
GROUPS = re.compile(r"\bgroups=(\d+)x(\d+)x(\d+)")


class Log:
    """One run: for each pass that counts, its compute encoders as (frame, listed programs, us or None), in their order."""

    def __init__(self, path):
        self.passes, counted, presents, lines = [], [], 0, collections.defaultdict(list)
        total, self.frames = 0, 0
        with open(path, errors="replace") as file:
            for line in file:
                if end := PASS.search(line):
                    total += 1
                    if not end[2]:
                        counted.append(int(end[1]) - 1)
                elif self.frames == 0 and (said := FRAMES.search(line)):
                    self.frames = int(said[1])
                elif shown := PRESENT.search(line):
                    presents = int(shown[1]) + 1
                elif (made := ENCODER.search(line)) and made[4] == "compute":
                    listed = [] if made[6] == "-" else made[6].split(";")
                    lines[int(made[1])].append((int(made[2]), int(made[3]), listed, None if made[5] == "?" else float(made[5])))
        if not counted or not lines:
            sys.exit(f"replay-programs: no pass that counts, or no pass profile, in {path}")
        # A run that was ended has the pictures of a pass it did not finish; that pass has no line and does not count.
        whole = presents == total * self.frames or total * self.frames < presents < (total + 1) * self.frames
        if self.frames == 0 or not whole:
            sys.exit(f"replay-programs: {presents} pictures in {total} passes of {self.frames} frames: which pass an encoder belongs to cannot be told in {path}")
        for number in counted:
            self.passes.append([(frame, listed, us) for frame in range(self.frames)
                                for _, _, listed, us in sorted(lines[number * self.frames + frame], key=lambda made: made[:2])])


def logs(folder):
    found = [Log(path) for path in sorted(pathlib.Path(folder).glob("*.log")) if re.fullmatch(r"[A-Z]\d+", path.stem)]
    return found or sys.exit(f"replay-programs: no logs of arms in {folder}")


def share(listed):
    return sum(int(entry.rsplit("*", 1)[1]) for entry in listed)


def report(split, normal=None):
    runs = logs(split)
    frames = runs[0].frames
    passes = [one for run in runs for one in run.passes]
    times = collections.defaultdict(list)  # (frame, program, which of its uses) -> us in each pass
    groups, uses = {}, collections.defaultdict(list)
    shared = untimed = bare = 0
    shared_us = 0.0
    for one in passes:
        seen = collections.Counter()
        for frame, listed, us in one:
            if not listed:
                bare += 1
                continue
            if share(listed) != 1:
                shared += 1
                shared_us += us or 0
                continue
            program = (PROGRAM.search(listed[0]) or [None, listed[0][:40]])[1]
            key = (frame, program, seen[frame, program])
            seen[frame, program] += 1
            if us is None:
                untimed += 1
                continue
            times[key].append(us)
            if made := GROUPS.search(listed[0]):
                groups.setdefault(key, int(made[1]) * int(made[2]) * int(made[3]))
        count = collections.Counter()
        for (_, program), number in seen.items():
            count[program] += number
        for program, number in count.items():
            uses[program].append(number)
    need = len(passes) / 2
    # A dispatch most passes do not have (another cut of the work) would weigh as much as one all have.
    kept = {key: found for key, found in times.items() if len(found) > need}
    rare = sum(sum(found) for key, found in times.items() if key not in kept) / len(passes) / frames / 1000
    table = collections.defaultdict(list)
    for (_, program, _), found in kept.items():
        table[program].append((min(found), statistics.median(found)))
    # By the least time: what else the machine did, and a clock that was down, only ever add.
    rows = sorted(((sum(least for least, _ in found) / frames / 1000, program, len(found) / frames,
                    statistics.mean(least for least, _ in found), statistics.mean(m for _, m in found))
                   for program, found in table.items()), reverse=True)
    whole = sum(row[0] for row in rows)
    middle_whole = sum(m for found in table.values() for _, m in found) / frames / 1000
    single = [min(found) for key, found in kept.items() if groups.get(key) == 1]

    yield f"# {len(passes)} passes of {frames} frames; a frame's figures are the mean of the {frames}"
    if single:
        yield (f"# empty: a dispatch of one group takes {min(single):.0f} us at least, {statistics.median(single):.0f} us in the middle "
               f"({len(single)} dispatches of one group in all frames; the profile counts whole us)")
    else:
        yield "# empty: no dispatch of one group"
    yield f"# dispatches that still share an encoder: {shared / len(passes) / frames:.1f} encoders a frame, {shared_us / len(passes) / frames / 1000:.2f} ms, in no row"
    yield (f"# encoders without a dispatch: {bare / len(passes) / frames:.1f} a frame; dispatches without a time: {untimed / len(passes) / frames:.1f} a frame; "
           f"dispatches less than half the passes have: {rare:.2f} ms a frame, in no row")
    yield f"# sum of the rows: {whole:.2f} ms a frame by the least times, {middle_whole:.2f} by the medians, {sum(row[2] for row in rows):.0f} dispatches"
    if normal:
        ordinary = [sum(us or 0 for _, _, us in one) / run.frames / 1000 for run in logs(normal) for one in run.passes]
        yield f"# compute of a normal pass: {statistics.median(ordinary):.2f} ms a frame in the middle, {min(ordinary):.2f} at least ({len(ordinary)} passes)"
    yield "program           uses/frame   us/use least  us/use median   ms/frame   share"
    for ms, program, number, least, middle in rows:
        yield f"{program:<16}  {number:10.2f}  {least:13.1f}  {middle:13.1f}  {ms:9.3f}  {100 * ms / whole if whole else 0:5.1f}%"


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    for text in report(*sys.argv[1:]):
        print(text)
