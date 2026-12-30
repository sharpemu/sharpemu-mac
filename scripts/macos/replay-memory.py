#!/usr/bin/env python3
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
"""Compares guest memory of replayed runs page by page (replay-frames.sh --hash; docs/macos/frame-replay.md).

    replay-memory.py <output folder of replay-frames.sh>

A title's frame depends in part on what the GPU finishes first, so two equal runs differ in some pages. Pages that are the same
in all runs of one arm, the same in all runs of the other, and not the same in both are what the arms' difference made.
"""

import array
import pathlib
import re
import sys

NAMED = 12
PAGE = 0x4000  # FramePages.PageBytes


def load(path):
    words = array.array("Q", path.read_bytes())
    if sys.byteorder != "little":
        words.byteswap()
    return dict(zip(words[0::2], words[1::2]))


def ranges(pages):
    """Neighbouring pages as (first, last)."""
    found = []
    for page in sorted(pages):
        if found and page - found[-1][1] == PAGE:
            found[-1][1] = page
        else:
            found.append([page, page])
    return found


def steady(runs):
    """The pages all runs agree on, with their hash."""
    first, *others = runs
    return {page: value for page, value in first.items() if all(run.get(page) == value for run in others)}


def compare(arms):
    """arms: name -> [run]; a run: page -> hash. Yields the lines of the report."""
    kept = {}
    for name, runs in arms.items():
        kept[name] = steady(runs)
        pages = set().union(*runs)
        moving = len(pages) - len(kept[name])
        if len(runs) > 1:
            yield f"memory, arm {name}: {moving} of {len(pages)} pages differ between its {len(runs)} runs ({100 * moving / max(1, len(pages)):.3f} %)"
        else:
            yield f"memory, arm {name}: one run only, so a difference to another arm may be chance (--rounds 2)"
    base, *others = arms
    for name in others:
        changed = {page for page, value in kept[base].items() if kept[name].get(page, value) != value}
        yield f"memory, arm {base} against {name}: {len(changed)} pages differ that every run of either arm agrees on"
        spans = ranges(changed)
        for first, last in spans[:NAMED]:
            yield f"  0x{first:X} to 0x{last:X}"
        if len(spans) > NAMED:
            yield f"  and {len(spans) - NAMED} more ranges"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    arms = {}
    for path in sorted(pathlib.Path(sys.argv[1]).glob("*.pages")):
        if match := re.fullmatch(r"([A-Z])\d+", path.stem):
            arms.setdefault(match[1], []).append(load(path))
    if not arms:
        sys.exit(f"replay-memory: no page hashes in {sys.argv[1]}")
    for line in compare(arms):
        print(line)


if __name__ == "__main__":
    main()
