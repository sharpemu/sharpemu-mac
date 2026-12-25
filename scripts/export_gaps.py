#!/usr/bin/env python3

# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

"""List guest functions we do not export although we export their siblings.

Reads the [SysAbiExport] attributes under src/ and the name catalog (scripts/ps5_names.txt) and prints
  mismatch  an export whose id is not the hash of its name
  partner   a catalogued function that belongs with one we export: the other half of an
            Open/Close, Create/Delete, Init/Term, Get/Set... pair, or a 2/3/V2/A/B/Async variant
  import    with --imports: a function a program imports and nothing provides
            (nidmap.py tables; modules the program ships itself are left out)
  log       with --logs: an unresolved import that a run really called
With --prefix the report is limited to functions that start with it, and every catalogued one is listed.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aerolib_catalog import DEFAULT_NAMES_FILE, compute_nid, read_names  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ATTRIBUTE = re.compile(r"\[(?:method:\s*)?SysAbiExport\s*\((?P<body>.*?)\)\s*[\],]", re.DOTALL)
FIELD = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
LOGGED_CALL = re.compile(r"unresolved occurrence=(\d+): nid=(\S+) name=")
LOGGED_TOTALS = "Unresolved imports called in this run: "
LOGGED_TOTAL = re.compile(r"\((\S+)\) x(\d+)")

# Words a program calls together. Each tuple is one set of alternatives per role.
PAIRS = [
    (("Open",), ("Close",)),
    (("Create",), ("Delete", "Destroy", "Release")),
    (("Init", "Initialize"), ("Term", "Terminate", "Finalize", "Exit", "End")),
    (("Start",), ("Stop", "Abort", "End")),
    (("Begin",), ("End", "Abort")),
    (("Lock",), ("Unlock",)),
    (("Register",), ("Unregister",)),
    (("Add",), ("Remove", "Delete")),
    (("Get",), ("Set",)),
    (("Push",), ("Pop",)),
    (("Attach",), ("Detach",)),
    (("Map",), ("Unmap",)),
    (("Load",), ("Unload",)),
    (("Enable",), ("Disable",)),
    (("Read",), ("Write",)),
    (("Alloc", "Allocate"), ("Free", "Release")),
    (("Send",), ("Recv", "Receive")),
    (("Connect",), ("Disconnect",)),
    (("Suspend",), ("Resume",)),
    (("Acquire",), ("Release",)),
    (("Mount",), ("Umount", "Unmount")),
]
SUFFIXES = ("2", "3", "4", "V2", "V3", "A", "B", "Ex", "Async", "_")
WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+|\d+|_+")


@dataclass(frozen=True)
class Export:
    nid: str
    name: str
    library: str


def parse_exports(text: str) -> list[Export]:
    exports = []
    for match in ATTRIBUTE.finditer(text):
        fields = dict(FIELD.findall(match["body"]))
        name = fields.get("ExportName", "")
        if name or "Nid" in fields:
            # The source generator hashes the name when an attribute gives no id.
            exports.append(Export(fields.get("Nid") or compute_nid(name), name, fields.get("LibraryName", "?")))
    return exports


def partners(name: str) -> set[str]:
    """Every name that would belong with this one; most of them do not exist."""
    words = [(match.group(), match.start(), match.end()) for match in WORDS.finditer(name)]
    found = set()
    for first, second in PAIRS:
        for here, there in ((first, second), (second, first)):
            for word, start, end in words:
                if word in here:
                    found.update(name[:start] + other + name[end:] for other in there)
    found.update(name + suffix for suffix in SUFFIXES)
    found.update(name[: -len(suffix)] for suffix in SUFFIXES if name.endswith(suffix))
    found.discard(name)
    return found


def read_imports(paths: list[Path]) -> dict[str, dict[str, set[str]]]:
    """program -> nid -> libraries, without the modules the program ships. Files are <program>.<module>.tsv."""
    programs: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for path in paths:
        program, _, module = path.stem.partition(".")
        programs[program].append((module, path))
    result = {}
    for program, tables in programs.items():
        shipped = {module.casefold() for module, _ in tables}
        wanted: dict[str, set[str]] = defaultdict(set)
        for _, path in tables:
            for line in path.read_text(encoding="utf-8").splitlines():
                columns = line.split("\t")
                if line.startswith("#") or len(columns) < 7:
                    continue
                nid, library, module = columns[3], columns[5], columns[6]
                if module.casefold() not in shipped and library.casefold() not in shipped:
                    wanted[nid].add(library)
        result[program] = wanted
    return result


def read_calls(log: str) -> Counter[str]:
    """nid -> the highest number of calls a line of the log gives: a single call's or the total at the end."""
    called: Counter[str] = Counter()
    for line in log.splitlines():
        if match := LOGGED_CALL.search(line):
            called[match[2]] = max(called[match[2]], int(match[1]))
        elif LOGGED_TOTALS in line:
            for nid, calls in LOGGED_TOTAL.findall(line):
                called[nid] = max(called[nid], int(calls))
    return called


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--names", type=Path, default=DEFAULT_NAMES_FILE)
    parser.add_argument("--src", type=Path, default=REPO / "src")
    parser.add_argument("--prefix", help="only functions whose name starts with this")
    parser.add_argument("--imports", type=Path, nargs="*", default=[], metavar="PROGRAM.MODULE.tsv",
                        help="import tables written by tools/re/nidmap.py")
    parser.add_argument("--logs", type=Path, nargs="*", default=[], help="game.log files of runs")
    args = parser.parse_args()

    names = read_names(args.names)
    by_nid = {compute_nid(name): name for name in names}
    known = set(names)
    exports = [export for path in sorted(args.src.rglob("*.cs"))
               for export in parse_exports(path.read_text(encoding="utf-8", errors="replace"))]
    have = {export.nid for export in exports}
    library_of = {export.name: export.library for export in exports}

    imports = read_imports(args.imports)
    users: dict[str, set[str]] = defaultdict(set)
    libraries: dict[str, set[str]] = defaultdict(set)
    for program, wanted in imports.items():
        for nid, from_libraries in wanted.items():
            users[nid].add(program)
            libraries[nid] |= from_libraries
    called: Counter[str] = Counter()
    for path in args.logs:
        called |= read_calls(path.read_text(encoding="utf-8", errors="replace"))

    def selected(name: str) -> bool:
        return not args.prefix or name.startswith(args.prefix)

    rows = []
    for export in exports:
        if export.nid != compute_nid(export.name) and selected(export.name):
            rows.append(("mismatch", export.library, export.name, export.nid, "", ""))

    missing: dict[str, set[str]] = defaultdict(set)
    for export in exports:
        for partner in partners(export.name) & known:
            if compute_nid(partner) not in have:
                missing[partner].add(export.name)
    if args.prefix:
        for name in known:
            if name.startswith(args.prefix) and compute_nid(name) not in have:
                missing.setdefault(name, set())
    for name, siblings in missing.items():
        nid = compute_nid(name)
        if selected(name):
            library = library_of.get(next(iter(sorted(siblings)), ""), "?")
            rows.append(("partner", library, name, nid, ",".join(sorted(siblings)), ",".join(sorted(users[nid]))))

    for nid, programs in users.items():
        name = by_nid.get(nid, "?")
        if programs and nid not in have and selected(name):
            rows.append(("import", ",".join(sorted(libraries[nid])), name, nid, "", ",".join(sorted(programs))))
    for nid, count in called.items():
        name = by_nid.get(nid, "?")
        if nid not in have and selected(name):
            rows.append(("log", "?", name, nid, "", f"calls>={count}"))

    print("kind\tlibrary\tname\tnid\tsiblings\tused_by")
    for row in sorted(set(rows)):
        print("\t".join(row))
    kinds = Counter(row[0] for row in set(rows))
    print(f"{len(have)} exported ids, {len(names)} catalogued names; {dict(kinds)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
