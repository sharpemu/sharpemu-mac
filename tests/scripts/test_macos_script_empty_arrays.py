# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

"""macOS ships bash 3.2, where expanding an empty array under `set -u` is an "unbound variable"
error that ends the script. run-game.sh ended that way after every run that collected no evidence
captures: no final screenshot, a non-zero exit. An array a script starts empty must be expanded as
"${NAME[@]+"${NAME[@]}"}"."""

import pathlib
import re
import shutil
import subprocess
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_DIRS = ("scripts/macos", "scripts/macos/games", "scripts/mac")
STARTS_EMPTY = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)=\(\)")
NOUNSET = re.compile(r"^\s*set\s+-[A-Za-z]*u", re.MULTILINE)


def scripts():
    for directory in SCRIPT_DIRS:
        yield from sorted((ROOT / directory).glob("*.sh"))


def unguarded_expansions(text):
    """(line number, array) for each expansion of a starts-empty array without the guard."""
    found = []
    for name in sorted(set(STARTS_EMPTY.findall(text))):
        guarded = '${%s[@]+"${%s[@]}"}' % (name, name)  # with or without outer quotes
        plain = '"${%s[@]}"' % name
        for number, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            if plain in line.replace(guarded, ""):
                found.append((number, name))
    return found


class EmptyArrayExpansionTests(unittest.TestCase):
    def test_the_harness_scripts_are_found(self):
        names = {path.name for path in scripts()}
        self.assertIn("run-game.sh", names)

    def test_every_array_that_starts_empty_is_expanded_with_the_guard(self):
        for path in scripts():
            text = path.read_text()
            if not NOUNSET.search(text):
                continue
            with self.subTest(script=path.name):
                self.assertEqual([], unguarded_expansions(text))

    def test_the_check_sees_an_unguarded_expansion(self):
        text = 'set -u\nPIDS=()\nfor p in "${PIDS[@]}"; do wait "$p"; done\n'
        self.assertEqual([(3, "PIDS")], unguarded_expansions(text))
        guarded = 'set -u\nPIDS=()\nfor p in "${PIDS[@]+"${PIDS[@]}"}"; do wait "$p"; done\n'
        self.assertEqual([], unguarded_expansions(guarded))
        unquoted = 'set -u\nPIDS=()\nfor p in ${PIDS[@]+"${PIDS[@]}"}; do wait "$p"; done\n'
        self.assertEqual([], unguarded_expansions(unquoted))

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    def test_the_guard_is_what_an_empty_array_needs_under_nounset(self):
        guarded = 'set -u; A=(); for p in "${A[@]+"${A[@]}"}"; do echo "$p"; done; echo ok'
        result = subprocess.run(["bash", "-c", guarded], capture_output=True, text=True, check=False)
        self.assertEqual((0, "ok\n"), (result.returncode, result.stdout))


if __name__ == "__main__":
    unittest.main()
