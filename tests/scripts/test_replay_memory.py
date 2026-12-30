# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

import pathlib
import struct
import subprocess
import tempfile
import unittest


SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts/macos/replay-memory.py"
PAGE = 0x4000


class ReplayMemoryTests(unittest.TestCase):
    def report(self, **runs):
        """runs: name of a run -> the hashes of its pages from 0x100000 on."""
        with tempfile.TemporaryDirectory() as folder:
            for name, hashes in runs.items():
                data = b"".join(struct.pack("<QQ", 0x100000 + at * PAGE, value) for at, value in enumerate(hashes))
                (pathlib.Path(folder) / f"{name}.pages").write_bytes(data)
            return subprocess.run([SCRIPT, folder], capture_output=True, text=True, check=False)

    def test_a_page_that_moves_by_itself_is_no_difference_between_arms(self):
        text = self.report(A1=[1, 2, 3, 4], A2=[1, 9, 3, 4], B1=[1, 8, 3, 4], B2=[1, 7, 3, 4]).stdout
        self.assertIn("arm A: 1 of 4 pages differ between its 2 runs (25.000 %)", text)
        self.assertIn("arm A against B: 0 pages", text)

    def test_what_an_arm_changes_is_named_by_its_range(self):
        text = self.report(A1=[1, 2, 3, 4], A2=[1, 2, 3, 4], B1=[1, 6, 7, 4], B2=[1, 6, 7, 4]).stdout
        self.assertIn("arm A against B: 2 pages", text)
        self.assertIn("0x104000 to 0x108000", text)

    def test_one_run_is_said_to_be_too_few(self):
        self.assertIn("one run only", self.report(A1=[1]).stdout)

    def test_warm_runs_do_not_count_and_nothing_to_compare_fails(self):
        result = self.report(**{"warm-A1": [1]})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no page hashes", result.stderr)


if __name__ == "__main__":
    unittest.main()
