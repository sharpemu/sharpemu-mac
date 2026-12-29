# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

"""What scripts/macos/build-app.sh refuses, and the macOS version it writes into the bundle."""

import os
import pathlib
import re
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/macos/build-app.sh"


class BuildAppTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "darwin", "the script runs on macOS only")
    def test_switches_of_retired_variants_are_refused(self):
        for name in ("SHARPEMU_MAC_NATIVE_ARM64", "SHARPEMU_MAC_GPU_HOST", "SHARPEMU_MAC_NATIVE_GUI"):
            for value in ("0", "1", ""):
                with self.subTest(name=name, value=value):
                    # Without a PATH to dotnet the script could not build even if it got past the check.
                    result = subprocess.run(["/bin/bash", str(SCRIPT)], capture_output=True, text=True, check=False,
                                            env={"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/"), name: value})
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertIn(name, result.stderr)
                    self.assertIn("native arm64", result.stderr)

    def test_the_bundle_and_the_start_check_name_the_same_macos(self):
        bundle = re.search(r"SHARPEMU_MIN_MACOS:-([0-9.]+)", SCRIPT.read_text())
        program = re.search(r"Minimum = new\((\d+), (\d+)\)", (ROOT / "src/SharpEmu.CLI/MacOSRequirement.cs").read_text())
        self.assertEqual(bundle.group(1), ".".join(program.groups()))


if __name__ == "__main__":
    unittest.main()
