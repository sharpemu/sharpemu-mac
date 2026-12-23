# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

"""run-game.sh ends idle MSBuild nodes and the compiler server before a run. Taken from a build that
is running, they fail it with MSB4166 "Child node exited prematurely", so it must see that build."""

import pathlib
import re
import subprocess
import unittest


SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts/macos/run-game.sh"
FUNCTION = re.search(r"^build_running\(\) \{.*\}$", SCRIPT.read_text(), re.MULTILINE).group(0)
PATTERN = re.compile(re.search(r"pgrep -f '([^']+)'", FUNCTION).group(1))


class BuildServerTests(unittest.TestCase):
    def test_a_running_build_is_seen(self):
        for argv0 in ("dotnet build Some.slnx", "/opt/x/dotnet test tests/Some.Tests"):
            with self.subTest(argv0=argv0):
                build = subprocess.Popen(["bash", "-c", 'exec -a "$1" sleep 30', "bash", argv0])
                try:
                    seen = f"{FUNCTION}\nfor i in $(seq 50); do build_running && exit 0; sleep 0.1; done; exit 1"
                    self.assertEqual(0, subprocess.run(["bash", "-c", seen], check=False).returncode)
                finally:
                    build.kill()
                    build.wait()

    def test_what_is_no_build_is_not_taken_for_one(self):
        for command in ("dotnet build-server shutdown", "/x/dotnet /x/sdk/MSBuild.dll /nodemode:1 /nodeReuse:true",
                        "bash -c cd /x && dotnet build Some.slnx", "/x/dotnet exec VBCSCompiler.dll", "vim dotnet"):
            with self.subTest(command=command):
                self.assertIsNone(PATTERN.search(command))
        self.assertIsNotNone(PATTERN.search("/x/dotnet build"))

    def test_the_servers_are_ended_only_without_a_build(self):
        text = SCRIPT.read_text()
        guard = text.index("\nif build_running; then")
        end = text.index("\nfi\n", guard)
        for line in re.finditer(r"^\s*(?:pkill|dotnet build-server).*$", text, re.MULTILINE):
            self.assertTrue(guard < line.start() < end, line.group(0))


if __name__ == "__main__":
    unittest.main()
