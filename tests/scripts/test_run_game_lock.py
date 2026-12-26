# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

"""run-game.sh holds the machine-wide game lock while it waits for a calm machine. Builds wait as long as the lock
exists, so a run stopped in that wait must give it back, and one stopped in the queue its place."""

import os
import pathlib
import signal
import subprocess
import tempfile
import time
import unittest


SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts/macos/run-game.sh"
TEXT = SCRIPT.read_text()
WAIT = TEXT[TEXT.index("# Machine-wide single-game lock"):TEXT.index('\nGPID=""\n')]


class GameLockTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.directory.name)
        self.lock = self.root / "gamelock"
        self.queue = self.root / "gamelock.queue"
        tools = self.root / "bin"
        tools.mkdir()
        # No game runs, the load never falls, and a wait is a short one.
        for name, body in (("pgrep", "exit 1"), ("sleep", "exec /bin/sleep 0.05"), ("sysctl", "echo '{ 99.00 99.00 99.00 }'")):
            tool = tools / name
            tool.write_text(f"#!/bin/bash\n{body}\n")
            tool.chmod(0o755)
        self.environment = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "SHARPEMU_GAME_LOCK": str(self.lock),
                            "SHARPEMU_MAX_LOAD": "1", "OUT": str(self.root)}
        self.runs = []

    def tearDown(self):
        for run in self.runs:
            if run.poll() is None:
                run.kill()
            run.wait()
        self.directory.cleanup()

    def start(self):
        # A shell's background job ignores SIGINT, and bash cannot trap a signal it was started with ignored.
        run = subprocess.Popen(["bash", "-c", f"set -u\n{WAIT}"], env=self.environment, stderr=subprocess.DEVNULL,
                               preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
        self.runs.append(run)
        return run

    def wait_for(self, condition):
        deadline = time.monotonic() + 20
        while not condition():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.02)

    def holder(self):
        try:
            return (self.lock / "pid").read_text().strip()
        except FileNotFoundError:
            return ""

    def test_a_run_stopped_while_it_waits_gives_the_lock_back(self):
        for number, code in ((signal.SIGTERM, 143), (signal.SIGINT, 130)):
            with self.subTest(signal=number):
                run = self.start()
                self.wait_for(lambda: self.holder() == str(run.pid))
                run.send_signal(number)
                self.assertEqual(code, run.wait(20))
                self.assertFalse(self.lock.exists())
                self.assertEqual([], list(self.queue.iterdir()))

    def test_a_run_stopped_in_the_queue_leaves_the_lock_to_its_holder(self):
        first = self.start()
        self.wait_for(lambda: self.holder() == str(first.pid))
        second = self.start()
        self.wait_for(lambda: any(ticket.name.endswith(f"-{second.pid}") for ticket in self.queue.iterdir()))
        second.terminate()
        self.assertEqual(143, second.wait(20))
        self.assertEqual(str(first.pid), self.holder())
        self.assertEqual([], list(self.queue.iterdir()))


if __name__ == "__main__":
    unittest.main()
