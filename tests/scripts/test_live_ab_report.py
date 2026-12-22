# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

import pathlib
import subprocess
import tempfile
import unittest


SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts/macos/live-ab-report.py"


def window(proc, w, slot, rnd, values, mean, acked="1", extra=""):
    return (f"[LIVE-AB] window proc={proc} w={w} label={slot} round={rnd} slot={slot} values=[{values}] seconds=19.00 "
            f"source=guest_flips frames=200 mean_ms={mean:.3f} median_ms={mean:.3f} p95_ms={mean + 5:.3f} acked={acked}{extra}\n")


def ack(proc, w, name, value, ok="1"):
    return f"[LIVE-AB] ack proc={proc} w={w} set {name}={value} ok={ok} from=0 frame=10 lag_ms=40.0\n"


def run(log_text):
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = pathlib.Path(tmp)
        (run_dir / "game.log").write_text(log_text)
        result = subprocess.run(["python3", str(SCRIPT), str(run_dir)], capture_output=True, text=True)
        return result.returncode, result.stdout


class LiveAbReportTests(unittest.TestCase):
    def abba(self, name, a, b, means, ack_ok=None):
        # One round, A B B A, acknowledged by the GPU host; the guest process measures (acked=- : not its switch).
        text = "[GPUHOST] unrelated line\n"
        slots = ["A", "B", "B", "A"]
        for w, slot in enumerate(slots):
            value = a if slot == "A" else b
            ok = "1" if ack_ok is None else ack_ok[w]
            if ok is not None:
                text += ack("gpuhost", w, name, value, ok)
            text += window("guest", w, slot, 0, f"{name}={value}", means[w], acked="-")
        return text

    def test_pairs_means_and_difference(self):
        code, out = run(self.abba("SHARPEMU_DRAW_REPEAT", "0", "1", [80.0, 76.0, 77.0, 81.0]))
        self.assertEqual(code, 0, out)
        self.assertIn("A [SHARPEMU_DRAW_REPEAT=0] n=2 mean_ms=80.500", out)
        self.assertIn("B [SHARPEMU_DRAW_REPEAT=1] n=2 mean_ms=76.500", out)
        self.assertIn("B - A = -4.000 ms", out)
        # Pairs: (w0, w1) and (w3, w2).
        self.assertIn("pair 1: A w=0 80.000 B w=1 76.000 B-A=-4.000", out)
        self.assertIn("pair 2: A w=3 81.000 B w=2 77.000 B-A=-4.000", out)
        self.assertIn("all agree", out)
        self.assertNotIn("REFUSED", out)

    def test_unacknowledged_and_late_windows_are_refused(self):
        # w=1 never acknowledged (a dropped flip), w=2 acknowledged late: both left out of the means.
        code, out = run(self.abba("SHARPEMU_DRAW_REPEAT", "0", "1", [80.0, 70.0, 60.0, 81.0], ack_ok=["1", None, "0", "1"]))
        self.assertEqual(code, 0, out)
        self.assertIn("REFUSED proc=guest w=1 label=B: SHARPEMU_DRAW_REPEAT was never acknowledged", out)
        self.assertIn("REFUSED proc=guest w=2 label=B: SHARPEMU_DRAW_REPEAT was acknowledged late", out)
        self.assertIn("A [SHARPEMU_DRAW_REPEAT=0] n=2 mean_ms=80.500", out)
        self.assertNotIn("B [SHARPEMU_DRAW_REPEAT=1]", out)

    def test_process_reporting_acked_zero_refuses_the_window(self):
        text = self.abba("SHARPEMU_DRAW_REPEAT", "0", "1", [80.0, 76.0, 77.0, 81.0])
        text += window("gpuhost", 1, "B", 0, "SHARPEMU_DRAW_REPEAT=1", 76.0, acked="0")
        _, out = run(text)
        self.assertIn("REFUSED proc=guest w=1 label=B: a process reports acked=0", out)

    def test_delay_slope_and_zero_applied_delay(self):
        name = "delay.worker_draw"
        text = ""
        delays = {"0": "[]", "500": "[worker_draw:7000.0@500]"}
        per_frame = {"0": 0.0, "500": 3500.0}
        means = [80.0, 3500.0 * 0.5 + 80.0, 3500.0 * 0.5 + 80.0, 80.0]
        for w, slot in enumerate(["A", "B", "B", "A"]):
            value = "0" if slot == "A" else "500"
            text += ack("guest", w, name, value)
            text += ack("gpuhost", w, name, value)
            extra = f" delay_per_frame={delays[value]} delay_ms_per_frame={per_frame[value]:.3f}"
            text += window("gpuhost", w, slot, 0, f"{name}={value}", means[w], extra=extra)
        _, out = run(text)
        self.assertIn("slope = (B - A) / delay change = 0.500", out)
        # The same B window with no delay applied (the site never ran) is refused.
        broken = text.replace("delay_per_frame=[worker_draw:7000.0@500]", "delay_per_frame=[worker_draw:0.0@500]", 1)
        _, out = run(broken)
        self.assertIn("REFUSED proc=gpuhost w=1 label=B: delay.worker_draw=500 was applied zero times", out)

    def test_no_window_lines_is_an_error(self):
        code, out = run("[METAL-V2][PERF] seconds=2.00\n")
        self.assertEqual(code, 1)
        self.assertIn("no [LIVE-AB] window lines", out)


if __name__ == "__main__":
    unittest.main()
