# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

import pathlib
import subprocess
import tempfile
import unittest


SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts/macos/replay-encoders.py"


def encoder(frame, serial, index, kind, us, shaders):
    return (f"[METAL-V2][PASS-PROF] f={frame} s={serial} i={index} k={kind} us={us} gap_us=0 draws=0 tg=0 ld_mb=0.0 st_mb=0.0 end=end "
            f"a=[n=1] sh=[{shaders}] after=[-] n_after=0 joins=0 t0_us=1\n")


def run_log(passes, warm=1, late=1, frames=1):
    """passes: for each pass its encoders (kind, us, shaders), the same in each frame; the last come behind the line of their pass."""
    text, serial, held = "[FRAME-REPLAY] 4 frames\n", 0, []
    for number, encoders in enumerate(passes):
        lines = []
        for frame in range(number * frames, (number + 1) * frames):
            for kind, us, shaders in encoders:
                serial += 1
                lines.append(encoder(frame, serial, 0, kind, us, shaders)
                             + f"[METAL-V2][PASS-PROF] sub f={frame} s={serial} encoders=1 enc_ms=0.00 kind_us=[{kind}:{us}]\n")
            lines.append(f"[METAL-V2][PASS-PROF] present f={frame} serial={serial}\n")
        cut = max(len(lines) - late, 0)
        text += "".join(held + lines[:cut]) + f"[FRAME-REPLAY] pass {number + 1}{' (warm-up)' if number < warm else ''}: 9.9 ms\n"
        held = lines[cut:]
    return text + "".join(held)


def report(logs):
    with tempfile.TemporaryDirectory() as folder:
        for name, text in logs.items():
            (pathlib.Path(folder) / f"{name}.log").write_text(text)
        result = subprocess.run(["python3", str(SCRIPT), folder], capture_output=True, text=True)
        written = pathlib.Path(folder) / "encoders.txt"
        return result, written.read_text() if written.exists() else ""


COLD = [("compute", 90000, "cs=0x1*1")]


def one_pass(first, second=4000):
    return [("compute", first, "cs=0x1*3"), ("compute", second, "cs=0x1*2"), ("render", 2000, "vs=0x2*1;fs=0x3*1"), ("blit", 2, "-")]


def row(text, name):
    return next(line for line in text.splitlines() if line.endswith(name)).split()


class ReplayEncodersTests(unittest.TestCase):
    def test_the_least_of_the_passes_that_count_and_what_chance_makes(self):
        def log(first, second=4000):
            return run_log([COLD, one_pass(first + 100, second), one_pass(first, second), one_pass(first + 9000, second)])

        result, text = report({"A1": log(10000), "A2": log(10100), "B1": log(8000), "B2": log(8100, 4010)})
        self.assertEqual(result.returncode, 0, result.stderr)
        # Neither the warm-up nor the slower passes; the second of the same shaders is another encoder.
        self.assertEqual(row(text, "frame 1 compute cs=0x1 #1")[:5], ["10.05", "8.05", "-2.00", "-19.9%", "*"])
        self.assertEqual(row(text, "frame 1 compute cs=0x1 #2")[:4], ["4.00", "4.00", "+0.00", "+0.1%"])
        self.assertEqual(row(text, "frame 1 render vs=0x2;fs=0x3 #1")[4], "frame")
        self.assertIn("A: 16.1 in all (runs: 16.0 16.1)", text)
        self.assertIn("B: 14.1 in all, -12.4% against A", text)
        self.assertIn("A against itself: 3 encoders of 1 ms and more, 0.0% apart in the middle, 1.0% at the 90th of 100", text)
        self.assertIn("frame 1 render vs=0x2 and 1 more #1", result.stdout)

    def test_a_difference_within_the_runs_is_not_marked(self):
        def log(first):
            return run_log([COLD, one_pass(first)])

        _, text = report({"A1": log(10000), "A2": log(11000), "B1": log(10500), "B2": log(9000)})
        self.assertEqual(row(text, "frame 1 compute cs=0x1 #1")[4], "frame")

    def test_encoders_cut_differently_are_one_sum_and_said(self):
        merged = [("compute", 13000, "cs=0x1*5"), ("render", 2000, "vs=0x2*1;fs=0x3*1"), ("tiler-compute", 1500, "-")]
        _, text = report({"A1": run_log([COLD, one_pass(10000)]), "B1": run_log([COLD, merged])})
        self.assertEqual(row(text, "run to run, all together")[:4], ["14.00", "13.00", "-1.00", "-7.1%"])
        self.assertEqual(row(text, "without a shader, all together")[:3], ["0.00", "1.50", "+1.50"])
        self.assertEqual(row(text, "frame 1 render vs=0x2;fs=0x3 #1")[:2], ["2.00", "2.00"])
        self.assertIn("14.0 ms of A are in encoders cut differently", text)
        self.assertIn("no arm ran twice", text)
        self.assertNotIn("*", text)

    def test_a_pass_that_cuts_differently_does_not_shift_the_others(self):
        odd = [("compute", 14000, "cs=0x1*5"), ("render", 2000, "vs=0x2*1;fs=0x3*1")]
        _, text = report({"A1": run_log([COLD, one_pass(10000), one_pass(10000), odd, one_pass(10000)])})
        self.assertEqual(row(text, "frame 1 compute cs=0x1 #1")[0], "10.00")
        self.assertEqual(row(text, "frame 1 compute cs=0x1 #2")[0], "4.00")

    def test_one_arm_is_listed(self):
        result, text = report({"A1": run_log([COLD, one_pass(10000)])})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(row(text, "frame 1 compute cs=0x1 #1")[0], "10.00")

    def test_a_line_that_comes_late_belongs_to_its_own_pass(self):
        passes = [COLD, one_pass(12000), one_pass(13000), one_pass(30000)]
        for late in (0, 1, 3, 7):
            _, text = report({"A1": run_log(passes, late=late, frames=2)})
            self.assertEqual(row(text, "frame 1 compute cs=0x1 #1")[0], "12.00")
            self.assertEqual(row(text, "frame 2 compute cs=0x1 #1")[0], "12.00")

    def test_pictures_that_do_not_fit_the_passes_are_refused(self):
        log = run_log([COLD, one_pass(10000)]) + "[METAL-V2][PASS-PROF] present f=2 serial=99\n"
        result, _ = report({"A1": log})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("3 pictures in 2 passes", result.stderr)

    def test_logs_without_a_profile_are_refused(self):
        result, text = report({"A1": run_log([COLD, one_pass(10000)]), "B1": run_log([[], []])})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("B1.log", result.stderr)
        self.assertEqual(text, "")


if __name__ == "__main__":
    unittest.main()
