# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

import pathlib
import subprocess
import tempfile
import unittest


SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts/macos/replay-programs.py"
HEAVY, LIGHT = "00000000000000AA", "00000000000000BB"


def dispatch(program, groups="8x8x1", count=1):
    return f"dispatch/compute/cs=0x{program}/groups={groups}/threadgroup=8x8x1*{count}"


def log(passes, frames=1, warm=1):
    """passes: for each pass its compute encoders of a frame: (us, shaders)."""
    text, serial = f"[FRAME-REPLAY] /recording: {frames} frames, 32 submissions, 1 MiB of memory in 1 views loaded in 1.0 s\n", 0
    for number, encoders in enumerate(passes):
        for frame in range(number * frames, (number + 1) * frames):
            for us, shaders in encoders:
                serial += 1
                text += (f"[METAL-V2][PASS-PROF] f={frame} s={serial} i=0 k=compute us={us} gap_us=0 draws=1 tg=0 ld_mb=0.0 st_mb=0.0 end=end "
                         f"a=[n=1] sh=[{shaders}] after=[-] n_after=0 joins=0 t0_us=1\n")
            text += f"[METAL-V2][PASS-PROF] present f={frame} serial={serial}\n"
        text += f"[FRAME-REPLAY] pass {number + 1}{' (warm-up)' if number < warm else ''}: 9.9 ms\n"
    return text


class ReplayProgramsTests(unittest.TestCase):
    def report(self, split, normal=None):
        with tempfile.TemporaryDirectory() as folder:
            arguments = [SCRIPT]
            for name, text in (("split", split), ("normal", normal)):
                if text is not None:
                    (pathlib.Path(folder) / name).mkdir()
                    (pathlib.Path(folder) / name / "A1.log").write_text(text)
                    arguments.append(pathlib.Path(folder) / name)
            result = subprocess.run(arguments, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout

    def test_a_rare_heavy_program_keeps_its_time(self):
        one = [(4000, dispatch(HEAVY))] + [(10, dispatch(LIGHT))] * 20
        text = self.report(log([one, one, one], frames=2), log([[(4100, dispatch(LIGHT, count=20))]] * 2))
        rows = [line.split() for line in text.splitlines() if line.startswith("0000")]
        self.assertEqual(rows[0], [HEAVY, "1.00", "4000.0", "4000.0", "4.000", "95.2%"])
        self.assertEqual(rows[1], [LIGHT, "20.00", "10.0", "10.0", "0.200", "4.8%"])
        self.assertIn("sum of the rows: 4.20 ms a frame by the least times, 4.20 by the medians, 21 dispatches", text)
        self.assertIn("compute of a normal pass: 4.10 ms", text)

    def test_least_and_median_leave_the_warm_up_out(self):
        text = self.report(log([[(1, dispatch(HEAVY))], [(30, dispatch(HEAVY))], [(10, dispatch(HEAVY))], [(20, dispatch(HEAVY))]]))
        self.assertIn(f"{HEAVY}        1.00           10.0           20.0", text)

    def test_the_ms_of_a_frame_leave_out_what_a_busy_machine_added(self):
        text = self.report(log([[(us, dispatch(HEAVY))] for us in (4000, 1000, 9000)], warm=0))
        self.assertIn("sum of the rows: 1.00 ms a frame by the least times, 4.00 by the medians", text)
        self.assertIn("1000.0         4000.0      1.000", text)

    def test_a_run_that_was_ended_counts_with_the_passes_it_finished(self):
        one, frames = [(10, dispatch(HEAVY))], 2
        whole = log([one, one, [(90, dispatch(HEAVY))]], frames)
        ended = whole[:whole.rindex("[METAL-V2][PASS-PROF] f=")]
        self.assertIn("1 passes of 2 frames", self.report(ended))
        self.assertIn(f"{HEAVY}        1.00           10.0           10.0", self.report(ended))

    def test_an_empty_encoder_is_the_least_dispatch_of_one_group(self):
        one = [(3, dispatch(HEAVY, "1x1x1")), (5, dispatch(LIGHT, "1x1x1")), (1, dispatch(LIGHT))]
        self.assertIn("a dispatch of one group takes 3 us at least, 4 us in the middle (2 dispatches", self.report(log([one, one])))

    def test_shared_encoders_and_missing_times_are_counted_and_in_no_row(self):
        one = [(7, dispatch(HEAVY)), (1000, dispatch(LIGHT, count=2)), ("?", dispatch(HEAVY)), (2, "-")]
        text = self.report(log([one, one]))
        self.assertIn("share an encoder: 1.0 encoders a frame, 1.00 ms", text)
        self.assertIn("without a dispatch: 1.0 a frame; dispatches without a time: 1.0 a frame", text)
        self.assertNotIn(f"\n{LIGHT}", text)
        self.assertIn("sum of the rows: 0.01 ms a frame by the least times, 0.01 by the medians, 1 dispatches", text)


if __name__ == "__main__":
    unittest.main()
