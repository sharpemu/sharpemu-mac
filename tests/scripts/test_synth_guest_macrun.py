# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

import importlib.util
import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/synth-guests/macrun.py"
SPEC = importlib.util.spec_from_file_location("macrun", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

SUMMARY = ("[GPU-SPLIT] GPU host summary records=900 submissions={subs} flips={flips} flips_refused=0 "
           "flips_presented={presented} flips_discarded=0 flips_cancelled=0 flips_completed_on_gpu=0")


def good_log(frames=120, flips=120, presented=120, subs=0, agc_submits=None, extra=""):
    lines = [
        "@@ gpuflip.cfg frames=120 width=1920 height=1080",
        f"@@ gpuflip.total frames={frames} flips_ok={frames} events={frames} verify_bad=0 elapsed_us=2000000",
    ]
    if agc_submits is not None:
        lines.append(f"@@ gpuflip.agc submits={agc_submits} writes_ok={agc_submits} labels_ok={agc_submits}")
    lines += [
        "@@ DONE guest=gpuflip",
        "[INFO][SharpEmu.CLI] Program.cs:631 SharpEmu execution completed. Result=ORBIS_GEN2_OK (0x00000000)",
        SUMMARY.format(subs=subs, flips=flips, presented=presented),
    ]
    return "\n".join(lines) + extra


class CommonChecks(unittest.TestCase):
    def test_a_clean_run_has_no_reasons(self):
        self.assertEqual(MODULE.check_common(good_log(), 0), [])

    def test_result_done_and_exit_code_are_required(self):
        reasons = MODULE.check_common("@@ calib guest=x\n", 1)
        self.assertEqual(len(reasons), 3)
        self.assertIn("exit code 1", reasons)

    def test_a_sigterm_run_needs_no_result_but_still_no_fatal_or_warning(self):
        self.assertEqual(MODULE.check_common("partial\n", -15, expect_result=False), [])
        reasons = MODULE.check_common("[LOADER][FATAL] Unhandled exception filter fired.\n", -15, expect_result=False)
        self.assertEqual(len(reasons), 1)
        self.assertTrue(reasons[0].startswith("fatal line"))

    def test_guest_errors_and_shutdown_warnings_fail_the_run(self):
        text = good_log(extra="\n@@ ERROR gpuflip_verify what=label got=0 want=7\n"
                              "[HOST][WARN] The thread \"x\" did not end within 5000 ms of its owner's shutdown; it is left running.\n"
                              "[METAL-V2][WARN] The GPU worker did not stop within two seconds.\n")
        reasons = MODULE.check_common(text, 0)
        self.assertEqual(len(reasons), 3)
        self.assertIn("guest reported: gpuflip_verify what=label got=0 want=7", reasons)


class GpuflipChecks(unittest.TestCase):
    def test_every_flip_presented_passes(self):
        reasons, facts = MODULE.check_gpuflip(good_log())
        self.assertEqual(reasons, [])
        self.assertEqual(facts["gpu_flips_presented"], 120)
        self.assertEqual(facts["guest_flips_ok"], 120)

    def test_flips_that_never_reached_the_screen_fail(self):
        reasons, _ = MODULE.check_gpuflip(good_log(presented=0))
        self.assertEqual(reasons, ["GPU host presented 0 of 120 flips"])

    def test_the_gpu_host_must_have_been_given_every_flip(self):
        reasons, _ = MODULE.check_gpuflip(good_log(flips=100, presented=100))
        self.assertEqual(reasons, ["GPU host was given 100 flips, the guest submitted 120"])

    def test_a_missing_summary_fails(self):
        text = good_log().replace("[GPU-SPLIT] GPU host summary", "[GPU-SPLIT] something else")
        reasons, _ = MODULE.check_gpuflip(text)
        self.assertEqual(len(reasons), 1)
        self.assertIn("no GPU host summary", reasons[0])

    def test_the_guests_own_verdict_is_required(self):
        text = good_log().replace("flips_ok=120", "flips_ok=119")
        reasons, _ = MODULE.check_gpuflip(text)
        self.assertEqual(len(reasons), 1)
        self.assertIn("flips_ok=119", reasons[0])

    def test_agc_submissions_must_reach_the_gpu_host(self):
        self.assertEqual(MODULE.check_gpuflip(good_log(subs=120, agc_submits=120))[0], [])
        reasons, _ = MODULE.check_gpuflip(good_log(subs=3, agc_submits=120))
        self.assertEqual(reasons, ["GPU host saw 3 submissions, the guest made 120"])

    def test_a_sigterm_run_only_checks_what_the_gpu_host_did(self):
        text = SUMMARY.format(subs=5, flips=40, presented=40)
        self.assertEqual(MODULE.check_gpuflip(text, expect_result=False)[0], [])
        text = SUMMARY.format(subs=5, flips=40, presented=39)
        self.assertEqual(MODULE.check_gpuflip(text, expect_result=False)[0], ["GPU host presented 39 of 40 flips"])


if __name__ == "__main__":
    unittest.main()
