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
        self.assertEqual(MODULE.check_gpuflip(text, expect_result=False)[0],
                         ["GPU host accounted for 39 of 40 flips (presented 39, refused 0, discarded 0, cancelled 0)"])

    def test_a_sigterm_run_accepts_a_flip_the_stop_refused_discarded_or_cancelled(self):
        for outcome in ("flips_refused", "flips_discarded", "flips_cancelled"):
            text = SUMMARY.format(subs=5, flips=40, presented=39).replace(f"{outcome}=0", f"{outcome}=1")
            self.assertEqual(MODULE.check_gpuflip(text, expect_result=False)[0], [], outcome)

    def test_a_clean_run_does_not_accept_a_refused_flip(self):
        text = good_log(presented=119).replace("flips_refused=0", "flips_refused=1")
        self.assertEqual(MODULE.check_gpuflip(text)[0], ["GPU host presented 119 of 120 flips"])

    def test_a_sigterm_summary_without_an_outcome_counter_fails(self):
        text = SUMMARY.format(subs=5, flips=40, presented=40).replace(" flips_cancelled=0", "")
        reasons = MODULE.check_gpuflip(text, expect_result=False)[0]
        self.assertEqual(len(reasons), 1)
        self.assertIn("without every flip outcome counter", reasons[0])



BARS = [(255, 255, 255), (255, 255, 0), (0, 255, 255), (0, 255, 0), (255, 0, 255), (255, 0, 0), (0, 0, 255), (0, 0, 0)]


def picture(x, y, index, width=1920):
    """gpuflip's frame (gpuflip.c fill_bars + draw_band) at frame pixel (x, y)."""
    if y < 32:
        block = x // 32
        if block < 16:
            return (255, 255, 255) if (index >> (15 - block)) & 1 else (0x20, 0x20, 0x20)
        return (255, 0, 0) if block == 16 else (0, 0, 0)
    return BARS[x * 8 // width]


def sampled(grid="60x34", index=119, transform=None, width=1920, height=1080):
    """The probe's pixels for gpuflip's frame, optionally through transform(x, y) -> (x, y) (a presenter bug)."""
    cols, rows = (int(v) for v in grid.split("x"))
    out = []
    for r in range(rows):
        for c in range(cols):
            x, y = int((c + 0.5) / cols * width), int((r + 0.5) / rows * height)
            if transform:
                x, y = transform(x, y)
            out.append("%02X%02X%02X" % picture(x, y, index, width))
    return out


def probe_line(pixels=None, sequence=120, presented=120, grid="60x34", hdr=0):
    pixels = pixels if pixels is not None else sampled(grid)
    return (f"[METAL-V2][INFO] present_probe sequence={sequence} presented={presented} grid={grid} size=3600x2052 "
            f"viewport=0,13.5,3600,2025 hdr={hdr} pixels=" + ",".join(pixels))


def gen5_rt_offset_4(x, y):
    """gpuflip.c's gen5_rt_offset_4: byte offset of (x, y) inside a 128x128 tile of 4-byte elements."""
    o = 0
    o ^= (y << 4) & 0x0070
    o ^= (y << 5) & 0x0F00
    o ^= (y << 9) & 0x1000
    o ^= (y << 8) & 0x4000
    o ^= (x << 2) & 0x000C
    o ^= (x << 5) & 0x0380
    o ^= (x << 4) & 0x0400
    o ^= (x << 6) & 0x0800
    o ^= (x << 9) & 0xA000
    return o


def linear_read_as_tiled(x, y, width=1920):
    """SWIZZLE=0: the presenter detiles a buffer the guest wrote linear; frame pixel (x, y) shows linear pixel n."""
    block = (y // 128) * ((width + 127) // 128) + x // 128
    n = (block * 0x10000 + gen5_rt_offset_4(x % 128, y % 128)) // 4
    return n % width, n // width


class GpuflipPictureChecks(unittest.TestCase):
    def check(self, text, expect_result=True):
        return MODULE.check_gpuflip(text, expect_result, picture=True)

    def test_the_picture_of_the_last_flip_passes(self):
        reasons, facts = self.check(good_log(extra="\n" + probe_line()))
        self.assertEqual(reasons, [])
        self.assertEqual((facts["picture"], facts["picture_seq"], facts["picture_index"]), ("ok", 120, 119))

    def test_rounding_within_the_tolerance_passes(self):
        def nudge(hexes):
            return ["%02X%02X%02X" % tuple(max(0, min(255, int(h[i:i + 2], 16) + (12 if int(h[i:i + 2], 16) < 128 else -12)))
                                          for i in (0, 2, 4)) for h in hexes]
        self.assertEqual(self.check(good_log(extra="\n" + probe_line(nudge(sampled()))))[0], [])

    def test_a_linear_buffer_shown_through_the_tiled_layout_fails(self):
        # The SWIZZLE=0 control, modelled: most cells are wrong.
        reasons, facts = self.check(good_log(extra="\n" + probe_line(sampled(transform=linear_read_as_tiled))))
        self.assertEqual(len(reasons), 1)
        self.assertRegex(reasons[0], r"^picture: \d+ of \d+ probed cells are not gpuflip's picture \(tolerance 16\): \(")
        self.assertEqual(facts["picture"], "bad")

    def test_a_vertically_flipped_picture_fails(self):
        reasons, _ = self.check(good_log(extra="\n" + probe_line(sampled(transform=lambda x, y: (x, 1079 - y)))))
        self.assertEqual(len(reasons), 1)
        self.assertIn("probed cells are not gpuflip's picture", reasons[0])

    def test_an_earlier_flips_buffer_fails_on_the_band(self):
        reasons, facts = self.check(good_log(extra="\n" + probe_line(sampled(index=118))))
        self.assertEqual(reasons, ["picture: the band shows frame index 118, the guest's last flip was 119"])
        self.assertEqual(facts["picture_index"], 118)

    def test_a_gamma_error_on_the_dark_grey_fails(self):
        darkened = [("040404" if h == "202020" else h) for h in sampled()]
        reasons, _ = self.check(good_log(extra="\n" + probe_line(darkened)))
        self.assertEqual(len(reasons), 1)
        self.assertIn("got 040404 want FFFFFF or 202020", reasons[0])

    def test_one_wrong_channel_fails(self):
        pixels = sampled()
        pixels[10 * 60 + 50] = "0020FF"  # a blue-bar cell with green 0x20: beyond the tolerance
        reasons, _ = self.check(good_log(extra="\n" + probe_line(pixels)))
        self.assertEqual(len(reasons), 1)
        self.assertIn("1 of ", reasons[0])
        self.assertIn("(50,10) got 0020FF want 0000FF", reasons[0])

    def test_a_grid_that_misses_the_band_fails(self):
        reasons, _ = self.check(good_log(extra="\n" + probe_line(sampled("8x3"), grid="8x3")))
        self.assertEqual(reasons, ["picture: the band's frame index was not sampled (0 of 16 bits; grid 8x3)"])

    def test_a_missing_probe_line_fails_with_the_presenters_reason(self):
        reasons, _ = self.check(good_log())
        self.assertEqual(len(reasons), 1)
        self.assertIn("no present_probe line", reasons[0])
        text = good_log(extra="\n[METAL-V2][WARN] present_probe no guest frame was read back (presented=120).")
        self.assertIn("no guest frame was read back", self.check(text)[0][0])

    def test_samples_of_an_earlier_frame_fail(self):
        reasons, _ = self.check(good_log(extra="\n" + probe_line(sequence=118)))
        self.assertEqual(reasons, ["picture: the probe read guest frame 118, the window last drew 120"])
        reasons, _ = self.check(good_log(extra="\n" + probe_line(sequence=100, presented=100)))
        self.assertEqual(reasons, ["picture: the window last drew guest frame 100, the guest flipped 120"])

    def test_cropped_cells_and_hdr_frames_fail(self):
        cropped = sampled()
        cropped[5 * 60] = "none"
        self.assertIn("(0,5) got none want FFFFFF", self.check(good_log(extra="\n" + probe_line(cropped)))[0][0])
        reasons, _ = self.check(good_log(extra="\n" + probe_line(hdr=1)))
        self.assertEqual(reasons, ["picture: the frame was presented as HDR (hdr=1); gpuflip's picture is SDR"])

    def test_a_malformed_line_fails(self):
        reasons, _ = self.check(good_log(extra="\n" + probe_line(sampled()[:-1])))
        self.assertEqual(reasons, ["picture: malformed present_probe line (2039 pixels for a 60x34 grid)"])

    def test_the_last_probe_line_counts(self):
        text = good_log(extra="\n" + probe_line(["000000"] * 2040) + "\n" + probe_line())
        self.assertEqual(self.check(text)[0], [])

    def test_band_rows_and_edges_are_not_judged(self):
        self.assertIsNone(MODULE.gpuflip_cell(0, 1, 60, 34))           # y = 47.6: the band's lower block row
        self.assertIsNone(MODULE.gpuflip_cell(7, 5, 60, 34))           # x = 240: the edge between bars 0 and 1
        self.assertEqual(MODULE.gpuflip_cell(3, 0, 60, 34), ("bit", 3))
        self.assertEqual(MODULE.gpuflip_cell(16, 0, 60, 34), ("fixed", (255, 0, 0)))
        self.assertEqual(MODULE.gpuflip_cell(3, 1, 8, 3), ("bar", (0, 255, 0)))
        self.assertIsNone(MODULE.gpuflip_cell(0, 1, 1, 3))             # x = 960: the edge between bars 3 and 4

    def test_a_sigterm_run_is_judged_on_the_picture_only(self):
        summary = "\n" + SUMMARY.format(subs=5, flips=40, presented=40)
        reasons, facts = self.check(summary, expect_result=False)
        self.assertEqual((reasons, facts["picture"]), ([], "absent"))
        warn = "\n[METAL-V2][WARN] present_probe no guest frame was read back (presented=0)."
        self.assertEqual(self.check(summary + warn, expect_result=False)[0], [])
        trailing = probe_line(sampled(index=37), sequence=38, presented=40)
        self.assertEqual(self.check(summary + "\n" + trailing, expect_result=False)[0], [])
        flipped = probe_line(sampled(index=37, transform=lambda x, y: (x, 1079 - y)), sequence=38, presented=38)
        self.assertEqual(len(self.check(summary + "\n" + flipped, expect_result=False)[0]), 1)

    def test_off_says_so(self):
        self.assertEqual(MODULE.check_gpuflip(good_log())[1]["picture"], "off")

if __name__ == "__main__":
    unittest.main()
