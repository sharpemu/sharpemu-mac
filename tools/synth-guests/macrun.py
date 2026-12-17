#!/usr/bin/env python3
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
"""Pass/fail run of one synthetic guest through the built macOS app (harness.py is the Linux CPU bench).

Starts `SharpEmu.app/Contents/MacOS/SharpEmu <guest.bin>` (SHARPEMU_SHADER_PREWARM=0, SHARPEMU_WINDOW_BACKGROUND=1 so the
game window never takes focus from whoever uses the Mac, plus --env, which can override either), output to a log,
and checks what a correct run must show:
  * the guest's own result: "Result=ORBIS_GEN2_OK", "@@ DONE", exit code 0, no "@@ ERROR" line, no fatal line;
  * a clean shutdown: no thread left running / could-not-stop warning, the process pair gone within --exit-grace seconds of
    the end (every process seen under the app is tracked), no crash report newer than the run;
  * gpuflip: the guest's flips all verified, and the GPU process's shutdown summary ("[GPU-SPLIT] GPU host summary")
    shows every flip it was given presented and every submission completed (see check_gpuflip);
  * gpuflip picture: macrun sets SHARPEMU_PRESENT_PROBE=60x34 (--env SHARPEMU_PRESENT_PROBE=0 turns the check off, and the
    result line then says picture=off), so the presenter reads back what it showed through its screenshot path and prints
    one "present_probe" line when its window closes; the samples must be the guest's colour bars under a band that shows
    the index of its last flip, read from the last frame the window drew (see check_gpuflip_picture). No screenshot of the
    screen is taken.
--sigterm-after S sends SIGTERM to the app S seconds after the guest's "@@ MARK start" line (gpuflip: inside the flip loop),
or after launch if no such line appears; the guest result is then not required, only a prompt, crash-free exit of both
processes and a GPU summary in which every flip ended as presented, refused, discarded or cancelled (a clean run needs
every flip presented). Never starts while another SharpEmu or SharpEmu.GpuHost runs (waits up to --wait-idle).
Prints one "[macrun] ... ok=True|False" line and the reasons; exit status 0 only when ok.
"""
import argparse
import glob
import os
import re
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_APP = os.path.join(REPO, "artifacts/macos/SharpEmu.app/Contents/MacOS/SharpEmu")
PROCESS_NAMES = ("SharpEmu", "SharpEmu.GpuHost")
# ReportCrash writes a crashing user process's .ips to /Library/Logs/DiagnosticReports (root-owned) on current macOS, not
# only under the user's Library: both are searched.
CRASH_DIRS = (os.path.expanduser("~/Library/Logs/DiagnosticReports"), "/Library/Logs/DiagnosticReports")

# Lines that make any run fail: the loader's fatal path and every "a thread / stream did not stop" shutdown warning.
FATAL_RE = re.compile(r"\[FATAL\]|Unhandled exception")
SHUTDOWN_WARN_RE = re.compile(r"left running|could not stop|did not stop|did not end within|did not exit", re.IGNORECASE)
SUMMARY_RE = re.compile(r"\[GPU-SPLIT\] GPU host summary (.*)")
PROBE_RE = re.compile(r"\[METAL-V2\]\[INFO\] present_probe (sequence=.*)")
PROBE_MISSING_RE = re.compile(r"\[METAL-V2\]\[WARN\] present_probe (.*)")
PROBE_ENV = "SHARPEMU_PRESENT_PROBE"
# 60x34 cells of 32 x 31.8 frame pixels: row 0 (y = 15.9) hits the centre of each 32x32 block of the band's first block row
# (the 16 frame-index bits, the marker, then black), and the rows below sample every bar at 32 heights.
PROBE_GRID = "60x34"

# gpuflip's bars (k_bars in gpuflip.c, left to right) as R, G, B.
GPUFLIP_BARS = ((255, 255, 255), (255, 255, 0), (0, 255, 255), (0, 255, 0),
                (255, 0, 255), (255, 0, 0), (0, 0, 255), (0, 0, 0))
GPUFLIP_BAND_ROWS = 64  # BAND_H: the rows over the bars that carry the frame index
GPUFLIP_BLOCK = 32  # BLOCK: the band's bit blocks are BLOCK x BLOCK in its first BLOCK rows
GPUFLIP_BITS = 16  # BITS: the frame index, most significant first; block BITS is the marker, the rest of the row black
GPUFLIP_BIT_ONE = (255, 255, 255)
GPUFLIP_BIT_ZERO = (0x20, 0x20, 0x20)
GPUFLIP_MARKER = (255, 0, 0)
# Per-channel tolerance of a sample. Every bar channel is 0 or 255; the B8G8R8A8 sRGB buffer's decode and the present
# pass's 8-bit write keep both exact, and a cell centre is at least 100 px from a bar edge, so filtering adds nothing
# there either. 16 still allows a few steps of rounding should the present path change; a wrong bar is off by 255 in
# at least one channel.
# The band's dark grey 0x20 is the one mid-tone: an sRGB/linear mix-up in the present path would show it as about 0x04 or
# 0x63, far outside the tolerance.
PICTURE_TOLERANCE = 16
EDGE_MARGIN_PX = 4  # a sample this close to a bar, block or band edge (in frame pixels) is not judged


def parse_kv(text):
    """'a=1 b=x' -> {'a': 1, 'b': 'x'} (ints where they parse)."""
    out = {}
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def guest_rows(text, section):
    """Every '@@ <section> k=v ...' line's fields, in order."""
    rows = []
    for line in text.splitlines():
        m = re.search(r"@@ " + re.escape(section) + r"(?: (.*))?$", line)
        if m:
            rows.append(parse_kv(m.group(1) or ""))
    return rows


def check_common(text, rc, expect_result=True):
    """Reasons a run is not correct, for every guest."""
    reasons = []
    if expect_result:
        if "Result=ORBIS_GEN2_OK" not in text:
            reasons.append("run did not finish with Result=ORBIS_GEN2_OK")
        if "@@ DONE" not in text:
            reasons.append("guest did not print @@ DONE")
        if rc != 0:
            reasons.append(f"exit code {rc}")
    for line in text.splitlines():
        if "@@ ERROR" in line:
            reasons.append("guest reported: " + line.split("@@ ERROR", 1)[1].strip())
        elif FATAL_RE.search(line):
            reasons.append("fatal line: " + line.strip()[:200])
        elif SHUTDOWN_WARN_RE.search(line):
            reasons.append("shutdown warning: " + line.strip()[:200])
    return reasons


def gpu_summary(text):
    """The last GPU host summary line's fields, or None."""
    found = None
    for line in text.splitlines():
        m = SUMMARY_RE.search(line)
        if m:
            found = parse_kv(m.group(1))
    return found


def check_gpuflip(text, expect_result=True, picture=False):
    """gpuflip's own verdict plus what B says it did, and with picture, what B showed. Returns (reasons, facts)."""
    reasons, facts = [], {}
    totals = guest_rows(text, "gpuflip.total")
    if picture:
        cfg = (guest_rows(text, "gpuflip.cfg") or [{}])[-1]
        r, f = check_gpuflip_picture(text, expect_result, totals[-1].get("frames") if totals else None,
                                     cfg.get("width", 1920), cfg.get("height", 1080))
        reasons += r
        facts.update(f)
    else:
        facts["picture"] = "off"
    if totals:
        t = totals[-1]
        facts.update({f"guest_{k}": v for k, v in t.items()})
        if expect_result and (t.get("flips_ok") != t.get("frames") or t.get("verify_bad", 1) != 0):
            reasons.append(f"gpuflip: flips_ok={t.get('flips_ok')} of frames={t.get('frames')} verify_bad={t.get('verify_bad')}")
    elif expect_result:
        reasons.append("gpuflip: no @@ gpuflip.total line")
    s = gpu_summary(text)
    if s is None:
        reasons.append("no GPU host summary line (B did not shut down through its summary, or never started)")
        return reasons, facts
    facts.update({f"gpu_{k}": v for k, v in s.items()})
    flips, presented = s.get("flips"), s.get("flips_presented")
    if not isinstance(flips, int) or not isinstance(presented, int):
        reasons.append(f"GPU host summary without flip counters: {s}")
        return reasons, facts
    if expect_result:
        if presented != flips:
            reasons.append(f"GPU host presented {presented} of {flips} flips")
    else:
        # A stop can meet a flip on its way: the GPU process refuses, discards or cancels it and tells the guest process
        # so. What it may not do is lose one, so every flip it was given has to end in exactly one of the four counters.
        ended = [s.get(k) for k in ("flips_presented", "flips_refused", "flips_discarded", "flips_cancelled")]
        if not all(isinstance(v, int) for v in ended):
            reasons.append(f"GPU host summary without every flip outcome counter: {s}")
        elif sum(ended) != flips:
            reasons.append(f"GPU host accounted for {sum(ended)} of {flips} flips "
                           f"(presented {ended[0]}, refused {ended[1]}, discarded {ended[2]}, cancelled {ended[3]})")
    if expect_result and totals and flips != totals[-1].get("frames"):
        reasons.append(f"GPU host was given {flips} flips, the guest submitted {totals[-1].get('frames')}")
    subs, done = s.get("submissions"), s.get("submissions_completed")
    if isinstance(subs, int) and isinstance(done, int) and done != subs:
        reasons.append(f"GPU host completed {done} of {subs} submissions")
    if isinstance(s.get("submissions_failed"), int) and s["submissions_failed"]:
        reasons.append(f"GPU host failed {s['submissions_failed']} submissions")
    agc = guest_rows(text, "gpuflip.agc")
    if expect_result and agc:
        a = agc[-1]
        facts.update({f"agc_{k}": v for k, v in a.items()})
        if isinstance(subs, int) and isinstance(a.get("submits"), int) and subs < a["submits"]:
            reasons.append(f"GPU host saw {subs} submissions, the guest made {a['submits']}")
    return reasons, facts


def present_probe(text):
    """The last present_probe line: {'sequence', 'presented', 'columns', 'rows', 'hdr', 'pixels': [(r, g, b) | None]},
    or None. A malformed line raises ValueError (the check reports it)."""
    found = None
    for line in text.splitlines():
        m = PROBE_RE.search(line)
        if m:
            found = m.group(1)
    if found is None:
        return None
    kv = parse_kv(found)
    cols, rows = (int(v) for v in str(kv.get("grid", "")).split("x"))
    pixels = []
    for tok in str(kv.get("pixels", "")).split(","):
        if tok == "none":
            pixels.append(None)
        elif re.fullmatch(r"[0-9A-Fa-f]{6}", tok):
            pixels.append(tuple(int(tok[i:i + 2], 16) for i in (0, 2, 4)))
        else:
            raise ValueError(f"bad pixel {tok!r}")
    if len(pixels) != cols * rows:
        raise ValueError(f"{len(pixels)} pixels for a {cols}x{rows} grid")
    return {"sequence": kv.get("sequence"), "presented": kv.get("presented"), "columns": cols, "rows": rows,
            "hdr": kv.get("hdr"), "pixels": pixels}


def gpuflip_cell(column, row, columns, rows, width=1920, height=1080):
    """What gpuflip shows at grid cell (column, row)'s centre: ("bar", rgb), ("bit", k) for frame-index bit block k
    (0 = most significant), ("fixed", rgb) for the marker and the black after it, or None where nothing is judged
    (within EDGE_MARGIN_PX of an edge, or the band's lower block row, which repeats the bars)."""
    x = (column + 0.5) / columns * width
    y = (row + 0.5) / rows * height

    def near(v, step):
        return min(v % step, step - v % step) < EDGE_MARGIN_PX

    if y < GPUFLIP_BLOCK:
        if near(y, GPUFLIP_BLOCK) or near(x, GPUFLIP_BLOCK):
            return None
        block = int(x // GPUFLIP_BLOCK)
        if block < GPUFLIP_BITS:
            return ("bit", block)
        return ("fixed", GPUFLIP_MARKER if block == GPUFLIP_BITS else (0, 0, 0))
    if y < GPUFLIP_BAND_ROWS + EDGE_MARGIN_PX:
        return None
    if near(x, width / 8):
        return None
    return ("bar", GPUFLIP_BARS[int(x * 8 // width)])


def gpuflip_expected(column, row, columns, rows, width=1920, height=1080):
    """The bar colour at a cell, or None where no bar is judged."""
    cell = gpuflip_cell(column, row, columns, rows, width, height)
    return cell[1] if cell and cell[0] == "bar" else None


def _close(got, want):
    return got is not None and all(abs(g - w) <= PICTURE_TOLERANCE for g, w in zip(got, want))


def _hex(rgb):
    return "none" if rgb is None else "%02X%02X%02X" % rgb


def check_gpuflip_picture(text, expect_result=True, frames=None, width=1920, height=1080):
    """What the presenter showed last must be gpuflip's picture: the bars, and over them the band with the index of the
    guest's last flip (frames - 1), read from the last frame the window drew. A SIGTERM run (expect_result False) is
    judged on the picture only, and only if a probe line was printed. Returns (reasons, facts)."""
    try:
        probe = present_probe(text)
    except ValueError as e:
        return [f"picture: malformed present_probe line ({e})"], {"picture": "bad"}
    if probe is None:
        if not expect_result:
            return [], {"picture": "absent"}
        missing = [m.group(1) for m in map(PROBE_MISSING_RE.search, text.splitlines()) if m]
        why = f" ({missing[-1]})" if missing else " (the presenter did not close through its end, or the probe was refused)"
        return ["picture: no present_probe line" + why], {"picture": "absent"}
    facts = {"picture_seq": probe["sequence"], "picture_presented": probe["presented"]}
    reasons = []
    if probe["hdr"] != 0:
        return [f"picture: the frame was presented as HDR (hdr={probe['hdr']}); gpuflip's picture is SDR"], facts
    if expect_result and probe["sequence"] != probe["presented"]:
        reasons.append(f"picture: the probe read guest frame {probe['sequence']}, the window last drew {probe['presented']}")
    if expect_result and frames is not None and probe["presented"] != frames:
        reasons.append(f"picture: the window last drew guest frame {probe['presented']}, the guest flipped {frames}")
    bad, judged, bits = [], 0, {}
    for row in range(probe["rows"]):
        for col in range(probe["columns"]):
            cell = gpuflip_cell(col, row, probe["columns"], probe["rows"], width, height)
            if cell is None:
                continue
            judged += 1
            got = probe["pixels"][row * probe["columns"] + col]
            if cell[0] == "bit":
                value = 1 if _close(got, GPUFLIP_BIT_ONE) else 0 if _close(got, GPUFLIP_BIT_ZERO) else None
                if value is None:
                    bad.append(f"({col},{row}) got {_hex(got)} want {_hex(GPUFLIP_BIT_ONE)} or {_hex(GPUFLIP_BIT_ZERO)} (bit {cell[1]})")
                elif bits.setdefault(cell[1], value) != value:
                    bad.append(f"({col},{row}) bit {cell[1]} reads {value}, another sample of it {bits[cell[1]]}")
            elif not _close(got, cell[1]):
                bad.append(f"({col},{row}) got {_hex(got)} want {_hex(cell[1])}")
    index = None
    if len(bits) == GPUFLIP_BITS:
        index = sum(bits[k] << (GPUFLIP_BITS - 1 - k) for k in range(GPUFLIP_BITS))
        facts["picture_index"] = index
    if not judged:
        reasons.append("picture: no probed cell lies on gpuflip's bars or band (grid too coarse or all on edges)")
    elif bad:
        reasons.append(f"picture: {len(bad)} of {judged} probed cells are not gpuflip's picture (tolerance {PICTURE_TOLERANCE}): "
                       + "; ".join(bad[:6]) + (" ..." if len(bad) > 6 else ""))
    elif index is None:
        reasons.append(f"picture: the band's frame index was not sampled ({len(bits)} of {GPUFLIP_BITS} bits; grid {probe['columns']}x{probe['rows']})")
    elif expect_result and frames is not None and index != frames - 1:
        reasons.append(f"picture: the band shows frame index {index}, the guest's last flip was {frames - 1}")
    facts["picture"] = "ok" if not reasons else "bad"
    return reasons, facts


def running(names=PROCESS_NAMES):
    pids = []
    for n in names:
        out = subprocess.run(["pgrep", "-x", n], capture_output=True, text=True).stdout.split()
        pids += [int(p) for p in out]
    return pids


def descendants(pid):
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    kids = [int(p) for p in out]
    for k in list(kids):
        kids += descendants(k)
    return kids


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def crash_reports_since(t0):
    found = []
    for path in [p for d in CRASH_DIRS for p in glob.glob(os.path.join(d, "*"))]:
        base = os.path.basename(path)
        if base.startswith(PROCESS_NAMES) or "SharpEmu" in base:
            try:
                if os.path.getmtime(path) >= t0:
                    found.append(base)
            except OSError:
                pass
    return sorted(found)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("guest")
    ap.add_argument("--app", default=os.environ.get("SHARPEMU_APP", DEFAULT_APP))
    ap.add_argument("--env", action="append", default=[], help="K=V for the emulator (repeatable)")
    ap.add_argument("--log", default=None, help="log path (default: <guest dir>/<guest>-<time>.log)")
    ap.add_argument("--timeout", type=float, default=120, help="cap in seconds: SIGTERM, never SIGKILL (exit 4 if still alive 30 s later)")
    ap.add_argument("--sigterm-after", type=float, default=None, help="send SIGTERM this many seconds after the guest's @@ MARK start line")
    ap.add_argument("--exit-grace", type=float, default=5, help="seconds after a SIGTERM (or the end) for both processes to be gone")
    ap.add_argument("--wait-idle", type=float, default=600, help="seconds to wait for another SharpEmu to finish first")
    args = ap.parse_args()

    gname = os.path.splitext(os.path.basename(args.guest))[0]
    log = args.log or os.path.join(os.path.dirname(os.path.abspath(args.guest)), f"{gname}-{time.strftime('%Y%m%d-%H%M%S')}.log")
    deadline = time.time() + args.wait_idle
    while running():
        if time.time() > deadline:
            print(f"[macrun] another SharpEmu is still running ({running()}); not starting", file=sys.stderr)
            return 3
        time.sleep(2)

    env = dict(os.environ, SHARPEMU_SHADER_PREWARM="0", SHARPEMU_WINDOW_BACKGROUND="1")
    if gname == "gpuflip":
        env[PROBE_ENV] = PROBE_GRID
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v
    t0 = time.time()
    with open(log, "w") as f:
        proc = subprocess.Popen([args.app, os.path.abspath(args.guest)], stdout=f, stderr=subprocess.STDOUT, env=env)
    seen = {proc.pid}
    timed_out = sigtermed = False
    term_at = None
    mark_at = None
    while proc.poll() is None:
        now = time.time() - t0
        seen.update(descendants(proc.pid))
        if args.sigterm_after is not None and mark_at is None:
            with open(log, errors="replace") as f:
                if "@@ MARK start" in f.read():
                    mark_at = now
        since = now - (mark_at if mark_at is not None else 0.0)
        if args.sigterm_after is not None and not sigtermed and since >= args.sigterm_after and (mark_at is not None or now >= args.timeout / 2):
            proc.send_signal(signal.SIGTERM)
            sigtermed, term_at = True, time.time()
        if now >= args.timeout and not timed_out:
            timed_out, term_at = True, time.time()
            proc.send_signal(signal.SIGTERM)
        # Never SIGKILL: killing a process pair doing GPU work has been linked to GPU-driver kernel panics on macOS. A pair
        # that ignores SIGTERM for 30 s is reported (and left running) instead.
        if term_at is not None and time.time() - term_at > 30:
            print(f"[macrun] the app (pid {proc.pid}) did not exit within 30 s of SIGTERM; left running, not killed", file=sys.stderr)
            return 4
        time.sleep(0.05)
    rc = proc.returncode
    ended = time.time()
    exit_s = ended - term_at if term_at else None
    # The rest of the pair must be gone within the grace too (B exits on its own when A goes).
    while any(alive(p) for p in seen) and time.time() - ended < args.exit_grace:
        time.sleep(0.05)
    left = sorted(p for p in seen if alive(p))
    time.sleep(1.0)  # ReportCrash writes its .ips a moment after the process dies
    crashes = crash_reports_since(t0)
    text = open(log, errors="replace").read()

    expect_result = not sigtermed
    reasons = check_common(text, rc, expect_result)
    facts = {}
    if gname == "gpuflip":
        r, facts = check_gpuflip(text, expect_result, picture=env.get(PROBE_ENV, "0").strip() not in ("", "0"))
        reasons += r
    if timed_out:
        reasons.append(f"timed out after {args.timeout:.0f} s")
    if sigtermed and exit_s is not None and exit_s > args.exit_grace:
        reasons.append(f"exit took {exit_s:.1f} s after SIGTERM (> {args.exit_grace} s)")
    if left:
        reasons.append(f"processes left behind: {left}")
    if crashes:
        reasons.append(f"crash reports: {crashes}")
    ok = not reasons
    summary = " ".join(f"{k}={v}" for k, v in sorted(facts.items()))
    print(f"[macrun] {gname} ok={ok} rc={rc} wall={ended - t0:.1f}s sigterm={sigtermed} exit_after_term_s="
          f"{'-' if exit_s is None else f'{exit_s:.2f}'} pids={sorted(seen)} log={log} {summary}")
    for r in reasons:
        print(f"[macrun]   {r}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
