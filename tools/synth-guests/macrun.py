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
    shows every flip it was given presented and every submission completed (see check_gpuflip).
--sigterm-after S sends SIGTERM to the app S seconds after the guest's "@@ MARK start" line (gpuflip: inside the flip loop),
or after launch if no such line appears; the guest result is then not required, only a prompt, crash-free exit of both
processes and a GPU summary that accounts for every flip. Never starts while another SharpEmu or SharpEmu.GpuHost runs (waits up to --wait-idle).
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


def check_gpuflip(text, expect_result=True):
    """gpuflip's own verdict plus what B says it did. Returns (reasons, facts)."""
    reasons, facts = [], {}
    totals = guest_rows(text, "gpuflip.total")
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
    if presented != flips:
        reasons.append(f"GPU host presented {presented} of {flips} flips")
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
        r, facts = check_gpuflip(text, expect_result)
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
