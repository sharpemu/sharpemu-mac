# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

import importlib.util
import io
import json
import pathlib
import struct
import subprocess
import tempfile
import unittest


SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts/macos/frametrace.py"
SPEC = importlib.util.spec_from_file_location("frametrace", SCRIPT)
frametrace = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(frametrace)

KINDS = ["None", "GuestFlip", "WorkerFlip", "Shown", "GuestRun", "GuestReady", "GuestSubmit", "Send", "Receive", "Call", "Serve",
         "Slice", "Queued", "Job", "Work", "Commit", "Gpu", "Kernel", "Handler", "Completion", "Label", "Wait", "Signal"]
WAITS = ["None", "Job", "JobsBefore", "ResolverPause", "GpuSerial", "WorkerIdle", "Pipeline", "CompareCrew", "StreamNoWork",
         "StreamBlocked", "StreamSpace", "StreamPosition", "ResolverGate", "ResolverIdle", "ResolveLock", "ShardLock", "EventQueue",
         "SubmitDone", "GuestSleep"]
MS = 1_000_000
BASE = 1_000 * MS


class Process:
    """Builds one process's file; times are ms from the start of the trace."""

    def __init__(self, name, start=0, end=1000, dropped=0):
        self.name, self.start, self.end, self.dropped = name, start, end, dropped
        self.threads, self.strings = {}, []

    def text(self, value):
        if value not in self.strings:
            self.strings.append(value)
        return self.strings.index(value) + 1

    def add(self, thread, kind, start, end, a=0, b=0, c=0, d=0, sub=0, flags=0):
        sub = WAITS.index(sub) if isinstance(sub, str) else sub
        self.threads.setdefault(thread, []).append(struct.pack(
            "<qqQQQBBHI", BASE + round(start * MS), BASE + round(end * MS), a, b, c, KINDS.index(kind), sub, flags, d))

    def write(self, folder, capture=1, epoch=7):
        header = json.dumps({
            "process": self.name, "pid": 1, "capture": capture, "frames": 4, "frequency": 1_000_000_000,
            "start": BASE + round(self.start * MS), "end": BASE + round(self.end * MS), "dropped": self.dropped, "record_bytes": 48,
            "clock_stopwatch": 5_000, "clock_mach_ns": 4_900, "kinds": KINDS, "waits": WAITS, "strings": self.strings,
            "threads": [{"id": index + 1, "name": name, "records": len(records)}
                        for index, (name, records) in enumerate(self.threads.items())],
        }).encode()
        path = pathlib.Path(folder) / f"frametrace-{epoch}-{capture}-{self.name}.bin"
        path.write_bytes(b"SEFRTRC1" + struct.pack("<i", len(header)) + header
                         + b"".join(record for records in self.threads.values() for record in records))
        return path


def split_run(frames=4, dropped=0):
    """
    Frames of 100 ms in two processes, one chain through all of it:
      guest runs 0-20, sends; the stream takes the record at 21 and parses until 30, which queues the frame's item and its job;
      a resolver starts at 31 and ends at 50; the worker waited for that job and runs on at 51 until 60, commits until 61;
      the GPU starts at 62 and ends at 92, the handler runs 93-94; the worker, which waited for the serial, goes on at 95, flips at
      96 and sends; the guest takes that at 98 and its thread runs again at 100.
    """
    guest, host = Process("guest"), Process("gpuhost", dropped=dropped)
    # One frame ahead and one after, so that the flips lie inside.
    for frame in range(frames + 1):
        at, n = 100 * frame, frame + 1
        guest.add("guest", "GuestRun", at, at + 20, a=77, d=guest.text("MainThread"))
        guest.add("guest", "Send", at + 20, at + 20.001, a=n)
        host.add("stream", "Wait", at - 60 if frame else 0, at + 21, sub="StreamNoWork")
        host.add("receiver", "Receive", at + 20.99, at + 21, a=n)
        host.add("receiver", "Signal", at + 21, at + 21, sub="StreamBlocked")
        host.add("stream", "Slice", at + 21, at + 30, a=n)
        host.add("stream", "Queued", at + 29.9, at + 30, a=n, b=n, c=n, d=1)
        host.add("resolver", "Wait", at - 50 if frame else 0, at + 31, a=n, sub="ResolverIdle")
        host.add("resolver", "Job", at + 31, at + 50, a=n, c=BASE + round((at + 30) * MS), sub=2)
        host.add("worker", "Wait", at - 4 if frame else 0, at + 30.5, a=n, sub="WorkerIdle")
        host.add("stream", "Signal", at + 30, at + 30, sub="WorkerIdle")
        host.add("worker", "Work", at + 30.5, at + 96, a=n, b=(n + 1) | ((n + 1) << 32), d=1, sub=2)
        host.add("worker", "Wait", at + 30.6, at + 51, a=n, sub="Job")
        host.add("worker", "Commit", at + 60, at + 61, a=n, b=host.text("flip"), d=host.text("draw"))
        host.add("worker", "Wait", at + 61, at + 95, a=n, b=0, sub="GpuSerial")
        host.add("handlers", "Gpu", at + 62, at + 92, a=n)
        host.add("handlers", "Kernel", at + 61.2, at + 61.5, a=n)
        host.add("handlers", "Handler", at + 93, at + 94, a=n)
        host.add("worker", "WorkerFlip", at + 96, at + 96, a=n)
        host.add("worker", "Send", at + 95.9, at + 96, a=n)
        guest.add("receiver", "Receive", at + 98, at + 98.5, a=n)
        guest.add("receiver", "GuestReady", at + 20, at + 98.5, a=77, b=guest.text("equeue 5"), d=guest.text("MainThread"))
        guest.add("guest", "GuestSubmit", at + 19.9, at + 20, a=n)
    return guest, host


class FrameTraceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = pathlib.Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def trace(self, *processes):
        self.last = frametrace.Trace([frametrace.read_file(process.write(self.folder)) for process in processes])
        return self.last

    def last_flip(self):
        flips = frametrace.flips_of(self.last)
        return flips[-1].track, flips[-1].end, flips[-2].end

    def test_the_path_goes_once_around_both_processes(self):
        trace = self.trace(*split_run())
        result = frametrace.analyse(trace)
        self.assertEqual(4, len(result["frames"]))
        self.assertAlmostEqual(100, result["mean_ms"], places=6)
        mean = result["mean_classes"]
        # Each moment of a frame is in one class.
        self.assertAlmostEqual(100, sum(mean.values()), places=6)
        self.assertAlmostEqual(19.9, mean["guest CPU: MainThread"], delta=0.01)
        self.assertAlmostEqual(0.1, mean["guest CPU: in a submission"], delta=0.01)
        self.assertAlmostEqual(9, mean["command stream"], delta=0.01)
        self.assertAlmostEqual(19, mean["resolver"], delta=0.01)
        self.assertAlmostEqual(10 - 0.1, mean["worker draw"], delta=0.11)
        self.assertAlmostEqual(1, mean["worker commit"], delta=0.01)
        self.assertAlmostEqual(30, mean["GPU"], delta=0.01)
        self.assertNotIn("wait, cause unknown", mean)
        # What the path never touches is not on it: the worker's own wait for the resolver, the resolver's idle time.
        self.assertAlmostEqual(30, result["totals"]["GPU"], delta=0.01)
        longest = result["longest"][0]
        self.assertEqual("GPU", longest["class"])
        self.assertAlmostEqual(30, longest["ms"], places=3)
        self.assertRegex(longest["what"], r"^serial \d \(last draw\)$")

    def test_the_waits_of_the_guest_that_makes_the_frame_are_named(self):
        guest, host = split_run()
        guest.add("receiver", "GuestReady", 0, 300, a=78, b=guest.text("another"), d=guest.text("a thread that submits nothing"))
        result = frametrace.analyse(self.trace(guest, host))
        wait = result["guest_waits"][0]
        self.assertEqual(1, len(result["guest_waits"]))
        self.assertEqual(("MainThread", "equeue 5", "receiver"), (wait["thread"], wait["wait"], wait["woken_by"]))
        self.assertAlmostEqual(78.5, wait["ms"], delta=1)
        self.assertIn("until MainThread, which waited for equeue 5",
                      {step.what for step in frametrace.walk(self.last, *self.last_flip())})

    def test_time_no_record_tells_of_is_not_passed_off_as_known(self):
        host = Process("gpuhost")
        for flip in range(3):
            host.add("worker", "Work", 100 * flip, 100 * flip + 60, a=flip, d=1, sub=1)
            host.add("worker", "WorkerFlip", 100 * flip + 60, 100 * flip + 60, a=flip + 1)
        result = frametrace.analyse(self.trace(host))
        self.assertAlmostEqual(40, result["gaps"]["worker other"], places=6)
        text = io.StringIO()
        frametrace.report(self.last, result, text)
        self.assertIn("40.00 ms of it have no known cause", text.getvalue())
        self.assertIn("40.00 between records of worker other", text.getvalue())

    def test_a_replay_gives_the_measured_time_and_a_chain_has_no_slack(self):
        result = frametrace.analyse(self.trace(*split_run()))
        self.assertAlmostEqual(100, result["replay_ms"], delta=0.5)
        self.assertEqual(0, result["unmatched"])
        expected = {"GPU x0.7": 9, "resolver x0.5": 9.5, "guest CPU x0.5": 10, "command stream x0.5": 4.5}
        for name, gain in expected.items():
            self.assertAlmostEqual(result["replay_ms"] - gain, result["what_if"][name], delta=0.2, msg=name)
        for group, total in (("GPU", 30), ("resolver", 19), ("guest CPU", 20)):
            entry = result["slack"][group]
            self.assertAlmostEqual(1, entry["slope"], delta=0.05, msg=group)
            self.assertAlmostEqual(total, entry["shrink_ms"], delta=0.1, msg=group)

    def parallel(self):
        """A worker of 80 ms and a GPU of 100 ms a frame that run beside each other: the GPU has 20 ms until the worker takes over."""
        host = Process("gpuhost")
        for frame in range(6):
            at, n = 100 * frame, frame + 1
            host.add("worker", "Work", at, at + 80, a=n, d=1, sub=1)
            host.add("worker", "Commit", at + 80, at + 81, a=n)
            host.add("handlers", "Gpu", at + 99.7, at + 199.7, a=n)
            host.add("handlers", "Handler", at + 199.8, at + 199.85, a=n)
            # Waits for the buffer before, whose end lets the next frame begin.
            if n > 1:
                host.add("worker", "Wait", at + 81, at + 99.9, a=n - 1, sub="GpuSerial")
            host.add("worker", "WorkerFlip", at + 99.95, at + 99.95, a=n)
        return host

    def test_slack_ends_where_another_path_takes_over(self):
        result = frametrace.analyse(self.trace(self.parallel()))
        self.assertAlmostEqual(100, result["replay_ms"], delta=1)
        self.assertGreater(result["mean_classes"]["GPU"], 95)
        # The worker is not on the path: half of its work changes nothing.
        self.assertAlmostEqual(result["replay_ms"], result["what_if"]["worker x0.5"], delta=1)
        # 30 % less GPU can give 18 ms at the most: the worker's own 81 ms stay.
        self.assertAlmostEqual(82, result["what_if"]["GPU x0.7"], delta=2)
        self.assertAlmostEqual(0, result["slack"]["worker"]["slope"], delta=0.05)
        self.assertLess(result["slack"]["GPU"]["shrink_ms"], 31)

    def test_a_guest_that_polls_in_its_sleep_gives_a_range(self):
        """The guest makes a frame in 10 ms, then sleeps 1 ms at a time until the GPU is done with it, which no record tells."""
        guest, host = Process("guest"), Process("gpuhost")
        for frame in range(6):
            at, n = 100 * frame, frame + 1
            guest.add("guest", "GuestRun", at, at + 100, a=77, d=guest.text("MainThread"))
            for nap in range(90):
                guest.add("guest", "Wait", at + 10 + nap, at + 10.9 + nap, a=900, sub="GuestSleep")
            guest.add("guest", "GuestFlip", at + 99.95, at + 99.95, a=n)
            host.add("worker", "Commit", at + 10, at + 11, a=n)
            host.add("handlers", "Gpu", at + 12, at + 92, a=n)
        result = frametrace.analyse(self.trace(guest, host))
        self.assertAlmostEqual(81, result["mean_classes"]["guest sleep"], delta=0.5)
        self.assertAlmostEqual(19, result["mean_classes"]["guest CPU: MainThread"], delta=0.5)
        self.assertAlmostEqual(100, result["replay_ms"], delta=0.5)
        # Half the guest's own work: with its sleeps as they were 90.5 ms, without them no less than what the GPU needs.
        self.assertAlmostEqual(90.5, result["what_if"]["guest CPU x0.5"], delta=0.5)
        self.assertAlmostEqual(80, result["what_if_awake"]["guest CPU x0.5"], delta=0.5)
        self.assertAlmostEqual(56, result["what_if_awake"]["GPU x0.7"], delta=0.5)
        text = io.StringIO()
        frametrace.report(self.last, result, text)
        self.assertRegex(text.getvalue(), r"guest CPU x0\.5 +90\.\d ms \(-9\.\d\) \.\. +80\.\d ms")

    def test_a_served_call_nobody_noted_moves_with_the_guest(self):
        """A page fault: its call leaves no record, and the thread that serves it has nothing else to do."""
        guest, host = split_run()
        for frame in range(6):
            host.add("sync calls", "Serve", 100 * frame + 12, 100 * frame + 13, a=5)
        result = frametrace.analyse(self.trace(guest, host))
        self.assertAlmostEqual(100, result["replay_ms"], delta=0.5)
        replay = frametrace.Replay(self.last, 0, max(leaf.end for leaves in self.last.tracks.values() for leaf in leaves))
        serves = [node for node in replay.nodes if node[5].rec.kind == "Serve"]
        self.assertTrue(all(links and fixed == 0 for _, _, _, links, fixed, _ in serves[1:-1]), serves)

    def test_two_threads_that_released_each_other_at_once_do_not_hang_it(self):
        host = Process("gpuhost")
        host.add("worker", "WorkerFlip", 10, 10, a=1)
        host.add("worker", "Work", 0, 10, a=1, d=1, sub=3)
        host.add("worker", "Wait", 10, 50, a=9, sub="WorkerIdle")
        host.add("other", "Signal", 50, 50, sub="WorkerIdle")
        host.add("other", "Wait", 5, 50, a=9, sub="WorkerIdle")
        host.add("worker", "Signal", 50, 50, sub="WorkerIdle")
        host.add("worker", "WorkerFlip", 50, 50, a=2)
        result = frametrace.analyse(self.trace(host))
        self.assertAlmostEqual(40, sum(result["mean_classes"].values()), places=6)

    def test_an_effect_before_its_cause_is_reported(self):
        guest, host = split_run()
        # The guest's clock 3 ms ahead: its records are taken before they were sent.
        late = Process("guest")
        late.threads = {name: [struct.pack("<qq", *(value + 3 * MS for value in struct.unpack("<qq", record[:16]))) + record[16:]
                               for record in records] for name, records in guest.threads.items()}
        late.strings = guest.strings
        lines, bad = frametrace.clock_check(self.trace(late, host))
        self.assertTrue(bad)
        lines, bad = frametrace.clock_check(self.trace(guest, host))
        self.assertFalse(bad)
        self.assertIn("guest: Stopwatch - mach_absolute_time 100 ns", lines)

    def test_the_command_line_reads_the_last_capture_of_a_run_and_says_what_was_dropped(self):
        for capture, frames in ((1, 2), (2, 4)):
            for process in split_run(frames, dropped=capture - 1):
                process.write(self.folder, capture)
        last = subprocess.run(["python3", str(SCRIPT), str(self.folder), "--json", str(self.folder / "out.json")], capture_output=True, text=True)
        self.assertEqual(0, last.returncode, last.stderr)
        self.assertIn("4 frames, mean 100.0 ms", last.stdout)
        self.assertIn("1 dropped - THE TRACE IS CUT SHORT", last.stdout)
        self.assertIn("Replay with nothing changed: 100.0 ms", last.stdout)
        self.assertEqual(4, len(json.loads((self.folder / "out.json").read_text())["frames"]))
        first = subprocess.run(["python3", str(SCRIPT), str(self.folder), "--capture", "1", "--no-what-if"], capture_output=True, text=True)
        self.assertIn("2 frames, mean 100.0 ms", first.stdout)
        self.assertNotIn("Replay", first.stdout)

    def test_a_run_directory_names_its_files_in_the_log(self):
        elsewhere = self.folder / "data root" / "frame-trace"
        elsewhere.mkdir(parents=True)
        run = self.folder / "run"
        run.mkdir()
        paths = [process.write(elsewhere) for process in split_run()]
        (run / "game.log").write_text("other line\n" + "".join(
            f"[GPUHOST] [FRAME-TRACE] wrote proc=x capture=1 records=3 dropped=0 ms=400 path={path}\n" for path in paths))
        self.assertEqual(sorted(map(str, paths)), sorted(frametrace.find_files(str(run))))

    def test_bad_input_is_refused_with_its_reason(self):
        def refused(place):
            result = subprocess.run(["python3", str(SCRIPT), str(place)], capture_output=True, text=True)
            self.assertEqual(1, result.returncode)
            self.assertNotIn("Traceback", result.stderr)
            return result.stderr

        self.assertIn("no frame trace found", refused(self.folder))
        path = split_run()[1].write(self.folder)
        whole = path.read_bytes()
        path.write_bytes(whole[:-10])
        self.assertIn("its header tells of", refused(path))
        path.write_bytes(b"SEFRTRC9" + whole[8:])
        self.assertIn("not a frame trace", refused(path))
        self.assertIn("flips inside both", refused(Process("guest").write(self.folder)))


if __name__ == "__main__":
    unittest.main()
