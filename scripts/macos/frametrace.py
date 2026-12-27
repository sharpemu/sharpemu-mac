#!/usr/bin/env python3
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
"""Reads a frame trace (SHARPEMU_FRAME_TRACE, docs/macos/configuration.md) and prints each frame's critical path.

  frametrace.py <run dir | file.bin> [--capture N] [--frames N] [--top N] [--no-what-if] [--json out.json]

From each flip it walks back along "what ended last and let this start": through the thread's own work, and at a wait over to
whatever ended it, in either process or on the GPU. Every moment between two flips lands on the path once, so the classes of a
frame add up to its frame time. Then it replays the recorded work with its dependencies and one class made faster. A replay
with nothing changed must give the measured frame time; the difference is printed.

A run dir holds the files itself, or its game.log names them ("[FRAME-TRACE] wrote ... path=").
"""

import argparse
import bisect
import collections
import glob
import json
import os
import re
import struct
import sys

MAGIC = b"SEFRTRC1"
RECORD = struct.Struct("<qqQQQBBHI")
Rec = collections.namedtuple("Rec", "start end a b c kind sub flags d track")

# Records that are stretches of a thread's time; the others are looked up by id.
ON_THREAD = {"GuestRun", "GuestSubmit", "Send", "Receive", "Call", "Serve", "Slice", "Job", "Work", "Commit", "Handler",
             "Completion", "Wait"}
# What may begin only once something outside the thread happened: the time before it is no work of the thread.
STARTED_BY_OTHERS = {"Handler", "Completion", "Receive", "Serve", "GuestRun"}
WORK_SUBS = {1: "worker dispatch", 2: "worker draw", 3: "worker other"}
EPS = 5_000  # ns: closer than this is the same moment


class TraceError(Exception):
    pass


def read_file(path):
    with open(path, "rb") as handle:
        data = handle.read()
    if data[:8] != MAGIC:
        raise TraceError(f"{path}: not a frame trace")
    size = struct.unpack_from("<i", data, 8)[0]
    header = json.loads(data[12:12 + size])
    if header["record_bytes"] != RECORD.size:
        raise TraceError(f"{path}: records of {header['record_bytes']} bytes, this script reads {RECORD.size}")
    if header["frequency"] != 1_000_000_000:
        raise TraceError(f"{path}: a clock of {header['frequency']} Hz, this script reads nanoseconds")
    offset = 12 + size
    need = offset + sum(thread["records"] for thread in header["threads"]) * RECORD.size
    if len(data) != need:
        raise TraceError(f"{path}: {len(data)} bytes, its header tells of {need}")
    kinds, waits = header["kinds"], header["waits"]
    threads = []
    for thread in header["threads"]:
        records = []
        track = (header["process"], thread["id"])
        for start, end, a, b, c, kind, sub, flags, d in RECORD.iter_unpack(
                data[offset:offset + thread["records"] * RECORD.size]):
            name = kinds[kind]
            records.append(Rec(start, end, a, b, c, name, waits[sub] if name in ("Wait", "Signal") else sub, flags, d, track))
        offset += thread["records"] * RECORD.size
        threads.append((track, thread["name"], records))
    return header, threads


def find_files(place, capture=None):
    """The files of one capture: the last one of the run, or number `capture`."""
    if os.path.isfile(place):
        return [place]
    paths = glob.glob(os.path.join(glob.escape(place), "**", "frametrace-*.bin"), recursive=True)
    if not paths:
        for log in ("game.log", "log.txt"):
            log = os.path.join(place, log)
            if os.path.exists(log):
                with open(log, errors="replace") as lines:
                    paths += re.findall(r"\[FRAME-TRACE\] wrote .* path=(.*)", "".join(l for l in lines if "[FRAME-TRACE]" in l))
    captures = collections.defaultdict(dict)
    for path in paths:
        match = re.fullmatch(r"frametrace-(\d+)-(\d+)-(\w+)\.bin", os.path.basename(path.strip()))
        if match and os.path.exists(path.strip()):
            captures[(int(match[1]), int(match[2]))][match[3]] = path.strip()
    if capture is not None:
        captures = {key: value for key, value in captures.items() if key[1] == capture}
    if not captures:
        raise TraceError(f"{place}: no frame trace found (nor named in its game.log)")
    return list(captures[max(captures)].values())


class Leaf:
    """A piece of one track's time with one owner. Leaves of a track do not overlap."""

    __slots__ = ("start", "end", "rec", "cls", "track", "first", "order")

    def __init__(self, start, end, rec, cls, track, first):
        self.start, self.end, self.rec, self.cls, self.track, self.first = start, end, rec, cls, track, first
        self.order = -1


class Trace:
    """Both processes' records as tracks of leaves, with the lookups by id."""

    def __init__(self, files):
        self.headers, self.names, self.tracks, self.starts, self.strings = [], {}, {}, {}, {}
        by_kind = collections.defaultdict(list)
        per_thread = {}
        for header, threads in files:
            self.headers.append(header)
            self.strings[header["process"]] = [""] + header["strings"]
            for track, name, records in threads:
                self.names[track] = name
                per_thread[track] = records
                for rec in records:
                    by_kind[rec.kind].append(rec)
        for records in by_kind.values():
            records.sort(key=lambda rec: rec.end)
        self.by_kind = by_kind
        self.dropped = sum(header["dropped"] for header in self.headers)
        self.jobs = {rec.a: rec for rec in by_kind["Job"]}
        self.gpu = {rec.a: rec for rec in by_kind["Gpu"]}
        self.kernel = {rec.a: rec for rec in by_kind["Kernel"]}
        self.commits = {rec.a: rec for rec in by_kind["Commit"]}
        self.handlers = {rec.a: rec for rec in by_kind["Handler"]}
        self.sends = {(rec.track[0], rec.a): rec for rec in by_kind["Send"]}
        self.queued = sorted(by_kind["Queued"], key=lambda rec: rec.a)
        self.queued_first = [rec.a for rec in self.queued]
        self.work = sorted(by_kind["Work"], key=lambda rec: rec.a)
        self.work_first = [rec.a for rec in self.work]
        self.work_gates = [rec.c for rec in self.work]
        self.signals = collections.defaultdict(list)
        for rec in by_kind["Signal"]:
            self.signals[(rec.track[0], rec.sub)].append(rec)
        self.signal_ends = {key: [rec.end for rec in value] for key, value in self.signals.items()}
        self.calls = collections.defaultdict(list)
        for rec in sorted(by_kind["Call"], key=lambda rec: rec.start):
            self.calls[(rec.track[0], rec.a)].append(rec)
        self.readies = collections.defaultdict(list)
        for rec in by_kind["GuestReady"]:
            self.readies[rec.a].append(rec)
        self.job_ends = [rec.end for rec in by_kind["Job"]]
        self.completions = by_kind["Completion"]
        self.completion_ends = [rec.end for rec in self.completions]
        self.worker = self.work[0].track if self.work else None
        self.stream = by_kind["Slice"][0].track if by_kind["Slice"] else self.queued[0].track if self.queued else None
        self.resolvers = {rec.track for rec in by_kind["Job"] if rec.track != self.worker}
        self.guests = {rec.track for kind in ("GuestRun", "GuestSubmit", "GuestFlip") for rec in by_kind[kind]}
        for track, records in per_thread.items():
            self.tracks[track] = self._leaves(track, [rec for rec in records if rec.kind in ON_THREAD])
        self.tracks["GPU"] = self._gpu_leaves()
        self.names["GPU"] = "GPU"
        for track, leaves in self.tracks.items():
            self.starts[track] = [leaf.start for leaf in leaves]

    def _leaves(self, track, records):
        """The innermost record owns each moment: a wait inside a stretch of work is taken out of it."""
        records.sort(key=lambda rec: (rec.start, -rec.end))
        leaves, stack = [], []

        def emit(rec, start, end):
            if end > start:
                leaves.append(Leaf(start, end, rec, self.classify(rec, track), track, start == rec.start))

        at = 0
        for rec in records:
            while stack and stack[-1].end <= rec.start:
                done = stack.pop()
                emit(done, max(at, done.start), done.end)
                at = max(at, done.end)
            if stack:
                emit(stack[-1], max(at, stack[-1].start), rec.start)
            at = max(at, rec.start)
            stack.append(rec)
        while stack:
            done = stack.pop()
            emit(done, max(at, done.start), done.end)
            at = max(at, done.end)
        return leaves

    def _gpu_leaves(self):
        """The GPU as one server: buffers that overlap count from where the earlier ones ended."""
        leaves, busy = [], 0
        for rec in sorted(self.gpu.values(), key=lambda rec: (rec.end, rec.a)):
            start = max(rec.start, busy)
            if rec.end > start:
                leaves.append(Leaf(start, rec.end, rec, "GPU", "GPU", True))
                busy = rec.end
        return leaves

    def thread_class(self, track):
        if track == self.worker:
            return "worker other"
        if track == self.stream:
            return "command stream"
        if track in self.resolvers:
            return "resolver"
        if track in self.guests:
            return "guest CPU"
        return "other threads"

    def classify(self, rec, track):
        kind = rec.kind
        if kind == "Wait":
            return {"ResolveLock": "lock", "ShardLock": "lock", "Pipeline": "pipeline compile",
                    "CompareCrew": "worker other", "GuestSleep": "guest sleep"}.get(rec.sub, "wait")
        if kind == "Work":
            return WORK_SUBS.get(rec.sub, "worker other")
        return {"Commit": "worker commit", "Job": "resolver", "Slice": "command stream", "GuestRun": "guest CPU",
                "GuestSubmit": "guest CPU", "Handler": "completion", "Completion": "completion", "Send": "transport",
                "Receive": "transport", "Serve": "transport", "Call": "transport"}.get(kind) or self.thread_class(track)

    def leaf_before(self, track, time):
        """The leaf that holds the moment just before `time`, or the last one that ended before it; its index, or -1."""
        return bisect.bisect_left(self.starts.get(track, ()), time) - 1

    # ---- what let a wait or a start go on: (track, time), or None ----

    def last_signal(self, process, reason, before, after, not_on=None):
        key = (process, reason)
        ends = self.signal_ends.get(key)
        if not ends:
            return None
        index = bisect.bisect_right(ends, before) - 1
        while index >= 0 and ends[index] >= after:
            rec = self.signals[key][index]
            if rec.track != not_on:
                return rec.track, rec.end
            index -= 1
        return None

    def ran(self, position):
        """When the worker had run the item at `position`."""
        index = bisect.bisect_right(self.work_first, position) - 1
        if index < 0:
            return None
        rec = self.work[index]
        if position >= rec.a + rec.d:
            return None
        return rec.track, rec.start + (rec.end - rec.start) * (position - rec.a + 1) // rec.d

    def was_queued(self, position):
        index = bisect.bisect_right(self.queued_first, position) - 1
        if index < 0 or position > self.queued[index].b:
            return None
        rec = self.queued[index]
        return rec.track, rec.start + (rec.end - rec.start) * (position - rec.a) // max(rec.d - 1, 1)

    def gate_open(self, gate):
        index = bisect.bisect_left(self.work_gates, gate)
        return (self.work[index].track, self.work[index].end) if index < len(self.work) else None

    def jobs_done(self, count, by):
        """The job among the first `count` that ended last, not after `by`."""
        index = bisect.bisect_right(self.job_ends, by) - 1
        for rec in reversed(self.by_kind["Job"][max(index - 256, 0):index + 1]):
            if rec.a < count:
                return rec.track, rec.end
        return None

    def serial_done(self, serial, by):
        rec = self.gpu.get(serial)
        return ("GPU", min(rec.end, by)) if rec else None

    def released(self, leaf):
        """What ended the wait of `leaf`: (track, time) or None when the trace does not tell."""
        rec, by = leaf.rec, leaf.end
        process = rec.track[0]
        if rec.sub == "Job":
            job = self.jobs.get(rec.a)
            return (job.track, min(job.end, by)) if job else None
        if rec.sub in ("JobsBefore", "ResolverPause"):
            return self.jobs_done(rec.a if rec.sub == "JobsBefore" else 1 << 63, by)
        if rec.sub == "GpuSerial":
            done = self.serial_done(rec.a, by)
            # The wait also sits out the completion work of the serial.
            index = bisect.bisect_right(self.completion_ends, by) - 1
            if index >= 0 and done and self.completion_ends[index] > max(done[1], rec.start + rec.b + EPS):
                return self.completions[index].track, self.completion_ends[index]
            return done
        if rec.sub == "WorkerIdle":
            return self.last_signal(process, "WorkerIdle", by, rec.start) or self.was_queued(rec.a)
        if rec.sub in ("StreamNoWork", "StreamBlocked", "SubmitDone"):
            return self.last_signal(process, "StreamBlocked", by, rec.start, rec.track)
        if rec.sub == "EventQueue":
            return self.last_signal(process, "EventQueue", by, rec.start, rec.track)
        if rec.sub in ("StreamSpace", "StreamPosition"):
            ran = self.ran(rec.a)
            return (ran[0], min(ran[1], by)) if ran else None
        if rec.sub == "ResolverGate":
            opened = self.gate_open(rec.a)
            return (opened[0], min(opened[1], by)) if opened else None
        if rec.sub == "ResolverIdle":
            job = self.jobs.get(rec.a)
            return (self.stream, min(job.c, by)) if job and job.c and self.stream else None
        return None

    def begun_by(self, leaf):
        """What let the record at the start of `leaf` begin: (track, time) or None."""
        rec = leaf.rec
        if leaf.track == "GPU":
            commit = self.commits.get(rec.a)
            return (commit.track, min(commit.end, leaf.start)) if commit else None
        if not leaf.first:
            return None
        if rec.kind == "Handler":
            return self.serial_done(rec.a, rec.start)
        if rec.kind == "Completion":
            return self.serial_done(rec.a, rec.start)
        if rec.kind == "Receive":
            for process in self.strings:
                send = self.sends.get((process, rec.a))
                if send and (process != rec.track[0]):
                    return send.track, min(send.end, rec.start)
            return None
        if rec.kind == "Serve":
            for (process, opcode), calls in self.calls.items():
                if opcode == rec.a and process != rec.track[0]:
                    for call in calls:
                        if call.start <= rec.start and call.end >= rec.end:
                            return call.track, call.start
            return None
        if rec.kind == "GuestRun":
            ready = self.woken(rec)
            return (ready.track, ready.end) if ready else None
        return None

    def guest_running(self, time):
        """The leaf of a guest thread that holds `time` and began last, or None."""
        found = None
        for track in self.guests:
            index = self.leaf_before(track, time + 1)
            leaf = self.tracks[track][index] if index >= 0 else None
            if leaf and leaf.end >= time and leaf.cls == "guest CPU" and (found is None or leaf.start > found.start):
                found = leaf
        return found

    def woken(self, rec):
        """The GuestReady that let the guest thread of a GuestRun go on, or None."""
        readies = self.readies.get(rec.a, ())
        index = bisect.bisect_right([ready.end for ready in readies], rec.start) - 1
        return readies[index] if index >= 0 else None

    def guest_waits(self, low, high):
        """What the guest threads that submit or flip were blocked for: {(thread, wait, woken by): [ns, times]}."""
        making = set()
        runs = collections.defaultdict(list)
        for rec in self.by_kind["GuestRun"]:
            runs[rec.track].append(rec)
        for kind in ("GuestSubmit", "GuestFlip"):
            for rec in self.by_kind[kind]:
                making.update(run.a for run in runs[rec.track] if run.start <= rec.start <= run.end)
        waits = collections.defaultdict(lambda: [0, 0])
        for thread in making:
            for rec in self.readies.get(thread, ()):
                if rec.end > low and rec.start < high:
                    process = rec.track[0]
                    entry = waits[(self.text(process, rec.d) or hex(thread), self.text(process, rec.b) or "?", self.names.get(rec.track, ""))]
                    entry[0] += min(rec.end, high) - max(rec.start, low)
                    entry[1] += 1
        return waits

    def text(self, process, number):
        strings = self.strings.get(process, [])
        return strings[number] if 0 < number < len(strings) else ""

    def describe(self, leaf):
        """What a leaf was, with its ids."""
        rec = leaf.rec
        kind, process = rec.kind, rec.track[0]
        if kind == "Gpu":
            commit = self.commits.get(rec.a)
            return f"serial {rec.a}" + (f" (last {self.text(commit.track[0], commit.d)})" if commit else "")
        if kind == "Work":
            return f"items {rec.a}-{rec.a + rec.d - 1}" + (f" jobs {(rec.b & 0xFFFFFFFF) - 1}-{(rec.b >> 32) - 1}" if rec.b else "")
        if kind == "Commit":
            return f"commit of serial {rec.a} ({self.text(process, rec.b)})"
        if kind == "Job":
            return f"job {rec.a}"
        if kind == "Slice":
            return f"submission {rec.a} queue {rec.c}"
        if kind == "GuestRun":
            return f"{self.text(process, rec.d) or hex(rec.a)}"
        if kind == "GuestSubmit":
            return f"submission {rec.a} queue {rec.c}"
        if kind == "Wait":
            return f"{rec.sub} {rec.a}" + (f" read 0x{rec.c:X}" if rec.sub == "GpuSerial" and rec.c else "")
        return f"{kind} {rec.a}"


Step = collections.namedtuple("Step", "start end cls track what")


def walk(trace, track, time, floor):
    """The critical path that ends at (track, time), latest first, back to `floor`."""
    path = []

    def add(start, end, cls, where, what):
        start = max(start, floor)
        if end > start:
            path.append(Step(start, end, cls, where, what))

    crossed = set()
    while time > floor:
        index = trace.leaf_before(track, time)
        leaves = trace.tracks.get(track, ())
        leaf = leaves[index] if index >= 0 else None
        if leaf is None or leaf.end < time:
            # Between two leaves: the thread did something no record tells of.
            previous = leaf.end if leaf else floor
            add(previous, time, trace.thread_class(track), track, "between records")
            time = previous
            continue
        if leaf.cls == "wait":
            release = trace.released(leaf)
            # Two threads that let each other go on at the same moment: across once, or this would not end.
            if release and release[1] > leaf.start and release[1] <= time and release[0] != track and (track, release) not in crossed:
                crossed.add((track, release))
                add_latency(trace, add, leaf, release, time)
                track, time = release
            else:
                add(leaf.start, time, "wake-up" if release else "wait, cause unknown", track, trace.describe(leaf))
                time = leaf.start
            continue
        add(leaf.start, time, leaf.cls, track, trace.describe(leaf))
        time = leaf.start
        begun = trace.begun_by(leaf)
        before = leaves[index - 1].end if index > 0 else 0
        if begun and begun[1] > before + (0 if leaf.track == "GPU" else EPS) and begun[1] <= time:
            cls = ("GPU start" if track == "GPU" else "completion" if leaf.rec.kind in ("Handler", "Completion") else "wake-up")
            woken = trace.woken(leaf.rec) if leaf.rec.kind == "GuestRun" else None
            add(begun[1], time, cls, track, "until " + trace.describe(leaf)
                + (f", which waited for {trace.text(woken.track[0], woken.b) or '?'}" if woken else ""))
            track, time = begun
        elif track == "GPU" and time > before:
            add(before, time, "GPU start", track, "until " + trace.describe(leaf))
            time = before
    return path


def add_latency(trace, add, leaf, release, time):
    """From the end of what was waited for until the thread ran again."""
    track, at = release
    handler = trace.handlers.get(leaf.rec.a) if track == "GPU" else None
    if handler and at < handler.start < time:
        add(handler.start, time, "wake-up", leaf.track, "after " + trace.describe(leaf))
        add(at, handler.start, "completion", leaf.track, f"serial {leaf.rec.a} until its handler")
    else:
        add(at, time, "wake-up", leaf.track, "after " + trace.describe(leaf))


def flips_of(trace, limit=None):
    """The flips both processes' captures cover."""
    flips = trace.by_kind["WorkerFlip"] or trace.by_kind["GuestFlip"]
    low = max(header["start"] for header in trace.headers)
    high = min(header["end"] for header in trace.headers)
    flips = [rec for rec in flips if low <= rec.end <= high]
    return flips[:limit + 1] if limit else flips


# ---- the replay ----


class Replay:
    """The recorded work as a graph: each leaf starts after the one before it on its track and after what it waited for."""

    def __init__(self, trace, low, high):
        self.trace = trace
        nodes = []
        for leaves in trace.tracks.values():
            previous = None
            for leaf in leaves:
                if leaf.end <= low or leaf.start >= high:
                    continue
                nodes.append((leaf.end if leaf.cls == "wait" else leaf.start, 0 if leaf.cls == "wait" else 1, leaf, previous))
                previous = leaf
        # A dependency points at a moment that is over when the node is due, so this order has it computed.
        nodes.sort(key=lambda node: node[:2])
        for order, (_, _, leaf, _) in enumerate(nodes):
            leaf.order = order
        self.low = low
        self.nodes = []
        self.unmatched = 0
        for order, (_, _, leaf, previous) in enumerate(nodes):
            deps, fixed = self._dependencies(leaf, previous)
            links = []
            for (track, at), lag, cls in deps:
                link = self._at(track, at, order)
                if link:
                    links.append((*link, lag, cls))
                else:
                    self.unmatched += 1
                    fixed = max(fixed, lag)
            if not links and previous is None:
                links = []
            self.nodes.append((leaf.end - leaf.start, leaf.cls, previous.order if previous else -1, links, fixed, leaf))

    def _at(self, track, at, order):
        """(node, share of it done) for a moment on a track, or None when no earlier node holds it."""
        index = self.trace.leaf_before(track, at)
        if index < 0:
            return None
        leaf = self.trace.tracks[track][index]
        if leaf.order < 0 or leaf.order >= order:
            return None
        length = leaf.end - leaf.start
        # Past its end: a moment between two leaves, kept at its distance.
        return leaf.order, min((at - leaf.start) / length, 1.0), max(at - leaf.end, 0)

    def _dependencies(self, leaf, previous):
        """([((track, time), lag, class of the lag)], time after the previous leaf that nothing explains)."""
        trace, rec = self.trace, leaf.rec
        gap = leaf.start - previous.end if previous else 0
        if leaf.cls == "wait":
            release = trace.released(leaf)
            if release and release[0] != leaf.track and release[1] > leaf.start:
                return [(release, leaf.end - release[1], "wake-up")], gap
            return [], gap + leaf.end - leaf.start
        begun = trace.begun_by(leaf)
        if begun and (leaf.track == "GPU" or rec.kind in STARTED_BY_OTHERS):
            own = previous is not None and previous.end >= begun[1]
            # What followed its own previous record at once was not held up by the other side.
            lag = leaf.start - max(begun[1], previous.end if own else begun[1])
            return [(begun, lag, "GPU start" if leaf.track == "GPU" else "wake-up")], lag if own else 0
        if leaf.first and rec.kind == "Serve":
            # A page fault: its handler can keep no record of the call. Some guest thread that ran then made it, so it moves with
            # what they do; held at its distance from the call this thread served before, it would keep every frame as long as it is.
            caller = trace.guest_running(leaf.start)
            if caller:
                return [((caller.track, leaf.start), 0, "none")], 0
        deps = []
        if leaf.first and rec.kind == "Work":
            deps.append(trace.was_queued(rec.a + rec.d - 1))
            job = trace.jobs.get((rec.b >> 32) - 1) if rec.b else None
            deps.append((job.track, job.end) if job else None)
        elif leaf.first and rec.kind == "Job":
            deps.append((trace.stream, rec.c) if rec.c and trace.stream else None)
            deps.append(trace.gate_open(rec.b) if rec.b else None)
        return [(dep, 0, "none") for dep in deps if dep and dep[1] <= leaf.start and dep[0] != leaf.track], gap

    def run(self, factors=None):
        """The new end of every node, with the times of the classes in `factors` scaled."""
        factors = factors or {}
        starts, ends = [0.0] * len(self.nodes), [0.0] * len(self.nodes)
        for order, (length, cls, previous, links, fixed, leaf) in enumerate(self.nodes):
            if previous >= 0:
                start = ends[previous] + fixed
            else:
                start = leaf.start if not links and cls != "wait" else 0
            for node, share, past, lag, lag_cls in links:
                start = max(start, starts[node] + (ends[node] - starts[node]) * share + past + lag * factors.get(lag_cls, 1.0))
            if cls == "wait":
                if previous < 0 and not links:
                    start = leaf.end
                starts[order], ends[order] = (ends[previous] if previous >= 0 else min(leaf.start, start)), start
            else:
                starts[order], ends[order] = start, start + length * factors.get(cls, 1.0)
        self.starts, self.ends = starts, ends
        return ends

    def time_of(self, track, at):
        link = self._at(track, at, len(self.nodes))
        if not link:
            return float(at)
        node, share, past = link
        return self.starts[node] + (self.ends[node] - self.starts[node]) * share + past

    def frame_ms(self, flips, factors=None, sleeps=1.0):
        """`sleeps`: how much of the guest's sleeps to keep. What they poll for is not known: 1 is too slow, 0 too fast."""
        self.run({**(factors or {}), "guest sleep": sleeps})
        first, last = flips[0], flips[-1]
        return (self.time_of(last.track, last.end) - self.time_of(first.track, first.end)) / 1e6 / (len(flips) - 1)


GROUPS = {
    "worker": ("worker dispatch", "worker draw", "worker other", "worker commit"),
    "resolver": ("resolver", "lock"),
    "GPU": ("GPU",),
    "guest CPU": ("guest CPU",),
    "command stream": ("command stream",),
    "wake-up": ("wake-up",),
}
WHAT_IFS = [("worker x0.5", {"worker": 0.5}), ("resolver x0.5", {"resolver": 0.5}), ("GPU x0.7", {"GPU": 0.7}),
            ("wake-up latency 0", {"wake-up": 0.0}), ("guest CPU x0.5", {"guest CPU": 0.5}),
            ("command stream x0.5", {"command stream": 0.5}), ("worker x0.5 and GPU x0.7", {"worker": 0.5, "GPU": 0.7})]


def factors_of(groups):
    return {cls: factor for group, factor in groups.items() for cls in GROUPS[group]}


def slack(replay, flips, group, total_ms, base_ms):
    """(ms the class can shrink until a further ms gains less than half of the first, frame ms there), and the first slope."""
    if total_ms < 0.05:
        return None
    steps, best = [1.0, 0.95, 0.85, 0.7, 0.5, 0.3, 0.1, 0.0], []
    for factor in steps:
        best.append(base_ms if factor == 1.0 else replay.frame_ms(flips, factors_of({group: factor})))
    slopes = [(best[i] - best[i + 1]) / (total_ms * (steps[i] - steps[i + 1])) for i in range(len(steps) - 1)]
    if slopes[0] < 0.05:
        return 0.0, base_ms, slopes[0]
    for i, value in enumerate(slopes):
        if value < slopes[0] / 2:
            return total_ms * (1 - steps[i]), best[i], slopes[0]
    return total_ms, best[-1], slopes[0]


def class_totals(trace, low, high):
    """All the time each class took, on the path or not (parallel threads add up)."""
    totals = collections.Counter()
    for leaves in trace.tracks.values():
        for leaf in leaves:
            if leaf.cls != "wait" and leaf.end > low and leaf.start < high:
                totals[leaf.cls] += min(leaf.end, high) - max(leaf.start, low)
    return totals


def clock_check(trace):
    """How far the clocks can be apart: a record is taken after it was sent, a buffer runs between its commit and its handler."""
    lines = []
    for header in trace.headers:
        lines.append(f"{header['process']}: Stopwatch - mach_absolute_time {header['clock_stopwatch'] - header['clock_mach_ns']} ns")
    least = {}
    for rec in trace.by_kind["Receive"]:
        for process in trace.strings:
            send = trace.sends.get((process, rec.a))
            if send and process != rec.track[0]:
                key = f"{process} -> {rec.track[0]}"
                # The other side can have it before the sender notes that it is done.
                least[key] = min(least.get(key, 1 << 62), rec.start - send.start)
    lines += [f"{key}: a record is taken {value / 1000:.1f} us after its sending began, at the least" for key, value in least.items()]
    early = [trace.gpu[serial].start - commit.start for serial, commit in trace.commits.items() if serial in trace.gpu]
    late = [handler.start - trace.gpu[serial].end for serial, handler in trace.handlers.items() if serial in trace.gpu]
    if early and late:
        lines.append(f"GPU: starts {min(early) / 1000:.1f} us after its commit began, handler {min(late) / 1000:.1f} us after its end, at the least")
    bad = any(value < -EPS for value in list(least.values()) + early + late)
    return lines, bad


def merge(steps):
    """Neighbours on the path that are the same thing, as one."""
    merged = []
    for step in steps:
        if merged and merged[-1].cls == step.cls and merged[-1].track == step.track and merged[-1].start == step.end and (
                merged[-1].what == step.what):
            merged[-1] = merged[-1]._replace(start=step.start)
        else:
            merged.append(step)
    return merged


def analyse(trace, limit=None, what_if=True, top=10):
    flips = flips_of(trace, limit)
    if len(flips) < 2:
        raise TraceError(f"{len(flips)} flips inside both processes' captures: at least 2 are needed")
    frames, everything, gaps = [], [], collections.Counter()
    for before, flip in zip(flips, flips[1:]):
        steps = walk(trace, flip.track, flip.end, before.end)
        classes = collections.Counter()
        for step in steps:
            if step.what == "between records":
                gaps[step.cls] += (step.end - step.start) / 1e6
            classes[step.cls if step.cls != "guest CPU" else f"guest CPU: {guest_name(step)}"] += (step.end - step.start) / 1e6
        frames.append({"ms": (flip.end - before.end) / 1e6, "classes": dict(classes)})
        everything += [(len(frames) - 1, step) for step in merge(steps)]
    low, high = flips[0].end, flips[-1].end
    count = len(frames)
    mean = collections.Counter()
    for frame in frames:
        for cls, value in frame["classes"].items():
            mean[cls] += value / count
    totals = {cls: value / 1e6 / count for cls, value in class_totals(trace, low, high).items()}
    longest = sorted(everything, key=lambda entry: entry[1].start - entry[1].end)[:top]
    result = {
        "frames": frames, "mean_ms": (high - low) / 1e6 / count, "mean_classes": dict(mean), "totals": totals,
        "longest": [{"frame": frame, "ms": (step.end - step.start) / 1e6, "class": step.cls, "what": step.what,
                     "thread": trace.names.get(step.track, ""), "at_ms": (step.start - low) / 1e6} for frame, step in longest],
        "gaps": {cls: value / count for cls, value in gaps.items()},
        "guest_waits": [{"thread": key[0], "wait": key[1], "woken_by": key[2], "ms": ns / 1e6 / count, "times": times / count}
                        for key, (ns, times) in sorted(trace.guest_waits(low, high).items(), key=lambda entry: -entry[1][0])],
        "gc_ms": {rec_kind: (records[-1].b - records[0].b) / 1e6 / max(len(records) - 1, 1)
                  for rec_kind in ("GuestFlip", "WorkerFlip") if len(records := trace.by_kind[rec_kind]) > 1},
    }
    if what_if:
        # Some time ahead of the first flip, for what its frame depends on.
        replay = Replay(trace, low - 200_000_000, high)
        base = replay.frame_ms(flips)
        result["replay_ms"] = base
        result["unmatched"] = replay.unmatched
        result["what_if"] = {name: replay.frame_ms(flips, factors_of(groups)) for name, groups in WHAT_IFS}
        # Without the guest's sleeps nothing may hold the frame up but what the processes do themselves, and that at the least.
        result["what_if_awake"] = {name: max(replay.frame_ms(flips, factors_of(groups), sleeps=0.0),
                                             totals.get("GPU", 0) * factors_of(groups).get("GPU", 1.0)) for name, groups in WHAT_IFS}
        result["slack"] = {}
        for group, classes in GROUPS.items():
            total = sum(totals.get(cls, 0) for cls in classes)
            if group == "wake-up":
                total = mean["wake-up"]
            found = slack(replay, flips, group, total, base)
            if found:
                result["slack"][group] = {"total_ms": total, "shrink_ms": found[0], "frame_ms": found[1], "slope": found[2]}
    return result


def guest_name(step):
    return step.what if not step.what.startswith(("submission", "between")) else "in a submission" if step.what[0] == "s" else "?"


def report(trace, result, out=sys.stdout):
    def line(text=""):
        print(text, file=out)

    count = len(result["frames"])
    times = sorted(frame["ms"] for frame in result["frames"])
    line(f"{count} frames, mean {result['mean_ms']:.1f} ms, median {times[count // 2]:.1f} ms; "
         f"{sum(len(records) for records in trace.by_kind.values())} records, {trace.dropped} dropped"
         + (" - THE TRACE IS CUT SHORT" if trace.dropped else ""))
    lines, bad = clock_check(trace)
    for text in lines:
        line("  clock  " + text)
    if bad:
        line("  clock  WRONG: an effect comes before its cause; do not trust what crosses the processes")
    line()
    line("Critical path, ms a frame (mean); 'all' is the class's whole time, on the path or not")
    for cls, value in sorted(result["mean_classes"].items(), key=lambda entry: -entry[1]):
        whole = result["totals"].get(cls.split(":")[0])
        line(f"  {value:8.2f}  {100 * value / result['mean_ms']:5.1f} %  {cls:<34}" + (f" all {whole:.1f}" if whole and ":" not in cls else ""))
    unknown = result["mean_classes"].get("wait, cause unknown", 0) + sum(result["gaps"].values())
    line(f"  {unknown:8.2f} ms of it have no known cause and stay as they are in a replay"
         + "".join(f"; {value:.2f} between records of {cls}" for cls, value in result["gaps"].items() if value >= 0.05))
    for kind, value in result["gc_ms"].items():
        line(f"  GC pauses in the process of {kind}: {value:.2f} ms a frame (inside the classes above)")
    line()
    names = sorted(result["mean_classes"], key=lambda cls: -result["mean_classes"][cls])[:8]
    line("Per frame: ms, then " + " | ".join(names))
    for index, frame in enumerate(result["frames"]):
        line(f"  {index:3d} {frame['ms']:7.1f}  " + " ".join(f"{frame['classes'].get(cls, 0):7.1f}" for cls in names))
    line()
    line("Longest pieces of the path")
    for piece in result["longest"]:
        line(f"  {piece['ms']:7.2f} ms  frame {piece['frame']:3d} at {piece['at_ms']:9.2f}  {piece['class']:<16} {piece['what']}  [{piece['thread']}]")
    if result["guest_waits"]:
        line()
        line("What the guest threads that submit or flip were blocked for: ms and times a frame")
        for wait in result["guest_waits"][:12]:
            line(f"  {wait['ms']:8.2f} ms {wait['times']:6.1f} x  {wait['thread']}: {wait['wait']}  (made ready by [{wait['woken_by']}])")
    if "replay_ms" not in result:
        return
    line()
    error = 100 * (result["replay_ms"] - result["mean_ms"]) / result["mean_ms"]
    line(f"Replay with nothing changed: {result['replay_ms']:.1f} ms a frame against {result['mean_ms']:.1f} measured ({error:+.1f} %)"
         + (" - TOO FAR OFF: do not trust the predictions below" if abs(error) > 3 else ""))
    if result["unmatched"]:
        line(f"  {result['unmatched']} dependencies point outside the trace and are held fixed")
    line("  What if (left: the guest's sleeps last as long as they did; right: they end when what they poll for is there)")
    for name, value in result["what_if"].items():
        line(f"  {name:<28} {value:7.1f} ms ({value - result['replay_ms']:+.1f}) .. {result['what_if_awake'][name]:7.1f} ms")
    line()
    line("Slack: how far a class can shrink before another path takes over (a further ms gains less than half of the first)")
    for group, entry in result["slack"].items():
        line(f"  {group:<16} {entry['total_ms']:7.1f} ms a frame, first ms gains {entry['slope']:.2f}; "
             f"pays until -{entry['shrink_ms']:.1f} ms (frame {entry['frame_ms']:.1f})")


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("place", help="run directory, or one .bin file")
    parser.add_argument("--capture", type=int, help="number of the capture (default: the last)")
    parser.add_argument("--frames", type=int, help="look at the first N frames only")
    parser.add_argument("--top", type=int, default=10, help="how many of the longest pieces to print")
    parser.add_argument("--no-what-if", action="store_true", help="only the critical path")
    parser.add_argument("--json", help="also write the result here")
    options = parser.parse_args(arguments)
    try:
        files = find_files(options.place, options.capture)
        print("reading " + ", ".join(files))
        trace = Trace([read_file(path) for path in files])
        result = analyse(trace, options.frames, not options.no_what_if, options.top)
    except TraceError as error:
        print(f"frametrace.py: {error}", file=sys.stderr)
        return 1
    report(trace, result)
    if options.json:
        with open(options.json, "w") as handle:
            json.dump(result, handle, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
