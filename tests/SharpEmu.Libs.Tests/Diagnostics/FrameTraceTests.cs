// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Tests.Shared;
using Xunit;

namespace SharpEmu.Libs.Tests.Diagnostics;

/// <summary>A capture sees every thread of the process, so no other test runs beside these.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class FrameTraceCollection
{
    public const string Name = "frame trace";
}

/// <summary>The recorder behind SHARPEMU_FRAME_TRACE (docs/macos/configuration.md, "Frame trace").</summary>
[Collection(FrameTraceCollection.Name)]
public sealed class FrameTraceTests : IDisposable
{
    // No emulator thread records an A like these.
    private const ulong Mark = 0xF7AC_E000_0000_0000;
    private const long OneChunk = FrameTrace.ChunkBytes;

    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(30);

    private readonly string _folder = Path.Combine(Path.GetTempPath(), "sharpemu-frame-trace-" + Guid.NewGuid().ToString("N"));
    private readonly StringWriter _log = new();

    public void Dispose()
    {
        FrameTrace.Stop();
        FrameTrace.WaitWritten(Patience);
        if (Directory.Exists(_folder)) Directory.Delete(_folder, recursive: true);
    }

    private void Start(int frames = 1000, long bytes = 16 * OneChunk, string process = "gpuhost") =>
        Assert.True(FrameTrace.Start(frames, process, bytes, _folder, _log), _log.ToString());

    private FrameTraceFile Finish(string process = "gpuhost")
    {
        FrameTrace.Stop();
        Assert.True(FrameTrace.WaitWritten(Patience));
        return FrameTraceFile.Read(Assert.Single(Directory.GetFiles(_folder, $"frametrace-*-{process}.bin")));
    }

    private static FrameTraceRecord[] Marked(FrameTraceFile file) =>
        file.Records.Where(static record => record.A >> 48 == Mark >> 48).ToArray();

    [Fact]
    public void ARecordIs48BytesWithTheLayoutTheScriptReads()
    {
        // "<qqQQQBBHI" in frametrace.py.
        Assert.Equal(48, Unsafe.SizeOf<FrameTraceRecord>());
        var record = new FrameTraceRecord { Start = 1, End = 2, A = 3, B = 4, C = 5, Kind = (FrameTraceKind)6, Sub = 7, Flags = 8, D = 9 };
        var bytes = MemoryMarshal.AsBytes(new ReadOnlySpan<FrameTraceRecord>(ref record)).ToArray();
        Assert.Equal([1L, 2, 3, 4, 5], Enumerable.Range(0, 5).Select(field => BitConverter.ToInt64(bytes, field * 8)));
        Assert.Equal((6, 7), (bytes[40], bytes[41]));
        Assert.Equal((8, 9u), (BitConverter.ToUInt16(bytes, 42), BitConverter.ToUInt32(bytes, 44)));
    }

    [Fact]
    public void ACaptureComesBackFromItsFileFieldByField()
    {
        Start(process: "guest");
        var start = FrameTrace.Begin();
        Assert.NotEqual(0, start);
        FrameTrace.Record(FrameTraceKind.Commit, start, start + 5, Mark | 1, FrameTrace.Text("queue full"), 3, FrameTrace.Text("draw"), 4, 5);
        FrameTrace.Wait(FrameTraceWait.GpuSerial, start, Mark | 2, 7, 8, 9);
        FrameTrace.Signal(FrameTraceWait.WorkerIdle, Mark | 3);
        var other = new Thread(() => FrameTrace.Span(FrameTraceKind.Job, start, Mark | 4)) { Name = "another thread" };
        other.Start();
        other.Join();
        var file = Finish("guest");

        var header = file.Header;
        Assert.Equal("guest", header.GetProperty("process").GetString());
        Assert.Equal(Environment.ProcessId, header.GetProperty("pid").GetInt32());
        Assert.Equal(Stopwatch.Frequency, header.GetProperty("frequency").GetInt64());
        Assert.Equal(0, header.GetProperty("dropped").GetInt64());
        Assert.InRange(start, header.GetProperty("start").GetInt64(), header.GetProperty("end").GetInt64());
        Assert.Equal(Enum.GetNames<FrameTraceKind>(), header.GetProperty("kinds").EnumerateArray().Select(name => name.GetString()));
        Assert.Equal(Enum.GetNames<FrameTraceWait>(), header.GetProperty("waits").EnumerateArray().Select(name => name.GetString()));

        var records = Marked(file);
        Assert.Equal(4, records.Length);
        var commit = records.Single(record => record.Kind == FrameTraceKind.Commit);
        Assert.Equal((start, start + 5, Mark | 1, 3UL, (byte)4, (ushort)5),
            (commit.Start, commit.End, commit.A, commit.C, commit.Sub, commit.Flags));
        Assert.Equal(("queue full", "draw"), (file.Text(commit.B), file.Text(commit.D)));
        var wait = Assert.Single(file.Of(FrameTraceWait.GpuSerial), record => record.A == (Mark | 2));
        Assert.Equal((start, 7UL, 8UL, 9u), (wait.Start, wait.B, wait.C, wait.D));
        Assert.True(wait.End >= start);
        var signal = records.Single(record => record.Kind == FrameTraceKind.Signal);
        Assert.Equal((signal.Start, (byte)FrameTraceWait.WorkerIdle), (signal.End, signal.Sub));
        Assert.Equal(Mark | 4, Assert.Single(file.Threads, thread => thread.Name == "another thread").Records.Single().A);
        Assert.Contains($"[FRAME-TRACE] wrote proc=guest capture={header.GetProperty("capture").GetInt32()} records={file.Records.Count()} dropped=0 ",
            _log.ToString());
    }

    [Fact]
    public void WhileNoCaptureRunsNothingIsRecorded()
    {
        Assert.False(FrameTrace.On);
        Assert.Equal(0, FrameTrace.Begin());
        Assert.Equal(0u, FrameTrace.Text("a text"));
        Use(1);
        Start();
        Use(2);
        FrameTrace.Stop();
        // A site that began under the capture and ends after it, and one that begins after it.
        Use(3);
        Assert.False(FrameTrace.On);
        Assert.All(Marked(Finish()), record => Assert.Equal(Mark | 2, record.A));

        static void Use(ulong number)
        {
            FrameTrace.Record(FrameTraceKind.Job, 1, 2, Mark | number);
            FrameTrace.Span(FrameTraceKind.Job, FrameTrace.Begin(), Mark | number);
            FrameTrace.Wait(FrameTraceWait.Job, FrameTrace.Begin(), Mark | number);
            FrameTrace.Signal(FrameTraceWait.Job, Mark | number);
        }
    }

    [Fact]
    public void ARecorderThatIsOffAllocatesNothing()
    {
        Assert.False(FrameTrace.On);
        Sites();
        var before = GC.GetAllocatedBytesForCurrentThread();
        for (var round = 0; round < 1000; round++) Sites();
        Assert.Equal(before, GC.GetAllocatedBytesForCurrentThread());

        static void Sites()
        {
            var started = FrameTrace.Begin();
            FrameTrace.Span(FrameTraceKind.Job, started, 1);
            FrameTrace.Wait(FrameTraceWait.Job, started, 1);
            FrameTrace.Signal(FrameTraceWait.Job);
        }
    }

    [Fact]
    public void WhatDoesNotFitIsCountedAndTheRestIsKept()
    {
        const int room = 2 * FrameTrace.ChunkRecords;
        Start(bytes: 2 * OneChunk);
        for (var index = 0; index < room + 100; index++)
        {
            FrameTrace.Record(FrameTraceKind.Job, index, index + 1, Mark | (uint)index);
        }

        var file = Finish();
        Assert.True(FrameTrace.Dropped >= 100);
        Assert.Equal(FrameTrace.Dropped, file.Header.GetProperty("dropped").GetInt64());
        var records = Marked(file);
        // In order from the first one on, up to the cap (a thread left over from another test may have taken a chunk).
        Assert.InRange(records.Length, FrameTrace.ChunkRecords, room);
        Assert.Equal(Enumerable.Range(0, records.Length).Select(static index => Mark | (uint)index), records.Select(static record => record.A));
        Assert.True(new FileInfo(Directory.GetFiles(_folder).Single()).Length < (2 * OneChunk) + 8192);
    }

    [Fact]
    public void ManyThreadsRecordAtOnceWithoutLosingOne()
    {
        const int threads = 8, each = 3 * FrameTrace.ChunkRecords / 2;
        Start(bytes: 64 * OneChunk);
        var workers = Enumerable.Range(0, threads).Select(thread => new Thread(() =>
        {
            for (var index = 0; index < each; index++)
            {
                FrameTrace.Record(FrameTraceKind.Job, index, index, Mark | (uint)index, (ulong)thread, FrameTrace.Text("text " + index % 50));
            }
        })).ToArray();
        foreach (var worker in workers) worker.Start();
        foreach (var worker in workers) worker.Join();
        var file = Finish();

        Assert.Equal(0, FrameTrace.Dropped);
        var byThread = Marked(file).GroupBy(static record => record.B).ToArray();
        Assert.Equal(threads, byThread.Length);
        Assert.All(byThread, records => Assert.Equal(Enumerable.Range(0, each).Select(static index => Mark | (uint)index),
            records.Select(static record => record.A)));
        Assert.All(Marked(file), record => Assert.Equal("text " + ((record.A & 0xFFFF_FFFF) % 50), file.Text(record.C)));
    }

    [Fact]
    public void TheWorkersFlipsEndACapture()
    {
        Start(frames: 3);
        for (var flip = 0; flip < 10; flip++) FrameTrace.WorkerFrame();
        Assert.False(FrameTrace.On);
        // Three frames lie between four flips.
        Assert.Equal([1UL, 2, 3, 4], Finish().Of(FrameTraceKind.WorkerFlip).Select(static record => record.A));
    }

    [Fact]
    public void TheItemThatPublishesTheLastFlipIsInTheCapture()
    {
        Start(frames: 1);
        var first = (long)(Mark & long.MaxValue);
        FrameTrace.WorkerFrame();
        FrameTrace.Worker.Begin(3, first, 5);
        FrameTrace.WorkerFrame();
        FrameTrace.Worker.End(6);
        var file = Finish();
        var item = Assert.Single(file.Of(FrameTraceKind.Work), record => record.A == (ulong)first);
        Assert.Equal(5UL, item.C);
        Assert.True(item.End >= file.Of(FrameTraceKind.WorkerFlip).Max(static record => record.End));
    }

    // A thread that was still recording when the capture ended adds a string after the writer counted them.
    [Fact]
    public void AStringAddedAfterTheyWereCountedIsWrittenToo() =>
        Assert.Equal(
            ["first", null, "third", "late"],
            FrameTrace.InOrder(new Dictionary<string, uint> { ["late"] = 4, ["first"] = 1, ["third"] = 3 }, 3));

    [Fact]
    public void WithoutAWorkerTheGuestsFlipsEndIt()
    {
        Start(frames: 3, process: "guest");
        for (var flip = 0; flip < 20; flip++) FrameTrace.GuestFrame();
        Assert.False(FrameTrace.On);
        Assert.Equal(7, Finish("guest").Of(FrameTraceKind.GuestFlip).Count());
    }

    [Fact]
    public void ASecondStartIsRefusedUntilTheFirstIsWritten()
    {
        Start();
        Assert.False(FrameTrace.Start(5, "gpuhost", OneChunk, _folder, _log));
        Assert.Contains("[FRAME-TRACE][WARN] proc=gpuhost the last capture is not written yet: SHARPEMU_FRAME_TRACE=5 is refused.", _log.ToString());
        Finish();
        Start();
        FrameTrace.Stop();
        Assert.True(FrameTrace.WaitWritten(Patience));
        Assert.Equal(2, Directory.GetFiles(_folder).Length);
    }

    [Fact]
    public void TheLiveSwitchStartsACaptureItEndsByItselfAndTheSameLineStartsTheNext()
    {
        var live = LiveSwitches.FrameTraceFrames;
        var before = FrameTrace.Folder;
        FrameTrace.Folder = _folder;
        FrameTrace.Arm("gpuhost");
        try
        {
            var controller = new LiveAbController("gpuhost", null, null, 1.0, 0, _log, Stopwatch.GetTimestamp);
            for (var capture = 1; capture <= 2; capture++)
            {
                Assert.False(FrameTrace.On);
                controller.RunCommand("set SHARPEMU_FRAME_TRACE=2");
                Assert.True(FrameTrace.On);
                Assert.Equal(2, live.Value);
                for (var flip = 0; flip < 3; flip++) FrameTrace.WorkerFrame();
                Assert.False(FrameTrace.On);
                Assert.True(FrameTrace.WaitWritten(Patience));
                Assert.Equal(0, live.Value);
                Assert.Equal(capture, Directory.GetFiles(_folder).Length);
            }

            // 0 ends one early: its file has what there was.
            controller.RunCommand("set SHARPEMU_FRAME_TRACE=1000");
            Assert.True(FrameTrace.On);
            controller.RunCommand("set SHARPEMU_FRAME_TRACE=0");
            Assert.False(FrameTrace.On);
            Assert.True(FrameTrace.WaitWritten(Patience));
            Assert.Equal(3, Directory.GetFiles(_folder).Length);

            controller.RunCommand("set SHARPEMU_FRAME_TRACE=1001");
            Assert.False(FrameTrace.On);
            Assert.Contains("1001 is not one of 0..1000", _log.ToString());
        }
        finally
        {
            live.SetNow(0);
            FrameTrace.Folder = before;
        }
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData(" 0 ")]
    public void AtLaunchTheSwitchIsOff(string? value) => Assert.Equal(0, LiveSwitches.ParseFrameTraceEnvironment(value));

    [Theory]
    [InlineData("40")]
    [InlineData("on")]
    public void ACaptureCannotBeAskedForAtLaunch(string value) =>
        Assert.Contains("SHARPEMU_LIVE_CONTROL", Assert.Throws<InvalidOperationException>(
            () => LiveSwitches.ParseFrameTraceEnvironment(value)).Message);

    [Fact]
    public void AStretchJoinsItemsOfOneKindAndNamesTheJobsItTook()
    {
        Start();
        var stretch = new FrameTraceStretch(FrameTraceKind.Work);
        var first = (long)(Mark & long.MaxValue);
        stretch.Begin(1, first, 0);
        stretch.TookJob(0);
        stretch.Begin(1, first + 1, 1);
        stretch.TookJob(4);
        stretch.Begin(2, first + 2, 2); // a draw ends the dispatches
        for (var item = 3; item < 2 + FrameTraceStretch.MostItems + 1; item++) stretch.Begin(2, first + item, 2); // one more than fits
        stretch.End(3);
        stretch.End(3); // nothing open: nothing recorded
        var records = Finish().Of(FrameTraceKind.Work).Where(record => record.A >= (ulong)first).ToArray();

        Assert.Equal([(0UL, 2u, 1, 2UL), (2, 16, 2, 2), (18, 1, 2, 3)],
            records.Select(record => (record.A - (ulong)first, record.D, (int)record.Sub, record.C)));
        // Jobs 0 to 4, each plus one.
        Assert.Equal(1UL | (5UL << 32), records[0].B);
        Assert.Equal(0UL, records[1].B);
        Assert.Equal(records[0].End, records[1].Start);
    }

    [Fact]
    public void WhatTheStreamQueuedIsJoinedWhileItsPositionsFollowEachOther()
    {
        Start();
        var stream = new FrameTraceStretch(FrameTraceKind.Queued);
        var first = (long)(Mark & long.MaxValue);
        for (var item = 0; item < 3; item++) stream.Queue(first + item, 10 + item);
        stream.Queue(first + 7, 20); // another thread queued in between
        stream.Flush();
        stream.Flush();
        for (var item = 8; item < 8 + FrameTraceStretch.MostItems; item++) stream.Queue(first + item, 30);
        var records = Finish().Of(FrameTraceKind.Queued).Where(record => record.A >= (ulong)first).ToArray();

        Assert.Equal([(0UL, 2UL, 12UL, 3u), (7, 7, 20, 1), (8, 23, 30, 16)],
            records.Select(record => (record.A - (ulong)first, record.B - (ulong)first, record.C, record.D)));
    }

    [Fact]
    public void AStretchOpenWhenItsCaptureEndedDoesNotReachIntoTheNext()
    {
        Start();
        var stretch = new FrameTraceStretch(FrameTraceKind.Work);
        var first = (long)(Mark & long.MaxValue);
        stretch.Begin(1, first, 0);
        FrameTrace.Stop();
        Assert.True(FrameTrace.WaitWritten(Patience));
        Directory.Delete(_folder, recursive: true);
        Start();
        stretch.Begin(1, first + 1, 0);
        stretch.End(0);
        var record = Assert.Single(Finish().Of(FrameTraceKind.Work), record => record.A >= (ulong)first);
        Assert.Equal((1UL, 1u), (record.A - (ulong)first, record.D));
    }

    [Fact]
    public void ABlockFromBeforeTheCaptureCountsFromItsStart()
    {
        var early = Stopwatch.GetTimestamp();
        Start();
        var since = FrameTrace.Since(0);
        Assert.True(since > early);
        Assert.Equal(since, FrameTrace.Since(early));
        Assert.Equal(since + 1, FrameTrace.Since(since + 1));
        Assert.Equal(since, Finish().Header.GetProperty("start").GetInt64());
    }

    [Fact]
    public void StopwatchIsTheClockOfMachAbsoluteTime()
    {
        if (!OperatingSystem.IsMacOS()) return;
        // The least of some tries: the thread can lose its core between the two reads.
        var apart = Enumerable.Range(0, 20).Select(static _ => FrameTrace.ClockPair()).Min(static pair => Math.Abs(pair.Stopwatch - pair.MachNanoseconds));
        Assert.Equal(1_000_000_000, Stopwatch.Frequency);
        Assert.InRange(apart, 0, 100_000);
    }
}
