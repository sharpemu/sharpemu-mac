// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Reflection;
using System.Text;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Tests.Gpu.GpuCommands;
using SharpEmu.Libs.Tests.Kernel;
using SharpEmu.Libs.VideoOut;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

// The watchdog ends a run whose guest made no import call for its period. ASTRO BOT (PPSA21567) was ended that way before
// its first frame: the guest waited for a frame the GPU side was still compiling shaders for, and the frame pacer, which
// holds the guest clock while a frame overruns, kept every other guest thread's sleep and audio push from returning. These
// run the real watchdog thread with a period of a second and a count in place of the process exit.
[Collection(GuestClockHoldCollection.Name)]
public sealed class GuestStallWatchdogTests
{
    private const int Period = 1;
    // Longer than the watchdog may need on a loaded host, where it stretches its period by up to eight.
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(60);
    // Several periods: what the GPU side takes in the cases that must not end the run.
    private static readonly TimeSpan LongWork = TimeSpan.FromSeconds(3.5);

    private sealed class Watched : IDisposable
    {
        private readonly TextWriter _previousError = Console.Error;
        private readonly TextWriter _log;
        private readonly StringBuilder _text = new();

        public Watched()
        {
            var modules = new ModuleManager();
            modules.Freeze();
            Backend = new DirectExecutionBackend(modules, installFaultHandling: false) { GpuProgress = Progress };
            _log = TextWriter.Synchronized(new StringWriter(_text));
            Console.SetError(_log);
        }

        public GuestGpuProgress Progress { get; } = new();

        public DirectExecutionBackend Backend { get; }

        public ConcurrentQueue<int> Ended { get; } = new();

        public string Log
        {
            get
            {
                lock (_log) return _text.ToString();
            }
        }

        public void Start()
        {
            typeof(DirectExecutionBackend).GetMethod("MarkExecutionProgress", BindingFlags.Instance | BindingFlags.NonPublic)!
                .Invoke(Backend, null);
            Backend.RunStallWatchdog(Period, Ended.Enqueue);
        }

        public void WaitForEnd()
        {
            Assert.True(SpinWait.SpinUntil(() => !Ended.IsEmpty, Patience), "the watchdog never ended the run");
            Assert.Equal([4], Ended);
        }

        public void Dispose()
        {
            Backend.Dispose();
            Console.SetError(_previousError);
        }
    }

    // The reported run, without the game: the first frame's dispatch waits on the worker for a compile of several watchdog
    // periods, the pacer holds the guest clock, the guest's render thread waits for its frame boundary and its audio
    // thread for the clock. None of them makes an import call, and all of them go on once the compile is done.
    [GuestExecutionFact]
    public void AFirstFrameThatCompilesForSeveralPeriodsEndsNothing()
    {
        using var watched = new Watched();
        var stall = new HostCompileStall(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(200), enabled: true,
            progress: watched.Progress);
        using var gpu = new GpuSide(watched.Progress);
        using var pacer = new GuestFramePacer(() => gpu.Stream.Producing, minGuestFps: 4);
        var compiled = 0L;
        gpu.OnStream(() => gpu.Stream.Run(() =>
        {
            using (stall.Begin())
            {
                Thread.Sleep(LongWork);
            }

            Volatile.Write(ref compiled, Stopwatch.GetTimestamp());
        }));
        watched.Start();
        var render = Start("test guest render thread", () => gpu.Queue.WaitForIdle());
        Assert.True(SpinWait.SpinUntil(() => GuestClockHold.Paused, Patience), "the pacer never held the guest clock");
        var audio = Start("test guest audio thread", GuestClockHold.WaitWhilePaused);

        Assert.True(render.Join(Patience), "the render thread never got its frame");
        Assert.True(audio.Join(Patience), "the audio thread never got its push back");
        Assert.NotEqual(0, Volatile.Read(ref compiled));
        Assert.Empty(watched.Ended);
        Assert.Contains("but the GPU side is still working (shader compiles running or waited for: 1, for ", watched.Log);
        Assert.DoesNotContain("[LOADER][ERROR]", watched.Log);

        // The guest makes no call after its frame either and the GPU side is done: that is a stall.
        watched.WaitForEnd();
        Assert.Contains("the GPU side did nothing for the period either (last GPU work done ", watched.Backend.LastError);
    }

    // The same frame with the worker stuck: the command thread waits for it and the clock is held just the same, and
    // neither the wait nor the hold may pass for work. The report says what hangs.
    [GuestExecutionFact]
    public void AFrameThatWaitsForAStuckWorkerEndsTheRun()
    {
        using var watched = new Watched();
        using var release = new ManualResetEventSlim();
        var stall = new HostCompileStall(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(200), enabled: true,
            progress: watched.Progress);
        using var gpu = new GpuSide(watched.Progress);
        using var pacer = new GuestFramePacer(() => gpu.Stream.Producing, minGuestFps: 4);
        gpu.OnStream(() =>
        {
            using (stall.BeginWorkerWait())
            {
                gpu.Stream.Run(release.Wait);
            }
        });
        try
        {
            Assert.True(SpinWait.SpinUntil(() => GuestClockHold.Paused, Patience), "the pacer never held the guest clock");
            watched.Start();
            watched.WaitForEnd();
        }
        finally
        {
            release.Set();
        }

        Assert.Contains("no GPU work done yet", watched.Backend.LastError);
        Assert.Contains("Stall guest clock: held for ", watched.Log);
        Assert.Contains("Stall GPU side: no GPU work done yet", watched.Log);
        Assert.DoesNotContain("continuing", watched.Log);
        Assert.Contains("stream=[waiting for a call to the worker]", gpu.DescribedWhileStuck);
    }

    // The two-process split with a GPU process that was stopped while it compiled: its last state stays in the shared block.
    [GuestExecutionFact]
    public void AGpuProcessThatStoppedWhileItCompiledEndsTheRun()
    {
        using var watched = new Watched();
        var stopped = Stopwatch.GetTimestamp();
        watched.Progress.Remote = () => new GuestGpuProgressState(stopped, stopped, 1, stopped);
        watched.Start();
        watched.WaitForEnd();
        Assert.Contains("the GPU side did nothing for the period either (shader compiles running or waited for: 1, for ", watched.Backend.LastError);
    }

    // The report may take seconds, and a run that is closed meanwhile ends as a closed one.
    [GuestExecutionFact]
    public void ARunThatIsClosedDuringTheReportIsNotEnded()
    {
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic;
        using var watched = new Watched();
        var stop = typeof(DirectExecutionBackend).GetField("_stallWatchdogStop", flags)!;
        // The report asks for the GPU side's state after the line about the guest clock.
        watched.Progress.Remote = () =>
        {
            if (watched.Log.Contains("Stall guest clock", StringComparison.Ordinal)) stop.SetValue(watched.Backend, true);
            return default;
        };
        watched.Start();
        var watchdog = (Thread)typeof(DirectExecutionBackend).GetField("_stallWatchdogThread", flags)!.GetValue(watched.Backend)!;
        Assert.True(watchdog.Join(Patience), "the watchdog did not stop");
        Assert.Contains("Stall GPU side", watched.Log);
        Assert.Empty(watched.Ended);
    }

    // Draws, dispatches and slices that keep finishing count as well, and the period starts at the last of them.
    [GuestExecutionFact]
    public void GpuWorkThatKeepsFinishingEndsNothingUntilItStops()
    {
        using var watched = new Watched();
        watched.Start();
        var working = Stopwatch.StartNew();
        while (working.Elapsed < LongWork)
        {
            watched.Progress.Advance();
            Thread.Sleep(10);
        }

        Assert.Empty(watched.Ended);
        Assert.Contains("but the GPU side is still working (last GPU work done ", watched.Log);
        var stopped = Stopwatch.GetTimestamp();
        watched.WaitForEnd();
        Assert.True(Stopwatch.GetElapsedTime(stopped) >= TimeSpan.FromSeconds(Period - 0.3), "the period did not start at the last GPU work");
    }

    [GuestExecutionFact]
    public void ASilentGuestWithNoGpuWorkEndsTheRunAfterItsPeriod()
    {
        using var watched = new Watched();
        watched.Start();
        watched.WaitForEnd();
        Assert.Contains("Execution stalled with no import progress for ", watched.Backend.LastError);
        Assert.Contains("Stall guest clock: running", watched.Log);
    }

    // The executing thread's live registers show the host wait it sits in; the import it entered says what it waits for.
    [GuestExecutionFact]
    public void TheReportNamesTheImportTheGuestIsIn()
    {
        const ulong stub = 0x7000_0000_5100;
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic;
        using var watched = new Watched();
        var type = typeof(DirectExecutionBackend);
        var entry = Activator.CreateInstance(type.GetNestedType("ImportStubEntry", BindingFlags.NonPublic)!,
            [stub, "h9z6+0hEydk", null, false, false, false, false, 0UL])!;
        var entries = Array.CreateInstance(entry.GetType(), 1);
        entries.SetValue(entry, 0);
        type.GetField("_importEntries", flags)!.SetValue(watched.Backend, entries);
        type.GetField("_cpuContext", flags)!.SetValue(watched.Backend,
            new CpuContext(new FakeCpuMemory(0x1000_0000, 0x1000), Generation.Gen5) { Rip = stub });

        watched.Backend.LogStallWaits("ERROR");

        Assert.Contains("[LOADER][ERROR] Stall entry import: nid=h9z6+0hEydk", watched.Log);
    }

    // A GPU side whose own report hangs or fails must not keep the watchdog from ending the run.
    [Fact]
    public void AReportThatHangsOrFailsIsGivenUp()
    {
        using var release = new ManualResetEventSlim();
        Assert.False(DirectExecutionBackend.AskGpuSide(() => release.Wait(Patience), TimeSpan.FromMilliseconds(100)));
        release.Set();
        Assert.False(DirectExecutionBackend.AskGpuSide(() => throw new InvalidOperationException("test"), Patience));
        Assert.False(DirectExecutionBackend.AskGpuSide(() => false, Patience));
        Assert.True(DirectExecutionBackend.AskGpuSide(() => true, Patience));
    }

    private static Thread Start(string name, Action body)
    {
        var thread = new Thread(() => body()) { IsBackground = true, Name = name };
        thread.Start();
        return thread;
    }

    // The command stream and its thread, as the Metal host runs them, and a worker that runs what the stream hands over.
    private sealed class GpuSide : IDisposable
    {
        private readonly Thread _worker;
        private volatile bool _stopping;

        public GpuSide(GuestGpuProgress progress)
        {
            var host = new RecordingCommandStreamHost();
            Queue = new CommandStreamQueue(host) { Progress = progress };
            Stream = new DeferredCommandThread(Queue, host.Memory, _ => { }, null, () => { });
            Stream.Start();
            _worker = GuestStallWatchdogTests.Start("test GPU worker", () =>
            {
                while (!_stopping)
                {
                    if (Stream.RunBatch(long.MaxValue, 64, () => { }) == 0)
                    {
                        Thread.Sleep(1);
                    }
                }
            });
        }

        public CommandStreamQueue Queue { get; }

        public DeferredCommandThread Stream { get; }

        public string DescribedWhileStuck { get; private set; } = string.Empty;

        public void OnStream(Action work)
        {
            Assert.True(Queue.TryEnqueueControlBarrier(work, () => { }));
            Assert.True(SpinWait.SpinUntil(() => Stream.DescribeState().Contains("executing=[call", StringComparison.Ordinal), Patience));
            DescribedWhileStuck = Stream.DescribeState();
        }

        public void Dispose()
        {
            _stopping = true;
            _ = _worker.Join(Patience);
            _ = Stream.Stop(() => Stream.RunBatch(long.MaxValue, 64, () => { }));
        }
    }
}
