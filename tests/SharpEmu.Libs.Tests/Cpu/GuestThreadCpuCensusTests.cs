// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Core.Diagnostics;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.VideoOut.Overlay;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

public sealed class GuestThreadCpuCensusTests
{
    private const long Second = 1_000_000_000;

    // An arm64 test process has no host platform: guest code runs in x64 processes.
    private static bool HasHostPlatform => RuntimeInformation.ProcessArchitecture == Architecture.X64;

    private readonly List<uint> _captured = [];

    private bool Capture(uint thread, out HostCapturedRegisters registers)
    {
        _captured.Add(thread);
        registers = new HostCapturedRegisters(0x8_0000_1234, 0, 0, 0, 0, 0, 0);
        return true;
    }

    private static bool Refuse(uint thread, out HostCapturedRegisters registers)
    {
        registers = default;
        return false;
    }

    private static GuestThreadCpuCensus.GuestThread Thread(uint id, string name, long imports = 0) =>
        new(id, name, imports, "usleep", 0x8_0000_5678);

    [Fact]
    public void OnlyABusyThreadIsAskedForItsRegisters()
    {
        var census = new GuestThreadCpuCensus(Capture);
        Assert.Empty(census.Measure(Second, [Thread(1, "worker"), Thread(2, "spinner")], new Dictionary<uint, long> { [1] = 0, [2] = 0 }));
        var rows = census.Measure(3 * Second, [Thread(1, "worker", 10), Thread(2, "spinner")],
            new Dictionary<uint, long> { [1] = 2 * Second * 39 / 100, [2] = 2 * Second * 40 / 100 });

        Assert.Equal(["spinner", "worker"], rows.Select(static row => row.Thread.Name));
        Assert.Equal([2u], _captured);
        Assert.Equal(0x8_0000_1234UL, rows[0].Address);
        Assert.Null(rows[1].Address);
        Assert.Equal(0.39, rows[1].Share, 6);
        Assert.Equal(5, rows[1].ImportsPerSecond, 6);
    }

    [Fact]
    public void AThreadIdGivenToAnotherThreadStartsAgain()
    {
        var census = new GuestThreadCpuCensus(Capture);
        census.Measure(Second, [Thread(1, "old")], new Dictionary<uint, long> { [1] = Second });
        Assert.Empty(census.Measure(2 * Second, [Thread(1, "new")], new Dictionary<uint, long> { [1] = 5 }));
        Assert.Single(census.Measure(3 * Second, [Thread(1, "new")], new Dictionary<uint, long> { [1] = Second }));
    }

    [Fact]
    public void AHostThreadCountsOnceAndAnEndedOneNotAtAll()
    {
        var census = new GuestThreadCpuCensus(Capture);
        var cpu = new Dictionary<uint, long> { [1] = 0 };
        census.Measure(Second, [Thread(1, "game main"), Thread(1, "main"), Thread(9, "ended")], cpu);
        var row = Assert.Single(census.Measure(2 * Second, [Thread(1, "game main"), Thread(1, "main"), Thread(9, "ended")], cpu));
        Assert.Equal("game main", row.Thread.Name);
    }

    [Fact]
    public void TheReportSaysWhenThereIsNoAddress()
    {
        var census = new GuestThreadCpuCensus(Refuse);
        census.Measure(0, [Thread(7, "spinner"), new(8, "main", -1, null, 0)], new Dictionary<uint, long> { [7] = 0, [8] = 0 });
        var rows = census.Measure(Second, [Thread(7, "spinner"), new(8, "main", -1, null, 0)], new Dictionary<uint, long> { [7] = Second, [8] = Second / 2 });
        Assert.Equal(
            [
                "[PERF][GUEST_CPU] seconds=1.0 threads=2 cores=1.50 busy=2 top='spinner':100%,'main':50%",
                "[PERF][GUEST_CPU] busy thread='spinner' tid=7 share=100% imports_per_s=0 address=unavailable last_import=usleep last_return=800005678",
                "[PERF][GUEST_CPU] busy thread='main' tid=8 share=50% imports_per_s=uncounted address=unavailable last_import=none last_return=none",
            ],
            GuestThreadCpuCensus.Format(rows, 1, static address => address.ToString("X")));
    }

    [Theory]
    [InlineData(null, 0)]
    [InlineData("", 0)]
    [InlineData("0", 0)]
    [InlineData("-5", 0)]
    [InlineData("on", 0)]
    [InlineData("5", 5)]
    [InlineData("99999", 600)]
    public void ThePeriodIsAWholeNumberOfSeconds(string? value, int seconds) =>
        Assert.Equal(seconds, GuestThreadCpuCensus.ParsePeriod(value));

    // Under Rosetta a register read of a stopped thread can freeze the process: macOS refuses it, and the census asks the
    // thread itself instead (DirectExecutionBackend.TryCaptureCensusRegisters).
    [Fact]
    public void MacOSRefusesToReadAThreadsRegisters()
    {
        if (!OperatingSystem.IsMacOS() || !HasHostPlatform) return;
        using var done = new ManualResetEventSlim();
        using var started = new ManualResetEventSlim();
        var id = 0u;
        var thread = new Thread(() =>
        {
            id = HostPlatform.Current.Threading.CurrentThreadId;
            started.Set();
            done.Wait();
        });
        thread.Start();
        started.Wait();
        var captured = HostPlatform.Current.Threading.TryCaptureThreadRegisters(id, out _);
        done.Set();
        thread.Join();
        Assert.False(captured);
    }

    // The host thread ids guest threads record (HostPlatform) must be the ones the CPU times are listed under.
    [Fact]
    public void TheHostsCpuTimesBelongToTheRecordedThreadIds()
    {
        if (!HasHostPlatform) return;
        var sampler = OverlayThreadSampler.CreateForCurrentProcess();
        Assert.NotNull(sampler);
        var self = HostPlatform.Current.Threading.CurrentThreadId;
        var census = new GuestThreadCpuCensus(Refuse);
        var before = Read(sampler);
        census.Measure(0, [Thread(self, "self")], before);
        Dictionary<uint, long> after;
        do
        {
            System.Threading.Thread.SpinWait(100_000);
            after = Read(sampler);
        }
        while (after[self] - before[self] < 50_000_000);

        // The reading's clock is made up, so a loaded machine cannot change the share.
        var row = Assert.Single(census.Measure(after[self] - before[self], [Thread(self, "self")], after));
        Assert.Equal(1.0, row.Share, 6);
    }

    private static Dictionary<uint, long> Read(OverlayThreadSampler sampler)
    {
        var threads = new List<OverlayThreadSampler.ThreadCpu>();
        Assert.True(sampler.Sample(threads));
        return threads.ToDictionary(static thread => unchecked((uint)thread.ThreadId), static thread => thread.CpuNanoseconds);
    }
}
