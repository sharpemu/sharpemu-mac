// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// SHARPEMU_PREFETCH_WAIT_SPIN_US: a take of a job a resolver is working on keeps its core for a bounded time first.
public sealed partial class ParallelProgramPrefetchCallerTests
{
    private const int LongSpin = 60_000_000;
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(20);

    private sealed class SpinBudget : IDisposable
    {
        private readonly int _saved = LiveSwitches.PrefetchWaitSpin.Value;
        internal SpinBudget(int microseconds) => LiveSwitches.PrefetchWaitSpin.SetNow(microseconds);
        public void Dispose() => LiveSwitches.PrefetchWaitSpin.SetNow(_saved);
    }

    // A resolver held inside its first job until Release, with no caller resolution.
    private sealed class HeldResolver : IDisposable
    {
        internal readonly Fixture Fixture = new(enabled: false);
        internal readonly ManualResetEventSlim Release = new();
        private readonly ManualResetEventSlim _entered = new();
        internal readonly RegisterBanks First = Banks(), Second = Banks();
        internal readonly ParallelProgramPrefetch.Job Started, Queued;

        internal HeldResolver()
        {
            Fixture.Pipelines.BeforeGraphicsResolve = _ =>
            {
                _entered.Set();
                Release.Wait(Patience);
            };
            Started = Fixture.Prefetch.Submit(First);
            Queued = Fixture.Prefetch.Submit(Second);
            Assert.True(_entered.Wait(Patience));
        }

        internal Task<bool> Take(ParallelProgramPrefetch.Job job)
        {
            var banks = job == Started ? First : Second;
            return Task.Factory.StartNew(() => Fixture.Take(banks, job), CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        }

        internal bool Sleeps() => SpinWait.SpinUntil(() => { lock (Fixture.QueueLock) return Waiters(Fixture.Prefetch) != 0; }, Patience);

        internal (long Ended, long FellThrough, long Microseconds) Report()
        {
            var match = Regex.Match(Fixture.Prefetch.TakeResolverReport(), @"wait_spin=\(ended=(\d+),fell_through=(\d+),us=(\d+)\)");
            Assert.True(match.Success);
            long At(int group) => long.Parse(match.Groups[group].Value, CultureInfo.InvariantCulture);
            return (At(1), At(2), At(3));
        }

        public void Dispose()
        {
            Release.Set();
            Fixture.Dispose();
        }
    }

    private static int Waiters(ParallelProgramPrefetch prefetch) =>
        (int)typeof(ParallelProgramPrefetch).GetField("_waiters", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.GetValue(prefetch)!;

    [Fact]
    public void WithoutABudgetATakeSleepsAsBefore()
    {
        using var budget = new SpinBudget(0);
        using var held = new HeldResolver();
        var take = held.Take(held.Started);
        Assert.True(held.Sleeps());
        held.Release.Set();
        Assert.True(take.Wait(Patience) && take.Result);
        Assert.Equal((0, 0, 0), held.Report());
    }

    [Fact]
    public void AStartedJobThatSettlesWithinTheBudgetNeedsNoLock()
    {
        using var budget = new SpinBudget(LongSpin);
        using var held = new HeldResolver();
        var take = held.Take(held.Started);
        Assert.True(SpinWait.SpinUntil(() => held.Fixture.Prefetch.IsWaitSpinning, Patience));
        // The queue's monitor stays taken from here to the end of the take: a take that slept could not come back.
        lock (held.Fixture.QueueLock)
        {
            Assert.Equal(0, Waiters(held.Fixture.Prefetch));
            held.Release.Set();
            Assert.True(take.Wait(Patience) && take.Result);
        }

        var (ended, fellThrough, microseconds) = held.Report();
        Assert.Equal((1, 0), (ended, fellThrough));
        Assert.InRange(microseconds, 1, LongSpin);
    }

    [Fact]
    public void AStartedJobThatOutlastsTheBudgetIsSleptOn()
    {
        using var budget = new SpinBudget(200);
        using var held = new HeldResolver();
        var take = held.Take(held.Started);
        Assert.True(held.Sleeps());
        Assert.False(take.IsCompleted);
        held.Release.Set();
        Assert.True(take.Wait(Patience) && take.Result);
        var (ended, fellThrough, microseconds) = held.Report();
        Assert.Equal((0, 1), (ended, fellThrough));
        Assert.True(microseconds >= 200, $"{microseconds} us");
    }

    [Fact]
    public void AJobNobodyHasStartedIsSleptOnAtOnce()
    {
        using var budget = new SpinBudget(LongSpin);
        using var held = new HeldResolver();
        var take = held.Take(held.Queued);
        Assert.True(held.Sleeps());
        held.Release.Set();
        Assert.True(take.Wait(Patience) && take.Result);
        Assert.Equal((0, 0, 0), held.Report());
    }

    // Stop ends the spin, not the budget; the take then waits for the resolver's end as it always has.
    [Fact]
    public void StoppingEndsTheSpin()
    {
        using var budget = new SpinBudget(LongSpin);
        using var held = new HeldResolver();
        var take = held.Take(held.Started);
        Assert.True(SpinWait.SpinUntil(() => held.Fixture.Prefetch.IsWaitSpinning, Patience));
        var stop = Task.Run(held.Fixture.Prefetch.Stop);
        Assert.True(held.Sleeps());
        held.Release.Set();
        Assert.True(stop.Wait(Patience) && stop.Result);
        Assert.True(take.Wait(Patience));
        Assert.Equal(1, held.Report().FellThrough);
    }
}
