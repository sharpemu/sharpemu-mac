// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The v2 hold-until-done gate: the guest's first splash hide, GPU submission or flip
// waits while the shader prewarm is undecided or running, and nothing else does.
public sealed class MetalShaderPrewarmGateTests
{
    private static readonly TimeSpan Held = TimeSpan.FromMilliseconds(150);
    private static readonly TimeSpan Released = TimeSpan.FromSeconds(10);

    [Fact]
    public void NothingIsHeldBeforeThePresenterStarts()
    {
        var gate = new MetalShaderPrewarmGate(disabled: false);
        Assert.False(gate.IsHolding);
        Assert.True(WaitOn(gate).Wait(Released));
    }

    [Fact]
    public void AnUndecidedPrewarmHoldsUntilItIsDecidedOff()
    {
        var gate = new MetalShaderPrewarmGate(disabled: false);
        gate.Begin();
        var waiter = WaitOn(gate);
        Assert.False(waiter.Wait(Held));

        gate.SetRunning(false);
        Assert.True(waiter.Wait(Released));
        Assert.False(gate.IsHolding);
    }

    [Fact]
    public void ARunningPrewarmHoldsUntilItFinishes()
    {
        var gate = new MetalShaderPrewarmGate(disabled: false);
        gate.Begin();
        gate.SetTotal(2);
        gate.SetRunning(true);
        var waiter = WaitOn(gate);
        Assert.False(waiter.Wait(Held));
        Assert.Equal(1, gate.Advance());
        Assert.False(waiter.Wait(Held));

        Assert.Equal(2, gate.Advance());
        gate.SetRunning(false);
        Assert.True(waiter.Wait(Released));
        // Once released, a later holder passes straight through.
        Assert.True(WaitOn(gate).Wait(Released));
    }

    [Fact]
    public void TheOptOutNeverHolds()
    {
        var gate = new MetalShaderPrewarmGate(disabled: true);
        gate.Begin();
        gate.SetRunning(true);
        Assert.True(WaitOn(gate).Wait(Released));
    }

    [Fact]
    public void ClosingTheSessionReleasesAHolder()
    {
        var gate = new MetalShaderPrewarmGate(disabled: false);
        gate.Begin();
        gate.SetRunning(true);
        var waiter = WaitOn(gate);
        Assert.False(waiter.Wait(Held));

        gate.Cancel();
        Assert.True(waiter.Wait(Released));
        Assert.False(gate.IsHolding);
    }

    [Fact]
    public void AShutdownRequestReleasesAHolder()
    {
        var gate = new MetalShaderPrewarmGate(disabled: false);
        gate.Begin();
        gate.SetRunning(true);
        var shutdown = false;
        var waiter = Task.Run(() => gate.Wait("test", () => Volatile.Read(ref shutdown)));
        Assert.False(waiter.Wait(Held));

        // The holder re-checks at least once a second.
        Volatile.Write(ref shutdown, true);
        Assert.True(waiter.Wait(Released));
    }

    // The game waits for the prewarm, without a call, for as long as a cold one takes (46 to 114 s): the guest's stall
    // watchdog must see that something is getting done. A prewarm nobody waits for says nothing about the game's frame.
    [Fact]
    public void WhatThePrewarmDoesIsGpuProgressWhileItHoldsTheGame()
    {
        var progress = new SharpEmu.HLE.GuestGpuProgress();
        var gate = new MetalShaderPrewarmGate(disabled: false, progress);
        gate.Begin();
        gate.SetTotal(3);
        gate.SetRunning(true);
        gate.Advance();
        Assert.Equal(default, progress.Sample() with { SampledAt = 0 });

        var waiter = WaitOn(gate);
        Assert.True(SpinWait.SpinUntil(() => progress.Sample().Compiles == 1, Released), "the hold is not counted");
        // Each program that is done moves the date the five-minute limit of a hung compile counts from.
        var before = progress.Sample().LastWork;
        gate.Advance();
        Assert.True(progress.Sample().LastWork > before);

        gate.SetRunning(false);
        Assert.True(waiter.Wait(Released));
        Assert.Equal(0, progress.Sample().Compiles);
        // A holder that passes straight through is no wait.
        var released = progress.Sample().LastWork;
        gate.Wait("test", static () => false);
        gate.Advance();
        Assert.Equal(released, progress.Sample().LastWork);
    }

    // SHARPEMU_SHADER_PREWARM_WAIT=<seconds>: an unattended run starts its game even when a prewarm takes far longer. The
    // library and static phases that follow hold nobody again, and what is left goes on behind the game for a while.
    [Fact]
    public void TheWaitLimitLetsTheGameGoOnceForAll()
    {
        var gate = new MetalShaderPrewarmGate(disabled: false, waitLimit: TimeSpan.FromMilliseconds(400));
        gate.Begin();
        gate.SetTotal(2);
        gate.SetRunning(true);
        Assert.False(gate.InBackground);
        var waiters = new[] { WaitOn(gate), WaitOn(gate) };
        Assert.False(Task.WaitAny(waiters, Held) >= 0);
        Assert.True(Task.WaitAll(waiters, Released));
        Assert.True(gate.InBackground);
        Assert.False(gate.IsRunning);
        Assert.False(gate.IsHolding);

        gate.SetTotal(5, MetalWarmupPhase.Libraries);
        gate.SetRunning(true);
        Assert.False(gate.IsRunning);
        Assert.False(gate.IsHolding);
        Assert.True(WaitOn(gate).Wait(Released));

        Assert.False(gate.BackgroundSpent(TimeSpan.FromHours(1)));
        Assert.True(gate.BackgroundSpent(TimeSpan.Zero));
    }

    // A prewarm the game waited for to its end never ran behind it: no budget stops what the default leaves for later
    // (the linked computes).
    [Fact]
    public void AHeldPrewarmHasNoBackgroundBudget()
    {
        var gate = new MetalShaderPrewarmGate(disabled: false, waitLimit: TimeSpan.FromHours(1));
        gate.Begin();
        gate.SetRunning(true);
        var waiter = WaitOn(gate);
        Assert.False(waiter.Wait(Held));
        gate.SetRunning(false);
        Assert.True(waiter.Wait(Released));
        Assert.False(gate.InBackground);
        Assert.False(gate.BackgroundSpent(TimeSpan.Zero));
    }

    [Fact]
    public void HoldingTheStartKeyLetsTheGameGo()
    {
        var down = false;
        var gate = new MetalShaderPrewarmGate(disabled: false, startKeyDown: () => Volatile.Read(ref down));
        gate.Begin();
        gate.SetRunning(true);
        Assert.False(gate.TakesStartKey);
        var waiter = WaitOn(gate);
        Assert.True(SpinWait.SpinUntil(() => gate.TakesStartKey, Released));
        Assert.False(waiter.Wait(Held));
        Volatile.Write(ref down, true);
        // Not at the press: a tap in the window skips nothing.
        Assert.False(waiter.Wait(Held));
        Assert.True(waiter.Wait(Released));
        Assert.True(gate.InBackground);
        Assert.False(gate.TakesStartKey);
    }

    // The first phase's end lets its holder go; the library phase's holder still offers the key.
    [Fact]
    public void ALaterPhaseTakesTheStartKeyToo()
    {
        var gate = new MetalShaderPrewarmGate(disabled: false, startKeyDown: static () => false);
        gate.Begin();
        gate.SetRunning(true);
        var waiter = WaitOn(gate);
        Assert.True(SpinWait.SpinUntil(() => gate.TakesStartKey, Released));
        gate.SetRunning(false);
        Assert.True(waiter.Wait(Released));
        Assert.False(gate.TakesStartKey);

        gate.SetRunning(true);
        waiter = WaitOn(gate);
        Assert.True(SpinWait.SpinUntil(() => gate.TakesStartKey, Released), "the second hold takes no start key");
        gate.Cancel();
        Assert.True(waiter.Wait(Released));
    }

    [Fact]
    public void OnlyAKeyPressedAndHeldDuringTheWaitStartsTheGame()
    {
        var key = default(MetalShaderPrewarmGate.StartKey);
        static TimeSpan At(double seconds) => TimeSpan.FromSeconds(seconds);
        Assert.False(key.Update(true, At(0)));
        Assert.False(key.Update(true, At(5)));
        Assert.False(key.Update(false, At(6)));
        Assert.False(key.Update(true, At(7)));
        Assert.False(key.Update(false, At(7.5)));
        Assert.False(key.Update(true, At(8)));
        Assert.False(key.Update(true, At(8.9)));
        Assert.True(key.Update(true, At(9)));
    }

    [Theory]
    [InlineData(null, null)]
    [InlineData("", null)]
    [InlineData("1", null)]
    [InlineData("on", null)]
    [InlineData("-5", null)]
    [InlineData("0", 0)]
    [InlineData("45", 45)]
    public void TheWaitVariableIsAnOptOutOrALimit(string? value, int? seconds) =>
        Assert.Equal(seconds is { } limit ? TimeSpan.FromSeconds(limit) : null, MetalShaderPrewarmGate.WaitLimit(value));

    // Enter in the window counts; precompile-only never lets the game go, by neither way.
    [Fact]
    public void PrecompileOnlyTakesNeitherKeyNorLimit()
    {
        foreach (var (mode, takes) in new[] { (MetalPrecompileMode.Recorded, true), (MetalPrecompileMode.Exit, false) })
        {
            var gate = MetalShaderPrewarm.CreateGate(mode, takes ? null : "2");
            gate.Begin();
            gate.SetRunning(true);
            var waiter = WaitOn(gate);
            Assert.Equal(takes, SpinWait.SpinUntil(() => gate.TakesStartKey, TimeSpan.FromSeconds(3)));
            Assert.False(waiter.IsCompleted);
            gate.Cancel();
            Assert.True(waiter.Wait(Released));
        }
    }

    private static Task WaitOn(MetalShaderPrewarmGate gate) =>
        Task.Run(() => gate.Wait("test", static () => false));
}
