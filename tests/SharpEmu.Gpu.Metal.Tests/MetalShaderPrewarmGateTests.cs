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

    private static Task WaitOn(MetalShaderPrewarmGate gate) =>
        Task.Run(() => gate.Wait("test", static () => false));
}
