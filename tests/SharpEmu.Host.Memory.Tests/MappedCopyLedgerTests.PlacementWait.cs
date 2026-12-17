// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Host.Memory.Tests;

// A kernel-chosen placement waits out an in-flight alias unmap instead of failing, is
// never admitted while the alias record is still there, and refuses (counted) only for an
// unknown alias outcome or a nested gate holder. Managed only: no provider or syscalls.
public sealed unsafe partial class MappedCopyLedgerTests
{
    private static readonly TimeSpan PlacementDeadlock = TimeSpan.FromSeconds(10);

    private sealed class PlacementWaiter
    {
        private readonly Thread thread;
        public bool Admitted;
        public AnonymousPlacementRefusal Refusal = (AnonymousPlacementRefusal)(-1);
        public bool AliasRecordedAtAdmission;
        public bool CompletedAtAdmission;
        public PlacementWaiter(State state, Func<bool> completed)
        {
            thread = new Thread(() =>
            {
                lock (state.Gate)
                {
                    Admitted = state.Ledger.WaitForAnonymousPlacement(gateEnteredOnce: true, out Refusal);
                    AliasRecordedAtAdmission = state.Ledger.IsInternalAliasAddress(state.Backing.AliasBase);
                    CompletedAtAdmission = completed();
                }
            }) { IsBackground = true, Name = "placement-waiter" };
            thread.Start();
        }
        public bool Join(TimeSpan timeout) => thread.Join(timeout);
    }

    [Fact]
    public void AnonymousPlacementWithNoAliasReleaseInFlightIsAdmittedAtOnce()
    {
        using var state = new State();
        lock (state.Gate)
        {
            Assert.True(state.Ledger.WaitForAnonymousPlacement(gateEnteredOnce: true, out var refusal));
            Assert.Equal(AnonymousPlacementRefusal.None, refusal);
            Assert.True(state.Ledger.WaitForAnonymousPlacement(gateEnteredOnce: false, out refusal));
            Assert.Equal(0, state.Ledger.AnonymousPlacementRefusals);
        }
    }

    [Fact]
    public void AnonymousPlacementWaitsForAnInFlightAliasReleaseAndIsAdmittedOnlyAfterItsRecordIsGone()
    {
        using var state = new State(); state.Backing.CloseAccess();
        lock (state.Gate) Assert.True(state.Ledger.BeginBackingRelease(state.Backing));
        var completed = false;
        var waiter = new PlacementWaiter(state, () => completed);
        // Still pending: the waiter must not return, neither admitted nor refused.
        Assert.False(waiter.Join(TimeSpan.FromMilliseconds(300)), "placement did not wait for the in-flight alias release");
        lock (state.Gate)
        {
            Assert.False(state.Ledger.CanMakeAnonymousPlacement());
            completed = true;
            state.Ledger.CompleteBackingAliasRelease(state.Backing, true);
        }
        if (!waiter.Join(PlacementDeadlock)) Assert.Fail("placement waiter deadlocked after the alias release completed");
        Assert.True(waiter.Admitted);
        Assert.Equal(AnonymousPlacementRefusal.None, waiter.Refusal);
        Assert.True(waiter.CompletedAtAdmission);
        Assert.False(waiter.AliasRecordedAtAdmission);
        lock (state.Gate) Assert.Equal(0, state.Ledger.AnonymousPlacementRefusals);
    }

    [Fact]
    public void AnonymousPlacementWaitingOnTwoReleasesIsAdmittedOnlyAfterBoth()
    {
        using var state = new State(); using var other = new State();
        lock (state.Gate) state.Ledger.RegisterBacking(other.Backing);
        state.Backing.CloseAccess(); other.Backing.CloseAccess();
        lock (state.Gate)
        {
            Assert.True(state.Ledger.BeginBackingRelease(state.Backing));
            Assert.True(state.Ledger.BeginBackingRelease(other.Backing));
        }
        var completed = false;
        var waiter = new PlacementWaiter(state, () => completed);
        lock (state.Gate) state.Ledger.CompleteBackingAliasRelease(state.Backing, true);
        Assert.False(waiter.Join(TimeSpan.FromMilliseconds(300)), "placement was admitted with another alias release still in flight");
        lock (state.Gate) { completed = true; state.Ledger.CompleteBackingAliasRelease(other.Backing, true); }
        if (!waiter.Join(PlacementDeadlock)) Assert.Fail("placement waiter deadlocked after both alias releases completed");
        Assert.True(waiter.Admitted);
        Assert.True(waiter.CompletedAtAdmission);
    }

    [Fact]
    public void AnonymousPlacementWaitingOnAReleaseWithAnUnknownOutcomeIsRefusedAndCounted()
    {
        using var state = new State(); state.Backing.CloseAccess();
        lock (state.Gate) Assert.True(state.Ledger.BeginBackingRelease(state.Backing));
        var completed = false;
        var waiter = new PlacementWaiter(state, () => completed);
        Assert.False(waiter.Join(TimeSpan.FromMilliseconds(300)), "placement did not wait for the in-flight alias release");
        lock (state.Gate) { completed = true; state.Ledger.CompleteBackingAliasRelease(state.Backing, false); }
        if (!waiter.Join(PlacementDeadlock)) Assert.Fail("placement waiter deadlocked after an unknown alias outcome");
        Assert.False(waiter.Admitted);
        Assert.Equal(AnonymousPlacementRefusal.UnknownAliasOutcome, waiter.Refusal);
        lock (state.Gate)
        {
            Assert.Equal(1, state.Ledger.AnonymousPlacementRefusals);
            // Sticky: a later placement is refused at once, never waits.
            Assert.False(state.Ledger.WaitForAnonymousPlacement(gateEnteredOnce: true, out var refusal));
            Assert.Equal(AnonymousPlacementRefusal.UnknownAliasOutcome, refusal);
            Assert.Equal(2, state.Ledger.AnonymousPlacementRefusals);
        }
    }

    [Fact]
    public void AnonymousPlacementUnderANestedGateIsRefusedAndCountedInsteadOfWaiting()
    {
        using var state = new State(); state.Backing.CloseAccess();
        lock (state.Gate)
        {
            Assert.True(state.Ledger.BeginBackingRelease(state.Backing));
            var start = System.Diagnostics.Stopwatch.GetTimestamp();
            lock (state.Gate)
            {
                Assert.False(state.Ledger.WaitForAnonymousPlacement(gateEnteredOnce: false, out var refusal));
                Assert.Equal(AnonymousPlacementRefusal.NestedGateDuringAliasRelease, refusal);
            }
            Assert.True(System.Diagnostics.Stopwatch.GetElapsedTime(start) < TimeSpan.FromSeconds(5));
            Assert.Equal(1, state.Ledger.AnonymousPlacementRefusals);
            state.Ledger.CompleteBackingAliasRelease(state.Backing, true);
            Assert.True(state.Ledger.WaitForAnonymousPlacement(gateEnteredOnce: false, out _));
        }
    }

    [Fact]
    public void AnonymousPlacementWaitRequiresTheGate()
    {
        using var state = new State();
        Assert.Throws<InvalidOperationException>(() => state.Ledger.WaitForAnonymousPlacement(true, out _));
    }
}
