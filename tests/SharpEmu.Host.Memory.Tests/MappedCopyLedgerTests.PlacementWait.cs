// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
using System.Reflection;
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
        public PlacementWaiter(State state, Func<bool> completed, Action<TimeSpan, int>? stillWaiting = null)
        {
            thread = new Thread(() =>
            {
                lock (state.Gate)
                {
                    Admitted = state.Ledger.WaitForAnonymousPlacement(gateEnteredOnce: true, out Refusal, stillWaiting);
                    AliasRecordedAtAdmission = state.Ledger.IsInternalAliasAddress(state.Backing.AliasBase);
                    CompletedAtAdmission = completed();
                }
            }) { IsBackground = true, Name = "placement-waiter" };
            thread.Start();
        }
        public bool Join(TimeSpan timeout) => thread.Join(timeout);
    }

    // Handshake, not a sleep: under Gate, `expected` threads are inside the ledger's wait (each
    // has released Gate there), so "has not returned" below is observed, not assumed.
    private static void AwaitPlacementWaiters(State state, int expected)
    {
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        while (true)
        {
            lock (state.Gate) if (state.Ledger.AnonymousPlacementWaiters == expected) return;
            if (System.Diagnostics.Stopwatch.GetElapsedTime(started) > PlacementDeadlock)
            {
                int now; lock (state.Gate) now = state.Ledger.AnonymousPlacementWaiters;
                Assert.Fail($"expected {expected} placement(s) inside the wait, saw {now}: a placement did not wait for the in-flight alias release");
            }
            Thread.Sleep(1);
        }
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
            Assert.Equal(0, state.Ledger.AnonymousPlacementWaits);
        }
    }

    [Fact]
    public void AnonymousPlacementWaitsForAnInFlightAliasReleaseAndIsAdmittedOnlyAfterItsRecordIsGone()
    {
        using var state = new State(); state.Backing.CloseAccess();
        lock (state.Gate) Assert.True(state.Ledger.BeginBackingRelease(state.Backing));
        var completed = false;
        var waiter = new PlacementWaiter(state, () => completed);
        AwaitPlacementWaiters(state, 1);
        Assert.False(waiter.Join(TimeSpan.Zero), "placement returned while the alias release was in flight");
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
        lock (state.Gate)
        {
            Assert.Equal(0, state.Ledger.AnonymousPlacementRefusals);
            Assert.Equal(1, state.Ledger.AnonymousPlacementWaits);
            Assert.Equal(0, state.Ledger.AnonymousPlacementWaiters);
        }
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
        AwaitPlacementWaiters(state, 1);
        long entries;
        lock (state.Gate) { entries = state.Ledger.AnonymousPlacementWaitEntries; state.Ledger.CompleteBackingAliasRelease(state.Backing, true); }
        // Woken by the first outcome, it must enter the wait again for the second: observed by
        // a new wait entry with the waiter inside the wait, not by timing.
        var reentered = System.Diagnostics.Stopwatch.GetTimestamp();
        while (true)
        {
            lock (state.Gate)
                if (state.Ledger.AnonymousPlacementWaitEntries > entries && state.Ledger.AnonymousPlacementWaiters == 1) break;
            if (waiter.Join(TimeSpan.Zero)) Assert.Fail("placement was admitted with another alias release still in flight");
            if (System.Diagnostics.Stopwatch.GetElapsedTime(reentered) > PlacementDeadlock) Assert.Fail("the woken placement never waited again");
            Thread.Sleep(1);
        }
        Assert.False(waiter.Join(TimeSpan.Zero), "placement was admitted with another alias release still in flight");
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
        AwaitPlacementWaiters(state, 1);
        Assert.False(waiter.Join(TimeSpan.Zero), "placement returned while the alias release was in flight");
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

    // A leaked in-flight count must be loud, not a silent hang, and must not be turned into
    // either a refusal or an admission: the waiter reports at stalls 1, 2, 4 ... and keeps waiting.
    [Fact]
    public void AnAliasReleaseThatNeverCompletesIsReportedRepeatedlyWhileThePlacementKeepsWaiting()
    {
        using var state = new State(); state.Backing.CloseAccess();
        typeof(HostMappedCopyLedger).GetField("stallReportInterval", BindingFlags.Instance | BindingFlags.NonPublic)!
            .SetValue(state.Ledger, TimeSpan.FromMilliseconds(20));
        lock (state.Gate) Assert.True(state.Ledger.BeginBackingRelease(state.Backing));
        var reports = new List<(TimeSpan Waited, int InFlight)>();
        var completed = false;
        var waiter = new PlacementWaiter(state, () => completed, (waited, inFlight) => reports.Add((waited, inFlight)));
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        while (true)
        {
            lock (state.Gate) if (reports.Count >= 3) break;
            if (System.Diagnostics.Stopwatch.GetElapsedTime(started) > PlacementDeadlock)
                Assert.Fail($"the stalled placement reported {reports.Count} time(s) in {PlacementDeadlock}");
            Thread.Sleep(5);
        }
        Assert.False(waiter.Join(TimeSpan.Zero), "a stalled placement stopped waiting without an alias outcome");
        lock (state.Gate)
        {
            Assert.All(reports, report => Assert.Equal(1, report.InFlight));
            for (var index = 1; index < reports.Count; index++) Assert.True(reports[index].Waited > reports[index - 1].Waited);
            Assert.True(reports[0].Waited >= TimeSpan.FromMilliseconds(15), $"first report after {reports[0].Waited}");
            Assert.Equal(0, state.Ledger.AnonymousPlacementRefusals);
            completed = true;
            state.Ledger.CompleteBackingAliasRelease(state.Backing, true);
        }
        if (!waiter.Join(PlacementDeadlock)) Assert.Fail("placement waiter deadlocked after the stalled release completed");
        Assert.True(waiter.Admitted);
        Assert.True(waiter.CompletedAtAdmission);
    }

    // The stall report must not depend on how a wait slice ends: unrelated releases completing
    // faster than the report interval (each PulseAll wakes the waiter) must not hide one that
    // never completes.
    [Fact]
    public void ALeakedAliasReleaseIsReportedWhileUnrelatedReleasesKeepCompleting()
    {
        using var state = new State(); using var other = new State();
        state.Backing.CloseAccess();
        typeof(HostMappedCopyLedger).GetField("stallReportInterval", BindingFlags.Instance | BindingFlags.NonPublic)!
            .SetValue(state.Ledger, TimeSpan.FromMilliseconds(40));
        lock (state.Gate) Assert.True(state.Ledger.BeginBackingRelease(state.Backing)); // never completed: the leak
        var reports = new List<(TimeSpan Waited, int InFlight)>();
        var completed = false;
        var waiter = new PlacementWaiter(state, () => completed, (waited, inFlight) => reports.Add((waited, inFlight)));
        AwaitPlacementWaiters(state, 1);
        var stop = 0; var unrelated = 0; Exception? churnError = null;
        var churn = new Thread(() =>
        {
            try
            {
                // Fresh backing objects over the other State's pinned bytes, released one after another.
                while (Volatile.Read(ref stop) == 0)
                {
                    var backing = new HostBackingObject(other.Backing.AliasBase, State.Page * 2, State.Page, _ => new(HostBackingReleaseStatus.Released));
                    lock (state.Gate) state.Ledger.RegisterBacking(backing);
                    backing.CloseAccess();
                    lock (state.Gate) Assert.True(state.Ledger.BeginBackingRelease(backing));
                    lock (state.Gate) state.Ledger.CompleteBackingAliasRelease(backing, true); // PulseAll
                    Interlocked.Increment(ref unrelated);
                    GcSafePoint.Poll();
                    Thread.Sleep(2);
                }
            }
            catch (Exception error) { churnError = error; }
        }) { IsBackground = true, Name = "unrelated-releases" };
        churn.Start();
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        try
        {
            while (true)
            {
                lock (state.Gate) if (reports.Count >= 3) break;
                if (churnError is not null) throw new InvalidOperationException("unrelated releases failed", churnError);
                if (System.Diagnostics.Stopwatch.GetElapsedTime(started) > PlacementDeadlock)
                    Assert.Fail($"{reports.Count} stall report(s) in {PlacementDeadlock} while {Volatile.Read(ref unrelated)} unrelated releases completed");
                Thread.Sleep(5);
            }
        }
        finally { Volatile.Write(ref stop, 1); if (!churn.Join(PlacementDeadlock)) Assert.Fail("unrelated release thread did not stop"); }
        Assert.Null(churnError);
        Assert.True(Volatile.Read(ref unrelated) >= reports.Count, "the unrelated releases did not run between the reports");
        Assert.False(waiter.Join(TimeSpan.Zero), "a placement stopped waiting while a release was still in flight");
        lock (state.Gate)
        {
            Assert.All(reports, report => Assert.Equal(1, report.InFlight));
            for (var index = 1; index < reports.Count; index++) Assert.True(reports[index].Waited > reports[index - 1].Waited);
            Assert.Equal(0, state.Ledger.AnonymousPlacementRefusals);
            completed = true;
            state.Ledger.CompleteBackingAliasRelease(state.Backing, true);
        }
        if (!waiter.Join(PlacementDeadlock)) Assert.Fail("placement waiter deadlocked after the leaked release completed");
        Assert.True(waiter.Admitted);
        Assert.True(waiter.CompletedAtAdmission);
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
