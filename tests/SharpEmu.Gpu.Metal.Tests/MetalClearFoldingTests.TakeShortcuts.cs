// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// Two shortcuts of the worker's take check (MetalRenderHost.IsConcurrentResolveStillCurrent):
//  - TakeOwnedShortcut: a resolution whose only owned answers are pending GPU writes' is current while no ownership
//    version and not the completed serial moved, without re-testing each answer; once the write completes it is not.
//  - TakeWriteLogLines: the GPU write log is tested against the 256-byte lines a clean page answer's reads touched, so a
//    write elsewhere in the page leaves the take current and a write over a line read refuses it.
public sealed unsafe partial class MetalClearFoldingTests
{
    // A branch write guard's read of a word a pending GPU write owns: refused, with the owned answer recorded.
    private static object ResolveRefusedGuardRead(MetalRenderHost host, ulong word = PredicateWord)
    {
        using var reads = SharpEmu.ShaderCompiler.Resources.ResourceBranchWriteGuard.EnterReads();
        var concurrent = (IConcurrentResolveHost)host;
        concurrent.BeginConcurrentResolve();
        object ended;
        try
        {
            Assert.False(host.TryReadCleanGuestWord(word, out _));
        }
        finally
        {
            ended = concurrent.EndConcurrentResolve();
        }

        return ended;
    }

    private static void WithShortcuts(MetalRenderHost.OwnedShortcutMode owned, MetalRenderHost.OwnedShortcutMode lines, Action action)
    {
        var savedOwned = MetalRenderHost.TakeOwnedShortcut;
        var savedLines = MetalRenderHost.TakeWriteLogLines;
        var savedGuard = MetalRenderHost.GuardReadsRefusePending;
        LiveSwitches.TakeOwnedShortcut.SetNow((int)owned);
        LiveSwitches.TakeWriteLogLines.SetNow((int)lines);
        MetalRenderHost.GuardReadsRefusePending = true;
        try
        {
            action();
        }
        finally
        {
            LiveSwitches.TakeOwnedShortcut.SetNow((int)savedOwned);
            LiveSwitches.TakeWriteLogLines.SetNow((int)savedLines);
            MetalRenderHost.GuardReadsRefusePending = savedGuard;
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void AnOwnedGpuWriteAnswerStandsWithoutARetestWhileNoVersionNorTheSerialMoved(int modeValue)
    {
        if (!RequireDevice()) return;
        var mode = (MetalRenderHost.OwnedShortcutMode)modeValue;
        WithShortcuts(mode, MetalRenderHost.OwnedShortcutMode.On, () =>
        {
            using var rig = new Rig(Device.Value);
            var host = rig.Host;
            rig.WriteBacking32(PredicateWord, 0x1234);
            host.NoteGuestMemoryWrite(PredicateWord, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
            var assumptions = ResolveRefusedGuardRead(host);
            var concurrent = (IConcurrentResolveHost)host;
            try
            {
                var typed = (MetalRenderHost.ConcurrentAssumptions)assumptions;
                Assert.True(typed.ReliesOnOwned);
                Assert.False(typed.OwnedLapsesUnseen, "a pending GPU write read from the records whole");
                _ = host.FormatTakeRecheckCounters();

                Assert.True(concurrent.IsStillCurrent(assumptions), "the refusal stands while the write is pending");
                var counters = host.FormatTakeRecheckCounters();
                var shortcut = mode != MetalRenderHost.OwnedShortcutMode.Off;
                Assert.Contains(shortcut ? "owned=0,owned_equal=1," : "owned=1,owned_equal=0,", counters);
                Assert.Equal(mode == MetalRenderHost.OwnedShortcutMode.Verify, concurrent.TakeVerifies(assumptions));
            }
            finally
            {
                concurrent.ReleaseAssumptions(assumptions);
            }
        });
    }

    // The regression the serial guards: the GPU completes the write's submission and nothing on the worker moves an
    // ownership version (no wait, no clear); the owned answer reads clean now, so the take must re-test and refuse.
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void AnOwnedGpuWriteAnswerIsRetestedOnceTheGpuCompletedTheWrite(int modeValue)
    {
        if (!RequireDevice()) return;
        var mode = (MetalRenderHost.OwnedShortcutMode)modeValue;
        WithShortcuts(mode, MetalRenderHost.OwnedShortcutMode.On, () =>
        {
            using var rig = new Rig(Device.Value);
            var host = rig.Host;
            rig.WriteBacking32(PredicateWord, 0x1234);
            host.NoteGuestMemoryWrite(PredicateWord, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
            var serial = host.SubmissionSerial;
            var assumptions = ResolveRefusedGuardRead(host);
            var concurrent = (IConcurrentResolveHost)host;
            try
            {
                var versions = host.OwnershipVersionsForTests;
                host.FlushCommandBuffer();
                var deadline = System.Diagnostics.Stopwatch.StartNew();
                while (host.CompletedSerial < serial && deadline.ElapsedMilliseconds < 5000)
                {
                    Thread.Sleep(1);
                }

                Assert.True(host.CompletedSerial >= serial, "the GPU completed the write's submission");
                Assert.Equal(versions, host.OwnershipVersionsForTests);
                _ = host.FormatTakeRecheckCounters();

                Assert.False(concurrent.IsStillCurrent(assumptions), "the refused word reads clean now");
                Assert.Contains("owned_equal=0,", host.FormatTakeRecheckCounters());
            }
            finally
            {
                concurrent.ReleaseAssumptions(assumptions);
            }
        });
    }

    [Theory]
    [InlineData(0, 0x800, false)]
    [InlineData(1, 0x800, true)]
    [InlineData(2, 0x800, true)]
    [InlineData(1, 0x40, false)]
    [InlineData(1, 0xF0, false)]
    [InlineData(1, 0x100, true)]
    public void AWriteLoggedInTheReadPageIsTestedAgainstTheLinesRead(int modeValue, int offset, bool current)
    {
        if (!RequireDevice()) return;
        var mode = (MetalRenderHost.OwnedShortcutMode)modeValue;
        WithShortcuts(MetalRenderHost.OwnedShortcutMode.On, mode, () =>
        {
            using var rig = new Rig(Device.Value);
            var host = rig.Host;
            rig.WriteBacking32(PredicateWord, 0x2222_2222);
            var assumptions = ResolveCleanPredicate(host);
            var concurrent = (IConcurrentResolveHost)host;
            try
            {
                var typed = (MetalRenderHost.ConcurrentAssumptions)assumptions;
                Assert.Equal((ushort)1, typed.ReadLines(PredicateWord & ~0xFFFUL));
                _ = host.FormatTakeRecheckCounters();
                // The word read is line 0 of its page; a write at +0x100 starts line 1, one at +0xF0 still touches line 0.
                host.NoteGuestMemoryWrite(PredicateWord + (ulong)offset, 0x10, MetalGpuWriteOrigin.StorageBuffer);

                Assert.Equal(current, concurrent.IsStillCurrent(assumptions));
                var counters = host.FormatTakeRecheckCounters();
                Assert.Contains(current ? "write_log_lines_excused=1," : "write_log_lines_excused=0,", counters);
                Assert.Equal(current && mode == MetalRenderHost.OwnedShortcutMode.Verify, concurrent.TakeVerifies(assumptions));
            }
            finally
            {
                concurrent.ReleaseAssumptions(assumptions);
            }
        });
    }

    // The lines a read marks: every line it touches; a page with none noted answers null (the take then counts the whole
    // page as read); a range that leaves its page marks every page it touches whole.
    [Fact]
    public void AReadMarksEveryLineItTouches()
    {
        var assumptions = new MetalRenderHost.ConcurrentAssumptions(default, static () => 0);
        Assert.Null(assumptions.ReadLines(0x10000));
        assumptions.NoteRead(0x10000 + 0x7FC, 8);
        Assert.Equal((ushort)0b1_1000_0000, assumptions.ReadLines(0x10000));
        assumptions.NoteRead(0x10000 + 0xFFC, 4);
        Assert.Equal((ushort)0b1000_0001_1000_0000, assumptions.ReadLines(0x10000));
        assumptions.NoteRead(0x11000 + 0xFFC, 8);
        Assert.Equal(ushort.MaxValue, assumptions.ReadLines(0x11000));
        Assert.Equal(ushort.MaxValue, assumptions.ReadLines(0x12000));
    }

    // The owned shortcut trusts an owned answer only from a scope whose tests shared one completed serial: an owned
    // answer recorded unscoped, or before the serial was read, turns it off (OwnedLapsesUnseen), and a clean one does not.
    [Fact]
    public void AnOwnedAnswerOutsideOneScopedSerialTurnsTheOwnedShortcutOff()
    {
        var unscoped = new MetalRenderHost.ConcurrentAssumptions(default, static () => 7);
        unscoped.Scoped = false;
        _ = unscoped.Serial();
        unscoped.Record(MetalRenderHost.ConcurrentQuery.Word, 0x1000, 4, owned: false);
        Assert.False(unscoped.OwnedLapsesUnseen, "a clean answer");
        unscoped.Record(MetalRenderHost.ConcurrentQuery.Word, 0x2000, 4, owned: true);
        Assert.True(unscoped.OwnedLapsesUnseen, "owned, unscoped");

        var unread = new MetalRenderHost.ConcurrentAssumptions(default, static () => 7);
        unread.Scoped = true;
        unread.Record(MetalRenderHost.ConcurrentQuery.Word, 0x2000, 4, owned: true);
        Assert.True(unread.OwnedLapsesUnseen, "owned, scoped, the serial never read");

        var scoped = new MetalRenderHost.ConcurrentAssumptions(default, static () => 7);
        scoped.Scoped = true;
        _ = scoped.Serial();
        scoped.Record(MetalRenderHost.ConcurrentQuery.Word, 0x2000, 4, owned: true);
        Assert.False(scoped.OwnedLapsesUnseen, "owned, under one scoped serial");
    }

    // An owned answer whose owner is not a pending GPU write record (a command-processor overlay entry, a label overlay
    // entry, a GPU-modified image) can lapse with no ownership version and no completed serial moving (an overlay entry
    // released when its bytes land, an image published), so it turns the owned shortcut off: the take re-tests the
    // answer (owned_equal=0) instead of trusting it. Each owner is the only one of the word: no GPU write record.
    [Theory]
    [InlineData("cp")]
    [InlineData("label")]
    [InlineData("image")]
    public void AnOwnedAnswerFromAnOwnerOtherThanAGpuWriteRecordIsRetested(string owner)
    {
        if (!RequireDevice()) return;
        WithShortcuts(MetalRenderHost.OwnedShortcutMode.On, MetalRenderHost.OwnedShortcutMode.On, () =>
        {
            using var rig = new Rig(Device.Value);
            var host = rig.Host;
            var word = owner == "image" ? TargetAddress + 0x40 : PredicateWord;
            rig.WriteBacking32(word, 0x1234);
            object? held = null;
            if (owner == "image")
            {
                var request = Rig.Request(TargetAddress, ImageRole.Texture);
                host.ImageCache.MarkGpuWritten(host.ImageCache.FindImage(ref request));
                Assert.True(host.ImageCache.HasGpuModifiedImageBytes(word, sizeof(uint)));
            }
            else
            {
                held = host.HoldOverlayBytesForTest(owner == "label", word, BitConverter.GetBytes(0x5678u));
            }

            Assert.Equal(owner, host.ConcurrentOwnerForDiagnostics(word, sizeof(uint)));
            var assumptions = ResolveRefusedGuardRead(host, word);
            var concurrent = (IConcurrentResolveHost)host;
            try
            {
                var typed = (MetalRenderHost.ConcurrentAssumptions)assumptions;
                Assert.True(typed.ReliesOnOwned);
                Assert.True(typed.OwnedLapsesUnseen, $"a {owner} owner can lapse unseen");
                _ = host.FormatTakeRecheckCounters();
                Assert.True(concurrent.IsStillCurrent(assumptions), "the refusal stands while the owner holds the word");
                Assert.Contains("owned=1,owned_equal=0,", host.FormatTakeRecheckCounters());
                // A verify path's second ask (race or hole) answers the same and counts nothing.
                Assert.True(concurrent.StillHoldsUncounted(assumptions));
                Assert.Contains("owned=0,owned_equal=0,", host.FormatTakeRecheckCounters());
            }
            finally
            {
                concurrent.ReleaseAssumptions(assumptions);
                if (held is not null)
                {
                    host.ReleaseOverlayBytesForTest(owner == "label", held);
                }
            }
        });
    }

    // The same through the host: with ConcurrentScopedSerial off, a pending GPU write's owned answer does not take the
    // shortcut; the take re-tests it.
    [Fact]
    public void WithoutAScopedSerialAnOwnedGpuWriteAnswerIsRetested()
    {
        if (!RequireDevice()) return;
        WithShortcuts(MetalRenderHost.OwnedShortcutMode.On, MetalRenderHost.OwnedShortcutMode.On, () =>
        {
            using var rig = new Rig(Device.Value);
            var host = rig.Host;
            host.ConcurrentScopedSerial = false;
            rig.WriteBacking32(PredicateWord, 0x1234);
            host.NoteGuestMemoryWrite(PredicateWord, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
            var assumptions = ResolveRefusedGuardRead(host);
            var concurrent = (IConcurrentResolveHost)host;
            try
            {
                var typed = (MetalRenderHost.ConcurrentAssumptions)assumptions;
                Assert.True(typed.ReliesOnOwned);
                Assert.True(typed.OwnedLapsesUnseen, "owned answers outside one scoped serial");
                _ = host.FormatTakeRecheckCounters();
                Assert.True(concurrent.IsStillCurrent(assumptions), "the refusal stands while the write is pending");
                Assert.Contains("owned=1,owned_equal=0,", host.FormatTakeRecheckCounters());
            }
            finally
            {
                concurrent.ReleaseAssumptions(assumptions);
            }
        });
    }
}
