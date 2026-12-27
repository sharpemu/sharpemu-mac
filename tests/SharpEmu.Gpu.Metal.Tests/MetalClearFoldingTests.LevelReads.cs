// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The grouped reads of a materialization program (MaterializationProgram.ILevelReader): a level answers what reading each
/// of its words answers, and refuses, with every register as it was, where one of them would not come straight from memory.
/// </summary>
public sealed unsafe partial class MetalClearFoldingTests
{
    private const ulong LevelBase = GuestBase + 0xA0000;
    private const ulong Untouched = 0xDEAD_DEAD_DEAD_DEADUL;

    // Two tables in one cluster, a single word before them, and a table far enough off to be a cluster of its own.
    private static readonly (ulong Address, int Words)[] LevelRuns =
        [(LevelBase + 0x400, 4), (LevelBase + 0x4F8, 8), (LevelBase + 0x3C, 1), (LevelBase + 0x20000, 8)];

    private sealed class LevelRequest
    {
        public readonly MaterializationProgram.WordRun[] Runs;
        public readonly ulong[] Addresses;
        public readonly int[] Targets;
        public readonly int[] Offsets;
        public readonly ulong[] Values;
        public readonly bool[] Valid;

        public LevelRequest(params (ulong Address, int Words)[] runs)
        {
            var count = runs.Sum(run => run.Words);
            Runs = new MaterializationProgram.WordRun[runs.Length];
            // Only a run's first address is promised.
            Addresses = [.. Enumerable.Repeat(0xBAD0UL, count)];
            Offsets = new int[count];
            // The registers a level writes are neither in order nor together.
            Targets = [.. Enumerable.Range(0, count).Select(index => 2 * (count - index))];
            Values = [.. Enumerable.Repeat(Untouched, 2 * count + 1)];
            Valid = new bool[2 * count + 1];
            var start = 0;
            for (var index = 0; index < runs.Length; index++)
            {
                var (address, words) = runs[index];
                Runs[index] = new MaterializationProgram.WordRun(start, start + words, words * sizeof(uint));
                Addresses[start] = address;
                for (var word = 0; word < words; word++)
                {
                    Offsets[start + word] = word * sizeof(uint);
                }

                start += words;
            }
        }

        public bool Read(MetalRenderHost host) =>
            ((MaterializationProgram.ILevelReader)host).TryLevel(Runs, Addresses, Targets, Offsets, Values, Valid);

        public bool ReadRuns(MetalRenderHost host, out ulong left) =>
            ((MaterializationProgram.ILevelReader)host).TryRuns(Runs, Addresses, Targets, Offsets, Values, Valid, out left);

        public void AssertUntouched()
        {
            Assert.All(Values, value => Assert.Equal(Untouched, value));
            Assert.DoesNotContain(true, Valid);
        }

        // Every register the level names holds what a read of its word answers now; every other one is as it was.
        public void AssertReadsAsWords(MetalRenderHost host)
        {
            var written = new HashSet<int>();
            foreach (var run in Runs)
            {
                for (var word = run.Start; word < run.End; word++)
                {
                    Assert.True(host.TryReadGuestWord(Addresses[run.Start] + (uint)Offsets[word], out var expected));
                    Assert.Equal(expected, Values[Targets[word]]);
                    Assert.True(Valid[Targets[word]]);
                    written.Add(Targets[word]);
                }
            }

            for (var register = 0; register < Values.Length; register++)
            {
                if (!written.Contains(register))
                {
                    Assert.Equal(Untouched, Values[register]);
                    Assert.False(Valid[register]);
                }
            }
        }
    }

    private static void FillLevels(Rig rig)
    {
        for (var word = 0UL; word < 0x1000 / 4; word++)
        {
            rig.WriteBacking32(LevelBase + word * 4, 0x51000000u + (uint)word);
            rig.WriteBacking32(LevelBase + 0x20000 + word * 4, 0x52000000u + (uint)word);
        }

        rig.AliasAccess = true;
    }

    [Fact]
    public void ALevelReadsWhatItsWordsReadAndSeesAStoreBetweenTwoLevels()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        FillLevels(rig);
        var first = new LevelRequest(LevelRuns);
        Assert.True(first.Read(rig.Host));
        first.AssertReadsAsWords(rig.Host);

        // The guest rewrites one word of a table between two levels of the same dispatch.
        rig.WriteBacking32(LevelRuns[1].Address + 4, 0x0BADF00D);
        var second = new LevelRequest(LevelRuns);
        Assert.True(second.Read(rig.Host));
        second.AssertReadsAsWords(rig.Host);
        Assert.Contains(0x0BADF00DUL, second.Values);
        Assert.Equal((2, 2 * LevelRuns.Length, 0, 0), rig.Host.LevelReadCounters);
    }

    // A pending store, whether a cluster's gap or a run's own neighbour holds it, refuses nothing a run reads.
    [Theory]
    [InlineData(0x440UL)]
    [InlineData(0x410UL)]
    [InlineData(0x3CUL + 4)]
    public void AStorePendingBesideTheTablesDoesNotRefuseTheLevel(ulong offset)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        FillLevels(rig);
        rig.Host.NoteGuestMemoryWrite(LevelBase + offset, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
        var level = new LevelRequest(LevelRuns);
        Assert.True(level.Read(rig.Host));
        level.AssertReadsAsWords(rig.Host);
    }

    // Finding a level owned costs more than a group saves, so the next levels do not ask.
    [Fact]
    public void ARefusedLevelSendsTheNextFewToTheirWords()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        FillLevels(rig);
        rig.Host.NoteGuestMemoryWrite(LevelRuns[0].Address, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
        Assert.False(new LevelRequest(LevelRuns).Read(rig.Host));
        for (var skipped = 0; skipped < MetalRenderHost.LevelsSkippedAfterRefusal; skipped++)
        {
            var level = new LevelRequest(LevelRuns[1..]);
            Assert.False(level.Read(rig.Host));
            level.AssertUntouched();
        }

        Assert.Equal(1, rig.Host.LevelReadCounters.Refused);
        var next = new LevelRequest(LevelRuns[1..]);
        Assert.True(next.Read(rig.Host));
        next.AssertReadsAsWords(rig.Host);
    }

    public enum LevelOwner
    {
        Store,
        LastWordStore,
        CommandProcessor,
        Label,
        Image,
        Unmapped,
        ViewEdge,
        NoAlias,
        OtherThread,
        TooManyRuns,
        SwitchedOff,
    }

    [Theory]
    [EveryLevelOwner]
    public void ALevelIsRefusedWithItsRegistersAsTheyWere(LevelOwner owner)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        FillLevels(rig);
        var host = rig.Host;
        var runs = LevelRuns;
        // The last run is the one refused, after every other run has passed.
        var last = LevelRuns[^1].Address;
        var concurrent = (IConcurrentResolveHost)host;
        switch (owner)
        {
            case LevelOwner.Store:
                host.NoteGuestMemoryWrite(last, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
                break;
            case LevelOwner.LastWordStore:
                host.NoteGuestMemoryWrite(last + 7 * sizeof(uint), sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
                break;
            case LevelOwner.CommandProcessor:
                // Held behind the pass's work, so its bytes are owed and memory still holds the old ones.
                using (host.BeginPreparation())
                {
                    var target = rig.Target(TargetAddress);
                    var attachment = ((IRenderHost)host).AcquireColorAttachment(in target);
                    host.BeginRendering(Rig.PassOver(attachment.View));
                    host.RecordCommandProcessorWrite(last + 8, BitConverter.GetBytes(0xC0FFEE11u), "WRITE_DATA");
                    Assert.Equal(1, host.DeferredLabelCopyCount);
                    var owed = new LevelRequest(runs);
                    Assert.False(owed.Read(host));
                    owed.AssertUntouched();
                    host.EndRendering();
                }

                return;
            case LevelOwner.Label:
                host.LabelOverlayEnabled = true;
                host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write32, 1, last + 8, 0x1234));
                Assert.Equal(1, host.PendingLabelOverlayEntries);
                break;
            case LevelOwner.Image:
                using (host.BeginPreparation())
                {
                    var target = rig.Target(TargetAddress);
                    host.BeginRendering(Rig.PassOver(((IRenderHost)host).AcquireColorAttachment(in target).View));
                    host.EndRendering();
                }

                Assert.True(host.ImageCache.HasGpuModifiedImageBytes(TargetAddress + 64, 32));
                runs = [.. LevelRuns[..^1], (TargetAddress + 64, 8)];
                break;
            case LevelOwner.Unmapped:
                runs = [.. LevelRuns[..^1], (GuestBase + Backing.Size - 4, 2)];
                break;
            case LevelOwner.ViewEdge:
                rig.ViewBoundary = last + 16;
                break;
            case LevelOwner.NoAlias:
                rig.AliasAccess = false;
                break;
            case LevelOwner.TooManyRuns:
                runs = [.. Enumerable.Range(0, 129).Select(index => (LevelBase + (ulong)index * 8, 1))];
                break;
            case LevelOwner.SwitchedOff:
                host.LevelReads = false;
                break;
        }

        var level = new LevelRequest(runs);
        if (owner == LevelOwner.OtherThread)
        {
            concurrent.BeginConcurrentResolve();
            try
            {
                Assert.False(level.Read(host));
            }
            finally
            {
                concurrent.ReleaseAssumptions(concurrent.EndConcurrentResolve());
            }
        }
        else
        {
            Assert.False(level.Read(host));
        }

        level.AssertUntouched();
    }

    private sealed class EveryLevelOwnerAttribute : Xunit.Sdk.DataAttribute
    {
        public override IEnumerable<object[]> GetData(System.Reflection.MethodInfo testMethod) =>
            Enum.GetValues<LevelOwner>().Select(owner => new object[] { owner });
    }

    [Fact]
    public void AWriteGuardsFourWordsReadAsFourCleanReadsAndNeverWait()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        FillLevels(rig);
        var host = rig.Host;
        var reader = (MaterializationProgram.ILevelReader)host;
        var words = new uint[4];
        Assert.True(reader.TryGuard(LevelBase + 0x400, words));
        for (var word = 0; word < 4; word++)
        {
            Assert.True(host.TryReadCleanGuestWord(LevelBase + 0x400 + (ulong)word * 4, out var clean));
            Assert.Equal(clean, words[word]);
        }

        Assert.Equal(1, host.LevelReadCounters.Guards);
        Assert.False(reader.TryGuard(LevelBase + 0x400, new uint[3]));
        Assert.False(reader.TryGuard(GuestBase + Backing.Size - 8, words));

        // A store pending over the last word: refused, as the word's own guarded read is, and nobody waited for it.
        host.NoteGuestMemoryWrite(LevelBase + 0x40C, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
        var serial = host.SubmissionSerial;
        Assert.False(reader.TryGuard(LevelBase + 0x400, words));
        using (ResourceBranchWriteGuard.EnterReads())
        {
            Assert.False(host.TryReadCleanGuestWord(LevelBase + 0x40C, out _));
        }

        Assert.True(host.CompletedSerial < serial, "a guard's read waited");
        host.LevelReads = false;
        Assert.False(reader.TryGuard(LevelBase + 0x20000, words));
    }

    // A guard is skipped when every source is kept already, but only while its reads could not land anything.
    [Fact]
    public void AFullGuardIsSkippedOnlyWhileItsReadsRefusePendingWords()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var reader = (MaterializationProgram.ILevelReader)rig.Host;
        var configured = MetalRenderHost.GuardReadsRefusePending;
        try
        {
            MetalRenderHost.GuardReadsRefusePending = true;
            Assert.True(reader.CanSkipFullGuard);
            MetalRenderHost.GuardReadsRefusePending = false;
            Assert.False(reader.CanSkipFullGuard);
            MetalRenderHost.GuardReadsRefusePending = true;
            rig.Host.LevelReads = false;
            Assert.False(reader.CanSkipFullGuard);
        }
        finally
        {
            MetalRenderHost.GuardReadsRefusePending = configured;
        }
    }
}
