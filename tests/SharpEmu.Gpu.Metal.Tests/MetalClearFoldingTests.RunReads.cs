// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A resolution ahead of the worker reads the descriptor runs of a level in one call (MaterializationProgram.ILevelReader.TryRuns,
/// SHARPEMU_METAL_V2_RESOLVE_RUN_READS): the words, the runs it leaves, and what it notes for the check at the take are those of a
/// resident read of each run.
/// </summary>
public sealed unsafe partial class MetalClearFoldingTests
{
    public enum RunOwner
    {
        None,
        BesideInPage,
        BesideInLine,
        OverARun,
        CommandProcessor,
        Label,
        Image,
        Unmapped,
        ViewEdge,
        NoAlias,
    }

    private sealed class EveryRunOwnerAttribute : Xunit.Sdk.DataAttribute
    {
        public override IEnumerable<object[]> GetData(System.Reflection.MethodInfo testMethod) =>
            Enum.GetValues<RunOwner>().Select(owner => new object[] { owner });
    }

    private static (ulong Address, int Words)[] RunsOwnedBy(Rig rig, RunOwner owner)
    {
        var host = rig.Host;
        var last = LevelRuns[^1].Address;
        switch (owner)
        {
            case RunOwner.BesideInPage:
                host.NoteGuestMemoryWrite(last + 0x800, 16, MetalGpuWriteOrigin.StorageBuffer);
                break;
            case RunOwner.BesideInLine:
                host.NoteGuestMemoryWrite(last + 8 * sizeof(uint), sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
                break;
            case RunOwner.OverARun:
                host.NoteGuestMemoryWrite(last + 7 * sizeof(uint), sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
                break;
            case RunOwner.CommandProcessor:
                host.RecordCommandProcessorWrite(last + 8, BitConverter.GetBytes(0xC0FFEE11u), "WRITE_DATA");
                break;
            case RunOwner.Label:
                host.LabelOverlayEnabled = true;
                host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write32, 1, last + 8, 0x1234));
                break;
            case RunOwner.Image:
                using (host.BeginPreparation())
                {
                    var target = rig.Target(TargetAddress);
                    host.BeginRendering(Rig.PassOver(((IRenderHost)host).AcquireColorAttachment(in target).View));
                    host.EndRendering();
                }

                return [.. LevelRuns[..^1], (TargetAddress + 64, 8)];
            case RunOwner.Unmapped:
                return [.. LevelRuns[..^1], (GuestBase + Backing.Size - 4, 2)];
            case RunOwner.ViewEdge:
                rig.ViewBoundary = last + 16;
                break;
            case RunOwner.NoAlias:
                rig.AliasAccess = false;
                break;
        }

        return LevelRuns;
    }

    [Theory]
    [EveryRunOwner]
    public void ARunReadNotesAndAnswersWhatAResidentReadOfEachRunDoes(RunOwner owner)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        FillLevels(rig);
        var host = rig.Host;
        var runs = RunsOwnedBy(rig, owner);

        var one = new LevelRequest(runs);
        ulong refused = 0;
        var oneByOne = (MetalRenderHost.ConcurrentAssumptions)Resolve(host, () =>
        {
            for (var index = 0; index < runs.Length; index++)
            {
                var run = one.Runs[index];
                var bytes = new byte[run.Bytes];
                if (run.Bytes == sizeof(uint) || !host.TryReadResidentGuestBytes(one.Addresses[run.Start], bytes, clean: false))
                {
                    refused |= 1UL << index;
                    continue;
                }

                MaterializationProgram.StoreRun(in run, bytes, one.Targets, one.Offsets, one.Values, one.Valid);
            }
        });

        var level = new LevelRequest(runs);
        ulong left = 0;
        var grouped = (MetalRenderHost.ConcurrentAssumptions)Resolve(host, () => Assert.True(level.ReadRuns(host, out left)));

        Assert.Equal(refused, left);
        // The single word, and the last run where something owns it or it is not there.
        var expected = 1UL << 2 | (owner is RunOwner.OverARun or RunOwner.CommandProcessor or RunOwner.Label or RunOwner.Image or RunOwner.Unmapped
            ? 1UL << (runs.Length - 1) : 0);
        Assert.Equal(expected, left);
        Assert.Equal(one.Values, level.Values);
        Assert.Equal(one.Valid, level.Valid);
        Assert.NotEmpty(grouped.Answers);
        Assert.Equal(oneByOne.Answers, grouped.Answers);
        Assert.Equal(oneByOne.ReliesOnOwned, grouped.ReliesOnOwned);
        Assert.Equal(oneByOne.OwnedLapsesUnseen, grouped.OwnedLapsesUnseen);
        foreach (var (query, address, size, _) in oneByOne.Answers)
        {
            Assert.Equal(oneByOne.BlocksRead(query, address, size, out var shift), grouped.BlocksRead(query, address, size, out var groupedShift));
            Assert.Equal(shift, groupedShift);
        }
    }

    // A store over any word a run read refuses the take, whether it is pending or has landed; one in a part of the page no run
    // read does not.
    [Theory]
    [InlineData(0x400UL, false)]
    [InlineData(0x40CUL, false)]
    [InlineData(0x4F8UL, false)]
    [InlineData(0x514UL, false)]
    [InlineData(0x20000UL, false)]
    [InlineData(0x2001CUL, false)]
    [InlineData(0x600UL, true)]
    [InlineData(0x20040UL, true)]
    public void AStoreOverARunReadWithItsLevelRefusesTheTake(ulong offset, bool taken)
    {
        if (!RequireDevice()) return;
        using var scope = new TakeReadsScope(1);
        foreach (var retired in new[] { false, true })
        {
            using var rig = new Rig(Device.Value);
            FillLevels(rig);
            var assumptions = Resolve(rig.Host, () => Assert.True(new LevelRequest(LevelRuns).ReadRuns(rig.Host, out _)));
            Assert.Equal(taken, TakenAfterWrite(rig.Host, assumptions, LevelBase + offset, sizeof(uint), retired));
        }
    }

    public enum RunRefusal
    {
        Worker,
        TooManyRuns,
        SwitchedOff,
    }

    [Theory]
    [InlineData(RunRefusal.Worker)]
    [InlineData(RunRefusal.TooManyRuns)]
    [InlineData(RunRefusal.SwitchedOff)]
    public void ALevelNotReadInOneCallIsLeftAsItWas(RunRefusal refusal)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        FillLevels(rig);
        var level = new LevelRequest(refusal == RunRefusal.TooManyRuns
            ? [.. Enumerable.Range(0, MetalRenderHost.MaxGroupedRuns + 1).Select(index => (LevelBase + (ulong)index * 16, 2))]
            : LevelRuns);
        var configured = LiveSwitches.ResolveRunReads.Value;
        try
        {
            LiveSwitches.ResolveRunReads.SetNow(refusal == RunRefusal.SwitchedOff ? 0 : 1);
            if (refusal == RunRefusal.Worker)
            {
                Assert.False(level.ReadRuns(rig.Host, out _));
            }
            else
            {
                var assumptions = (MetalRenderHost.ConcurrentAssumptions)Resolve(rig.Host, () => Assert.False(level.ReadRuns(rig.Host, out _)));
                Assert.Empty(assumptions.Answers);
            }
        }
        finally
        {
            LiveSwitches.ResolveRunReads.SetNow(configured);
        }

        level.AssertUntouched();
    }
}
