// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The look-ahead reads constants behind the arena write of a trusted program without waiting for it, as the worker does
/// (MetalRenderHost.ConstantBlocks.cs). It asks about pages, lines and clusters on the way, and those must not pass for reads:
/// the program would lose its trust over a word nobody used.
/// </summary>
public sealed unsafe partial class MetalClearFoldingTests
{
    private const ulong ConstantPage = CompareBase;
    private const ulong ConstantWriter = 0xE4;

    // The page's block is constant memory, a wait has found it the same behind the program, and then the program's next write
    // over all of the arena is pending.
    private static MetalCommandBlocks PendingArenaWriteOfATrustedProgram(Rig rig)
    {
        for (var word = 0UL; word < 0x2000 / 4; word++) rig.WriteBacking32(ConstantPage + word * 4, 0x77000000u + (uint)word);
        var blocks = rig.Host.ConstantBlocks;
        blocks.ProofsNeeded = 1;
        blocks.Enter(0, 1, ConstantPage, 4096);
        Assert.True(blocks.Watch(ConstantPage, ConstantPage + 16, ConstantWriter, 1, 0, waits: true));
        Assert.Null(blocks.Check(() => 1));
        Assert.True(blocks.IsTrusted(ConstantWriter));
        var writes = (MetalGpuWriteRanges)GpuWritesOfHost.GetValue(rig.Host)!;
        writes.KeepsWholeBindingsApart = writes.KeepsConstantsApart = true;
        writes.Writer = ConstantWriter;
        rig.Host.NoteGuestMemoryWrite(GuestBase, 2 << 20, MetalGpuWriteOrigin.StorageBuffer);
        writes.Writer = 0;
        return blocks;
    }

    // The store lands in the word that was read, beside it in its line, elsewhere in its page, or in the next page.
    [Theory]
    [InlineData(0x204UL, true)]
    [InlineData(0x208UL, false)]
    [InlineData(0x240UL, false)]
    [InlineData(0x900UL, false)]
    [InlineData(0x1100UL, false)]
    public void AWordReadAheadIsAllThatIsHeldAgainstTheProgram(ulong stored, bool changed)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Host.ConcurrentOwnedLines = true;
        var blocks = PendingArenaWriteOfATrustedProgram(rig);
        var assumptions = Resolve(rig.Host, () =>
        {
            Assert.True(rig.Host.TryReadGuestWord(ConstantPage + 0x204, out var word));
            Assert.Equal(0x77000081u, word);
        });
        Assert.True(((IConcurrentResolveHost)rig.Host).IsStillCurrentAcrossDispatches(assumptions));
        ((IConcurrentResolveHost)rig.Host).ReleaseAssumptions(assumptions);
        rig.WriteBacking32(ConstantPage + stored, 0x99);
        Assert.Equal(changed, blocks.Check(() => ulong.MaxValue - 1) is { Count: > 0 });
        Assert.Equal((changed ? 1L : 0L, 0L), (blocks.Checked.Changed, blocks.ChangedAround));
        Assert.Equal(changed, blocks.WhyWaited(ConstantWriter, ConstantPage + 0x204, ConstantPage + 0x208) == "place");
    }

    // Ranges near each other are asked about at once, by the look-ahead and by the worker. The store lands in one of them, or in
    // the gap between them.
    [Theory]
    [InlineData(0x204UL, true, false)]
    [InlineData(0x904UL, true, false)]
    [InlineData(0x600UL, false, false)]
    [InlineData(0x204UL, true, true)]
    [InlineData(0x904UL, true, true)]
    [InlineData(0x600UL, false, true)]
    public void TheGapBetweenComparedRangesIsNotRead(ulong stored, bool changed, bool worker)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Host.ConcurrentOwnedLines = true;
        rig.AliasAccess = true;
        var recorded = new byte[32];
        for (var word = 0; word < 8; word++)
            BitConverter.TryWriteBytes(recorded.AsSpan(word * 4), 0x77000000u + (uint)(word < 4 ? 0x80 + word : 0x240 + word - 4));
        var blocks = PendingArenaWriteOfATrustedProgram(rig);
        void Compare() =>
            Assert.True(rig.Host.TryCompareResidentGuestBytes([ConstantPage + 0x200, ConstantPage + 0x900], [16, 16], [0, 16], recorded));
        if (worker)
        {
            // For no resolution, and so with the write pending.
            Assert.False(rig.Host.TryCompareResidentGuestBytes([ConstantPage + 0x200, ConstantPage + 0x900], [16, 16], [0, 16], recorded));
            using var kept = GuestReadContext.EnterKeptStage("Pixel");
            Compare();
        }
        else
        {
            var assumptions = Resolve(rig.Host, Compare);
            Assert.True(((IConcurrentResolveHost)rig.Host).IsStillCurrentAcrossDispatches(assumptions));
            ((IConcurrentResolveHost)rig.Host).ReleaseAssumptions(assumptions);
        }

        rig.WriteBacking32(ConstantPage + stored, 0x99);
        Assert.Equal(changed, blocks.Check(() => ulong.MaxValue - 1) is { Count: > 0 });
        Assert.Equal((changed ? 1L : 0L, 0L), (blocks.Checked.Changed, blocks.ChangedAround));
    }

    // In a page that was seen to change the look-ahead gives up as before, and nothing is held against the program.
    [Fact]
    public void AConstantInAPageThatChangedIsNotReadAhead()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Host.ConcurrentOwnedLines = true;
        var blocks = PendingArenaWriteOfATrustedProgram(rig);
        blocks.WatchAhead(ConstantPage, ConstantWriter, 1, 0);
        rig.WriteBacking32(ConstantPage + 0x800, 0x99);
        Assert.Empty(blocks.Check(() => 1)!);
        ((IConcurrentResolveHost)rig.Host).ReleaseAssumptions(Resolve(rig.Host, () =>
            Assert.Throws<GpuFatal.AbandonedWorkException>(() => rig.Host.TryReadGuestWord(ConstantPage + 0x204, out _))));
        ((IConcurrentResolveHost)rig.Host).ReleaseAssumptions(Resolve(rig.Host, () => Assert.True(rig.Host.TryReadGuestWord(ConstantPage + 0x1004, out _))));
        Assert.True(blocks.IsTrusted(ConstantWriter));
    }
}
