// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Ampr;
using Xunit;

namespace SharpEmu.Libs.Tests.Ampr;

// Which queued reads are asked for ahead of their turn, and when.
public sealed class AprReadAheadTests
{
    private const long Block = AmprExports.ReadAheadWindow.BlockBytes;

    private static (AmprExports.ReadAheadWindow Window, List<(uint File, ulong Offset, ulong Size)> Asked) Create(long blocks)
    {
        var asked = new List<(uint, ulong, ulong)>();
        return (new AmprExports.ReadAheadWindow(blocks * Block, (file, offset, size) => asked.Add((file, offset, size))), asked);
    }

    [Fact]
    public void TheReadTheWorkerIsAtIsLeftToIt()
    {
        var (window, asked) = Create(blocks: 8);
        Assert.Equal(1, window.Queue(1, 0, 0x1000));
        window.Advance();
        Assert.Empty(asked);

        window.Queue(2, 0x100, 0x1000);
        window.Queue(3, 0x200, 0x2000);
        window.Advance();
        Assert.Equal([(2u, 0x100UL, 0x1000UL), (3u, 0x200UL, 0x2000UL)], asked);
    }

    [Fact]
    public void TheWindowBoundsWhatIsAskedForAndMovesWithTheReads()
    {
        var (window, asked) = Create(blocks: 2);
        for (var i = 1u; i <= 6; i++) window.Queue(i, i, 0x1000);
        window.Advance();
        Assert.Equal([2u, 3u], asked.Select(read => read.File));

        // Read 1 has run: 2 is the worker's now and still takes its block. Read 2 has run: its block is free.
        window.Executed();
        Assert.Equal([2u, 3u], asked.Select(read => read.File));
        window.Executed();
        Assert.Equal([2u, 3u, 4u], asked.Select(read => read.File));
        for (var i = 0; i < 4; i++) window.Executed();
        Assert.Equal([2u, 3u, 4u, 5u, 6u], asked.Select(read => read.File));
    }

    [Fact]
    public void ReadsAFailedBufferLeavesOutAreNotAskedFor()
    {
        var (window, asked) = Create(blocks: 1);
        for (var i = 1u; i <= 5; i++) window.Queue(i, i, 0x1000);
        window.Advance();
        Assert.Equal([2u], asked.Select(read => read.File));

        window.Finished(4);
        Assert.Equal([2u], asked.Select(read => read.File));
        window.Queue(6, 6, 0x1000);
        window.Advance();
        Assert.Equal([2u, 6u], asked.Select(read => read.File));
        // An older number changes nothing.
        window.Finished(3);
        window.Finished(0);
        Assert.Equal([2u, 6u], asked.Select(read => read.File));
    }

    [Fact]
    public void AReadWithoutAnOffsetOfItsOwnKeepsItsPlace()
    {
        var (window, asked) = Create(blocks: 8);
        window.Queue(1, 0, 0x1000);
        window.Queue(2, ulong.MaxValue, 0x1000);
        window.Queue(3, 0, 0);
        Assert.Equal(4, window.Queue(4, 0x400, 0x1000));
        window.Advance();
        Assert.Equal([(4u, 0x400UL, 0x1000UL)], asked);
    }

    [Fact]
    public void ASubmissionQueuesItsReadsWhileAFileIsOpened()
    {
        // Asking for a read may open its file, however long that takes: a submission holds the lock of all priorities then.
        var queued = false;
        AmprExports.ReadAheadWindow window = null!;
        window = new AmprExports.ReadAheadWindow(8 * Block, (_, _, _) =>
            queued = Task.Run(() => window.Queue(3, 0, 0x1000)).Wait(TimeSpan.FromSeconds(10)));
        window.Queue(1, 0, 0x1000);
        window.Queue(2, 0, 0x1000);
        window.Advance();
        Assert.True(queued);
    }

    [Fact]
    public void OnlyTheStartOfALongReadIsAskedForAndItNeedNotFitTheWindow()
    {
        var (window, asked) = Create(blocks: 4);
        window.Queue(1, 0, 0x1000);
        window.Queue(2, 0, 64UL << 20);
        window.Queue(3, 0, 0x1000);
        window.Advance();
        Assert.Equal([(2u, 0UL, (ulong)AmprExports.ReadAheadWindow.LongestStart)], asked);
        window.Executed();
        window.Executed();
        // The worker is at read 3 itself now.
        Assert.Single(asked);
    }
}
