// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>Which stretches of the backing count as given back for good (MetalDeadPieces), without a device.</summary>
public sealed class MetalDeadPiecesTests
{
    private const ulong Mib = 1024 * 1024;
    private const ulong Chunk = MetalDeadPieces.ChunkBytes;

    private static List<(ulong Start, ulong End)> Dead(MetalDeadPieces pieces, ulong start, ulong end)
    {
        var dead = new List<(ulong Start, ulong End)>();
        pieces.Collect(start, end, dead);
        return dead;
    }

    [Fact]
    public void AStretchIsDeadAfterEnoughLooksInARowAndLiveAtTheNextOneThatFindsItMapped()
    {
        var pieces = new MetalDeadPieces(16 * Mib);
        (ulong, ulong)[] all = [(0, 16 * Mib)];
        (ulong, ulong)[] hole = [(0, 4 * Mib), (6 * Mib, 10 * Mib)];
        pieces.Scan(all);
        for (var look = 1; look < MetalDeadPieces.ScansUntilDead; look++)
        {
            pieces.Scan(hole);
            Assert.Empty(Dead(pieces, 0, 16 * Mib));
        }

        pieces.Scan(hole);
        Assert.Equal([(4 * Mib, 6 * Mib)], Dead(pieces, 0, 16 * Mib)[..1]);

        // One chunk in the middle is mapped, by a few bytes: both sides stay dead.
        pieces.Scan([.. hole, (5 * Mib + 100, 8)]);
        Assert.Equal([(4 * Mib, 5 * Mib), (5 * Mib + Chunk, 6 * Mib)], Dead(pieces, 0, 7 * Mib));
    }

    [Fact]
    public void AShortStretchIsLeftAloneAndAWindowEdgeDoesNotMakeALongOneShort()
    {
        var pieces = new MetalDeadPieces(8 * Mib + 0x4000);
        for (var look = 0; look < MetalDeadPieces.ScansUntilDead; look++)
        {
            // Holes: 7 chunks at 1 MB, 8 chunks around 2 MB, and the end of the backing, which is not a whole chunk.
            pieces.Scan([(0, Mib), (Mib + (7 * Chunk), Mib - (11 * Chunk)), (2 * Mib + (4 * Chunk), 5 * Mib - (4 * Chunk))]);
        }

        Assert.Equal([(2 * Mib - (4 * Chunk), 2 * Mib + (4 * Chunk))], Dead(pieces, 0, 2 * Mib));
        Assert.Equal([(2 * Mib - (4 * Chunk), 2 * Mib + (4 * Chunk))], Dead(pieces, 2 * Mib, 3 * Mib));
        Assert.Equal([(7 * Mib, 8 * Mib + 0x4000)], Dead(pieces, 7 * Mib, 8 * Mib));
    }

    [Fact]
    public void WithTooManyStretchesOnlyLongerOnesCountAndALongOneIsNotWalkedToItsEnds()
    {
        var pieces = new MetalDeadPieces(1024 * Mib);
        for (var look = 0; look < MetalDeadPieces.ScansUntilDead; look++)
        {
            pieces.Scan([(MetalDeadPieces.LeastBytes, 2 * Mib)]);
        }

        Assert.Equal([(0, MetalDeadPieces.LeastBytes)], Dead(pieces, 0, 2 * Mib));
        var part = Assert.Single(Dead(pieces, 512 * Mib, 513 * Mib));
        Assert.True(part.Start <= 512 * Mib && part.End >= 513 * Mib && part.End - part.Start <= 2 * Mib, $"{part}");

        pieces.Coarsen();
        Assert.Empty(Dead(pieces, 0, 2 * Mib));
        Assert.Single(Dead(pieces, 512 * Mib, 513 * Mib));
    }

    [Fact]
    public void BytesUsedWithoutAMappingAreNotDeadForAWhile()
    {
        var pieces = new MetalDeadPieces(4 * Mib);
        for (var look = 0; look < MetalDeadPieces.ScansUntilDead; look++) pieces.Scan([]);
        Assert.Equal([(0, 4 * Mib)], Dead(pieces, 0, 4 * Mib));

        pieces.NoteUse(Mib, Mib);
        for (var look = 1; look < MetalDeadPieces.ScansAfterUse + MetalDeadPieces.ScansUntilDead; look++)
        {
            pieces.Scan([]);
            Assert.Equal([(0, Mib), (2 * Mib, 4 * Mib)], Dead(pieces, 0, 4 * Mib));
        }

        pieces.Scan([]);
        Assert.Equal([(0, 4 * Mib)], Dead(pieces, 0, 4 * Mib));
    }
}
