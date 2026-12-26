// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A store with no evaluated range that can only land inside a known reach (MetalGpuWriteRanges.NoteReachUnbounded): a
/// read of bytes outside the reach does not wait for it, a read inside does, a bounded write it does not cover is kept,
/// and too many distinct reaches pending fold into one plain unbounded write.
/// </summary>
public sealed class MetalWriteReachTests
{
    private static readonly MetalWriteReach Reach = new([(0x1_0000UL, 0x2_0000UL), (0x8_0000UL, 0x9_0000UL)]);

    [Fact]
    public void TheReachMergesAndAnswersOverlaps()
    {
        var reach = new MetalWriteReach([(0x30UL, 0x40UL), (0x10UL, 0x20UL), (0x18UL, 0x34UL), (0x50UL, 0x50UL)]);
        Assert.Equal(1, reach.Count);
        Assert.Equal(0x30UL, reach.Bytes);
        Assert.True(reach.Overlaps(0x3F, 0x41));
        Assert.False(reach.Overlaps(0x40, 0x48));
        Assert.False(reach.Overlaps(0x0, 0x10));
    }

    [Fact]
    public void AReadOutsideTheReachDoesNotWait()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.NoteReachUnbounded(5, Reach);
        Assert.Equal(5UL, ranges.PendingSerial(0x1_8000, 4, completed: 4));
        Assert.Equal(5UL, ranges.PendingSerial(0x8_FFFC, 8, completed: 4));
        Assert.Equal(0UL, ranges.PendingSerial(0x3_0000, 4, completed: 4));
        Assert.False(ranges.MayCover(0x3_0000, 4));
        Assert.True(ranges.MayCover(0x1_0000, 4));
        Assert.True(ranges.WrittenSince(0x1_0000, 4, 5));
        Assert.False(ranges.WrittenSince(0x3_0000, 4, 5));
        Assert.True(ranges.TryPendingSerialSnapshot(0x3_0000, 4, 4, out var outside));
        Assert.Equal(0UL, outside);
        Assert.True(ranges.TryPendingSerialSnapshot(0x1_0000, 4, 4, out var inside));
        Assert.Equal(5UL, inside);
        Assert.Equal(0UL, ranges.PendingSerial(0x1_8000, 4, completed: 5));
        Assert.True(ranges.IsEmpty);
    }

    [Fact]
    public void ABoundedWriteOutsideTheReachIsKept()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.NoteReachUnbounded(5, Reach);
        ranges.Note(0x3_0000, 0x100, serial: 5);
        Assert.Equal(5UL, ranges.PendingSerial(0x3_0010, 4, completed: 4));
        Assert.Equal(0UL, ranges.PendingSerial(0x4_0000, 4, completed: 4));
    }

    // A resolution on another thread that begins before the reach is stored reads the bytes as clean: its take has to see
    // both versions move.
    [Fact]
    public void TheVersionsMoveAgainOnceTheReachIsStored()
    {
        var ranges = new MetalGpuWriteRanges();
        for (var serial = 5UL; serial < 7; serial++)
        {
            (ulong Version, ulong Log, ulong Pending)? seen = null;
            ranges.MutationProbeForTest = () => seen = (ranges.Version, ranges.WriteLogVersion, ranges.PendingSerial(0x1_8000, 4, completed: 4));
            ranges.NoteReachUnbounded(serial, Reach);
            ranges.MutationProbeForTest = null;
            Assert.NotNull(seen);
            Assert.True(seen.Value.Pending < serial, "the probe ran after the reach was stored");
            Assert.Equal(serial, ranges.PendingSerial(0x1_8000, 4, completed: 4));
            Assert.True(ranges.Version > seen.Value.Version);
            Assert.True(ranges.WriteLogVersion > seen.Value.Log);
        }
    }

    [Fact]
    public void TheSameReachKeepsOneEntryAtItsNewestSerial()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.NoteReachUnbounded(5, Reach);
        ranges.NoteReachUnbounded(6, Reach);
        Assert.Equal(6UL, ranges.PendingSerial(0x1_0000, 4, completed: 5));
        Assert.Equal(0UL, ranges.PendingSerial(0x1_0000, 4, completed: 6));
    }

    [Fact]
    public void TooManyReachesFoldIntoAPlainUnboundedWrite()
    {
        var ranges = new MetalGpuWriteRanges();
        for (var index = 0; index <= 16; index++)
        {
            ranges.NoteReachUnbounded(5, new MetalWriteReach([((ulong)index << 20, ((ulong)index << 20) + 0x100)]));
        }

        Assert.Equal(1, ranges.ReachesFolded);
        Assert.Equal(5UL, ranges.PendingSerial(0x7000_0000, 4, completed: 4));
    }

    [Fact]
    public void TheWriteLogAnswersOnlyInsideTheReach()
    {
        var ranges = new MetalGpuWriteRanges();
        var version = ranges.WriteLogVersion;
        ranges.NoteReachUnbounded(5, Reach);
        Assert.True(ranges.LoggedWriteSince(version, 0x1_0000, 4));
        Assert.False(ranges.LoggedWriteSince(version, 0x3_0000, 4));
    }

    [Fact]
    public void APlainUnboundedWriteStillCoversEverything()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.NoteReachUnbounded(5, Reach);
        ranges.NoteUnbounded(6);
        Assert.Equal(6UL, ranges.PendingSerial(0x3_0000, 4, completed: 4));
        Assert.Equal(6UL, ranges.PendingSerial(0x1_0000, 4, completed: 4));
    }
}
