// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The overlay's lock-free page counts only decide that a read overlaps nothing; every answer
// has to be the one the locked walk gives, with and without them.
public sealed class MetalPendingWriteOverlayTests
{
    private const ulong Page = 0x1000;

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AReadOnAnotherPageOverlapsNothing(bool pageFilter)
    {
        var overlay = new MetalPendingWriteOverlay(pageFilter);
        overlay.Add(0x7000_0010, [1, 2, 3, 4], serial: 5);

        Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7000_0010 + Page, 4, () => 0));
        Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7000_0020, 4, () => 0));
        Span<byte> bytes = [9, 9, 9, 9];
        overlay.Apply(0x7000_0010 + Page, bytes);
        Assert.Equal([9, 9, 9, 9], bytes.ToArray());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void APendingWriteAnswersForItsBytes(bool pageFilter)
    {
        var overlay = new MetalPendingWriteOverlay(pageFilter);
        overlay.Add(0x7000_0010, [1, 2, 3, 4], serial: 5);

        Assert.Equal(MetalOverlayCoverage.Full, overlay.Coverage(0x7000_0010, 4, () => 0));
        Assert.Equal(MetalOverlayCoverage.Partial, overlay.Coverage(0x7000_000E, 4, () => 0));
        Span<byte> bytes = [9, 9, 9, 9];
        overlay.Apply(0x7000_000E, bytes);
        Assert.Equal([9, 9, 1, 2], bytes.ToArray());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AWriteAcrossAPageBoundaryIsSeenFromBothPages(bool pageFilter)
    {
        var overlay = new MetalPendingWriteOverlay(pageFilter);
        overlay.Add(0x7000_0FFE, [1, 2, 3, 4], serial: 5);

        Assert.Equal(MetalOverlayCoverage.Partial, overlay.Coverage(0x7000_0FFC, 4, () => 0));
        Assert.Equal(MetalOverlayCoverage.Partial, overlay.Coverage(0x7000_1000, 4, () => 0));
        Assert.Equal(MetalOverlayCoverage.Full, overlay.Coverage(0x7000_0FFE, 4, () => 0));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ALandedWriteStopsAnsweringOnceRetired(bool pageFilter)
    {
        var overlay = new MetalPendingWriteOverlay(pageFilter);
        overlay.Add(0x7000_0010, [1, 2, 3, 4], serial: 5);
        overlay.Add(0x7000_2010, [5, 6, 7, 8], serial: 6);

        overlay.Retire(5);

        Assert.Equal(1, overlay.Count);
        Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7000_0010, 4, () => 5));
        Assert.Equal(MetalOverlayCoverage.Full, overlay.Coverage(0x7000_2010, 4, () => 5));

        overlay.Retire(6);
        overlay.Add(0x7000_0010, [1, 2, 3, 4], serial: 7);
        Assert.Equal(MetalOverlayCoverage.Full, overlay.Coverage(0x7000_0010, 4, () => 6));
        Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7000_2010, 4, () => 6));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ALaterWriteOverTheRangeIsForgotten(bool pageFilter)
    {
        var overlay = new MetalPendingWriteOverlay(pageFilter);
        overlay.Add(0x7000_0010, [1, 2, 3, 4], serial: 5);

        overlay.Forget(0x7000_0010 + Page, 4);
        Assert.Equal(MetalOverlayCoverage.Full, overlay.Coverage(0x7000_0010, 4, () => 0));

        overlay.Forget(0x7000_0012, 2);
        Assert.Equal(MetalOverlayCoverage.Partial, overlay.Coverage(0x7000_0010, 4, () => 0));

        overlay.Forget(0x7000_0000, 0x100);
        Assert.Equal(0, overlay.Count);
        Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7000_0010, 4, () => 0));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AForgetOfARecordedWriteMovesTheVersionOnlyWhenAnEntryChanged(bool pageFilter)
    {
        var overlay = new MetalPendingWriteOverlay(pageFilter);
        overlay.Add(0x7000_0010, [1, 2, 3, 4], serial: 5);

        var version = overlay.Version;
        overlay.ForgetRecordedWrite(0x7000_0010 + Page, 4);
        overlay.ForgetRecordedWrite(0x7000_0000, 8);
        Assert.Equal(version, overlay.Version);

        overlay.ForgetRecordedWrite(0x7000_0012, 2);
        Assert.NotEqual(version, overlay.Version);
        Assert.Equal(MetalOverlayCoverage.Partial, overlay.Coverage(0x7000_0010, 4, () => 0));
        Span<byte> bytes = [9, 9, 9, 9];
        overlay.Apply(0x7000_0010, bytes);
        Assert.Equal([1, 2, 9, 9], bytes.ToArray());

        version = overlay.Version;
        overlay.ForgetRecordedWrite(0x7000_0000, 0x100);
        Assert.NotEqual(version, overlay.Version);
        Assert.Equal(0, overlay.Count);

        // The unconditional forget still moves it for a range that holds nothing.
        version = overlay.Version;
        overlay.Forget(0x7000_0000, 8);
        Assert.NotEqual(version, overlay.Version);
    }

    [Fact]
    public void ALongEntryForgetsOnlyTheBytesALaterWriteCovers()
    {
        var overlay = new MetalPendingWriteOverlay();
        overlay.Add(0x7000_0000, new byte[100].Select((_, index) => (byte)(index + 1)).ToArray(), serial: 5);

        overlay.ForgetRecordedWrite(0x7000_0000 + 10, 4);
        overlay.ForgetRecordedWrite(0x7000_0000 + 70, 4);
        var bytes = new byte[100];
        overlay.Apply(0x7000_0000, bytes);
        for (var index = 0; index < 100; index++)
        {
            var forgotten = index is >= 10 and < 14 or >= 70 and < 74;
            Assert.Equal(forgotten ? 0 : index + 1, bytes[index]);
        }

        Assert.Equal(MetalOverlayCoverage.Partial, overlay.Coverage(0x7000_0000, 100, () => 0));
    }

    [Fact]
    public void PagesThatShareACountStillAnswerOnlyForTheirOwnWrites()
    {
        // Far more pages than counts, so many of them share one: a shared count may send a read
        // to the locked walk, which must still find nothing on a page no write is on.
        var overlay = new MetalPendingWriteOverlay();
        for (ulong index = 0; index < 40_000; index += 2)
        {
            overlay.Add(0x7000_0000 + index * Page, [1, 2, 3, 4], serial: 5);
        }

        for (ulong index = 0; index < 40_000; index++)
        {
            var expected = index % 2 == 0 ? MetalOverlayCoverage.Full : MetalOverlayCoverage.None;
            Assert.Equal(expected, overlay.Coverage(0x7000_0000 + index * Page, 4, () => 0));
        }

        overlay.Clear();
        for (ulong index = 0; index < 40_000; index += 2)
        {
            Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7000_0000 + index * Page, 4, () => 0));
        }
    }

    [Fact]
    public void AQwordRunIsEntriesThatAnswerAndAreForgottenOneByOne()
    {
        var overlay = new MetalPendingWriteOverlay();
        overlay.AddQwords(0x7000_0000, count: 4, strideBytes: 16, value: 0x1122334455667788UL, serial: 5);

        Assert.Equal(4, overlay.Count);
        for (ulong index = 0; index < 4; index++)
        {
            Span<byte> bytes = stackalloc byte[8];
            overlay.Apply(0x7000_0000 + index * 16, bytes);
            Assert.Equal(0x1122334455667788UL, BitConverter.ToUInt64(bytes));
            Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7000_0000 + index * 16 + 8, 8, () => 0));
        }

        overlay.Forget(0x7000_0010, 8);
        Assert.Equal(3, overlay.Count);
        Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7000_0010, 8, () => 0));
        Assert.Equal(MetalOverlayCoverage.Full, overlay.Coverage(0x7000_0020, 8, () => 0));
    }

    [Fact]
    public void AReusedEntryCarriesNothingOfItsPreviousWrite()
    {
        var overlay = new MetalPendingWriteOverlay();
        overlay.Add(0x7000_0000, [1, 2, 3, 4, 5, 6, 7, 8], serial: 5, baseline: [0, 0, 0, 0, 0, 0, 0, 0]);
        // Half of it is overwritten, which marks those bytes dead on the entry.
        overlay.Forget(0x7000_0000, 4);
        overlay.Retire(completedSerial: 5);
        Assert.Equal(0, overlay.Count);

        overlay.Add(0x7000_0100, [9, 9, 9, 9, 9, 9, 9, 9], serial: 6);
        Assert.Equal(MetalOverlayCoverage.Full, overlay.Coverage(0x7000_0100, 8, () => 0));
        Span<byte> bytes = stackalloc byte[8];
        overlay.Apply(0x7000_0100, bytes);
        Assert.Equal([9, 9, 9, 9, 9, 9, 9, 9], bytes.ToArray());
        Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7000_0000, 8, () => 0));

        // No baseline was recorded for the reused entry, so a changed memory does not drop it.
        overlay.DropChangedBaselines(0x7000_0100, 8, static (_, destination) => { destination.Fill(0x55); return true; });
        Assert.Equal(1, overlay.Count);
    }

    [Fact]
    public void RetiredSmallEntriesAreReusedWithoutAllocating()
    {
        var overlay = new MetalPendingWriteOverlay();
        ulong serial = 0;
        void Round()
        {
            overlay.AddQwords(0x7000_0000, count: 16, strideBytes: 16, value: 7, serial: ++serial);
            overlay.Add(0x7000_4000, [1, 2, 3, 4], serial: serial);
            overlay.Retire(serial);
        }

        for (var warm = 0; warm < 8; warm++)
        {
            Round();
        }

        var allocated = AllocationMeasurement.LeastOnCurrentThread(() =>
        {
            for (var round = 0; round < 200; round++)
            {
                Round();
            }
        });

        Assert.Equal(0, allocated);
        Assert.Equal(0, overlay.Count);
    }

    [Theory]
    [InlineData(512)]
    [InlineData(2048)]
    [InlineData(8192)]
    public void CompletedOcclusionWriteBurstsReuseEntries(int count)
    {
        var overlay = new MetalPendingWriteOverlay();
        ulong serial = 0;
        void Round()
        {
            overlay.AddQwords(0x7100_0000, count, 16, ++serial, serial);
            overlay.Retire(serial);
        }

        for (var warm = 0; warm < 8; warm++) Round();
        var allocated = AllocationMeasurement.LeastOnCurrentThread(() =>
        {
            for (var round = 0; round < 16; round++) Round();
        });
        Assert.True(allocated <= 512, $"A warm {count}-write burst allocated {allocated} bytes over16rounds.");
        Assert.Equal(0, overlay.Count);

        // A reused entry must carry the new value, and retirement must still remove it.
        overlay.AddQwords(0x7100_0000, count, 16, 0xFEDCBA9876543210, ++serial);
        Span<byte> last = stackalloc byte[8];
        overlay.Apply(0x7100_0000 + (ulong)(count - 1) * 16, last);
        Assert.Equal(0xFEDCBA9876543210UL, System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(last));
        overlay.Retire(serial);
        Assert.Equal(0, overlay.Count);
    }

    [Fact]
    public void SpareEntryBudgetIsSharedAcrossSizesAndClearReturnsOnlyRemovedEntries()
    {
        var overlay = new MetalPendingWriteOverlay();
        Span<byte> bytes = stackalloc byte[16];
        bytes.Fill(0x55);
        for (var length = 4; length <= 16; length += 4)
        {
            for (var i = 0; i < MetalPendingWriteOverlay.MaxPooledEntries; i++)
                overlay.Add(0x7200_0000 + (ulong)i * 16, bytes[..length], serial: 1);
            overlay.Clear();
            Assert.InRange(overlay.SpareEntryCount, 0, MetalPendingWriteOverlay.MaxPooledEntries);
            Assert.Equal(0, overlay.Count);
        }

        Assert.Equal(MetalPendingWriteOverlay.MaxPooledEntries, overlay.SpareEntryCount);
        overlay.Add(0x7200_0000, bytes[..4], serial: 2);
        Assert.Equal(MetalPendingWriteOverlay.MaxPooledEntries - 1, overlay.SpareEntryCount);
        overlay.Retire(1);
        Assert.Equal(1, overlay.Count);
        overlay.Retire(2);
        Assert.Equal(MetalPendingWriteOverlay.MaxPooledEntries, overlay.SpareEntryCount);
    }

    [Fact]
    public void ALongRangeIsWalkedRatherThanCounted()
    {
        var overlay = new MetalPendingWriteOverlay();
        overlay.Add(0x7010_0000, [1, 2, 3, 4], serial: 5);

        Assert.Equal(MetalOverlayCoverage.Partial, overlay.Coverage(0x7000_0000, 0x20_0000, () => 0));
        Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7020_0000, 0x20_0000, () => 0));
    }

    // A range too long for the page counts asks a count per 2 MiB: far writes do not send it to the walk, one inside does,
    // and a write that left is counted out again.
    [Fact]
    public void ALongRangeIsAskedOfTheRegionsItCovers()
    {
        var overlay = new MetalPendingWriteOverlay();
        const ulong region = 0x20_0000;
        overlay.Add(0x7000_0000 - 8, [1, 2, 3, 4], serial: 5);
        overlay.Add(0x7000_0000 + 8 * region, [1, 2, 3, 4], serial: 6);
        Assert.False(overlay.MayOverlap(0x7000_0000, 8 * region));
        Assert.True(overlay.MayOverlap(0x7000_0000 - Page, 8 * region));
        Assert.True(overlay.MayOverlap(0x7000_0000, 8 * region + 1));

        // Every place of a run across regions, one write at a time.
        for (ulong page = 0; page < 3 * region / Page; page += 37)
        {
            var at = 0x7000_0000 + page * Page;
            overlay.Add(at, [9, 9, 9, 9], serial: 7);
            Assert.True(overlay.MayOverlap(0x7000_0000, 3 * region));
            Assert.Equal(MetalOverlayCoverage.Partial, overlay.Coverage(0x7000_0000, 3 * region, () => 0));
            overlay.Forget(0x7000_0000, 3 * region);
            Assert.False(overlay.MayOverlap(0x7000_0000, 3 * region));
        }

        overlay.Retire(7);
        Assert.False(overlay.MayOverlap(0x7000_0000 - Page, 9 * region));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ALongForgetWalksOnlyThePagesWithEntriesAndForgetsWhatItCovers(bool pageFilter)
    {
        var overlay = new MetalPendingWriteOverlay(pageFilter);
        // Many qwords on two pages (as an occlusion dump leaves them), one inside the range and
        // one past it; a write across the range's end; one already forgotten, still queued.
        overlay.AddQwords(0x7004_0000, 64, 16, 0x1122_3344_5566_7788, serial: 5);
        overlay.AddQwords(0x7090_0000, 64, 16, 0x1122_3344_5566_7788, serial: 5);
        overlay.Add(0x7007_FFFC, [1, 2, 3, 4, 5, 6, 7, 8], serial: 5);
        overlay.Add(0x7002_0000, [9, 9, 9, 9], serial: 5);
        overlay.Forget(0x7002_0000, 4);

        // 512 KiB: far more pages than the overlay has entries on.
        overlay.Forget(0x7000_0000, 0x8_0000);

        Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7004_0000, 64 * 16, () => 0));
        Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7007_FFFC, 4, () => 0));
        Assert.Equal(MetalOverlayCoverage.Full, overlay.Coverage(0x7008_0000, 4, () => 0));
        Assert.Equal(MetalOverlayCoverage.Full, overlay.Coverage(0x7090_0000 + 63 * 16, 8, () => 0));
        Span<byte> bytes = [0, 0, 0, 0];
        overlay.Apply(0x7008_0000, bytes);
        Assert.Equal([5, 6, 7, 8], bytes.ToArray());

        // The entries the forget left answer, then go when their submission lands.
        Assert.Equal(64 + 1, overlay.Count);
        overlay.Retire(5);
        Assert.Equal(0, overlay.Count);
    }

    // A held entry (an owed command-processor store) is bytes memory does not hold yet: a clear for a write of unknown
    // extent dropped it, and a reader then went to memory and read the bytes from before the store. The GPU-landed
    // entries still go.
    [Fact]
    public void AClearKeepsTheHeldEntryAndDropsTheOthers()
    {
        var overlay = new MetalPendingWriteOverlay();
        var handle = overlay.AddHeld(0x7000_0000, [0, 0, 0, 0]);
        overlay.Add(0x7000_1000, [5, 5, 5, 5], serial: 3);

        overlay.Clear();

        Assert.Equal(1, overlay.HeldCount);
        Assert.Equal(1, overlay.Count);
        Span<byte> held = [1, 1, 1, 1];
        overlay.Apply(0x7000_0000, held);
        Assert.Equal([0, 0, 0, 0], held.ToArray());
        Assert.Equal(MetalOverlayCoverage.None, overlay.Coverage(0x7000_1000, 4, () => 0));
        overlay.Release(handle);
        Assert.Equal(0, overlay.HeldCount);
        Assert.Equal(0, overlay.Count);
    }

    // A held entry at the head of the retire order stopped every retire behind it until its landing, so the entries the
    // GPU had landed piled up (the 256-entry retire cap did nothing while one was there).
    [Fact]
    public void AHeldEntryDoesNotStopTheRetireOfLaterEntries()
    {
        var overlay = new MetalPendingWriteOverlay();
        var handle = overlay.AddHeld(0x7000_0000, [0, 0, 0, 0]);
        for (var index = 0; index < 300; index++)
        {
            overlay.Add(0x7100_0000 + (ulong)index * 16, [1, 2, 3, 4], serial: 7);
        }

        overlay.Retire(7);

        Assert.Equal(1, overlay.Count);
        Assert.Equal(1, overlay.HeldCount);
        overlay.Release(handle);
        Assert.Equal(0, overlay.Count);
    }

    // A held entry is never given back to the pool (a late release may name it), so renting one for it drained the pool
    // by one entry per owed store.
    [Fact]
    public void AHeldEntryDoesNotTakeAPooledEntry()
    {
        var overlay = new MetalPendingWriteOverlay();
        overlay.Add(0x7000_1000, [5, 5, 5, 5], serial: 3);
        overlay.Retire(3);
        Assert.Equal(1, overlay.SpareEntryCount);

        var handle = overlay.AddHeld(0x7000_0000, [0, 0, 0, 0]);
        Assert.Equal(1, overlay.SpareEntryCount);
        overlay.Release(handle);
        overlay.Retire(ulong.MaxValue - 1);
        Assert.Equal(1, overlay.SpareEntryCount);
    }
}
