// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Buffers;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The answers a bindless heap view's upkeep passes over entries and records by (MetalRenderHost.CollectChangedHeapEntries,
/// MetalRenderHost.CollectChangedRecords), against the slow way of finding each: a "nothing here" must never be wrong.
/// </summary>
public sealed class MetalHeapUpkeepTests
{
    private const ulong Base = 0x4_0000_0000;

    // Whenever an image that came or went moves the page versions of a stamp, the image's bytes meet the stamp's reach:
    // an entry the ranges do not name has the versions it was stamped with.
    [Fact]
    public void EveryImageThatMovesAStampsPageVersionsMeetsItsReach()
    {
        var random = new Random(20261225);
        var owners = new MetalImagePageOwners();
        var live = new List<(ulong Address, ulong Size, uint Slot)>();
        var stamps = Enumerable.Range(0, 200).Select(_ => Range(random)).ToArray();
        var changes = new List<(ulong Start, ulong End)>(1);
        long moved = 0, reached = 0;
        for (var step = 0; step < 3000; step++)
        {
            var before = stamps.Select(stamp => owners.StampVersionSum(stamp.Address, stamp.Size)).ToArray();
            (ulong Address, ulong Size) image;
            if (live.Count > 40 || (live.Count != 0 && random.Next(2) == 0))
            {
                var index = random.Next(live.Count);
                var gone = live[index];
                live.RemoveAt(index);
                owners.Remove(gone.Address, gone.Size, new ResourceSlotIdentifier(gone.Slot, 1));
                image = (gone.Address, gone.Size);
            }
            else
            {
                image = Range(random);
                owners.Add(image.Address, image.Size, new ResourceSlotIdentifier((uint)step, 1));
                live.Add((image.Address, image.Size, (uint)step));
            }

            changes.Clear();
            changes.Add((image.Address, image.Address + image.Size));
            for (var index = 0; index < stamps.Length; index++)
            {
                var (start, end) = MetalRenderHost.StampReach(stamps[index].Address, stamps[index].Size);
                var meets = MetalRenderHost.OverlapsSorted(changes.ToArray(), start, end);
                reached += meets ? 1 : 0;
                if (owners.StampVersionSum(stamps[index].Address, stamps[index].Size) != before[index])
                {
                    moved++;
                    Assert.True(meets, $"image 0x{image.Address:X}+0x{image.Size:X} moved the stamp at 0x{stamps[index].Address:X}+0x{stamps[index].Size:X}");
                }
            }
        }

        // Not vacuous, and not simply everything.
        Assert.True(moved > 1000, $"moved {moved}");
        Assert.InRange(reached, moved, 3000L * stamps.Length / 2);

        static (ulong Address, ulong Size) Range(Random random)
        {
            // Within 64 MiB, from a page to 4 MiB, at 256-byte steps as T#s name them.
            var size = (ulong)random.Next(1, random.Next(4) == 0 ? 0x4000 : 0x200) * 0x100;
            return (Base + (ulong)random.Next(0, 0x40000) * 0x100, size);
        }
    }

    [Fact]
    public void ASortedOverlapIsFoundWhereverItLies()
    {
        var random = new Random(7);
        for (var round = 0; round < 2000; round++)
        {
            var ranges = new List<(ulong Start, ulong End)>();
            var next = 0UL;
            for (var count = random.Next(0, 9); count > 0; count--)
            {
                var start = next + (ulong)random.Next(1, 20);
                next = start + (ulong)random.Next(1, 20);
                ranges.Add((start, next));
            }

            var from = (ulong)random.Next(0, 200);
            var to = from + (ulong)random.Next(1, 40);
            Assert.Equal(ranges.Any(range => range.Start < to && from < range.End), MetalRenderHost.OverlapsSorted(ranges.ToArray(), from, to));
        }
    }

    [Fact]
    public void AnImageWithoutARangeMeetsEveryStamp()
    {
        (ulong Start, ulong End)[] everything = [(0, ulong.MaxValue)];
        var (start, end) = MetalRenderHost.StampReach(Base, 0x1000);
        Assert.True(MetalRenderHost.OverlapsSorted(everything, start, end));
        // An entry without a stamp has an empty reach: it is looked at on every pass, not through the ranges.
        Assert.False(MetalRenderHost.OverlapsSorted(everything.AsSpan()[..0], 0, 0));
    }

    [Theory]
    [InlineData(16)]
    [InlineData(32)]
    [InlineData(8192)]
    public void EveryChangedRecordIsFoundOnce(int recordBytes)
    {
        var random = new Random(recordBytes);
        for (var round = 0; round < 40; round++)
        {
            var records = random.Next(1, 700);
            var before = new byte[records * recordBytes];
            random.NextBytes(before);
            var now = before.ToArray();
            var expected = new SortedSet<int>();
            for (var change = random.Next(0, 6); change > 0; change--)
            {
                // The first and last byte of a record as often as one inside it.
                var record = random.Next(4) switch { 0 => 0, 1 => records - 1, _ => random.Next(records) };
                var at = random.Next(3) switch { 0 => 0, 1 => recordBytes - 1, _ => random.Next(recordBytes) };
                now[record * recordBytes + at] ^= 0x40;
                if (now.AsSpan(record * recordBytes, recordBytes).SequenceEqual(before.AsSpan(record * recordBytes, recordBytes)))
                {
                    expected.Remove(record);
                }
                else
                {
                    expected.Add(record);
                }
            }

            var changed = new List<int>();
            MetalRenderHost.CollectChangedRecords(before, now, recordBytes, 100, changed);
            Assert.Equal(expected.Select(record => record + 100), changed);
        }
    }
}
