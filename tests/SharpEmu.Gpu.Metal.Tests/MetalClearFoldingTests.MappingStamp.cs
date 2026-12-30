// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// What the worker resolved against the guest's mapping stands while the mapping is the one it was resolved under
/// (MetalRenderHost.MappingStamp.cs), and is resolved again after every change of it.
/// </summary>
public sealed unsafe partial class MetalClearFoldingTests
{
    private static void WithMappingStamp(int value, Action test)
    {
        var previous = LiveSwitches.MappingStamp.Value;
        LiveSwitches.MappingStamp.SetNow(value);
        try
        {
            test();
        }
        finally
        {
            LiveSwitches.MappingStamp.SetNow(previous);
        }
    }

    // The verifier of the read bindings asks the mapping itself, which these tests count.
    private static Rig StampRig()
    {
        var rig = MemoRig();
        rig.Host.ReadBindingMemoVerify = false;
        rig.Snapshot = new object();
        return rig;
    }

    [Theory]
    [InlineData(1)]
    [InlineData(0)]
    public void AReadOnlyBindingResolvesItsAliasOncePerMapping(int stamp)
    {
        if (!RequireDevice()) return;
        WithMappingStamp(stamp, () =>
        {
            using var rig = StampRig();
            var host = rig.Host;
            var memo = host.ReadBindingMemoV2;
            var before = BindTwiceAndHit(host);
            var resolved = rig.MappingQueries.Resolved;
            var (asked, stands) = (memo.MappingAsked, memo.MappingStands);
            AssertHits(host, () => BindRead(host), before);
            AssertHits(host, () => BindRead(host), before);
            Assert.Equal(stamp == 0 ? (asked + 2, stands) : (asked, stands + 2), (memo.MappingAsked, memo.MappingStands));
            Assert.Equal(stamp == 0 ? resolved + 2 : resolved, rig.MappingQueries.Resolved);

            // Published again with the range where it was: resolved once more, and still the same binding.
            rig.Snapshot = new object();
            AssertHits(host, () => BindRead(host), before);
            AssertHits(host, () => BindRead(host), before);
            Assert.Equal(stamp == 0 ? (asked + 4, stands) : (asked + 1, stands + 3), (memo.MappingAsked, memo.MappingStands));
        });
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(0)]
    public void AReadOnlyBindingMissesOnceItsRangeIsMappedElsewhere(int stamp)
    {
        if (!RequireDevice()) return;
        WithMappingStamp(stamp, () =>
        {
            using var rig = StampRig();
            var host = rig.Host;
            var before = BindTwiceAndHit(host);
            AssertHits(host, () => BindRead(host), before);

            rig.Remap = (MemoBuffer, MemoBuffer + 0x1000, 0x1000);
            rig.Snapshot = new object();
            var moved = AssertMissesBy(host, static memo => memo.MissAlias, () => BindRead(host));
            Assert.NotEqual(before, moved);
            AssertHits(host, () => BindRead(host), moved);
            AssertHits(host, () => BindRead(host), moved);

            // Back where it was, as another mapping: what stood under the first one is not taken up again.
            rig.Remap = default;
            rig.Snapshot = new object();
            Assert.Equal(before, AssertMissesBy(host, static memo => memo.MissAlias, () => BindRead(host)));

            rig.Unmapped = (MemoBuffer, MemoBuffer + 0x1000);
            rig.Snapshot = new object();
            Assert.NotEqual(before, AssertMissesBy(host, static memo => memo.RefusedUnmapped, () => BindRead(host)));
        });
    }

    // A memory that publishes nothing gives no proof: every hit resolves, and a remap is seen at the next binding.
    [Fact]
    public void AReadOnlyBindingOfAMemoryThatPublishesNothingResolvesEveryTime()
    {
        if (!RequireDevice()) return;
        WithMappingStamp(1, () =>
        {
            using var rig = StampRig();
            rig.Snapshot = null;
            var host = rig.Host;
            var before = BindTwiceAndHit(host);
            AssertHits(host, () => BindRead(host), before);
            Assert.Equal((2, 0), (host.ReadBindingMemoV2.MappingAsked, host.ReadBindingMemoV2.MappingStands));
            rig.Remap = (MemoBuffer, MemoBuffer + 0x1000, 0x1000);
            AssertMissesBy(host, static memo => memo.MissAlias, () => BindRead(host));
        });
    }

    [Fact]
    public void AnIndexRangeIsAskedAboutOncePerMappingByTheWorker()
    {
        if (!RequireDevice()) return;
        WithMappingStamp(1, () =>
        {
            using var rig = StampRig();
            rig.BindWorker();
            var host = rig.Host;
            const ulong size = 0x4000;
            Assert.Equal(size, host.ClampMappedIndexSize(MemoBuffer, size));
            var queries = rig.MappingQueries;
            Assert.Equal(size, host.ClampMappedIndexSize(MemoBuffer, size));
            Assert.Equal(size, host.ClampMappedSize(MemoBuffer, size));
            Assert.Equal(queries, rig.MappingQueries);
            Assert.Equal((2, 1), host.MappedRangeCounts);

            // Another size from the same address is another range.
            Assert.Equal(2 * size, host.ClampMappedIndexSize(MemoBuffer, 2 * size));
            Assert.Equal((2, 2), host.MappedRangeCounts);

            // Its second half unmapped: the range ends there, and that answer is not kept.
            rig.Unmapped = (MemoBuffer + (size / 2), MemoBuffer + size);
            rig.Snapshot = new object();
            Assert.Equal(size / 2, host.ClampMappedIndexSize(MemoBuffer, size));
            Assert.Equal(size / 2, host.ClampMappedSize(MemoBuffer, size));
            Assert.Equal(2, host.MappedRangeCounts.Stand);

            rig.Unmapped = (MemoBuffer, MemoBuffer + size);
            rig.Snapshot = new object();
            Assert.Equal(0ul, host.ClampMappedIndexSize(MemoBuffer, size));

            rig.Unmapped = default;
            rig.Snapshot = new object();
            Assert.Equal(size, host.ClampMappedIndexSize(MemoBuffer, size));
            Assert.Equal(size, host.ClampMappedIndexSize(MemoBuffer, size));
            Assert.Equal(3, host.MappedRangeCounts.Stand);
        });
    }

    // =verify against a memory that changes its mapping without publishing it, which the stamp cannot see.
    [Fact]
    public void AMappingChangedWithoutBeingPublishedIsFatalWhenVerified()
    {
        if (!RequireDevice()) return;
        WithMappingStamp(2, () =>
        {
            using var rig = StampRig();
            rig.BindWorker();
            var host = rig.Host;
            BindTwiceAndHit(host);
            Assert.Equal(0x100ul, host.ClampMappedIndexSize(MemoBuffer, 0x100));
            Assert.Equal(0x100ul, host.ClampMappedIndexSize(MemoBuffer, 0x100));
            BindRead(host);

            rig.Remap = (MemoBuffer, MemoBuffer + 0x1000, 0x1000);
            Assert.Throws<GpuFatal.AbandonedWorkException>(() => GpuFatal.Speculatively(() => BindRead(host)));
            rig.Remap = default;
            rig.Unmapped = (MemoBuffer, MemoBuffer + 0x1000);
            Assert.Throws<GpuFatal.AbandonedWorkException>(() => GpuFatal.Speculatively(() => host.ClampMappedIndexSize(MemoBuffer, 0x100)));
        });
    }

    // Threads that prepare draws ask about ranges too: the kept answers are the worker's, so they ask the memory.
    [Fact]
    public void AnotherThreadAsksTheMemoryAboutItsRange()
    {
        if (!RequireDevice()) return;
        WithMappingStamp(1, () =>
        {
            using var rig = StampRig();
            rig.BindWorker();
            var host = rig.Host;
            Assert.Equal(0x4000ul, host.ClampMappedIndexSize(MemoBuffer, 0x4000));
            var counts = host.MappedRangeCounts;
            var asked = rig.MappingQueries.Asked;
            var answer = 0ul;
            var other = new Thread(() => answer = host.ClampMappedIndexSize(MemoBuffer, 0x4000));
            other.Start();
            other.Join();
            Assert.Equal(0x4000ul, answer);
            Assert.Equal(counts, host.MappedRangeCounts);
            Assert.Equal(asked + 1, rig.MappingQueries.Asked);
        });
    }
}
