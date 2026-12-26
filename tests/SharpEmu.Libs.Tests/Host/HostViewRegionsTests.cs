// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Libs.Tests.Host;

public sealed class HostViewRegionsTests
{
    // A window no other test maps into.
    private const ulong Window = 0x6F00_0000_0000UL;
    private const ulong Page = 0x4000;

    private sealed record RefRegion(ulong Start, ulong End, uint State, uint Protection, bool Pages);

    // The table as the whole-table rebuild made it: keep or trim every region, add the new one, sort, coalesce.
    private static List<RefRegion> Reference(List<RefRegion> regions, ulong address, ulong end, uint state, uint protection)
    {
        var replacement = new List<RefRegion>();
        foreach (var region in regions)
        {
            if (region.End <= address || region.Start >= end) { replacement.Add(region); continue; }
            if (region.Start < address) replacement.Add(region with { End = address });
            if (region.End > end) replacement.Add(region with { Start = end });
        }

        if (state != HostMemory.MEM_FREE_STATE)
            replacement.Add(new RefRegion(address, end, state, protection, state == HostMemory.MEM_COMMIT));
        replacement.Sort((left, right) => left.Start.CompareTo(right.Start));
        var result = new List<RefRegion>();
        foreach (var region in replacement)
        {
            if (!region.Pages && result.Count > 0 && result[^1].End == region.Start &&
                result[^1].State == region.State && result[^1].Protection == region.Protection)
                result[^1] = result[^1] with { End = region.End };
            else
                result.Add(region);
        }

        return result;
    }

    [Fact]
    public void ReplacingSplicesTheSameTableTheWholeRebuildMade()
    {
        if ((ulong)Environment.SystemPageSize != Page && (ulong)Environment.SystemPageSize != 0x1000) return;
        var pageSize = (ulong)Environment.SystemPageSize;
        var random = new System.Random(1234);
        var reference = new List<RefRegion>();
        uint[] states = [HostMemory.MEM_COMMIT, HostMemory.MEM_RESERVE, HostMemory.MEM_FREE_STATE];
        uint[] protections = [HostMemory.PAGE_READWRITE, HostMemory.PAGE_READONLY, HostMemory.PAGE_NOACCESS];
        try
        {
            for (var step = 0; step < 3000; step++)
            {
                var address = Window + (ulong)random.Next(0, 512) * pageSize;
                var size = (ulong)random.Next(1, 24) * pageSize;
                var state = states[random.Next(states.Length)];
                var protection = protections[random.Next(protections.Length)];
                lock (HostViewRegions.Gate)
                    HostViewRegions.Replace(address, size, state, protection);
                reference = Reference(reference, address, address + size, state, protection);

                var actual = HostViewRegions.SnapshotForTests(Window, Window + 1024 * pageSize);
                Assert.Equal(reference.Select(r => (r.Start, r.End, r.State, r.Protection, r.Pages)), actual);
            }
        }
        finally
        {
            lock (HostViewRegions.Gate)
                HostViewRegions.Replace(Window, 1024 * pageSize, HostMemory.MEM_FREE_STATE, 0);
        }
    }

    [Fact]
    public void QueriesAndProtectionChangesFindTheirRegionAmongMany()
    {
        var pageSize = (ulong)Environment.SystemPageSize;
        const int Count = 2000;
        try
        {
            lock (HostViewRegions.Gate)
            {
                for (var index = 0; index < Count; index++)
                    HostViewRegions.Replace(Window + (ulong)index * 2 * pageSize, pageSize, HostMemory.MEM_COMMIT, HostMemory.PAGE_READWRITE);
            }

            var probe = Window + 1500UL * 2 * pageSize;
            lock (HostViewRegions.Gate)
                HostViewRegions.ChangeProtection(probe, pageSize, HostMemory.PAGE_READONLY);
            Assert.True(HostViewRegions.TryQuery(probe, out var info));
            Assert.Equal(HostMemory.PAGE_READONLY, info.Protect);
            Assert.Equal(probe, info.BaseAddress);
            Assert.True(HostViewRegions.TryQuery(probe - 2 * pageSize, out var before));
            Assert.Equal(HostMemory.PAGE_READWRITE, before.Protect);
            Assert.False(HostViewRegions.TryQuery(probe + pageSize, out _));
        }
        finally
        {
            lock (HostViewRegions.Gate)
                HostViewRegions.Replace(Window, (ulong)Count * 2 * pageSize, HostMemory.MEM_FREE_STATE, 0);
        }
    }
}
