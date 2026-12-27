// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The device-address table keeps its runs and entries between rebuilds (MetalDeviceAddressTable.Rebuild): only the pages a
// mapping change touched or a span gained or lost are resolved and cut again, and everything when the changes are unknown.
// The table comes out as a full rebuild's would, byte for byte.
[Collection("MetalDeviceAddressIncremental")]
public sealed class MetalDeviceAddressIncrementalTests : IDisposable
{
    private const ulong Page = 0x4000;
    private const ulong Base = 0x10_0000_0000;
    private readonly MetalDeviceAddressTable.IncrementalMode _mode = MetalDeviceAddressTable.Incremental;

    public void Dispose() => MetalDeviceAddressTable.Incremental = _mode;

    // Every page backed, contiguous, one granule per 1 MiB; a journal the test writes.
    private sealed class Memory : IMetalGranuleRuns
    {
        public int Resolutions;
        public long Version;
        public bool Known = true;
        public ulong Shift;
        public readonly List<(long Version, ulong Address, ulong Size)> Journal = [];

        public long PartitionVersion => 1;

        public bool TryResolveGranuleRun(ulong gpuVa, ulong size, ulong page, out ulong backingOffset, out ulong length, out int granule)
        {
            Resolutions++;
            backingOffset = gpuVa - Base + Shift;
            granule = (int)(backingOffset >> 20);
            length = Math.Min(size, ((ulong)(granule + 1) << 20) - backingOffset);
            return true;
        }

        public (int Id, ulong End, ulong GpuAddress) WindowAt(ulong backingOffset) => (0, ulong.MaxValue, 0x1_0000_0000 + backingOffset);

        public bool TryCollectBackingChanges(long since, List<(ulong Address, ulong Size)> changes, out long now)
        {
            changes.Clear();
            now = Version;
            if (!Known || since == long.MinValue)
            {
                return false;
            }

            changes.AddRange(Journal.Where(entry => entry.Version > since).Select(entry => (entry.Address, entry.Size)));
            return true;
        }

        public void Change(ulong address, ulong size) => Journal.Add((++Version, address, size));
    }

    private static readonly (ulong Address, ulong Size)[] Spans =
    [
        (Base, 4 * Page),
        (Base + 0x10_0000, 8 * Page),
        (Base + 0x40_0000, 0x18_0000),
    ];

    private static int Rebuild(MetalDeviceAddressTable table, Memory memory, (ulong Address, ulong Size)[] spans)
    {
        table.Rebuild(memory, visit =>
        {
            foreach (var (address, size) in spans)
            {
                visit(address, size);
            }
        }, 1024);
        return table.SpansResolved;
    }

    private static (ulong, ulong, ulong)[] Full(Memory memory, (ulong Address, ulong Size)[] spans)
    {
        var mode = MetalDeviceAddressTable.Incremental;
        MetalDeviceAddressTable.Incremental = MetalDeviceAddressTable.IncrementalMode.Off;
        try
        {
            var table = new MetalDeviceAddressTable();
            Rebuild(table, memory, spans);
            return [.. table.Entries];
        }
        finally
        {
            MetalDeviceAddressTable.Incremental = mode;
        }
    }

    [Fact]
    public void OnlyNewOrChangedSpansAreResolvedAgainAndTheEntriesMatchAFullRebuild()
    {
        MetalDeviceAddressTable.Incremental = MetalDeviceAddressTable.IncrementalMode.On;
        var memory = new Memory();
        var table = new MetalDeviceAddressTable();
        Assert.Equal(3, Rebuild(table, memory, Spans));

        // Nothing changed: every span keeps its runs.
        Assert.Equal(0, Rebuild(table, memory, Spans));
        Assert.Equal(Full(memory, Spans), table.Entries);

        // A change inside the second span resolves it alone.
        memory.Change(Base + 0x10_0000 + Page, Page);
        Assert.Equal(1, Rebuild(table, memory, Spans));

        // A new span is resolved; a span gone is dropped.
        (ulong, ulong)[] moved = [Spans[0], Spans[2], (Base + 0x80_0000, 2 * Page)];
        Assert.Equal(1, Rebuild(table, memory, moved));
        Assert.Equal(Full(memory, moved), table.Entries);

        // Unknown changes resolve every span.
        memory.Known = false;
        Assert.Equal(3, Rebuild(table, memory, moved));
    }

    [Fact]
    public void TheGranulesOfWhatWasMappedAgainAreCollectedUntilTheyAreCleared()
    {
        MetalDeviceAddressTable.Incremental = MetalDeviceAddressTable.IncrementalMode.On;
        var memory = new Memory();
        var table = new MetalDeviceAddressTable();
        Rebuild(table, memory, Spans);
        Assert.True(table.Remapped.IsEmpty);
        memory.Change(Base + 0x40_0000 + 0x10_0000, Page);
        Rebuild(table, memory, Spans);
        // The third span's second granule, then a new span's as well.
        Assert.Equal([5], Granules(table));
        Rebuild(table, memory, [.. Spans, (Base + 0x80_0000, 2 * Page)]);
        Assert.Equal([5, 8], Granules(table));
        table.Remapped.Clear();
        Rebuild(table, memory, Spans);
        // What went is mapped no more: no granule of the table.
        Assert.Empty(Granules(table));

        static List<int> Granules(MetalDeviceAddressTable table)
        {
            var granules = new List<int>();
            foreach (var granule in table.Remapped)
            {
                granules.Add(granule);
            }

            return granules;
        }
    }

    // =verify resolves the kept spans as well and fails when the backing moved without a journalled change.
    [Fact]
    public void VerifyFailsOnABackingChangeTheJournalDidNotName()
    {
        MetalDeviceAddressTable.Incremental = MetalDeviceAddressTable.IncrementalMode.Verify;
        var memory = new Memory();
        var table = new MetalDeviceAddressTable();
        Rebuild(table, memory, Spans);
        Rebuild(table, memory, Spans);
        memory.Shift = 0x20_0000;
        Assert.Throws<InvalidOperationException>(() => Rebuild(table, memory, Spans));
    }

    // Pages mapped one by one onto a backing of 1 MiB granules cut into windows, as the guest maps and unmaps them; every
    // change is journalled, as the view log of the guest process journals it.
    private sealed class PagedMemory : IMetalGranuleRuns
    {
        public const ulong Pages = 2048;
        private const int GranulePages = 64;
        public readonly ulong?[] Backing = new ulong?[Pages];
        public readonly bool[] Trapped = new bool[4096];
        private readonly List<(long Version, ulong Address, ulong Size)> _journal = [];
        private ulong _windowPages = 256;
        private long _version;

        public long PartitionVersion { get; private set; } = 1;

        public long TrapVersion { get; private set; } = 1;

        public ulong TrapChunkBytes => Page;

        public int TrapChunkCount => Trapped.Length;

        public int CopyTrapChunks(Span<byte> chunks)
        {
            for (var chunk = 0; chunk < chunks.Length; chunk++)
            {
                chunks[chunk] = Trapped[chunk] ? (byte)1 : (byte)0;
            }

            return Trapped.Count(static trapped => trapped);
        }

        public void Trap(int chunk, bool trapped)
        {
            Trapped[chunk] = trapped;
            TrapVersion++;
        }

        public void Set(ulong page, ulong count, ulong? backing)
        {
            for (var index = 0UL; index < count; index++)
            {
                Backing[page + index] = backing + index;
            }

            _journal.Add((++_version, Base + (page * Page), count * Page));
        }

        public void CutWindows(ulong pages)
        {
            _windowPages = pages;
            PartitionVersion++;
        }

        public bool TryResolveGranuleRun(ulong gpuVa, ulong size, ulong page, out ulong backingOffset, out ulong length, out int granule)
        {
            Assert.Equal(0UL, (gpuVa - Base) % Page);
            var first = (gpuVa - Base) / Page;
            (backingOffset, length, granule) = (0, 0, -1);
            if (Backing[first] is not { } backing)
            {
                return false;
            }

            var count = 1UL;
            while (count < size / Page && Backing[first + count] == backing + count && (backing + count) % GranulePages != 0)
            {
                count++;
            }

            (backingOffset, length, granule) = (backing * Page, count * Page, (int)(backing / GranulePages));
            return true;
        }

        public (int Id, ulong End, ulong GpuAddress) WindowAt(ulong backingOffset)
        {
            var window = backingOffset / (_windowPages * Page);
            return ((int)window, (window + 1) * _windowPages * Page, ((window + 1) << 40) + (backingOffset % (_windowPages * Page)));
        }

        public bool TryCollectBackingChanges(long since, List<(ulong Address, ulong Size)> changes, out long now)
        {
            changes.Clear();
            now = _version;
            if (since < 0)
            {
                return false;
            }

            changes.AddRange(_journal.Where(entry => entry.Version > since).Select(static entry => (entry.Address, entry.Size)));
            return true;
        }
    }

    private static MetalDeviceAddressTable BuildWhole(PagedMemory memory, SpanSet spans)
    {
        var mode = MetalDeviceAddressTable.Incremental;
        MetalDeviceAddressTable.Incremental = MetalDeviceAddressTable.IncrementalMode.Off;
        try
        {
            var table = new MetalDeviceAddressTable();
            table.Rebuild(memory, spans.ForEach, 4096);
            return table;
        }
        finally
        {
            MetalDeviceAddressTable.Incremental = mode;
        }
    }

    private static byte[] Bytes(MetalDeviceAddressTable table, MetalWindowSet? named)
    {
        var bytes = new byte[table.ByteSize];
        table.Write(bytes, named);
        return bytes;
    }

    // Thousands of random maps, unmaps, remaps in place, spans registered without backing or left without it, window
    // moves and trapped chunks, several of them between two rebuilds.
    [Theory]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(3, true)]
    public void AnUpdatedTableIsTheOneAFullRebuildMakes(int seed, bool traps)
    {
        MetalDeviceAddressTable.Incremental = MetalDeviceAddressTable.IncrementalMode.Verify;
        var random = new Random(seed);
        var memory = new PagedMemory();
        var spans = new SpanSet();
        var table = new MetalDeviceAddressTable();
        table.Rebuild(memory, spans.ForEach, 4096);
        _ = table.TakeRebuildCounters();
        for (var step = 0; step < 1500; step++)
        {
            for (var change = random.Next(4); change > 0; change--)
            {
                var page = (ulong)random.Next((int)PagedMemory.Pages - 80);
                var count = (ulong)random.Next(1, random.Next(4) == 0 ? 80 : 6);
                // Often the backing that continues the page before, so runs join across the change.
                var backing = page != 0 && random.Next(2) == 0 && memory.Backing[page - 1] is { } before
                    ? before + 1 : (ulong)random.Next(4000 - 80);
                switch (random.Next(8))
                {
                    case < 4:
                        memory.Set(page, count, backing);
                        spans.Add(Base + (page * Page), count * Page);
                        break;
                    case < 6:
                        spans.Remove(Base + (page * Page), count * Page);
                        memory.Set(page, count, null);
                        break;
                    case 6:
                        // The registry alone: a span with nothing behind it, or one whose edges fall inside pages.
                        if (random.Next(2) == 0)
                        {
                            spans.Add(Base + (page * Page) + 0x1000, count * Page);
                        }
                        else
                        {
                            spans.Remove(Base + (page * Page) + 0x1000, count * Page);
                        }

                        break;
                    default:
                        // The backing alone: remapped under a span that stays.
                        memory.Set(page, count, backing);
                        break;
                }
            }

            if (random.Next(40) == 0)
            {
                memory.CutWindows((ulong)(64 << random.Next(4)));
            }

            if (traps && random.Next(20) == 0)
            {
                memory.Trap(random.Next(memory.Trapped.Length), random.Next(3) != 0);
            }

            table.Rebuild(memory, spans.ForEach, 4096);
            var whole = BuildWhole(memory, spans);
            Assert.Equal(whole.Entries, table.Entries);
            Assert.Equal(whole.EntryGranules.ToArray(), table.EntryGranules.ToArray());
            Assert.Equal(whole.EntryWindows.ToArray(), table.EntryWindows.ToArray());
            Assert.Equal(whole.EntryTrapPages.ToArray(), table.EntryTrapPages.ToArray());
            Assert.True(whole.Granules.SetEquals(table.Granules));
            Assert.True(whole.Windows.SetEquals(table.Windows));
            Assert.Equal(
                (whole.SpanBytes, whole.SpanCount, whole.TrapEntryCount, whole.TrapBytes, whole.TrapUnflagged, whole.PartitionVersion, whole.TrapVersion),
                (table.SpanBytes, table.SpanCount, table.TrapEntryCount, table.TrapBytes, table.TrapUnflagged, table.PartitionVersion, table.TrapVersion));
            var named = new MetalWindowSet();
            named.Add(1);
            Assert.Equal(Bytes(whole, named), Bytes(table, named));
        }

        var (rebuilds, full, _) = table.TakeRebuildCounters();
        Assert.Equal((1500L, 0L), (rebuilds, full));
    }

    // A rebuild that finds no page changed leaves the table's bytes and their version alone: the upload copies them.
    [Fact]
    public void ARebuildWithNothingChangedKeepsTheGeneration()
    {
        MetalDeviceAddressTable.Incremental = MetalDeviceAddressTable.IncrementalMode.On;
        var memory = new PagedMemory();
        var spans = new SpanSet();
        memory.Set(0, 32, 64);
        spans.Add(Base, 32 * Page);
        var table = new MetalDeviceAddressTable();
        table.Rebuild(memory, spans.ForEach, 4096);
        var generation = table.Generation;
        table.Rebuild(memory, spans.ForEach, 4096);
        Assert.Equal(generation, table.Generation);

        // A mapping change no span holds changes nothing either way; one a span holds does.
        memory.Set(1000, 1, 7);
        table.Rebuild(memory, spans.ForEach, 4096);
        Assert.Equal(1, table.Count);
        memory.Set(8, 1, 7);
        table.Rebuild(memory, spans.ForEach, 4096);
        Assert.Equal(3, table.Count);
        Assert.NotEqual(generation, table.Generation);
    }
}
