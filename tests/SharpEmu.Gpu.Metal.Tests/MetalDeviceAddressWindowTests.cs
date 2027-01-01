// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.ShaderCompiler.Metal;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The device-address table over granule-sized windows, read by the real resolver
/// (sharpemu_resolve_device_address from resource_prelude.msl): runs are cut at granule
/// and window edges, every entry points into its own window, a shader reads the guest bytes
/// at addresses in each of them - also after a range moved a window edge off a granule edge -
/// and a lookup in an entry the table flags unnamed reports its granule, which the host then
/// names (the access itself reads the bytes here only because the probe names every window:
/// in a command buffer that did not name the window it reads zero, OwnMemorySceneTests).
/// </summary>
public sealed unsafe class MetalDeviceAddressWindowTests(ITestOutputHelper output)
{
    private const ulong GuestBase = MetalGuestWindowGranuleTests.GuestBase;
    private const ulong Granule = MetalGuestWindowGranuleTests.GranuleBytes;

    // Two mapped spans: one across granules 0..2, one inside granule 3.
    private static readonly (ulong Address, ulong Size)[] Spans =
    [
        (GuestBase + 0x0F0000, 0x200000),
        (GuestBase + 0x380000, 0x040000),
    ];

    // Addresses on both sides of every granule edge the first span crosses, inside the
    // second span, and two the table does not map.
    private static readonly ulong[] Probes =
    [
        GuestBase + 0x0F0004, GuestBase + 0x0FFFFC, GuestBase + 0x100000, GuestBase + 0x1FFFFC,
        GuestBase + 0x200000, GuestBase + 0x2EFFFC, GuestBase + 0x380010, GuestBase + 0x3BFFFC,
        GuestBase + 0x2F0000, GuestBase + 0x000010,
    ];

    private static readonly bool[] Mapped = [true, true, true, true, true, true, true, true, false, false];

    private static string KernelSource(bool flat, bool byteReports) =>
        "#include <metal_stdlib>\nusing namespace metal;\n" + Gen5MslTranslator.DeviceAddressPrelude(flat, byteReports) + """

        kernel void probe(device const Gen5AddressRange* ranges [[buffer(0)]],
                          constant uint& range_count [[buffer(1)]],
                          device uint* faults [[buffer(2)]],
                          device const ulong* addresses [[buffer(3)]],
                          device uint* results [[buffer(4)]],
                          uint tid [[thread_position_in_grid]])
        {
            Gen5RangeCache cache = { 0ul, 0ul, nullptr };
            results[tid] = sharpemu_load_device_dword(ranges, range_count, faults, 0u, cache, addresses[tid]);
        }
        """;

    private static uint Pattern(ulong address) => (uint)((address - GuestBase) * 2654435761UL) ^ 0x5A5A0000u;

    [Theory]
    [InlineData(false, false, false)]
    [InlineData(true, false, false)]
    [InlineData(false, true, false)]
    [InlineData(true, true, false)]
    [InlineData(false, false, true)]
    [InlineData(true, false, true)]
    public void ATableOverManyWindowsResolvesEveryMappedAddress(bool movedEdge, bool fineIndex, bool flat)
    {
        if (!RequireDevice())
        {
            return;
        }

        using var fixture = new Fixture(movedEdge: movedEdge, flat: flat);
        var table = fixture.Table;
        // A range across the edge at granule 1 moves it to 0x108000, which cuts granule 1's
        // run in two windows.
        var entries = movedEdge ? 5 : 4;
        Assert.Equal(entries, table.Count);
        Assert.Equal(movedEdge ? [0, 1, 1, 2, 3] : [0, 1, 2, 3], table.EntryGranules.ToArray());
        Assert.Equal([0, 1, 2, 3], table.Granules.ToArray());
        Assert.Equal(4, table.Windows.Count);
        Assert.Equal(entries, table.Entries.Select(entry => entry.Base).Distinct().Count());
        output.WriteLine($"entries={table.Count} windows={table.Windows.Count}");

        var results = fixture.Run(namedWindows: null, nameWindows: table.Windows, fineIndex);
        for (var index = 0; index < Probes.Length; index++)
        {
            Assert.Equal(Mapped[index] ? Pattern(Probes[index]) : 0u, results[index]);
        }

        Assert.Equal(0, fixture.Reach.TakeFeedback());
        Assert.Equal((0L, 0L), fixture.Reach.TakeCounters());
    }

    // An evaluated range is resolved to the granules of the entries it overlaps, which the host
    // names before the program runs: across a granule edge both, across a hole between two spans
    // the granules on either side, and none for a range the table does not map.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AGuestRangeResolvesToTheGranulesOfTheEntriesItOverlaps(bool movedEdge)
    {
        if (!RequireDevice())
        {
            return;
        }

        using var fixture = new Fixture(movedEdge: movedEdge);
        int[] Granules(ulong address, ulong size)
        {
            var granules = new MetalWindowSet();
            fixture.Table.AddGranulesOverlapping(address, size, granules);
            return granules.ToArray();
        }

        Assert.Equal([0], Granules(GuestBase + 0x0F0000, 0x10));
        Assert.Equal([0, 1], Granules(GuestBase + 0x0FFFF0, 0x20));
        Assert.Equal([1], Granules(GuestBase + 0x108000, 0x4));
        Assert.Equal([2, 3], Granules(GuestBase + 0x2E0000, 0x100000));
        Assert.Equal([0, 1, 2, 3], Granules(GuestBase, 0x400000));
        Assert.Empty(Granules(GuestBase + 0x2F0000, 0x10000));
        Assert.Empty(Granules(GuestBase, 0x10));
        Assert.Empty(Granules(GuestBase + 0x3C0000, 0x1000));
        Assert.Empty(Granules(GuestBase + 0x0F0000, 0));
    }

    // The submission reaches granules 0 and 1; the table flags the entries in the windows of
    // 2 and 3. The probe names every window, so the shader reads the guest bytes there and
    // reports both granules, which the host adds to the reach set and the title's
    // profile: the next table flags nothing and the next run reports no miss.
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void AMissInAnUnnamedGranuleNamesItFromTheNextSubmission(bool flat, bool byteReports)
    {
        if (!RequireDevice())
        {
            return;
        }

        var directory = Path.Combine(Path.GetTempPath(), $"sharpemu-reach-{Guid.NewGuid():N}");
        try
        {
            var profile = MetalDeviceAddressReachProfile.Open(directory, Granule);
            Assert.NotNull(profile);
            using var fixture = new Fixture(profile, flat: flat, byteReports: byteReports);
            fixture.Reach.Reached.Add(0);
            fixture.Reach.Reached.Add(1);
            var named = new MetalWindowSet();
            named.SetIntersection(fixture.Table.Granules, fixture.Reach.Reached);
            Assert.Equal([0, 1], named.ToArray());
            var namedWindows = new MetalWindowSet();
            fixture.Table.AddWindowsOfGranules(named, namedWindows);
            Assert.Equal(2, namedWindows.Count);

            var results = fixture.Run(namedWindows, nameWindows: fixture.Table.Windows);
            for (var index = 0; index < Probes.Length; index++)
            {
                Assert.Equal(Mapped[index] ? Pattern(Probes[index]) : 0u, results[index]);
            }

            Assert.Equal(2, fixture.Reach.TakeFeedback());
            Assert.Equal([0, 1, 2, 3], fixture.Reach.Reached.ToArray());
            var (misses, learned) = fixture.Reach.TakeCounters();
            Assert.Equal(2L, learned);
            // Six probes land there, in two granules; a byte is one report however many lanes store it.
            Assert.True(misses >= (byteReports ? 2 : 4), $"misses={misses}");
            output.WriteLine($"misses={misses} learned={learned}");

            named.SetIntersection(fixture.Table.Granules, fixture.Reach.Reached);
            namedWindows.Clear();
            fixture.Table.AddWindowsOfGranules(named, namedWindows);
            fixture.Run(namedWindows, nameWindows: namedWindows);
            Assert.Equal(0, fixture.Reach.TakeFeedback());
            Assert.Equal(0L, fixture.Reach.TakeCounters().Misses);

            // The profile holds what was learned, at the granule size it was learned at.
            var (bits, granules) = MetalDeviceAddressReachProfile.Load(Path.Combine(directory, MetalDeviceAddressReachProfile.FileName));
            Assert.Equal(20, bits);
            Assert.Equal(new HashSet<ulong> { 2, 3 }, granules);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    // SHARPEMU_METAL_V2_DA_REACH_RECENT: a granule only ranges name leaves when none has for a while and is not in a profile; one
    // a miss taught stays and is.
    [Fact]
    public void AGranuleOnlyRangesNamedLeavesAgain_OneAMissTaughtStays()
    {
        if (!RequireDevice())
        {
            return;
        }

        var directory = Path.Combine(Path.GetTempPath(), $"sharpemu-reach-{Guid.NewGuid():N}");
        try
        {
            // Earlier sessions reached granule 0, and learned nothing from a miss.
            MetalDeviceAddressReachProfile.Open(directory, Granule)!.Learn([0]);
            using var fixture = new Fixture();
            MetalDeviceAddressReach Open(bool recent) => new(fixture.Memory, MetalDeviceAddressReachProfile.Open(directory, Granule),
                MetalDeviceAddressReachProfile.Open(directory, Granule, MetalDeviceAddressReachProfile.MissedFileName), recent);
            Assert.Equal([0], Open(recent: false).Reached.ToArray());

            var now = 1_000_000L;
            var reach = Open(recent: true);
            reach.Clock = () => now;
            reach.RetireBytes = Granule;
            Assert.Empty(reach.Reached.ToArray());
            var one = new MetalWindowSet();
            one.Add(1);
            var two = new MetalWindowSet();
            two.Add(2);
            reach.NoteRange(one, 10);
            reach.NoteRange(two, 10);
            Assert.Equal(1, reach.LearnBeforeAccess(one));
            Assert.Equal(1, reach.LearnBeforeAccess(two));
            Marshal.WriteInt32(MetalNative.Send(reach.Buffer, MetalNative.Selector("contents")), MetalDeviceAddressReach.HeaderWords * 4, 1 << 3);
            Assert.Equal(1, reach.TakeFeedback());
            Assert.Equal([1, 2, 3], reach.Reached.ToArray());

            // Long enough, but not for enough submissions; then the other way round; then both. Granule 2 is named meanwhile.
            now += MetalDeviceAddressReach.KeepMilliseconds + 1;
            reach.Retire(recent: true, 10 + reach.KeepSubmissions);
            Assert.Equal([1, 2, 3], reach.Reached.ToArray());
            reach.NoteRange(two, 5000);
            now += MetalDeviceAddressReach.RetireMilliseconds;
            reach.Retire(recent: true, 5001);
            Assert.Equal([2, 3], reach.Reached.ToArray());
            // Granule 2 was named exactly that long ago.
            now += MetalDeviceAddressReach.KeepMilliseconds - MetalDeviceAddressReach.RetireMilliseconds;
            reach.Retire(recent: true, 9000);
            Assert.Equal([2, 3], reach.Reached.ToArray());
            now += MetalDeviceAddressReach.RetireMilliseconds;
            reach.Retire(recent: true, 9001);
            Assert.Equal([3], reach.Reached.ToArray());

            // Switched off, all of it is back; on again, what no range named lately is gone at once.
            reach.Retire(recent: false, 9002);
            Assert.Equal([0, 1, 2, 3], reach.Reached.ToArray());
            reach.Retire(recent: true, 9003);
            Assert.Equal([3], reach.Reached.ToArray());

            // A handle nothing evaluated: everything, for good.
            Assert.True(reach.NameAllReached());
            Assert.False(reach.NameAllReached());
            now += 10 * MetalDeviceAddressReach.KeepMilliseconds;
            reach.Retire(recent: true, 90_000);
            Assert.Equal([0, 1, 2, 3], reach.Reached.ToArray());

            // The next session knows what the miss taught, and without the switch also what earlier ones reached.
            Assert.Equal([3], Open(recent: true).Reached.ToArray());
            Assert.Equal([0, 3], Open(recent: false).Reached.ToArray());
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    // SHARPEMU_METAL_V2_DEVICE_ADDRESS_TABLE_MEMO: the next submission's table is the last one's bytes while the entries
    // and the named windows are the same, and is written again as soon as either moves.
    [Fact]
    public void TheMemoCopiesTheTableOnlyWhileItsEntriesAndNamedWindowsStand()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var fixture = new Fixture();
        var table = fixture.Table;
        var memo = new MetalDeviceAddressTableMemo();
        byte[] Direct(MetalWindowSet? named)
        {
            var bytes = new byte[table.ByteSize];
            table.Write(bytes, named);
            return bytes;
        }

        byte[] Memo(MetalWindowSet? named)
        {
            // Not cleared: a copy must overwrite every byte the ring held before.
            var bytes = Enumerable.Repeat((byte)0xA5, table.ByteSize).ToArray();
            memo.Write(table, bytes, named);
            return bytes;
        }

        var named = new MetalWindowSet();
        named.Add(fixture.Table.EntryWindows[0]);
        Assert.Equal(Direct(named), Memo(named));
        Assert.Equal((1L, 0L), (memo.Writes, memo.Copies));
        Assert.Equal(Direct(named), Memo(named));
        Assert.Equal((1L, 1L), (memo.Writes, memo.Copies));

        // Another named set flags other entries: written again.
        var all = new MetalWindowSet();
        all.CopyFrom(table.Windows);
        Assert.NotEqual(Direct(named), Direct(all));
        Assert.Equal(Direct(all), Memo(all));
        Assert.Equal((2L, 1L), (memo.Writes, memo.Copies));
        // No flags at all (reach off) is a table of its own.
        Assert.Equal(Direct(null), Memo(null));
        Assert.Equal((3L, 1L), (memo.Writes, memo.Copies));
        Assert.Equal(Direct(null), Memo(null));
        Assert.Equal((3L, 2L), (memo.Writes, memo.Copies));

        // The entries cut again (a window layout or trap change): written again, even with the same named windows.
        table.Recut(fixture.Memory);
        Assert.Equal(Direct(null), Memo(null));
        Assert.Equal((4L, 2L), (memo.Writes, memo.Copies));
    }

    private static byte[] Fine(MetalDeviceAddressTable table, MetalWindowSet? windows)
    {
        // Not cleared: the bytes of an earlier table must all go.
        var bytes = Enumerable.Repeat((byte)0xA5, table.FineByteSize(MetalDeviceAddressIndex.FineGranules)).ToArray();
        table.WriteFine(bytes, windows, MetalDeviceAddressIndex.FineGranules);
        return bytes;
    }

    private static byte[] Bytes(nint contents, int length) => new Span<byte>((void*)contents, length).ToArray();

    // SHARPEMU_METAL_V2_DA_FINE_INDEX: the kept table is written again only when its entries or its named windows move, and
    // never over the bytes of a version a submission can still read.
    [Fact]
    public void AKeptTableIsNeverWrittenOverWhileASubmissionReadsIt()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var fixture = new Fixture();
        var table = fixture.Table;
        using var versions = new MetalDeviceAddressTableVersions(fixture.Memory);
        ulong Take(MetalWindowSet? windows, ulong submission, ulong completed)
        {
            // With verify a table is kept at once.
            Assert.True(versions.TryTake(table, windows, submission, completed, verify: true, out var address));
            Assert.Equal(Fine(table, windows), Bytes(versions.Contents, Fine(table, windows).Length));
            return address;
        }

        var some = new MetalWindowSet();
        some.Add(table.EntryWindows[0]);
        var all = new MetalWindowSet();
        all.CopyFrom(table.Windows);

        var first = Take(some, submission: 1, completed: 0);
        var firstContents = versions.Contents;
        var firstBytes = Fine(table, some);
        var firstVersion = versions.Version;
        Assert.Equal(first, Take(some, 2, 0));
        Assert.Equal((1L, 1L), versions.Counts);
        Assert.Equal(firstVersion, versions.Version);

        // Submissions 1 and 2 are in flight: the table that names more windows goes somewhere else.
        var second = Take(all, 2, 0);
        Assert.NotEqual(first, second);
        Assert.NotEqual(firstVersion, versions.Version);
        Assert.Equal(firstBytes, Bytes(firstContents, firstBytes.Length));

        // The entries cut again are another table, whatever they say. Submission 2 has not completed: a third buffer.
        table.Recut(fixture.Memory);
        var third = Take(all, 3, 1);
        Assert.Equal(3, new HashSet<ulong> { first, second, third }.Count);

        // Submission 2 completed, but what was prepared in it can still be encoded in 3: a fourth.
        _ = Take(null, 3, 2);
        Assert.Equal(4, versions.BufferCount);
        Assert.Equal(firstBytes, Bytes(firstContents, firstBytes.Length));

        // Submission 4 began: a buffer comes back, with another table under a version of its own, and the one over goes.
        var fifth = Take(some, 4, 2);
        Assert.Contains(fifth, new[] { first, second });
        Assert.NotEqual(firstVersion, versions.Version);
        Assert.Equal(3, versions.BufferCount);
        Assert.StartsWith("da_fine_index=[writes=5 ", versions.TakeCounters());
        Assert.Equal("da_fine_index=[writes=0 write_kb=0 kept=0 settling=0 buffers=3]", versions.TakeCounters());
    }

    // A draw took its table in submission 1, which a commit ended before the draw was encoded: it is encoded in 2.
    [Fact]
    public void AKeptTableIsHeldForTheSubmissionAPreparedDrawIsEncodedIn()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var fixture = new Fixture();
        var table = fixture.Table;
        using var versions = new MetalDeviceAddressTableVersions(fixture.Memory);
        var some = new MetalWindowSet();
        some.Add(table.EntryWindows[0]);
        Assert.True(versions.TryTake(table, some, 1, 0, verify: true, out var first));
        versions.HoldSince(1, 2);
        Assert.True(versions.TryTake(table, table.Windows, 2, 1, verify: true, out _));
        Assert.True(versions.TryTake(table, null, 3, 1, verify: true, out var whileTwoRuns));
        Assert.NotEqual(first, whileTwoRuns);
        // What 1 took is not held for a draw prepared later.
        Assert.True(versions.TryTake(table, some, 4, 2, verify: true, out var afterwards));
        versions.HoldSince(5, 6);
        Assert.True(versions.TryTake(table, null, 7, 6, verify: true, out _));
        Assert.True(versions.BufferCount <= 3 && afterwards != 0);
    }

    // While a table changes with every submission none is kept; one that stands is, from its third submission on.
    [Fact]
    public void ATableIsKeptOnceItStood()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var fixture = new Fixture();
        var table = fixture.Table;
        using var versions = new MetalDeviceAddressTableVersions(fixture.Memory);
        bool Take(ulong submission) => versions.TryTake(table, null, submission, submission - 1, verify: false, out _);
        ulong serial = 1;
        for (; serial <= 20; serial++)
        {
            table.Recut(fixture.Memory);
            Assert.False(Take(serial));
            Assert.False(Take(serial));
        }

        Assert.Equal(0, versions.BufferCount);
        Assert.False(Take(serial++));
        Assert.True(Take(serial++));
        Assert.True(Take(serial++));
        Assert.Equal((1L, 1L), versions.Counts);
        Assert.Contains(" settling=41 ", versions.TakeCounters());
        table.Recut(fixture.Memory);
        Assert.False(Take(serial++));
        Assert.False(Take(serial++));
        Assert.True(Take(serial++));
        Assert.Equal((1L, 0L), versions.Counts);
    }

    [Fact]
    public void AnEmptyTableIsKeptToo()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var fixture = new Fixture();
        using var versions = new MetalDeviceAddressTableVersions(fixture.Memory);
        var table = new MetalDeviceAddressTable();
        table.Rebuild(fixture.Memory, static _ => { }, (int)Gen5MslTranslator.MaxAddressRangeCount);
        Assert.True(versions.TryTake(table, null, 1, 0, verify: true, out var address));
        Assert.NotEqual(0UL, address);
        Assert.Equal(0, table.Count);
        Assert.Equal(new byte[MetalDeviceAddressTable.EntryBytes], Bytes(versions.Contents, MetalDeviceAddressTable.EntryBytes));
        Assert.True(versions.TryTake(table, null, 2, 1, verify: true, out var again));
        Assert.Equal(address, again);
    }

    // A pixel program's report that lands while the host takes the others is there for the next take, and a trapped page's
    // byte may land after the word that announces it.
    [Fact]
    public void AByteReportThatLandsLateIsTakenLater()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var fixture = new Fixture();
        var words = new Span<uint>((void*)MetalNative.Send(fixture.Reach.Buffer, MetalNative.Selector("contents")), MetalDeviceAddressReach.HeaderWords);
        var granules = (byte*)MetalNative.Send(fixture.Reach.Buffer, MetalNative.Selector("contents")) +
            (words[MetalDeviceAddressReach.PixelBytesWord] * sizeof(uint));
        granules[2] = 1;
        Assert.Equal(1, fixture.Reach.TakeFeedback());
        Assert.Equal(0, granules[2]);
        granules[3] = 1;
        granules[2] = 1;
        Assert.Equal(1, fixture.Reach.TakeFeedback());
        Assert.Equal([2, 3], fixture.Reach.Reached.ToArray());
        Assert.Equal((3L, 2L), fixture.Reach.TakeCounters());
        Assert.Equal(0, fixture.Reach.TakeFeedback());
    }

    private sealed class Fixture : IDisposable
    {
        private readonly MetalGuestWindowGranuleTests.Backing _backing = new();
        private readonly MetalTransferHarness _harness;
        private readonly nint _pipeline;
        private readonly MetalFlatAddressTable? _flat;
        private ulong _serial;

        public Fixture(MetalDeviceAddressReachProfile? profile = null, bool movedEdge = false, bool flat = false, bool byteReports = false)
        {
            for (var address = GuestBase; address < GuestBase + MetalGuestWindowGranuleTests.BackingSize; address += 4)
            {
                _backing.TryWriteBacking(address, BitConverter.GetBytes(Pattern(address)));
            }

            Memory = new MetalGuestMemory(
                Device.Value, _backing, new MetalGuestWindowGranuleTests.BackingMemory(_backing),
                Granule, MetalGuestWindowGranuleTests.MaxWindowBytes);
            _harness = new MetalTransferHarness(Device.Value);
            if (movedEdge)
            {
                Memory.BeginSubmission(1, 0);
                Assert.True(Memory.TryResolveInPlace(GuestBase + 0x0F8000, 0x10000, out _));
                Assert.Equal(1L, Memory.WindowLayoutCounts.Moves);
                Memory.BeginSubmission(2, 1);
            }

            Table.Rebuild(Memory, visit =>
            {
                foreach (var (address, size) in Spans)
                {
                    visit(address, size);
                }
            }, (int)Gen5MslTranslator.MaxAddressRangeCount);
            Reach = new MetalDeviceAddressReach(Memory, profile);
            _pipeline = MetalGuestWindowResidencyTests.ComputePipeline(KernelSource(flat, byteReports), "probe");
            _flat = flat ? new MetalFlatAddressTable(Memory, Reach.FlatFeedback) : null;
        }

        public MetalGuestMemory Memory { get; }

        public MetalDeviceAddressTable Table { get; } = new();

        public MetalDeviceAddressReach Reach { get; }

        public uint[] Run(MetalWindowSet? namedWindows, MetalWindowSet nameWindows, bool fineIndex = false)
        {
            var size = fineIndex ? Table.FineByteSize(MetalDeviceAddressIndex.FineGranules) : Table.ByteSize;
            var tableBuffer = _harness.Buffer((ulong)size);
            var bytes = new Span<byte>((void*)MetalNative.Send(tableBuffer, MetalNative.Selector("contents")), size);
            if (fineIndex)
            {
                Table.WriteFine(bytes, namedWindows, MetalDeviceAddressIndex.FineGranules);
            }
            else
            {
                Table.Write(bytes, namedWindows);
            }

            var addresses = _harness.Buffer(MemoryMarshal.AsBytes(Probes.AsSpan()));
            var results = _harness.Buffer((ulong)(Probes.Length * sizeof(uint)));
            var count = (uint)Table.Count | MetalDeviceAddressIndex.IndexedFlag;

            _harness.Begin();
            var encoder = _harness.CommandBuffer.ComputeEncoder();
            encoder.SetComputePipelineState(_pipeline);
            var setBuffer = MetalNative.Selector("setBuffer:offset:atIndex:");
            if (_flat is { } flat)
            {
                _serial++;
                flat.Take(Table, namedWindows, _serial, _serial - 1);
                encoder.SetBuffer(MetalStage.Compute, flat.Buffer, (nuint)flat.Offset, 0);
            }
            else
            {
                encoder.SetBuffer(MetalStage.Compute, tableBuffer, 0, 0);
            }

            encoder.SetBytes(MetalStage.Compute, (nint)(&count), sizeof(uint), 1);
            encoder.SetBuffer(MetalStage.Compute, Reach.Buffer, 0, 2);
            encoder.SetBuffer(MetalStage.Compute, addresses, 0, 3);
            encoder.SetBuffer(MetalStage.Compute, results, 0, 4);
            var windows = new List<nint>();
            foreach (var id in nameWindows)
            {
                windows.Add(Memory.WindowBuffer(id));
            }

            var resident = windows.ToArray();
            fixed (nint* resources = resident)
            {
                encoder.UseResources( resources,
                    (nuint)resident.Length, Mtl.ResourceUsageRead | Mtl.ResourceUsageWrite);
            }

            encoder.DispatchThreads(
                new MtlSize { Width = (nuint)Probes.Length, Height = 1, Depth = 1 },
                new MtlSize { Width = (nuint)Probes.Length, Height = 1, Depth = 1 });
            encoder.EndEncoding();
            _harness.Submit();
            var read = _harness.Read(results, 0, (ulong)(Probes.Length * sizeof(uint)));
            return MemoryMarshal.Cast<byte, uint>(read).ToArray();
        }

        public void Dispose()
        {
            MetalNative.SendVoid(_pipeline, MetalNative.Selector("release"));
            _harness.Dispose();
            _flat?.Dispose();
            Memory.Dispose();
            _backing.Dispose();
        }
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Device-address windows run on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    private static Lazy<nint> Device => MetalGuestWindowResidencyTests.Device;
}
