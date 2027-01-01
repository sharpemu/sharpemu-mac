// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Small heap views (MetalRenderHost.ResolveEagerHeapRecords, upstream 6b234a242): their records are resolved before
/// their first read, a view rewritten while commands still read it gets another run of elements, and a table whose records
/// hold pointers reads the descriptor each pointer leads to.
/// </summary>
public sealed partial class BindlessHeapSceneTests
{
    private static readonly int[] EightKeys = [.. Enumerable.Range(0, Lanes).Select(lane => lane % 8)];

    // The V# goes in a new resource block: the scene's memory has no write tracking, so the old block would be read as before.
    private static void NewBlock(SceneRig rig, Heap heap)
    {
        var block = rig.Memory.Allocate(0x100);
        rig.Memory.Write(block, rig.Memory.ReadRaw(heap.Block, 0x100));
        heap.Block = block;
    }

    // The guest writes its table at another address, with more records than any before it, so the view takes a new run. Its
    // first dispatch reads the textures; without the eager records it reads null until its marks come back.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ANewTableOfAKnownShapeIsReadByItsFirstDispatch(bool eager)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.HeapEagerEnabled = eager;
        const int textures = 4;
        var heap = Build(rig, textures, records: 8, tableRecords: 8);
        _ = Pass(rig, heap, EightKeys);
        _ = Pass(rig, heap, EightKeys);
        var made = rig.Host.HeapEagerEntries;

        heap.Table = rig.Memory.Allocate(40 * RecordBytes);
        for (var record = 0; record < 40; record++)
        {
            WriteRecord(rig, heap, record, (record + 1) % textures);
        }

        NewBlock(rig, heap);
        SetRecords(rig, heap, 40);
        var keys = Enumerable.Range(0, Lanes).Select(lane => lane % 40).ToArray();
        var first = Pass(rig, heap, keys);
        var second = Pass(rig, heap, keys);
        for (var lane = 0; lane < Lanes; lane++)
        {
            AssertTexel(first[lane], eager ? Expected((keys[lane] + 1) % textures) : Zero, $"eager={eager} first lane {lane} key {keys[lane]}");
            AssertTexel(second[lane], Expected((keys[lane] + 1) % textures), $"eager={eager} second lane {lane} key {keys[lane]}");
        }

        Assert.Equal(eager ? made + 40 : made, rig.Host.HeapEagerEntries);
    }

    // A guest that bakes a texture dispatches once and never again, so the first dispatch over a table of a shape no shader
    // has read must read the textures too: its program names the arrays it reads the table through.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheFirstDispatchOverATableOfAnUnknownShapeReadsIt(bool eager)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.HeapEagerEnabled = eager;
        const int textures = 4;
        var heap = Build(rig, textures, records: 8, tableRecords: 8);
        var first = Pass(rig, heap, EightKeys);
        for (var lane = 0; lane < Lanes; lane++)
        {
            AssertTexel(first[lane], eager ? Expected(EightKeys[lane] % textures) : Zero, $"eager={eager} lane {lane}");
        }

        Assert.Equal(eager ? 8 : 0, rig.Host.HeapEagerEntries);
    }

    // A record no shader reads can hold anything. One whose texels are not mapped makes no element, and is not asked for again
    // until the guest writes it.
    [Fact]
    public void AnEagerRecordThatNamesNoTextureMakesNoElement()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const int textures = 4;
        var heap = Build(rig, textures, records: 8, tableRecords: 8);
        rig.Memory.Write<byte>(heap.Table + 6 * RecordBytes, new byte[RecordBytes]);
        rig.Memory.Write<uint>(heap.Table + 7 * RecordBytes,
            Descriptors.Texture(0x9_0000_0000, Rgba8, 1, 1, type: Type2DArray, depthOrLastLayer: 1));
        var keys = Enumerable.Range(0, Lanes).Select(lane => lane % 4).ToArray();
        _ = Pass(rig, heap, keys);
        _ = Pass(rig, heap, keys);
        // Records 0 to 3 by their marks, 4 and 5 eagerly.
        Assert.Equal(6, rig.Host.HeapEntryCount);

        WriteRecord(rig, heap, 6, 1);
        var result = Pass(rig, heap, EightKeys);
        for (var lane = 0; lane < Lanes; lane++)
        {
            AssertTexel(result[lane], EightKeys[lane] switch { 7 => Zero, 6 => Expected(1), var key => Expected(key % textures) }, $"lane {lane}");
        }
    }

    // The guest rewrites a record while a command that reads it has not completed: the next dispatch reads the new texture
    // through another run, and the elements of the first one keep the textures it was recorded with. A command that has
    // completed reads nothing any more, so its run is changed in place.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARecordRewrittenUnderAPendingCommandKeepsItsTextureForThatCommand(bool pending)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const int textures = 4;
        var heap = Build(rig, textures, records: 8, tableRecords: 8);
        _ = Pass(rig, heap, EightKeys);
        _ = Pass(rig, heap, EightKeys);
        var region = Assert.Single(rig.Host.HeapImageViews.Regions);
        var slot = System.Numerics.BitOperations.TrailingZeroCount(region.Slots);
        var first = region.View.First;
        var before = Enumerable.Range(0, 8).Select(record => rig.Host.HeapElementForTest(slot, first + (uint)record)).ToArray();
        Assert.DoesNotContain(0ul, before);

        if (pending)
        {
            rig.Host.HeapCompletedSerialForTest = 0;
        }

        WriteRecord(rig, heap, 1, 3);
        var next = Pass(rig, heap, EightKeys);
        for (var lane = 0; lane < Lanes; lane++)
        {
            AssertTexel(next[lane], Expected(EightKeys[lane] == 1 ? 3 : EightKeys[lane] % textures), $"pending={pending} lane {lane}");
        }

        Assert.Equal(pending ? 1 : 0, rig.Host.HeapForks);
        Assert.Equal(pending ? 2 : 1, rig.Host.HeapImageViews.Regions.Count);
        var after = Enumerable.Range(0, 8).Select(record => rig.Host.HeapElementForTest(slot, first + (uint)record)).ToArray();
        Assert.Equal(pending, before.AsSpan().SequenceEqual(after));

        // Nothing changed since: the view keeps its run however many commands are pending.
        _ = Pass(rig, heap, EightKeys);
        Assert.Equal(pending ? 1 : 0, rig.Host.HeapForks);
    }

    // A camera turns away from records 4 to 7 for a while, their textures are uploaded again, and it turns back. A small view
    // has every record resolved before its first read, so they are kept however long nothing reads them; without the eager
    // records they are given up and read null once more.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARecordOfASmallViewNothingReadsForAWhileKeepsItsTexture(bool eager)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        rig.Host.HeapEagerEnabled = eager;
        var heap = Build(rig, textures: 8, records: 8, tableRecords: 8);
        _ = Pass(rig, heap, EightKeys);
        AssertPass(rig, heap, EightKeys, key => Expected(key), "all read");
        rig.Host.HeapReadPeriodEndsForTest = true;
        for (var pass = 0; pass < 4; pass++)
        {
            AssertPass(rig, heap, LowKeys, key => Expected(key), "half read");
        }

        for (var texture = 4; texture < 8; texture++) UploadAgain(rig, heap, texture);
        AssertPass(rig, heap, LowKeys, key => Expected(key), "uploaded again");
        Assert.Equal(eager, rig.Host.HeapUnreadDropped + rig.Host.HeapScanStaleDropped == 0);
        AssertPass(rig, heap, HighKeys, key => eager ? Expected(key) : Zero, "read again");
        AssertPass(rig, heap, HighKeys, key => Expected(key), "read twice");
    }

    private static void UploadAgain(SceneRig rig, Heap heap, int texture) =>
        rig.WriteGuest(heap.Textures[texture], System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(
            Enumerable.Repeat(Colour(texture), TextureBytes / 4).ToArray()));

    // A record's new texture is shown once the commands from before it are done. The same texture looked up again meanwhile
    // waits for the same commands: one that is looked up by every submission would never be shown otherwise.
    [Fact]
    public void ATextureLookedUpAgainWhileItWaitsWaitsNoLonger()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        rig.Host.HeapEagerEnabled = false;
        var heap = Build(rig, textures: 4, records: 8, tableRecords: 8);
        _ = Pass(rig, heap, LowKeys);
        AssertPass(rig, heap, LowKeys, key => Expected(key), "held");
        var region = Assert.Single(rig.Host.HeapImageViews.Regions);
        var slot = System.Numerics.BitOperations.TrailingZeroCount(region.Slots);
        var element = region.View.First + 1;

        rig.Host.HeapCompletedSerialForTest = 0;
        WriteRecord(rig, heap, 1, 3);
        _ = Pass(rig, heap, LowKeys);
        var waitsFor = rig.Host.HeapPublishAfterForTest(slot, element);
        Assert.NotNull(waitsFor);
        for (var pass = 0; pass < 3; pass++)
        {
            var stale = rig.Host.HeapStale;
            UploadAgain(rig, heap, 3);
            _ = Pass(rig, heap, LowKeys);
            Assert.True(rig.Host.HeapStale > stale, "the texture was looked up again");
            Assert.Equal(waitsFor, rig.Host.HeapPublishAfterForTest(slot, element));
        }

        // Another texture is not resident for the commands since: it waits for them.
        WriteRecord(rig, heap, 1, 2);
        _ = Pass(rig, heap, LowKeys);
        Assert.True(rig.Host.HeapPublishAfterForTest(slot, element) > waitsFor);

        rig.Host.HeapCompletedSerialForTest = null;
        _ = Pass(rig, heap, LowKeys);
        AssertPass(rig, heap, LowKeys, key => Expected(key == 1 ? 2 : key), "shown");
        Assert.Null(rig.Host.HeapPublishAfterForTest(slot, element));
        Assert.Empty(rig.Fatals);
    }

    // The waterfall over a table of 8-byte pointers: s_lshl_b32 s100, s100, 3; s_buffer_load_dwordx2 s[12:13], s[8:11], s100;
    // s_load_dwordx8 s[12:19], s[12:13], 0x20; the loop's branch goes three words further back.
    private const uint PointeeOffset = 0x20;

    private static readonly uint[] PointerProgram =
    [
        .. Patch(Program, (24, 0x8F648364), (26, 0xF4240304))[..29], 0xF40C0306, 0xFA000000 | PointeeOffset, 0xBF8CC07F,
        .. Patch(Program, (33, 0xBF89FFF0))[29..],
    ];

    private sealed class PointerTable
    {
        public required Heap Heap;
        public ulong[] Targets = [];
    }

    private static void WritePointer(SceneRig rig, PointerTable table, int record, ulong target) =>
        rig.Memory.Write<uint>(table.Heap.Table + (ulong)record * 8, [Descriptors.Lo(target), Descriptors.Hi(target)]);

    private static void WriteTarget(SceneRig rig, PointerTable table, int target, int texture) =>
        rig.Memory.Write<uint>(table.Targets[target] + PointeeOffset,
            Descriptors.Texture(table.Heap.Textures[texture], Rgba8, 1, 1, type: Type2DArray, depthOrLastLayer: 1));

    // Record r points at target r, whose T# (0x20 bytes past it) names texture r % textures.
    private static PointerTable BuildPointers(SceneRig rig, int textures, int records)
    {
        var table = new PointerTable { Heap = Build(rig, textures, records, records), Targets = new ulong[records] };
        FillPointers(rig, table, records);
        return table;
    }

    private static void FillPointers(SceneRig rig, PointerTable table, int records)
    {
        table.Targets = new ulong[records];
        table.Heap.Table = rig.Memory.Allocate((ulong)records * 8);
        for (var record = 0; record < records; record++)
        {
            table.Targets[record] = rig.Memory.Allocate(0x100);
            WriteTarget(rig, table, record, record % table.Heap.Textures.Length);
            WritePointer(rig, table, record, table.Targets[record]);
        }

        NewBlock(rig, table.Heap);
        rig.Memory.Write<uint>(table.Heap.Block + 0x10,
            [Descriptors.Lo(table.Heap.Table), Descriptors.Hi(table.Heap.Table) & 0xFFFF, (uint)records * 8, 0x00038FAC]);
    }

    private static void AssertPointers(SceneRig rig, PointerTable table, Func<int, float[]> expected, string what)
    {
        var result = Pass(rig, table.Heap, EightKeys, PointerProgram);
        for (var lane = 0; lane < Lanes; lane++)
        {
            AssertTexel(result[lane], expected(EightKeys[lane]), $"{what} lane {lane} key {EightKeys[lane]}");
        }
    }

    // Each record is read through its pointer. A null pointer reads null, and a rewritten pointer or a rewritten T# behind one
    // is read by the next dispatch. Under each way of finding what changed: the record scan, or the marked records alone.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void APointerTableReadsTheTextureEachPointerLeadsTo(bool scan)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.HeapScanEnabled = scan;
        const int textures = 4;
        var table = BuildPointers(rig, textures, records: 8);
        WritePointer(rig, table, 5, 0);
        _ = Pass(rig, table.Heap, EightKeys, PointerProgram);
        AssertPointers(rig, table, key => key == 5 ? Zero : Expected(key % textures), "held");

        WritePointer(rig, table, 1, table.Targets[3]);
        WritePointer(rig, table, 5, table.Targets[2]);
        AssertPointers(rig, table, key => Expected(key switch { 1 => 3, 5 => 2, _ => key % textures }), "rewritten pointers");

        WriteTarget(rig, table, 3, 0);
        AssertPointers(rig, table, key => Expected(key switch { 1 or 3 => 0, 5 => 2, _ => key % textures }), "rewritten descriptor");

        // The guest writes the next frame's table somewhere else: its first dispatch reads it.
        FillPointers(rig, table, 8);
        AssertPointers(rig, table, key => Expected(key % textures), "new table");
        Assert.Empty(rig.Fatals);
    }

    // A command that stores a descriptor behind a held pointer, in the same submission as the dispatch that reads it, starts
    // a new comparison; one to memory no record leads to does not.
    [Fact]
    public void AStreamWriteBehindAPointerIsReadByTheNextDispatchOfTheSubmission()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const int textures = 4;
        var table = BuildPointers(rig, textures, records: 8);
        _ = Pass(rig, table.Heap, EightKeys, PointerProgram);
        AssertPointers(rig, table, key => Expected(key % textures), "held");

        var address = table.Targets[2] + PointeeOffset;
        var words = Descriptors.Texture(table.Heap.Textures[1], Rgba8, 1, 1, type: Type2DArray, depthOrLastLayer: 1);
        rig.Memory.Write<uint>(table.Heap.Output, new uint[Lanes * 4]);
        uint[] userData = [Descriptors.Lo(table.Heap.Block), Descriptors.Hi(table.Heap.Block)];
        var stream = rig.Dispatch(new ScenePm4(), PointerProgram, userData, 1, threadsX: Lanes);
        stream.Packet(ScenePm4.OpWriteData, [1u << 8, (uint)address, (uint)(address >> 32), .. words]);
        rig.Submit(rig.Dispatch(stream, PointerProgram, userData, 1, threadsX: Lanes));
        var result = rig.Read<float>(table.Heap.Output, Lanes * 4);
        for (var lane = 0; lane < Lanes; lane++)
        {
            AssertTexel(result.AsSpan(lane * 4, 4).ToArray(), Expected(EightKeys[lane] == 2 ? 1 : EightKeys[lane] % textures), $"lane {lane}");
        }
    }
}
