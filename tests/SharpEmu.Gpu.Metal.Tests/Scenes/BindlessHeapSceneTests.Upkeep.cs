// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// What a view's upkeep leaves out (MetalRenderHost.HeapCompare.cs, MetalRenderHost.CollectChangedHeapEntries), and that
/// no change is lost with it: each way a record or a texture can change under a held view, with the shortcut and without.
/// </summary>
public sealed partial class BindlessHeapSceneTests
{
    private static readonly int[] LowKeys = Enumerable.Range(0, Lanes).Select(lane => lane % 4).ToArray();
    private static readonly int[] HighKeys = Enumerable.Range(0, Lanes).Select(lane => 4 + lane % 4).ToArray();

    // A view of records of 4 textures, read through records 0 to 3 until it holds their elements.
    private static Heap HeldLowRecords(SceneRig rig, bool oneCompare, int records = 8, bool ownPage = false)
    {
        rig.Host.HeapScanEnabled = true;
        rig.Host.HeapEagerEnabled = false;
        rig.Host.HeapOneCompareEnabled = oneCompare;
        rig.Host.HeapOneCompareVerify = 1;
        var heap = Build(rig, textures: 4, records, tableRecords: records, ownPage);
        _ = Pass(rig, heap, LowKeys);
        AssertPass(rig, heap, LowKeys, key => Expected(key), "held");
        return heap;
    }

    private static void AssertPass(SceneRig rig, Heap heap, int[] keys, Func<int, float[]> expected, string what)
    {
        var result = Pass(rig, heap, keys);
        for (var lane = 0; lane < Lanes; lane++)
        {
            AssertTexel(result[lane], expected(keys[lane]), $"{what}: lane {lane} key {keys[lane]}");
        }
    }

    // The guest writes the memory of every texture of a view between two submissions: the next dispatch reads the new
    // texels of all of them, and their pages are watched again with one wait for the guest process instead of one each.
    [Fact]
    public void TexturesWrittenTogetherAreWatchedAgainWithOneWait()
    {
        const int textures = 8;
        using var rig = CreateRig();
        if (rig is null) return;
        var heap = Build(rig, textures, textures, textures);
        var keys = Enumerable.Range(0, Lanes).Select(lane => lane % textures).ToArray();
        _ = Pass(rig, heap, keys);
        AssertPass(rig, heap, keys, key => Expected(key), "held");
        var apart = Waits(together: false, shift: 1);
        var together = Waits(together: true, shift: 2);
        Assert.Equal(textures - 1, apart - together);

        // The waits of a pass over textures the guest has just written, each now of the colour of the one shift further.
        int Waits(bool together, int shift)
        {
            rig.Host.HeapWatchTogether = together;
            var images = (IGuestImageStore)rig.Host.ImageCache;
            for (var texture = 0; texture < textures; texture++)
            {
                Assert.True(images.MarkCpuWrite(heap.Textures[texture], 4));
                rig.Memory.Write<uint>(heap.Textures[texture], Enumerable.Repeat(Colour(texture + shift), TextureBytes / 4).ToArray());
            }

            var before = rig.ProtectionConfirmations;
            AssertPass(rig, heap, keys, key => Expected(key + shift), $"written, together={together}");
            return rig.ProtectionConfirmations - before;
        }
    }

    // A held record and one no shader has read yet are written, by the CPU before a submission and by the stream inside
    // one: each is read by the next dispatch, whether one compare looks for them or two.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARewrittenRecordIsReadByTheNextDispatchWithOneCompareOrTwo(bool oneCompare)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var heap = HeldLowRecords(rig, oneCompare);
        var compares = rig.Host.HeapCompares;
        for (var pass = 0; pass < 3; pass++)
        {
            AssertPass(rig, heap, LowKeys, key => Expected(key), "unchanged");
        }

        // Nothing changed: the one compare found nothing, and nothing was resolved again.
        Assert.Equal(oneCompare, rig.Host.HeapCompares > compares);
        Assert.Equal(0, rig.Host.HeapComparesChanged);

        WriteRecord(rig, heap, 1, 3);
        WriteRecord(rig, heap, 6, 0);
        AssertPass(rig, heap, LowKeys, key => Expected(key == 1 ? 3 : key), "held record written");
        AssertPass(rig, heap, HighKeys, key => key == 6 ? Expected(0) : Zero, "record written before any read");

        // The stream writes record 2 between two dispatches of one submission.
        var address = heap.Table + 2 * RecordBytes;
        var words = Descriptors.Texture(heap.Textures[0], Rgba8, 1, 1, type: Type2DArray, depthOrLastLayer: 1);
        rig.Memory.Write<uint>(heap.Output, new uint[Lanes * 4]);
        rig.Memory.Write<uint>(heap.Output + KeyOffset, LowKeys.Select(key => (uint)key << 4).ToArray());
        uint[] userData = [Descriptors.Lo(heap.Block), Descriptors.Hi(heap.Block)];
        var stream = rig.Dispatch(new ScenePm4(), Program, userData, 1, threadsX: Lanes);
        stream.Packet(ScenePm4.OpWriteData, [1u << 8, (uint)address, (uint)(address >> 32), .. words]);
        rig.Submit(rig.Dispatch(stream, Program, userData, 1, threadsX: Lanes));
        var result = rig.Read<float>(heap.Output, Lanes * 4);
        for (var lane = 0; lane < Lanes; lane++)
        {
            AssertTexel(result.AsSpan(lane * 4, 4).ToArray(), Expected(LowKeys[lane] switch { 1 => 3, 2 => 0, var key => key }), $"stream write: lane {lane}");
        }

        AssertPass(rig, heap, LowKeys, key => Expected(key switch { 1 => 3, 2 => 0, _ => key }), "after the stream write");
        Assert.Equal(0, rig.Host.HeapCompareMissed);
        Assert.Empty(rig.Fatals);
    }

    // A heap of a title's size is compared in blocks, by the worker alone or with others: a record written in any of them is read
    // by the next dispatch, and none is found changed that was not written.
    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    public void ARecordWrittenAnywhereInALargeHeapIsReadByTheNextDispatch(int helpers)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var set = SharpEmu.HLE.Diagnostics.LiveSwitches.HeapCompareThreads.Value;
        SharpEmu.HLE.Diagnostics.LiveSwitches.HeapCompareThreads.SetNow(helpers);
        try
        {
            const int records = 24 * 1024;
            var heap = HeldLowRecords(rig, oneCompare: true, records);
            var compares = rig.Host.HeapCompares;
            AssertPass(rig, heap, LowKeys, key => Expected(key), "unchanged");
            Assert.True(rig.Host.HeapCompares > compares);
            Assert.Equal(0, rig.Host.HeapComparesChanged);
            var changed = 0;
            foreach (var record in new[] { 2, 2047, 2048, 12_345, records - 1 })
            {
                WriteRecord(rig, heap, record, (record + 1) % 4);
                var keys = Enumerable.Range(0, Lanes).Select(lane => lane % 2 == 0 ? record : 1).ToArray();
                AssertPass(rig, heap, keys, key => Expected(key == record ? (record + 1) % 4 : 1), $"record {record}");
                Assert.Equal(++changed, rig.Host.HeapComparesChanged);
            }

            Assert.Equal(0, rig.Host.HeapCompareMissed);
            Assert.Empty(rig.Fatals);
        }
        finally
        {
            SharpEmu.HLE.Diagnostics.LiveSwitches.HeapCompareThreads.SetNow(set);
        }
    }

    // Submissions that are all queued before the worker comes to the first: the compare the first one makes began after the
    // guest's stores before every one of them, so the others make none, and each reads the records as the guest left them.
    // A record written after that is ordered by a submission queued later, which compares again.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SubmissionsQueuedBeforeAHeapWasComparedShareThatCompare(bool covered)
    {
        const int submissions = 6;
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.HeapOrderPointsCoveredForTest = covered;
        rig.Host.HeapCoveredMinBytes = 1;
        var heap = HeldLowRecords(rig, oneCompare: true);
        Assert.True(rig.Host.UsesCommandThread);
        var views = Enumerable.Range(0, submissions).Select(_ => SharedTable(rig, heap)).ToArray();
        var (compares, taken) = (rig.Host.HeapCompares, rig.Host.HeapComparesCovered);
        WriteRecord(rig, heap, 1, 3);
        foreach (var view in views)
        {
            rig.Enqueue(ReadLow(rig, view));
        }

        AwaitQueued(rig);
        rig.Drain();
        // The changed record has the first submission compare twice: once more after its texture was resolved.
        Assert.Equal(covered ? 2 : submissions + 1, rig.Host.HeapCompares + rig.Host.HeapComparesChanged - compares);
        Assert.Equal(covered ? submissions - 1 : 0, rig.Host.HeapComparesCovered - taken);
        foreach (var view in views)
        {
            AssertLow(rig, view, key => Expected(key == 1 ? 3 : key));
        }

        WriteRecord(rig, heap, 2, 0);
        AssertPass(rig, heap, LowKeys, key => Expected(key switch { 1 => 3, 2 => 0, _ => key }), "written after the compare");
        // A frame ends between two of them: the first use in the next one compares, whatever the last compare stands for.
        (compares, taken) = (rig.Host.HeapCompares, rig.Host.HeapComparesCovered);
        rig.Enqueue(ReadLow(rig, views[0]));
        rig.Enqueue(ReadLow(rig, views[1]));
        AwaitQueued(rig);
        var preparations = 0;
        rig.Host.PreparationProbe = () =>
        {
            if (++preparations == 2)
            {
                rig.Host.NoteFlipForCompilingDraws();
            }
        };
        rig.Drain();
        rig.Host.PreparationProbe = null;
        Assert.Equal(2, preparations);
        Assert.Equal((2, 0), (rig.Host.HeapCompares - compares, rig.Host.HeapComparesCovered - taken));
        Assert.Equal(0, rig.Host.HeapCompareMissed);
        Assert.Empty(rig.Fatals);
    }

    public enum Between
    {
        StreamWrite,
        HostCopy,
        ShaderStore,
        ImageStore,
    }

    // Between two queued submissions the stream writes a record, the host copies one itself, or a dispatch stores over records,
    // into a buffer or an image: the compare made before that does not stand for the later submission.
    [Theory]
    [InlineData(Between.StreamWrite)]
    [InlineData(Between.HostCopy)]
    [InlineData(Between.ShaderStore)]
    [InlineData(Between.ImageStore)]
    public void AWriteOverTheRecordsBetweenQueuedSubmissionsHasThemComparedAgain(Between write)
    {
        const int records = 4096, stored = 64;
        using var rig = CreateRig();
        if (rig is null) return;
        var linearViews = MetalLinearWindowView.Enabled;
        // The image store goes to a texture of the cache's own, which guest memory learns of later.
        MetalLinearWindowView.Enabled = false;
        try
        {
            rig.Host.HeapOrderPointsCoveredForTest = true;
            var heap = HeldLowRecords(rig, oneCompare: true, records);
            Assert.True(rig.Host.UsesCommandThread);
            var (before, after) = (SharedTable(rig, heap), SharedTable(rig, heap));
            var address = heap.Table + 2 * RecordBytes;
            var words = Record(heap, texture: 0);
            var source = rig.Memory.Upload<uint>(words, 16);
            var (refused, taken, changed) = (rig.Host.HeapComparesUncoveredByWrite, rig.Host.HeapComparesCovered, rig.Host.HeapRecordsChanged);
            // A copy as parsed, which the host makes itself when nothing recorded writes the bytes.
            rig.Host.CommandProcessorWritesAtParse = write == Between.HostCopy;
            rig.Enqueue(ReadLow(rig, before));
            rig.Enqueue(write switch
            {
                Between.StreamWrite => new ScenePm4()
                    .Packet(ScenePm4.OpWriteData, [1u << 8, (uint)address, (uint)(address >> 32), .. words]).ToArray(),
                // DMA_DATA, memory to memory.
                Between.HostCopy => new ScenePm4()
                    .Packet(0x50, 0u, (uint)source, (uint)(source >> 32), (uint)address, (uint)(address >> 32), RecordBytes).ToArray(),
                // The results of both stores land on records nobody reads.
                Between.ShaderStore => ReadLow(rig, SharedTable(rig, heap, heap.Table + stored * RecordBytes)),
                _ => rig.Dispatch(new ScenePm4(), StoreTexels,
                    [.. Descriptors.Texture(heap.Table + stored * RecordBytes, Rgba8, 8, 8), 0], 1, threadsX: 8, threadsY: 8, threadIdComponents: 1).ToArray(),
            });
            rig.Enqueue(ReadLow(rig, after));
            AwaitQueued(rig);
            rig.Drain();
            // The written record was seen changed by the compare behind the write. Which of its two textures these dispatches
            // sample depends on how far the GPU is: its element waits for the command buffers that read it (PublishHeapImage).
            var written = write is Between.StreamWrite or Between.HostCopy;
            Assert.Equal(written ? 1 : 0, rig.Host.HeapRecordsChanged - changed);
            AssertLow(rig, before, key => Expected(key), except: written ? 2 : -1);
            AssertLow(rig, after, key => Expected(key), except: written ? 2 : -1);
            Assert.Equal(write != Between.StreamWrite, rig.Host.HeapComparesUncoveredByWrite > refused);
            // The submission whose shader stores through the heap is itself read under the first one's compare; the one behind
            // the write never is.
            Assert.Equal(write == Between.ShaderStore ? 1 : 0, rig.Host.HeapComparesCovered - taken);
            AssertPass(rig, heap, LowKeys, key => Expected(key == 2 && written ? 0 : key), "once the GPU is done");
            Assert.Equal(0, rig.Host.HeapCompareMissed);
            Assert.Empty(rig.Fatals);
        }
        finally
        {
            MetalLinearWindowView.Enabled = linearViews;
        }
    }

    // One group of 8x8 threads: image[x, y] = s8.
    private static readonly uint[] StoreTexels =
    [
        0x7E080208,                // v_mov_b32_e32 v4, s8
        0x7E0A0208,                // v_mov_b32_e32 v5, s8
        0x7E0C0208,                // v_mov_b32_e32 v6, s8
        0x7E0E0208,                // v_mov_b32_e32 v7, s8
        0xF0201F08, 0x00000400,    // image_store v[4:7], v[0:1], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
        0xBF810000,                // s_endpgm
    ];

    // Another access to the same table, with results of its own.
    private static Heap SharedTable(SceneRig rig, Heap heap, ulong output = 0)
    {
        var view = new Heap
        {
            Block = rig.Memory.Allocate(0x100),
            Table = heap.Table,
            Output = output != 0 ? output : rig.Memory.Allocate(KeyOffset + Lanes * 4),
            Textures = heap.Textures,
        };
        var block = new byte[0x100];
        Assert.True(rig.Memory.TryRead(heap.Block, block));
        rig.Memory.Write<byte>(view.Block, block);
        rig.Memory.Write<uint>(view.Block + 0x20, [Descriptors.Lo(view.Output), Descriptors.Hi(view.Output) & 0xFFFF]);
        rig.Memory.Write<uint>(view.Output + KeyOffset, LowKeys.Select(key => (uint)key << 4).ToArray());
        return view;
    }

    private static uint[] ReadLow(SceneRig rig, Heap view) =>
        rig.Dispatch(new ScenePm4(), Program, [Descriptors.Lo(view.Block), Descriptors.Hi(view.Block)], 1, threadsX: Lanes).ToArray();

    private static void AssertLow(SceneRig rig, Heap view, Func<int, float[]> expected, int except = -1)
    {
        var result = rig.Read<float>(view.Output, Lanes * 4);
        for (var lane = 0; lane < Lanes; lane++)
        {
            if (LowKeys[lane] != except)
            {
                AssertTexel(result.AsSpan(lane * 4, 4).ToArray(), expected(LowKeys[lane]), $"lane {lane} key {LowKeys[lane]}");
            }
        }
    }

    // Until the command thread has interpreted, and so queued, everything handed to it; the worker runs nothing meanwhile.
    private static void AwaitQueued(SceneRig rig)
    {
        var reached = 0;
        Assert.True(rig.Host.CommandStream.TryEnqueueControlBarrier(() => Volatile.Write(ref reached, 1), () => Volatile.Write(ref reached, -1)));
        Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref reached) != 0, TimeSpan.FromSeconds(20)), "the stream was not interpreted");
        Assert.Equal(1, Volatile.Read(ref reached));
    }

    // The guest writes a record, a shader's mark makes its entry from the new words, and the guest writes the old words
    // back before the next compare: the scan's copy never changed, and the entry's words are not the record's any more.
    // The entry is compared on its own. When it is forgotten instead, the verify mode finds it.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnEntryMadeFromWordsTheScanNeverSawTakesTheRecordAsItIs(bool forgotten)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        // Without the epoch a view is compared every 16 submissions, which leaves room for the writes between two compares.
        rig.Host.HeapEpochEnabled = false;
        rig.Host.HeapForgetsUnsyncedForTest = forgotten;
        var heap = HeldLowRecords(rig, oneCompare: true);
        _ = Pass(rig, heap, HighKeys);
        WriteRecord(rig, heap, 5, 3);
        AssertPass(rig, heap, HighKeys, key => Expected(key == 5 ? 3 : key % 4), "the entry read the new words");
        WriteRecord(rig, heap, 5, 1);
        var compares = rig.Host.HeapCompares;
        for (var pass = 0; pass < 20; pass++)
        {
            _ = Pass(rig, heap, LowKeys);
        }

        Assert.True(rig.Host.HeapCompares > compares, "the view was compared again");
        Assert.Equal(0, rig.Host.HeapComparesChanged);
        AssertPass(rig, heap, HighKeys, key => Expected(key % 4), "the old words again");
        Assert.Equal(forgotten ? 1 : 0, rig.Host.HeapCompareMissed);
        Assert.Equal(!forgotten, rig.Host.HeapEntriesResynced > 0);
    }

    // A record names a texture whose memory is not mapped yet: it reads null, and reads the texture once the memory is
    // mapped, although the record itself never changes.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARecordWhoseTextureIsMappedLaterIsReadThenWithoutAWrite(bool oneCompare)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        rig.Host.HeapScanEnabled = true;
        rig.Host.HeapOneCompareEnabled = oneCompare;
        rig.Host.HeapOneCompareVerify = 1;
        var heap = Build(rig, textures: 4, records: 8, tableRecords: 8);
        rig.UnmapRange(heap.Textures[2], TextureBytes);
        _ = Pass(rig, heap, LowKeys);
        for (var pass = 0; pass < 3; pass++)
        {
            AssertPass(rig, heap, LowKeys, key => key == 2 ? Zero : Expected(key), "unmapped");
        }

        rig.MapRange(heap.Textures[2], TextureBytes);
        rig.WriteGuest(heap.Textures[2], System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(Enumerable.Repeat(Colour(2), TextureBytes / 4).ToArray()));
        AssertPass(rig, heap, LowKeys, key => Expected(key), "mapped");
        Assert.Equal(0, rig.Host.HeapCompareMissed);
        Assert.Empty(rig.Fatals);
    }

    // An image that comes elsewhere in the frame has a pass look at no entry of the view; one over a texture of the view
    // has it look at that texture's entries, and every entry keeps reading what its record names.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnImageThatComesOverAHeapTextureIsNoticedAndOneElsewhereCostsNothing(bool setRanges)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.HeapSetRangesEnabled = setRanges;
        rig.Host.HeapPartialVerify = 1;
        var heap = HeldLowRecords(rig, oneCompare: true);
        // A longer table: one as long would take the first one's run over.
        var other = HeldLowRecords(rig, oneCompare: true, records: 16);
        AssertPass(rig, heap, LowKeys, key => Expected(key), "both held");
        var fullBySet = rig.Host.HeapFullBy[(int)MetalRenderHost.HeapFullPass.ImageSet];

        // The other view's records name new textures: their images come while the first view is not read.
        var visited = rig.Host.HeapSetVisited;
        var fresh = Build(rig, textures: 4, records: 8, tableRecords: 8);
        for (var record = 0; record < 4; record++)
        {
            rig.Memory.Write<uint>(other.Table + (ulong)record * RecordBytes,
                Descriptors.Texture(fresh.Textures[record], Rgba8, 1, 1, type: Type2DArray, depthOrLastLayer: 1));
        }

        AssertPass(rig, other, LowKeys, key => Expected(key), "new textures elsewhere");
        var passes = rig.Host.HeapSetPasses;
        var visitedElsewhere = rig.Host.HeapSetVisited - visited;
        AssertPass(rig, heap, LowKeys, key => Expected(key), "after images came elsewhere");
        Assert.Equal(setRanges, rig.Host.HeapSetPasses > passes);
        Assert.Equal(visitedElsewhere, rig.Host.HeapSetVisited - visited);
        Assert.Equal(setRanges, rig.Host.HeapFullBy[(int)MetalRenderHost.HeapFullPass.ImageSet] == fullBySet);

        // Records of the other view name the first one's textures as larger ones: images of another shape over the same
        // bytes, which replace or join those the first view holds.
        for (var record = 0; record < 4; record++)
        {
            rig.Memory.Write<uint>(other.Table + (ulong)record * RecordBytes,
                Descriptors.Texture(heap.Textures[record], Rgba8, 4, 4, type: Type2DArray, depthOrLastLayer: 1));
        }

        for (var pass = 0; pass < 3; pass++)
        {
            AssertPass(rig, other, LowKeys, key => Expected(key), $"larger textures over the same bytes, pass {pass}");
            AssertPass(rig, heap, LowKeys, key => Expected(key), $"the first view's textures again, pass {pass}");
        }

        Assert.Equal(setRanges, rig.Host.HeapSetVisited > visited + visitedElsewhere);
        Assert.Equal(0, rig.Host.HeapPartialMissed);
        Assert.Equal(0, rig.Host.HeapCompareMissed);
        Assert.Empty(rig.Fatals);
    }

    // A large texture lies over 80 small ones, as over what a title's streaming arena held before. Past the limit its entry
    // is looked up in full on every pass; within it the entry stands, and still notices a write into the bytes they share.
    [Theory]
    [InlineData(64, false)]
    [InlineData(1024, true)]
    public void ATextureOverManyOthersIsNotLookedUpOnEveryPass(int limit, bool stands)
    {
        const int small = 80;
        using var rig = CreateRig();
        if (rig is null) return;
        using var scope = new MemoMaxAliasesScope(limit);
        rig.Host.HeapPartialVerify = 1;
        rig.Host.HeapEagerEnabled = false;
        var heap = Build(rig, textures: 1, records: small + 1, tableRecords: small + 1);
        // Two layers of 256 bytes each for a small one; the large one's second layer, which the program samples in the
        // middle, starts at half the arena.
        const int smallBytes = 0x200;
        const int middle = 0xC000;
        var arena = rig.Memory.Allocate(TextureBytes, TextureBytes);
        rig.Memory.Write<uint>(arena, Enumerable.Repeat(Colour(0), TextureBytes / 4).ToArray());
        for (var texture = 0; texture < small; texture++)
        {
            rig.Memory.Write<uint>(arena + (ulong)texture * smallBytes, Enumerable.Repeat(Colour(texture % 16), smallBytes / 4).ToArray());
            rig.Memory.Write<uint>(heap.Table + (ulong)texture * RecordBytes,
                Descriptors.Texture(arena + (ulong)texture * smallBytes, Rgba8, 1, 1, type: Type2DArray, depthOrLastLayer: 1));
        }

        rig.Memory.Write<uint>(heap.Table + small * RecordBytes,
            Descriptors.Texture(arena, Rgba8, 128, 64, type: Type2DArray, depthOrLastLayer: 1));
        var first = Enumerable.Range(0, Lanes).ToArray();
        var rest = Enumerable.Range(0, Lanes).Select(lane => lane < small - Lanes ? Lanes + lane : small).ToArray();
        float[] Texel(int key) => Expected(key == small ? 0 : key % 16);
        // A record nothing has read yet is null on the pass that first reads it.
        _ = Pass(rig, heap, first);
        _ = Pass(rig, heap, rest);
        for (var pass = 0; pass < 2; pass++)
        {
            AssertPass(rig, heap, first, Texel, $"small textures, pass {pass}");
            AssertPass(rig, heap, rest, Texel, $"the texture over them, pass {pass}");
        }

        var stale = rig.Host.HeapStale;
        for (var pass = 0; pass < 4; pass++)
        {
            AssertPass(rig, heap, rest, Texel, $"unchanged, pass {pass}");
        }

        Assert.Equal(stands, rig.Host.HeapStale == stale);
        _ = ((IGuestImageStore)rig.Host.ImageCache).MarkCpuWrite(arena + middle, TextureBytes - middle);
        rig.Memory.Write<uint>(arena + middle, Enumerable.Repeat(Colour(9), (TextureBytes - middle) / 4).ToArray());
        AssertPass(rig, heap, rest, key => key == small ? Expected(9) : Texel(key), "written");
        Assert.Equal(0, rig.Host.HeapPartialMissed);
        Assert.Empty(rig.Fatals);
    }

    private readonly struct MemoMaxAliasesScope : IDisposable
    {
        private readonly int _saved = LiveSwitches.MemoMaxAliases.Value;

        public MemoMaxAliasesScope(int value) => LiveSwitches.MemoMaxAliases.SetNow(value);

        public void Dispose() => LiveSwitches.MemoMaxAliases.SetNow(_saved);
    }

    public enum BesideChange
    {
        Changed,
        Removed,
        RemovedAndMadeAgain,
    }

    // Another image lies over part of a heap texture's bytes, and the texture's entry stands as long as that one stays as
    // it was. It is written, dropped, or dropped and made again, while the texture's own image stays: the next pass looks
    // the entry up again. asThePassBegins: a guest thread does it after the pass has seen that it has to look and before
    // it holds the cache's lock.
    [Theory]
    [InlineData(BesideChange.Changed, false, true)]
    [InlineData(BesideChange.Changed, true, true)]
    [InlineData(BesideChange.Removed, false, true)]
    [InlineData(BesideChange.Removed, true, true)]
    [InlineData(BesideChange.RemovedAndMadeAgain, false, true)]
    [InlineData(BesideChange.RemovedAndMadeAgain, true, true)]
    [InlineData(BesideChange.Changed, true, false)]
    [InlineData(BesideChange.RemovedAndMadeAgain, true, false)]
    public void AnImageBesideAHeapTextureThatChangesOrGoesIsNoticed(BesideChange change, bool asThePassBegins, bool setRanges)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.HeapSetRangesEnabled = setRanges;
        rig.Host.HeapPartialVerify = 1;
        rig.Host.HeapEagerEnabled = false;
        var heap = Build(rig, textures: 4, records: 8, tableRecords: 8);
        for (var record = 0; record < 8; record++)
        {
            rig.Memory.Write<uint>(heap.Table + (ulong)record * RecordBytes,
                Descriptors.Texture(heap.Textures[record % 4], Rgba8, 64, 12, type: Type2DArray, depthOrLastLayer: 0));
        }

        _ = Pass(rig, heap, LowKeys);
        AssertPass(rig, heap, LowKeys, key => Expected(key), "held");
        var element = Assert.Single(rig.Host.HeapImageViews.Regions).View.First + 1;
        Assert.Equal([0], rig.Host.HeapStampOthersForTest(element));

        var cache = rig.Host.ImageCache;
        var beside = Make();
        AssertPass(rig, heap, LowKeys, key => Expected(key), "with another image beside it");
        Assert.Equal([1], rig.Host.HeapStampOthersForTest(element));
        AssertPass(rig, heap, LowKeys, key => Expected(key), "settled");
        var own = cache.FindImage(ref RequestOf(1, 0, 64, 12)[0]);
        var stale = rig.Host.HeapStale;
        AssertPass(rig, heap, LowKeys, key => Expected(key), "nothing changed");
        Assert.Equal(stale, rig.Host.HeapStale);

        if (asThePassBegins)
        {
            // A pass has to begin for something: the first texture's image moves.
            cache.GetImage(cache.FindImage(ref RequestOf(0, 0, 64, 12)[0])).NoteContentChanged();
            cache.Epochs.NoteBindingChanged();
            rig.Host.HeapPassStartsForTest = () =>
            {
                rig.Host.HeapPassStartsForTest = null;
                Change();
            };
        }
        else
        {
            Change();
        }

        AssertPass(rig, heap, LowKeys, key => Expected(key), $"{change}");
        Assert.Null(rig.Host.HeapPassStartsForTest);
        Assert.Equal(0, rig.Host.HeapPartialMissed);
        Assert.True(rig.Host.HeapStale > stale, "the entry was looked up again");
        Assert.Equal([change == BesideChange.Removed ? 0 : 1], rig.Host.HeapStampOthersForTest(element));
        Assert.Equal(own, cache.FindImage(ref RequestOf(1, 0, 64, 12)[0]));
        AssertPass(rig, heap, LowKeys, key => Expected(key), "after it");
        Assert.Equal(0, rig.Host.HeapPartialMissed);
        Assert.Empty(rig.Fatals);

        SharpEmu.Libs.Gpu.Images.ImageRequest[] RequestOf(int texture, ulong offset, uint width, uint height) =>
        [
            SharpEmu.Libs.Gpu.Images.ImageRequestBuilders.Texture(
                Descriptors.Texture(heap.Textures[texture] + offset, Rgba8, width, height, type: Type2DArray, depthOrLastLayer: 0),
                new SharpEmu.Libs.Gpu.Images.ShaderImageShape(
                    false, true, false, false, false, SharpEmu.Libs.Gpu.Images.TextureNumericClass.Float)).Request,
        ];

        // An image inside the second texture's bytes that is no level or layer of it: the cache keeps both.
        SharpEmu.Libs.Gpu.Buffers.ResourceSlotIdentifier Make()
        {
            var request = RequestOf(1, 0x400, 20, 4);
            var identifier = cache.FindImage(ref request[0]);
            _ = cache.AcquireTextureView(identifier, in request[0]);
            return identifier;
        }

        void Change()
        {
            if (change == BesideChange.Changed)
            {
                cache.GetImage(beside).NoteContentChanged();
                cache.Epochs.NoteBindingChanged();
                return;
            }

            using (cache.HoldForReacquire())
            {
                typeof(MetalImageCache).GetMethod("ReleaseImage", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
                    .Invoke(cache, [beside, MetalImageReleaseCause.Budget]);
            }

            if (change == BesideChange.RemovedAndMadeAgain)
            {
                beside = Make();
            }
        }
    }
}
