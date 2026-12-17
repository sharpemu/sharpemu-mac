// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// A store into HTile words a depth-writing pass left stale (the depth texture holds the depth; the words are generated from
// it before anything reads them, MetalImageCache.PublishStaleHtiles). On the PS5 the DB wrote the words while the pass ran
// and the store lands over them, so memory holds the store and the rest of the slice the DB's words. The host generates
// the words ahead of the store in the stream (MetalImageCache.PublishUnderGpuWrite); generated at the next read instead,
// they landed over the store and the read answered the generated word.
public sealed partial class CompletionLandedWriteSceneTests
{
    public enum StaleHtileStore
    {
        WriteData,
        DmaCopy,
        Fill,
    }

    private const uint StaleHtileGarbage = 0xDEADBEEF;
    private const uint StaleHtileSide = 64;

    [Theory]
    // WRITE_DATA as a GPU copy ordered by the stream (EncodeOrderedCopies), and as a store the CPU makes at the completion.
    [InlineData(StaleHtileStore.WriteData, true, true)]
    [InlineData(StaleHtileStore.WriteData, true, false)]
    [InlineData(StaleHtileStore.WriteData, false, true)]
    [InlineData(StaleHtileStore.WriteData, false, false)]
    [InlineData(StaleHtileStore.DmaCopy, true, true)]
    [InlineData(StaleHtileStore.DmaCopy, true, false)]
    [InlineData(StaleHtileStore.Fill, true, false)]
    public void AStoreOverStaleHtileWordsIsWhatTheWordHolds(StaleHtileStore store, bool gpuLabels, bool sameSubmission)
    {
        using var rig = CreateRig(gpuLabels);
        if (rig is null) return;
        var host = rig.Host;
        var depth = StaleHtileScene(rig, out var word, out var neighbour);
        var pm4 = depth.Pm4;
        if (!sameSubmission)
        {
            rig.Submit(pm4);
            Assert.True(host.ImageCache.HasStaleHtile(word, 4), "the depth pass left no stale HTile words");
            pm4 = new ScenePm4();
        }

        _ = host.TakeCommandProcessorWriteCounters();
        switch (store)
        {
            case StaleHtileStore.WriteData:
                WriteData(pm4, word, Written);
                rig.Submit(pm4);
                break;
            case StaleHtileStore.DmaCopy:
                var source = rig.Memory.Allocate(64, 256);
                rig.Memory.Write<uint>(source, [Written]);
                DmaCopy(pm4, word, source, 4);
                rig.Submit(pm4);
                break;
            case StaleHtileStore.Fill:
                Assert.False(sameSubmission);
                host.FillGuestMemory(word, 4, Written, allowHost: false);
                host.FlushCommandBuffer();
                break;
        }

        var (gpuTimed, hostWritten) = host.TakeCommandProcessorWriteCounters();
        var read = rig.Read<uint>(word, 1)[0];
        var next = rig.Read<uint>(neighbour, 1)[0];
        Output.WriteLine(
            $"store={store} gpuLabels={gpuLabels} sameSubmission={sameSubmission} gpuTimed={gpuTimed} host={hostWritten} " +
            $"read=0x{read:X8} next=0x{next:X8} stale={host.ImageCache.HasStaleHtile(word, 4)}");
        if (store == StaleHtileStore.WriteData)
        {
            Assert.Equal(gpuLabels ? (1L, 0L) : (0L, 1L), (gpuTimed, hostWritten));
        }

        Assert.True(read == Written, $"a read of the word answered 0x{read:X8}, the HTile generated over the stored 0x{Written:X8}");
        Assert.True(next != StaleHtileGarbage, "the rest of the slice kept the guest's bytes instead of the generated words");
        Assert.False(host.ImageCache.HasStaleHtile(word, 4));
        Assert.Empty(rig.Fatals);
    }

    // A store beside the stale words generates nothing: the words stay stale for their own reader, and only a store over
    // them pays for the generation.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AStoreBesideStaleHtileWordsLeavesThemStale(bool gpuLabels)
    {
        using var rig = CreateRig(gpuLabels);
        if (rig is null) return;
        var host = rig.Host;
        var depth = StaleHtileScene(rig, out var word, out _);
        rig.Submit(depth.Pm4);
        Assert.True(host.ImageCache.HasStaleHtile(word, 4), "the depth pass left no stale HTile words");
        _ = host.ImageCache.TakeHtileGenerationCounters();

        var elsewhere = rig.Memory.Allocate(64, 256);
        var pm4 = new ScenePm4();
        WriteData(pm4, elsewhere, Written);
        rig.Submit(pm4);
        rig.Drain();

        var (generated, refused) = host.ImageCache.TakeHtileGenerationCounters();
        Assert.Equal((0L, 0L), (generated, refused));
        Assert.Equal(Written, rig.Read<uint>(elsewhere, 1)[0]);
        Assert.True(host.ImageCache.HasStaleHtile(word, 4), "a store beside the words published them");
        Assert.Empty(rig.Fatals);
    }

    // A 64x64 depth target with HTile over guest bytes of StaleHtileGarbage, and a depth-writing draw recorded into the
    // returned rig's stream (not submitted): once it runs, the HTile words are stale. word: the HTile word of tile (0, 0);
    // neighbour: that of tile (1, 0), in the same slice.
    private static DepthRig StaleHtileScene(SceneRig rig, out ulong word, out ulong neighbour)
    {
        const uint size = StaleHtileSide;
        var depth = new DepthRig(rig, size, size, zFormat: 3);
        var sliceSize = HtileAddressing.SliceSize(size, size);
        var htile = rig.Memory.Allocate(sliceSize, 0x8000);
        var words = new uint[sliceSize / 4];
        Array.Fill(words, StaleHtileGarbage);
        rig.Memory.Write(htile, MemoryMarshal.AsBytes(words.AsSpan()));
        var state = depth.State();
        state.Context[Cx.DbZInfo] |= 1u << 29;
        state.Context[Cx.DbHtileDataBase] = (uint)(htile >> 8);
        state.Context[0x01E] = (uint)(htile >> 40);
        state.Context[Cx.DbDepthClear] = SceneState.F(0.25f);
        depth.Draw(state.DepthControl(true, true, CompareFunc.Always), depth.Full(0.5f, 1, 0, 0));
        word = htile + HtileAddressing.TileOffset(0, 0, 0, size, size);
        neighbour = htile + HtileAddressing.TileOffset(1, 0, 0, size, size);
        Assert.NotEqual(word, neighbour);
        return depth;
    }
}
