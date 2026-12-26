// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// A failed submission's GPU-timed stores are replayed by the host (MetalRenderHost.LabelReplay.cs): the GPU discarded the
// copy, so the host writes the staged bytes.
public sealed partial class CompletionLandedWriteSceneTests
{
    // What this row proves: the replay is not noted as a full host write. A render target holds texels the GPU drew and
    // never published. A later submission carries a GPU-timed WRITE_DATA over its first row, whole: the cache was told
    // when the store was recorded and, since guest memory then holds every byte a reload of that row reads, kept the
    // texture as the owner of the other rows (stale over the row only, TryKeepGpuOwnershipOverGpuWriteLocked). That
    // submission runs out of memory, so the host replays the store. Noted as a full host write (InvalidateMemory), the
    // replay found the image GPU-written and dropped the whole texture as stale: the drawn rows were lost, and a read of
    // the target got guest memory from before the draw. The note's own effects (HTile words, stencil planes, staged
    // copies over the bytes) are no-ops in this scene: a colour target has none of them, so this row stays green with
    // the note deleted; AFailedSubmissionsReplayedStoreOverAMaskedHtileClearEndsTheClear covers the note itself.
    [Fact]
    public void AFailedSubmissionsReplayedStoreIsNotAFullHostWriteSoADrawnTargetKeepsItsTexels()
    {
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        var host = rig.Host;
        var texture = rig.Memory.Upload<uint>(TexelWords(Drawn));
        var pm4 = new ScenePm4();
        var target = SampleInto(rig, pm4, texture);
        rig.Submit(pm4);
        var pitch = SceneDraws.LinearPitchBytes(Side, 4);
        Assert.True(host.ImageCache.HasGpuModifiedImageBytes(target + pitch, pitch), "the draw left no GPU-written texels");

        var replayedBefore = host.ReplayedLabels;
        var row = Enumerable.Repeat(Written, (int)(pitch / 4)).SelectMany(BitConverter.GetBytes).ToArray();
        var keptAtRecord = false;
        // The record-time note kept the texture the owner of the other rows: what the replay's note can then undo.
        var failed = ReplayAStoreOfAFailedSubmission(host, target, row,
            () => keptAtRecord = host.ImageCache.HasGpuModifiedImageBytes(target + pitch, pitch));

        var stored = BitConverter.ToUInt32(rig.Memory.ReadRaw(target, 4));
        var keptAfterReplay = host.ImageCache.HasGpuModifiedImageBytes(target + pitch, pitch);
        var image = rig.ReadImage(target, Side, Side);
        var drawnBelow = 0;
        for (uint y = 1; y < Side; y++)
        for (uint x = 0; x < Side; x++)
            if (SceneDraws.Pixel(image, Side, x, y) == Drawn) drawnBelow++;
        Output.WriteLine(
            $"failed={failed} replayed={host.ReplayedLabels - replayedBefore} stored=0x{stored:X8} keptAtRecord={keptAtRecord} " +
            $"keptAfterReplay={keptAfterReplay} drawnBelowRow0={drawnBelow} row0[0]={SceneDraws.Hex(SceneDraws.Pixel(image, Side, 0, 0))}");
        Assert.True(keptAtRecord, "the store's record-time note did not keep the texture's other rows (the scene does not isolate the replay)");
        Assert.Equal(1L, host.ReplayedLabels - replayedBefore);
        Assert.Equal(Written, stored);
        Assert.True(keptAfterReplay, "the replay's note dropped the texels the GPU drew into the rest of the target");
        Assert.True(drawnBelow == (int)(Side * (Side - 1)), $"a read of the target found {drawnBelow} of the drawn texels below the stored row");
        Assert.Empty(rig.Fatals);
    }

    // The note itself (NoteCompletionLandedStore), over what it changes and the record-time path does not: a masked HTILE
    // depth clear the guest's clear dispatch left over the words (MetalImageCache.NoteMaskedHtileDepthClear), which says
    // the depth surface behind them loads as cleared at its next bind. A GPU-timed WRITE_DATA over one of the words is
    // recorded in a submission that runs out of memory; recording it (PublishUnderGpuWrite, InvalidateMemoryFromGpu) keeps
    // the clear (asserted). The host replays the store: the words are then the guest's, and the note ends the clear
    // (ForgetHtileWordsLocked), as a completion-landed store's does. Without the note the clear outlives the store and is
    // applied to the next registration of the HTile (ApplyMaskedHtileDepthClearLocked), as if the guest had not written
    // the words since. Asserted on the cache's record: a first bind of the surface loads its own clear register either way
    // (a new registration starts cleared), so it does not tell the two apart.
    [Fact]
    public void AFailedSubmissionsReplayedStoreOverAMaskedHtileClearEndsTheClear()
    {
        const uint size = 64;
        const float masked = 0.875f;
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        var host = rig.Host;
        var sliceSize = SharpEmu.Libs.Gpu.Images.HtileAddressing.SliceSize(size, size);
        var htile = rig.Memory.Allocate(sliceSize, 0x8000);
        var words = new uint[sliceSize / 4];
        Array.Fill(words, 0xDEADBEEFu);
        rig.Memory.Write(htile, MemoryMarshal.AsBytes(words.AsSpan()));
        host.NoteMaskedHtileDepthClear(htile, sliceSize, masked);
        Assert.Equal(1, host.ImageCache.MaskedHtileDepthClearCount);

        var word = htile + SharpEmu.Libs.Gpu.Images.HtileAddressing.TileOffset(0, 0, 0, size, size);
        var replayedBefore = host.ReplayedLabels;
        var clearAtRecord = 0;
        var failed = ReplayAStoreOfAFailedSubmission(host, word, BitConverter.GetBytes(Written),
            () => clearAtRecord = host.ImageCache.MaskedHtileDepthClearCount);
        var clearAfterReplay = host.ImageCache.MaskedHtileDepthClearCount;
        var stored = BitConverter.ToUInt32(rig.Memory.ReadRaw(word, 4));

        Output.WriteLine(
            $"failed={failed} replayed={host.ReplayedLabels - replayedBefore} clearAtRecord={clearAtRecord} " +
            $"clearAfterReplay={clearAfterReplay} stored=0x{stored:X8}");
        Assert.True(clearAtRecord == 1, "recording the store already ended the masked clear (the scene does not isolate the replay)");
        Assert.Equal(1L, host.ReplayedLabels - replayedBefore);
        Assert.Equal(Written, stored);
        Assert.True(clearAfterReplay == 0, "the replayed store over the words left the masked HTILE clear standing");
        Assert.Empty(rig.Fatals);
    }

    // The HTile words a failed submission generated (MetalRenderHost.Htile.cs). A depth pass leaves the words stale; a
    // GPU-timed WRITE_DATA over one of them generates the slice ahead of the store, into the same submission
    // (PublishUnderGpuWrite), which clears the stale bit. The submission runs out of memory: the GPU drops the generation
    // and the store, and the host replays only the store. The rest of the slice keeps the words the guest left and is
    // not stale any more; marking it stale again would generate the whole slice over the replayed store at the next read.
    // So the loss is counted and reported, not hidden: this row pins the count and what the slice then holds. A repair
    // (the generation re-recorded ahead of the replayed store) changes the last assertion.
    [Fact]
    public void AFailedSubmissionsHtileGenerationIsCountedAsDropped()
    {
        const uint size = 64;
        const uint garbage = 0xDEADBEEF;
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        var host = rig.Host;
        var depth = new DepthRig(rig, size, size, zFormat: 3);
        var sliceSize = SharpEmu.Libs.Gpu.Images.HtileAddressing.SliceSize(size, size);
        var htile = rig.Memory.Allocate(sliceSize, 0x8000);
        var words = new uint[sliceSize / 4];
        Array.Fill(words, garbage);
        rig.Memory.Write(htile, MemoryMarshal.AsBytes(words.AsSpan()));
        var state = depth.State();
        state.Context[Cx.DbZInfo] |= 1u << 29;
        state.Context[Cx.DbHtileDataBase] = (uint)(htile >> 8);
        state.Context[0x01E] = (uint)(htile >> 40);
        state.Context[Cx.DbDepthClear] = SceneState.F(0.25f);
        depth.Draw(state.DepthControl(true, true, CompareFunc.Always), depth.Full(0.5f, 1, 0, 0));
        rig.Submit(depth.Pm4);
        var word = htile + SharpEmu.Libs.Gpu.Images.HtileAddressing.TileOffset(0, 0, 0, size, size);
        var neighbour = htile + SharpEmu.Libs.Gpu.Images.HtileAddressing.TileOffset(1, 0, 0, size, size);
        Assert.True(host.ImageCache.HasStaleHtile(word, 4), "the depth pass left no stale HTile words");

        var droppedBefore = host.DroppedHtileSlices;
        var replayedBefore = host.ReplayedLabels;
        var staleAtRecord = true;
        var failed = ReplayAStoreOfAFailedSubmission(host, word, BitConverter.GetBytes(Written),
            () => staleAtRecord = host.ImageCache.HasStaleHtile(htile, sliceSize));

        var dropped = host.DroppedHtileSlices - droppedBefore;
        var stale = host.ImageCache.HasStaleHtile(htile, sliceSize);
        var read = rig.Read<uint>(word, 1)[0];
        var next = rig.Read<uint>(neighbour, 1)[0];
        Output.WriteLine(
            $"failed={failed} replayed={host.ReplayedLabels - replayedBefore} staleAtRecord={staleAtRecord} dropped={dropped} " +
            $"staleAfter={stale} read=0x{read:X8} next=0x{next:X8}");
        Assert.False(staleAtRecord, "recording the store did not generate the slice under it (PublishUnderGpuWrite)");
        Assert.Equal(1L, host.ReplayedLabels - replayedBefore);
        Assert.True(dropped == 1, $"the failed submission's dropped HTile generation was counted {dropped} times, not once");
        Assert.True(read == Written, $"a read of the word answered 0x{read:X8}, not the replayed 0x{Written:X8}");
        Assert.False(stale, "the slice is stale again: the next read would generate it over the replayed store");
        Assert.True(next == garbage, $"the rest of the slice holds 0x{next:X8}: if the generation is now repaired, update this row");
        Assert.Empty(rig.Fatals);
    }

    // A queue that counts its flushes in one label stores to it many times in one submission, and waits for the last
    // count. All of them land, in order: with only the first one written the label stayed at it, and the queue and every
    // queue behind it waited forever.
    [Fact]
    public void EveryStoreOfAFailedSubmissionToOneLabelIsReplayedInOrder()
    {
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        var host = rig.Host;
        var label = rig.Memory.Upload<uint>([0x367, 0xCAFE]);
        var replayedBefore = host.ReplayedLabels;
        ReplayAStoreOfAFailedSubmission(host, label, BitConverter.GetBytes(0x368u), () =>
        {
            for (var count = 0x369u; count <= 0x36F; count++)
            {
                host.RecordCommandProcessorWrite(label, BitConverter.GetBytes(count), "WRITE_DATA");
            }
        });

        Assert.Equal(8L, host.ReplayedLabels - replayedBefore);
        Assert.Equal(0x36Fu, BitConverter.ToUInt32(rig.Memory.ReadRaw(label, 4)));
        Assert.Equal(0xCAFEu, BitConverter.ToUInt32(rig.Memory.ReadRaw(label + 4, 4)));
        Assert.Empty(rig.Fatals);
    }

    // The words of a failed submission's stores that a later submission stored to are the later one's; the rest are still
    // the failed one's to land. The stores overlap without sharing an address or a size.
    [Fact]
    public void AReplayLeavesOnlyTheWordsALaterSubmissionStored()
    {
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        var host = rig.Host;
        var label = rig.Memory.Upload<uint>([1, 2, 3, 4]);
        var queue = host.Completions;
        var failed = 0UL;
        host.SubmissionFailureInjection = serial =>
        {
            if (failed != 0) return 0;
            failed = serial;
            return MetalCompletionQueue.OutOfMemoryErrorCode;
        };
        try
        {
            host.RecordCommandProcessorWrite(label, MemoryMarshal.AsBytes<uint>([0x11, 0x12, 0x13, 0x14]).ToArray(), "WRITE_DATA");
            host.FlushCommandBuffer();
            Assert.NotEqual(0UL, failed);
            host.RecordCommandProcessorWrite(label + 4, BitConverter.GetBytes(0x22u), "WRITE_DATA");
            host.FlushCommandBuffer();
        }
        finally
        {
            host.SubmissionFailureInjection = null;
        }

        Task.Run(() => queue.RecordFinished(failed, MetalCompletionQueue.OutOfMemoryErrorCode, "injected: out of memory")).Wait();
        Assert.True(Task.Run(() => queue.WaitFor(failed)).Wait(10_000), "the failed submission's completion work did not run");
        Assert.True(Task.Run(() => queue.WaitFor(failed + 1)).Wait(10_000), "the later submission did not finish");
        for (var poll = 0; poll < 3; poll++) host.PollGpuCompletions();

        Assert.Equal([0x11u, 0x22u, 0x13u, 0x14u], MemoryMarshal.Cast<byte, uint>(rig.Memory.ReadRaw(label, 16)).ToArray());
        Assert.Empty(rig.Fatals);
    }

    // Records a GPU-timed WRITE_DATA in a submission the injection fails as out of memory, runs <paramref name="atRecord"/>
    // right after the record, and lets the failed submission's completion work replay the store. Returns its serial.
    private static ulong ReplayAStoreOfAFailedSubmission(MetalRenderHost host, ulong address, byte[] bytes, Action atRecord)
    {
        var queue = host.Completions;
        var failed = 0UL;
        host.SubmissionFailureInjection = serial =>
        {
            if (failed != 0) return 0;
            failed = serial;
            return MetalCompletionQueue.OutOfMemoryErrorCode;
        };
        try
        {
            host.RecordCommandProcessorWrite(address, bytes, "WRITE_DATA");
            atRecord();
            host.FlushCommandBuffer();
            host.SubmissionFailureInjection = null;
            Assert.NotEqual(0UL, failed);
            Task.Run(() => queue.RecordFinished(failed, MetalCompletionQueue.OutOfMemoryErrorCode, "injected: out of memory")).Wait();
            Assert.True(Task.Run(() => queue.WaitFor(failed)).Wait(10_000), "the failed submission's completion work did not run");
            for (var poll = 0; poll < 3; poll++) host.PollGpuCompletions();
        }
        finally
        {
            host.SubmissionFailureInjection = null;
        }

        return failed;
    }
}
