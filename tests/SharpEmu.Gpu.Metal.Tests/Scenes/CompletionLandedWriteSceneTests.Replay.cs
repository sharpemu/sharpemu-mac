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
    // the note deleted; AFailedSubmissionsReplayedStoreOverStaleHtileWordsIsWhatTheWordsHold covers the note itself.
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

    // The note itself (NoteCompletionLandedStore), over what it changes: HTile words a depth-writing pass left stale (the
    // depth texture holds the depth, and the words are generated from it before anything reads them, PublishStaleHtiles).
    // A GPU-timed WRITE_DATA over one of those words is recorded in a submission that runs out of memory; the record-time
    // note (InvalidateMemoryFromGpu) leaves the words stale. The host replays the store: the word is then the guest's, and
    // the note forgets the stale slice under it. Without the note the slice stays stale, and the next read of the word
    // generates the HTile over the replayed store and answers the generated word instead of the one the guest wrote.
    [Fact]
    public void AFailedSubmissionsReplayedStoreOverStaleHtileWordsIsWhatTheWordsHold()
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
        Assert.True(host.ImageCache.HasStaleHtile(word, 4), "the depth pass left no stale HTile words");

        var replayedBefore = host.ReplayedLabels;
        var staleAtRecord = false;
        var failed = ReplayAStoreOfAFailedSubmission(host, word, BitConverter.GetBytes(Written),
            () => staleAtRecord = host.ImageCache.HasStaleHtile(word, 4));

        var staleAfterReplay = host.ImageCache.HasStaleHtile(word, 4);
        var read = rig.Read<uint>(word, 1)[0];
        Output.WriteLine(
            $"failed={failed} replayed={host.ReplayedLabels - replayedBefore} staleAtRecord={staleAtRecord} " +
            $"staleAfterReplay={staleAfterReplay} read=0x{read:X8}");
        Assert.True(staleAtRecord, "the store's record-time note already forgot the HTile words (the scene does not isolate the replay)");
        Assert.Equal(1L, host.ReplayedLabels - replayedBefore);
        Assert.False(staleAfterReplay, "the replayed store left the HTile words under it stale");
        Assert.True(read == Written, $"a read of the word answered 0x{read:X8}, the HTile generated over the replayed 0x{Written:X8}");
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
