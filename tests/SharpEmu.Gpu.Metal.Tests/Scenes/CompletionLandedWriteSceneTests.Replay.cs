// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// A failed submission's GPU-timed stores are replayed by the host (MetalRenderHost.LabelReplay.cs): the GPU discarded the
// copy, so the host writes the staged bytes.
public sealed partial class CompletionLandedWriteSceneTests
{
    // A render target holds texels the GPU drew and never published. A later submission carries a GPU-timed WRITE_DATA
    // over its first row, whole: the cache was told when the store was recorded and, since guest memory then holds every
    // byte a reload of that row reads, kept the texture as the owner of the other rows (stale over the row only,
    // TryKeepGpuOwnershipOverGpuWriteLocked). That submission runs out of memory, so the host replays the store. The
    // replay used to be noted as a full host write (InvalidateMemory), which found the image GPU-written and dropped the
    // whole texture as stale: the drawn rows were lost, and a read of the target got guest memory from before the draw.
    // Noted as the completion-landed store it is (NoteCompletionLandedStore), the texture keeps them.
    [Fact]
    public void AFailedSubmissionsReplayedStoreIntoADrawnTargetKeepsTheTexelsTheGpuDrew()
    {
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        var host = rig.Host;
        var queue = host.Completions;
        var texture = rig.Memory.Upload<uint>(TexelWords(Drawn));
        var pm4 = new ScenePm4();
        var target = SampleInto(rig, pm4, texture);
        rig.Submit(pm4);
        var pitch = SceneDraws.LinearPitchBytes(Side, 4);
        Assert.True(host.ImageCache.HasGpuModifiedImageBytes(target + pitch, pitch), "the draw left no GPU-written texels");

        var failed = 0UL;
        host.SubmissionFailureInjection = serial =>
        {
            if (failed != 0) return 0;
            failed = serial;
            return MetalCompletionQueue.OutOfMemoryErrorCode;
        };
        var replayedBefore = host.ReplayedLabels;
        var row = Enumerable.Repeat(Written, (int)(pitch / 4)).SelectMany(BitConverter.GetBytes).ToArray();
        bool keptAtRecord;
        try
        {
            host.RecordCommandProcessorWrite(target, row, "WRITE_DATA");
            // The record-time note kept the texture the owner of the other rows: what the replay's note can then undo.
            keptAtRecord = host.ImageCache.HasGpuModifiedImageBytes(target + pitch, pitch);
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
}
