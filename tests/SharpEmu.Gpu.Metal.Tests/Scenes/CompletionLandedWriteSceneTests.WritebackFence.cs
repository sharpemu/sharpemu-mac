// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

public sealed partial class CompletionLandedWriteSceneTests
{
    /// <summary>
    /// The completion thread lands a WRITE_DATA while the open submission holds a writeback over the same page, and the
    /// worker waits for that landing (a copy reads the written word). In the GPU process the landing announces its write
    /// to the image cache; there it waited for the writeback's submission, which only the waiting worker commits, and
    /// neither ever moved again. The completion thread waits for no writeback. The announced bytes here are the writeback's
    /// own, which no recorded store meets (MetalImageCache.CompletionStores.cs), so it is also reported as one that lost its
    /// order.
    /// </summary>
    [Fact]
    public void AStoreLandingUnderAnOpenWritebackDoesNotHoldTheWorkerThatWaitsForIt()
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var errors = new StringWriter();
        host.ErrorLines = errors;
        IGuestImageStore images = host.ImageCache;
        // One page: a colour target the GPU draws (256 bytes a row at this pitch), and a word past its bytes.
        var target = rig.ColorTarget(Side, Side);
        var word = rig.Memory.Allocate(64);
        rig.Memory.Write<uint>(word, [0x0BAD0BADu]);
        var copyOfTarget = rig.Memory.Allocate(64 * Side * 4, 0x100);
        var copyOfWord = rig.Memory.Allocate(64);
        var draw = new ScenePm4();
        rig.DrawMesh(draw, new SceneState(Side, Side).ColorTarget(0, target, Side, Side), ColourQuad(-1, 1, 0, 0, 1));
        rig.Submit(draw);

        using var fenced = new ManualResetEventSlim();
        var worker = Thread.CurrentThread;
        var workerWaited = 0;
        var fencesAtWait = 0;
        long landingMilliseconds = -1;
        var announced = 0;
        host.CompletionStoreLandingForTest = () =>
        {
            if (Interlocked.Exchange(ref announced, 1) != 0) return;
            fenced.Wait(10_000);
            // Only once the worker waits for this landing: before that it still takes the request to commit.
            if (IsBlocked(worker, 10_000)) Volatile.Write(ref workerWaited, 1);
            // What the GPU process's address space does around every write it makes (RemoteGuestAddressSpace.TryWrite),
            // here over the target's own bytes.
            var started = Environment.TickCount64;
            _ = images.MarkPreciseCpuWrite(target, 4);
            _ = images.MarkCpuWriteLanded(target, 4);
            Interlocked.Exchange(ref landingMilliseconds, Environment.TickCount64 - started);
        };
        // Ends the deadlock this test is about, so that it fails instead of hanging the run.
        using var watchdog = new Timer(_ => host.Completions.CancelWaits(), null, 15_000, Timeout.Infinite);
        try
        {
            OpenBuffer(rig);
            host.RecordCommandProcessorWrite(word, BitConverter.GetBytes(0xAAAAAAAAu), "WRITE_DATA");
            // Commits the store's submission; its landing is held above.
            OpenBuffer(rig);
            host.CompletionStoreWaitForTest = () =>
            {
                fencesAtWait = Math.Max(fencesAtWait, host.ImageCache.FencedWritebackCount);
                fenced.Set();
            };
            // One stream, so nothing commits between its packets: the first copy reads the target's guest bytes, so the
            // target is written back into the open submission; the second waits for the store's landing.
            var copies = new ScenePm4();
            DmaCopy(copies, copyOfTarget, target, 64);
            DmaCopy(copies, copyOfWord, word, 4);
            rig.Submit(copies);
        }
        finally
        {
            fenced.Set();
            rig.Drain();
            host.CompletionStoreLandingForTest = null;
            host.CompletionStoreWaitForTest = null;
        }

        var took = Interlocked.Read(ref landingMilliseconds);
        Output.WriteLine($"landing_ms={took} completion_writes={host.ImageCache.FenceCompletionWrites}");
        Assert.True(Volatile.Read(ref workerWaited) != 0, "the worker did not wait for the landing, so this tested nothing");
        Assert.True(fencesAtWait >= 1, "no writeback was fenced when the worker waited");
        Assert.InRange(took, 0, 5_000);
        Assert.True(host.ImageCache.FenceCompletionWrites >= 1, "the landing met no fence, so this tested nothing");
        Assert.True(host.ImageCache.FenceStoresUnderWritebacks >= 1, "the write under the writeback was not counted");
        Assert.Contains("found an image writeback of its bytes in flight", errors.ToString());
        Assert.Equal(0xAAAAAAAAu, rig.Read<uint>(copyOfWord, 1)[0]);
        Assert.Empty(rig.Fatals);
    }

    // Whether the thread stayed in one blocking wait for a tenth of a second.
    private static bool IsBlocked(Thread thread, int timeoutMilliseconds)
    {
        var deadline = Environment.TickCount64 + timeoutMilliseconds;
        for (var streak = 0; Environment.TickCount64 < deadline; Thread.Sleep(5))
        {
            streak = (thread.ThreadState & ThreadState.WaitSleepJoin) != 0 ? streak + 1 : 0;
            if (streak == 20) return true;
        }

        return false;
    }
}
