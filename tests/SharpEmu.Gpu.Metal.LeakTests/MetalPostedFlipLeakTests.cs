// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.Tests.Scenes;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.VideoOut;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.LeakTests;

/// <summary>
/// SHARPEMU_METAL_V2_ASYNC_FLIP: every GPU flip the command thread posts (its id, its queued capture, the posted
/// frame boundary) is gone once the worker captured it. Thousands of frames, each a fill and a flip of the display
/// buffer and a frame boundary, through the real command stream, render host, flip copy and Metal device, must
/// leave the process's malloc bytes in use flat, and no posted flip behind.
/// </summary>
public sealed class MetalPostedFlipLeakTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const int WarmupFrames = 500;
    private const int MeasuredFrames = 2000;
    private const long AllowedGrowthBytes = 2 * 1024 * 1024;
    private const uint Side = 128;

    [Fact]
    public void PostedFlipsAndFrameBoundariesDoNotGrowNativeMemory()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Runs on the device only behind the exclusive device gate (SHARPEMU_TEST_REQUIRE_DEVICE=1).");
            return;
        }

        var device = MetalNative.MTLCreateSystemDefaultDevice();
        var previous = VideoOutBackendServices.Bridge;
        using var rig = new SceneRig(device, new NullFlipTarget());
        try
        {
            rig.Host.AsyncFlip = true;
            var display = rig.Memory.Allocate(Side * Side * 4, 0x10000);
            var videoOut = new CountingVideoOut(display);
            VideoOutBackendServices.Bridge = videoOut;
            var words = new ScenePm4()
                .Packet(0x50, 2u << 29, 0xFF336699u, 0u, (uint)display, (uint)(display >> 32), Side * Side * 4)
                .Raw(PacketHeader.Make(6, PacketOpcode.Nop, PacketCustomCode.Flip), 1u, 0u, 1u, 1u, 0u)
                .ToArray();

            RunFrames(rig, words, WarmupFrames);
            var before = Sample();
            var postedBefore = rig.Host.PostedFlips;
            RunFrames(rig, words, MeasuredFrames);
            var after = Sample();
            var posted = rig.Host.PostedFlips - postedBefore;

            var growth = (long)after.MallocInUse - (long)before.MallocInUse;
            Output.WriteLine(string.Create(
                CultureInfo.InvariantCulture,
                $"posted_flips={posted} deferred_boundaries={rig.Host.DeferredFrameBoundaries} " +
                $"malloc_in_use {before.MallocInUse} -> {after.MallocInUse} (+{growth} B, {growth / (double)Math.Max(posted, 1):F1} B/flip)"));
            Assert.Equal(MeasuredFrames, posted);
            Assert.Equal(0, rig.Host.UncapturedFlipCount);
            Assert.Equal(0, videoOut.Outstanding);
            Assert.True(growth < AllowedGrowthBytes, $"Malloc bytes in use grew by {growth} over {posted} posted flips.");
        }
        finally
        {
            VideoOutBackendServices.Bridge = previous;
        }
    }

    private static void RunFrames(SceneRig rig, uint[] words, int count)
    {
        var host = rig.Host;
        for (var index = 0; index < count; index++)
        {
            rig.Enqueue(words);
            Assert.Equal(IdleOutcome.Completed, host.CommandStream.BeginDone(out _));
            rig.Drain();
        }
    }

    private static (ulong MallocInUse, ulong PhysFootprint) Sample()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        malloc_zone_statistics(0, out var statistics);
        return (statistics.SizeInUse, 0);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MallocStatistics
    {
        public uint BlocksInUse;
        public nuint SizeInUse;
        public nuint MaxSizeInUse;
        public nuint SizeAllocated;
    }

    [DllImport("/usr/lib/libSystem.dylib")]
    private static extern void malloc_zone_statistics(nint zone, out MallocStatistics statistics);

    private sealed class NullFlipTarget : IMetalFlipTarget
    {
        public bool HasFlipSlot() => true;

        public bool HasFlipSlot(int reserved) => true;

        public void PublishGuestFrame(nint texture, uint width, uint height, ulong requestId, ulong serial, bool isHdr, nint generated = 0)
        {
        }
    }

    // Video-out that forgets a flip once it completed or was cancelled; Outstanding counts the rest.
    private sealed class CountingVideoOut(ulong display) : IVideoOutBackendBridge
    {
        private readonly object _gate = new();
        private readonly HashSet<ulong> _open = [];
        private ulong _next;

        public int Outstanding { get { lock (_gate) return _open.Count; } }

        public bool IsHdrOutputRequested => false;
        public bool CanPresentFlip(ulong requestId, long timestamp) => true;
        public long NextFlipPresentTimestamp(ulong requestId, long timestamp) => timestamp;
        public void CancelFlip(ulong requestId) { lock (_gate) _open.Remove(requestId); }
        public void CancelOutstandingFlips() { lock (_gate) _open.Clear(); }
        public void CompleteFlip(ulong requestId) => CancelFlip(requestId);
        public void CompleteFlipOnGpu(ulong requestId) => CancelFlip(requestId);
        public void DiscardFlip(ulong requestId) => CancelFlip(requestId);
        public string GetApplicationTitleId() => "TEST00000";
        public int GetFlipEventCount(ulong requestId) => 0;
        public string GetWindowTitle() => "test";
        public bool IsFlipDone(int handle, int bufferIndex) => Outstanding == 0;
        public bool IsFlipPresentationPending(ulong requestId) => false;
        public void MarkFlipPresented(ulong requestId) { }
        public void NoteFlipRecorded(ulong requestId) { }
        public void NotifyPresentationWindowClosed() { }
        public bool ReleaseNoBufferFlip(int bufferIndex, ulong requestId) => bufferIndex == -1;

        public ulong FindAgcFlip(uint context, ulong label) => 0;

        public bool ReleaseAgcFlip(ulong requestId, out VideoOutExports.FlipRequestInfo info)
        {
            info = default;
            return false;
        }

        public ulong CurrentEopOrder => 0;

        public bool IsAgcBufferSafe(int handle, int index, ulong before, ulong order) => true;
        public void ReportPresentedFrame() { }
        public void SetSelectedGpuName(string gpuName) { }
        public void TraceGpuFlip(int handle, int bufferIndex, int flipMode, long flipArg, ulong address, ulong requestId) { }

        public bool TryGetDisplayBufferInfo(int handle, int bufferIndex, out VideoOutExports.DisplayBufferInfo info)
        {
            info = new VideoOutExports.DisplayBufferInfo(display, 0x8000000022000000UL, 0, Side, Side, Side);
            return bufferIndex == 0;
        }

        public int TryReserveFlipRequest(int handle, int bufferIndex, int flipMode, long flipArg, bool gpuQueued, out ulong requestId) =>
            TryReserveFlipRequest(handle, bufferIndex, flipMode, flipArg, gpuQueued, out requestId, 0);

        public ulong AllocateGpuFlipId(int handle, int bufferIndex)
        {
            lock (_gate)
            {
                _open.Add(++_next);
                return _next;
            }
        }

        public int TryReserveFlipRequest(int handle, int bufferIndex, int flipMode, long flipArg, bool gpuQueued, out ulong requestId,
            ulong allocatedId)
        {
            lock (_gate)
            {
                requestId = allocatedId != 0 ? allocatedId : ++_next;
                _open.Add(requestId);
                return 0;
            }
        }
    }
}
