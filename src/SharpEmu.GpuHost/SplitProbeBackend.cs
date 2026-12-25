// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using SharpEmu.GpuSplit;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Pad;
using SharpEmu.Libs.Psml;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Libs.VideoOut.Upscaling;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.GpuHost;

/// <summary>
/// The GPU host's backend for the cross-process tests (<c>SHARPEMU_GPU_HOST_BACKEND=probe</c>):
/// no Metal and no window, only counts of what arrived, so a test in process A can see every
/// message kind cross both ways.
/// </summary>
/// <remarks>
/// A command stream on <see cref="ProbeQueue"/> starts a probe on a thread of its own (the ring
/// thread must never call into the guest process): it watches the stream's first page, asks the
/// guest's video-out state every question the Metal host asks, presents the flip it reserved,
/// raises an interrupt numbered by the stream's dword count, presses a key in the window input,
/// reads the stream's first word through guest memory, and reports what it learned as the GPU
/// name. Its compile wait lasts until the guest writes the word at <see cref="StallReleaseOffset"/>.
/// The counters come back through the backend's performance counters: draws = command streams,
/// pipelines = flips, shader compilations = host frames, draw milliseconds = control calls.
/// A flip whose request id is odd is refused.
/// </remarks>
internal sealed class SplitProbeBackend : IGuestGpuBackend
{
    public const uint ProbeQueue = 0xEE;
    public const int ProbeKey = 42;
    public const int ProbeRefreshRate = 120;

    /// <summary>
    /// Where the guest process answers the report, from the stream's address: the compile lasts until this word is not zero.
    /// </summary>
    public const ulong StallReleaseOffset = 0x8000;

    // A guest process that never answers has given up on the probe; the thread ends all the same.
    private const int StallReleaseTimeoutMilliseconds = 60_000;

    private long _submissions;
    private long _controls;
    private long _flips;
    private long _frames;

    public static IGuestGpuBackend Compose(SplitGpuEnvironment environment)
    {
        HostWindowInput.Connect();
        return new SplitProbeBackend();
    }

    public string BackendName => "Probe";

    public void EnsureStarted(uint width, uint height) => Interlocked.Increment(ref _controls);

    public bool TryCompileProgram(ShaderCompileRequest request, out IGuestCompiledShader? shader, out string error)
    {
        shader = null;
        error = "The probe backend compiles nothing.";
        return false;
    }

    public IGuestCompiledShader GetDepthOnlyFragmentShader() => throw new NotSupportedException("The probe backend has no shaders.");

    public void HideSplashScreen() => Interlocked.Increment(ref _controls);

    public void Submit(byte[] bgraFrame, uint width, uint height)
    {
        if (bgraFrame.Length == (long)width * height * 4)
        {
            Interlocked.Increment(ref _frames);
        }
    }

    public void SubmitGuestDraw(GuestDrawKind drawKind, uint width, uint height)
    {
    }

    public bool TrySubmitGuestImage(int videoOutHandle, int displayBufferIndex, ulong address, uint width, uint height,
        uint pitchInPixel, ulong flipRequestId)
    {
        Interlocked.Increment(ref _flips);
        return flipRequestId % 2 == 0;
    }

    public void SubmitCommandStream(ICpuMemory memory, uint queue, ulong address, uint dwordCount, ulong submissionId, object? geometrySnapshots)
    {
        Interlocked.Increment(ref _submissions);
        if (queue == ProbeQueue)
        {
            new Thread(() => RunProbe(memory, address, dwordCount, submissionId)) { IsBackground = true, Name = "SharpEmu GPU probe" }.Start();
        }
    }

    public IdleOutcome SubmitDone(ICpuMemory memory) => IdleOutcome.Completed;

    public void RunAfterPendingCommandStreams(Action work) => work();

    public void RegisterKnownDisplayBuffer(ulong address, uint guestFormat)
    {
    }

    public bool IsGpuGuestImageAvailable(ulong address, uint format, uint numberType) => false;

    public void CountShaderCompilation() => Interlocked.Increment(ref _controls);

    public (long Draws, double DrawMs, long Pipelines, long ShaderCompilations) ReadAndResetPerfCounters() =>
        (Interlocked.Read(ref _submissions), Interlocked.Read(ref _controls), Interlocked.Read(ref _flips), Interlocked.Read(ref _frames));

    public void RequestClose() => Interlocked.Increment(ref _controls);

    private static void RunProbe(ICpuMemory memory, ulong address, uint dwordCount, ulong submissionId)
    {
        // A compile wait for the whole probe and until the guest process has seen it in the shared block. It is published there
        // every 250 ms, so a wait of a fixed length was over before a busy machine looked.
        using var stall = HostCompileStall.Shared.Begin();
        try
        {
            // The window's screen, as the AppKit window publishes it: crosses as a notice.
            HostVideoHost.PublishDisplayRefreshRate(ProbeRefreshRate);
            GuestGpuMemoryHook.Current?.Pages.AddWatch(address, TrackerLayout.PageBytes, blockReads: false);
            var result = VideoOutBackendServices.TryReserveFlipRequest(1, 0, 1, (long)submissionId, gpuQueued: true, out var request);
            var done = VideoOutBackendServices.IsFlipDone(1, 0);
            // A posted flip (Metal's SHARPEMU_METAL_V2_ASYNC_FLIP): the id is taken where the stream parses the flip,
            // the buffer counts as flipped from then on, and the capture reserves the flip under that id later.
            var allocated = VideoOutBackendServices.AllocateGpuFlipId(1, 1);
            var heldDone = VideoOutBackendServices.IsFlipDone(1, 1);
            var posted = VideoOutBackendServices.TryReserveFlipRequest(1, 1, 1, (long)submissionId + 1, gpuQueued: true,
                out var postedRequest, allocated);
            var releasedDone = VideoOutBackendServices.IsFlipDone(1, 1);
            // A native AGC flip (protocol 17): found and released by calls, the display waits answered from the holds
            // the guest process publishes in the shared block.
            var agcSafeBefore = VideoOutBackendServices.IsAgcBufferSafe(1, 2, ulong.MaxValue, ulong.MaxValue);
            var agcFound = VideoOutBackendServices.FindAgcFlip(0x08000055u, 0x7000);
            var agcReleased = VideoOutBackendServices.ReleaseAgcFlip(agcFound, out var agcFlip);
            var agcOrder = VideoOutBackendServices.CurrentEopOrder;
            var agcHeld = !VideoOutBackendServices.IsAgcBufferSafe(1, 2, 0, agcOrder);
            var agcOlderSafe = VideoOutBackendServices.IsAgcBufferSafe(1, 2, 0, agcOrder - 1);
            // A guest clock hold here (protocol 19): the guest process holds its own clock for it, nested ones once.
            GuestClockHold.Pause();
            GuestClockHold.Pause();
            GuestClockHold.Resume();
            GuestClockHold.Resume();
            var present = VideoOutBackendServices.CanPresentFlip(request, 5);
            var next = VideoOutBackendServices.NextFlipPresentTimestamp(request, 5);
            var buffer = VideoOutBackendServices.TryGetDisplayBufferInfo(1, 0, out var info);
            var events = VideoOutBackendServices.GetFlipEventCount(request);
            var title = VideoOutBackendServices.GetWindowTitle();
            VideoOutBackendServices.MarkFlipPresented(request);
            new EndOfPipeEvents().TriggerInterrupt((int)dwordCount, 3);
            HostWindowInput.SetKey(ProbeKey, down: true);
            Span<byte> word = stackalloc byte[8];
            var read = memory.TryRead(address, word) ? BitConverter.ToUInt64(word) : 0;
            VideoOutBackendServices.SetSelectedGpuName(string.Create(CultureInfo.InvariantCulture,
                $"probe result={result} request={request} done={done} present={present} next={next} " +
                $"buffer={buffer}:0x{info.Address:X} events={events} title={title} read=0x{read:X} " +
                $"pro={ConsoleHardware.IsPro} capture={PsmlExports.CaptureEnabled} " +
                $"upscaling={SuperResolutionSettings.Quality}:{SuperResolutionSettings.Plan?.RenderWidth}x{SuperResolutionSettings.Plan?.RenderHeight}->" +
                $"{SuperResolutionSettings.Plan?.OutputWidth}x{SuperResolutionSettings.Plan?.OutputHeight} " +
                $"allocated={allocated} held_done={heldDone} posted={posted} posted_request={postedRequest} released_done={releasedDone} " +
                $"agc_safe_before={agcSafeBefore} agc_found={agcFound} agc_released={agcReleased}:{agcFlip.Handle}/{agcFlip.Index}/" +
                $"{agcFlip.Mode}/{agcFlip.Arg} agc_order={agcOrder} agc_held={agcHeld} agc_older_safe={agcOlderSafe}"));
            var held = Stopwatch.StartNew();
            while ((!memory.TryRead(address + StallReleaseOffset, word) || BitConverter.ToUInt64(word) == 0) &&
                held.ElapsedMilliseconds < StallReleaseTimeoutMilliseconds)
            {
                Thread.Sleep(2);
            }
        }
        catch (Exception exception)
        {
            VideoOutBackendServices.SetSelectedGpuName($"probe failed: {exception.Message}");
        }
    }
}
