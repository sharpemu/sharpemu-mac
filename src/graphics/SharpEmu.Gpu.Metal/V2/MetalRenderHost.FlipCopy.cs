// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Gpu.Metal.V2;

// A flip's frame is copied, in the stream at the flip, into a texture only the presenter reads
// (MetalFlipCopyPool; SHARPEMU_METAL_V2_PRESENT_SNAPSHOT, default on). SHARPEMU_FLIP_AHEAD needs
// that copy for GPU flips, and video-out is told once the flip is recorded
// and the buffer carrying it committed, so it may publish the flip to the guest before the GPU
// finishes it (VideoOutExports.FlipAhead.cs).
internal sealed partial class MetalRenderHost
{
    private static readonly nint SelMipmapLevelCount = MetalNative.Selector("mipmapLevelCount");
    private static readonly nint SelArrayLength = MetalNative.Selector("arrayLength");
    private static readonly nint SelAllocatedSize = MetalNative.Selector("allocatedSize");

    // The flips whose frame was copied while the frame before them was a copy too: the only
    // ones whose recorded notice is sent. Worker thread; locked for the command thread's sake.
    private readonly List<ulong> _flipAheadEligible = new();

    // Whether the last frame handed to the presenter was a copy. A frame handed over live (a CPU
    // flip, a refused copy) is the display image itself, which stays on screen until the next
    // frame is promoted: the guest must not hear of that next flip before it is shown.
    private bool _previousFlipFrameCopied = true;

    // The frame a flip hands the presenter. With the snapshot (SHARPEMU_METAL_V2_PRESENT_SNAPSHOT,
    // any flip) or flip-ahead (GPU flips) it is a pool copy blitted here, in the stream, after the
    // passes that drew the frame and before anything the guest records after the flip, so a later
    // redraw of the display buffer cannot reach what the window thread samples. Otherwise, or when
    // the copy is refused, it is the display image itself.
    internal nint FlipFrameForPresenter(nint texture, bool gpuQueued, out bool copied)
    {
        var presented = texture;
        copied = (MetalV2Diagnostics.PresentSnapshot || (MetalV2Diagnostics.FlipAhead && gpuQueued)) &&
            TryCopyFlipFrame(texture, out presented);
        return presented;
    }

    // Copies the flip's presented view into a pool texture at this point of the stream. False
    // (refused, logged once and counted) leaves the frame to be presented live, as today.
    internal bool TryCopyFlipFrame(nint source, out nint presented)
    {
        presented = source;
        var type = (ulong)MetalV2Native.SendValue(source, SelTextureType);
        if (type != Mtl.TextureType2D)
        {
            return RefuseFlipCopy(MetalFlipCopyPool.Refusal.TextureType, $"type={type}");
        }

        var samples = (ulong)MetalV2Native.SendValue(source, SelSampleCount);
        if (samples > 1)
        {
            return RefuseFlipCopy(MetalFlipCopyPool.Refusal.Multisampled, $"samples={samples}");
        }

        var levels = (ulong)MetalV2Native.SendValue(source, SelMipmapLevelCount);
        var layers = (ulong)MetalV2Native.SendValue(source, SelArrayLength);
        if (levels != 1 || layers != 1)
        {
            return RefuseFlipCopy(MetalFlipCopyPool.Refusal.Layout, $"levels={levels} layers={layers}");
        }

        var pixelFormat = (ulong)MetalV2Native.SendValue(source, SelPixelFormat);
        var width = (uint)MetalV2Native.SendValue(source, SelWidth);
        var height = (uint)MetalV2Native.SendValue(source, SelHeight);
        var swizzle = MetalFlipCopyPool.SwizzleOf(source);
        if (!MetalFlipCopyPool.TryAcquire(_device, pixelFormat, width, height, swizzle,
                out var destination, out var copy, out var refusal))
        {
            return RefuseFlipCopy(refusal, $"format={pixelFormat} {width}x{height} capacity={MetalFlipCopyPool.Capacity}");
        }

        EndEncoders(PassEndCause.Present);
        LandKeptColorsOf(source, KeptLanding.Flip);
        // A clear of the display image that still waits for a pass to take it (a buffer filled, then flipped) is part of the frame: the
        // flush behind the flip would encode it after this copy, and the screen kept the frame before.
        MaterializePendingClearsOf([source]);
        var encoder = PassProfileEnabled
            ? PassProfileOpenEncoder(EnsureCommandBuffer(), MetalProfiledEncoder.Blit, $"flip-copy {width}x{height}")
            : EnsureCommandBuffer().BlitEncoder();
        MetalMemoryTelemetry.BlitEncoders.Add();
        if (encoder.IsNull)
        {
            return RefuseFlipCopy(MetalFlipCopyPool.Refusal.Encoder, $"format={pixelFormat} {width}x{height}");
        }

        // Fenced like every other encoder of the stream: after the passes that drew the frame,
        // before anything recorded after the flip.
        WaitForPreviousEncoder(encoder, render: false);
        try
        {
            encoder.CopyTexture(
                source,
                0,
                0,
                default,
                new MtlSize { Width = width, Height = height, Depth = 1 },
                destination,
                0,
                0,
                default);
        }
        finally
        {
            UpdateEncoderFence(encoder, render: false);
            encoder.EndEncoding();
        }

        NoteRecordedWork();
        MetalFlipCopyPool.NoteCopy((ulong)MetalV2Native.SendValue(destination, SelAllocatedSize));
        presented = copy;
        return true;
    }

    private static bool RefuseFlipCopy(MetalFlipCopyPool.Refusal refusal, string detail)
    {
        MetalFlipCopyPool.NoteRefusal(refusal);
        MetalV2Diagnostics.WarnOnce(
            $"flip-copy-{MetalFlipCopyPool.RefusalName(refusal)}",
            $"A flip's frame could not be copied for the presenter ({MetalFlipCopyPool.RefusalName(refusal)}: " +
            $"{detail}); the display image is presented live, so a guest redraw of it while on screen can show, " +
            $"and under flip-ahead the flip is published to the guest at presentation.");
        return false;
    }

    // After the frame went to the presenter: copied flips whose previous frame was a copy too
    // may be published ahead once their end-of-pipe completion is queued.
    private void NoteFlipFrameCaptured(ulong requestId, bool copied)
    {
        var eligible = copied && _previousFlipFrameCopied;
        _previousFlipFrameCopied = copied;
        if (!eligible)
        {
            return;
        }

        lock (_flipAheadEligible)
        {
            // A flip whose end-of-pipe write never reaches RecordEndOfPipe (a label published by
            // the interpreter) keeps today's timing; its entry is dropped here.
            if (_flipAheadEligible.Count >= 8)
            {
                _flipAheadEligible.RemoveAt(0);
            }

            _flipAheadEligible.Add(requestId);
        }
    }

    // ---- posted flip captures (SHARPEMU_METAL_V2_ASYNC_FLIP, default on) ----
    //
    // Upstream #1184's run-ahead flips on this host. A GPU flip's id is taken where the command thread parses
    // it (VideoOutBackendServices.AllocateGpuFlipId: from then on video-out counts the buffer as flipped, so
    // WAIT_FLIP and IsFlipDone see it), and the reservation and capture (PrepareFlip's worker half: reserve under
    // that id, CaptureFlip, which copies the frame in the stream and publishes it) are queued to the worker at
    // the flip's place in the stream. The parser goes on with the next frame instead of waiting for the worker.
    // Everything the guest observes keeps its order on the worker: the flip's end-of-pipe completion (labels,
    // interrupt, CompleteFlipOnGpu) is queued after the capture by the same thread, the next frame's draws are
    // queued after it, and the frame boundary is acknowledged from the worker after the frame's commit
    // (TryDeferFrameBoundary). A submission's consumed callback waits for the captures posted before it
    // (WaitForPendingFlipCapture), as upstream's does. CPU flips (PrepareCpuFlip) still wait.
    // SHARPEMU_METAL_V2_ASYNC_FLIP=0 waits for the worker at every flip and frame boundary again.
    internal static readonly bool AsyncFlipEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_ASYNC_FLIP") != "0";

    /// <summary>Whether this host posts flip captures and frame boundaries (tests set it per host).</summary>
    internal bool AsyncFlip { get; set; } = AsyncFlipEnabled;

    // Ids posted and not yet captured, and how many flips were posted and captured, under the gate. Only the
    // command thread posts; only the worker captures, in the order posted.
    private readonly object _postedFlipGate = new();
    private readonly HashSet<ulong> _uncapturedFlips = new();
    private long _postedFlipSequence;
    private long _capturedFlipSequence;
    private long _postedFlips;
    private long _deferredFrameBoundaries;
    private long _uncapturedFlipsCancelled;

    /// <summary>Flip captures the command thread queued without waiting for the worker.</summary>
    internal long PostedFlips => Interlocked.Read(ref _postedFlips);

    /// <summary>Frame boundaries acknowledged from the worker instead of waited for.</summary>
    internal long DeferredFrameBoundaries => Interlocked.Read(ref _deferredFrameBoundaries);

    /// <summary>Posted flips the worker never captured, cancelled when the command thread stopped.</summary>
    internal long UncapturedFlipsCancelled => Interlocked.Read(ref _uncapturedFlipsCancelled);

    /// <summary>Posted flips the worker has not captured yet.</summary>
    internal int UncapturedFlipCount
    {
        get
        {
            lock (_postedFlipGate)
            {
                return _uncapturedFlips.Count;
            }
        }
    }

    // Command thread. A recorded flip (recordedId nonzero: sceAgcDcbSetFlip reserved it in video-out, and the stream
    // released it at this position, PrepareRecordedGpuFlip) is captured under that reservation; any other flip takes
    // its id here and is reserved under it on the worker.
    private ulong PostFlipCapture(int handle, int index, int flipMode, long flipArgument, ulong recordedId = 0)
    {
        var request = recordedId != 0 ? recordedId : VideoOutBackendServices.AllocateGpuFlipId(handle, index);
        if (request == 0)
        {
            throw Fatal($"The GPU flip id allocation returned zero: handle={handle} index={index} mode={flipMode} arg={flipArgument}.");
        }

        long sequence;
        lock (_postedFlipGate)
        {
            _uncapturedFlips.Add(request);
            sequence = ++_postedFlipSequence;
        }

        try
        {
            var recorded = recordedId != 0;
            _commandThread!.Post(() => CaptureReservedFlip(handle, index, flipMode, flipArgument, request, sequence, recorded));
        }
        catch
        {
            lock (_postedFlipGate)
            {
                _uncapturedFlips.Remove(request);
                _postedFlipSequence--;
            }

            VideoOutBackendServices.CancelFlip(request);
            throw;
        }

        Interlocked.Increment(ref _postedFlips);
        return request;
    }

    // Worker, at the flip's place in the stream: what PrepareFlip does on the worker, under the parsed id (a recorded
    // flip is reserved already, as a GPU-queued flip).
    private void CaptureReservedFlip(int handle, int index, int flipMode, long flipArgument, ulong request, long sequence,
        bool recorded)
    {
        try
        {
            DrainDraws();
            if (!recorded)
            {
                var result = VideoOutBackendServices.TryReserveFlipRequest(
                    handle, index, flipMode, flipArgument, gpuQueued: true, out var reserved, request);
                if (result != 0)
                {
                    throw Fatal(
                        $"Could not submit the GPU flip: result=0x{result:X8} handle={handle} index={index} mode={flipMode} arg={flipArgument} request={request}.");
                }

                if (reserved != request)
                {
                    throw Fatal($"The GPU flip was reserved under request {reserved}, not its parsed id {request}.");
                }
            }

            CaptureFlip(handle, index, request, flipMode, flipArgument, gpuQueued: true);
        }
        catch
        {
            VideoOutBackendServices.CancelFlip(request);
            throw;
        }
        finally
        {
            // After the frame was published: a slot count read meanwhile sees it twice, never not at all.
            lock (_postedFlipGate)
            {
                _uncapturedFlips.Remove(request);
                _capturedFlipSequence = sequence;
                Monitor.PulseAll(_postedFlipGate);
            }

            CommandStream.NotifyFlipSlotAvailable();
        }
    }

    // Command thread: a flip slot counting the posted flips the worker has not captured yet.
    private bool HasFlipSlotWithPostedFlips()
    {
        int reserved;
        lock (_postedFlipGate)
        {
            reserved = _uncapturedFlips.Count;
        }

        return _flipTarget?.HasFlipSlot(reserved) ?? true;
    }

    // Command thread: returns once the worker has captured every flip posted so far.
    private void WaitForPostedFlipCaptures()
    {
        if (!OnCommandThread)
        {
            return;
        }

        lock (_postedFlipGate)
        {
            var target = _postedFlipSequence;
            if (_capturedFlipSequence >= target)
            {
                return;
            }

            // The frame waits for the worker as it waits for a compile (MetalRenderHost.CommandThread.cs RunTagged).
            using var stall = SharpEmu.HLE.HostCompileStall.Shared.BeginWorkerWait();
            while (_capturedFlipSequence < target)
            {
                _commandThread!.ThrowIfFailed();
                _ = Monitor.Wait(_postedFlipGate, 10);
            }
        }
    }

    // After the command thread stopped and ran its items: a posted flip the worker never reached (it failed
    // first) still holds its buffer in video-out. Cancelled, loudly.
    private void CancelUncapturedFlips(string reason)
    {
        ulong[] leftover;
        lock (_postedFlipGate)
        {
            if (_uncapturedFlips.Count == 0)
            {
                return;
            }

            leftover = [.. _uncapturedFlips];
            _uncapturedFlips.Clear();
            _capturedFlipSequence = _postedFlipSequence;
            Monitor.PulseAll(_postedFlipGate);
        }

        foreach (var request in leftover)
        {
            VideoOutBackendServices.CancelFlip(request);
        }

        Interlocked.Add(ref _uncapturedFlipsCancelled, leftover.Length);
        Console.Error.WriteLine(
            $"[METAL-V2][WARN] {leftover.Length} posted flip(s) were never captured and are cancelled: {reason}.");
    }

    // RecordEndOfPipe queued the flip's completion: the buffer carrying it is committed (or the
    // completion already ran inline, in which case video-out ignores the late notice).
    private void NoteFlipRecordedIfEligible(ulong requestId)
    {
        if (!MetalV2Diagnostics.FlipAhead || requestId == 0)
        {
            return;
        }

        bool eligible;
        lock (_flipAheadEligible)
        {
            eligible = _flipAheadEligible.Remove(requestId);
        }

        if (eligible)
        {
            VideoOutBackendServices.NoteFlipRecorded(requestId);
        }
    }
}
