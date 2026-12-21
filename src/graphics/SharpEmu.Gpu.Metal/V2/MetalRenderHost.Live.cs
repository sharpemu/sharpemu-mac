// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Live switches the render host owns (LiveSwitches; docs/macos/configuration.md, "Live switches and in-run A/B"). Each
/// is a plain property the hot path reads as before (one load); a live change is committed on the worker at its frame
/// boundary (MetalCommandStream's flip, LiveAb.WorkerFrame), after the frame's command buffer went out and before the
/// next item, so no encoder, pass or command buffer straddles two values:
/// <list type="bullet">
/// <item>SHARPEMU_METAL_V2_LAZY_WRITE_FENCES: decides, per write boundary, whether an eager fence ends the open compute
/// encoder. A boundary remembered under the lazy rule is planted at the next point with no encoder open in either
/// mode, and a commit plants or drops it, so nothing is left behind.</item>
/// <item>SHARPEMU_METAL_V2_OCCLUSION_SUMS_IN_ENCODER: picks where owed prefix sums are encoded the next time they are
/// (the end of the open compute encoder, or an encoder of their own); the choice is made and used within one call
/// (TryEncodeOcclusionReductionsInComputeEncoder, EncodeLabelCopies), so a sum owed under one value is encoded
/// correctly under the other.</item>
/// <item>SHARPEMU_METAL_V2_ENCODER_BARRIER: how the next encoders are ordered. Every encoder of the new command buffer
/// takes the new mode; a fence wait with no update before it in the buffer orders nothing, as for the first buffer.</item>
/// <item>SHARPEMU_METAL_BUFFER_OFFSET_REBIND, SHARPEMU_METAL_RASTER_STATE_SHADOW: what the open encoder holds is tracked
/// in either mode and forgotten when an encoder begins, and no encoder is open at the boundary.</item>
/// <item>SHARPEMU_METAL_DEPTH_STENCIL_MEMO: off, the memo is not kept up to date, so a change forgets it.</item>
/// </list>
/// The host also hands the live controller its cumulative counters for the per-window line (draws, worker idle, GPU
/// busy), read on the worker at each of its frames; they cost nothing unless a schedule or command file is set.
/// </summary>
internal sealed partial class MetalRenderHost
{
    private readonly long[] _delayReport = DiagDelay.NewReport();
    private long _liveDraws;
    private long _liveIdleTicks;
    private double _liveGpuMs;

    private void InitializeLive()
    {
        LiveSwitches.LazyWriteFences.Subscribe(this, static (host, value) => host.LazyWriteFences = value != 0);
        LiveSwitches.OcclusionSumsInEncoder.Subscribe(this, static (host, value) => host.OcclusionSumsInEncoder = value != 0);
        LiveSwitches.EncoderBarrier.Subscribe(this, static (host, value) => host.EncoderOrdering = (EncoderOrderingMode)value);
        LiveSwitches.BufferOffsetRebind.Subscribe(this, static (host, value) => host.BufferOffsetRebind = value != 0);
        LiveSwitches.RasterStateShadow.Subscribe(this, static (host, value) => host.RasterStateShadow = value != 0);
        LiveSwitches.DepthStencilMemo.Subscribe(this, static (host, value) =>
        {
            host.DepthStencilMemo = value != 0;
            host.ForgetDepthStencilMemo();
        });
        if (LiveAb.Enabled)
        {
            var self = new WeakReference<MetalRenderHost>(this);
            LiveAb.HostCounters = () => self.TryGetTarget(out var host) ? host.LiveCounters() : default;
        }
    }

    // ReportCounters took these out of the periodic counters; the live totals keep them.
    private void NoteLiveCounters(long draws, long idleTicks, double gpuBusyMs)
    {
        _liveDraws += draws;
        _liveIdleTicks += idleTicks;
        _liveGpuMs += gpuBusyMs;
    }

    // On the worker, as ReportCounters: the totals since the start, the periodic counters not yet taken included.
    private (long Draws, long IdleTicks, double GpuMs) LiveCounters() =>
        (_liveDraws + Interlocked.Read(ref _drawCount), _liveIdleTicks + Interlocked.Read(ref _idleTicks),
            _liveGpuMs + _gpuBusySeconds * 1000.0);
}
