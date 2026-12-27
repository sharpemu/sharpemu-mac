// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Live switches the render host owns (LiveSwitches; docs/macos/configuration.md, "Live switches, in-run A/B and the delay probe"). Each
/// is a plain property the hot path reads as before (one load); a live change is committed on the worker at its frame
/// boundary (MetalCommandStream's flip, LiveAb.WorkerFrame), after the frame's command buffer went out and before the
/// next item, so no encoder, pass or command buffer straddles two values:
/// <list type="bullet">
/// <item>SHARPEMU_METAL_V2_ENCODER_BARRIER: how the next encoders are ordered. Every encoder of the new command buffer
/// takes the new mode; a fence wait with no update before it in the buffer orders nothing, as for the first buffer.</item>
/// </list>
/// The host also hands the live controller its cumulative counters for the per-window line (draws, worker idle, GPU
/// busy), read on the worker at each of its frames while a schedule or command file is set or the static precompile
/// watches the frames (PrecompileHeadroom).
/// </summary>
internal sealed partial class MetalRenderHost
{
    private readonly long[] _delayReport = DiagDelay.NewReport();
    private long _liveDraws;
    // Draws the performance overlay took out of the counter (ReadAndResetPerfCounters), on its thread.
    private long _liveDrawsReadElsewhere;
    private long _liveIdleTicks;
    private long _liveGpuWaitTicks;
    private double _liveGpuMs;

    private void InitializeLive()
    {
        LiveSwitches.EncoderBarrier.Subscribe(this, static (host, value) => host.EncoderOrdering = (EncoderOrderingMode)value);
        LiveSwitches.CommitWhenGpuDry.Subscribe(this, static (host, value) => host.CommitWhenGpuDry = value != 0);
        LiveSwitches.CommitWantedWhenGpuDry.Subscribe(this, static (host, value) => host.CommitWantedWhenGpuDry = value);
        LiveSwitches.GpuDryMinCommands.Subscribe(this, static (host, value) => host.GpuDryMinCommands = value);
        LiveSwitches.GpuDryMinMicroseconds.Subscribe(this, static (host, value) => host.GpuDryMinTicks = GpuDryTicks(value));
        LiveSwitches.ReachTrim.Subscribe(this, static (host, value) => host.ReachTrimMode = value);
        LiveSwitches.HeapWatch.Subscribe(this, static (host, value) =>
        {
            // A watch that missed a write is not trusted again (MetalRenderHost.HeapWatch.cs).
            var refused = value == 1 && host.HeapWatchMissed != 0;
            host.HeapWatchEnabled = value != 0 && !refused;
            host.HeapWatchVerify = value == 2;
            if (refused)
            {
                Console.Error.WriteLine($"[METAL-V2][WARN] The bindless heap's write watch stays off: it missed {host.HeapWatchMissed} writes.");
            }
        });
        if (LiveAb.Enabled)
        {
            var self = new WeakReference<MetalRenderHost>(this);
            LiveAb.HostCounters = () => self.TryGetTarget(out var host) ? host.LiveCounters() : default;
        }
    }

    // ReportCounters took these out of the periodic counters; the live totals keep them.
    private void NoteLiveCounters(long draws, long idleTicks, long gpuWaitTicks, double gpuBusyMs)
    {
        _liveGpuWaitTicks += gpuWaitTicks;
        _liveDraws += draws;
        _liveIdleTicks += idleTicks;
        _liveGpuMs += gpuBusyMs;
    }

    // On the worker, as ReportCounters: the totals since the start, the periodic counters not yet taken included.
    internal (long Draws, long IdleTicks, double GpuMs) LiveCounters() =>
        (_liveDraws + Interlocked.Read(ref _liveDrawsReadElsewhere) + Interlocked.Read(ref _drawCount),
            _liveIdleTicks + Interlocked.Read(ref _idleTicks), _liveGpuMs + _gpuBusySeconds * 1000.0);

    // On the worker, for PrecompileHeadroom: a worker that waits for the GPU leaves its core as free as an idle one, and
    // the GPU's time counts already.
    internal (long FreeTicks, double GpuMs) HeadroomCounters()
    {
        var (_, idleTicks, gpuMs) = LiveCounters();
        return (idleTicks + _liveGpuWaitTicks + Interlocked.Read(ref _gpuWaitTicks), gpuMs);
    }
}
