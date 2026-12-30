// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// What the GPU waited for between two command buffers (gpu_idle on the PERF line).
/// </summary>
/// <remarks>
/// gpu_busy_ms says how long the GPU ran, not why it did not. A buffer that starts after everything before it has finished
/// was waited for, and three times the host knows anyway divide that wait: when its last wait for the GPU returned, when it
/// opened the buffer (its first GPU work follows at once) and when it committed it. In that order they part the idle time
/// into the host waking up, the host working with nothing recorded yet, work recorded but not committed, and the driver
/// starting a committed buffer. Only the third is the commit rules' to give (SHARPEMU_METAL_V2_GPU_DRY_MIN_COMMANDS and
/// _MIN_US, the coalescing limits). Idle time the GPU went into because the host waited for it is counted apart: what
/// ended that wait would have to go, not a commit rule.
///
/// An upload prelude is a command buffer of its own that is not timed, so its GPU time counts as idle here.
/// </remarks>
internal sealed partial class MetalRenderHost
{
    /// <summary>The parts of one idle stretch, in seconds.</summary>
    internal readonly record struct GpuIdleParts(double Waking, double Unrecorded, double Held, double Starting);

    // What the in-flight ring keeps of a submission for this: CACurrentMediaTime seconds, as Metal gives GPUStartTime.
    private readonly record struct GpuIdleTimes(double WaitEnded, double Opened, double Committed, MetalFlushCause Cause);

    private readonly GpuIdleTimes[] _inFlightIdleTimes = new GpuIdleTimes[MaxInFlightSubmissions];
    private double _hostWaitEnded;
    private double _commandBufferOpened;
    private MetalFlushCause _commitCause;

    // The end of the latest GPU work sampled so far.
    private double _gpuIdleSince;

    private long _gpuIdleBuffers, _gpuIdleBuffersAfterWait;

    // Buffers committed and frames ended with one of them: each buffer pays for its label landing, its signals and the
    // encoders that start again in it, so what a lower bar wins is to be read beside what it adds.
    private long _gpuIdleCommits, _gpuIdleFrames;
    private GpuIdleParts _gpuIdle, _gpuIdleAfterWait;
    private readonly double[] _gpuIdleHeldBy = new double[(int)MetalFlushCause.Other + 1];

    /// <summary>
    /// Parts the idle time [from, to) at the end of the host's last wait, the opening and the commit of the buffer that
    /// ended it. A time before the stretch, or before the one ahead of it, takes nothing. Pure, so testable without a device.
    /// </summary>
    internal static GpuIdleParts PartGpuIdle(double from, double to, double waitEnded, double opened, double committed)
    {
        var at = from;
        double Until(double time)
        {
            var end = Math.Max(at, Math.Min(time, to));
            var part = end - at;
            at = end;
            return part;
        }

        return new GpuIdleParts(Until(waitEnded), Until(opened), Until(committed), Until(to));
    }

    // The submission just committed.
    private GpuIdleTimes TakeGpuIdleTimes()
    {
        _gpuIdleCommits++;
        _gpuIdleFrames += _commitCause == MetalFlushCause.Present ? 1 : 0;
        return new GpuIdleTimes(_hostWaitEnded, _commandBufferOpened, _previousCommitTime, _commitCause);
    }

    /// <summary>
    /// Told of every submission the GPU has finished, on the worker: when its buffer was opened and committed and when the
    /// GPU started and ended it (CACurrentMediaTime seconds, as Stopwatch counts them). For a bench; null otherwise.
    /// </summary>
    internal Action<double, double, double, double>? GpuTimesSampled { get; set; }

    // In serial order, with the times of a submission the GPU has finished.
    private void NoteGpuIdle(in GpuIdleTimes times, double gpuStart, double gpuEnd)
    {
        if (gpuStart <= 0 || gpuEnd < gpuStart)
        {
            return;
        }

        GpuTimesSampled?.Invoke(times.Opened, times.Committed, gpuStart, gpuEnd);
        var from = _gpuIdleSince;
        _gpuIdleSince = Math.Max(from, gpuEnd);
        if (from <= 0 || gpuStart <= from)
        {
            return;
        }

        var parts = PartGpuIdle(from, gpuStart, times.WaitEnded, times.Opened, times.Committed);
        if (times.WaitEnded > from)
        {
            _gpuIdleBuffersAfterWait++;
            Add(ref _gpuIdleAfterWait, in parts);
            return;
        }

        _gpuIdleBuffers++;
        Add(ref _gpuIdle, in parts);
        _gpuIdleHeldBy[(int)times.Cause] += parts.Held;

        static void Add(ref GpuIdleParts sum, in GpuIdleParts parts) => sum = new GpuIdleParts(
            sum.Waking + parts.Waking, sum.Unrecorded + parts.Unrecorded, sum.Held + parts.Held, sum.Starting + parts.Starting);
    }

    /// <summary>The idle time since the last call: on its own and behind a host wait, with the buffers that ended it.</summary>
    internal (long Buffers, GpuIdleParts Idle, long BuffersAfterWait, GpuIdleParts IdleAfterWait) TakeGpuIdle()
    {
        var taken = (_gpuIdleBuffers, _gpuIdle, _gpuIdleBuffersAfterWait, _gpuIdleAfterWait);
        _gpuIdleBuffers = _gpuIdleBuffersAfterWait = 0;
        _gpuIdle = _gpuIdleAfterWait = default;
        return taken;
    }

    // Milliseconds. held_by: the held part of the idle time not behind a wait, by why its buffer was committed.
    private string FormatGpuIdle()
    {
        var held = string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"gpudry:{Take(MetalFlushCause.GpuDry):F1},stream:{Take(MetalFlushCause.Stream):F1},waitgpu:{Take(MetalFlushCause.WaitGpu):F1},present:{Take(MetalFlushCause.Present):F1}");
        var rest = _gpuIdleHeldBy.Sum() * 1000.0;
        Array.Clear(_gpuIdleHeldBy);
        var (buffers, idle, waited, afterWait) = TakeGpuIdle();
        var commits = (double)_gpuIdleCommits / Math.Max(_gpuIdleFrames, 1);
        _gpuIdleCommits = _gpuIdleFrames = 0;
        return string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"gpu_idle=[buffers:{buffers},unrecorded:{idle.Unrecorded * 1000.0:F1},held:{idle.Held * 1000.0:F1},starting:{idle.Starting * 1000.0:F1}] " +
            $"gpu_idle_after_wait=[buffers:{waited},waking:{afterWait.Waking * 1000.0:F1},unrecorded:{afterWait.Unrecorded * 1000.0:F1}," +
            $"held:{afterWait.Held * 1000.0:F1},starting:{afterWait.Starting * 1000.0:F1}] gpu_idle_held_by=[{held},other:{rest:F1}] commits_per_frame={commits:F1}");

        double Take(MetalFlushCause cause)
        {
            var taken = _gpuIdleHeldBy[(int)cause] * 1000.0;
            _gpuIdleHeldBy[(int)cause] = 0;
            return taken;
        }
    }
}
