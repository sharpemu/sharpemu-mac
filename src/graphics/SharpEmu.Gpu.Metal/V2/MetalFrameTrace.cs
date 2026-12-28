// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>What the Metal host adds to the frame trace (<see cref="FrameTrace"/>). Every call tests for a running capture itself.</summary>
internal static class MetalFrameTrace
{
    private static readonly nint SelGpuStartTime = MetalNative.Selector("GPUStartTime");
    private static readonly nint SelGpuEndTime = MetalNative.Selector("GPUEndTime");
    private static readonly nint SelKernelStartTime = MetalNative.Selector("kernelStartTime");
    private static readonly nint SelKernelEndTime = MetalNative.Selector("kernelEndTime");

    /// <summary>
    /// A time of a command buffer (seconds since boot without sleep, as CACurrentMediaTime and mach_absolute_time) in Stopwatch
    /// ticks, which on macOS count the same clock in nanoseconds, under Rosetta too.
    /// </summary>
    internal static long Ticks(double seconds) => (long)(seconds * Stopwatch.Frequency);

    /// <summary>Just after the commit of <paramref name="serial"/>; <paramref name="started"/> is when the flush began (0: not traced).</summary>
    public static void Commit(ulong serial, string reason, string lastWork, long started)
    {
        if (started != 0)
        {
            FrameTrace.Span(FrameTraceKind.Commit, started, serial, FrameTrace.Text(reason), d: FrameTrace.Text(lastWork));
        }
    }

    /// <summary>
    /// The end of a completion handler that began at <paramref name="started"/> (0: not traced). A finished buffer's times are final
    /// here, so no submission is missed; the host's own sampling (SampleSubmission) can come before they are.
    /// </summary>
    public static void Handler(nint commandBuffer, ulong serial, long started)
    {
        if (started == 0)
        {
            return;
        }

        FrameTrace.Span(FrameTraceKind.Handler, started, serial);
        Times(FrameTraceKind.Kernel, commandBuffer, serial, SelKernelStartTime, SelKernelEndTime);
        Times(FrameTraceKind.Gpu, commandBuffer, serial, SelGpuStartTime, SelGpuEndTime);
    }

    private static void Times(FrameTraceKind kind, nint commandBuffer, ulong serial, nint start, nint end)
    {
        var from = MetalNative.SendDouble(commandBuffer, start);
        var to = MetalNative.SendDouble(commandBuffer, end);
        // A failed buffer has none.
        if (from > 0 && to >= from)
        {
            FrameTrace.Record(kind, Ticks(from), Ticks(to), serial);
        }
    }

    /// <summary>The worker waited for <paramref name="serial"/> since <paramref name="started"/>, in the wait report's terms.</summary>
    public static void HostWait(ulong serial, long started, in MetalCompletionWait profile, MetalWaitReason reason, ulong address)
    {
        if (FrameTrace.On)
        {
            FrameTrace.Wait(FrameTraceWait.GpuSerial, started, serial, (ulong)profile.SignalTicks,
                reason == MetalWaitReason.ReadRange ? address : 0, (uint)reason);
        }
    }
}
