// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Keeps the GPU busy with short command buffers of plain arithmetic while no work of the host is on it, so that its clock stays up:
/// a GPU that idles between command buffers runs the same dispatch at a third to all of its clock, and no two measurements agree.
/// Only the frame replay starts one (docs/macos/frame-replay.md). A commit of the host waits for the pieces under way
/// (<see cref="StandAside"/>) and none starts before that work is finished: Apple GPUs run two queues at the same time, and a piece
/// beside a dispatch would be measured with it. Whoever measures counts what overlapped nevertheless, from the times of
/// <paramref name="filled"/> (the GPU's own, in seconds).
/// </summary>
internal sealed class MetalGpuFiller : IDisposable
{
    // Two, so that the GPU has the next piece when one ends.
    private const int Pieces = 2;
    private const double PieceSeconds = 150e-6;
    private const uint MostSteps = 1 << 20;

    private const string Source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void sharpemu_fill_time(device uint* never [[buffer(0)]], constant uint& steps [[buffer(1)]],
            uint index [[thread_position_in_grid]]) {
            uint value = index;
            for (uint step = 0; step < steps; step++) value = value * 1664525u + 1013904223u;
            // Written so that the compiler keeps the loop; nobody reads it.
            never[value & 255u] = value;
        }
        """;

    private static readonly nint SelCommandBuffer = MetalNative.Selector("commandBuffer");
    private static readonly nint SelComputeEncoder = MetalNative.Selector("computeCommandEncoder");
    private static readonly nint SelSetPipeline = MetalNative.Selector("setComputePipelineState:");
    private static readonly nint SelSetBuffer = MetalNative.Selector("setBuffer:offset:atIndex:");
    private static readonly nint SelSetBytes = MetalNative.Selector("setBytes:length:atIndex:");
    private static readonly nint SelDispatch = MetalNative.Selector("dispatchThreadgroups:threadsPerThreadgroup:");
    private static readonly nint SelEndEncoding = MetalNative.Selector("endEncoding");
    private static readonly nint SelCommit = MetalNative.Selector("commit");
    private static readonly nint SelWaitUntilCompleted = MetalNative.Selector("waitUntilCompleted");
    private static readonly nint SelGpuStartTime = MetalNative.Selector("GPUStartTime");
    private static readonly nint SelGpuEndTime = MetalNative.Selector("GPUEndTime");
    private static readonly nint SelRetain = MetalNative.Selector("retain");
    private static readonly nint SelRelease = MetalNative.Selector("release");

    private readonly Func<ulong> _finished;
    private readonly Action<double, double> _filled;
    private readonly nint _queue;
    private readonly nint _pipeline;
    private readonly nint _buffer;
    private readonly Lock _gate = new();
    private readonly Queue<nint> _pieces = new();
    private readonly HostHelperThread _thread;
    private ulong _until;
    private uint _steps = 1024;
    private volatile bool _stopping;

    /// <param name="committed">The last work of the host committed so far.</param>
    /// <param name="finished">All work of the host up to this number is finished.</param>
    public MetalGpuFiller(nint device, ulong committed, Func<ulong> finished, Action<double, double> filled)
    {
        _until = committed;
        _finished = finished;
        _filled = filled;
        using var pool = MetalAutoreleasePool.Enter();
        nint error = 0;
        var library = MetalCompilerService.Send(device, MetalNative.Selector("newLibraryWithSource:options:error:"), MetalNative.NsString(Source), 0, ref error);
        if (library == 0)
        {
            throw GpuFatal.Fatal($"The filler's kernel did not compile: {MetalNative.DescribeError(error)}.");
        }

        var function = MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString("sharpemu_fill_time"));
        MetalNative.SendVoid(library, SelRelease);
        _pipeline = MetalCompilerService.Send(device, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), function, ref error);
        MetalNative.SendVoid(function, SelRelease);
        _queue = MetalNative.Send(device, MetalNative.Selector("newCommandQueueWithMaxCommandBufferCount:"), 8);
        _buffer = MetalNative.SendNewBuffer(device, MetalNative.Selector("newBufferWithLength:options:"), 1024, 0);
        if (_pipeline == 0 || _queue == 0 || _buffer == 0)
        {
            throw GpuFatal.Fatal($"The filler has no pipeline, queue or buffer: {MetalNative.DescribeError(error)}.");
        }

        _thread = HostHelperThread.Start("SharpEmu GPU filler", 256 << 10, Run);
    }

    /// <summary>
    /// Before the host commits work: returns when no piece is on the GPU, and none starts until <paramref name="work"/> is finished.
    /// </summary>
    public void StandAside(ulong work)
    {
        lock (_gate)
        {
            _until = Math.Max(_until, work);
            foreach (var piece in _pieces)
            {
                MetalNative.SendVoid(piece, SelWaitUntilCompleted);
            }
        }
    }

    private void Run()
    {
        while (!_stopping)
        {
            using var pool = MetalAutoreleasePool.Enter();
            nint oldest;
            lock (_gate)
            {
                while (_pieces.Count < Pieces && _finished() >= _until)
                {
                    _pieces.Enqueue(Commit());
                }

                _ = _pieces.TryPeek(out oldest);
            }

            if (oldest == 0)
            {
                // The host's work ends within milliseconds; the clock falls as fast.
                Thread.Sleep(TimeSpan.FromMicroseconds(50));
                continue;
            }

            Retire(oldest);
        }

        while (_pieces.TryPeek(out var piece))
        {
            Retire(piece);
        }
    }

    // Only the filler's thread takes pieces away, so the oldest stays valid outside the gate.
    private void Retire(nint piece)
    {
        MetalNative.SendVoid(piece, SelWaitUntilCompleted);
        lock (_gate)
        {
            _ = _pieces.Dequeue();
        }

        var (start, end) = (MetalNative.SendDouble(piece, SelGpuStartTime), MetalNative.SendDouble(piece, SelGpuEndTime));
        MetalNative.SendVoid(piece, SelRelease);
        if (end > start && start > 0)
        {
            _filled(start, end);
            // Towards the wanted length, whatever the clock is.
            _steps = (uint)Math.Clamp(_steps * Math.Clamp(PieceSeconds / (end - start), 0.5, 2), 64, MostSteps);
        }
    }

    private unsafe nint Commit()
    {
        var buffer = MetalNative.Send(MetalNative.Send(_queue, SelCommandBuffer), SelRetain);
        var encoder = MetalNative.Send(buffer, SelComputeEncoder);
        var steps = _steps;
        MetalNative.SendVoid(encoder, SelSetPipeline, _pipeline);
        MetalNative.SendSetBuffer(encoder, SelSetBuffer, _buffer, 0, 0);
        MetalNative.SendSetBytes(encoder, SelSetBytes, (nint)(&steps), sizeof(uint), 1);
        MetalNative.SendDispatch(encoder, SelDispatch, new MtlSize { Width = 256, Height = 1, Depth = 1 }, new MtlSize { Width = 32, Height = 1, Depth = 1 });
        MetalNative.SendVoid(encoder, SelEndEncoding);
        MetalNative.SendVoid(buffer, SelCommit);
        return buffer;
    }

    public void Dispose()
    {
        _stopping = true;
        if (!_thread.JoinOrReport(TimeSpan.FromSeconds(5)))
        {
            return;
        }

        MetalNative.SendVoid(_buffer, SelRelease);
        MetalNative.SendVoid(_queue, SelRelease);
        MetalNative.SendVoid(_pipeline, SelRelease);
    }
}
