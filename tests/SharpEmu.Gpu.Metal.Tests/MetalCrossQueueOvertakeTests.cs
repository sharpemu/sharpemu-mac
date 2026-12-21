// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Cross-queue scheduling in isolation (raw Metal, no emulator): a ~30 ms chain of compute encoders runs on one queue
/// and, 4 ms after it was committed, a one-thread dispatch is committed on the same queue, a second MTLCommandQueue, one
/// from newCommandQueueWithDescriptor: with an unretained MTLCommandBufferDescriptor, or a Metal 4 queue
/// (MTL4CommandQueue); the chain saturates the GPU or leaves most of it idle, in one command buffer or twelve. The public
/// API has no queue priority (only MTLIOCommandQueue has one). Measured on an M4 (2026-12-21): with nothing ordering them
/// the tiny dispatch overtakes in every variant, the same queue included (GPU start 15-32 ms before the chain ends);
/// when every encoder waits on and updates one MTLFence, as the emulator's encoder ordering does, it starts exactly at
/// the chain's end on either queue. The frame-overlap stream's "hoisted buffers start only in idle gaps of the tail" is
/// that fence, not the GPU's scheduling. Device only (SHARPEMU_TEST_REQUIRE_DEVICE=1); it prints [CROSS-QUEUE] lines and
/// asserts only that every tiny buffer ran.
/// </summary>
public sealed unsafe class MetalCrossQueueOvertakeTests(ITestOutputHelper output)
{
    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    [DllImport("/System/Library/Frameworks/QuartzCore.framework/QuartzCore")]
    private static extern double CACurrentMediaTime();

    public enum Submit
    {
        SameQueue,
        SecondQueue,
        DescriptorQueueUnretained,
        Metal4Queue,
    }

    private sealed record Result(string Name, double ChainMs, double RemainingAtCommitMs, double TinyMs, double TinyGpuStartAfterChainEndMs);

    private nint _heavy, _tiny, _words, _flag, _fence;
    private bool _fenceChain, _shareTracked;
    private uint _lowIterations = 1 << 16;

    [Fact]
    public void TinyBufferOnAnotherQueueAgainstALongComputeChain()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Cross-queue scheduling is measured on the device only.");
            return;
        }

        var device = Device.Value;
        Assert.NotEqual(0, device);
        _heavy = MetalTestPipeline(device,
            "kernel void bench(device uint* words [[buffer(0)]], constant uint& iterations [[buffer(1)]], " +
            "uint index [[thread_position_in_grid]]) { uint x = index; for (uint k = 0; k < iterations; k++) { x = x * 1664525u + 1013904223u; } " +
            "if (x == 0x12345678u) { words[index & 0xFFFF] = x; } }");
        _tiny = MetalTestPipeline(device,
            "kernel void bench(device atomic_uint* flag [[buffer(0)]], uint index [[thread_position_in_grid]]) { " +
            "atomic_store_explicit(flag, 1u, memory_order_relaxed); }");
        var selNewBuffer = MetalNative.Selector("newBufferWithLength:options:");
        _words = MetalNative.SendNewBuffer(device, selNewBuffer, 0x40000, 0);
        _flag = MetalNative.SendNewBuffer(device, selNewBuffer, 4096, 0);

        var queueA = MetalNative.Send(device, MetalNative.Selector("newCommandQueue"));
        var queueB = MetalNative.Send(device, MetalNative.Selector("newCommandQueue"));
        var descriptor = MetalNative.Send(MetalNative.Send(MetalNative.Class("MTLCommandQueueDescriptor"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
        var queueDescriptor = descriptor == 0 ? 0 : MetalNative.Send(device, MetalNative.Selector("newCommandQueueWithDescriptor:"), descriptor);
        var queue4 = MetalNative.SendBool(device, MetalNative.Selector("respondsToSelector:"), MetalNative.Selector("newMTL4CommandQueue"))
            ? MetalNative.Send(device, MetalNative.Selector("newMTL4CommandQueue"))
            : 0;

        // Calibrate: one saturating dispatch of ~1.5 ms.
        uint iterations = 4096;
        for (var round = 0; round < 6; round++)
        {
            var ms = RunChain(queueA, 1, 1, saturate: true, iterations).ChainMs;
            if (ms > 1.2 && ms < 2.0) break;
            iterations = (uint)Math.Clamp(iterations * 1.5 / Math.Max(ms, 0.05), 256, 1 << 22);
        }

        output.WriteLine($"iterations per thread for ~1.5 ms: {iterations}");
        for (var round = 0; round < 8; round++)
        {
            var ms = RunChain(queueA, 1, 1, saturate: false, iterations).ChainMs;
            if (ms > 1.2 && ms < 2.0) break;
            _lowIterations = (uint)Math.Clamp(_lowIterations * 1.5 / Math.Max(ms, 0.05), 256, 1u << 30);
        }

        output.WriteLine($"low-occupancy iterations per thread for ~1.5 ms: {_lowIterations}");
        _fence = MetalNative.Send(device, MetalNative.Selector("newFence"));
        var results = new List<Result>();
        for (var repeat = 0; repeat < 3; repeat++)
        {
            results.Add(Measure("same_queue", queueA, queueA, Submit.SameQueue, 24, 1, true, iterations));
            results.Add(Measure("second_queue saturated 1cb", queueA, queueB, Submit.SecondQueue, 24, 1, true, iterations));
            results.Add(Measure("second_queue saturated 12cb", queueA, queueB, Submit.SecondQueue, 24, 12, true, iterations));
            results.Add(Measure("second_queue low_occupancy 1cb", queueA, queueB, Submit.SecondQueue, 24, 1, false, iterations));
            if (queueDescriptor != 0)
            {
                results.Add(Measure("descriptor_queue unretained 1cb", queueA, queueDescriptor, Submit.DescriptorQueueUnretained, 24, 1, true, iterations));
            }

            if (queue4 != 0)
            {
                results.Add(Measure("mtl4_queue saturated 1cb", queueA, queue4, Submit.Metal4Queue, 24, 1, true, iterations));
                results.Add(Measure("mtl4_queue low_occupancy 1cb", queueA, queue4, Submit.Metal4Queue, 24, 1, false, iterations));
            }

            // What the emulator does: every encoder waits on and updates one MTLFence (EncoderOrdering=Fence).
            _fenceChain = true;
            results.Add(Measure("fence_chain same_queue", queueA, queueA, Submit.SameQueue, 24, 1, true, iterations));
            results.Add(Measure("fence_chain second_queue", queueA, queueB, Submit.SecondQueue, 24, 1, true, iterations));
            _fenceChain = false;
            // A tracked buffer bound by both (automatic hazard tracking orders them).
            _shareTracked = true;
            results.Add(Measure("tracked_shared_buffer same_queue", queueA, queueA, Submit.SameQueue, 24, 1, true, iterations));
            results.Add(Measure("tracked_shared_buffer second_queue", queueA, queueB, Submit.SecondQueue, 24, 1, true, iterations));
            _shareTracked = false;
        }

        output.WriteLine($"mtl4 queue available: {(queue4 != 0 ? "yes" : "no")}");
        output.WriteLine("variant | chain ms | chain left at tiny commit ms | tiny commit->seen ms | tiny GPU start - chain end ms (classic only)");
        foreach (var r in results)
        {
            output.WriteLine($"{r.Name} | {r.ChainMs:F1} | {r.RemainingAtCommitMs:F1} | {r.TinyMs:F2} | {(double.IsNaN(r.TinyGpuStartAfterChainEndMs) ? "-" : r.TinyGpuStartAfterChainEndMs.ToString("F2"))}");
            Console.Error.WriteLine($"[CROSS-QUEUE] {r.Name} chain_ms={r.ChainMs:F1} left_ms={r.RemainingAtCommitMs:F1} tiny_ms={r.TinyMs:F2} tiny_start_minus_chain_end_ms={r.TinyGpuStartAfterChainEndMs:F2}");
        }
    }

    private (double ChainMs, nint Last, double Start) RunChain(nint queue, int encoders, int buffers, bool saturate, uint iterations, bool wait = true)
    {
        var perBuffer = Math.Max(1, encoders / buffers);
        nint last = 0;
        double start = 0;
        for (var b = 0; b < buffers; b++)
        {
            var commandBuffer = MetalNative.Send(queue, MetalNative.Selector("commandBuffer"));
            MetalNative.SendVoid(commandBuffer, MetalNative.Selector("retain"));
            for (var e = 0; e < perBuffer; e++)
            {
                var encoder = MetalNative.Send(commandBuffer, MetalNative.Selector("computeCommandEncoder"));
                if (_fenceChain) MetalNative.SendVoid(encoder, MetalNative.Selector("waitForFence:"), _fence);
                MetalNative.SendVoid(encoder, MetalNative.Selector("setComputePipelineState:"), _heavy);
                MetalNative.SendSetBuffer(encoder, MetalNative.Selector("setBuffer:offset:atIndex:"), _words, 0, 0);
                // Low occupancy: four threadgroups of 64 threads with a long loop each (calibrated to ~1.5 ms per encoder):
                // the encoder lasts about as long as a saturating one but leaves most of the GPU idle.
                var it = saturate ? iterations : _lowIterations;
                MetalNative.SendSetBytes(encoder, MetalNative.Selector("setBytes:length:atIndex:"), (nint)(&it), 4, 1);
                var groups = saturate ? 2048u : 4u;
                MetalNative.SendDispatch(encoder, MetalNative.Selector("dispatchThreadgroups:threadsPerThreadgroup:"),
                    new MtlSize { Width = groups, Height = 1, Depth = 1 }, new MtlSize { Width = saturate ? 256u : 64u, Height = 1, Depth = 1 });
                if (_fenceChain) MetalNative.SendVoid(encoder, MetalNative.Selector("updateFence:"), _fence);
                MetalNative.SendVoid(encoder, MetalNative.Selector("endEncoding"));
            }

            if (b == 0) start = CACurrentMediaTime();
            MetalNative.SendVoid(commandBuffer, MetalNative.Selector("commit"));
            if (last != 0) MetalNative.SendVoid(last, MetalNative.Selector("release"));
            last = commandBuffer;
        }

        if (!wait)
        {
            return (0, last, start);
        }

        MetalNative.SendVoid(last, MetalNative.Selector("waitUntilCompleted"));
        var ms = (MetalNative.SendDouble(last, MetalNative.Selector("GPUEndTime")) - start) * 1000;
        MetalNative.SendVoid(last, MetalNative.Selector("release"));
        return (ms, 0, start);
    }

    private Result Measure(string name, nint queueA, nint queueB, Submit submit, int encoders, int buffers, bool saturate, uint iterations)
    {
        var flag = (uint*)MetalNative.Send(_flag, MetalNative.Selector("contents"));
        Volatile.Write(ref flag[0], 0);
        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            var (_, last, chainStart) = RunChain(queueA, encoders, buffers, saturate, iterations, wait: false);
            // The tiny buffer is committed a few milliseconds into the chain, as the post-present buffers are.
            var deadline = chainStart + 0.004;
            while (CACurrentMediaTime() < deadline) Thread.SpinWait(64);
            nint tinyBuffer = 0;
            double commit;
            if (submit == Submit.Metal4Queue)
            {
                commit = CommitMetal4(queueB);
            }
            else
            {
                if (submit == Submit.DescriptorQueueUnretained)
                {
                    var bufferDescriptor = MetalNative.Send(MetalNative.Send(MetalNative.Class("MTLCommandBufferDescriptor"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
                    MetalNative.SendVoidBool(bufferDescriptor, MetalNative.Selector("setRetainedReferences:"), false);
                    tinyBuffer = MetalNative.Send(queueB, MetalNative.Selector("commandBufferWithDescriptor:"), bufferDescriptor);
                }
                else
                {
                    tinyBuffer = MetalNative.Send(queueB, MetalNative.Selector("commandBuffer"));
                }

                var encoder = MetalNative.Send(tinyBuffer, MetalNative.Selector("computeCommandEncoder"));
                if (_fenceChain) MetalNative.SendVoid(encoder, MetalNative.Selector("waitForFence:"), _fence);
                MetalNative.SendVoid(encoder, MetalNative.Selector("setComputePipelineState:"), _tiny);
                MetalNative.SendSetBuffer(encoder, MetalNative.Selector("setBuffer:offset:atIndex:"), _flag, 0, 0);
                if (_shareTracked) MetalNative.SendSetBuffer(encoder, MetalNative.Selector("setBuffer:offset:atIndex:"), _words, 0, 1);
                MetalNative.SendDispatch(encoder, MetalNative.Selector("dispatchThreadgroups:threadsPerThreadgroup:"),
                    new MtlSize { Width = 1, Height = 1, Depth = 1 }, new MtlSize { Width = 1, Height = 1, Depth = 1 });
                MetalNative.SendVoid(encoder, MetalNative.Selector("endEncoding"));
                commit = CACurrentMediaTime();
                MetalNative.SendVoid(tinyBuffer, MetalNative.Selector("commit"));
            }

            var timeout = commit + 5;
            while (Volatile.Read(ref flag[0]) == 0 && CACurrentMediaTime() < timeout) Thread.SpinWait(16);
            var seen = CACurrentMediaTime();
            Assert.True(Volatile.Read(ref flag[0]) != 0, $"{name}: the tiny buffer never ran");
            MetalNative.SendVoid(last, MetalNative.Selector("waitUntilCompleted"));
            var chainEnd = MetalNative.SendDouble(last, MetalNative.Selector("GPUEndTime"));
            MetalNative.SendVoid(last, MetalNative.Selector("release"));
            var tinyStart = double.NaN;
            if (tinyBuffer != 0)
            {
                MetalNative.SendVoid(tinyBuffer, MetalNative.Selector("waitUntilCompleted"));
                tinyStart = (MetalNative.SendDouble(tinyBuffer, MetalNative.Selector("GPUStartTime")) - chainEnd) * 1000;
            }

            return new Result(name, (chainEnd - chainStart) * 1000, (chainEnd - commit) * 1000, (seen - commit) * 1000, tinyStart);
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }

    private nint _allocator, _table, _residency;

    // MTL4: allocator, command buffer, argument table holding the flag's GPU address, a residency set with the flag.
    private double CommitMetal4(nint queue)
    {
        var device = Device.Value;
        if (_allocator == 0)
        {
            _allocator = MetalNative.Send(device, MetalNative.Selector("newCommandAllocator"));
            var tableDescriptor = MetalNative.Send(MetalNative.Send(MetalNative.Class("MTL4ArgumentTableDescriptor"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
            MetalNative.SendVoidNUInt(tableDescriptor, MetalNative.Selector("setMaxBufferBindCount:"), 1);
            nint error = 0;
            _table = MetalNative.Send(device, MetalNative.Selector("newArgumentTableWithDescriptor:error:"), tableDescriptor, ref error);
            Assert.True(_table != 0, MetalNative.DescribeError(error));
            var residencyDescriptor = MetalNative.Send(MetalNative.Send(MetalNative.Class("MTLResidencySetDescriptor"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
            error = 0;
            _residency = MetalNative.Send(device, MetalNative.Selector("newResidencySetWithDescriptor:error:"), residencyDescriptor, ref error);
            Assert.True(_residency != 0, MetalNative.DescribeError(error));
            MetalNative.SendVoid(_residency, MetalNative.Selector("addAllocation:"), _flag);
            MetalNative.SendVoid(_residency, MetalNative.Selector("commit"));
            MetalNative.SendVoid(queue, MetalNative.Selector("addResidencySet:"), _residency);
        }

        MetalNative.SendVoid(_allocator, MetalNative.Selector("reset"));
        var commandBuffer = MetalNative.Send(device, MetalNative.Selector("newCommandBuffer"));
        Assert.NotEqual(0, commandBuffer);
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("beginCommandBufferWithAllocator:"), _allocator);
        var encoder = MetalNative.Send(commandBuffer, MetalNative.Selector("computeCommandEncoder"));
        var address = MetalNative.SendGpuAddress(_flag, MetalNative.Selector("gpuAddress"));
        SharpEmu.Gpu.Metal.V2.MetalV2Native.SendSetBufferOffset(_table, MetalNative.Selector("setAddress:atIndex:"), (nuint)address, 0);
        MetalNative.SendVoid(encoder, MetalNative.Selector("setArgumentTable:"), _table);
        MetalNative.SendVoid(encoder, MetalNative.Selector("setComputePipelineState:"), _tiny);
        MetalNative.SendDispatch(encoder, MetalNative.Selector("dispatchThreadgroups:threadsPerThreadgroup:"),
            new MtlSize { Width = 1, Height = 1, Depth = 1 }, new MtlSize { Width = 1, Height = 1, Depth = 1 });
        MetalNative.SendVoid(encoder, MetalNative.Selector("endEncoding"));
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("endCommandBuffer"));
        var commit = CACurrentMediaTime();
        var buffers = stackalloc nint[1];
        buffers[0] = commandBuffer;
        SharpEmu.Gpu.Metal.V2.MetalV2Native.SendVoidArray(queue, MetalNative.Selector("commit:count:"), (nint)buffers, 1);
        return commit;
    }

    private static nint MetalTestPipeline(nint device, string body)
    {
        var options = MetalNative.Send(MetalNative.Send(MetalNative.Class("MTLCompileOptions"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
        nint error = 0;
        var library = MetalNative.Send(device, MetalNative.Selector("newLibraryWithSource:options:error:"),
            MetalNative.NsString("#include <metal_stdlib>\nusing namespace metal;\n" + body), options, ref error);
        Assert.True(library != 0, MetalNative.DescribeError(error));
        var function = MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString("bench"));
        nint pipelineError = 0;
        var pipeline = MetalNative.Send(device, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), function, ref pipelineError);
        Assert.True(pipeline != 0, MetalNative.DescribeError(pipelineError));
        return pipeline;
    }
}
