// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The hazard the label barrier exists for, reproduced on the device with raw Metal: work stores a token into a
// CPU-visible buffer (a fragment shader over a full-screen triangle, or a compute dispatch), something separates it
// from a blit that copies the same token into a label, and the CPU spins on the label. On seeing it the CPU reads the
// work's words (every cache line); a word without the token is a store the label overtook. The CPU then writes a
// sentinel over the words it read and checks, once the command buffer is done, that no late GPU store came back over
// it. Optionally a blit "store" (a command-processor write) sits between the work and the label, behind its own
// barrier, and the label must not overtake that either.
public sealed unsafe partial class MetalEndOfPipeOrderTests
{
    private const int RaceSide = 1024;
    private const int RaceWords = RaceSide * RaceSide;
    private const int RaceStoreWords = 16;

    public enum RaceSeparator
    {
        // The encoder fence chain only.
        Fence,
        // A device-only MTLEvent signalled and waited on.
        DeviceEvent,
        // An MTLSharedEvent signalled and waited on (what EncodeEventBarrier does).
        SharedEvent,
        // An MTLSharedEvent signalled, then a device-only event signalled and waited on.
        SharedSignalDeviceWait,
        // An MTLSharedEvent signalled and nothing waited on: only the fence chain orders the copy.
        SharedSignalOnly,
    }

    internal sealed class RaceResult
    {
        public int Tries;
        public int Stale;
        public int Late;
        public int StoreStale;
        public int Timeouts;
        public double GpuMicroseconds;
        public int Failures => Stale + Late + StoreStale + Timeouts;
    }

    // A label race rig: one queue, the work pipelines, CPU-visible untracked buffers.
    internal sealed class LabelRaceRig : IDisposable
    {
        private readonly nint _device;
        private readonly nint _queue;
        private readonly nint _compute;
        private readonly nint _render;
        private readonly nint _target;
        private readonly nint _fence;
        public readonly nint Data;
        public readonly nint Label;
        public readonly nint Staging;
        public readonly nint Slot;
        private uint _token = 0x1000;
        private readonly nint _selSignal = MetalNative.Selector("encodeSignalEvent:value:");
        private readonly nint _selWait = MetalNative.Selector("encodeWaitForEvent:value:");
        private readonly nint _selRelease = MetalNative.Selector("release");
        private readonly nint _selEnd = MetalNative.Selector("endEncoding");
        private readonly nint _selWaitFence = MetalNative.Selector("waitForFence:");
        private readonly nint _selUpdateFence = MetalNative.Selector("updateFence:");

        public LabelRaceRig(nint device)
        {
            _device = device;
            _queue = MetalNative.Send(device, MetalNative.Selector("newCommandQueue"));
            _compute = SeparatorBenchPipeline(device,
                "kernel void bench(device uint* words [[buffer(0)]], constant uint& token [[buffer(1)]], " +
                "uint index [[thread_position_in_grid]]) { words[index] = token; }");
            _render = RacePipeline(device);
            var selNewBuffer = MetalNative.Selector("newBufferWithLength:options:");
            const nuint untrackedShared = 1 << 8;
            Data = MetalNative.SendNewBuffer(device, selNewBuffer, RaceWords * 4, untrackedShared);
            Label = MetalNative.SendNewBuffer(device, selNewBuffer, 4096, untrackedShared);
            Staging = MetalNative.SendNewBuffer(device, selNewBuffer, 4096, untrackedShared);
            Slot = MetalNative.SendNewBuffer(device, selNewBuffer, 4096, untrackedShared);
            _fence = MetalNative.Send(device, MetalNative.Selector("newFence"));
            var descriptor = MetalNative.SendTextureDescriptor(MetalNative.Class("MTLTextureDescriptor"),
                MetalNative.Selector("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"), 10, RaceSide, RaceSide, false);
            SharpEmu.Gpu.Metal.V2.MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setUsage:"), 4);
            SharpEmu.Gpu.Metal.V2.MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setStorageMode:"), 2);
            _target = MetalNative.Send(device, MetalNative.Selector("newTextureWithDescriptor:"), descriptor);
            Assert.NotEqual(0, _target);
        }

        private static uint* Words(nint buffer) => (uint*)MetalNative.Send(buffer, MetalNative.Selector("contents"));

        // One try: work storing a fresh token, [separator], optional blit store behind that separator and the store
        // separator, then the label blit; the CPU spins on the label and checks the work's words and the store's.
        public void Try(bool fragment, RaceSeparator separator, bool withStore, RaceSeparator storeSeparator, RaceResult result)
        {
            var token = ++_token;
            var data = Words(Data);
            var label = Words(Label);
            var staging = Words(Staging);
            var slot = Words(Slot);
            staging[0] = token;
            for (var index = 0; index < RaceStoreWords; index++) staging[16 + index] = token;
            Volatile.Write(ref label[0], 0);
            Thread.MemoryBarrier();
            var pool = MetalNative.objc_autoreleasePoolPush();
            var events = new List<nint>();
            try
            {
                var commandBuffer = MetalNative.Send(_queue, MetalNative.Selector("commandBuffer"));
                var tokenBytes = token;
                if (fragment)
                {
                    var pass = MetalNative.Send(MetalNative.Class("MTLRenderPassDescriptor"), MetalNative.Selector("renderPassDescriptor"));
                    var attachment = MetalNative.SendAtIndex(MetalNative.Send(pass, MetalNative.Selector("colorAttachments")),
                        MetalNative.Selector("objectAtIndexedSubscript:"), 0);
                    MetalNative.SendVoid(attachment, MetalNative.Selector("setTexture:"), _target);
                    SharpEmu.Gpu.Metal.V2.MetalV2Native.SendVoidValue(attachment, MetalNative.Selector("setLoadAction:"), 0);
                    SharpEmu.Gpu.Metal.V2.MetalV2Native.SendVoidValue(attachment, MetalNative.Selector("setStoreAction:"), 0);
                    var encoder = MetalNative.Send(commandBuffer, MetalNative.Selector("renderCommandEncoderWithDescriptor:"), pass);
                    SharpEmu.Gpu.Metal.V2.MetalV2Native.SendWaitForFence(encoder, MetalNative.Selector("waitForFence:beforeStages:"), _fence, 1);
                    MetalNative.SendVoid(encoder, MetalNative.Selector("setRenderPipelineState:"), _render);
                    MetalNative.SendSetBuffer(encoder, MetalNative.Selector("setFragmentBuffer:offset:atIndex:"), Data, 0, 0);
                    MetalNative.SendSetBytes(encoder, MetalNative.Selector("setFragmentBytes:length:atIndex:"), (nint)(&tokenBytes), 4, 1);
                    MetalNative.SendDrawPrimitives(encoder, MetalNative.Selector("drawPrimitives:vertexStart:vertexCount:"), 3, 0, 3);
                    SharpEmu.Gpu.Metal.V2.MetalV2Native.SendWaitForFence(encoder, MetalNative.Selector("updateFence:afterStages:"), _fence, 2);
                    MetalNative.SendVoid(encoder, _selEnd);
                }
                else
                {
                    var encoder = MetalNative.Send(commandBuffer, MetalNative.Selector("computeCommandEncoder"));
                    MetalNative.SendVoid(encoder, _selWaitFence, _fence);
                    MetalNative.SendVoid(encoder, MetalNative.Selector("setComputePipelineState:"), _compute);
                    MetalNative.SendSetBuffer(encoder, MetalNative.Selector("setBuffer:offset:atIndex:"), Data, 0, 0);
                    MetalNative.SendSetBytes(encoder, MetalNative.Selector("setBytes:length:atIndex:"), (nint)(&tokenBytes), 4, 1);
                    MetalNative.SendDispatch(encoder, MetalNative.Selector("dispatchThreadgroups:threadsPerThreadgroup:"),
                        new MtlSize { Width = RaceWords / 256, Height = 1, Depth = 1 }, new MtlSize { Width = 256, Height = 1, Depth = 1 });
                    MetalNative.SendVoid(encoder, _selUpdateFence, _fence);
                    MetalNative.SendVoid(encoder, _selEnd);
                }

                if (withStore)
                {
                    // The separator under test stands ahead of the store too, as the first barrier of a landing does.
                    Separate(commandBuffer, separator, events);
                    Blit(commandBuffer, Staging, 64, Slot, 0, RaceStoreWords * 4);
                    Separate(commandBuffer, storeSeparator, events);
                }
                else
                {
                    Separate(commandBuffer, separator, events);
                }

                Blit(commandBuffer, Staging, 0, Label, 0, 4);
                MetalNative.SendVoid(commandBuffer, MetalNative.Selector("commit"));
                var started = Stopwatch.GetTimestamp();
                var seen = false;
                while (Stopwatch.GetElapsedTime(started) < TimeSpan.FromSeconds(2))
                {
                    if (Volatile.Read(ref label[0]) == token)
                    {
                        seen = true;
                        break;
                    }
                }

                var stale = false;
                var storeStale = false;
                if (seen)
                {
                    Thread.MemoryBarrier();
                    for (var index = 0; index < RaceWords; index += 16)
                    {
                        if (Volatile.Read(ref data[index]) != token) stale = true;
                    }

                    if (withStore)
                    {
                        for (var index = 0; index < RaceStoreWords; index++)
                        {
                            if (Volatile.Read(ref slot[index]) != token) storeStale = true;
                        }
                    }

                    for (var index = 0; index < RaceWords; index += 16) Volatile.Write(ref data[index], ~token);
                }

                MetalNative.SendVoid(commandBuffer, MetalNative.Selector("waitUntilCompleted"));
                Assert.Equal(4u, (uint)MetalNative.SendUInteger(commandBuffer, MetalNative.Selector("status")));
                var late = false;
                if (seen)
                {
                    for (var index = 0; index < RaceWords; index += 16)
                    {
                        if (Volatile.Read(ref data[index]) != ~token) late = true;
                    }
                }

                result.Tries++;
                result.GpuMicroseconds += (MetalNative.SendDouble(commandBuffer, MetalNative.Selector("GPUEndTime")) -
                    MetalNative.SendDouble(commandBuffer, MetalNative.Selector("GPUStartTime"))) * 1e6;
                if (!seen) result.Timeouts++;
                if (stale) result.Stale++;
                if (late) result.Late++;
                if (storeStale) result.StoreStale++;
            }
            finally
            {
                foreach (var @event in events) MetalNative.SendVoid(@event, _selRelease);
                MetalNative.objc_autoreleasePoolPop(pool);
            }
        }

        private void Separate(nint commandBuffer, RaceSeparator separator, List<nint> events)
        {
            if (separator == RaceSeparator.Fence) return;
            var shared = separator != RaceSeparator.DeviceEvent;
            var @event = MetalNative.Send(_device, MetalNative.Selector(shared ? "newSharedEvent" : "newEvent"));
            events.Add(@event);
            switch (separator)
            {
                case RaceSeparator.SharedEvent:
                    // The production barrier, waiting on the shared event (SHARPEMU_METAL_V2_LABEL_BARRIER_DEVICE_WAIT=0).
                    SharpEmu.Gpu.Metal.V2.MetalRenderHost.EncodeCpuVisibleBarrier(commandBuffer, @event, 1, 0, 0, waitOnDevice: false);
                    return;
                case RaceSeparator.SharedSignalDeviceWait:
                    // The production barrier as shipped: shared signal, device-only wait.
                    var device = MetalNative.Send(_device, MetalNative.Selector("newEvent"));
                    events.Add(device);
                    SharpEmu.Gpu.Metal.V2.MetalRenderHost.EncodeCpuVisibleBarrier(commandBuffer, @event, 1, device, 1, waitOnDevice: true);
                    return;
                case RaceSeparator.SharedSignalOnly:
                    SharpEmu.Gpu.Metal.V2.MetalV2Native.SendEventValue(commandBuffer, _selSignal, @event, 1);
                    return;
                default:
                    SharpEmu.Gpu.Metal.V2.MetalV2Native.SendEventValue(commandBuffer, _selSignal, @event, 1);
                    SharpEmu.Gpu.Metal.V2.MetalV2Native.SendEventValue(commandBuffer, _selWait, @event, 1);
                    return;
            }
        }

        private void Blit(nint commandBuffer, nint source, nuint sourceOffset, nint destination, nuint destinationOffset, nuint bytes)
        {
            var blit = MetalNative.Send(commandBuffer, MetalNative.Selector("blitCommandEncoder"));
            MetalNative.SendVoid(blit, _selWaitFence, _fence);
            MetalNative.SendCopyBuffer(blit, MetalNative.Selector("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),
                source, sourceOffset, destination, destinationOffset, bytes);
            MetalNative.SendVoid(blit, _selUpdateFence, _fence);
            MetalNative.SendVoid(blit, _selEnd);
        }

        private static nint RacePipeline(nint device)
        {
            var options = MetalNative.Send(MetalNative.Send(MetalNative.Class("MTLCompileOptions"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
            MetalNative.ApplyMslCompileOptions(options);
            nint error = 0;
            var library = MetalNative.Send(device, MetalNative.Selector("newLibraryWithSource:options:error:"),
                MetalNative.NsString("""
                    #include <metal_stdlib>
                    using namespace metal;
                    vertex float4 race_vertex(uint id [[vertex_id]]) {
                        float2 p = float2(float((id << 1) & 2u), float(id & 2u));
                        return float4(p * 2.0 - 1.0, 0.0, 1.0);
                    }
                    fragment half4 race_fragment(float4 position [[position]], device uint* words [[buffer(0)]],
                        constant uint& token [[buffer(1)]]) {
                        uint x = uint(position.x), y = uint(position.y);
                        words[y * 1024u + x] = token;
                        return half4(0.0h);
                    }
                    """), options, ref error);
            Assert.True(library != 0, MetalNative.DescribeError(error));
            var descriptor = MetalNative.Send(MetalNative.Send(MetalNative.Class("MTLRenderPipelineDescriptor"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexFunction:"),
                MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString("race_vertex")));
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setFragmentFunction:"),
                MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString("race_fragment")));
            var color = MetalNative.SendAtIndex(MetalNative.Send(descriptor, MetalNative.Selector("colorAttachments")),
                MetalNative.Selector("objectAtIndexedSubscript:"), 0);
            SharpEmu.Gpu.Metal.V2.MetalV2Native.SendVoidValue(color, MetalNative.Selector("setPixelFormat:"), 10);
            nint pipelineError = 0;
            var pipeline = MetalNative.Send(device, MetalNative.Selector("newRenderPipelineStateWithDescriptor:error:"), descriptor, ref pipelineError);
            Assert.True(pipeline != 0, MetalNative.DescribeError(pipelineError));
            return pipeline;
        }

        public void Dispose()
        {
            foreach (var handle in new[] { Data, Label, Staging, Slot, _fence, _target, _compute, _render, _queue })
            {
                MetalNative.SendVoid(handle, _selRelease);
            }
        }
    }

    private static string Describe(RaceResult result) =>
        $"tries={result.Tries} stale={result.Stale} late={result.Late} store_stale={result.StoreStale} " +
        $"timeouts={result.Timeouts} gpu_us={result.GpuMicroseconds / Math.Max(1, result.Tries):F1}";

    // SHARPEMU_LABEL_RACE_TRIES=<n>: every separator with fragment and compute work, n tries each, interleaved, printed.
    [Fact]
    public void MeasureLabelRaceWhenRequested()
    {
        if (!int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_LABEL_RACE_TRIES"), out var tries) || !RequireDevice()) return;
        using var rig = new LabelRaceRig(Device.Value);
        var cases = new List<(string Name, bool Fragment, RaceSeparator Separator, bool Store, RaceSeparator StoreSeparator)>();
        foreach (var fragment in new[] { true, false })
        {
            foreach (var separator in Enum.GetValues<RaceSeparator>())
            {
                cases.Add(($"{(fragment ? "fragment" : "compute")}/{separator}", fragment, separator, false, RaceSeparator.Fence));
                cases.Add(($"{(fragment ? "fragment" : "compute")}/shared+store/{separator}", fragment, separator, true, separator));
            }
        }

        var results = cases.ToDictionary(item => item.Name, _ => new RaceResult());
        for (var round = 0; round < tries; round++)
        {
            foreach (var item in cases)
            {
                rig.Try(item.Fragment, item.Separator, item.Store, item.StoreSeparator, results[item.Name]);
            }
        }

        foreach (var item in cases)
        {
            output.WriteLine($"RACE {item.Name}: {Describe(results[item.Name])}");
        }
    }

    // Tries until enough labels overtook (untilOvertaken), or all of them.
    private static RaceResult RunRace(bool fragment, RaceSeparator separator, bool withStore, int tries, int untilOvertaken = int.MaxValue)
    {
        using var rig = new LabelRaceRig(Device.Value);
        var result = new RaceResult();
        for (var index = 0; index < tries && result.Stale + result.Late < untilOvertaken; index++)
        {
            rig.Try(fragment, separator, withStore, separator, result);
        }

        return result;
    }

    // The CPU-visible label barrier, both ways it can wait: a label copied behind it never reaches the CPU before a
    // fragment or compute store encoded ahead of it, nor before a command-processor store between the two.
    [Theory]
    [InlineData(true, RaceSeparator.SharedSignalDeviceWait, false)]
    [InlineData(false, RaceSeparator.SharedSignalDeviceWait, false)]
    [InlineData(true, RaceSeparator.SharedSignalDeviceWait, true)]
    [InlineData(false, RaceSeparator.SharedSignalDeviceWait, true)]
    [InlineData(true, RaceSeparator.SharedEvent, false)]
    [InlineData(false, RaceSeparator.SharedEvent, false)]
    public void TheCpuVisibleBarrierKeepsEveryEarlierStoreAheadOfTheLabel(bool fragment, RaceSeparator separator, bool withStore)
    {
        if (!RequireDevice()) return;
        var result = RunRace(fragment, separator, withStore, 300);
        output.WriteLine(Describe(result));
        Assert.Equal(300, result.Tries);
        Assert.Equal(0, result.Failures);
    }

    // The rig sees the hazard: with the shared signal taken away (a device-only event), or with the shared signal but
    // nothing waiting for it, the label overtakes the earlier stores. How often is up to the GPU's clock and to what else
    // the machine runs (most tries on an idle Mac, one in five thousand on a busy one), so it tries until it has seen it:
    // the order cannot appear unless the hazard is real, so once is proof.
    [Theory]
    [InlineData(true, RaceSeparator.DeviceEvent)]
    [InlineData(false, RaceSeparator.DeviceEvent)]
    [InlineData(true, RaceSeparator.SharedSignalOnly)]
    [InlineData(false, RaceSeparator.SharedSignalOnly)]
    public void WithoutTheSharedSignalAndAWaitOnItTheLabelOvertakesEarlierStores(bool fragment, RaceSeparator separator)
    {
        if (!RequireDevice()) return;
        var result = RunRace(fragment, separator, withStore: false, tries: 20000, untilOvertaken: 1);
        output.WriteLine(Describe(result));
        Assert.Equal(0, result.Timeouts);
        Assert.True(result.Stale + result.Late >= 1, Describe(result));
    }
}
