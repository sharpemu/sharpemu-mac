// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// What the classic Metal API does unasked and the Metal 4 queue here has to do itself: order between and inside
/// encoders, residency and lifetime of what a command buffer names, and a completion that means everything is over.
/// </summary>
public sealed unsafe class Metal4RecorderTests(ITestOutputHelper output)
{
    private const string Kernels = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void add(device uint* out [[buffer(0)]], constant uint& amount [[buffer(1)]], uint i [[thread_position_in_grid]])
        {
            out[i] += amount;
        }
        kernel void chain(device uint* out [[buffer(0)]], device const uint* from [[buffer(2)]], constant uint& amount [[buffer(1)]], uint i [[thread_position_in_grid]])
        {
            out[i] = from[i] * 3u + amount;
        }
        struct In { float2 position [[attribute(0)]]; float4 color [[attribute(1)]]; };
        struct Out { float4 position [[position]]; float4 color; };
        vertex Out corner(In in [[stage_in]], constant float& scale [[buffer(0)]]) { return { float4(in.position * scale, 0, 1), in.color }; }
        fragment float4 shade(Out in [[stage_in]], constant float4& tint [[buffer(0)]], texture2d<float> added [[texture(0)]], sampler taken [[sampler(0)]])
        {
            return in.color * tint + added.sample(taken, float2(0.5));
        }
        """;

    private const uint Values = 4096;

    [Fact]
    public void ASerialEncoderRunsItsDispatchesInTurn()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var buffer = rig.Buffer(Values * 4, untracked: true);
        var pipeline = rig.Pipeline("add");
        var commands = rig.Queue.NewCommandBuffer();
        var encoder = commands.ComputeEncoder();
        encoder.SetComputePipelineState(pipeline);
        encoder.SetBuffer(MetalStage.Compute, buffer, 0, 0);
        for (var turn = 1u; turn <= 200; turn++)
        {
            encoder.SetBytes(MetalStage.Compute, (nint)(&turn), 4, 1);
            encoder.DispatchThreads(Threads(Values), Threads(64));
        }

        encoder.EndEncoding();
        commands.Commit();
        commands.WaitUntilCompleted();
        Assert.Equal(MetalCommandBuffer.StatusCompleted, commands.Status());
        Assert.All(Contents(buffer), value => Assert.Equal(200u * 201 / 2, value));
        Assert.True(commands.GpuEndTime() > commands.GpuStartTime());
    }

    [Fact]
    public void AnEncoderStartsAfterEveryEncoderBeforeIt()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        // Each encoder reads what the last wrote, through untracked buffers, across command buffers too.
        var ring = new[] { rig.Buffer(Values * 4, untracked: true), rig.Buffer(Values * 4, untracked: true) };
        var pipeline = rig.Pipeline("chain");
        var expected = 0u;
        var last = default(MetalCommandBuffer);
        var step = 0u;
        for (var submission = 0; submission < 20; submission++)
        {
            last = rig.Queue.NewCommandBuffer();
            for (var index = 0; index < 10; index++, step++)
            {
                var encoder = last.ComputeEncoderWithDispatchType(1);
                encoder.SetComputePipelineState(pipeline);
                encoder.SetBuffer(MetalStage.Compute, ring[step & 1], 0, 2);
                encoder.SetBuffer(MetalStage.Compute, ring[(step + 1) & 1], 0, 0);
                var amount = step;
                encoder.SetBytes(MetalStage.Compute, (nint)(&amount), 4, 1);
                encoder.DispatchThreads(Threads(Values), Threads(64));
                encoder.EndEncoding();
                expected = expected * 3 + step;
            }

            last.Commit();
        }

        last.WaitUntilCompleted();
        Assert.All(Contents(ring[step & 1]), value => Assert.Equal(expected, value));
    }

    [Fact]
    public void CopiesOfOneEncoderRunInTurn()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var buffers = Enumerable.Range(0, 3).Select(_ => rig.Buffer(1 << 20, untracked: true)).ToArray();
        var commands = rig.Queue.NewCommandBuffer();
        var blit = commands.BlitEncoder();
        for (var round = 0; round < 50; round++)
        {
            blit.FillBuffer(buffers[0], new NsRange { Location = 0, Length = 1 << 20 }, (byte)round);
            blit.CopyBuffer(buffers[0], 0, buffers[1], 0, 1 << 20);
            blit.CopyBuffer(buffers[1], 0, buffers[2], 0, 1 << 20);
        }

        blit.EndEncoding();
        commands.Commit();
        commands.WaitUntilCompleted();
        Assert.Equal(-1, new ReadOnlySpan<byte>(Pointer(buffers[2]), 1 << 20).IndexOfAnyExcept((byte)49));
    }

    [Fact]
    public void EventsInTheMiddleAndAtTheEndOfACommandBufferAreInItsOrder()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var gate = rig.SharedEvent();
        var done = rig.SharedEvent();
        var buffer = rig.Buffer(Values * 4);
        var commands = rig.Queue.NewCommandBuffer();
        rig.Add(commands, buffer, 1);
        commands.SignalEvent(done, 1);
        commands.WaitForEvent(gate, 1);
        rig.Add(commands, buffer, 2);
        commands.SignalEvent(done, 2);
        commands.Commit();

        Assert.True(SpinWait.SpinUntil(() => Signaled(done) == 1, 5000));
        Assert.All(Contents(buffer), value => Assert.Equal(1u, value));
        Assert.True(commands.Status() < MetalCommandBuffer.StatusCompleted);

        MetalV2Native.SendVoidValue64(gate, MetalNative.Selector("setSignaledValue:"), 1);
        commands.WaitUntilCompleted();
        Assert.Equal(2UL, Signaled(done));
        Assert.All(Contents(buffer), value => Assert.Equal(3u, value));
    }

    [Fact]
    public void ACommandBufferIsCompleteOnlyOnceItsLastSignalIsVisible()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var done = rig.SharedEvent();
        for (var serial = 1ul; serial <= 300; serial++)
        {
            var commands = rig.Queue.NewCommandBuffer();
            commands.SignalEvent(done, serial);
            commands.Commit();
            commands.WaitUntilCompleted();
            Assert.Equal(serial, Signaled(done));
        }
    }

    [Fact]
    public void WhatACommandBufferNamesOutlivesTheHostsReferenceAndNoMore()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var resources = rig.Queue.Modern!.Resources;
        var gate = rig.SharedEvent();
        var result = rig.Buffer(Values * 4);
        var commands = rig.Queue.NewCommandBuffer();
        commands.WaitForEvent(gate, 1);
        var source = MetalNative.SendNewBuffer(rig.Device, MetalNative.Selector("newBufferWithLength:options:"), Values * 4, 0);
        new Span<uint>(Pointer(source), (int)Values).Fill(77);
        var blit = commands.BlitEncoder();
        blit.CopyBuffer(source, 0, result, 0, Values * 4);
        blit.EndEncoding();
        commands.Commit();

        MetalNative.SendVoid(source, MetalNative.Selector("release"));
        MetalV2Native.SendVoidValue64(gate, MetalNative.Selector("setSignaledValue:"), 1);
        commands.WaitUntilCompleted();
        Assert.All(Contents(result), value => Assert.Equal(77u, value));

        // The host dropped the source, so it goes with the work; what the host still has stays for the next command buffer.
        Assert.True(SpinWait.SpinUntil(() => resources.Count == 2, 5000), $"{resources.Count} objects are still held.");
    }

    [Fact]
    public void ObjectsNoCommandBufferNamesAnyMoreAreLetGoOf()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var resources = rig.Queue.Modern!.Resources;
        var old = rig.Buffer(4096);
        var large = rig.Buffer(Metal4Resources.LargeAllocation);
        var copied = rig.Buffer(Metal4Resources.LargeAllocation);
        var used = rig.Buffer(Values * 4);
        var first = rig.Queue.NewCommandBuffer();
        rig.Add(first, old, 1, 1024);
        rig.Add(first, large, 1);
        var blit = first.BlitEncoder();
        blit.CopyBuffer(copied, 0, large, 4096, 4096);
        blit.FillBuffer(copied, new NsRange { Location = 0, Length = 4096 }, 1);
        blit.EndEncoding();
        first.Commit();
        first.WaitUntilCompleted();
        // The pipeline and the small buffer: a large allocation costs too much to keep wired on the chance of another use.
        Assert.Equal(2, resources.Count);

        for (var index = 0; index < 200; index++)
        {
            var next = rig.Queue.NewCommandBuffer();
            rig.Add(next, used, 1);
            next.Commit();
            next.WaitUntilCompleted();
        }

        Assert.Equal(2, resources.Count);
        Assert.All(Contents(used), value => Assert.Equal(200u, value));
    }

    // The queue lets go of what it kept in passing once it has something else to do. A device that has run out cannot wait
    // for that, and an idle queue has nothing else to do.
    [Fact]
    public void WhatTheHostLetGoOfIsFreedWhenAskedFor()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var queue = rig.Queue.Modern!;
        var kept = rig.Buffer(Values * 4);
        var dropped = new nint[300];
        var commands = rig.Queue.NewCommandBuffer();
        rig.Add(commands, kept, 1);
        var blit = commands.BlitEncoder();
        for (var index = 0; index < dropped.Length; index++)
        {
            dropped[index] = MetalNative.SendNewBuffer(
                rig.Device, MetalNative.Selector("newBufferWithLength:options:"), 4096, 0);
            blit.FillBuffer(dropped[index], new NsRange { Location = 0, Length = 16 }, 1);
        }

        blit.EndEncoding();
        commands.Commit();
        commands.WaitUntilCompleted();
        foreach (var buffer in dropped)
        {
            MetalNative.SendVoid(buffer, MetalNative.Selector("release"));
        }

        Assert.True(queue.Resources.Count > 200, $"{queue.Resources.Count} objects");
        rig.Queue.ReleaseUnused();

        // The buffer and the pipeline are the host's still.
        Assert.Equal(2, queue.Resources.Count);
        Assert.Equal(0, queue.Commands.Kept);
        var next = rig.Queue.NewCommandBuffer();
        rig.Add(next, kept, 1);
        next.Commit();
        next.WaitUntilCompleted();
        Assert.All(Contents(kept), value => Assert.Equal(2u, value));
    }

    // Metal does not keep a set it was given: letting go of it while the queue has it left the queue with a dead one.
    [Fact]
    public void AQueueKeepsTheSetsItWasGiven()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var references = MetalNative.Selector("retainCount");
        var set = rig.Own(MetalResidencySets.Create(rig.Device, "test"));
        var before = MetalV2Native.SendValue(set, references);
        var queue = MetalQueue.Create(rig.Device, metal4: true);
        Assert.True(queue.TryAddResidencySet(set));
        // The classic queue beside it is given the set as well.
        _ = queue.Modern!.ClassicQueue();
        Assert.True(MetalV2Native.SendValue(set, references) > before, "The queue does not hold the set.");
        queue.Release();
        Assert.True(SpinWait.SpinUntil(() => MetalV2Native.SendValue(set, references) == before, 5000), "The queue still holds the set.");
    }

    // A recording's tables serve one command buffer after another. What an earlier one bound is gone by then, so a program
    // that looks at a slot nobody bound finds nothing, as with the classic API.
    [Fact]
    public void ASlotNobodyBoundIsEmpty()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        if (Environment.GetEnvironmentVariable("MTL_DEBUG_LAYER") == "1")
        {
            output.WriteLine("The validation layer ends the process over an empty slot.");
            return;
        }

        var result = rig.Buffer(16);
        var pipeline = rig.Pipeline("slots", """
            #include <metal_stdlib>
            using namespace metal;
            kernel void slots(device uint* bound [[buffer(0)]], device ulong* seen [[buffer(1)]], texture2d<float> image [[texture(3)]])
            {
                seen[0] = reinterpret_cast<ulong>(bound);
                seen[1] = is_null_texture(image) ? 0 : 1;
            }
            """);
        foreach (var binds in new[] { true, false })
        {
            var commands = rig.Queue.NewCommandBuffer();
            var encoder = commands.ComputeEncoder();
            encoder.SetComputePipelineState(pipeline);
            if (binds)
            {
                encoder.SetBuffer(MetalStage.Compute, result, 0, 0);
                encoder.SetTexture(MetalStage.Compute, rig.Texture(4, 4, 1), 3);
            }

            encoder.SetBuffer(MetalStage.Compute, result, 0, 1);
            encoder.DispatchThreads(Threads(1), Threads(1));
            encoder.EndEncoding();
            commands.Commit();
            commands.WaitUntilCompleted();
            var seen = (ulong*)Pointer(result);
            Assert.Equal(binds, seen[0] != 0);
            Assert.Equal(binds ? 1ul : 0ul, seen[1]);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ASetNamedForTheCommandBufferCoversAllOfIt(bool ahead)
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        // Reached through an address alone, so nothing but the set makes it resident.
        var hidden = rig.Buffer(Values * 4);
        var done = rig.SharedEvent();
        var set = rig.Own(MetalResidencySets.Create(rig.Device, "test"));
        var address = MetalNative.SendGpuAddress(hidden, MetalNative.Selector("gpuAddress"));
        var pipeline = rig.Pipeline("indirect", """
            #include <metal_stdlib>
            using namespace metal;
            struct Pointer { device uint* to; };
            kernel void indirect(constant Pointer& p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p.to[i] += 1u; }
            """);
        var commands = rig.Queue.NewCommandBuffer();
        if (ahead)
        {
            commands.UseResidencySet(set);
        }

        for (var part = 1ul; part <= 3; part++)
        {
            // One of them in the classic API, whose command buffer has to be told of the set by itself.
            var encoder = part == 2
                ? new MetalCommandBuffer(commands.ClassicHandle).ComputeEncoder()
                : commands.ComputeEncoder();
            encoder.SetComputePipelineState(pipeline);
            encoder.SetBytes(MetalStage.Compute, (nint)(&address), 8, 0);
            encoder.DispatchThreads(Threads(Values), Threads(64));
            encoder.EndEncoding();
            commands.SignalEvent(done, part);
        }

        MetalNative.SendVoid(set, MetalNative.Selector("addAllocation:"), hidden);
        MetalNative.SendVoid(set, MetalNative.Selector("commit"));
        if (!ahead)
        {
            commands.UseResidencySet(set);
        }

        commands.Commit();
        commands.WaitUntilCompleted();
        Assert.All(Contents(hidden), value => Assert.Equal(3u, value));
    }

    [Fact]
    public void AClassicPartRunsInTheCommandBuffersOrder()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var buffer = rig.Buffer(Values * 4, untracked: true);
        var pipeline = rig.Pipeline("chain");
        var expected = 0u;
        for (var submission = 0; submission < 10; submission++)
        {
            var commands = rig.Queue.NewCommandBuffer();
            for (var step = 0u; step < 6; step++)
            {
                // Twice in Metal 4, once in the classic API, and again.
                var encoder = step % 3 == 2
                    ? new MetalCommandBuffer(commands.ClassicHandle).ComputeEncoder()
                    : commands.ComputeEncoder();
                encoder.SetComputePipelineState(pipeline);
                encoder.SetBuffer(MetalStage.Compute, buffer, 0, 0);
                encoder.SetBuffer(MetalStage.Compute, buffer, 0, 2);
                encoder.SetBytes(MetalStage.Compute, (nint)(&step), 4, 1);
                encoder.DispatchThreads(Threads(Values), Threads(64));
                encoder.EndEncoding();
                expected = expected * 3 + step;
            }

            commands.Commit();
            if (submission % 3 == 0)
            {
                commands.WaitUntilCompleted();
                Assert.Equal(MetalCommandBuffer.StatusCompleted, commands.Status());
            }
        }

        var end = rig.Queue.NewCommandBuffer();
        end.Commit();
        end.WaitUntilCompleted();
        Assert.All(Contents(buffer), value => Assert.Equal(expected, value));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ARenderPassBindsVerticesConstantsTexturesAndSamplers(bool classicDescriptor)
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var target = rig.Texture(16, 16, usage: 4 | 1);
        var added = rig.Texture(1, 1, usage: 1);
        ReadOnlySpan<float> texel = [0.25f, 0, 0, 0];
        fixed (float* bytes = texel)
        {
            MetalNative.SendReplaceRegion(
                added, MetalNative.Selector("replaceRegion:mipmapLevel:withBytes:bytesPerRow:"),
                new MtlRegion { Width = 1, Height = 1, Depth = 1 }, 0, (nint)bytes, 16);
        }

        var vertices = rig.Buffer(4096);
        ReadOnlySpan<float> corners = [-1, -1, 0, 1, 0, 1, 3, -1, 0, 1, 0, 1, -1, 3, 0, 1, 0, 1];
        corners.CopyTo(new Span<float>(Pointer(vertices) + 24, corners.Length));
        var indices = rig.Buffer(64);
        ReadOnlySpan<ushort> order = [9, 9, 0, 1, 2];
        order.CopyTo(new Span<ushort>(Pointer(indices), order.Length));

        var pass = classicDescriptor
            ? MetalNative.Send(MetalNative.Send(MetalNative.Class("MTLRenderPassDescriptor"), MetalNative.Selector("alloc")), MetalNative.Selector("init"))
            : rig.Queue.NewRenderPass();
        var color = MetalNative.SendAtIndex(
            MetalNative.Send(pass, MetalNative.Selector("colorAttachments")), MetalNative.Selector("objectAtIndexedSubscript:"), 0);
        MetalNative.SendVoid(color, MetalNative.Selector("setTexture:"), target);
        MetalV2Native.SendVoidValue(color, MetalNative.Selector("setLoadAction:"), Mtl.LoadActionClear);
        MetalV2Native.SendVoidValue(color, MetalNative.Selector("setStoreAction:"), Mtl.StoreActionStore);

        var commands = rig.Queue.NewCommandBuffer();
        var encoder = commands.RenderEncoder(pass);
        MetalNative.SendVoid(pass, MetalNative.Selector("release"));
        encoder.SetRenderPipelineState(rig.RenderPipeline());
        encoder.SetBuffer(MetalStage.Vertex, vertices, 24, 20);
        var scale = 1f;
        encoder.SetBytes(MetalStage.Vertex, (nint)(&scale), 4, 0);
        var tint = stackalloc float[4] { 1, 0.5f, 1, 1 };
        encoder.SetBytes(MetalStage.Fragment, (nint)tint, 16, 0);
        encoder.SetTexture(MetalStage.Fragment, added, 0);
        encoder.SetSamplerState(MetalStage.Fragment, rig.Sampler(), 0);
        encoder.DrawIndexed(Mtl.PrimitiveTriangle, 3, Mtl.IndexTypeUInt16, indices, 4, 1, 0, 0);
        encoder.EndEncoding();
        var read = rig.Buffer(16 * 16 * 16);
        var blit = commands.BlitEncoder();
        blit.CopyTextureToBuffer(target, 0, 0, default, new MtlSize { Width = 16, Height = 16, Depth = 1 }, read, 0, 256, 4096);
        blit.EndEncoding();
        commands.Commit();
        commands.WaitUntilCompleted();

        for (var texelIndex = 0; texelIndex < 256; texelIndex++)
        {
            Assert.Equal([0.25f, 0.5f, 0f, 1f], new ReadOnlySpan<float>(Pointer(read) + texelIndex * 16, 4).ToArray());
        }
    }

    [Fact]
    public void ADroppedCommandBufferLeavesTheQueueWorking()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var buffer = rig.Buffer(Values * 4);
        for (var index = 0; index < 10; index++)
        {
            Drop(rig, buffer);
        }

        GC.Collect();
        GC.WaitForPendingFinalizers();
        var commands = rig.Queue.NewCommandBuffer();
        rig.Add(commands, buffer, 5);
        commands.Commit();
        commands.WaitUntilCompleted();
        Assert.All(Contents(buffer), value => Assert.Equal(5u, value));
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static void Drop(Rig rig, nint buffer)
    {
        var commands = rig.Queue.NewCommandBuffer();
        rig.Add(commands, buffer, 100);
        // Its encoder is still open.
        commands.BlitEncoder().FillBuffer(buffer, new NsRange { Location = 0, Length = 16 }, 0xFF);
    }

    // Each event in the middle starts a native command buffer with command memory of its own. A frame full of them takes the
    // same memory again and again; asking the kernel for it each time cost Superliminal 3 ms a frame.
    [Fact]
    public void CommandBuffersFullOfEventsKeepTheirCommandMemory()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var done = rig.SharedEvent();
        var buffer = rig.Buffer(Values * 4);
        const int Parts = 96;
        const int Rounds = 12;
        for (var round = 0; round < Rounds; round++)
        {
            var commands = rig.Queue.NewCommandBuffer();
            for (var part = 1; part <= Parts; part++)
            {
                rig.Add(commands, buffer, 1);
                commands.SignalEvent(done, (ulong)(round * Parts + part));
            }

            commands.Commit();
            commands.WaitUntilCompleted();
        }

        // Each part's memory is back before the command buffer is complete.
        Assert.Equal((Parts, Parts), rig.Queue.Modern!.Commands);
        Assert.All(Contents(buffer), value => Assert.Equal((uint)(Rounds * Parts), value));
    }

    // A frame's command buffers differ in how many events they hold. Each must not come to keep what the largest needs.
    [Fact]
    public void CommandMemoryIsSharedByLargeAndSmallCommandBuffers()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var done = rig.SharedEvent();
        var buffer = rig.Buffer(Values * 4);
        var signaled = 0ul;
        var frame = new MetalCommandBuffer[6];
        for (var round = 0; round < 24; round++)
        {
            for (var index = 0; index < frame.Length; index++)
            {
                frame[index] = rig.Queue.NewCommandBuffer();
                for (var part = 0; part < (index == round % frame.Length ? 40 : 1); part++)
                {
                    rig.Add(frame[index], buffer, 1, 64);
                    frame[index].SignalEvent(done, ++signaled);
                }
            }

            foreach (var commands in frame)
            {
                commands.Commit();
            }

            foreach (var commands in frame)
            {
                commands.WaitUntilCompleted();
            }
        }

        Assert.Equal(40 + frame.Length - 1, rig.Queue.Modern!.Commands.Made);
    }

    [Fact]
    public void CommandMemoryOfABusierSceneIsGivenBack()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var gate = rig.SharedEvent();
        var buffer = rig.Buffer(Values * 4);
        var burst = new MetalCommandBuffer[12];
        for (var index = 0; index < burst.Length; index++)
        {
            burst[index] = rig.Queue.NewCommandBuffer();
            burst[index].WaitForEvent(gate, 1);
            rig.Add(burst[index], buffer, 1);
            burst[index].Commit();
        }

        Assert.Equal(burst.Length, rig.Queue.Modern!.Commands.Kept);
        MetalV2Native.SendVoidValue64(gate, MetalNative.Selector("setSignaledValue:"), 1);
        foreach (var commands in burst)
        {
            commands.WaitUntilCompleted();
        }

        for (var index = 0; index < Metal4Queue.IdleUses + 100; index++)
        {
            var commands = rig.Queue.NewCommandBuffer();
            rig.Add(commands, buffer, 1, 64);
            commands.Commit();
            commands.WaitUntilCompleted();
        }

        Assert.Equal(1, rig.Queue.Modern!.Commands.Kept);
    }

    [Fact]
    public void ManyObjectsAndConstantsFitOneCommandBuffer()
    {
        using var rig = Rig.TryCreate(output);
        if (rig is null) return;

        var buffers = Enumerable.Range(0, 3000).Select(_ => rig.Buffer(16)).ToArray();
        var pipeline = rig.Pipeline("add");
        var commands = rig.Queue.NewCommandBuffer();
        var encoder = commands.ComputeEncoderWithDispatchType(1);
        encoder.SetComputePipelineState(pipeline);
        for (var turn = 0; turn < 8; turn++)
        {
            for (var index = 0; index < buffers.Length; index++)
            {
                var amount = (uint)index;
                encoder.SetBuffer(MetalStage.Compute, buffers[index], 0, 0);
                encoder.SetBytes(MetalStage.Compute, (nint)(&amount), 4, 1);
                encoder.DispatchThreads(Threads(1), Threads(1));
            }

            encoder.MemoryBarrier(Mtl.BarrierScopeBuffers);
        }

        encoder.EndEncoding();
        commands.Commit();
        commands.WaitUntilCompleted();
        for (var index = 0; index < buffers.Length; index++)
        {
            Assert.Equal((uint)index * 8, *(uint*)Pointer(buffers[index]));
        }
    }

    private static MtlSize Threads(nuint count) => new() { Width = count, Height = 1, Depth = 1 };

    private static byte* Pointer(nint buffer) => (byte*)MetalNative.Send(buffer, MetalNative.Selector("contents"));

    private static uint[] Contents(nint buffer) => new ReadOnlySpan<uint>(Pointer(buffer), (int)Values).ToArray();

    private static ulong Signaled(nint @event) => MetalV2Native.SendValue64(@event, MetalNative.Selector("signaledValue"));

    private sealed class Rig : IDisposable
    {
        private readonly List<nint> _owned = [];
        private readonly nint _pool = MetalNative.objc_autoreleasePoolPush();
        private readonly Dictionary<string, nint> _pipelines = [];

        private Rig(nint device)
        {
            Device = device;
            Queue = MetalQueue.Create(device, metal4: true);
        }

        public nint Device { get; }

        public MetalQueue Queue { get; }

        public static Rig? TryCreate(ITestOutputHelper output)
        {
            if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
            {
                output.WriteLine("The Metal 4 recorder runs on the device only behind the exclusive device gate.");
                return null;
            }

            var device = MetalNative.MTLCreateSystemDefaultDevice();
            Assert.NotEqual(0, device);
            if (!Metal4Native.IsSupportedBy(device))
            {
                output.WriteLine("This macOS has no Metal 4.");
                return null;
            }

            var rig = new Rig(device);
            Assert.True(rig.Queue.IsMetal4);
            return rig;
        }

        public nint Own(nint handle)
        {
            Assert.NotEqual(0, handle);
            _owned.Add(handle);
            return handle;
        }

        public nint Buffer(nuint length, bool untracked = false) => Own(MetalNative.SendNewBuffer(
            Device, MetalNative.Selector("newBufferWithLength:options:"), length, untracked ? Mtl.ResourceHazardTrackingModeUntracked : 0));

        public nint SharedEvent() => Own(MetalNative.Send(Device, MetalNative.Selector("newSharedEvent")));

        public nint Texture(nuint width, nuint height, nuint usage)
        {
            var descriptor = MetalNative.SendTextureDescriptor(
                MetalNative.Class("MTLTextureDescriptor"),
                MetalNative.Selector("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"), 125, width, height, false);
            MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setUsage:"), usage);
            MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setStorageMode:"), Mtl.StorageModeShared);
            return Own(MetalNative.Send(Device, MetalNative.Selector("newTextureWithDescriptor:"), descriptor));
        }

        public nint Sampler()
        {
            var descriptor = MetalNative.Send(MetalNative.Class("MTLSamplerDescriptor"), MetalNative.Selector("new"));
            MetalNative.SendVoidBool(descriptor, MetalNative.Selector("setSupportArgumentBuffers:"), true);
            var sampler = MetalNative.Send(Device, MetalNative.Selector("newSamplerStateWithDescriptor:"), descriptor);
            MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
            return Own(sampler);
        }

        private nint Function(string name, string source)
        {
            nint error = 0;
            var library = MetalNative.Send(
                Device, MetalNative.Selector("newLibraryWithSource:options:error:"), MetalNative.NsString(source), 0, ref error);
            Assert.True(library != 0, MetalNative.DescribeError(error));
            Own(library);
            return Own(MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString(name)));
        }

        public nint Pipeline(string name, string source = Kernels)
        {
            if (!_pipelines.TryGetValue(name, out var pipeline))
            {
                nint error = 0;
                pipeline = Own(MetalNative.Send(
                    Device, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), Function(name, source), ref error));
                _pipelines.Add(name, pipeline);
            }

            return pipeline;
        }

        public nint RenderPipeline()
        {
            var descriptor = MetalNative.Send(MetalNative.Class("MTLRenderPipelineDescriptor"), MetalNative.Selector("new"));
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexFunction:"), Function("corner", Kernels));
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setFragmentFunction:"), Function("shade", Kernels));
            var color = MetalNative.SendAtIndex(
                MetalNative.Send(descriptor, MetalNative.Selector("colorAttachments")), MetalNative.Selector("objectAtIndexedSubscript:"), 0);
            MetalV2Native.SendVoidValue(color, MetalNative.Selector("setPixelFormat:"), 125);
            var layout = MetalNative.Send(MetalNative.Class("MTLVertexDescriptor"), MetalNative.Selector("vertexDescriptor"));
            var attributes = MetalNative.Send(layout, MetalNative.Selector("attributes"));
            // MTLVertexFormatFloat2 and Float4, from buffer 20.
            foreach (var (index, format, offset) in new (nuint, nuint, nuint)[] { (0, 29, 0), (1, 31, 8) })
            {
                var attribute = MetalNative.SendAtIndex(attributes, MetalNative.Selector("objectAtIndexedSubscript:"), index);
                MetalV2Native.SendVoidValue(attribute, MetalNative.Selector("setFormat:"), format);
                MetalV2Native.SendVoidValue(attribute, MetalNative.Selector("setOffset:"), offset);
                MetalV2Native.SendVoidValue(attribute, MetalNative.Selector("setBufferIndex:"), 20);
            }

            var vertices = MetalNative.SendAtIndex(
                MetalNative.Send(layout, MetalNative.Selector("layouts")), MetalNative.Selector("objectAtIndexedSubscript:"), 20);
            MetalV2Native.SendVoidValue(vertices, MetalNative.Selector("setStride:"), 24);
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexDescriptor:"), layout);
            nint error = 0;
            var pipeline = MetalNative.Send(
                Device, MetalNative.Selector("newRenderPipelineStateWithDescriptor:error:"), descriptor, ref error);
            Assert.True(pipeline != 0, MetalNative.DescribeError(error));
            MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
            return Own(pipeline);
        }

        public void Add(MetalCommandBuffer commands, nint buffer, uint amount, uint values = Values)
        {
            var encoder = commands.ComputeEncoder();
            encoder.SetComputePipelineState(Pipeline("add"));
            encoder.SetBuffer(MetalStage.Compute, buffer, 0, 0);
            encoder.SetBytes(MetalStage.Compute, (nint)(&amount), 4, 1);
            encoder.DispatchThreads(Threads(values), Threads(64));
            encoder.EndEncoding();
        }

        public void Dispose()
        {
            Queue.Release();
            foreach (var handle in _owned)
            {
                MetalNative.SendVoid(handle, MetalNative.Selector("release"));
            }

            MetalNative.objc_autoreleasePoolPop(_pool);
        }
    }
}
