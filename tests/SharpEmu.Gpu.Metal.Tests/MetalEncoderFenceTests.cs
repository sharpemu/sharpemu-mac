// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// That the fence orders the host's encoders over a texture Metal does not track for them: one a shader reaches through an
/// argument buffer, resident through a residency set and named to no encoder that reads it, as the written textures of the
/// bindless heap are (MetalRenderHost.HeapOrderedByFence).
/// <para>Each shape is a slow encoder and a quick one behind it that must not overtake it. The host opens and ends both, with
/// its wait and its update; the draws and dispatches in them are this test's own, and the texture is all they share, so
/// nothing but the fence keeps the quick one back. Without the wait of the second or the update of the first, 16 to 20 of 20
/// rounds go wrong (Apple M5). The clear pass's own update shows in the count of updates only.</para>
/// </summary>
public sealed unsafe class MetalEncoderFenceTests(ITestOutputHelper output)
{
    private const uint Size = 64;
    private const nuint Rgba32Float = 125;
    private const nuint Rgba16Float = 115;
    // About 2.5 ms in one vertex. More is not better: the GPU gave up on the vertex stage after some 20 ms (GPU Hang Error)
    // when it had been idle, with 300,000 steps and with 400,000, which it did in 5 to 8 ms once it was warm.
    private const uint Slow = 40_000;
    private const uint Quick = 1;
    private const float Before = 0f;
    private const float After = 2f;
    // Stored by no shader here. A round whose command buffer failed leaves it; that is not an encoder overtaking another.
    private const float NoResult = -1f;

    // spin: a loop the compiler cannot drop, because its result decides what is stored in one case in 2^32.
    private const string Source = """
        #include <metal_stdlib>
        using namespace metal;
        struct Heap { texture2d<float> texture; };
        static float spin(uint seed, uint steps)
        {
            uint value = seed;
            for (uint step = 0; step < steps; step++) { value = value * 1664525u + seed; }
            return float(value == 7u);
        }
        kernel void read_cs(constant Heap& heap [[buffer(0)]], device float* seen [[buffer(1)]], constant uint& steps [[buffer(2)]],
            uint id [[thread_position_in_grid]])
        {
            float late = spin(id + 3, steps);
            seen[id] = heap.texture.read(uint2(uint(late), 0)).x + late;
        }
        kernel void write_cs(texture2d<float, access::write> texture [[texture(0)]], constant uint& steps [[buffer(2)]],
            constant float& value [[buffer(3)]], uint id [[thread_position_in_grid]])
        {
            texture.write(float4(value + spin(id + 3, steps)), uint2(id % 64, id / 64));
        }
        struct Out { float4 position [[position]]; };
        vertex Out cover_vs(uint id [[vertex_id]])
        {
            return { float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0.5f, 1) };
        }
        vertex Out write_vs(uint id [[vertex_id]], texture2d<float, access::write> texture [[texture(0)]],
            constant uint& steps [[buffer(2)]], constant float& value [[buffer(3)]])
        {
            texture.write(float4(value + spin(id + 3, steps)), uint2(0, 0));
            return { float4(-5, -5, 0, 1) };
        }
        fragment float4 read_ps(Out in [[stage_in]], constant Heap& heap [[buffer(0)]], device float* seen [[buffer(1)]],
            constant uint& steps [[buffer(2)]])
        {
            float late = spin(uint(in.position.x) + 3, steps);
            float value = heap.texture.read(uint2(uint(late), 0)).x + late;
            seen[uint(in.position.x)] = value;
            return float4(value);
        }
        """;

    public enum Shape
    {
        StoreThenReadInAPass,
        StoreInAPassThenRead,
        ReadThenStoreInAPass,
        ReadInAPassThenStore,
        ReadThenClear,
    }

    [Theory]
    [InlineData(Shape.StoreThenReadInAPass)]
    [InlineData(Shape.StoreInAPassThenRead)]
    [InlineData(Shape.ReadThenStoreInAPass)]
    [InlineData(Shape.ReadInAPassThenStore)]
    [InlineData(Shape.ReadThenClear)]
    public void AQuickEncoderDoesNotOvertakeASlowOneOverATextureNeitherNames(Shape shape)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("The order of encoders is tested on the device only behind the exclusive device gate.");
            return;
        }

        const int rounds = 20;
        using var scene = new Scene(MetalNative.MTLCreateSystemDefaultDevice());
        Assert.Equal(MetalRenderHost.EncoderOrderingMode.Fence, scene.Host.EncoderOrdering);
        var wrong = 0;
        for (var round = 0; round < rounds; round++)
        {
            scene.Clear(Before);
            scene.Submit();
            scene.ForgetSeen();
            _ = scene.Host.TakeEncoderBarriers();
            var expected = After;
            switch (shape)
            {
                case Shape.StoreThenReadInAPass:
                    scene.Store(Slow);
                    scene.ReadInAPass(Quick);
                    break;
                case Shape.StoreInAPassThenRead:
                    scene.StoreInAPass(Slow);
                    scene.Read(Quick);
                    break;
                case Shape.ReadThenStoreInAPass:
                    scene.Read(Slow);
                    scene.StoreInAPass(Quick);
                    expected = Before;
                    break;
                case Shape.ReadInAPassThenStore:
                    scene.ReadInAPass(Slow);
                    scene.Store(Quick);
                    expected = Before;
                    break;
                default:
                    scene.Read(Slow);
                    scene.Clear(After);
                    expected = Before;
                    break;
            }

            scene.Submit();
            // Each encoder left its update behind, the pass that only clears as well: what it writes is done so soon that a
            // missing update of its own shows in no picture.
            Assert.True(scene.Host.TakeEncoderBarriers() >= 2);
            var seen = scene.Seen();
            Assert.True(!seen.Contains(NoResult), $"{shape}: round {round} has no result, which says nothing about the fence");
            wrong += seen.Any(value => value != expected) ? 1 : 0;
        }

        Assert.Equal(0L, scene.Host.Completions.FailedSubmissions);
        Assert.True(wrong == 0, $"{shape}: the second encoder overtook the first in {wrong} of {rounds} rounds");
    }

    private sealed class Scene : IDisposable
    {
        private readonly MetalPassRig _rig;
        private readonly MetalPassRig.Target _target;
        private readonly PipelineHandle _opening;
        private readonly nint _library;
        private readonly nint _readKernel;
        private readonly nint _writeKernel;
        private readonly nint _readPass;
        private readonly nint _writePass;
        private readonly nint _texture;
        private readonly nint _heap;
        private readonly nint _seen;
        private readonly nint _residency;

        public Scene(nint device)
        {
            Assert.NotEqual(0, device);
            _rig = new MetalPassRig(device, 0x10_0000);
            _target = _rig.MakeTarget(MetalPassRig.GuestBase, GpuFormat.R16G16B16A16Sfloat, Size, Size);
            // Only opens the pass: the draws are this test's.
            _opening = _rig.Pipeline([GpuFormat.R16G16B16A16Sfloat], ["float4(1.0f)"]);
            nint error = 0;
            _library = MetalNative.Send(device, Selector("newLibraryWithSource:options:error:"), MetalNative.NsString(Source), 0, ref error);
            Assert.True(_library != 0, MetalNative.DescribeError(error));
            _readKernel = Kernel(device, "read_cs");
            _writeKernel = Kernel(device, "write_cs");
            _readPass = Pass(device, "cover_vs", "read_ps");
            _writePass = Pass(device, "write_vs", null);

            var description = MetalNative.SendTextureDescriptor(
                MetalNative.Class("MTLTextureDescriptor"), Selector("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"), Rgba32Float, Size, Size, false);
            // Private; sampled, stored to and drawn to.
            MetalNative.SendVoidNUInt(description, Selector("setStorageMode:"), 2);
            MetalNative.SendVoidNUInt(description, Selector("setUsage:"), 1 | 2 | 4);
            _texture = MetalNative.Send(device, Selector("newTextureWithDescriptor:"), description);
            _heap = MetalNative.SendNewBuffer(device, Selector("newBufferWithLength:options:"), 16, 0);
            _seen = MetalNative.SendNewBuffer(device, Selector("newBufferWithLength:options:"), Size * sizeof(float), 0);
            Assert.True(_texture != 0 && _heap != 0 && _seen != 0);
            *(ulong*)MetalNative.Send(_heap, Selector("contents")) = MetalNative.SendGpuResourceId(_texture, Selector("gpuResourceID"));

            var set = MetalNative.Send(MetalNative.Class("MTLResidencySetDescriptor"), Selector("new"));
            _residency = MetalNative.Send(device, Selector("newResidencySetWithDescriptor:error:"), set, ref error);
            MetalNative.SendVoid(set, Selector("release"));
            Assert.True(_residency != 0, MetalNative.DescribeError(error));
            MetalNative.SendVoid(_residency, Selector("addAllocation:"), _texture);
            MetalNative.SendVoid(_residency, Selector("commit"));
            Assert.True(_rig.Queue.TryAddResidencySet(_residency));
        }

        public MetalRenderHost Host => _rig.Host;

        /// <summary>A pass that only clears the texture.</summary>
        public void Clear(float value) =>
            ((IMetalImageCacheOwner)Host).ClearTextureColor(
                _texture, Rgba32Float, SubresourceRange.First, Size, Size,
                new GpuClearColor { Float32_0 = value, Float32_1 = value, Float32_2 = value, Float32_3 = value });

        public void Store(uint steps) => Dispatch(_writeKernel, steps, Size * Size, store: true);

        public void Read(uint steps) => Dispatch(_readKernel, steps, Size, store: false);

        public void StoreInAPass(uint steps) => Draw(_writePass, steps, store: true);

        public void ReadInAPass(uint steps) => Draw(_readPass, steps, store: false);

        public void Submit()
        {
            Host.EndRendering();
            Host.FlushCommandBuffer();
            var serial = Host.LastWorkSerial;
            // Also returns for a command buffer the GPU gave up on: the host counts it as done, so that nothing waits for ever.
            Assert.True(SpinWait.SpinUntil(() => Host.CompletedSerial >= serial, TimeSpan.FromSeconds(30)), "the GPU did not finish");
        }

        /// <summary>Drops the last round's result, which would otherwise stand in for one that is missing.</summary>
        public void ForgetSeen() => new Span<float>((void*)MetalNative.Send(_seen, Selector("contents")), (int)Size).Fill(NoResult);

        public float[] Seen() => new ReadOnlySpan<float>((void*)MetalNative.Send(_seen, Selector("contents")), (int)Size).ToArray();

        private void Dispatch(nint pipeline, uint steps, uint threads, bool store)
        {
            var encoder = Host.EnsureComputeEncoder();
            encoder.SetComputePipelineState(pipeline);
            Bind(encoder, MetalStage.Compute, steps, store);
            encoder.DispatchThreads(
                new MtlSize { Width = threads, Height = 1, Depth = 1 }, new MtlSize { Width = 8, Height = 1, Depth = 1 });
        }

        private void Draw(nint pipeline, uint steps, bool store) => _rig.Draw(_opening, [_target], draw: _ =>
        {
            var encoder = Host.RenderEncoderForTest;
            Assert.False(encoder.IsNull);
            encoder.SetRenderPipelineState(pipeline);
            Bind(encoder, store ? MetalStage.Vertex : MetalStage.Fragment, steps, store);
            encoder.Draw(3, 0, 3);
        });

        private void Bind(MetalEncoder encoder, MetalStage stage, uint steps, bool store)
        {
            if (store)
            {
                var value = After;
                encoder.SetTexture(stage, _texture, 0);
                encoder.SetBytes(stage, (nint)(&value), sizeof(float), 3);
            }
            else
            {
                encoder.SetBuffer(stage, _heap, 0, 0);
                encoder.SetBuffer(stage, _seen, 0, 1);
            }

            encoder.SetBytes(stage, (nint)(&steps), sizeof(uint), 2);
        }

        private nint Function(string name) =>
            MetalNative.Send(_library, Selector("newFunctionWithName:"), MetalNative.NsString(name));

        private nint Kernel(nint device, string name)
        {
            nint error = 0;
            var function = Function(name);
            var pipeline = MetalNative.Send(device, Selector("newComputePipelineStateWithFunction:error:"), function, ref error);
            MetalNative.SendVoid(function, Selector("release"));
            Assert.True(pipeline != 0, MetalNative.DescribeError(error));
            return pipeline;
        }

        private nint Pass(nint device, string vertex, string? fragment)
        {
            nint error = 0;
            var descriptor = MetalNative.Send(MetalNative.Class("MTLRenderPipelineDescriptor"), Selector("new"));
            var functions = (Vertex: Function(vertex), Fragment: fragment is null ? 0 : Function(fragment));
            MetalNative.SendVoid(descriptor, Selector("setVertexFunction:"), functions.Vertex);
            MetalNative.SendVoid(descriptor, Selector("setFragmentFunction:"), functions.Fragment);
            var color = MetalNative.SendAtIndex(MetalNative.Send(descriptor, Selector("colorAttachments")), Selector("objectAtIndexedSubscript:"), 0);
            MetalNative.SendVoidNUInt(color, Selector("setPixelFormat:"), Rgba16Float);
            var pipeline = MetalNative.Send(device, Selector("newRenderPipelineStateWithDescriptor:error:"), descriptor, ref error);
            Release(functions.Vertex, functions.Fragment, descriptor);
            Assert.True(pipeline != 0, MetalNative.DescribeError(error));
            return pipeline;
        }

        private static nint Selector(string name) => MetalNative.Selector(name);

        private static void Release(params ReadOnlySpan<nint> handles)
        {
            foreach (var handle in handles)
            {
                if (handle != 0)
                {
                    MetalNative.SendVoid(handle, Selector("release"));
                }
            }
        }

        public void Dispose()
        {
            _rig.Dispose();
            Release(_residency, _seen, _heap, _texture, _writePass, _readPass, _writeKernel, _readKernel, _library);
        }
    }
}
