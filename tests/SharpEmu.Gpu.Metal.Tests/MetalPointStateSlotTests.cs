// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>The point form's per-draw size block shares buffer slot 30 with the last vertex stream another pipeline may bind.</summary>
public sealed unsafe class MetalPointStateSlotTests(ITestOutputHelper output)
{
    private const uint Width = 64;
    private const uint Height = 16;
    private const ulong TargetBytes = Width * Height * 4;
    private const ulong Target = MetalPassRig.GuestBase + 0x10000;
    private const int QuadStride = 256;
    private const int Quads = 4;

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    private const string PixelSource =
        """
        #include <metal_stdlib>
        using namespace metal;
        struct PixelIn
        {
            float4 position [[position]];
            float4 color;
        };

        fragment float4 gen5_ps(PixelIn in [[stage_in]])
        {
            return in.color;
        }
        """;

    // Quad q covers the q-th quarter of the target's width, in its own colour.
    private static readonly (float Red, float Green)[] Colours = [(1f, 0f), (0f, 1f), (1f, 1f), (0f, 0f)];

    private static nint QuadBuffer()
    {
        var buffer = MetalNative.SendNewBuffer(
            Device.Value, MetalNative.Selector("newBufferWithLength:options:"), QuadStride * Quads, 0);
        Assert.NotEqual(0, buffer);
        var records = new Span<float>((void*)MetalNative.Send(buffer, MetalNative.Selector("contents")), QuadStride * Quads / 4);
        records.Clear();
        for (var quad = 0; quad < Quads; quad++)
        {
            var left = -1f + (quad * 0.5f);
            var right = left + 0.5f;
            (float X, float Y)[] corners = [(left, -1f), (right, -1f), (left, 1f), (left, 1f), (right, -1f), (right, 1f)];
            for (var vertex = 0; vertex < corners.Length; vertex++)
            {
                var at = (quad * QuadStride / 4) + (vertex * 4);
                records[at] = corners[vertex].X;
                records[at + 1] = corners[vertex].Y;
                records[at + 2] = Colours[quad].Red;
                records[at + 3] = Colours[quad].Green;
            }
        }

        return buffer;
    }

    // A vertex program that reads its one vertex stream from the last vertex-buffer slot, 30 (stream 28), where the point
    // form's per-draw size block also goes. It draws the second quarter of the target, red when the record it reads is
    // the first quad's first corner (x = -1) and black otherwise.
    private const string Slot30Source =
        """
        #include <metal_stdlib>
        using namespace metal;
        struct Gen5VsOut
        {
            float4 sharpemu_position [[position]];
            float4 color;
        };

        vertex Gen5VsOut gen5_vs(uint vertex_id [[vertex_id]], device const float4* records [[buffer(30)]])
        {
            const float2 corners[6] = { float2(-0.5f, -1.0f), float2(0.0f, -1.0f), float2(-0.5f, 1.0f),
                                        float2(-0.5f, 1.0f), float2(0.0f, -1.0f), float2(0.0f, 1.0f) };
            Gen5VsOut result = {};
            result.sharpemu_position = float4(corners[vertex_id], 0.5f, 1.0f);
            result.color = records[0].x == -1.0f ? float4(1.0f, 0.0f, 0.0f, 1.0f) : float4(0.0f, 0.0f, 0.0f, 1.0f);
            return result;
        }
        """;

    // The point form wraps the entry, so its header and parameters stand on lines of their own.
    private const string PointSource =
        """
        #include <metal_stdlib>
        using namespace metal;
        struct Gen5VsOut
        {
            float4 sharpemu_position [[position]];
            float4 color;
        };

        vertex Gen5VsOut gen5_vs(
            uint vertex_id [[vertex_id]],
            device const float4* records [[buffer(2)]])
        {
            float4 record = records[vertex_id];
            Gen5VsOut result = {};
            result.sharpemu_position = float4(record.xy, 0.5f, 1.0f);
            result.color = float4(record.z, record.w, 0.0f, 1.0f);
            return result;
        }
        """;

    // A draw with 29 vertex streams binds stream 28 at slot 30, a point draw sends its size block to slot 30, then a draw
    // with the same stream 28 must bind it again: the vertex-buffer shadow still says slot 30 holds that buffer at that
    // offset unless the point draw forgot it, and a skipped bind leaves the size block where the stream should be.
    [Fact]
    public void APointDrawsSizeBlockInSlot30IsReplacedByTheNextDrawsStream28()
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        var buffer = QuadBuffer();
        try
        {
            var slot30 = Pipeline(rig, 0x5EED_0000_7500, Slot30Source);
            var points = Pipeline(rig, 0x5EED_0000_7600, PointSource, GpuPrimitiveTopology.PointList);
            var target = rig.MakeTarget(Target, GpuFormat.R8G8B8A8Unorm, Width, Height);
            var streams = new BufferBinding[29];
            Array.Fill(streams, new BufferBinding((ulong)buffer, 0));
            void BindStreams(MetalRenderHost h) => h.BindVertexBuffers(streams, new VertexInputInfo());

            rig.Draw(slot30, [target], bind: BindStreams);
            // The points are the last quad's black corners, in the last quarter.
            rig.Draw(points, [target], bind: h => h.BindVertexBuffers([new BufferBinding((ulong)buffer, 3 * QuadStride)], new VertexInputInfo()));
            rig.Draw(slot30, [target], bind: BindStreams);
            host.FlushCommandBuffer();
            var pixels = rig.Read(Target, TargetBytes);
            var at = ((2 * (int)Width) + (int)(Width / 4) + 2) * 4;
            output.WriteLine($"quarter1=({pixels[at]},{pixels[at + 1]},{pixels[at + 2]},{pixels[at + 3]})");
            Assert.Equal(new byte[] { 255, 0, 0, 255 }, pixels[at..(at + 4)]);
        }
        finally
        {
            MetalNative.SendVoid(buffer, MetalNative.Selector("release"));
        }
    }

    private static PipelineHandle Pipeline(MetalPassRig rig, ulong id, string vertexSource,
        GpuPrimitiveTopology topology = GpuPrimitiveTopology.TriangleList)
    {
        var host = rig.Host;
        var vertex = new ShaderProgram(id, host.CreateShaderModule(
            new MetalCompiledGuestShader(new Gen5MslShader(vertexSource, "gen5_vs", Gen5MslStage.Vertex, 1)),
            ShaderStage.Vertex, id, id));
        var pixel = new ShaderProgram(id + 1, host.CreateShaderModule(
            new MetalCompiledGuestShader(new Gen5MslShader(PixelSource, "gen5_ps", Gen5MslStage.Pixel, 1)),
            ShaderStage.Pixel, id + 1, id + 1));
        var parameters = new PipelineStaticParameters
        {
            ColorCount = 1,
            Topology = topology,
            Samples = 1,
            DepthClipEnable = true,
        };
        parameters.SetColorMask(0, 0xF);
        var rendering = new PipelineRenderingState { ColorCount = 1 };
        rendering.ColorFormats[0] = GpuFormat.R8G8B8A8Unorm;
        return host.CreateGraphicsPipeline(new GraphicsPipelineDescription
        {
            Rendering = rendering,
            VertexInput = new PipelineVertexInputState(),
            VertexInfo = new VertexInputInfo(),
            VertexProgram = vertex,
            VertexStage = new ShaderProgramInfo { Stage = ShaderStageKind.Vertex, Hash = vertex.Id },
            PixelProgram = pixel,
            PixelStage = new ShaderProgramInfo { Stage = ShaderStageKind.Pixel, Hash = pixel.Id },
            StaticParameters = parameters,
        });
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("This test draws on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }
}
