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

/// <summary>
/// Per-draw encoder state sent only when it changes (MetalRenderHost.DrawEncode): a vertex buffer whose offset alone
/// moved is moved with -setVertexBufferOffset:atIndex:, and a pipeline change keeps the cull, winding, depth clip and
/// fill the encoder holds when they are the same. Every draw here runs under SHARPEMU_METAL_ENCODE_VERIFY, which fails
/// the draw when the encoder's state (from a record of what was really sent) differs from what the draw binds; the
/// pixels are compared with the switches off. Device work is behind the exclusive device gate.
/// </summary>
public sealed unsafe class MetalDrawEncodeTests(ITestOutputHelper output)
{
    // Linear targets keep a 256-byte row pitch: 64 RGBA8 pixels make a row exactly one pitch.
    private const uint Width = 64;
    private const uint Height = 16;
    private const ulong TargetBytes = Width * Height * 4;
    private const ulong Target = MetalPassRig.GuestBase + 0x10000;
    private const int QuadStride = 256;
    private const int Quads = 4;

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    // Each vertex record is float4(x, y, red, green): the position and the colour the pixel program writes.
    private const string VertexSource =
        """
        #include <metal_stdlib>
        using namespace metal;
        struct Gen5VsOut
        {
            float4 sharpemu_position [[position]];
            float4 color;
        };

        vertex Gen5VsOut gen5_vs(uint vertex_id [[vertex_id]], device const float4* records [[buffer(2)]])
        {
            float4 record = records[vertex_id];
            Gen5VsOut result = {};
            result.sharpemu_position = float4(record.xy, 0.5f, 1.0f);
            result.color = float4(record.z, record.w, 0.0f, 1.0f);
            return result;
        }
        """;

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

    private static PipelineHandle Pipeline(MetalPassRig rig, ulong id, string vertexSource = VertexSource,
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

    private sealed record Outcome(byte[] Pixels, long VertexOffsets, long RasterSkipped, long Checks);

    // Four draws into one pass from one vertex buffer, each at the next quad's offset, alternating two pipelines with
    // the same raster state.
    private Outcome Run(bool shadows)
    {
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        host.EncodeVerify = true;
        host.BufferOffsetRebind = shadows;
        host.RasterStateShadow = shadows;
        var buffer = QuadBuffer();
        try
        {
            PipelineHandle[] pipelines = [Pipeline(rig, 0x5EED_0000_7100), Pipeline(rig, 0x5EED_0000_7200)];
            var target = rig.MakeTarget(Target, GpuFormat.R8G8B8A8Unorm, Width, Height);
            for (var quad = 0; quad < Quads; quad++)
            {
                var offset = (ulong)(quad * QuadStride);
                rig.Draw(pipelines[quad % 2], [target], bind: h => h.BindVertexBuffers([new BufferBinding((ulong)buffer, offset)], new VertexInputInfo()));
            }

            host.FlushCommandBuffer();
            var (_, vertexOffsets) = host.BufferOffsetRebinds;
            var outcome = new Outcome(rig.Read(Target, TargetBytes), vertexOffsets, host.RasterStateCounters.Skipped, host.EncodeVerifyChecks);
            output.WriteLine($"shadows={shadows} vertex_offset_rebinds={outcome.VertexOffsets} raster_skipped={outcome.RasterSkipped} verify_checks={outcome.Checks}");
            return outcome;
        }
        finally
        {
            MetalNative.SendVoid(buffer, MetalNative.Selector("release"));
        }
    }

    [Fact]
    public void VertexOffsetMovesAndKeptRasterStateDrawWhatFullBindsDraw()
    {
        if (!RequireDevice()) return;
        var fast = Run(shadows: true);
        var full = Run(shadows: false);

        Assert.True(fast.VertexOffsets >= Quads - 1, $"vertex offset rebinds={fast.VertexOffsets}");
        Assert.Equal(0L, full.VertexOffsets);
        Assert.True(fast.RasterSkipped > 0, "no raster state was kept across the pipeline change");
        Assert.Equal(0L, full.RasterSkipped);
        Assert.True(fast.Checks >= Quads);
        Assert.Equal(full.Pixels, fast.Pixels);
        for (var quad = 0; quad < Quads; quad++)
        {
            var x = (quad * (int)Width / Quads) + 1;
            var at = ((2 * (int)Width) + x) * 4;
            Assert.Equal((byte)(Colours[quad].Red * 255), fast.Pixels[at]);
            Assert.Equal((byte)(Colours[quad].Green * 255), fast.Pixels[at + 1]);
            Assert.Equal((byte)255, fast.Pixels[at + 3]);
        }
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
    // offset unless the point draw forgot it, and a skipped bind leaves the size block where the stream should be. The
    // pixels are the check (the encode verify is off), so this holds whatever the verify records.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void APointDrawsSizeBlockInSlot30IsReplacedByTheNextDrawsStream28(bool shadows)
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        host.EncodeVerify = false;
        host.BufferOffsetRebind = shadows;
        host.RasterStateShadow = shadows;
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
            output.WriteLine($"shadows={shadows} quarter1=({pixels[at]},{pixels[at + 1]},{pixels[at + 2]},{pixels[at + 3]})");
            Assert.Equal(new byte[] { 255, 0, 0, 255 }, pixels[at..(at + 4)]);
        }
        finally
        {
            MetalNative.SendVoid(buffer, MetalNative.Selector("release"));
        }
    }

    private static readonly StencilOperations Replace = new(GpuStencilOp.Replace, GpuStencilOp.Replace, GpuStencilOp.Keep, GpuCompareOp.Always);
    private static readonly StencilOperations Invert = new(GpuStencilOp.Keep, GpuStencilOp.Invert, GpuStencilOp.Zero, GpuCompareOp.Less);

    private static DynamicDrawState StencilDraw() => new(
        0, 0, 64, 64, 0, 1, new ScissorRectangle(0, 0, 64, 64), 1,
        0, 0, 0, 0, true, true, GpuCompareOp.Less, false, 0, 0, 0, false, 0, 1, true,
        new StencilMasks(0xFF, 0xFF, 1), new StencilMasks(0xFF, 0xFF, 1), 1, 0xF,
        FrontStencilOperations: Replace, BackStencilOperations: Replace);

    // The depth/stencil memo answers the previous draw's state only when every field the keyed lookup reads is the same:
    // each field changed alone gets the lookup's state, a draw that repeats the last one is a hit, and a stencil reference
    // (not part of the state object) does not miss.
    [Fact]
    public void TheDepthStencilMemoGivesTheLookupsStateForEveryFieldChange()
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        Assert.True(host.DepthStencilMemo);
        var parameters = new PipelineStaticParameters { ColorCount = 1, Topology = GpuPrimitiveTopology.TriangleList, Samples = 1 };
        parameters.StencilTestEnable = true;
        parameters.StencilFront = Replace;
        parameters.StencilBack = Replace;
        var (draw, lookup) = host.DepthStencilPathsForTest(true, true, parameters);
        var basis = StencilDraw();
        DynamicDrawState[] changes =
        [
            basis with { DepthTestEnabled = false },
            basis with { DepthWriteEnabled = false },
            basis with { DepthCompare = GpuCompareOp.GreaterOrEqual },
            basis with { StencilTestEnabled = false },
            basis with { FrontStencil = new StencilMasks(0x0F, 0xFF, 1) },
            basis with { FrontStencil = new StencilMasks(0xFF, 0x0F, 1) },
            basis with { BackStencil = new StencilMasks(0x0F, 0xFF, 1) },
            basis with { BackStencil = new StencilMasks(0xFF, 0x0F, 1) },
            basis with { FrontStencilOperations = Invert },
            basis with { BackStencilOperations = Invert },
        ];
        var basisState = draw(basis);
        Assert.Equal(lookup(basis), basisState);
        foreach (var change in changes)
        {
            var (hitsBefore, _) = host.DepthStencilMemoCounters;
            var changed = draw(change);
            Assert.Equal(hitsBefore, host.DepthStencilMemoCounters.Hits);
            Assert.Equal(lookup(change), changed);
            Assert.NotEqual(basisState, changed);
            Assert.Equal(basisState, draw(basis));
        }

        var (hits, _) = host.DepthStencilMemoCounters;
        Assert.Equal(basisState, draw(basis));
        Assert.Equal(basisState, draw(basis with { FrontStencil = new StencilMasks(0xFF, 0xFF, 7) }));
        Assert.Equal(hits + 2, host.DepthStencilMemoCounters.Hits);

        host.DepthStencilMemo = false;
        var (offHits, offMisses) = host.DepthStencilMemoCounters;
        Assert.Equal(basisState, draw(basis));
        Assert.Equal((offHits, offMisses), host.DepthStencilMemoCounters);
    }

    // The verify reports an offset-only bind on a slot that holds no buffer, and a draw whose slot holds another buffer.
    [Fact]
    public void TheEncodeVerifyCatchesASlotThatDoesNotHoldWhatTheDrawBinds()
    {
        var verify = new MetalEncodeVerify();
        verify.ExpectBuffer(MetalGraphicsBindingStage.Vertex, 2, 0x100, 16);
        verify.NoteOffset(MetalGraphicsBindingStage.Vertex, 2, 16);
        Assert.Contains("offset-only", verify.CheckExpectedBuffers());
        verify.FinishDraw();

        verify.NoteBuffer(MetalGraphicsBindingStage.Fragment, 0, 0x200, 0);
        verify.NoteOffset(MetalGraphicsBindingStage.Fragment, 0, 64);
        verify.ExpectBuffer(MetalGraphicsBindingStage.Fragment, 0, 0x200, 64);
        Assert.Null(verify.CheckExpectedBuffers());
        verify.FinishDraw();

        verify.NoteBytes(MetalGraphicsBindingStage.Vertex, 30);
        verify.ExpectBuffer(MetalGraphicsBindingStage.Vertex, 30, 0x300, 0);
        Assert.Contains("inline bytes", verify.CheckExpectedBuffers());
        verify.FinishDraw();

        verify.NoteRaster(0, 2);
        Assert.False(verify.HoldsRaster(0, 1, out var held));
        Assert.Equal(2, held);
        Assert.False(verify.HoldsDepthStencil(0x400, out _));
        verify.NoteDepthStencil(0x400);
        Assert.True(verify.HoldsDepthStencil(0x400, out _));
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Draw-encode tests draw on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }
}
