// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;
using Operation = SharpEmu.ShaderCompiler.Metal.Gen5MslVertexPosition.Operation;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A pass begun for a full-screen draw whose program fetches its corners: the host reads the
/// indices, vertices and constants from guest memory, and the target the draw overwrites is
/// neither uploaded nor loaded. Whatever it cannot read, or does not cover, loads as before.
/// </summary>
public sealed class MetalUpcomingPositionsTests(ITestOutputHelper output)
{
    private const uint Width = 64;
    private const uint Height = 32;
    private const ulong ImageBytes = Width * Height * 4;
    private const ulong TargetAddress = MetalPassRig.GuestBase + 0x1_0000;
    private const ulong VertexAddress = MetalPassRig.GuestBase + 0x2_0000;
    private const ulong IndexAddress = MetalPassRig.GuestBase + 0x2_1000;
    private const ulong ConstantAddress = MetalPassRig.GuestBase + 0x2_2000;
    private const uint Stride = 24;

    // x = a.x * scale - 1, y = 1 - a.y * scale of the attribute at location 0; z = 0.5, w = 1. The
    // scale is the second dword of buffer 0.
    private static readonly Gen5MslVertexPosition Scaled = new(
        [
            new(Operation.Attribute, 0, 0),
            new(Operation.Attribute, 0, 1),
            new(Operation.BufferWord, 0, 4),
            new(Operation.Constant, BitConverter.SingleToUInt32Bits(1f)),
            new(Operation.Constant, BitConverter.SingleToUInt32Bits(0.5f)),
            new(Operation.Multiply, 0, 2),
            new(Operation.Subtract, 5, 3),
            new(Operation.Multiply, 1, 2),
            new(Operation.Subtract, 3, 7),
        ],
        6, 8, 4, 3, default);

    private static readonly float[] UnitQuad = [0, 0, 1, 0, 0, 1, 1, 1];

    [Theory]
    [InlineData(GpuIndexType.Uint16, 64u, 0u)]
    [InlineData(GpuIndexType.Uint32, 77u, 3u)]
    public void AnIndexedQuadThatCoversTheTargetIsNotLoaded(GpuIndexType type, uint format, uint firstVertex)
    {
        using var rig = RequireRig();
        if (rig is null) return;
        WriteVertices(rig, UnitQuad, firstVertex, half: false);
        WriteIndices(rig, type, [0, 1, 2, 2, 1, 3]);
        WriteScale(rig, 2f);
        var drawn = Draw(rig, new UpcomingDraw(6, 0, Input(format), IndexAddress, type, (int)firstVertex));

        Assert.Equal((1L, 0L), drawn.Positions);
        Assert.Equal((1L, (long)ImageBytes), drawn.Skipped);
        AssertFilled(rig);
    }

    [Fact]
    public void AStripOfHalfFloatsWithoutIndicesIsNotLoaded()
    {
        using var rig = RequireRig();
        if (rig is null) return;
        WriteVertices(rig, UnitQuad, 0, half: true);
        WriteScale(rig, 2f);
        var drawn = Draw(rig, new UpcomingDraw(4, 0, Input(format: 29)), GpuPrimitiveTopology.TriangleStrip);

        Assert.Equal((1L, 0L), drawn.Positions);
        Assert.Equal((1L, (long)ImageBytes), drawn.Skipped);
    }

    [Fact]
    public void AQuadThatLeavesAPixelOutIsLoaded()
    {
        using var rig = RequireRig();
        if (rig is null) return;
        WriteVertices(rig, UnitQuad, 0, half: false);
        WriteIndices(rig, GpuIndexType.Uint16, [0, 1, 2, 2, 1, 3]);
        // One pixel short of the right and bottom edges.
        WriteScale(rig, 2f * (Width - 1) / Width);
        var drawn = Draw(rig, Indexed());

        Assert.Equal((1L, 0L), drawn.Positions);
        Assert.Equal((0L, 0L), drawn.Skipped);
    }

    [Fact]
    public void AVertexOrConstantTheGpuHasYetToWriteLoadsTheTarget()
    {
        foreach (var pending in (ulong[])[VertexAddress, ConstantAddress, IndexAddress])
        {
            using var rig = RequireRig();
            if (rig is null) return;
            WriteVertices(rig, UnitQuad, 0, half: false);
            WriteIndices(rig, GpuIndexType.Uint16, [0, 1, 2, 2, 1, 3]);
            WriteScale(rig, 2f);
            // Recorded, not run: what memory holds now is not what the draw will read.
            rig.Host.FillGuestMemory(pending, 64, 0, allowHost: false);
            var drawn = Draw(rig, Indexed());

            Assert.Equal((0L, 1L), drawn.Positions);
            Assert.Equal((0L, 0L), drawn.Skipped);
        }
    }

    [Fact]
    public void WhatTheHostCannotFollowLoadsTheTarget()
    {
        using var rig = RequireRig();
        if (rig is null) return;
        WriteVertices(rig, UnitQuad, 0, half: false);
        WriteScale(rig, 2f);
        void Loads(in UpcomingDraw upcoming, string why)
        {
            var drawn = Draw(rig, in upcoming);
            Assert.True(drawn.Skipped == (0L, 0L), why);
            Assert.True(drawn.Positions.Known == 0, why);
        }

        // A restarted strip, and an index past the stream's records.
        WriteIndices(rig, GpuIndexType.Uint16, [0, 1, 2, ushort.MaxValue, 1, 3]);
        Loads(Indexed(), "restart");
        WriteIndices(rig, GpuIndexType.Uint16, [0, 1, 2, 2, 1, 4000]);
        Loads(Indexed(), "past the records");
        WriteIndices(rig, GpuIndexType.Uint16, [0, 1, 2, 2, 1, 3]);
        Loads(Indexed() with { VertexOffset = -1 }, "before the first vertex");

        // A format that is not stored floats, a stream per instance, a draw of more vertices or none.
        Loads(Indexed() with { VertexInput = Input(format: 56) }, "normalized bytes");
        Loads(Indexed() with { VertexInput = Input(perInstance: true) }, "per instance");
        Loads(Indexed() with { VertexCount = 7 }, "seven vertices");
        Loads(default, "unknown vertices");

        // Memory that is not there, and a constant past its buffer.
        Loads(Indexed() with { IndexAddress = 0x10 }, "unmapped indices");
        Loads(Indexed() with { VertexInput = Input(constantBytes: 4) }, "past the constants");
    }

    [Fact]
    public void APipelineThatMayLeaveAPixelOutLoadsTheTarget()
    {
        using var rig = RequireRig();
        if (rig is null) return;
        WriteVertices(rig, UnitQuad, 0, half: false);
        WriteIndices(rig, GpuIndexType.Uint16, [0, 1, 2, 2, 1, 3]);
        WriteScale(rig, 2f);
        void Loads(string why, Action<PipelineStaticParameters>? change = null, PixelInputInfo? pixelInfo = null) =>
            Assert.True(Draw(rig, Indexed(), change: change, pixelInfo: pixelInfo).Skipped == (0L, 0L), why);

        // The program's own sample mask or alpha decides the one sample; lines fill no triangle.
        Loads("sample mask", pixelInfo: new PixelInputInfo { SampleMaskExportEnable = true });
        Loads("alpha to coverage", static parameters => parameters.AlphaToCoverageEnable = true);
        Loads("lines", static parameters => parameters.PolygonMode = GpuPolygonMode.Line);
        Loads("write mask", static parameters => parameters.SetColorMask(0, 0x7));
        Assert.Equal((1L, (long)ImageBytes), Draw(rig, Indexed()).Skipped);
    }

    [Fact]
    public void SwitchedOffTheTargetIsLoaded()
    {
        using var rig = RequireRig();
        if (rig is null) return;
        WriteVertices(rig, UnitQuad, 0, half: false);
        WriteIndices(rig, GpuIndexType.Uint16, [0, 1, 2, 2, 1, 3]);
        WriteScale(rig, 2f);
        var previous = LiveSwitches.FetchedPositions.Value;
        try
        {
            LiveSwitches.FetchedPositions.SetNow(0);
            var drawn = Draw(rig, Indexed());
            Assert.Equal((0L, 0L), drawn.Positions);
            Assert.Equal((0L, 0L), drawn.Skipped);
            AssertFilled(rig);

            LiveSwitches.FetchedPositions.SetNow(1);
            Assert.Equal((1L, (long)ImageBytes), Draw(rig, Indexed()).Skipped);
        }
        finally
        {
            LiveSwitches.FetchedPositions.SetNow(previous);
        }
    }

    private static UpcomingDraw Indexed() => new(6, 0, Input(), IndexAddress, GpuIndexType.Uint16);

    private static VertexInputInfo Input(uint format = 64, bool perInstance = false, uint constantBytes = 64) => new()
    {
        Buffers = [new VertexInputBuffer(VertexAddress, Stride, 16, perInstance)],
        Attributes = [new VertexAttributeResource(new BufferDescriptorWords(0, 0, 0, format << 12), 0, 2, 0, 0, 0, 8)],
        Stage = new ShaderStageResources(
            new ShaderProgramInfo { Stage = ShaderStageKind.Vertex },
            new ResourceSnapshot { Buffers = [[unchecked((uint)ConstantAddress), (uint)(ConstantAddress >> 32), constantBytes, 0]] }),
    };

    private static void WriteVertices(MetalPassRig rig, float[] corners, uint firstVertex, bool half)
    {
        for (var vertex = 0; vertex < corners.Length / 2; vertex++)
        {
            var address = VertexAddress + ((firstVertex + (ulong)vertex) * Stride) + 8;
            var (x, y) = (corners[vertex * 2], corners[(vertex * 2) + 1]);
            rig.WriteRaw(address, half
                ? MemoryMarshal.AsBytes<Half>([(Half)x, (Half)y])
                : MemoryMarshal.AsBytes<float>([x, y, 9f, 9f]));
        }
    }

    private static void WriteIndices(MetalPassRig rig, GpuIndexType type, uint[] indices) =>
        rig.WriteRaw(IndexAddress, type == GpuIndexType.Uint32
            ? MemoryMarshal.AsBytes<uint>(indices)
            : MemoryMarshal.AsBytes<ushort>(indices.Select(static index => (ushort)index).ToArray()));

    private static void WriteScale(MetalPassRig rig, float scale) =>
        rig.WriteRaw(ConstantAddress, MemoryMarshal.AsBytes<float>([100f, scale]));

    // Draws the whole target once, from a CPU-written target whose upload waits for the pass.
    private static ((long Known, long Unknown) Positions, (long Images, long Bytes) Skipped) Draw(
        MetalPassRig rig, in UpcomingDraw upcoming, GpuPrimitiveTopology topology = GpuPrimitiveTopology.TriangleList,
        Action<PipelineStaticParameters>? change = null, PixelInputInfo? pixelInfo = null)
    {
        var host = rig.Host;
        var description = rig.PipelineDescription([GpuFormat.R8G8B8A8Unorm], ["float4(1, 0, 0, 1)"], fetchedPosition: Scaled, pixelInfo: pixelInfo);
        description.StaticParameters.Topology = topology;
        change?.Invoke(description.StaticParameters);
        var pipeline = host.CreateGraphicsPipeline(description);
        host.ImageCache.InvalidateMemory(TargetAddress, ImageBytes);
        _ = host.TakeFetchedPositions();
        _ = host.ImageCache.TakeSkippedRefreshes();
        using (host.BeginPreparation())
        {
            rig.Draw(pipeline, [rig.MakeTarget(TargetAddress, GpuFormat.R8G8B8A8Unorm, Width, Height)], upcoming: upcoming);
            host.EndRendering();
        }

        return (host.TakeFetchedPositions(), host.ImageCache.TakeSkippedRefreshes());
    }

    private static void AssertFilled(MetalPassRig rig)
    {
        var bytes = new byte[ImageBytes];
        Assert.True(rig.Host.TryReadGuest(TargetAddress, bytes));
        for (var pixel = 0; pixel < bytes.Length; pixel += 4)
        {
            Assert.Equal([0xFF, 0x00, 0x00, 0xFF], bytes[pixel..(pixel + 4)]);
        }
    }

    private MetalPassRig? RequireRig()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Load elision is encoded on the device only behind the exclusive device gate.");
            return null;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return new MetalPassRig(Device.Value, 0x4_0000);
    }

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
}
