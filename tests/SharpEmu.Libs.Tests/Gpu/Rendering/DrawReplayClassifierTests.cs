// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Diff = SharpEmu.Libs.Gpu.Rendering.DrawReplayClassifier.Diff;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

public sealed class DrawReplayClassifierTests
{
    private static readonly ShaderProgramInfo VertexProgram = new() { Stage = ShaderStageKind.Vertex, Hash = 1 };
    private static readonly ShaderProgramInfo PixelProgram = new() { Stage = ShaderStageKind.Pixel, Hash = 2 };
    private static readonly ShaderProgramInfo OtherPixelProgram = new() { Stage = ShaderStageKind.Pixel, Hash = 3 };

    private static uint[] Buffer(ulong address, uint stride = 16, uint records = 64, uint format = 0x1234) =>
        [(uint)address, (uint)(address >> 32) & 0xFFFF | (stride << 16), records, format];

    private static ResourceSnapshot Resources(
        uint[][]? buffers = null, uint[][]? images = null, uint[]? table = null, uint[]? userData = null) =>
        new()
        {
            Buffers = buffers ?? [Buffer(0x1000)],
            Images = images ?? [[1, 2, 3, 4, 5, 6, 7, 8]],
            Samplers = [[9, 10, 11, 12]],
            FlattenedResourceTable = table ?? [],
            UserData = userData ?? [7, 8],
        };

    private static DrawReplayClassifier.Snapshot Draw(
        ResourceSnapshot? vertex = null, ResourceSnapshot? pixel = null, ShaderProgramInfo? pixelProgram = null,
        ulong vertexStream = 0x5000, ulong index = 0x9000, uint targets = 1, long pass = 1, long sequence = 2) =>
        new()
        {
            Vertex = new ShaderStageResources(VertexProgram, vertex ?? Resources()),
            Pixel = new ShaderStageResources(pixelProgram ?? PixelProgram, pixel ?? Resources()),
            PixelActive = true,
            VertexBuffers = [new VertexInputBuffer(vertexStream, 16, 64)],
            VertexAttributes = [],
            IndexAddress = index,
            IndexSize = 0x60,
            IndexType = 1,
            TargetVersion = targets,
            PassSerial = pass,
            Sequence = sequence,
            Valid = true,
        };

    [Fact]
    public void AnEqualDrawOneItemLaterIsTheSame()
    {
        Assert.Equal(Diff.None, DrawReplayClassifier.Compare(Draw(sequence: 3), Draw(sequence: 2)));
    }

    [Fact]
    public void ABufferWhoseBaseAddressAloneMovedIsAnAddressChange()
    {
        var current = Draw(vertex: Resources(buffers: [Buffer(0x2_0000_1000)]));
        Assert.Equal(Diff.VertexBufferAddress | Diff.Gap, DrawReplayClassifier.Compare(current, Draw()));
    }

    [Fact]
    public void BufferAddressSizeAndLayoutAreSeparateBits()
    {
        const Diff address = Diff.VertexBufferAddress;
        Assert.Equal(Diff.VertexBufferSize, DrawReplayClassifier.CompareBuffers([Buffer(0x1000, records: 65)], [Buffer(0x1000)], address));
        Assert.Equal(Diff.VertexBufferAddress | Diff.VertexBufferSize,
            DrawReplayClassifier.CompareBuffers([Buffer(0x2000, records: 65)], [Buffer(0x1000)], address));
        Assert.Equal(Diff.VertexBufferLayout, DrawReplayClassifier.CompareBuffers([Buffer(0x2000, stride: 32)], [Buffer(0x1000)], address));
        Assert.Equal(Diff.VertexBufferLayout, DrawReplayClassifier.CompareBuffers([Buffer(0x1000, format: 1)], [Buffer(0x1000)], address));
        Assert.Equal(Diff.VertexBufferLayout,
            DrawReplayClassifier.CompareBuffers([Buffer(0x1000), Buffer(0x1000)], [Buffer(0x1000)], address));
    }

    [Fact]
    public void EachBufferAddsItsOwnBits()
    {
        Assert.Equal(Diff.PixelBufferAddress | Diff.PixelBufferLayout, DrawReplayClassifier.CompareBuffers(
            [Buffer(0x2000), Buffer(0x3000, stride: 8)], [Buffer(0x1000), Buffer(0x3000)], Diff.PixelBufferAddress));
    }

    [Fact]
    public void TableUserDataStreamsAndIndexAreSeparateClasses()
    {
        var current = Draw(
            vertex: Resources(table: [1, 2, 3], userData: [7, 9]), vertexStream: 0x6000, index: 0xA000, sequence: 3);
        var kept = Draw(vertex: Resources(table: [1, 2, 4]));
        Assert.Equal(Diff.Table | Diff.UserData | Diff.VertexInput | Diff.Index, DrawReplayClassifier.Compare(current, kept));
    }

    [Fact]
    public void ProgramsTargetsAndPassAreReported()
    {
        var current = Draw(pixelProgram: OtherPixelProgram, targets: 2, pass: 2, sequence: 3);
        Assert.Equal(Diff.Programs | Diff.Targets | Diff.Pass, DrawReplayClassifier.Compare(current, Draw()));
    }

    [Fact]
    public void ImagesAreComparedInTheInactivePixelStageNever()
    {
        var current = Draw(pixel: Resources(images: [[0, 0, 0, 0, 0, 0, 0, 0]]), sequence: 3);
        Assert.Equal(Diff.Images, DrawReplayClassifier.Compare(current, Draw()));
        current.PixelActive = false;
        var kept = Draw();
        kept.PixelActive = false;
        Assert.Equal(Diff.None, DrawReplayClassifier.Compare(current, kept));
    }

    [Fact]
    public void DescribeNamesEveryBit()
    {
        Assert.Equal("same", DrawReplayClassifier.Describe(Diff.None));
        Assert.Equal("vbuf_size+table+vertex_input+ineligible", DrawReplayClassifier.Describe(Diff.VertexBufferSize | Diff.Table | Diff.VertexInput | Diff.Ineligible));
    }
}
