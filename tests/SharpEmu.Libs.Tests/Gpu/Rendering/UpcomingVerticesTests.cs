// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

/// <summary>
/// What the recorder says a pass's first draw fetches: exactly the vertices of the first host draw
/// call it will make, or nothing when those are not the guest's or not known yet.
/// </summary>
public sealed class UpcomingVerticesTests
{
    private const ulong Indices = 0x2_0000_1000;

    private static readonly VertexInputInfo Input = new();

    [Fact]
    public void AnIndexedDrawNamesItsFirstIndexAndOffset()
    {
        var emission = new DrawEmission(Indexed: true, VertexOffset: 5, FirstVertex: 0, FirstInstance: 0, FirstIndex: 12);

        Assert.Equal(
            new UpcomingDraw(6, 0, Input, Indices + 24, GpuIndexType.Uint16, 5),
            Vertices(GuestPrimitiveType.TriangleList, 6, emission, Source(36)));
        Assert.Equal(
            new UpcomingDraw(6, 0, Input, Indices + 48, GpuIndexType.Uint32, 5),
            Vertices(GuestPrimitiveType.TriangleList, 6, emission, Source(72, GpuIndexType.Uint32)));
    }

    [Fact]
    public void AnUnindexedDrawNamesItsFirstVertex()
    {
        var emission = new DrawEmission(Indexed: false, VertexOffset: 0, FirstVertex: 7, FirstInstance: 0);

        Assert.Equal(new UpcomingDraw(3, 7, Input), Vertices(GuestPrimitiveType.TriangleList, 3, emission, default));
        // Each quad of a list is a draw of its own.
        Assert.Equal(new UpcomingDraw(4, 7, Input), Vertices(GuestPrimitiveType.QuadListLegacy, 8, emission, default));
    }

    [Fact]
    public void ADrawWhoseVerticesAreNotTheGuestsOrNotKnownNamesNone()
    {
        var indexed = new DrawEmission(Indexed: true, VertexOffset: 0, FirstVertex: 0, FirstInstance: 0);
        void None(DrawEmission emission, IndexSource source, uint instances = 1) => Assert.Equal(
            default, Vertices(GuestPrimitiveType.TriangleList, 6, emission, source, instances));

        None(indexed with { IndirectArgumentsAddress = 0x1000 }, Source(12));
        None(indexed with { PatchControlPoints = 3 }, Source(12));
        None(indexed with { TriangleListIndices = 6 }, Source(12));
        None(indexed, Source(12) with { HostData = new byte[12] });
        None(indexed, Source(12) with { Address = 0 });
        None(indexed, Source(12), instances: 0);
        // The sixth index lies past the bound range.
        None(indexed, Source(11));
        None(indexed with { FirstIndex = uint.MaxValue }, Source(12));
    }

    private static IndexSource Source(ulong bytes, GpuIndexType type = GpuIndexType.Uint16) => new(true, Indices, null, bytes, type);

    private static UpcomingDraw Vertices(
        GuestPrimitiveType type, uint count, in DrawEmission emission, in IndexSource source, uint instances = 1) =>
        RenderRecorder.UpcomingVertices(type, Input, new DrawCall("test", default, count, instances, 0), in emission, in source);
}
