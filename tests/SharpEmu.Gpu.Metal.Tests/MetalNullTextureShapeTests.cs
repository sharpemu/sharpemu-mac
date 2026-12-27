// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using ImageResourceClass = SharpEmu.ShaderCompiler.Resources.ImageResourceClass;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The table of null texture bindings is indexed by the fields of the image resource their request is made of
/// (MetalRenderHost.NullTextures.cs): two resources of different shapes never share an entry.
/// </summary>
public sealed class MetalNullTextureShapeTests
{
    [Fact]
    public void ResourcesOfDifferentShapesHaveDifferentIndices()
    {
        var shapes = new Dictionary<int, ShaderImageShape>();
        var resources = 0;
        foreach (var dimension in Enum.GetValues<ImageDimension>())
        foreach (var numeric in Enum.GetValues<ImageNumericClass>())
        foreach (var mips in Enum.GetValues<ImageMipMode>())
        for (var flags = 0; flags < 32; flags++)
        {
            var image = new ImageResource
            {
                ResourceClass = ImageResourceClass.Sampled,
                Dimension = dimension,
                NumericClass = numeric,
                MipMode = mips,
                Cube = (flags & 1) != 0,
                R128 = (flags & 2) != 0,
                DepthCompare = (flags & 4) != 0,
                Atomic = (flags & 8) != 0,
                Atomic64 = (flags & 16) != 0,
            };
            var index = MetalRenderHost.NullShapeIndex(image);
            var shape = MetalRenderHost.ShapeOf(image);
            Assert.InRange(index, 0, (1 << MetalRenderHost.NullShapeBits) - 1);
            Assert.True(!shapes.TryGetValue(index, out var other) || other == shape, $"index {index} is of {other} and of {shape}");
            shapes[index] = shape;
            resources++;
        }

        Assert.True(shapes.Values.Distinct().Count() > 100, $"{resources} resources made {shapes.Values.Distinct().Count()} shapes");
    }

    // A field added to the shape has to be added to the index as well.
    [Fact]
    public void TheShapeHasNoFieldTheIndexDoesNotKnow()
    {
        string[] known =
        [
            "Volume", "Arrayed", "Cube", "Storage", "DynamicMip", "NumericClass", "OneDimensional", "R128", "Multisampled",
            "DepthCompare", "Atomic", "Atomic64",
            // Not of the resource: ShapeOf leaves it at its default.
            "NativeInt64Atomics",
        ];
        Assert.Equal(known.Order(), typeof(ShaderImageShape).GetProperties().Select(static property => property.Name).Order());
    }
}
