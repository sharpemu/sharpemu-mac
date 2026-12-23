// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.Tests.Scenes;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using ImageResourceClass = SharpEmu.ShaderCompiler.Resources.ImageResourceClass;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The host half of run-time depth compare without a device: the shader-data words the Metal host writes for a stage
/// (CompareSamplers: per S# its DEPTH_COMPARE_FUNC and a bilinear-normalized bit; CompareImages: per compare pair
/// whether the bound T# reads the colour view) and the T# each view of a pair binds. Expected words are built here
/// from the S# and T# fields, not from RuntimeDepthCompare.
/// </summary>
public sealed class MetalRuntimeDepthCompareHostTests
{
    private const uint Float16 = 13;
    private const uint Float32 = 22;
    private const uint Unorm16 = 7;

    // Images: 0 the native view of a compare pair (its colour twin is 2), 1 an unpaired sampled image, 2 the twin.
    private static ShaderResourceInfo PairInfo(int samplers)
    {
        var native = new ImageResource
        {
            ResourceClass = ImageResourceClass.Sampled, Dimension = ImageDimension.Dim2D, DepthCompare = true, ColorCompareView = 2,
        };
        var plain = new ImageResource { ResourceClass = ImageResourceClass.Sampled, Dimension = ImageDimension.Dim2D };
        var colour = new ImageResource
        {
            ResourceClass = ImageResourceClass.Sampled, Dimension = ImageDimension.Dim2D, NativeCompareView = 0,
            EmulatedCompareFunction = RuntimeDepthCompare.SamplerFunction,
        };
        return new ShaderResourceInfo
        {
            Images = [native, plain, colour],
            Samplers = [.. Enumerable.Range(0, samplers).Select(index => new SamplerResource { Source = (uint)index })],
        };
    }

    private static (ShaderProgramInfo Program, SpecializedResourceInfo Resources, BindingLayout Layout) Program(ShaderResourceInfo info)
    {
        var resources = new SpecializedResourceInfo { Info = info };
        var layout = new BindingLayout
        {
            UserDataRegisters = [0],
            MemoryOffsetDword = 8,
            CompareSamplerCount = (uint)info.Samplers.Count,
            CompareImageCount = (uint)info.Images.Count,
            // Up to the last biased one, as BindingLayout.Allocate counts them.
            SamplerBiasCount = (uint)(info.Samplers.FindLastIndex(static sampler => sampler.LodBias != 0) + 1),
        };
        var program = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Pixel, Resources = resources, Bindings = layout, UserDataBase = 0,
        };
        return (program, resources, layout);
    }

    private static uint[] Texture(ulong address, uint format) => Descriptors.Texture(address, format, 16, 16);

    // The CompareSamplers nibble of an S# from the fields the test set: function, plus 8 when both XY filters are
    // bilinear and the coordinates normalized.
    private static uint Nibble(uint function, bool bilinear, bool unnormalized) =>
        function | (bilinear && !unnormalized ? 8u : 0u);

    [Fact]
    public void TheShaderDataCarriesEachSamplersFunctionAndEachPairsView()
    {
        // Nine samplers span two CompareSamplers dwords; every function appears, with and without bilinear filtering,
        // and one bilinear S# with unnormalized coordinates keeps bit 3 clear.
        var info = PairInfo(9);
        var (program, resources, layout) = Program(info);
        var settings = Enumerable.Range(0, 9).Select(index => (Function: (uint)(index * 3 % 8), Bilinear: index % 2 == 0,
            Unnormalized: index == 4)).ToArray();
        var samplers = settings.Select(setting => Descriptors.Sampler(depthCompare: (CompareFunc)setting.Function,
            magFilter: setting.Bilinear ? 1u : 0u, minFilter: setting.Bilinear ? 1u : 0u, forceUnnormalized: setting.Unnormalized)).ToArray();
        foreach (var (format, colourBit) in new[] { (Float16, 1u), (Float32, 0u), (Unorm16, 0u) })
        {
            var t = Texture(0x10_0000, format);
            var snapshot = new ResourceSnapshot
            {
                Images = [t, Texture(0x20_0000, Float16), t],
                Samplers = samplers,
                UserData = [7],
            };
            var shaderData = new uint[layout.ShaderDataDwordCount];
            Assert.True(MetalRenderHost.WriteStageShaderData(shaderData, program, layout, info, snapshot, 0));
            uint low = 0, high = 0;
            for (var index = 0; index < 8; index++)
            {
                low |= Nibble(settings[index].Function, settings[index].Bilinear, settings[index].Unnormalized) << (index * 4);
            }

            high = Nibble(settings[8].Function, settings[8].Bilinear, settings[8].Unnormalized);
            Assert.Equal(low, shaderData[layout.CompareSamplersDword]);
            Assert.Equal(high, shaderData[layout.CompareSamplersDword + 1]);
            // Only the native view of the pair has a bit: set when its T# has no depth-equivalent format. The unpaired
            // image 1 is bound a 16_FLOAT T# and still has none.
            Assert.Equal(colourBit, shaderData[layout.CompareImagesDword]);
            Assert.Equal(7u, shaderData[0]);

            // The binding packet the resolving thread builds carries the same words.
            var packet = MetalRenderHost.BuildBindingPacket(program, resources, layout, snapshot, 0)!;
            Assert.True(packet.HasShaderData);
            Assert.Equal(shaderData, packet.ShaderData[..packet.ShaderDataCount]);
        }
    }

    [Fact]
    public void ASamplerChangeRewritesOnlyItsCompareEntry()
    {
        var info = PairInfo(2);
        var (program, _, layout) = Program(info);
        var images = new[] { Texture(0x10_0000, Float32), Texture(0x20_0000, Float16), Texture(0x10_0000, Float32) };
        uint[] Words(CompareFunc second)
        {
            var snapshot = new ResourceSnapshot
            {
                Images = images,
                Samplers = [Descriptors.Sampler(depthCompare: CompareFunc.Less), Descriptors.Sampler(depthCompare: second)],
                UserData = [7],
            };
            var shaderData = new uint[layout.ShaderDataDwordCount];
            Assert.True(MetalRenderHost.WriteStageShaderData(shaderData, program, layout, info, snapshot, 0));
            return shaderData;
        }

        var greater = Words(CompareFunc.Greater);
        var always = Words(CompareFunc.Always);
        Assert.Equal(1u | (4u << 4), greater[layout.CompareSamplersDword]);
        Assert.Equal(1u | (7u << 4), always[layout.CompareSamplersDword]);
        greater[layout.CompareSamplersDword] = always[layout.CompareSamplersDword] = 0;
        Assert.Equal(greater, always);
    }

    [Fact]
    public void EachViewOfAPairBindsOnlyForTheFormatItSamples()
    {
        var info = PairInfo(1);
        var native = info.Images[0];
        var plain = info.Images[1];
        var colour = info.Images[2];
        var depth = Texture(0x10_0000, Float32);
        var depth16 = Texture(0x10_0000, Unorm16);
        var colourWords = Texture(0x10_0000, Float16);
        var none = new uint[8];

        // A depth-format T#: the native comparison view binds it, the colour twin is null.
        Assert.Same(depth, MetalRenderHost.BoundImageWords(native, depth));
        Assert.Same(depth16, MetalRenderHost.BoundImageWords(native, depth16));
        Assert.All(MetalRenderHost.BoundImageWords(colour, depth), word => Assert.Equal(0u, word));
        // A colour-format T#: the other way round.
        Assert.All(MetalRenderHost.BoundImageWords(native, colourWords), word => Assert.Equal(0u, word));
        Assert.Same(colourWords, MetalRenderHost.BoundImageWords(colour, colourWords));
        // An unpaired image binds whatever it is given, and a null T# stays null on both views.
        Assert.Same(colourWords, MetalRenderHost.BoundImageWords(plain, colourWords));
        Assert.Same(none, MetalRenderHost.BoundImageWords(native, none));
        Assert.All(MetalRenderHost.BoundImageWords(colour, none), word => Assert.Equal(0u, word));
        Assert.Equal(8, MetalRenderHost.BoundImageWords(colour, depth).Length);
    }

    /// <summary>The bias of every bound S# is shader data (RuntimeSamplerBias), in the packet and on the recording thread alike,
    /// and a layout with more biases than the draw binds samplers is refused instead of read as unbiased.</summary>
    [Fact]
    public void TheShaderDataCarriesEachSamplersLodBias()
    {
        var info = PairInfo(4);
        info.Samplers[2].LodBias = 1;
        var (program, resources, layout) = Program(info);
        Assert.Equal(3u, layout.SamplerBiasCount);
        Assert.Equal(layout.SamplerBiasesDword() + 2, layout.ShaderDataDwordCount);
        ResourceSnapshot Snapshot(params float[] biases) => new()
        {
            Images = [Texture(0x10_0000, Float32), Texture(0x20_0000, Float16), Texture(0x10_0000, Float32)],
            Samplers = [.. biases.Select(bias => Descriptors.Sampler(depthCompare: CompareFunc.Less, lodBias: bias))],
            UserData = [7],
        };
        // Both halves of a dword, both signs, both ends of the field; the fourth sampler has no slot.
        foreach (var biases in new[] { new[] { 0f, -187f / 256, 8191f / 256, 3f }, [-32f, 1f / 256, -211f / 256, 3f] })
        {
            var shaderData = new uint[layout.ShaderDataDwordCount];
            Assert.True(MetalRenderHost.WriteStageShaderData(shaderData, program, layout, info, Snapshot(biases), 0));
            var first = (int)layout.SamplerBiasesDword();
            Assert.Equal(biases[..3], new[]
            {
                (short)shaderData[first] / 256f, (short)(shaderData[first] >> 16) / 256f, (short)shaderData[first + 1] / 256f,
            });
            Assert.Equal(0u, shaderData[first + 1] >> 16);
            var packet = MetalRenderHost.BuildBindingPacket(program, resources, layout, Snapshot(biases), 0)!;
            Assert.True(packet.HasShaderData);
            Assert.Equal(shaderData, packet.ShaderData[..packet.ShaderDataCount]);
        }

        Assert.False(MetalRenderHost.WriteStageShaderData(
            new uint[layout.ShaderDataDwordCount], program, layout, info, Snapshot(0f, 1f), 0));
    }

    [Fact]
    public void ALayoutNamingMoreSamplersThanTheDrawBindsIsRefused()
    {
        var info = PairInfo(1);
        var (program, resources, _) = Program(info);
        var layout = new BindingLayout
        {
            UserDataRegisters = [0], MemoryOffsetDword = 8, CompareSamplerCount = 2, CompareImageCount = 3,
        };
        var snapshot = new ResourceSnapshot
        {
            Images = [Texture(0x10_0000, Float32), Texture(0x20_0000, Float16), Texture(0x10_0000, Float32)],
            Samplers = [Descriptors.Sampler(depthCompare: CompareFunc.Less)],
            UserData = [7],
        };
        var shaderData = new uint[layout.ShaderDataDwordCount];
        Assert.False(MetalRenderHost.WriteStageShaderData(shaderData, program, layout, info, snapshot, 0));
        Assert.All(shaderData.Skip((int)layout.CompareSamplersDword), word => Assert.Equal(0u, word));
        // The packet does not stand for the stage: the worker writes it itself and refuses it there.
        Assert.False(MetalRenderHost.BuildBindingPacket(program, resources, layout, snapshot, 0)?.HasShaderData ?? false);
    }
}
