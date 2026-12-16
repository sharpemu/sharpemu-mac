// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Twin of upstream LayoutImageShaderTests.A16SampleKeepsBiasAndEachGradientVectorInItsOwnRegisters: A16 packs the
/// coordinates into halves, G16 packs each gradient vector into halves, and each vector (and the bias) starts a new
/// register; unused halfwords hold poison (64.0). Only the vertical derivative of s reaches the footprint (0.25 of an
/// 8-texel image = 2 texels), so the sample reads mip 1 of a three-level image whose texel value is
/// 1000 * mip + 100 * z + 10 * y + x.
/// </summary>
public sealed class Gen5MslSampleHalfPrecisionTests(ITestOutputHelper output)
{
    private static uint F(float value) => BitConverter.SingleToUInt32Bits(value);

    private static uint Pair(float low, float high) =>
        BitConverter.HalfToUInt16Bits((Half)low) | ((uint)BitConverter.HalfToUInt16Bits((Half)high) << 16);

    // guest image type, Metal texture type (2 = 2D, 7 = 3D), height, depth, a16, g16, bias, expected texel.
    [Theory]
    [InlineData(Gen5ImageFixtures.ImageType1D, 2u, 1u, 1u, true, true, false, 1003f)]
    [InlineData(Gen5ImageFixtures.ImageType3D, 7u, 8u, 8u, true, true, false, 1113f)]
    [InlineData(Gen5ImageFixtures.ImageType3D, 7u, 8u, 8u, false, true, false, 1113f)]
    [InlineData(Gen5ImageFixtures.ImageType3D, 7u, 8u, 8u, true, false, false, 1113f)]
    [InlineData(Gen5ImageFixtures.ImageType2D, 2u, 8u, 1u, true, false, true, 26f)]
    public void A16SampleKeepsBiasAndEachGradientVectorInItsOwnRegisters(
        uint guestType, uint metalType, uint height, uint depth, bool a16, bool g16, bool bias, float expected)
    {
        var volume = guestType == Gen5ImageFixtures.ImageType3D;
        var addresses = new List<uint>();
        if (bias)
        {
            addresses.Add(Pair(0, 64));
        }
        else if (g16)
        {
            addresses.AddRange(volume ? [0, Pair(0, 64), Pair(0.25f, 0), Pair(0, 64)] : [Pair(0, 64), Pair(0.25f, 64)]);
        }
        else
        {
            addresses.AddRange([0, 0, 0, F(0.25f), 0, 0]);
        }

        if (a16)
        {
            addresses.Add(Pair(0.75f, guestType == Gen5ImageFixtures.ImageType1D ? 64 : 0.25f));
            if (volume)
            {
                addresses.Add(Pair(0.25f, 64));
            }
        }
        else
        {
            addresses.AddRange([F(0.75f), F(0.25f), F(0.25f)]);
        }

        var opcode = bias ? "ImageSampleB" : g16 ? "ImageSampleDG16" : "ImageSampleD";
        Assert.True(
            Gen5ImageFixtures.TryCompile(opcode, guestType, out var shader, out var error,
                addressValues: [.. addresses], storeResults: true, a16: a16), error);
        if (!MetalNative.IsAvailable)
        {
            Assert.False(
                OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the execution test without a Metal device.");
            output.WriteLine("No Metal device on this host; the execution test is skipped.");
            return;
        }

        var mips = Enumerable.Range(0, 3).Select(mip => Texels(8, height, depth, (uint)mip)).ToArray();
        var texture = MetalNative.CreateFloatTexture(metalType, 8, height, 1, depth, mips);
        Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out var library, out error), error + shader.Source);
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
                new byte[Resources.PushData.ByteSize], shader.ArgumentLayout!, 1, out var result, out error,
                texture, MetalNative.CreatePointSampler()),
            error);
        for (var component = 0; component < 4; component++)
        {
            Assert.Equal(F(expected + component), BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(component * 4)));
        }
    }

    private static byte[] Texels(uint width, uint height, uint depth, uint mip)
    {
        var w = Math.Max(width >> (int)mip, 1u);
        var h = Math.Max(height >> (int)mip, 1u);
        var d = Math.Max(depth >> (int)mip, 1u);
        var bytes = new byte[w * h * d * 16];
        var offset = 0;
        for (uint z = 0; z < d; z++)
        for (uint y = 0; y < h; y++)
        for (uint x = 0; x < w; x++)
        for (uint component = 0; component < 4; component++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(offset), F((1000 * mip) + (100 * z) + (10 * y) + x + component));
            offset += 4;
        }

        return bytes;
    }
}
