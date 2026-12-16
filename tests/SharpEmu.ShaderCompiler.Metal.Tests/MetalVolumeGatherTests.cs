// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// GATHER4 on a 3D image (upstream ad3cecef7, Horizon Zero Dawn): Metal has no texture3d gather, so the translator
/// samples the four footprint texels of the nearest slice at level 0 in gather order. Device twin of
/// Gen5ImageTests.ImageGatherOnAVolumeSamplesTheFootprintThroughTheSampler over a 4x4x4 RGBA32F volume whose every
/// texel and channel is distinct, read through a clamp-to-edge point sampler.
/// </summary>
public sealed class MetalVolumeGatherTests(ITestOutputHelper output)
{
    private const uint Size = 4;
    private const float U = 0.40f, V = 0.65f, W = 0.60f;

    [Theory]
    [InlineData("ImageGather4", 1u, 0, 0)]
    [InlineData("ImageGather4", 4u, 0, 0)]
    [InlineData("ImageGather4Lz", 2u, 0, 0)]
    [InlineData("ImageGather4O", 1u, 1, -1)]
    [InlineData("ImageGather4O", 8u, -3, 2)]
    public void AVolumeGatherReturnsTheFootprintOfTheNearestSlice(string opcode, uint dmask, int offsetX, int offsetY)
    {
        uint[] address = (Gen5ImageOpcodes.FlagsOf(opcode) & Gen5ImageOp.Offset) != 0
            ? [Offset(offsetX, offsetY), F(U), F(V), F(W)]
            : [F(U), F(V), F(W)];
        Assert.True(Gen5ImageFixtures.TryCompile(opcode, Gen5ImageFixtures.ImageType3D, out var shader, out var error,
            addressValues: address, storeResults: true, dmask: dmask), error);
        Assert.DoesNotContain(".gather(", shader!.Source, StringComparison.Ordinal);
        if (!DeviceGate())
        {
            return;
        }

        var result = Execute(shader, null);
        var component = (uint)System.Numerics.BitOperations.TrailingZeroCount(dmask);
        var footprint = Footprint(offsetX, offsetY);
        for (var texel = 0; texel < 4; texel++)
        {
            Assert.Equal(Value(footprint[texel].X, footprint[texel].Y, footprint[texel].Z) + component * 1000, Word(result, texel));
        }
    }

    /// <summary>GATHER4_C on a colour volume tests each footprint texel's first channel with the S# function the
    /// shader reads at run time; the reference equals the (x0, y0) texel, so less, equal and greater split it.</summary>
    [Theory]
    [InlineData(1u)]
    [InlineData(3u)]
    [InlineData(4u)]
    [InlineData(6u)]
    public void AVolumeCompareGatherTestsEachTexelWithTheSamplerFunction(uint function)
    {
        var footprint = Footprint(0, 0);
        var reference = Value(footprint[3].X, footprint[3].Y, footprint[3].Z);
        byte[]? push = null;
        Assert.True(Gen5ImageFixtures.TryCompile("ImageGather4C", Gen5ImageFixtures.ImageType3D, out var shader, out var error,
            addressValues: [F(reference), F(U), F(V), F(W)], storeResults: true, dmask: 1,
            samplerWords: [function << 12, 0, 0, 0],
            inspect: (request, snapshot) =>
            {
                Assert.Equal(RuntimeDepthCompare.SamplerFunction, Assert.Single(request.Resources.Info.Images).EmulatedCompareFunction);
                push = MetalRuntimeDepthCompareTests.ShaderData(request, snapshot);
            }), error);
        if (!DeviceGate())
        {
            return;
        }

        var result = Execute(shader!, push);
        for (var texel = 0; texel < 4; texel++)
        {
            var passes = function switch
            {
                1 => reference < Value(footprint[texel].X, footprint[texel].Y, footprint[texel].Z),
                3 => reference <= Value(footprint[texel].X, footprint[texel].Y, footprint[texel].Z),
                4 => reference > Value(footprint[texel].X, footprint[texel].Y, footprint[texel].Z),
                _ => reference >= Value(footprint[texel].X, footprint[texel].Y, footprint[texel].Z),
            };
            Assert.Equal(passes ? 1f : 0f, Word(result, texel));
        }
    }

    // (x0, y1), (x1, y1), (x1, y0), (x0, y0) of slice floor(w * size), x0 = floor(u * size - 0.5) plus the offset,
    // each clamped to the volume as the clamp-to-edge sampler does.
    private static (uint X, uint Y, uint Z)[] Footprint(int offsetX, int offsetY)
    {
        var x0 = (int)MathF.Floor(U * Size - 0.5f) + offsetX;
        var y0 = (int)MathF.Floor(V * Size - 0.5f) + offsetY;
        var z = Clamp((int)MathF.Floor(W * Size));
        return [(Clamp(x0), Clamp(y0 + 1), z), (Clamp(x0 + 1), Clamp(y0 + 1), z), (Clamp(x0 + 1), Clamp(y0), z), (Clamp(x0), Clamp(y0), z)];
    }

    private byte[] Execute(Gen5MslShader shader, byte[]? push)
    {
        var floats = new float[Size * Size * Size * 4];
        for (uint z = 0; z < Size; z++)
        for (uint y = 0; y < Size; y++)
        for (uint x = 0; x < Size; x++)
        for (uint c = 0; c < 4; c++)
            floats[(((z * Size) + y) * Size + x) * 4 + c] = Value(x, y, z) + c * 1000;
        var bytes = new byte[floats.Length * 4];
        Buffer.BlockCopy(floats, 0, bytes, 0, bytes.Length);
        var texture = MetalNative.CreateFloatTexture(7, Size, Size, 1, Size, [bytes]); // MTLTextureType3D
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error + shader.Source);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
            push ?? new byte[PushData.ByteSize], shader.ArgumentLayout!, 1, out var result, out error,
            texture, MetalNative.CreatePointSampler()), error);
        output.WriteLine(string.Join(", ", Enumerable.Range(0, 4).Select(index => Word(result, index))));
        return result;
    }

    private bool DeviceGate()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Texture execution requires the exclusive Metal device gate.");
            return false;
        }

        Assert.True(MetalNative.IsAvailable, "The required gate needs a Metal device.");
        return true;
    }

    private static float Value(uint x, uint y, uint z) => z * 100 + y * 10 + x;

    private static uint Clamp(int value) => (uint)Math.Clamp(value, 0, (int)Size - 1);

    private static uint Offset(int x, int y) => ((uint)x & 0x3F) | (((uint)y & 0x3F) << 8);

    private static uint F(float value) => BitConverter.SingleToUInt32Bits(value);

    private static float Word(byte[] result, int index) =>
        BitConverter.UInt32BitsToSingle(BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(index * 4)));
}
