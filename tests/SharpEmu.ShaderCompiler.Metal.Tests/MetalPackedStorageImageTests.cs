// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A packed 16-bit UNORM storage image (5_6_5, 5_5_5_1, 1_5_5_5, 4_4_4_4) runs on the device as the image cache binds it: its
/// packed texture (created with the cache's usage) viewed as R16Uint, which Metal can write where the packed formats
/// cannot. The translated store packs the guest's channels into the 16-bit word with the layout and rounding of
/// upstream's Gen5SpirvTranslator (40d6eee47e); each case is checked against the word computed here from the guest
/// format. (An IMAGE_LOAD is a sampled access in the shared resource model, MemoryAccessInfo.ImageClass, so it reads the
/// packed texture through its own format, not this view.)
/// </summary>
public sealed class MetalPackedStorageImageTests(ITestOutputHelper output)
{
    private const uint Width = 4;
    private const uint R16Uint = 23;
    private const ushort Untouched = 0xFEED;

    // Channels with a rounding midpoint (0.5 of 1-bit alpha), clamping on both sides and an inexact product.
    private static readonly float[] Channels = [0.3f, 0.5f, 1.5f, -0.25f];
    private static readonly float[] OtherChannels = [0.9f, 0.04f, 0.51f, 0.7f];
    // 0.5 in a 1-bit field is an exact tie (upstream 3b5896ee4 SpirvNormalized.Encode: 0, ties to even; half away gave
    // 1); NaN encodes 0; 0x3D46_318C is the float just below the 5-bit midpoint 1.5 / 31, whose float product rounds up
    // onto the midpoint.
    private static readonly float[] Halves = [0.5f, 0.5f, 0.5f, 0.5f];
    private static readonly float[] Midpoints = [float.NaN, BitConverter.UInt32BitsToSingle(0x3D46_318Cu), 1f, 0.5f];

    [Theory]
    [InlineData(GuestImageFormat.Format5x6x5Unorm, 40u)]
    [InlineData(GuestImageFormat.Format5x3x1Unorm, 41u)]
    [InlineData(GuestImageFormat.Format5x3x1Unorm, 43u)]
    [InlineData(GuestImageFormat.Format1x5x3Unorm, 41u)]
    [InlineData(GuestImageFormat.Format4x4Unorm, 42u)]
    public void AStoreWritesTheGuestWordThroughTheUintView(uint format, uint packedPixelFormat)
    {
        foreach (var channels in new[] { Channels, OtherChannels, Halves, Midpoints })
        {
            Assert.True(
                Gen5ImageFixtures.TryCompile(
                    "ImageStore",
                    Gen5ImageFixtures.ImageType2D,
                    out var shader,
                    out var error,
                    unifiedFormat: format,
                    addressValues: [1, 0],
                    storeValues: channels.Select(BitConverter.SingleToUInt32Bits).ToArray()),
                error);
            Assert.Contains("texture2d<uint, access::write>", shader!.Source, StringComparison.Ordinal);
            if (!RequireDevice())
            {
                return;
            }

            var texture = PackedTexture(packedPixelFormat, [Untouched, Untouched, Untouched, Untouched]);
            Run(shader, MetalNative.NewView(texture, R16Uint));

            ushort[] expected = [Untouched, Pack(format, channels), Untouched, Untouched];
            Assert.Equal(expected, Words(texture));
        }
    }

    // The guest layout of each format (Gen5SpirvTranslator.TryGetPackedImageConversion since 3b5896ee4, first component
    // in the low bits; GuestSurfaceFormats views 5_5_5_1 as A1R5G5B5/BGRA and 1_5_5_5, 4_4_4_4 as R5G5B5A1, R4G4B4A4/ABGR):
    // bits and first bit per channel.
    private static (uint[] Bits, uint[] Offsets) Layout(uint format) => format switch
    {
        GuestImageFormat.Format5x6x5Unorm => ([5, 6, 5], [0, 5, 11]),
        GuestImageFormat.Format5x3x1Unorm => ([5, 5, 5, 1], [0, 5, 10, 15]),
        GuestImageFormat.Format1x5x3Unorm => ([1, 5, 5, 5], [0, 1, 6, 11]),
        GuestImageFormat.Format4x4Unorm => ([4, 4, 4, 4], [0, 4, 8, 12]),
        _ => throw new ArgumentOutOfRangeException(nameof(format)),
    };

    // clamp(x, 0, 1) * max rounded once on the exact product, ties to even, NaN 0 (upstream SpirvNormalized.Encode since
    // 3b5896ee4; the product of a float and a 6-bit integer is exact in a double).
    private static ushort Pack(uint format, float[] channels)
    {
        var (bits, offsets) = Layout(format);
        var word = 0u;
        for (var component = 0; component < bits.Length; component++)
        {
            var maximum = (double)((1u << (int)bits[component]) - 1u);
            var value = float.IsNaN(channels[component]) ? 0.0 : Math.Clamp((double)channels[component], 0.0, 1.0);
            word |= (uint)Math.Round(value * maximum, MidpointRounding.ToEven) << (int)offsets[component];
        }

        return (ushort)word;
    }

    private static nint PackedTexture(uint pixelFormat, ushort[] words)
    {
        var bytes = new byte[Width * 2];
        for (var index = 0; index < words.Length; index++)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(index * 2), words[index]);
        }

        return MetalNative.CreateTexture(pixelFormat, Width, 1, 2, bytes, MetalNative.CacheUsage);
    }

    private static ushort[] Words(nint texture)
    {
        var bytes = MetalNative.ReadRawTexture(texture, Width, 1, 2);
        return Enumerable.Range(0, (int)Width).Select(index => BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(index * 2))).ToArray();
    }

    private static byte[] Run(Gen5MslShader shader, nint view)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), $"{error}\n{shader.Source}");
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
                new byte[PushData.ByteSize], shader.ArgumentLayout!, 1, out var result, out error, view),
            error);
        return result;
    }

    private bool RequireDevice()
    {
        if (MetalNative.IsAvailable) return true;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "The required gate cannot run the packed storage image test without a Metal device.");
        output.WriteLine("No Metal device on this host; the packed storage image test skipped.");
        return false;
    }
}
