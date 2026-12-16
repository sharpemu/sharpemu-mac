// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The XOR tile modes (TLOU Part I: Display4KBXor 0x16, Display64KBXor 0x1a, Standard4KBXor 0x15 and its thick volume
// kind) and the image's pipe-bank XOR, over whole images: every level, layer and slab of the layout the shared
// TileGeometry defines, detiled and retiled on the GPU and compared with the CPU twin byte for byte.
public sealed partial class MetalImageTransferTests
{
    private static ImageDescription XorVolume(
        GuestPixelFormat guestFormat, GpuFormat hostFormat, uint width, uint height, uint depth, uint levels, uint pipeBankXor)
    {
        const GuestTileMode tile = GuestTileMode.Standard4KBXor;
        var size = TileGeometry.TextureTotalSize(guestFormat, width, height, depth, levels, tile, volume: true);
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(GuestAddress, size.Size);
        description.GuestFormat = guestFormat;
        description.PixelFormat = hostFormat;
        description.Type = GuestImageType.Color3D;
        description.Extent = new GpuExtent3D(width, height, depth);
        description.Resources = new SubresourceCount(levels, 1);
        description.Pitch = TileGeometry.TexturePitch(guestFormat, width, tile);
        description.BytesPerBlock = GuestPixelFormats.BytesPerElement(guestFormat);
        description.TileMode = tile;
        description.PipeBankXor = pipeBankXor;
        return description;
    }

    public static TheoryData<string> XorImageCases => new()
    {
        "display 4kb rgba8 3 layers 5 mips pbx 0x900",
        "display 4kb r8 7 mips",
        "display 64kb rg16 2 layers 4 mips pbx 0xc300",
        "display 64kb rgba32f pbx 0x100",
        "standard 4kb rgba16 2 layers full chain pbx 0xe00",
        "standard 4kb r16 300x10",
        "standard 4kb volume rgba8 40x24x20 3 mips pbx 0x400",
        "standard 4kb volume r8 33x17x35 pbx 0xf00",
        "standard 4kb volume rgba32f 12x12x12 2 mips",
        "standard 256b rgba8 2 layers",
    };

    private static ImageDescription XorImageCase(string name) => name switch
    {
        "display 4kb rgba8 3 layers 5 mips pbx 0x900" => Color2D(GuestPixelFormat.Bits8_8_8_8UNorm, GpuFormat.R8G8B8A8Unorm,
            100, 60, 5, 3, GuestTileMode.Display4KBXor, 0x900),
        "display 4kb r8 7 mips" => Color2D(GuestPixelFormat.Bits8UNorm, GpuFormat.R8Unorm,
            128, 96, 7, 1, GuestTileMode.Display4KBXor),
        "display 64kb rg16 2 layers 4 mips pbx 0xc300" => Color2D(GuestPixelFormat.Bits16_16UNorm, GpuFormat.R16G16Unorm,
            300, 170, 4, 2, GuestTileMode.Display64KBXor, 0xc300),
        "display 64kb rgba32f pbx 0x100" => Color2D(GuestPixelFormat.Bits32_32_32_32Float, GpuFormat.R32G32B32A32Sfloat,
            70, 40, 1, 1, GuestTileMode.Display64KBXor, 0x100),
        "standard 4kb rgba16 2 layers full chain pbx 0xe00" => Color2D(GuestPixelFormat.Bits16_16_16_16Float, GpuFormat.R16G16B16A16Sfloat,
            64, 32, 7, 2, GuestTileMode.Standard4KBXor, 0xe00),
        "standard 4kb r16 300x10" => Color2D(GuestPixelFormat.Bits16UNorm, GpuFormat.R16Unorm,
            300, 10, 1, 1, GuestTileMode.Standard4KBXor),
        "standard 4kb volume rgba8 40x24x20 3 mips pbx 0x400" => XorVolume(GuestPixelFormat.Bits8_8_8_8UNorm, GpuFormat.R8G8B8A8Unorm,
            40, 24, 20, 3, 0x400),
        "standard 4kb volume r8 33x17x35 pbx 0xf00" => XorVolume(GuestPixelFormat.Bits8UNorm, GpuFormat.R8Unorm,
            33, 17, 35, 1, 0xf00),
        "standard 4kb volume rgba32f 12x12x12 2 mips" => XorVolume(GuestPixelFormat.Bits32_32_32_32Float, GpuFormat.R32G32B32A32Sfloat,
            12, 12, 12, 2, 0),
        "standard 256b rgba8 2 layers" => Color2D(GuestPixelFormat.Bits8_8_8_8UNorm, GpuFormat.R8G8B8A8Unorm,
            48, 20, 1, 2, GuestTileMode.Standard256B),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    // Pure layout facts the kernels rely on: the XOR kinds are picked for these modes, every transfer carries the
    // image's pipe-bank XOR, a thin XOR layer rides in SurfaceZ and a thick slab names its first slice there.
    [Theory]
    [MemberData(nameof(XorImageCases))]
    public void XorImageLayoutsCarryThePipeBankXorAndTheirSurfaceZ(string name)
    {
        var description = XorImageCase(name);
        var (layout, _, tiles, _) = BuildLayout(description);
        var kind = layout.Surface.Texture.Block.Kind;
        var expectedKind = description.TileMode switch
        {
            GuestTileMode.Display4KBXor => TileBlockKind.Display4KBXor,
            GuestTileMode.Display64KBXor => TileBlockKind.Display64KBXor,
            GuestTileMode.Standard4KBXor => description.IsVolume ? TileBlockKind.Standard4KB3DXor : TileBlockKind.Standard4KBXor,
            _ => TileBlockKind.Standard256B,
        };
        Assert.Equal(expectedKind, kind);
        Assert.NotEmpty(tiles);
        foreach (var tile in tiles)
        {
            Assert.Equal(description.PipeBankXor, tile.PipeBankXor);
            if (kind == TileBlockKind.Standard4KB3DXor)
            {
                Assert.Equal(tile.Slice, tile.SurfaceZ);
                Assert.Equal(0u, tile.SurfaceZ % layout.Surface.Texture.Block.BlockDepth);
            }
            else if (kind != TileBlockKind.Standard256B)
            {
                Assert.Equal(tile.Slice, tile.SurfaceZ);
            }
        }
    }

    [Theory]
    [MemberData(nameof(XorImageCases))]
    public void XorImagesDetileAndRetileExactlyAsTheCpuGeometry(string name)
    {
        if (!RequireDevice()) return;
        using var harness = new MetalTransferHarness(Device.Value);
        var description = XorImageCase(name);
        var guest = BuildGuest(description, 131, out var linear);
        var (_, _, tiles, _) = BuildLayout(description);
        var guestSpan = (description.Data.Size + 3) & ~3UL;
        var linearSpan = ((ulong)linear.Length + 3) & ~3UL;
        var guestBuffer = harness.Buffer(Padded(guest, guestSpan));
        var detiled = harness.Buffer(new byte[linearSpan]);
        var retiled = harness.Buffer(new byte[guestSpan]);
        harness.Begin();
        var encoder = harness.Tiler.BeginCompute(harness);
        harness.Tiler.EncodeDetile(encoder,
            new MetalBufferSpan(guestBuffer, 0, guestSpan), new MetalBufferSpan(detiled, 0, linearSpan), tiles);
        MetalTiler.EndEncoding(encoder);
        harness.Submit();
        harness.Begin();
        encoder = harness.Tiler.BeginCompute(harness);
        harness.Tiler.EncodeTile(encoder,
            new MetalBufferSpan(linearBufferOf(harness, linear, linearSpan), 0, linearSpan),
            new MetalBufferSpan(retiled, 0, guestSpan), tiles);
        MetalTiler.EndEncoding(encoder);
        harness.Submit();

        // The CPU geometry's own detile of the guest bytes: only the live elements of each transfer, so row padding,
        // gaps between levels and the slack of a slice stride stay zero on both sides.
        var actual = harness.Read(detiled, 0, (ulong)linear.Length);
        var expected = new byte[linear.Length];
        foreach (var tile in tiles)
        {
            MetalTileOracle.Transfer(expected, guest, tile, toTiled: false);
        }

        Assert.True(actual.AsSpan().SequenceEqual(expected), $"{name}: the GPU detile differs from the CPU geometry");
        Assert.True(harness.Read(retiled, 0, description.Data.Size).AsSpan().SequenceEqual(guest),
            $"{name}: the GPU retile differs from the CPU geometry");
        output.WriteLine($"{name}: {tiles.Count} transfers, 0x{description.Data.Size:x} guest bytes matched");

        static nint linearBufferOf(MetalTransferHarness harness, byte[] bytes, ulong span) => harness.Buffer(Padded(bytes, span));
    }

    // Through the texture too: upload, writeback, the guest bytes come back exactly (both tiler paths, staged and
    // one-pass, take the pipe-bank XOR).
    [Theory]
    [MemberData(nameof(XorImageCases))]
    public void XorImagesRoundTripThroughTheirTexture(string name)
    {
        if (!RequireDevice()) return;
        using var harness = new MetalTransferHarness(Device.Value);
        RoundTrip(harness, XorImageCase(name), 137, name);
    }

    // A pipe-bank XOR that is not a 256-byte multiple inside the block is no address the GPU forms: refused loudly.
    [Fact]
    public void AMisalignedPipeBankXorIsRefused()
    {
        if (!RequireDevice()) return;
        using var harness = new MetalTransferHarness(Device.Value);
        var tilerCase = MetalTilerCases.Create(TileBlockKind.Display4KBXor, 4, MetalTilerCases.Shape.Blocks, 5)!;
        foreach (var bad in new[] { 0x40u, 0x1000u })
        {
            var transfer = tilerCase.Transfer;
            transfer.PipeBankXor = bad;
            var span = (transfer.TiledSize + 3) & ~3UL;
            var linearSpan = (transfer.LinearSize + 3) & ~3UL;
            var tiled = harness.Buffer(span);
            var linear = harness.Buffer(linearSpan);
            harness.Begin();
            var encoder = harness.Tiler.BeginCompute(harness);
            try
            {
                // Speculatively turns the fail-fast into an exception this test can catch.
                var error = Assert.ThrowsAny<Exception>(() => GpuFatal.Speculatively(() =>
                {
                    harness.Tiler.EncodeDetile(encoder,
                        new MetalBufferSpan(tiled, 0, span), new MetalBufferSpan(linear, 0, linearSpan), [transfer]);
                    return 0;
                }));
                Assert.Contains("pipe-bank XOR", error.Message);
            }
            finally
            {
                MetalTiler.EndEncoding(encoder);
                harness.Submit();
            }
        }
    }

    private static byte[] Padded(byte[] bytes, ulong span)
    {
        if ((ulong)bytes.Length == span)
        {
            return bytes;
        }

        var padded = new byte[span];
        bytes.CopyTo(padded, 0);
        return padded;
    }
}
