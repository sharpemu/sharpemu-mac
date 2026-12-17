// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// Upstream 458c18e18 (B5-14): the mip tail of every array layer is its own block, not only the tail of a single layer
// chain. Metal places the tail levels per slice in the tiler and keeps no merged block image, so what has to hold is that
// the tail levels of layer N (N > 0) land in slice N: every (slice, level) of a layered full chain, block-compressed or
// small, must read back from the texture exactly as the oracle tiles it, the tail levels of the later layers included.
public sealed partial class MetalImageTransferTests
{
    public static TheoryData<string> LayerTailCases => new()
    {
        "bc1 4kb 7 mips 3 layers",
        "bc1 64kb 7 mips 3 layers",
        "bc3 64kb 7 mips 2 layers",
        "bc7 4kb 6 mips 4 layers",
        "rgba8 4kb 7 mips 3 layers",
        "rgba8 64kb 7 mips 3 layers",
        "r8 64kb 7 mips 2 layers",
    };

    private static ImageDescription LayerTailCase(string name) => name switch
    {
        "bc1 4kb 7 mips 3 layers" => Color2D(GuestPixelFormat.Bc1UNorm, GpuFormat.BC1RgbaUnormBlock, 64, 64, 7, 3, GuestTileMode.Standard4KB),
        "bc1 64kb 7 mips 3 layers" => Color2D(GuestPixelFormat.Bc1UNorm, GpuFormat.BC1RgbaUnormBlock, 64, 64, 7, 3, GuestTileMode.Standard64KB),
        "bc3 64kb 7 mips 2 layers" => Color2D(GuestPixelFormat.Bc3UNorm, GpuFormat.BC3UnormBlock, 64, 64, 7, 2, GuestTileMode.Standard64KB),
        "bc7 4kb 6 mips 4 layers" => Color2D(GuestPixelFormat.Bc7UNorm, GpuFormat.BC7UnormBlock, 32, 32, 6, 4, GuestTileMode.Standard4KB),
        "rgba8 4kb 7 mips 3 layers" => Color2D(GuestPixelFormat.Bits8_8_8_8UNorm, GpuFormat.R8G8B8A8Unorm, 64, 64, 7, 3, GuestTileMode.Standard4KB),
        "rgba8 64kb 7 mips 3 layers" => Color2D(GuestPixelFormat.Bits8_8_8_8UNorm, GpuFormat.R8G8B8A8Unorm, 64, 64, 7, 3, GuestTileMode.Standard64KB),
        "r8 64kb 7 mips 2 layers" => Color2D(GuestPixelFormat.Bits8UNorm, GpuFormat.R8Unorm, 64, 64, 7, 2, GuestTileMode.Standard64KB),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    [Theory]
    [MemberData(nameof(LayerTailCases))]
    public void TheMipTailLevelsOfEveryLayerReadBackFromTheirOwnSlice(string name)
    {
        if (!RequireDevice()) return;
        using var harness = new MetalTransferHarness(Device.Value);
        var description = LayerTailCase(name);
        var guest = BuildGuest(description, 311 + (uint)name.Length, out var linear);
        var (_, copies, tiles, element) = BuildLayout(description);
        Assert.True(tiles.Exists(tile => tile.Tail), $"{name}: the chain never reaches a mip tail");
        var texture = harness.Texture(harness.Transfer.ShapeFor(description));
        var range = new SubresourceRange(0, description.Resources.Levels, 0, description.Resources.Layers);

        harness.Begin();
        Assert.True(harness.Transfer.EncodeGuestToTexture(harness, description, range,
            new MetalGuestRange(harness.Buffer(guest), 0, description.Data.Size, 0), default, texture, 0, description.Data.Size));
        harness.Submit();

        var lastLevel = description.Resources.Levels - 1;
        var comparedLaterLayerTail = 0;
        foreach (var copy in copies)
        {
            var actual = ReadSubresource(harness, texture, copy.Slice, copy.Level, copy.Width, copy.Height, element);
            var rowTexels = copy.BufferRowLength != 0 ? copy.BufferRowLength : copy.Width;
            var rowBytes = (int)((ulong)Math.Max((rowTexels + element.TexelWidth - 1) / element.TexelWidth, 1) * element.Bytes);
            var liveBytes = (int)((ulong)Math.Max((copy.Width + element.TexelWidth - 1) / element.TexelWidth, 1) * element.Bytes);
            var rows = (int)Math.Max((copy.Height + element.TexelHeight - 1) / element.TexelHeight, 1);
            for (var row = 0; row < rows; row++)
            {
                var expected = linear.AsSpan((int)copy.BufferOffset + (row * rowBytes), liveBytes);
                Assert.True(expected.SequenceEqual(actual.AsSpan(row * liveBytes, liveBytes)),
                    $"{name}: slice={copy.Slice} level={copy.Level} row={row} differs from the oracle");
            }

            if (copy.Slice > 0 && copy.Level >= lastLevel - 2)
            {
                comparedLaterLayerTail++;
            }
        }

        Assert.True(comparedLaterLayerTail >= 3, $"{name}: only {comparedLaterLayerTail} tail subresources of later layers were compared");
        output.WriteLine($"{name}: {copies.Count} subresources matched the oracle, {comparedLaterLayerTail} of them tail levels of layers > 0");
    }
}
