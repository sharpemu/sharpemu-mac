// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// DCC key 0x10: a detile with expansion equals a plain detile of a source whose every 256-byte block repeats its first
// element (upstream GpuTilerTests.Detile_WithBlockExpansionReadsEveryElementAsItsBlocksFirst). Both detiling kernels do
// it, on their fast and their masked paths.
public sealed partial class MetalImageTransferTests
{
    internal static byte[] FirstElements(ReadOnlySpan<byte> bytes, uint bytesPerElement)
    {
        var expanded = new byte[bytes.Length];
        for (var index = 0; index < expanded.Length; index++)
        {
            expanded[index] = bytes[(index & ~255) + (index % (int)bytesPerElement)];
        }

        return expanded;
    }

    [Fact]
    public void ADetileWithExpansionReadsEveryElementAsItsBlocksFirst()
    {
        if (!RequireDevice()) return;
        using var harness = new MetalTransferHarness(Device.Value);
        var failures = new List<string>();
        var expandable = new HashSet<(TileBlockKind, uint)>();
        foreach (var tilerCase in MetalTilerCases.All())
        {
            if (!MetalTiler.CanExpandBlocks(tilerCase.Transfer))
            {
                // A tail level, or a tile smaller than the block a key describes.
                Assert.True(tilerCase.Transfer.Tail || tilerCase.Block.BlockSize < 256, tilerCase.Name);
                continue;
            }

            // A pitch of whole dwords takes the dword-wide path of the small elements, the other one the masked atomics.
            foreach (var pitch in new[] { tilerCase.Transfer.Pitch, (tilerCase.Transfer.Width + 7) / 8 * 8 })
            {
                var expanding = tilerCase.Transfer with
                {
                    Pitch = pitch,
                    LinearSize = (ulong)pitch * tilerCase.Transfer.BytesPerElement * tilerCase.Transfer.Height * tilerCase.Transfer.Depth,
                    ExpandBlocks = true,
                };
                // The same blocks again without expansion, in one batch: the mask belongs to the transfer.
                var second = (expanding.LinearSize + 15) & ~15UL;
                var plain = expanding with { LinearOffset = second, ExpandBlocks = false };
                var linearSize = second + ((plain.LinearSize + 3) & ~3UL);
                var expected = new byte[linearSize];
                MetalTileOracle.Transfer(expected, FirstElements(tilerCase.Tiled, expanding.BytesPerElement), expanding, toTiled: false);
                MetalTileOracle.Transfer(expected, tilerCase.Tiled, plain, toTiled: false);

                var detiled = harness.Buffer(linearSize);
                harness.Begin();
                var encoder = harness.Tiler.BeginCompute(harness);
                harness.Tiler.EncodeDetile(encoder,
                    new MetalBufferSpan(harness.Buffer(tilerCase.Tiled), 0, (ulong)tilerCase.Tiled.Length),
                    new MetalBufferSpan(detiled, 0, linearSize), [expanding, plain]);
                MetalTiler.EndEncoding(encoder);
                harness.Submit();
                if (!harness.Read(detiled, 0, linearSize).AsSpan().SequenceEqual(expected))
                {
                    failures.Add($"{tilerCase.Name}/pitch={pitch}");
                }

                expandable.Add((expanding.Kind, expanding.BytesPerElement));
            }
        }

        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
        // Every element size of the only tiling a compressed colour surface has.
        for (uint bytes = 1; bytes <= 16; bytes *= 2)
        {
            Assert.Contains((TileBlockKind.RenderTarget64KB, bytes), expandable);
        }
    }

    // The upload with expansion: in one pass into the texture, through staging for a format no kernel may write (sRGB),
    // and refused, with nothing encoded, for a chain whose tail levels do not start on a 256-byte block.
    [Theory]
    [InlineData("rgba8 srgb render target")]
    [MemberData(nameof(TextureTileCases))]
    [MemberData(nameof(SubDwordTextureTileCases))]
    public void AnExpandedUploadPutsEveryBlocksFirstElementIntoTheTexture(string name)
    {
        if (!RequireDevice()) return;
        using var harness = new MetalTransferHarness(Device.Value);
        var staged = name == "rgba8 srgb render target";
        var description = staged
            ? Color2D(GuestPixelFormat.Bits8_8_8_8Srgb, GpuFormat.R8G8B8A8Srgb, 192, 96, 1, 2, GuestTileMode.RenderTarget)
            : TextureTileCase(name);
        var guest = BuildGuest(description, 92, out var linear);
        var (_, copies, tiles, element) = BuildLayout(description);
        var texture = harness.Texture(harness.Transfer.ShapeFor(description));
        var range = new SubresourceRange(0, description.Resources.Levels, 0, description.Resources.Layers);

        harness.Begin();
        var encoded = harness.Transfer.TryEncodeExpandedBlocks(harness, description, range,
            new MetalGuestRange(harness.Buffer(guest), 0, description.Data.Size, 0), texture, 0, description.Data.Size);
        Assert.Equal(!tiles.Exists(static tile => tile.Tail), encoded);
        if (!encoded)
        {
            Assert.Equal(0, harness.EncodersStarted);
            harness.Submit();
            return;
        }

        harness.Submit();
        Assert.Equal(staged, harness.Tiler.StagingBufferCount != 0);
        var expected = new byte[linear.Length];
        var source = FirstElements(guest, description.BytesPerBlock);
        foreach (var transfer in tiles)
        {
            MetalTileOracle.Transfer(expected, source, transfer, toTiled: false);
        }

        var readback = harness.Buffer((ulong)linear.Length);
        harness.Begin();
        var blit = harness.Tiler.BeginBlit(harness);
        foreach (var copy in copies)
        {
            var rowBytes = RowBytesOf(copy, element);
            MetalNative.SendCopyTextureToBufferOptions(blit, SelCopyTextureToBuffer,
                texture, copy.Slice, copy.Level, default,
                new MtlSize { Width = copy.Width, Height = copy.Height, Depth = 1 },
                readback, (nuint)copy.BufferOffset, (nuint)rowBytes, (nuint)(rowBytes * copy.Height),
                (nuint)MtlBlitOption.None);
        }

        MetalTiler.EndEncoding(blit);
        harness.Submit();
        AssertLiveTexelsEqual(copies, element, expected, harness.Read(readback, 0, (ulong)linear.Length), name);

        // The flag stays with that upload: the same description uploads plainly next.
        harness.Begin();
        Assert.True(harness.Transfer.EncodeGuestToTexture(harness, description, range,
            new MetalGuestRange(harness.Buffer(guest), 0, description.Data.Size, 0), default, texture, 0, description.Data.Size));
        var stored = harness.Buffer(description.Data.Size);
        Assert.True(harness.Transfer.EncodeTextureToGuest(harness, description, range, texture,
            new MetalGuestRange(stored, 0, description.Data.Size, 0), default, 0, description.Data.Size));
        harness.Submit();
        Assert.Equal(guest, harness.Read(stored, 0, description.Data.Size));
    }

    // No linear surface, depth plane or volume has blocks to expand.
    [Fact]
    public void AnExpandedUploadOfALinearSurfaceIsRefused()
    {
        if (!RequireDevice()) return;
        using var harness = new MetalTransferHarness(Device.Value);
        var description = Color2D(GuestPixelFormat.Bits8_8_8_8UNorm, GpuFormat.R8G8B8A8Unorm, 64, 64, 1, 1, GuestTileMode.Linear);
        var texture = harness.Texture(harness.Transfer.ShapeFor(description));
        harness.Begin();
        Assert.False(harness.Transfer.TryEncodeExpandedBlocks(harness, description, new SubresourceRange(0, 1, 0, 1),
            new MetalGuestRange(harness.Buffer(BuildGuest(description, 5)), 0, description.Data.Size, 0), texture, 0,
            description.Data.Size));
        Assert.Equal(0, harness.EncodersStarted);
        harness.Submit();
    }
}
