// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// GPU time of the transfers Demon's Souls spends its frame on, printed for a profile
// read-out; nothing is asserted beyond the transfer completing.
public sealed partial class MetalImageTransferTests
{

    private static ImageDescription TimingCase(uint which) => which switch
    {
        0 => Depth(GuestDepthFormat.Z32Float, false, 1024, 1024, 4),
        1 => Color2D(GuestPixelFormat.Bits16_16_16_16Float, GpuFormat.R16G16B16A16Sfloat, 1280, 720, 1, 1, GuestTileMode.RenderTarget),
        2 => Color2D(GuestPixelFormat.Bits16_16_16_16Float, GpuFormat.R16G16B16A16Sfloat, 3840, 2160, 1, 1, GuestTileMode.RenderTarget),
        3 => Color2D(GuestPixelFormat.Bits32Float, GpuFormat.R32Sfloat, 2560, 1440, 1, 1, GuestTileMode.Depth),
        4 => Color2D(GuestPixelFormat.Bc7UNorm, GpuFormat.BC7UnormBlock, 2048, 2048, 12, 1, GuestTileMode.Standard64KB),
        5 => Color2D(GuestPixelFormat.Bits8_8_8_8Srgb, GpuFormat.R8G8B8A8Srgb, 2048, 2048, 12, 1, GuestTileMode.Standard64KB),
        6 => Color2D(GuestPixelFormat.Bits8UNorm, GpuFormat.R8Unorm, 2048, 2048, 12, 1, GuestTileMode.Standard64KB),
        7 => Color2D(GuestPixelFormat.Bits8_8_8_8UNorm, GpuFormat.R8G8B8A8Unorm, 2048, 2048, 12, 1, GuestTileMode.Standard64KB),
        _ => Color2D(GuestPixelFormat.Bits8_8_8_8UNorm, GpuFormat.R8G8B8A8Unorm, 256, 256, 9, 1, GuestTileMode.Standard64KB),
    };

    [Theory]
    [InlineData("depth 1024x1024x4", 0u)]
    [InlineData("rgba16f 1280x720 RT", 1u)]
    [InlineData("rgba16f 3840x2160 RT", 2u)]
    [InlineData("r32f 2560x1440 depth-tiled", 3u)]
    [InlineData("bc7 2048x2048 12 mips 64KB", 4u)]
    [InlineData("rgba8 srgb 2048x2048 12 mips 64KB", 5u)]
    [InlineData("r8 2048x2048 12 mips 64KB", 6u)]
    [InlineData("rgba8 2048x2048 12 mips 64KB", 7u)]
    public void TransferGpuTime(string label, uint which)
    {
        if (!RequireDevice()) return;
        using var harness = new MetalTransferHarness(Device.Value);
        var description = TimingCase(which);
        var layers = description.Resources.Layers;
        var size = description.Data.Size;
        var guest = harness.Buffer(size);
        var texture = harness.Texture(harness.Transfer.ShapeFor(description));
        var range = new SubresourceRange(0, description.Resources.Levels, 0, layers);
        double bestUp = double.MaxValue, bestDown = double.MaxValue;
        int encodersUp = 0, encodersDown = 0;
        for (var rep = 0; rep < 5; rep++)
        {
            harness.Begin();
            var buffer = harness.CommandBuffer;
            var before = harness.EncodersStarted;
            harness.Transfer.EncodeGuestToTexture(harness, description, range,
                new MetalGuestRange(guest, 0, size, 0), default, texture, 0, size);
            encodersUp = harness.EncodersStarted - before;
            buffer.Retain();
            harness.Submit();
            bestUp = Math.Min(bestUp, buffer.GpuEndTime() - buffer.GpuStartTime());
            buffer.Release();

            harness.Begin();
            buffer = harness.CommandBuffer;
            before = harness.EncodersStarted;
            harness.Transfer.EncodeTextureToGuest(harness, description, range, texture,
                new MetalGuestRange(guest, 0, size, 0), default, 0, size);
            encodersDown = harness.EncodersStarted - before;
            buffer.Retain();
            harness.Submit();
            bestDown = Math.Min(bestDown, buffer.GpuEndTime() - buffer.GpuStartTime());
            buffer.Release();
        }

        output.WriteLine(
            $"TIMING {label}: bytes=0x{size:x} upload={bestUp * 1000:F3} ms ({encodersUp} encoders) " +
            $"writeback={bestDown * 1000:F3} ms ({encodersDown} encoders)");
    }

    // The CPU side of one transfer: what encoding it costs the thread that records it,
    // as the median of batches of uploads and writebacks into one command buffer.
    [Theory]
    [InlineData("rgba16f 1280x720 RT", 1u, false)]
    [InlineData("rgba16f 1280x720 RT", 1u, true)]
    [InlineData("rgba8 256x256 9 mips 64KB", 8u, false)]
    [InlineData("rgba8 256x256 9 mips 64KB", 8u, true)]
    [InlineData("r8 2048x2048 12 mips 64KB", 6u, false)]
    [InlineData("r8 2048x2048 12 mips 64KB", 6u, true)]
    public void TransferCpuTime(string label, uint which, bool cached)
    {
        if (!RequireDevice()) return;
        using var harness = new MetalTransferHarness(Device.Value);
        var description = TimingCase(which);
        var size = description.Data.Size;
        var guest = harness.Buffer(size);
        var texture = harness.Texture(harness.Transfer.ShapeFor(description));
        if (cached) MetalTileViews.Reference(texture);
        try
        {
            var range = new SubresourceRange(0, description.Resources.Levels, 0, description.Resources.Layers);
            const int Batch = 32;
            var up = new List<double>();
            var down = new List<double>();
            for (var rep = 0; rep < 12; rep++)
            {
                harness.Begin();
                var watch = Stopwatch.StartNew();
                for (var index = 0; index < Batch; index++)
                {
                    harness.Transfer.EncodeGuestToTexture(harness, description, range,
                        new MetalGuestRange(guest, 0, size, 0), default, texture, 0, size);
                }

                up.Add(watch.Elapsed.TotalMicroseconds / Batch);
                watch.Restart();
                for (var index = 0; index < Batch; index++)
                {
                    harness.Transfer.EncodeTextureToGuest(harness, description, range, texture,
                        new MetalGuestRange(guest, 0, size, 0), default, 0, size);
                }

                down.Add(watch.Elapsed.TotalMicroseconds / Batch);
                harness.Submit();
            }

            // The first batches pay for pipeline builds and tier-up.
            up = up.Skip(4).Order().ToList();
            down = down.Skip(4).Order().ToList();
            output.WriteLine(
                $"CPUTIME {label} cached={cached}: upload={up[up.Count / 2]:F2} us writeback={down[down.Count / 2]:F2} us per transfer " +
                $"(min {up[0]:F2} / {down[0]:F2})");
        }
        finally
        {
            if (cached) MetalTileViews.Unreference(texture);
        }
    }
}

// GPU time of an alias transition fused on the device against the guest-memory round trip
// it replaces (a retile of the source out, a detile into the alias), for the shapes the
// fused path takes. Printed, with the fused result checked against the round trip's.
public sealed partial class MetalImageTransferTests
{
    [Theory]
    [InlineData("rgba16f 1920x1080 RT -> rg32ui view (blit)", 0u)]
    [InlineData("rgba16f 1920x1088 64KB_S -> RT (gather)", 1u)]
    [InlineData("rgba8 2048x1024 64KB_S -> rgba16f 1024x1024 RT (gather)", 2u)]
    public void AliasTransitionGpuTime(string label, uint which)
    {
        if (!RequireDevice()) return;
        using var harness = new MetalTransferHarness(Device.Value);
        var (source, target) = which switch
        {
            0 => (Color2D(GuestPixelFormat.Bits16_16_16_16Float, GpuFormat.R16G16B16A16Sfloat, 1920, 1080, 1, 1, GuestTileMode.RenderTarget),
                  Color2D(GuestPixelFormat.Bits16_16_16_16Float, GpuFormat.R32G32Uint, 1920, 1080, 1, 1, GuestTileMode.RenderTarget)),
            1 => (AliasDescription(GuestTileMode.Standard64KB, 1920, 1088, 8), AliasDescription(GuestTileMode.RenderTarget, 1920, 1088, 8)),
            _ => (AliasDescription(GuestTileMode.Standard64KB, 2048, 1024, 4), AliasDescription(GuestTileMode.RenderTarget, 1024, 1024, 8)),
        };
        Assert.Equal(source.Data.Size, target.Data.Size);
        var size = source.Data.Size;
        var guest = harness.Buffer(BuildGuest(source, 41));
        var from = harness.Texture(harness.Transfer.ShapeFor(source));
        var fused = harness.Texture(harness.Transfer.ShapeFor(target));
        var roundTrip = harness.Texture(harness.Transfer.ShapeFor(target));
        harness.Begin();
        Assert.True(harness.Transfer.EncodeGuestToTexture(harness, source, SubresourceRange.First,
            new MetalGuestRange(guest, 0, size, 0), default, from, 0, size));
        harness.Submit();
        var published = harness.Buffer(size);
        double bestFused = double.MaxValue, bestRoundTrip = double.MaxValue;
        for (var rep = 0; rep < 5; rep++)
        {
            harness.Begin();
            var buffer = harness.CommandBuffer;
            Assert.True(harness.Transfer.TryEncodeFusedAlias(harness, source, from, target, fused, out var refusal), refusal);
            buffer.Retain();
            harness.Submit();
            bestFused = Math.Min(bestFused, buffer.GpuEndTime() - buffer.GpuStartTime());
            buffer.Release();

            harness.Begin();
            buffer = harness.CommandBuffer;
            Assert.True(harness.Transfer.EncodeTextureToGuest(harness, source, SubresourceRange.First, from,
                new MetalGuestRange(published, 0, size, 0), default, 0, size));
            Assert.True(harness.Transfer.EncodeGuestToTexture(harness, target, SubresourceRange.First,
                new MetalGuestRange(published, 0, size, 0), default, roundTrip, 0, size));
            buffer.Retain();
            harness.Submit();
            bestRoundTrip = Math.Min(bestRoundTrip, buffer.GpuEndTime() - buffer.GpuStartTime());
            buffer.Release();
        }

        Assert.Equal(ReadTexels(harness, target, roundTrip), ReadTexels(harness, target, fused));
        output.WriteLine($"TIMING alias {label}: bytes=0x{size:x} fused={bestFused * 1000:F3} ms round-trip={bestRoundTrip * 1000:F3} ms");
    }
}
