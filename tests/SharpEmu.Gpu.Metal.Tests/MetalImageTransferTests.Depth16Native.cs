// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// Upstream B5-17 widens D16 to the 32-bit depth plane (CopyDepth16); Metal keeps a stencil-less D16 image as its own
// Depth16Unorm texture, and only a D16 with a stencil plane (no 16-bit combined format) takes Depth32FloatStencil8.
public sealed partial class MetalImageTransferTests
{
    [Theory]
    [InlineData(false, (uint)MtlPixelFormat.Depth16Unorm)]
    [InlineData(true, (uint)MtlPixelFormat.Depth32FloatStencil8)]
    public void AD16DepthImageKeepsItsNativeTextureUnlessItCarriesStencil(bool stencil, uint expected)
    {
        using var transfer = new MetalImageTransfer(RequireDevice() ? Device.Value : CreateHeadlessDevice());
        var shape = transfer.ShapeFor(Depth(GuestDepthFormat.Z16, stencil, 64, 64, 1));
        Assert.Equal((ulong)expected, shape.PixelFormat);
    }

    [Fact]
    public void AD16SampledAsColorOverTheSameBytesIsNotWidened()
    {
        using var transfer = new MetalImageTransfer(RequireDevice() ? Device.Value : CreateHeadlessDevice());
        var shape = transfer.ShapeFor(Color2D(GuestPixelFormat.Bits16UNorm, GpuFormat.D16Unorm, 64, 64, 1, 1, GuestTileMode.Depth));
        Assert.Equal((ulong)MtlPixelFormat.Depth16Unorm, shape.PixelFormat);
    }
}
