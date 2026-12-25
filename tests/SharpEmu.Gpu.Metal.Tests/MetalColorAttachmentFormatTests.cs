// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// IImageFormatSupport.SupportsColorAttachment on Metal (upstream #1239): the shared executor picks a
/// packed proxy for a format answered no, and Metal draws no proxy, so every format a guest render
/// target can resolve to must be a Metal colour attachment as it is.
/// </summary>
public sealed class MetalColorAttachmentFormatTests
{
    [Theory]
    [InlineData(GpuFormat.R5G6B5UnormPack16, true)]
    [InlineData(GpuFormat.B5G6R5UnormPack16, true)]
    [InlineData(GpuFormat.A1R5G5B5UnormPack16, true)]
    [InlineData(GpuFormat.R5G5B5A1UnormPack16, true)]
    [InlineData(GpuFormat.R4G4B4A4UnormPack16, true)]
    [InlineData(GpuFormat.E5B9G9R9UfloatPack32, true)]
    [InlineData(GpuFormat.R8G8B8A8Unorm, true)]
    [InlineData(GpuFormat.R8G8B8A8SNorm, true)]
    [InlineData(GpuFormat.R4G4UnormPack8, false)]
    [InlineData(GpuFormat.B4G4R4A4UnormPack16, false)]
    [InlineData(GpuFormat.A4R4G4B4UnormPack16, false)]
    [InlineData((GpuFormat)1000470000, false)] // A1B5G5R5_UNORM_PACK16
    [InlineData(GpuFormat.D32Sfloat, false)]
    [InlineData(GpuFormat.BC1RgbaUnormBlock, false)]
    public void PackedFormatsAnswerFromTheirMetalFormat(GpuFormat format, bool expected) =>
        Assert.Equal(expected, MetalRenderHost.IsColorAttachmentFormat(format));

    // The clear words of an integer attachment are integers, which Metal takes as doubles.
    [Fact]
    public void AnAttachmentClearsToTheValueOfItsFormat()
    {
        var attachment = new RenderingAttachment(
            default, default, 7, uint.MaxValue, 0x3F80_0000, 0, IsClear: true, HasDepth: false, DepthClear: false, HasStencil: false, StencilClear: false);

        var unsigned = MetalRenderHost.ClearColorOf(in attachment, MtlFormat.Rgba32Uint);
        Assert.Equal((7d, (double)uint.MaxValue, (double)0x3F80_0000, 0d), (unsigned.Red, unsigned.Green, unsigned.Blue, unsigned.Alpha));
        var signed = MetalRenderHost.ClearColorOf(in attachment, MtlFormat.Rgba32Sint);
        Assert.Equal((7d, -1d, (double)0x3F80_0000, 0d), (signed.Red, signed.Green, signed.Blue, signed.Alpha));
        var real = MetalRenderHost.ClearColorOf(in attachment, MtlFormat.Rgba16Float);
        Assert.Equal((1d, 0d), (real.Blue, real.Alpha));
    }

    [Fact]
    public void EveryGuestRenderTargetFormatIsAMetalColorAttachment()
    {
        var checkedFormats = 0;
        foreach (var layout in Enum.GetValues<ChannelLayout>())
        {
            foreach (var type in Enum.GetValues<ChannelType>())
            {
                foreach (var order in Enum.GetValues<ChannelOrder>())
                {
                    // A combination the guest cannot render to at all is refused (fatally) before any
                    // host question; RenderTargetFormat would stop the process on it.
                    var encoding = GuestPixelFormats.ResolveRenderTargetEncoding(layout, type);
                    if (!encoding.IsValid || !encoding.SupportsOrder(order))
                    {
                        continue;
                    }

                    RenderTargetFormatInfo info;
                    try
                    {
                        // Speculatively: a host format the shared table refuses throws instead of ending the run.
                        info = GpuFatal.Speculatively(() => GuestSurfaceFormats.RenderTargetFormat(layout, type, order));
                    }
                    catch (GpuFatal.AbandonedWorkException)
                    {
                        continue;
                    }

                    checkedFormats++;
                    Assert.True(
                        MetalRenderHost.IsColorAttachmentFormat(info.HostFormat),
                        $"layout={layout} type={type} order={order} resolves to {info.HostFormat}, which is no Metal colour attachment");
                }
            }
        }

        Assert.True(checkedFormats > 50, $"only {checkedFormats} render-target combinations resolved");
    }
}
