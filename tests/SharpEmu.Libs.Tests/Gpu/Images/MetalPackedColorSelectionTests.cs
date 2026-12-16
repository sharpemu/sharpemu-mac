// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Images;

/// <summary>
/// Upstream's packed colour proxy (PackedColorTarget, #1239) on the Metal host: the shared target and pixel-output
/// sides pick a proxy only for a colour target the host cannot render in its own format. Every format a guest colour
/// target resolves to is a Metal colour attachment (5_6_5, 5_5_5_1, 1_5_5_5, 4_4_4_4 and 9_9_9_5 included), so with
/// Metal's answers no combination takes a proxy or loses its slot, at one sample or four, and the export mapping stays
/// the target's own. The four formats Metal has no attachment for (R4G4, B4G4R4A4, A4R4G4B4, A1B5G5R5) are produced by
/// no colour-target combination, upstream's table included.
/// </summary>
public sealed class MetalPackedColorSelectionTests
{
    // MetalRenderHost's IImageFormatSupport answers, without a device.
    private sealed class MetalAnswers : IImageFormatSupport
    {
        public bool SupportsColorAttachment(GpuFormat format) => MetalRenderHost.IsColorAttachmentFormat(format);
        public bool StorageImageMultisampleSupported => false;
        public bool TryGetImageFormatProperties(GpuFormat format, GpuImageType type, GpuImageTiling tiling, GpuImageUsage usage,
            GpuImageCreateFlags flags, out GpuImageFormatProperties properties)
        {
            properties = default;
            return false;
        }
    }

    [Theory]
    [InlineData(1u)]
    [InlineData(4u)]
    public void NoGuestColourTargetTakesAProxyOnMetal(uint samples)
    {
        var answers = new MetalAnswers();
        var checkedFormats = 0;
        foreach (var layout in Enum.GetValues<ChannelLayout>())
        {
            foreach (var type in Enum.GetValues<ChannelType>())
            {
                foreach (var order in Enum.GetValues<ChannelOrder>())
                {
                    var encoding = GuestPixelFormats.ResolveRenderTargetEncoding(layout, type);
                    if (!encoding.IsValid || !encoding.SupportsOrder(order))
                    {
                        continue;
                    }

                    RenderTargetFormatInfo info;
                    try
                    {
                        info = GpuFatal.Speculatively(() => GuestSurfaceFormats.RenderTargetFormat(layout, type, order));
                    }
                    catch (GpuFatal.AbandonedWorkException)
                    {
                        continue;
                    }

                    var description = ImageDescription.Create();
                    description.PixelFormat = info.HostFormat;
                    description.Extent = new(8, 8, 1);
                    var color = new ColorTargetResolution
                    {
                        Request = new() { Description = description, View = ImageViewDescription.Default with { Format = info.HostFormat } },
                        ExportMapping = info.ExportMapping,
                        Samples = samples,
                    };
                    var selected = color;
                    Assert.True(PackedColorTarget.TrySelect(ref selected, answers), $"{layout}/{type}/{order} -> {info.HostFormat} lost its slot");
                    Assert.Null(selected.Proxy);
                    Assert.Equal(color.ExportMapping, selected.ExportMapping);
                    Assert.NotEqual(GpuFormat.R4G4UnormPack8, info.HostFormat);
                    Assert.NotEqual(GpuFormat.B4G4R4A4UnormPack16, info.HostFormat);
                    Assert.NotEqual(GpuFormat.A4R4G4B4UnormPack16, info.HostFormat);
                    Assert.NotEqual((GpuFormat)1000470000, info.HostFormat);
                    checkedFormats++;
                }
            }
        }

        Assert.True(checkedFormats > 50, $"only {checkedFormats} render-target combinations resolved");
    }

    // A format Metal cannot render does take a proxy (or loses a multisampled slot), so the walk above is not vacuous.
    [Fact]
    public void AFormatMetalCannotRenderWouldTakeAProxy()
    {
        var description = ImageDescription.Create();
        description.PixelFormat = GpuFormat.A4R4G4B4UnormPack16;
        description.Extent = new(8, 8, 1);
        var color = new ColorTargetResolution
        {
            Request = new() { Description = description, View = ImageViewDescription.Default with { Format = GpuFormat.A4R4G4B4UnormPack16 } },
            ExportMapping = ColorComponentMap.Identity,
            Samples = 1,
        };
        Assert.True(PackedColorTarget.TrySelect(ref color, new MetalAnswers()));
        Assert.NotNull(color.Proxy);
        color = color with { Proxy = null, Samples = 4 };
        Assert.False(PackedColorTarget.TrySelect(ref color, new MetalAnswers()));
    }
}
