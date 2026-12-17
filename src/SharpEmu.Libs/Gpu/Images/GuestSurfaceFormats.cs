// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Images;

public readonly record struct RenderTargetFormatInfo(GpuFormat HostFormat, uint BytesPerElement, ColorComponentMap ExportMapping);

public readonly record struct SurfaceFormatInfo(GpuFormat HostFormat, GuestPixelFormat ConversionFormat);

/// <summary>
/// Resolves a guest render-target or texture format description to the neutral
/// <see cref="GpuFormat"/> the engine binds, with the component remapping that makes a
/// guest channel order come out right.
///
/// It is guest-format semantics rather than an API mapping - every backend has to honour the
/// same guest channel order - so it stays in the shared engine while the staging/tiling
/// layout that consumes it belongs to the graphics backend.
/// </summary>
public static class GuestSurfaceFormats
{
    private static readonly ColorComponentMap[][] RenderTargetColorMappings =
    [
        [ColorComponentMap.Identity, ColorComponentMap.Identity, ColorComponentMap.Identity, ColorComponentMap.Identity],
        [ColorComponentMap.Gr, ColorComponentMap.Rabg, ColorComponentMap.Rgab, ColorComponentMap.Bgra],
        [ColorComponentMap.Bgra, ColorComponentMap.Gr, ColorComponentMap.Bgra, ColorComponentMap.Abgr],
        [ColorComponentMap.Agba, ColorComponentMap.Arbg, ColorComponentMap.Agbr, ColorComponentMap.Argb],
    ];

    private static (GpuFormat Format, ColorComponentMap HostToStorage) RenderTargetHostFormat(GuestPixelFormat guestFormat, ChannelOrder order)
    {
        if (order == ChannelOrder.Alternate)
        {
            switch (guestFormat)
            {
                case GuestPixelFormat.Bits8_8_8_8UNorm: return (GpuFormat.B8G8R8A8Unorm, ColorComponentMap.Bgra);
                case GuestPixelFormat.Bits8_8_8_8Srgb: return (GpuFormat.B8G8R8A8Srgb, ColorComponentMap.Bgra);
                case GuestPixelFormat.Bits10_10_10_2UNorm: return (GpuFormat.A2R10G10B10UnormPack32, ColorComponentMap.Bgra);
            }
        }

        // A render target is written through the same host format as the texture of its guest format, with the channel
        // exchange that format needs (upstream 3b5896ee4): the packed 16-bit formats store X in their low bits, so
        // 5_6_5 is R5G6B5UnormPack16 (the one 5-6-5 order Metal stores, MTLPixelFormatB5G6R5Unorm, and Vulkan's
        // mandatory one) with red and blue exchanged, as GuestPixelFormats.HostComponentOrder gives it. The alternate
        // order of 8_8_8_8 SNORM stays R8G8B8A8Snorm with the exchange in the export mapping: B8G8R8A8Snorm is not
        // renderable on Vulkan and has no Metal format.
        return (GuestPixelFormats.HostFormat(guestFormat), GuestPixelFormats.HostComponentOrder(guestFormat));
    }

    public static RenderTargetFormatInfo RenderTargetFormat(ChannelLayout layout, ChannelType type, ChannelOrder order)
    {
        var encoding = GuestPixelFormats.ResolveRenderTargetEncoding(layout, type);
        if (encoding.IsValid && encoding.SupportsOrder(order))
        {
            var host = RenderTargetHostFormat(encoding.Format, order);
            var bytes = GuestPixelFormats.RenderTargetBytesPerElement(encoding.Format);
            if (host.Format != GpuFormat.Undefined && bytes != 0)
            {
                var orderMapping = RenderTargetColorMappings[(int)order][encoding.Components - 1];
                return new RenderTargetFormatInfo(host.Format, bytes, host.HostToStorage.Then(orderMapping));
            }
        }

        throw GpuFatal.Fatal($"The render-target format combination is not supported: layout={(uint)layout} type={(uint)type} order={(uint)order}.");
    }

    public static SurfaceFormatInfo SurfaceFormat(GuestPixelFormat format)
    {
        var backingFormat = GuestPixelFormats.RemapTextureFormat(format);
        var hostFormat = GuestPixelFormats.HostFormat(backingFormat);
        if (hostFormat == GpuFormat.Undefined)
        {
            throw GpuFatal.Fatal($"The guest texture format has no host format: format={(uint)format}.");
        }

        return new SurfaceFormatInfo(hostFormat, backingFormat != format ? format : GuestPixelFormat.Invalid);
    }

}
