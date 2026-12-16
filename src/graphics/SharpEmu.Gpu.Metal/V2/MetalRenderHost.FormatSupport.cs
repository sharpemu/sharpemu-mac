// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;

namespace SharpEmu.Gpu.Metal.V2;

// IImageFormatSupport members the upstream packed-colour proxy reads (upstream #1239).
internal sealed partial class MetalRenderHost
{
    private long _unrenderableColorFormats;

    /// <summary>Colour-attachment questions answered no: the shared executor then picks a packed proxy.</summary>
    internal long UnrenderableColorFormatQueries => Interlocked.Read(ref _unrenderableColorFormats);

    /// <summary>
    /// Whether <paramref name="format"/> is a Metal colour attachment as it is. Every packed format a
    /// guest render target resolves to has a native Metal format (5_6_5 B5G6R5Unorm, 5_5_5_1 BGR5A1Unorm,
    /// 1_5_5_5 A1BGR5Unorm, 4_4_4_4 ABGR4Unorm, 9_9_9_5 RGB9E5Float, all renderable on Apple GPUs), so
    /// the shared <c>PackedColorTarget</c> proxy is never chosen for them. A format with no Metal format
    /// (R4G4, B4G4R4A4, A4R4G4B4, A1B5G5R5) answers no, as it is: this host draws no packed proxy, so
    /// the answer is logged and counted rather than hidden behind a size-equivalent substitute.
    /// </summary>
    public bool SupportsColorAttachment(GpuFormat format)
    {
        if (IsColorAttachmentFormat(format))
        {
            return true;
        }

        Interlocked.Increment(ref _unrenderableColorFormats);
        MetalV2Diagnostics.WarnOnce(
            $"color-attachment-format:{(int)format}",
            $"A colour target format has no Metal colour-attachment format and Metal draws no packed proxy: format={format}.");
        return false;
    }

    // A writable multisampled texture (texture2d_ms with access::write) does not exist in Metal: the
    // packed proxy's multisampled writeback is never available here.
    public bool StorageImageMultisampleSupported => false;

    // A Metal format that is neither depth nor block-compressed (MTLPixelFormat 130-255: BC, PVRTC, EAC,
    // ETC, ASTC), the two kinds no colour attachment takes.
    internal static bool IsColorAttachmentFormat(GpuFormat format) =>
        MetalGuestFormats.TryDecodeHostFormat(format, out var metal) &&
        !MetalV2Formats.IsDepthFormat((ulong)metal) && (ulong)metal is not (>= 130 and <= 255);
}
