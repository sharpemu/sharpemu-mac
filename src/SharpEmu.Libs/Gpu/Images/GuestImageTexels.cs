// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;

namespace SharpEmu.Libs.Gpu.Images;

/// <summary>
/// What a T# read from a table the guest may have changed since (a bindless heap record, a call record) needs before an
/// image cache makes an image of it: the rules upstream's GuestImageCache applies (HoldsMappedTexels, CanMakeImageOf;
/// 3b5896ee4, d06586e7f), shared so every backend's cache answers alike over its guest backing.
/// </summary>
public static class GuestImageTexels
{
    /// <summary>The range is valid and its first page is mapped (upstream's GuestImageCache.IsBackedImageRange).</summary>
    public static bool IsBackedImageRange(IGuestBackedSpace backing, GuestSpan data) =>
        ImageDescription.IsValidRange(data) && backing.IsBackedRange(data.Address, 1);

    /// <summary>
    /// Whether the texels an image of this description reads are mapped. The upload reads the whole range of an image from
    /// level 0; a streamed texture (FirstLevel above 0) reads the mapped prefix its resident levels lie in. A descriptor the
    /// guest left in a table names memory it may have unmapped since, whole or in part (Rayman Legends Retold unmaps a
    /// texture's 64 KiB pages one by one and keeps its T# in the bindless heap). A chain whose largest levels the guest
    /// unmapped whole uploads the levels it holds; which holes are that only a cache that saw the unmaps can say, so it adds
    /// those to this answer.
    /// </summary>
    public static bool HoldsMappedTexels(IGuestBackedSpace backing, in ImageDescription description) =>
        IsBackedImageRange(backing, description.Data) &&
        (description.FirstLevel != 0 || backing.IsBackedRange(description.Data.Address, description.Data.Size));

    /// <summary>
    /// Whether a cache can make an image of a T# without failing: its texels and the compression metadata it enables are
    /// mapped, and DCC keys a sample reads have their slice layout. The GPU reads a T# only when a shader samples it, so
    /// words that fail this are no texture to anything that has not seen a shader read them.
    /// </summary>
    public static bool CanMakeImageOf(IGuestBackedSpace backing, in ImageRequest request) =>
        CanMakeImageOf(backing, request, HoldsMappedTexels(backing, request.Description));

    /// <summary><see cref="CanMakeImageOf(IGuestBackedSpace, in ImageRequest)"/> with the cache's own answer for the texels.</summary>
    public static bool CanMakeImageOf(IGuestBackedSpace backing, in ImageRequest request, bool holdsMappedTexels)
    {
        var description = request.Description;
        if (!holdsMappedTexels)
        {
            return false;
        }

        var metadata = description.Metadata;
        if (metadata.Kind == MetadataKind.None || metadata.Range.Size == 0)
        {
            return true;
        }

        return IsBackedImageRange(backing, metadata.Range) &&
               (metadata.Kind != MetadataKind.Dcc || metadata.NativeColorClear || description.Resources.Levels != 1 ||
                HasDccSliceLayout(metadata.Range, description.TransferLayers));
    }

    /// <summary>DCC keys of a sampled one-level image come in whole 4 KiB blocks per slice.</summary>
    public static bool HasDccSliceLayout(GuestSpan range, uint layers)
    {
        const ulong metadataBlockSize = 0x1000;
        return ImageDescription.IsValidRange(range) && range.Address % metadataBlockSize == 0 && layers != 0 &&
               range.Size % layers == 0 && (range.Size / layers) % metadataBlockSize == 0;
    }
}
