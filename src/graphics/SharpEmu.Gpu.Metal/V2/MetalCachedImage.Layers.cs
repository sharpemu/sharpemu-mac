// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// Upstream's per-layer change tracking of a big texture array (CachedImage.Layers.cs, #1264): a guest store into one layer
// makes that layer stale and leaves the others watched, so a game that streams an array uploads the layers it wrote.
internal sealed partial class MetalCachedImage
{
    private const ulong SeparateLayersImageSize = 16UL << 20;
    private const ulong SeparateLayerLimit = 16UL << 20;
    private const ulong HostPageBytes = 0x4000;

    /// <summary>
    /// The layers that hold a stale byte, for an image whose layers lie apart in guest memory: every byte the texture is
    /// stale over lies in one of them, so of a stale run widened over several stores (<see cref="StaleRuns"/>) only their
    /// part needs reloading. A layer may stay in the set for longer than it must, never the reverse. Null for other images.
    /// </summary>
    public readonly LayerSet? DirtyLayers;

    /// <summary>The layers whose page watch a guest store took while the rest of the image stayed watched.</summary>
    public readonly LayerSet? UnwatchedLayers;

    public bool TracksLayers => DirtyLayers is not null && !Description.HasMetadata;

    public ulong LayerBytes => Description.Data.Size / Description.Resources.Layers;

    // Upstream's rule, with layers on whole host pages: a fault reports one, and a store into a page two layers share
    // would have to be told apart.
    internal static bool HoldsSeparateLayers(in ImageDescription info)
    {
        var layers = info.Resources.Layers;
        if (layers <= 1 || info.IsVolume || info.Samples > 1 || info.FirstLevel != 0 || !info.IsTiled || info.HasStencil ||
            info.Data.Size < SeparateLayersImageSize || info.Data.Size % layers != 0)
        {
            return false;
        }

        var layer = info.Data.Size / layers;
        return layer <= SeparateLayerLimit && layer % HostPageBytes == 0 && info.Data.Address % HostPageBytes == 0;
    }

    /// <summary>The layers a guest range reaches; false when it holds no byte of the image.</summary>
    public bool TryGetLayers(ulong address, ulong size, out uint first, out uint last)
    {
        var (start, end) = OverlapWithin(address, size);
        first = (uint)(start / LayerBytes);
        last = end > start ? (uint)((end - 1) / LayerBytes) : first;
        return end > start;
    }

    // Caller marks [start, end) stale; it is not empty and ends inside the image.
    private void AddDirtyLayers(ulong start, ulong end) =>
        DirtyLayers?.Add((uint)(start / LayerBytes), (uint)((end - 1) / LayerBytes));

    // [start, end) is not stale any more: the layers inside it are current, and so is one no stale run reaches. A full run
    // set may keep a run it could not cut; the image is current all the same once no layer is left.
    private void DropCurrentLayers(ulong start, ulong end)
    {
        if (!_cpuDirty || DirtyLayers is not { Any: true } dirty)
        {
            return;
        }

        var layerBytes = LayerBytes;
        for (var layer = 0u; layer < dirty.Count; layer++)
        {
            var begin = layer * layerBytes;
            if (dirty.Contains(layer) &&
                ((start <= begin && end >= begin + layerBytes) || !StaleOverlaps(begin, begin + layerBytes)))
            {
                dirty.Remove(layer);
            }
        }

        if (!dirty.Any)
        {
            MarkCurrent();
        }
    }
}
