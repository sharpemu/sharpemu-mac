// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Gpu.Vulkan;
using SharpEmu.Gpu.Vulkan.Buffers;
using SharpEmu.Gpu.Vulkan.Pipelines;
using SharpEmu.Gpu.Vulkan.Scheduling;

namespace SharpEmu.Gpu.Vulkan.Images;

public sealed unsafe partial class CachedImage
{
    private const ulong SeparateLayersImageSize = 16UL << 20;
    private const ulong SeparateLayerLimit = 16UL << 20;

    internal readonly LayerSet? DirtyLayers;
    internal readonly LayerSet? UnwatchedLayers;

    internal bool TracksLayers =>
        DirtyLayers is not null && !DepthOwner.IsValid && Description.Metadata.Compression == DisplayCompression.Uncompressed;

    internal bool OnlyLayersDirty => _cpuDirty && DirtyLayers is { Any: true };

    internal ulong LayerBytes => Description.Data.Size / Description.Resources.Layers;

    internal static bool HoldsSeparateLayers(in ImageDescription info)
    {
        var layers = info.Resources.Layers;
        if (layers <= 1 || info.IsVolume || info.Samples > 1 || info.FirstLevel != 0 || !info.IsTiled ||
            info.Data.Size < SeparateLayersImageSize || info.Data.Size % layers != 0)
        {
            return false;
        }

        var layer = info.Data.Size / layers;
        return layer <= SeparateLayerLimit && layer % TrackerLayout.PageBytes == 0 && info.Data.Address % TrackerLayout.PageBytes == 0;
    }

    internal (uint First, uint Last) LayersIn(ulong address, ulong size)
    {
        var data = Description.Data;
        var begin = Math.Max(address, data.Address) - data.Address;
        var end = Math.Min(address + size, data.Address + data.Size) - data.Address;
        return ((uint)(begin / LayerBytes), (uint)((end - 1) / LayerBytes));
    }

    internal (uint First, uint Last) InvalidateLayers(ulong address, ulong size)
    {
        if (RenderPhaseProfile.Enabled)
        {
            LastCpuWriteAddress = address;
            LastCpuWriteSize = size;
        }

        var (first, last) = LayersIn(address, size);
        if (!_maybeCpuDirty && (!_cpuDirty || OnlyLayersDirty))
        {
            DirtyLayers!.Add(first, last);
        }

        _cpuDirty = true;
        _maybeCpuDirty = false;
        _maybeHashValid = false;
        HeapChanged?.Invoke(this);
        return (first, last);
    }
}
