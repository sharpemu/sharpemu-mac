// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// Binding the 16 MiB range the planner gives a pointer with a run-time offset orders and writes back whatever lies in
// them, read or not, and names no window past them: a load there reads zero until the reach feedback has learned its
// granule (MetalRenderHost.DeviceAddressReach.cs). So the range is bound as the bands it is proven to read
// (DeviceAddressBands, as upstream's Vulkan host does); a handle without a proof keeps its range.
// SHARPEMU_METAL_V2_DA_BANDS=0 keeps them all.
internal sealed partial class MetalRenderHost
{
    internal static bool DeviceAddressBandsEnabled { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DA_BANDS") != "0";

    private readonly List<(ulong Start, ulong End)> _deviceAddressWindows = [];
    private readonly List<DeviceAddressBands.Entry> _deviceAddressBands = [];
    private readonly List<DeviceAddressRange> _boundDeviceRanges = [];
    private long _deviceRangesNarrowed;
    private long _deviceRangesWide;

    /// <summary>The device-address ranges to bind for a stage: the evaluated ones, wide ones as the bands they read where those are proven.</summary>
    private ReadOnlySpan<DeviceAddressRange> DeviceRangesToBind(MetalStageBindings stage, DeviceAddressRange[] ranges)
    {
        var wide = 0;
        foreach (var range in ranges)
        {
            wide += DeviceAddressBands.IsWide(in range) ? 1 : 0;
        }

        if (wide == 0)
        {
            return ranges;
        }

        if (!DeviceAddressBandsEnabled || stage.CallRecordRanges.Length != 0 ||
            !DeviceAddressBands.TryNarrow(stage.Program, ranges,
                stage.ShaderData.AsSpan(0, (int)stage.Program.Bindings!.ShaderDataDwordCount),
                stage.StageResources.Resources.FlattenedResourceTable, MetalImagePageOwners.AddressSpaceSize,
                _deviceAddressWindows, _deviceAddressBands))
        {
            _deviceRangesWide += wide;
            return ranges;
        }

        _boundDeviceRanges.Clear();
        foreach (var (range, band) in _deviceAddressBands)
        {
            if (band)
            {
                AddMappedParts(range);
            }
            else
            {
                wide -= DeviceAddressBands.IsWide(in range) ? 1 : 0;
                _deviceRangesWide += DeviceAddressBands.IsWide(in range) ? 1 : 0;
                _boundDeviceRanges.Add(range);
            }
        }

        _deviceRangesNarrowed += wide;
        return CollectionsMarshal.AsSpan(_boundDeviceRanges);
    }

    // A band covers every value its offset can take, so it may begin before a mapping, end after it or span a hole: each
    // mapped part is bound. The page table resolves pages of this size, and an unmapped one reads zero.
    private void AddMappedParts(in DeviceAddressRange band)
    {
        var address = band.Base;
        var end = band.Base + band.Size;
        while (address < end)
        {
            if (!DeviceRangeIsMapped(address))
            {
                address = (address | DeviceAddressPaging.PageOffsetMask) + 1;
                continue;
            }

            var size = ClampMappedSize(address, end - address);
            _boundDeviceRanges.Add(band with { Base = address, Size = size });
            address += size;
        }
    }

    private string TakeDeviceAddressBandCounters() => string.Create(CultureInfo.InvariantCulture,
        $" da_banded={Interlocked.Exchange(ref _deviceRangesNarrowed, 0)} da_wide={Interlocked.Exchange(ref _deviceRangesWide, 0)}");
}
