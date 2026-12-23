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
    internal static bool DeviceAddressBandsEnabled
    {
        get => DeviceAddressBands.Enabled;
        set => DeviceAddressBands.Enabled = value;
    }

    private readonly List<(ulong Start, ulong End)> _deviceAddressWindows = [];
    private readonly List<DeviceAddressBands.Entry> _deviceAddressBands = [];
    private readonly List<DeviceAddressRange> _boundDeviceRanges = [];
    private long _deviceRangesNarrowed;
    private long _deviceRangesWide;
    private long _owedPastDeviceRanges;

    /// <summary>
    /// The device-address ranges a stage binds: the evaluated ones, wide ones as the bands they read where those are proven.
    /// Only what the snapshot holds goes into the answer, so it is the same before the preparation as in the bind. Good
    /// until the next call.
    /// </summary>
    private ReadOnlySpan<DeviceAddressRange> DeviceRangesToBind(ShaderProgramInfo program, ResourceSnapshot snapshot)
    {
        if (!DeviceAddressBands.TryNarrow(program, snapshot, MetalImagePageOwners.AddressSpaceSize, _deviceAddressWindows, _deviceAddressBands))
        {
            return snapshot.DeviceAddressRanges;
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
                _boundDeviceRanges.Add(range);
            }
        }

        return CollectionsMarshal.AsSpan(_boundDeviceRanges);
    }

    // The PERF line's counts, once per bind: the handles with a run-time offset bound as bands, and those that keep their range.
    private void CountDeviceRanges(DeviceAddressRange[] evaluated, ReadOnlySpan<DeviceAddressRange> bound)
    {
        var wide = 0;
        foreach (var range in evaluated)
        {
            wide += DeviceAddressBands.IsWide(in range) ? 1 : 0;
        }

        if (wide == 0)
        {
            return;
        }

        var kept = bound == new ReadOnlySpan<DeviceAddressRange>(evaluated) ? wide : _deviceAddressBands.Count(static entry => !entry.Band && DeviceAddressBands.IsWide(entry.Range));
        _deviceRangesWide += kept;
        _deviceRangesNarrowed += wide - kept;
    }

    // Before the preparation, for each range the stage binds: a store owed past it, where a pointer without a proof can still
    // read. Landing a store is a commit and a wait for the GPU, and the labels of a frame lie in most pointers' 4 GiB
    // windows, so only the bound range waits: such a read may see the bytes from before the store, and is counted.
    private void NoteOwedPastRange(ShaderProgramInfo program, in DeviceAddressRange range)
    {
        if (DeviceAddressBands.TryGetTail(program, in range, out var tail) && OwesCompletionStoreIn(tail.Address, tail.Size))
        {
            _owedPastDeviceRanges++;
        }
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
        $" da_banded={Interlocked.Exchange(ref _deviceRangesNarrowed, 0)} da_wide={Interlocked.Exchange(ref _deviceRangesWide, 0)} " +
        $"da_owed_past={Interlocked.Exchange(ref _owedPastDeviceRanges, 0)}");
}
