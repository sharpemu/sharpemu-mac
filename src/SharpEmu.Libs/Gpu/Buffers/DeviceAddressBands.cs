// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Buffers;

/// <summary>
/// The bytes a device-address handle with a run-time offset really reads, for a host that binds evaluated ranges. The planner
/// knows only such a handle's pointer and calls its range DeviceAddressRangePlanner.MaxRangeBytes long, while the offset can
/// reach 4 GiB from it. The three address-window proofs bound it by the words the dispatch is bound with.
/// Public for the Metal host (no InternalsVisibleTo reaches it).
/// </summary>
public static class DeviceAddressBands
{
    /// <summary>A range to bind; Band when it stands for part of a wide one, and may then begin in unmapped memory.</summary>
    public readonly record struct Entry(DeviceAddressRange Range, bool Band);

    /// <summary>
    /// The ranges of <paramref name="ranges"/> with every wide one the program's plan can bound replaced by its bands.
    /// <paramref name="shaderData"/> and <paramref name="table"/> are the words the program is bound with; bands end at
    /// <paramref name="addressSpaceSize"/>. False when none is bounded: bind the ranges as they are. Never for a program that stores by address, or with ranges of linked callees
    /// (the caller's check): the proofs cover neither.
    /// </summary>
    public static bool TryNarrow(ShaderProgramInfo program, ReadOnlySpan<DeviceAddressRange> ranges, ReadOnlySpan<uint> shaderData,
        ReadOnlySpan<uint> table, ulong addressSpaceSize, List<(ulong Start, ulong End)> windows, List<Entry> entries)
    {
        entries.Clear();
        if (program.WritesDeviceAddresses || !program.DeviceAddressReadsWindowed ||
            program.Plan is not { DeviceAddressReadsWindowed: true } plan || ranges.Length != plan.DeviceAddressRanges.Count ||
            plan.DeviceAddressWindowBytes != program.DeviceAddressWindowBytes)
        {
            return false;
        }

        var narrowed = false;
        for (var index = 0; index < ranges.Length; index++)
        {
            var range = ranges[index];
            windows.Clear();
            if (!IsWide(range) || range.Handle != index || !SnapshotAddressWindows.MatchesBase(program, range, shaderData, table))
            {
                entries.Add(new Entry(range, Band: false));
            }
            else if (FiniteAddressWindows.ForHandle(plan, range.Handle) is { } bands)
            {
                foreach (var band in bands)
                {
                    AddBand(entries, addressSpaceSize, range.Handle, range.Base + band.Address, range.Base + band.End);
                }

                narrowed = true;
            }
            else if (SnapshotAddressWindows.TryAppend(program, range.Handle, range.Base, shaderData, table, windows))
            {
                foreach (var (start, end) in windows)
                {
                    AddBand(entries, addressSpaceSize, range.Handle, start, end);
                }

                narrowed = true;
            }
            else
            {
                entries.Add(new Entry(range, Band: false));
            }
        }

        if (narrowed)
        {
            return true;
        }

        // The proof over the instructions of a compute program whose value graph proves nothing. It covers all the ranges
        // or none; for the ones it leaves wide it gives their whole window. The mixed form is upstream's for two handles.
        entries.Clear();
        windows.Clear();
        if (!ActiveAddressWindows.TryAppend(program, ranges, table, windows, out narrowed) && ranges.Length == 2)
        {
            windows.Clear();
            _ = ActiveAddressWindows.TryAppend(program, ranges, table, windows, out narrowed, mixed: true);
        }

        if (!narrowed)
        {
            return false;
        }

        foreach (var (start, end) in windows)
        {
            if (end - start == program.DeviceAddressWindowBytes)
            {
                entries.Add(new Entry(RangeAt(ranges, start), Band: false));
            }
            else
            {
                AddBand(entries, addressSpaceSize, handle: 0, start, end);
            }
        }

        return true;
    }

    /// <summary>Whether the range stands for a handle the planner could not bound (EvaluateRange may align it down by up to 3 bytes).</summary>
    public static bool IsWide(in DeviceAddressRange range) =>
        range.Planned && !range.Written && range.Size >= DeviceAddressRangePlanner.MaxRangeBytes;

    // A load past the address space the caches track finds no page in the table and reads zero.
    private static void AddBand(List<Entry> entries, ulong addressSpaceSize, uint handle, ulong start, ulong end)
    {
        end = Math.Min(end, addressSpaceSize);
        if (start < end)
        {
            entries.Add(new Entry(new DeviceAddressRange(handle, start, end - start, Planned: true, Written: false), Band: true));
        }
    }

    private static DeviceAddressRange RangeAt(ReadOnlySpan<DeviceAddressRange> ranges, ulong start)
    {
        foreach (var range in ranges)
        {
            if (range.Base == start)
            {
                return range;
            }
        }

        throw new InvalidOperationException($"A device-address window begins at no range: start=0x{start:X16}.");
    }
}
