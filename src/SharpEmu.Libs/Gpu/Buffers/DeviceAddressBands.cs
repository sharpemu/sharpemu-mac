// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Buffers;

/// <summary>
/// The bytes a device-address handle with a run-time offset really reads. The planner knows only such a handle's pointer
/// and calls its range DeviceAddressRangePlanner.MaxRangeBytes long, while the offset can reach 4 GiB from it. The three
/// address-window proofs bound it by the words the dispatch is bound with. One answer for everyone who asks what a stage
/// reads through its pointers: the Metal host that binds the ranges, lands the stores owed under them and gives single-copy
/// chunks back, and the check that orders dispatches (DispatchChain).
/// Public for the Metal host (no InternalsVisibleTo reaches it).
/// </summary>
public static class DeviceAddressBands
{
    /// <summary>SHARPEMU_METAL_V2_DA_BANDS=0: every handle with a run-time offset keeps the range the planner gave it.</summary>
    public static bool Enabled { get; set; } =
        !string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DA_BANDS"), "0", StringComparison.Ordinal);

    // The user-data words the proofs of one program can name: every scalar register a stage takes them in.
    private const int MaxUserWords = 128;

    /// <summary>A range to bind; Band when it stands for part of a wide one, and may then begin in unmapped memory.</summary>
    public readonly record struct Entry(DeviceAddressRange Range, bool Band);

    /// <summary>
    /// The ranges of a stage's snapshot, which must bind no linked callees' ranges, as the program reads them:
    /// <see cref="TryNarrow(ShaderProgramInfo, ReadOnlySpan{DeviceAddressRange}, ReadOnlySpan{uint}, ReadOnlySpan{uint}, ulong, List{ValueTuple{ulong, ulong}}, List{Entry})"/>
    /// with the user-data words the host puts first in the stage's shader data. False: the snapshot's ranges as they are.
    /// </summary>
    public static bool TryNarrow(ShaderProgramInfo program, ResourceSnapshot snapshot, ulong addressSpaceSize,
        List<(ulong Start, ulong End)> windows, List<Entry> entries)
    {
        entries.Clear();
        if (!Enabled || program.Bindings is not { } layout || !HasWide(snapshot.DeviceAddressRanges))
        {
            return false;
        }

        var registers = layout.UserDataRegisters;
        if (registers.Count > MaxUserWords)
        {
            return false;
        }

        Span<uint> words = stackalloc uint[MaxUserWords];
        for (var index = 0; index < registers.Count; index++)
        {
            var word = registers[index] - (ulong)program.UserDataBase;
            if (word >= (ulong)snapshot.UserData.Length)
            {
                return false;
            }

            words[index] = snapshot.UserData[word];
        }

        return TryNarrow(program, snapshot.DeviceAddressRanges, words[..registers.Count], snapshot.FlattenedResourceTable,
            addressSpaceSize, windows, entries);
    }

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

    private static bool HasWide(ReadOnlySpan<DeviceAddressRange> ranges)
    {
        foreach (ref readonly var range in ranges)
        {
            if (IsWide(in range))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// What a handle whose range is cut at the cap can read past that range: the rest of its 4 GiB window, or every address
    /// when the program's plan gives it no window. False for a range that is all the handle reaches. Not for a band.
    /// </summary>
    public static bool TryGetTail(ShaderProgramInfo program, in DeviceAddressRange range, out GuestSpan tail)
    {
        tail = default;
        if (!range.Planned || range.Size < DeviceAddressRangePlanner.MaxRangeBytes ||
            (program.Plan is { } plan && range.Handle < plan.DeviceAddressRanges.Count && plan.DeviceAddressRanges[(int)range.Handle].Bounded))
        {
            return false;
        }

        if (range.Written || !program.DeviceAddressReadsWindowed || program.DeviceAddressWindowBytes <= range.Size)
        {
            tail = new GuestSpan(0, ulong.MaxValue);
            return true;
        }

        var start = range.Base + range.Size;
        tail = new GuestSpan(start, Math.Min(program.DeviceAddressWindowBytes - range.Size, ulong.MaxValue - start));
        return true;
    }

    // A load past the address space the caches track finds no page in the table and reads zero. A band that meets the one
    // before it, as those of neighbouring words do, widens it: the same bytes, and one range to bind and to compare.
    private static void AddBand(List<Entry> entries, ulong addressSpaceSize, uint handle, ulong start, ulong end)
    {
        end = Math.Min(end, addressSpaceSize);
        if (start >= end)
        {
            return;
        }

        if (entries.Count != 0 && entries[^1] is { Band: true, Range: var last } && last.Handle == handle &&
            start <= last.Base + last.Size && last.Base <= end)
        {
            start = Math.Min(start, last.Base);
            end = Math.Max(end, last.Base + last.Size);
            entries.RemoveAt(entries.Count - 1);
        }

        entries.Add(new Entry(new DeviceAddressRange(handle, start, end - start, Planned: true, Written: false), Band: true));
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
