// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_METAL_V2_DA_REACH_TRIM: a title whose programs were seen to reach more than a quarter of the machine's memory
// through pointers keeps only that part of it resident that they use (MetalReachTrim). Below that nothing changes, not even
// the table's flags.
internal sealed partial class MetalRenderHost
{
    internal const int ReachTrimOff = 0;
    internal const int ReachTrimOn = 1;
    internal const int ReachTrimVerify = 2;
    private const int ReachTrimMissesLogged = 40;

    internal int ReachTrimMode { get; set; } = LiveSwitches.ReachTrim.Value;

    /// <summary>The reach above which it is trimmed (tests replace it).</summary>
    internal ulong ReachTrimFloor { get; set; } = MetalHostMemory.Physical / 4;

    /// <summary>Milliseconds, monotonic (tests replace it).</summary>
    internal Func<long> ReachTrimClock { get; set; } = static () => Environment.TickCount64;

    private MetalReachTrim? _reachTrim;
    private readonly MetalWindowSet _reachTrimReported = new();

    // The windows whose runs the table leaves unflagged: those of the granules a lookup landed in. All of them are named.
    private readonly MetalWindowSet _reachTrimTouchedWindows = new();
    private int _reachTrimTouched = -1;
    private long _reachTrimGeneration;
    private ulong _reachTrimAfterSerial;

    internal MetalReachTrim? ReachTrim => _reachTrim;

    /// <summary>
    /// The granules this submission names, of the reached ones: all of them, or those worth it. Called once the feedback was
    /// taken; <paramref name="completed"/> is the serial that had completed before that.
    /// </summary>
    private MetalWindowSet TrimDeviceAddressReach(MetalDeviceAddressTable table, MetalWindowSet reached, ulong completed)
    {
        // The probe flags runs its own way and takes the same reports.
        if (ReachTrimMode == ReachTrimOff || _reachProbe is not null)
        {
            if (_reachTrim is not null)
            {
                _reachTrim = null;
                Reach.Reported = null;
            }

            return reached;
        }

        if (_reachTrim is not { } trim)
        {
            if (_guestMemory.GranuleSetBytes(reached) <= ReachTrimFloor)
            {
                return reached;
            }

            _reachTrim = trim = new MetalReachTrim(_guestMemory.GranuleCount);
            _reachTrimTouched = -1;
            _reachTrimAfterSerial = completed;
            _reachTrimReported.Clear();
            table.Remapped.Clear();
            Reach.Reported = _reachTrimReported;
            Console.Error.WriteLine(
                $"[METAL-V2][INFO] device-address reach of {_guestMemory.GranuleSetBytes(reached) >> 20} MB is trimmed to what is used" +
                $"{(ReachTrimMode == ReachTrimVerify ? " (verify: all of it stays resident)" : string.Empty)}.");
        }

        foreach (var granule in _reachTrimReported)
        {
            if (trim.Reported(granule, _reachTrimAfterSerial, out var missed) && missed && trim.Missed <= ReachTrimMissesLogged)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][WARN] A program reached granule {granule} ({_guestMemory.GranuleBytes >> 20} MB) through a pointer nothing evaluated " +
                    $"while it was {(ReachTrimMode == ReachTrimVerify ? "due to be left out (verify: it was resident)" : "not resident: it read zero")}. " +
                    $"missed_total={trim.Missed}");
            }
        }

        _reachTrimReported.Clear();
        _reachTrimAfterSerial = completed;
        trim.Settle(reached, table.Remapped, _submissionSerial, ReachTrimClock());
        table.Remapped.Clear();
        var touched = trim.Touched.Count;
        if (touched != _reachTrimTouched || _reachTrimGeneration != table.Generation)
        {
            _reachTrimTouched = touched;
            _reachTrimGeneration = table.Generation;
            _reachTrimTouchedWindows.Clear();
            table.AddWindowsOfGranules(trim.Touched, _reachTrimTouchedWindows);
        }

        return ReachTrimMode == ReachTrimVerify ? reached : trim.Wanted;
    }

    /// <summary>The windows whose runs the submission's table does not flag; null flags none.</summary>
    private MetalWindowSet? UnflaggedDeviceAddressWindows() =>
        _reachProbe is { } probe ? probe.Unflagged :
        !DeviceAddressReachEnabled ? null :
        _reachTrim is not null ? _reachTrimTouchedWindows : _deviceAddressNamedWindows;
}
