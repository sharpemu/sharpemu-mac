// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.HLE.GpuMemory;

/// <summary>
/// The page map the guest's native memcpy and memset stubs test before a copy of a page or more: one bit per guest page
/// below <see cref="TrackerLayout.SpaceBytes"/>, set while a GPU cache watches the page for writes. A copy that would
/// fault on such a page goes to the managed export instead, which reports the whole range once.
/// </summary>
/// <remarks>
/// The map is a hint. A page watched after the test still faults, and the managed copy is right for any range. It is
/// the one the page guard keeps (<see cref="ReadOnlyPageMap"/>). The stubs are built first, so they read the map's address from a
/// cell: 0 means there is no map, and no copy is tested.
/// </remarks>
public static unsafe class GuestCopyWatchMap
{
    // SHARPEMU_COPY_WATCH_TEST=0: every native copy runs as it is and faults on each watched page.
    public static readonly bool Enabled =
        !string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_COPY_WATCH_TEST"), "0", StringComparison.Ordinal);

    // Never freed: a stub reads it as long as guest code runs.
    private static readonly nint* Cell = (nint*)NativeMemory.AllocZeroed((nuint)sizeof(nint));

    /// <summary>Where the stubs read the map's address.</summary>
    public static nint CellAddress => (nint)Cell;

    public static nint Current => Volatile.Read(ref *Cell);

    public static void Publish(nint map) => Volatile.Write(ref *Cell, map);

    /// <summary>The page guard's map.</summary>
    internal static void PublishLocal()
    {
        if (Enabled)
        {
            Publish(ReadOnlyPageMap.Address);
        }
    }
}
