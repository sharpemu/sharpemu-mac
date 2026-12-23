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
/// The map is a hint. A page watched after the test still faults, and the managed copy is right for any range. Under the
/// GPU process it is the interest summary that process keeps in shared memory; in one process it is
/// the one its page guard keeps. The stubs are built before the GPU process exists, so they read the map's address from a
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

    /// <summary>Ends the tests against <paramref name="map"/>; a map published since stays.</summary>
    public static void Retract(nint map) => Interlocked.CompareExchange(ref *Cell, 0, map);

    /// <summary>One process: the page guard of this process keeps the map. Under the GPU process the session publishes its own.</summary>
    internal static void PublishLocal()
    {
        if (Enabled && Environment.GetEnvironmentVariable("SHARPEMU_GPU_PROCESS") != "1")
        {
            Publish(ReadOnlyPageMap.Address);
        }
    }
}
