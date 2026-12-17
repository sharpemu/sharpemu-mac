// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
using System.Runtime.InteropServices;
using SharpEmu.HLE.Host;

namespace SharpEmu.Host.MacOS;

internal static partial class MacMappedCopyState
{
    // Constructed only from ordinary composition, before guest entry. There is
    // no lazy native query from a fault, copy or IsCurrent call site.
    internal static HostMappedCopyLedger? Ledger { get; private set; }
    private static bool initialized;
    internal static int GeometryError { get; private set; }
    internal static int HostRightReleaseError { get; private set; }

    internal static void Initialize()
    {
        lock (HostViewRegions.Gate)
        {
            if (initialized) return;
            if (!OperatingSystem.IsMacOS()) { initialized = true; return; }
            var host = mach_host_self();
            nuint page = 0;
            try { GeometryError = _host_page_size(host, out page); }
            finally { HostRightReleaseError = mach_port_deallocate(mach_task_self(), host); }
            if (GeometryError == 0 && HostRightReleaseError == 0 && page != 0 &&
                ((ulong)page & ((ulong)page - 1)) == 0 &&
                (ulong)page >= (ulong)Environment.SystemPageSize &&
                (ulong)page % (ulong)Environment.SystemPageSize == 0)
                Ledger = new(HostViewRegions.Gate, (ulong)page);
            // Failed geometry leaves the OPTIONAL capability unavailable; no
            // invented 4K/16K authority or change to legacy provider semantics.
            initialized = true;
        }
    }

    /// <summary>
    /// Under HostViewRegions.Gate, before any kernel-chosen placement (unhinted or hinted mmap,
    /// Mach ANYWHERE): waits out every in-flight backing alias unmap (see
    /// HostMappedCopyLedger.WaitForAnonymousPlacement). <paramref name="gateEnteredOnce"/> is
    /// the caller's "!Monitor.IsEntered(HostViewRegions.Gate)" sampled before it locked the gate.
    /// A refusal is logged and counted; the caller returns its ordinary failure.
    /// </summary>
    internal static bool WaitForAnonymousPlacementLocked(bool gateEnteredOnce)
    {
        if (Ledger is not { } ledger) return true;
        if (ledger.WaitForAnonymousPlacement(gateEnteredOnce, out var refusal, ReportStillWaiting)) return true;
        var count = ledger.AnonymousPlacementRefusals;
        if ((count & (count - 1)) == 0) // 1, 2, 4, ...: loud without flooding a sticky quarantine
            Console.Error.WriteLine(
                $"[HOSTMEM][ERROR] Kernel-chosen host placement refused: {refusal} (refusal {count}).");
        return false;
    }

    // Under Gate, at a waiter's 1st, 2nd, 4th ... stall interval: an alias unmap outcome is one
    // munmap away, so a long wait means a release that never completed.
    private static readonly Action<TimeSpan, int> ReportStillWaiting = static (waited, inFlight) =>
        Console.Error.WriteLine(
            $"[HOSTMEM][ERROR] Kernel-chosen host placement still waiting after {waited.TotalSeconds:F1} s for {inFlight} backing alias unmap(s) to complete.");

    [LibraryImport("libSystem.B.dylib")]
    private static partial uint mach_host_self();
    [LibraryImport("libSystem.B.dylib")]
    private static partial uint mach_task_self();
    [LibraryImport("libSystem.B.dylib")]
    private static partial int _host_page_size(uint host, out nuint size);
    [LibraryImport("libSystem.B.dylib")]
    private static partial int mach_port_deallocate(uint task, uint port);
}
