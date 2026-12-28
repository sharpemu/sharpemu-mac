// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Threading;
using SharpEmu.HLE.GuestMemory;

namespace SharpEmu.Core.Cpu.Native;

// The guest's own accesses inside the window the host blocks (GuestAddressWindow). The translator goes to the twins by
// itself, for data (MovedRange) and for code (GuestTranslation). What still faults in the window is an access it cannot
// send there, and that ends the title with a message that says so.
public sealed partial class DirectExecutionBackend
{
    private const ulong FaultReadsCode = 8;

    private int _windowRefusals;

    /// <summary>
    /// How many sites that met the window were translated again, with a look at their address on every pass.
    /// </summary>
    internal long WindowSitesMoved => _translation?.Code.MovedSiteCount ?? 0;

    /// <summary>
    /// Whether the fault is an access inside the window that nothing can serve. The page trackers know such an address as
    /// mapped memory; one that claimed the fault would resume into it forever.
    /// </summary>
    private unsafe bool RefusesWindowAccess(EXCEPTION_RECORD* record, ulong rip)
    {
        // The third value is where the CPU looked; platforms without it have no window. A jump into the window whose
        // twin is not mapped or not executable is an ordinary fault of the guest's.
        if (record->NumberParameters < 3 || !GuestAddressWindow.Enabled ||
            record->ExceptionInformation[0] == FaultReadsCode || !GuestAddressWindow.Contains(record->ExceptionInformation[2]))
        {
            return false;
        }

        if (Interlocked.Increment(ref _windowRefusals) <= 8)
        {
            Console.Error.WriteLine(
                $"[LOADER][FATAL] Guest access to 0x{record->ExceptionInformation[2]:X} in the host's blocked window cannot be translated at 0x{rip:X16}: " +
                "the instruction uses the stack pointer, or the access runs over an end of the window.");
        }

        return true;
    }
}
