// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.Tests;

/// <summary>Addresses for tests that place code of their own next to a loaded program.</summary>
internal static class ProgramAddresses
{
    /// <summary>
    /// <paramref name="address"/>, one to three times 4 GiB behind the console's program base, or a place in the same order
    /// inside the program area of a process that does not have those addresses (<see cref="GuestMemoryLayout.ImageBase"/>).
    /// </summary>
    public static ulong Beside(ulong address)
    {
        var offset = address - GuestMemoryLayout.ConsoleImageBase;
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(offset, 4 * GuestMemoryLayout.ImageAreaBytes);
        return GuestMemoryLayout.ImageBase + (GuestMemoryLayout.LowAddressesAreGuests ? offset : offset / 4);
    }
}
