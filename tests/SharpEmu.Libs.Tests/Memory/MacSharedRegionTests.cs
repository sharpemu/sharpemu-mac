// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#if SHARPEMU_HOST_MACOS
using System.Runtime.InteropServices;
using SharpEmu.Host.MacOS;
using Xunit;

namespace SharpEmu.Libs.Tests.Memory;

public sealed class MacSharedRegionTests
{
    private const ulong ProgramBase = 0x8_0000_0000;

    /// <summary>Guest programs are loaded where a native process keeps room for the system's libraries.</summary>
    [Fact]
    public void TheAddressesOfGuestProgramsAreGivenBackOnce()
    {
        var start = MacSharedRegion.ReleaseUnused();
        if (RuntimeInformation.ProcessArchitecture == Architecture.Arm64)
        {
            Assert.InRange(start, 0x1_8000_0001ul, ProgramBase);
        }
        else
        {
            Assert.Equal(0ul, start);
        }

        // A second call must not map over what the emulator has placed there since.
        Assert.Equal(start, MacSharedRegion.ReleaseUnused());
    }
}
#endif
