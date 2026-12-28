// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#if SHARPEMU_HOST_MACOS
using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.Host;
using SharpEmu.Host.MacOS;
using Xunit;

namespace SharpEmu.Libs.Tests.Memory;

public sealed class MacSharedRegionTests
{
    /// <summary>
    /// A native process either gets the console's program addresses back from the system's libraries (macOS 27), or
    /// loads programs elsewhere (macOS 26, whose allocator takes them). Either way they are free.
    /// </summary>
    [Fact]
    public unsafe void ProgramsHaveAFreeAreaToBeLoadedTo()
    {
#if !SHARPEMU_NATIVE_ARM64
        // Another arm64 process, such as the one a plain `dotnet test` starts, runs no programs and keeps the usual layout:
        // the tests that run beside this one read it.
        if (RuntimeInformation.ProcessArchitecture == Architecture.Arm64)
        {
            return;
        }
#endif

        var freed = MacSharedRegion.PrepareLowAddresses();
        if (RuntimeInformation.ProcessArchitecture != Architecture.Arm64)
        {
            Assert.Equal(0ul, freed);
            Assert.True(GuestMemoryLayout.LowAddressesAreGuests);
            return;
        }

        Assert.Equal(freed != 0, GuestMemoryLayout.LowAddressesAreGuests);
        if (freed != 0)
        {
            Assert.InRange(freed, 0x1_8000_0001ul, GuestMemoryLayout.ConsoleImageBase);
        }
        else
        {
            Assert.True(GuestMemoryLayout.ImageBase >= GuestMemoryLayout.HostBlockedWindowEnd);
            // Below what the kernel gives a title.
            Assert.True(GuestMemoryLayout.ImageBase + GuestMemoryLayout.ImageAreaBytes <= GuestMemoryLayout.HostPlacementStart);
        }

        // A second call must not map over what the emulator has placed there since, nor move the programs again.
        var imageBase = GuestMemoryLayout.ImageBase;
        Assert.Equal(freed, MacSharedRegion.PrepareLowAddresses());
        Assert.Equal(imageBase, GuestMemoryLayout.ImageBase);

        // The far end of the area: other tests load their programs at its start.
        var memory = new MacHostMemory();
        var last = imageBase + GuestMemoryLayout.ImageAreaBytes - 0x10000;
        var page = memory.Allocate(last, 0x10000, HostPageProtection.ReadWrite);
        Assert.Equal(last, page);
        *(ulong*)page = 1;
        Assert.True(memory.Free(page));
    }
}
#endif
