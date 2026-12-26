// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>An executable page with free address space in reach, for tests whose patch needs a stub near its site.</summary>
internal static unsafe class RoomyCodePage
{
    /// <summary>
    /// The page goes at the start of a fresh free 64 MiB hole, so the slab probe 16 MiB above it
    /// (DirectExecutionBackend.TryAllocateNear) is free. A page wherever the host puts an unhinted mapping can sit in a small
    /// gap with nothing free in reach (x64 on GitHub, twice): the patcher then rightly leaves the site as it is. Another thread
    /// can take the freed hole first, so try a fresh hole a few times and fail loudly rather than put the page somewhere else.
    /// Released with HostMemory.Free.
    /// </summary>
    public static nint Allocate(nuint bytes)
    {
        const nuint holeSize = 0x4000000;
        var taken = new List<nint>();
        for (var attempt = 0; attempt < 8; attempt++)
        {
            var hole = (nint)HostMemory.Alloc(null, holeSize, HostMemory.MEM_RESERVE, HostMemory.PAGE_NOACCESS);
            Assert.NotEqual(0, hole);
            Assert.True(HostMemory.Free((void*)hole, 0, HostMemory.MEM_RELEASE));
            var page = (nint)HostMemory.Alloc((void*)hole, bytes,
                HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_EXECUTE_READWRITE);
            if (page == hole)
            {
                return page;
            }

            if (page != 0)
            {
                _ = HostMemory.Free((void*)page, 0, HostMemory.MEM_RELEASE);
            }

            taken.Add(hole);
        }

        Assert.Fail($"every free hole was taken before the page was placed: {string.Join(", ", taken.Select(hole => $"0x{hole:X16}"))}");
        return 0;
    }
}
