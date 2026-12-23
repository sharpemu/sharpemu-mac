// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Libs.Tests.Memory;

// Only compiled on macOS: SharpEmu.Host.MacOS is the only host package the test
// project references there (see SharpEmu.Libs.Tests.csproj).
#if SHARPEMU_HOST_MACOS
public sealed unsafe class MacHostMemoryTests
{
    private const int ProtRead = 0x1;
    private const int ProtWrite = 0x2;
    private const int MapPrivate = 0x02;
    private const int MapAnonymousDarwin = 0x1000;
    private static readonly nint MapFailed = -1;

    [Fact]
    public void ExactAllocationDoesNotReplaceUntrackedDarwinMapping()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var size = checked((nuint)Environment.SystemPageSize);
        var externalMapping = mmap(
            0,
            size,
            ProtRead | ProtWrite,
            MapPrivate | MapAnonymousDarwin,
            -1,
            0);
        Assert.NotEqual(MapFailed, externalMapping);

        try
        {
            var sentinel = new Span<byte>((void*)externalMapping, checked((int)size));
            sentinel.Fill(0xA5);

            var hostMemory = HostBackendUnderTest.CreateMemory();
            var result = hostMemory.Allocate(
                (ulong)externalMapping,
                (ulong)size,
                HostPageProtection.ReadWrite);

            Assert.Equal(0UL, result);
            Assert.All(sentinel.ToArray(), value => Assert.Equal(0xA5, value));
        }
        finally
        {
            Assert.Equal(0, munmap(externalMapping, size));
        }
    }

    [Fact]
    public void AnAllocationFitsBetweenItsNeighboursAndNowhereElse()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        const ulong Start = 0x5200_0000_0000; // far from what the host and the other tests map
        var page = (ulong)Environment.SystemPageSize;
        var hostMemory = HostBackendUnderTest.CreateMemory();
        ulong At(ulong first, ulong pages) => hostMemory.Allocate(Start + first * page, pages * page, HostPageProtection.ReadWrite);
        var held = new List<ulong>();
        try
        {
            held.Add(At(4, 4));
            held.Add(At(12, 4));
            Assert.Equal([Start + 4 * page, Start + 12 * page], held);

            // Into the first, into the second, inside, over one, over both.
            foreach (var (first, pages) in new[] { (7UL, 2UL), (11UL, 2UL), (5UL, 1UL), (3UL, 6UL), (0UL, 20UL), (4UL, 4UL), (15UL, 3UL) })
            {
                Assert.Equal(0UL, At(first, pages));
            }

            // Free memory reaches to the next allocation, an allocation to its end.
            foreach (var (at, end, state) in new[]
                     {
                         (2UL, 4UL, HostRegionState.Free), (4UL, 8UL, HostRegionState.Committed), (7UL, 8UL, HostRegionState.Committed),
                         (8UL, 12UL, HostRegionState.Free), (11UL, 12UL, HostRegionState.Free), (15UL, 16UL, HostRegionState.Committed),
                     })
            {
                Assert.True(hostMemory.Query(Start + at * page, out var info));
                Assert.Equal((Start + at * page, (end - at) * page, state), (info.BaseAddress, info.RegionSize, info.State));
            }

            held.Add(At(8, 4));
            held.Add(At(3, 1));
            Assert.Equal([Start + 8 * page, Start + 3 * page], held[2..]);
        }
        finally
        {
            held.ForEach(address => hostMemory.Free(address));
        }
    }

    /// <summary>
    /// A title that uses the blocked window has tens of thousands of trampoline blocks. A walk over them made each look
    /// for free memory slower than the last.
    /// </summary>
    [Fact]
    public void LookingForFreeMemoryDoesNotGetSlowerWithTheNumberOfAllocations()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        const int Allocations = 20_000;
        const ulong Start = 0x5300_0000_0000;
        var page = (ulong)Environment.SystemPageSize;
        var hostMemory = HostBackendUnderTest.CreateMemory();
        var last = Start + Allocations * 4 * page;
        var held = new List<ulong> { hostMemory.Allocate(last, page, HostPageProtection.ReadWrite) };
        Assert.Equal(last, held[0]);
        try
        {
            var few = Fastest();
            for (var index = 0UL; index < Allocations; index++)
            {
                held.Add(hostMemory.Allocate(Start + index * 4 * page, page, HostPageProtection.ReadWrite));
            }

            Assert.DoesNotContain(0UL, held);
            var many = Fastest();
            Assert.True(many < 8 * few, $"{few} ticks with few allocations, {many} with {Allocations} more");
        }
        finally
        {
            held.ForEach(address => hostMemory.Free(address));
        }

        // The best of many: whatever else the machine does only adds to the others.
        long Fastest()
        {
            var best = long.MaxValue;
            for (var round = 0; round < 200; round++)
            {
                var start = System.Diagnostics.Stopwatch.GetTimestamp();
                for (var repeat = 0; repeat < 20; repeat++)
                {
                    Assert.Equal(0UL, hostMemory.Allocate(last, page, HostPageProtection.ReadWrite));
                    Assert.True(hostMemory.Query(last - page, out _));
                }

                best = Math.Min(best, System.Diagnostics.Stopwatch.GetTimestamp() - start);
            }

            return best;
        }
    }

    [DllImport("libc", SetLastError = true)]
    private static extern nint mmap(nint addr, nuint length, int prot, int flags, int fd, long offset);

    [DllImport("libc", SetLastError = true)]
    private static extern int munmap(nint addr, nuint length);
}
#endif
