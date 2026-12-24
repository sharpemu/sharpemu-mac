// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using SharpEmu.Core.Loader;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

/// <summary>
/// The kernel's memory calls inside the window the host blocks, when guest addresses there are translated: a title gets
/// exactly the address it asks for, every answer names it, and the bytes are the backing's. The guest's own accesses
/// are BlockedWindowExecutionTests.
/// </summary>
[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed class KernelBlockedWindowTests : IDisposable
{
    private const ulong TwinOffset = GuestAddressWindow.TwinOffset;
    private const int NotMapped = unchecked((int)0x8002000D);

    public KernelBlockedWindowTests()
    {
        GuestAddressWindow.EnabledOverride = true;
        GuestVaHole.TranslatesOverride = true;
        GuestVaHole.BlocksFixedOverride = true;
        GuestVaHole.SkipsSearchOverride = true;
    }

    public void Dispose()
    {
        GuestVaHole.GrantsHintOverride = null;
        GuestVaHole.SkipsSearchOverride = null;
        GuestVaHole.BlocksFixedOverride = null;
        GuestVaHole.TranslatesOverride = null;
        GuestAddressWindow.EnabledOverride = null;
    }

    // Twins need the 64-bit user space macOS gives a process; the other hosts map the window itself.
    private static bool Supported => OperatingSystem.IsMacOS();

    internal static void BatchMapOne(BackedKernelMemory test, ulong address, ulong offset, ulong size)
    {
        // One entry { start, offset, length, protection, type, operation = map direct }, as the title passes it.
        var entries = test.Output + 0x200;
        Span<byte> entry = stackalloc byte[32];
        entry.Clear();
        BinaryPrimitives.WriteUInt64LittleEndian(entry, address);
        BinaryPrimitives.WriteUInt64LittleEndian(entry[8..], offset);
        BinaryPrimitives.WriteUInt64LittleEndian(entry[16..], size);
        entry[24] = 0x33;
        Assert.True(test.Memory.TryWrite(entries, entry));
        test.Context[CpuRegister.Rdi] = entries;
        test.Context[CpuRegister.Rsi] = 1;
        test.Context[CpuRegister.Rdx] = test.Output + 0x300;
        Assert.Equal(0, KernelMemoryCompatExports.KernelBatchMap(test.Context));
        Assert.True(test.Context.TryReadUInt32(test.Output + 0x300, out var processed));
        Assert.Equal(1u, processed);
        // The call writes the address it mapped into the entry: the one asked for.
        Assert.True(test.Context.TryReadUInt64(entries, out var mapped));
        Assert.Equal(address, mapped);
    }

    internal static void Protect(BackedKernelMemory test, ulong address, ulong size, int protection)
    {
        test.Context[CpuRegister.Rdi] = address;
        test.Context[CpuRegister.Rsi] = size;
        test.Context[CpuRegister.Rdx] = (ulong)protection;
        Assert.Equal(0, KernelMemoryCompatExports.KernelMprotect(test.Context));
    }

    private static int SetPrtAperture(BackedKernelMemory test, ulong address, ulong size)
    {
        test.Context[CpuRegister.Rdi] = 0;
        test.Context[CpuRegister.Rsi] = address;
        test.Context[CpuRegister.Rdx] = size;
        return KernelRuntimeCompatExports.KernelSetPrtAperture(test.Context);
    }

    // The sequence of the title that faulted at 0x11_0020_0000: an aperture far above, a search from the address it
    // wants, direct memory, a fixed map there.
    [Fact]
    public void AFixedMapAfterASearchFromTheSameAddressLandsWhereTheTitleAsked()
    {
        if (!Supported) return;
        using var test = new BackedKernelMemory();
        Assert.Equal(0, SetPrtAperture(test, 0x8F_C000_0000, 0x40_0000_0000));
        try
        {
            const ulong address = 0x11_0020_0000;
            const ulong size = 0x20_0000;
            test.Context[CpuRegister.Rdi] = address;
            test.Context[CpuRegister.Rsi] = 1;
            test.Context[CpuRegister.Rdx] = test.Output + 0x100;
            test.Context[CpuRegister.Rcx] = 0x48;
            var found = KernelMemoryCompatExports.KernelVirtualQuery(test.Context);
            // Other tests of this process may have left mappings further up: the search then answers with the next one.
            Assert.True(found == NotMapped || (test.Context.TryReadUInt64(test.Output + 0x100, out var next) && next >= address + size), "something lies in the way already");

            test.Allocate(0, size);
            Assert.Equal(address, test.Map(0, size, address));
            Assert.Equal((address, address + size), test.Query(address + 0x1234));
            Assert.True(test.Memory.IsBackedRange(address, size));

            // What the CPU sees at the twin is what every other reader sees at the address, and the other way round.
            WriteHost(address + 0x18, 0x1122_3344_5566_7788);
            Assert.True(test.Context.TryReadUInt64(address + 0x18, out var value));
            Assert.Equal(0x1122_3344_5566_7788UL, value);
            Assert.True(test.Context.TryWriteUInt64(address + 0x20, 0x99AA));
            Assert.Equal(0x99AAUL, ReadHost(address + 0x20));

            // Unmapped, it is gone at both, and can be mapped again.
            Assert.Equal(0, test.Unmap(address, size));
            Assert.False(test.Memory.TryRead(address, new byte[1]));
            Assert.Equal(address, test.Map(0, size, address));
            Assert.Equal(0x99AAUL, ReadHost(address + 0x20));
        }
        finally
        {
            _ = SetPrtAperture(test, 0x10_0000_0000, 0);
        }
    }

    // The sequence of the title that faulted at 0x20_0000_0000: a batch of one entry, then a protection change.
    [Fact]
    public void ABatchMapInTheWindowIsProtectedAndReadBackUnderTheTitlesAddress()
    {
        if (!Supported) return;
        using var test = new BackedKernelMemory();
        const ulong address = 0x20_0000_0000;
        const ulong size = 0x1_0000;
        test.Allocate(0, size);
        BatchMapOne(test, address, 0, size);
        Protect(test, address, size, 0x33);
        WriteHost(address + size - 8, 0xFFFF_FFFF_FFFF_FFFF);
        Assert.True(test.Context.TryReadUInt64(address + size - 8, out var value));
        Assert.Equal(ulong.MaxValue, value);
        Assert.Equal((address, address + size), test.Query(address));
    }

    [Fact]
    public void OneBackingRangeMappedInAndOutOfTheWindowIsTheSameMemory()
    {
        if (!Supported) return;
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x1_0000);
        var outside = test.Map(0, 0x1_0000);
        const ulong inside = 0x30_0000_0000;
        Assert.Equal(inside, test.Map(0, 0x1_0000, inside));
        WriteHost(inside + 0x4008, 77);
        Assert.Equal(77UL, ReadHost(outside + 0x4008));
        Assert.True(test.Context.TryWriteUInt64(outside + 0x8008, 78));
        Assert.Equal(78UL, ReadHost(inside + 0x8008));
    }

    // x64 only, as the emulator: an arm64 test host keeps parts of the area above the window to itself.
    [NativeX64Fact]
    public void ARangeAcrossTheWindowsEndIsOneRangeToTheTitleAndToEveryReader()
    {
        if (!Supported) return;
        using var test = new BackedKernelMemory();
        const ulong size = 0x1_0000;
        const ulong address = GuestAddressWindow.End - size / 2;
        test.Allocate(0, size);
        Assert.Equal(address, test.Map(0, size, address));
        Assert.Equal((address, address + size), test.Query(address + size - 1));
        var bytes = Enumerable.Range(0, (int)size).Select(index => (byte)(index * 7)).ToArray();
        Assert.True(test.Memory.TryWrite(address, bytes));
        Assert.Equal(BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan((int)size / 2 - 8)), ReadHost(GuestAddressWindow.End - 8));
        Assert.Equal(BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan((int)size / 2)), ReadHost(GuestAddressWindow.End));
        var read = new byte[size];
        Assert.True(test.Memory.TryRead(address, read));
        Assert.Equal(bytes, read);
        // No one pointer covers it.
        Assert.False(test.Memory.TryResolveBackedHostView(address, size, out _));
        Assert.True(test.Memory.TryResolveBackedHostView(address, size / 2, out var host));
        Assert.Equal(address + TwinOffset, host);

        // A protection change and an unmap reach both parts.
        Protect(test, address, size, 0x11);
        Protect(test, address, size, 0x33);
        WriteHost(GuestAddressWindow.End - 8, 5);
        WriteHost(GuestAddressWindow.End, 6);
        Assert.Equal(0, test.Unmap(address, size));
        Assert.False(test.Memory.TryRead(GuestAddressWindow.End - 8, new byte[8]));
        Assert.False(test.Memory.TryRead(GuestAddressWindow.End, new byte[8]));
    }

    // Code on a stack in the window hands out pointers to the stack's twin; they are the same memory to the emulator.
    [Fact]
    public void AnAddressOfTheTwinNamesTheGuestsMemoryInEveryCall()
    {
        if (!Supported) return;
        using var test = new BackedKernelMemory();
        const ulong address = 0x40_0000_0000;
        test.Allocate(0, 0x1_0000);
        Assert.Equal(address, test.Map(0, 0x1_0000, address));
        const ulong twin = address + TwinOffset;
        Assert.True(test.Context.TryWriteUInt64(twin + 0x40, 1234));
        Assert.True(test.Context.TryReadUInt64(address + 0x40, out var value));
        Assert.Equal(1234UL, value);
        Assert.True(test.Memory.TryCopy(twin + 0x80, twin + 0x40, 8));
        Assert.True(test.Memory.TryCompare(twin + 0x80, BitConverter.GetBytes(1234UL)));
        Assert.True(test.Memory.TryWritePair(twin + 0xC0, [1], twin + 0xC8, [2]));
        Assert.True(test.Memory.TryCompare(address + 0xC8, [2]));
        Assert.True(test.Memory.IsBackedRange(twin, 0x1_0000));
        // The kernel answers with the title's address.
        Assert.Equal((address, address + 0x1_0000), test.Query(twin + 0x5000));
        // Where nothing is mapped a twin is no memory either.
        Assert.False(test.Memory.TryRead(twin + 0x100_0000, new byte[1]));
    }

    // A question about host memory by an address from a register: the answer is about that address. What the mapping has
    // past the window's end is at its own address, not behind the twins.
    [NativeX64Fact]
    public unsafe void HostMemoryIsKnownByItsTwinUpToTheWindowsEdge()
    {
        if (!Supported) return;
        using var test = new BackedKernelMemory();
        const ulong size = 0x1_0000;
        const ulong address = GuestAddressWindow.End - size / 2;
        test.Allocate(0, size);
        Assert.Equal(address, test.Map(0, size, address));
        const ulong twin = GuestAddressWindow.End - 0x1000 + TwinOffset;
        Assert.NotEqual((nuint)0, HostMemory.Query((void*)twin, out var information));
        Assert.Equal((HostMemory.MEM_COMMIT, HostMemory.PAGE_READWRITE), (information.State, information.Protect));
        Assert.InRange(information.BaseAddress, address + TwinOffset, twin);
        Assert.Equal(GuestAddressWindow.End + TwinOffset, information.BaseAddress + information.RegionSize);
        Assert.Equal(address + TwinOffset, information.AllocationBase);

        // By the guest's address the answer is the one it was.
        Assert.NotEqual((nuint)0, HostMemory.Query((void*)(address + 0x1000), out information));
        Assert.Equal(address + size, information.BaseAddress + information.RegionSize);
        Assert.NotEqual((nuint)0, HostMemory.Query((void*)(twin - 0x100_0000), out information));
        Assert.NotEqual(HostMemory.MEM_COMMIT, information.State);
    }

    [DllImport("libc", EntryPoint = "mmap")]
    private static extern nint MapNative(nint address, nuint bytes, int protection, int flags, int file, long offset);

    [DllImport("libc", EntryPoint = "munmap")]
    private static extern int UnmapNative(nint address, nuint bytes);

    // Nothing backs a reservation yet, but its addresses have to be free. The title gets an error, and the log what is there.
    [Fact]
    public void AFixedReservationWhoseTwinIsTakenFailsAndSaysWhy()
    {
        if (!Supported) return;
        using var test = new BackedKernelMemory();
        const ulong address = 0x48_0000_0000;
        const int privateFixedAnonymous = 0x1012;
        const nuint taken = 0x1_0000;
        Assert.Equal((nint)(address + TwinOffset), MapNative((nint)(address + TwinOffset), taken, 1, privateFixedAnonymous, -1, 0));
        var log = Console.Error;
        using var written = new StringWriter();
        Console.SetError(written);
        try
        {
            Assert.True(test.Context.TryWriteUInt64(test.Output, address));
            test.Context[CpuRegister.Rdi] = test.Output;
            test.Context[CpuRegister.Rsi] = 0x10_0000;
            test.Context[CpuRegister.Rdx] = 0x10; // fixed
            test.Context[CpuRegister.Rcx] = 0;
            Assert.Equal(unchecked((int)0x8002000C), KernelRuntimeCompatExports.KernelReserveVirtualRange(test.Context));
        }
        finally
        {
            Console.SetError(log);
            Assert.Equal(0, UnmapNative((nint)(address + TwinOffset), taken));
        }

        Assert.Contains("reserve_virtual address selection failed requested=0x0000004800000000", written.ToString());
        Assert.Contains("its twin at 0x204800000000 could not be reserved", written.ToString());
    }

    [NativeX64Fact]
    public void ALargeReservationKeepsItsHintInTheWindowOnlyWhenAskedTo()
    {
        if (!Supported) return;
        foreach (var grants in new[] { false, true })
        {
            using var test = new BackedKernelMemory();
            GuestVaHole.GrantsHintOverride = grants;
            const ulong hint = 0x10_0000_0000;
            const ulong size = 0xC0_0000_0000;
            Assert.True(test.Context.TryWriteUInt64(test.Output, hint));
            test.Context[CpuRegister.Rdi] = test.Output;
            test.Context[CpuRegister.Rsi] = size;
            test.Context[CpuRegister.Rdx] = 0;
            test.Context[CpuRegister.Rcx] = 0x20_0000;
            Assert.Equal(0, KernelRuntimeCompatExports.KernelReserveVirtualRange(test.Context));
            Assert.True(test.Context.TryReadUInt64(test.Output, out var address));
            if (!grants)
            {
                Assert.True(address >= GuestAddressWindow.End, $"0x{address:X}");
                continue;
            }

            Assert.Equal(hint, address);
            // Memory committed into it at both ends of the window's part is there.
            test.Allocate(0, 0x2_0000);
            foreach (var (offset, inside) in new[] { (0UL, hint + 0x20_0000), (0x1_0000UL, GuestAddressWindow.End + 0x20_0000) })
            {
                Assert.Equal(inside, test.Map(offset, 0x1_0000, inside));
                WriteHost(inside, inside);
                Assert.True(test.Context.TryReadUInt64(inside, out var value));
                Assert.Equal(inside, value);
            }
        }
    }

    /// <summary>A map call that names a place without insisting on it: no fixed flag.</summary>
    internal static ulong MapAtHint(BackedKernelMemory test, ulong hint, ulong size, ulong offset, bool flexible = false,
        ulong alignment = 0x20_0000)
    {
        Assert.True(test.Context.TryWriteUInt64(test.Output, hint));
        test.Context[CpuRegister.Rdi] = test.Output;
        test.Context[CpuRegister.Rsi] = size;
        test.Context[CpuRegister.Rdx] = 0x33;
        test.Context[CpuRegister.Rcx] = 0;
        test.Context[CpuRegister.R8] = offset;
        test.Context[CpuRegister.R9] = flexible ? 0 : alignment;
        var result = flexible
            ? KernelMemoryCompatExports.KernelMapFlexibleMemory(test.Context)
            : KernelMemoryCompatExports.KernelMapDirectMemory(test.Context);
        Assert.True(result == 0, $"hint 0x{hint:X} size 0x{size:X}: 0x{result:X8}");
        Assert.True(test.Context.TryReadUInt64(test.Output, out var address));
        return address;
    }

    // A title that lays its arenas out itself names each address as a hint, never looks at the answer and writes to the
    // address it asked for: the console's kernel gives a free hint exactly.
    [NativeX64Fact]
    public void AMappingGetsTheFreePlaceInTheWindowItNames()
    {
        if (!Supported) return;
        using var test = new BackedKernelMemory(GuestMemoryLayout.BackingBytes); // flexible memory is at its end
        test.Allocate(0, 0x100_0000);
        const ulong arena = 0x10_0200_0000;
        const ulong first = 0x80_0000;
        const ulong second = 0x20_0000;
        Assert.Equal(arena, MapAtHint(test, arena, first, offset: 0));
        Assert.Equal(arena + first, MapAtHint(test, arena + first, second, offset: first));
        const ulong flexible = 0x18_0000_0000;
        Assert.Equal(flexible, MapAtHint(test, flexible, 0x1_0000, offset: 0, flexible: true));
        foreach (var address in new[] { arena, arena + first + 0x10, flexible + 0x8 })
        {
            WriteHost(address, address);
            Assert.True(test.Context.TryReadUInt64(address, out var value));
            Assert.Equal(address, value);
        }

        Assert.Equal((arena + first, arena + first + second), test.Query(arena + first));

        // The console looks for another place when the hint is taken, and so do we, where accesses need no translation.
        var moved = MapAtHint(test, arena + first, second, offset: first + second);
        Assert.True(moved >= GuestAddressWindow.End, $"0x{moved:X}");
        Assert.True(test.Context.TryReadUInt64(arena + first + 0x10, out var kept));
        Assert.Equal(arena + first + 0x10, kept);

        // Unmapped, the place is free again.
        Assert.Equal(0, test.Unmap(arena + first, second));
        Assert.Equal(arena + first, MapAtHint(test, arena + first, second, offset: first));
    }

    [NativeX64Fact]
    public void AMappingGetsThePlaceItNamesInsideAReservationInTheWindow()
    {
        if (!Supported) return;
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x40_0000);
        const ulong reserved = 0x20_0000_0000;
        Assert.Equal(reserved, test.Reserve(0x100_0000, reserved));
        Assert.Equal(reserved + 0x40_0000, MapAtHint(test, reserved + 0x40_0000, 0x20_0000, offset: 0));
        WriteHost(reserved + 0x40_0000, 5);
        Assert.True(test.Context.TryReadUInt64(reserved + 0x40_0000, out var value));
        Assert.Equal(5UL, value);
        // Half in the reservation, half past its end: not free as a whole.
        var moved = MapAtHint(test, reserved + 0xF0_0000, 0x20_0000, offset: 0x20_0000);
        Assert.True(moved >= GuestAddressWindow.End, $"0x{moved:X}");
    }

    // Its bytes would be in two places, half at the twins and half at their own address: code that runs across the edge
    // with one pointer would read something else there.
    [NativeX64Theory]
    [InlineData(GuestAddressWindow.Start - 0x20_0000)]
    [InlineData(GuestAddressWindow.End - 0x20_0000)]
    public void AHintAcrossAnEdgeOfTheWindowIsPlacedAboveIt(ulong hint)
    {
        if (!Supported) return;
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x80_0000);
        var moved = MapAtHint(test, hint, 0x40_0000, offset: 0);
        Assert.True(moved >= GuestAddressWindow.End, $"0x{moved:X}");
        // Up to the edge it is served.
        var last = GuestAddressWindow.End - 0x20_0000;
        Assert.Equal(last, MapAtHint(test, last, 0x20_0000, offset: 0x40_0000));
    }

    // A reservation holds no memory yet: what a title maps in it later names its own address, so it is still placed
    // where accesses need no translation. So is everything when the switch is off.
    [NativeX64Fact]
    public void AReservationAndASwitchedOffHintStayOutOfTheWindow()
    {
        if (!Supported) return;
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x40_0000);
        const ulong hint = 0x10_0000_0000;
        Assert.True(test.Context.TryWriteUInt64(test.Output, hint));
        test.Context[CpuRegister.Rdi] = test.Output;
        test.Context[CpuRegister.Rsi] = 0x100_0000;
        test.Context[CpuRegister.Rdx] = 0;
        test.Context[CpuRegister.Rcx] = 0x20_0000;
        Assert.Equal(0, KernelRuntimeCompatExports.KernelReserveVirtualRange(test.Context));
        Assert.True(test.Context.TryReadUInt64(test.Output, out var reserved));
        Assert.True(reserved >= GuestAddressWindow.End, $"0x{reserved:X}");

        GuestVaHole.GrantsHintOverride = false;
        var moved = MapAtHint(test, hint, 0x20_0000, offset: 0);
        Assert.True(moved >= GuestAddressWindow.End, $"0x{moved:X}");
    }

    [Fact]
    public void ATitleGetsOneOfTheTwoSchemes()
    {
        // Translated: nothing moves and nothing is refused.
        Assert.True(GuestVaHole.Translates);
        Assert.False(GuestVaHole.Relocates);
        Assert.Equal(0x20_0000_0000UL, GuestVaHole.TranslateRange(0x20_0000_0000, 0x1_0000));
        Assert.False(GuestVaHole.IsFixedRequestBlocked(0x20_0000_0000, 0x1_0000));
        // Not translated: moved above the window, as before.
        GuestVaHole.TranslatesOverride = false;
        Assert.True(GuestVaHole.Relocates);
        Assert.Equal(0x90_0000_0000UL, GuestVaHole.TranslateRange(0x20_0000_0000, 0x1_0000));
        // A twin is no address of the kernel's under either.
        Assert.Equal(0x20_0000_0000UL, GuestVaHole.TranslateRange(0x20_0000_0000 + TwinOffset, 0));
    }

    [Fact]
    public void ArenaBasesMoveOnlyWhereOneStoredBaseCarriesTheWholeArena()
    {
        // RAGE: movabs rax, 0x1000000000; lea rdi, [rip+..]; mov esi, ..; mov rdx, rbx; mov [rip+..], rax
        byte[] storedBase =
        [
            0x48, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x48, 0x8D, 0x3D, 0x11, 0x22, 0x33, 0x44,
            0xBE, 0x01, 0x02, 0x03, 0x04, 0x48, 0x89, 0xDA, 0x48, 0x89, 0x05, 0x55, 0x66, 0x77, 0x00,
        ];
        // movabs r15, 0x1000000000; lea rdi, [rbp-0x48]; mov esi, 1; xor edx, edx: the base for a one-entry batch map,
        // in a title that computes window addresses in many other places.
        byte[] batchBase =
        [
            0x49, 0xBF, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x48, 0x8D, 0x7D, 0xB8, 0xBE, 0x01, 0x00, 0x00, 0x00, 0x31, 0xD2,
        ];
        byte[] both = [.. batchBase, .. storedBase];
        foreach (var (code, translated) in new[] { (storedBase, true), (batchBase, false), (both, true) })
        {
            var sites = GuestVaHolePatcher.FindArenaBaseSites(code);
            Assert.NotEmpty(sites);
            Assert.True(GuestVaHolePatcher.MovesArenaBases(code, sites, translates: false));
            Assert.Equal(translated, GuestVaHolePatcher.MovesArenaBases(code, sites, translates: true));
        }
    }

    private static unsafe void WriteHost(ulong address, ulong value) => *(ulong*)GuestAddressWindow.ToHost(address) = value;

    private static unsafe ulong ReadHost(ulong address) => *(ulong*)GuestAddressWindow.ToHost(address);
}
