// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Loader;
using SharpEmu.Core.Memory;
using Xunit;

namespace SharpEmu.Libs.Tests.Loader;

// The arena-base loads macOS 27's guard over [0x10_0000_0000, 0x70_0000_0000) makes the loader move:
// RAGE's stored streaming arena base and the bases loaded for a one-entry sceKernelBatchMap.
public sealed class GuestVaHolePatcherTests
{
    [Fact]
    public void TheArenaBaseLoadsAreFoundAndOtherLoadsOfTheConstantAreNot()
    {
        byte[] code =
        [
            0x90,
            // RAGE: movabs rax, 0x1000000000; lea rdi, [rip+..]; mov esi, ..; mov rdx, rbx; mov [rip+..], rax
            0x48, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
            0x48, 0x8D, 0x3D, 0x11, 0x22, 0x33, 0x44,
            0xBE, 0x01, 0x02, 0x03, 0x04,
            0x48, 0x89, 0xDA,
            0x48, 0x89, 0x05, 0x55, 0x66, 0x77, 0x00,
            // Ghost of Tsushima: movabs r15, 0x1000000000; lea rdi, [rbp-0x48]; mov esi, 1; xor edx, edx
            0x49, 0xBF, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
            0x48, 0x8D, 0x7D, 0xB8,
            0xBE, 0x01, 0x00, 0x00, 0x00,
            0x31, 0xD2,
            // A range check: movabs rdx, 0x1000000000; cmp rax, rdx; jb
            0x48, 0xBA, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
            0x48, 0x39, 0xD0, 0x72, 0x2C,
            // The batch shape with two entries is not one arena's map.
            0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
            0x48, 0x8D, 0x7D, 0xC0,
            0xBE, 0x02, 0x00, 0x00, 0x00,
            0x31, 0xD2,
            // A second arena whose base is stored into the entry first: movabs r12, 0x1100000000;
            // mov [rbp-0x48], r12; lea rdi, [rbp-0x48]; mov esi, 1; xor edx, edx  (offset 90, setup at 100)
            0x49, 0xBC, 0x00, 0x00, 0x00, 0x00, 0x11, 0x00, 0x00, 0x00,
            0x4C, 0x89, 0x65, 0xB8,
            0x48, 0x8D, 0x7D, 0xB8,
            0xBE, 0x01, 0x00, 0x00, 0x00,
            0x31, 0xD2,
            // A third chosen on another path: movabs r12, 0x1500000000; mov [r14+0xa0], rbx; jmp to the
            // store above (offset 115; the jmp ends at 137, the setup is at 100: rel32 = -37)
            0x49, 0xBC, 0x00, 0x00, 0x00, 0x00, 0x15, 0x00, 0x00, 0x00,
            0x49, 0x89, 0x9E, 0xA0, 0x00, 0x00, 0x00,
            0xE9, 0xDB, 0xFF, 0xFF, 0xFF,
            // An unaligned constant in the window is not an arena base.
            0x48, 0xB9, 0x18, 0x00, 0x00, 0x00, 0x30, 0x00, 0x00, 0x00,
            0x4C, 0x89, 0x65, 0xB8,
            0x48, 0x8D, 0x7D, 0xB8,
            0xBE, 0x01, 0x00, 0x00, 0x00,
            0x31, 0xD2,
        ];

        Assert.Equal(
            [new(1, 0x10_0000_0000), new(33, 0x10_0000_0000), new(90, 0x11_0000_0000), new(115, 0x15_0000_0000)],
            GuestVaHolePatcher.FindArenaBaseSites(code));
    }

    // The allocator of a newer RAGE build: the reservation's address comes from a global. The flags are what tells it from another
    // use of a global: without NO_OVERWRITE | FIXED at 64 KiB pages it is some other call.
    [Theory]
    [InlineData(0x90, true)]
    [InlineData(0x10, false)]
    public void TheGlobalARageArenaIsHandedOutFromIsFound(byte flags, bool found)
    {
        byte[] code =
        [
            0x90, 0x90,
            0x48, 0x8D, 0x7D, 0xD8,                   // lea rdi, [rbp-0x28]
            0xB9, 0x00, 0x00, 0x01, 0x00,             // mov ecx, 0x10000
            0xBA, flags, 0x00, 0x40, 0x00,            // mov edx, 0x4000xx
            0x48, 0x89, 0xDE,                         // mov rsi, rbx
            0x49, 0x8B, 0x07,                         // mov rax, [r15]
            0x48, 0x89, 0x45, 0xE0,                   // mov [rbp-0x20], rax
            0x48, 0x8B, 0x05, 0x00, 0x10, 0x00, 0x00, // mov rax, [rip+0x1000]
            0x48, 0x89, 0x07,                         // mov [rdi], rax
            0xE8, 0x00, 0x00, 0x00, 0x00,             // call
        ];

        Assert.Equal(found ? [2L + 31 + 0x1000] : [], GuestVaHolePatcher.FindArenaCursors(code));
        Assert.Empty(GuestVaHolePatcher.FindArenaCursors(code.AsSpan(0, code.Length - 5)));
    }

    private const ulong Shift = 0x70_0000_0000;

    // Ghost of Tsushima's engine: arenas mapped by one-entry batches, everything else out of three regions, and code that tells
    // the arenas apart by the address. With that, all of it can move together and the title needs no translation.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnEngineThatDescribesAllOfItsMemoryMovesWhole(bool translates)
    {
        var code = RegionEngine();
        byte[] expected =
        [
            .. OneEntryBatch(0x80_0000_0000), .. OneEntryBatch(0x85_0000_0000),
            .. Region(0x84_0000_0000, 0x1_0000_0000, integerStores: true),
            .. RegionWithComputedSize(0x90_0000_0000),
            // The last region ended where the user range ends, and still does.
            .. Region(0xA0_0000_0000, 0x5C_0000_0000),
            .. ArenaOfAddress(-0x80_0000_0000), .. ArenaOfListEntry(-0x80_0000_0000),
            // and rax, -0x1000000; cmp eax, 0x85000000; jne
            0x48, 0x25, 0x00, 0x00, 0x00, 0xFF, 0x40, 0x3D, 0x00, 0x00, 0x00, 0x85, 0x75, 0x05,
            .. NoAddresses,
        ];

        Assert.Equal(expected, Move(code, translates, out var moved));
        Assert.Equal(9, moved);
    }

    [Fact]
    public void AnEngineOfRegionsStaysTranslatedWhenToldTo()
    {
        var code = RegionEngine();
        Assert.Equal(code, Move(code, translates: true, out var moved, regionsMove: false));
        Assert.Equal(0, moved);
    }

    public static TheoryData<string, byte[]> UnknownUses => new()
    {
        // and rax, rcx: the constant is a mask here.
        { "-0x1000000000", [.. RegionEngine(), 0x48, 0xB9, 0x00, 0x00, 0x00, 0x00, 0xF0, 0xFF, 0xFF, 0xFF, 0x48, 0x21, 0xC8, 0x48, 0xC1, 0xE8, 0x20, 0xC3] },
        // The difference is used whole, not by its upper half: add rcx, rdi; mov [rsi], rcx; ret
        { "-0x1000000000", [.. RegionEngine(), 0x48, 0xB9, 0x00, 0x00, 0x00, 0x00, 0xF0, 0xFF, 0xFF, 0xFF, 0x48, 0x01, 0xF9, 0x48, 0x89, 0x0E, 0xC3] },
        // A distance from another arena is one of the same kind, and has to be of a known shape as well: sub rax, rcx
        { "-0x1500000000", [.. RegionEngine(), 0x48, 0xB9, 0x00, 0x00, 0x00, 0x00, 0xEB, 0xFF, 0xFF, 0xFF, 0x48, 0x29, 0xC8, 0xC3] },
        // cmp rax, 0x15000000 of a value that was not masked to the arena.
        { "0x1500000000 / 256", [.. RegionEngine(), 0x48, 0x3D, 0x00, 0x00, 0x00, 0x15, 0x75, 0x05] },
        // An order, which a compare of the lower half alone would not keep: jb
        { "0x1500000000 / 256", [.. RegionEngine(), 0x48, 0x25, 0x00, 0x00, 0x00, 0xFF, 0x48, 0x3D, 0x00, 0x00, 0x00, 0x15, 0x72, 0x05] },
        // An arena nothing here maps.
        { "0x1300000000 / 256", [.. RegionEngine(), 0x48, 0x25, 0x00, 0x00, 0x00, 0xFF, 0x48, 0x3D, 0x00, 0x00, 0x00, 0x13, 0x75, 0x05] },
        // A region whose size comes from a register that was loaded too far away, or written since.
        { "0x2000000000", [.. RegionEngine(), .. RegionWithComputedSize(0x20_0000_0000).AsSpan(10)] },
        { "0x2000000000", [.. RegionEngine(), .. RegionWithComputedSize(0x20_0000_0000).AsSpan(0, 10), 0x4D, 0x31, 0xFF, .. RegionWithComputedSize(0x20_0000_0000).AsSpan(10)] },
        // Without the region that holds the rest of the user area, memory outside of all of them comes from somewhere else.
        { "do not cover", [.. OneEntryBatch(0x10_0000_0000), .. Region(0x14_0000_0000, 0x1_0000_0000)] },
    };

    // One use that is not understood, and the whole title stays as it is, translated.
    [Theory]
    [MemberData(nameof(UnknownUses))]
    public void NothingMovesWhenOneUseOfAnArenaIsUnknown(string reason, byte[] code)
    {
        var plan = GuestVaHolePatcher.PlanRegionMoves(code, GuestVaHolePatcher.FindArenaBaseSites(code), Shift);
        Assert.Contains(reason, plan?.Refusal);
        Assert.Equal(code, Move(code, translates: true, out var moved));
        Assert.Equal(0, moved);
    }

    // The user range ends at 0xFC_0000_0000: here the last region, or the last arena, would start there or later.
    [Theory]
    [InlineData(0xCC_0000_0000, "region at 0x3000000000 does not fit")]
    [InlineData(0xE8_0000_0000, "arena at 0x1500000000 does not fit")]
    public void AnArenaThatWouldLeaveTheUserRangeStays(ulong shift, string reason)
    {
        var code = RegionEngine();
        var plan = GuestVaHolePatcher.PlanRegionMoves(code, GuestVaHolePatcher.FindArenaBaseSites(code), shift);
        Assert.Contains(reason, plan?.Refusal);
    }

    [Fact]
    public void CodeWithoutRegionsHasNoPlan()
    {
        byte[] code = [.. OneEntryBatch(0x10_0000_0000), .. ArenaOfAddress(-0x10_0000_0000), .. NoAddresses];
        Assert.Null(GuestVaHolePatcher.PlanRegionMoves(code, GuestVaHolePatcher.FindArenaBaseSites(code), Shift));
        Assert.Equal(code, Move(code, translates: true, out _));
    }

    [Fact]
    public void AWriteThatFailsTakesTheOthersBack()
    {
        using var memory = new PhysicalVirtualMemory();
        Assert.True(memory.TryAllocateAtOrAbove(0x2_0000_0000, 0x4000, executable: false, 0x4000, out var start));
        byte[] code = [1, 2, 3, 4];
        Assert.True(memory.TryWrite(start, code));
        GuestVaHolePatcher.CodeEdit[] edits = [new(0, [9, 9], ""), new(3, [9], ""), new(0x7FFF_0000, [9], "")];

        Assert.False(GuestVaHolePatcher.TryApply(memory, start, code, edits));
        var actual = new byte[4];
        Assert.True(memory.TryRead(start, actual));
        Assert.Equal(code, actual);
    }

    private static byte[] Move(byte[] code, bool translates, out int moved, bool regionsMove = true)
    {
        using var memory = new PhysicalVirtualMemory();
        Assert.True(memory.TryAllocateAtOrAbove(0x2_0000_0000, 0x4000, executable: false, 0x4000, out var start));
        Assert.True(memory.TryWrite(start, code));
        moved = GuestVaHolePatcher.MoveArenas(memory, start, code, translates, regionsMove, Shift);
        var actual = new byte[code.Length];
        Assert.True(memory.TryRead(start, actual));
        return actual;
    }

    private static byte[] RegionEngine() =>
    [
        .. OneEntryBatch(0x10_0000_0000), .. OneEntryBatch(0x15_0000_0000),
        .. Region(0x14_0000_0000, 0x1_0000_0000, integerStores: true),
        .. RegionWithComputedSize(0x20_0000_0000),
        .. Region(0x30_0000_0000, 0xCC_0000_0000),
        .. ArenaOfAddress(-0x10_0000_0000), .. ArenaOfListEntry(-0x10_0000_0000),
        // and rax, -0x1000000; cmp rax, 0x15000000; jne
        0x48, 0x25, 0x00, 0x00, 0x00, 0xFF, 0x48, 0x3D, 0x00, 0x00, 0x00, 0x15, 0x75, 0x05,
        .. NoAddresses,
    ];

    // The same values where they are no addresses.
    private static readonly byte[] NoAddresses =
    [
        // An empty list that grows by 20: movabs rcx, 0x1400000000; mov [rbx+0x38], rcx
        0x48, 0xB9, 0x00, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x48, 0x89, 0x4B, 0x38,
        // A limit for the distance from the first arena: movabs rdx, 0x1000000000; cmp rax, rdx; jb
        0x48, 0xBA, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x48, 0x39, 0xD0, 0x72, 0x2C,
        // A bit: movabs rax, 0x2000000000; and rax, [rcx+0x40]
        0x48, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x48, 0x23, 0x41, 0x40,
        // An id: cmp eax, 0x10000000; je
        0x3D, 0x00, 0x00, 0x00, 0x10, 0x74, 0x02,
        0xC3,
    ];

    // movabs r15, base; lea rdi, [rbp-0x48]; mov esi, 1; xor edx, edx; ret
    private static byte[] OneEntryBatch(ulong arena) =>
        [0x49, 0xBF, .. BitConverter.GetBytes(arena), 0x48, 0x8D, 0x7D, 0xB8, 0xBE, 0x01, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3];

    // movabs rax, base; vmovups or vmovdqu [rbx], ymm0; mov qword [rbx+0x20], 0; vxorps or vpxor xmm0, xmm0, xmm0; mov [rbx+0x28], rax
    private static byte[] RegionHead(ulong arena, bool integerStores)
    {
        byte[] store = integerStores ? [0xC5, 0xFE, 0x7F, 0x03] : [0xC5, 0xFC, 0x11, 0x03];
        byte[] clear = integerStores ? [0xC5, 0xF9, 0xEF, 0xC0] : [0xC5, 0xF8, 0x57, 0xC0];
        return
        [
            0x48, 0xB8, .. BitConverter.GetBytes(arena), .. store, 0x48, 0xC7, 0x43, 0x20, 0x00, 0x00, 0x00, 0x00, .. clear,
            0x48, 0x89, 0x43, 0x28,
        ];
    }

    // mov [rbx+0x30], rax; mov dword [rbx+0x38], 0x1000000; ret
    private static readonly byte[] RegionEnd = [0x48, 0x89, 0x43, 0x30, 0xC7, 0x43, 0x38, 0x00, 0x00, 0x00, 0x01, 0xC3];

    private static byte[] Region(ulong arena, ulong size, bool integerStores = false) =>
        [.. RegionHead(arena, integerStores), 0x48, 0xB8, .. BitConverter.GetBytes(size), .. RegionEnd];

    // movabs r15, 0xFBFACDF8C; inc dword [rip+0x10]; (head); lea rax, [r15+0x40532074]: 0x10_0000_0000
    private static byte[] RegionWithComputedSize(ulong arena) =>
    [
        0x49, 0xBF, .. BitConverter.GetBytes(0xF_BFAC_DF8CUL), 0xFF, 0x05, 0x10, 0x00, 0x00, 0x00, .. RegionHead(arena, integerStores: false),
        0x49, 0x8D, 0x87, 0x74, 0x20, 0x53, 0x40, .. RegionEnd,
    ];

    // movabs rcx, -base; shl rdi, 8; add rcx, rdi; mov rdx, rcx; shr rdx, 32; ret
    private static byte[] ArenaOfAddress(long negatedBase) =>
    [
        0x48, 0xB9, .. BitConverter.GetBytes(negatedBase), 0x48, 0xC1, 0xE7, 0x08, 0x48, 0x01, 0xF9, 0x48, 0x89, 0xCA, 0x48, 0xC1, 0xEA, 0x20, 0xC3,
    ];

    // movabs r15, -base; test rsi, rsi; je +5; mov rax, [rsi+8]; lea rax, [rsi+r15]; mov rcx, rax; shr rcx, 32; ret
    private static byte[] ArenaOfListEntry(long negatedBase) =>
    [
        0x49, 0xBF, .. BitConverter.GetBytes(negatedBase), 0x48, 0x85, 0xF6, 0x74, 0x05, 0x48, 0x8B, 0x46, 0x08,
        0x4A, 0x8D, 0x04, 0x3E, 0x48, 0x89, 0xC1, 0x48, 0xC1, 0xE9, 0x20, 0xC3,
    ];
}
