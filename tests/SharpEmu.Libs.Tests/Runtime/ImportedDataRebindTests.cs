// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Core.Loader;
using SharpEmu.Core.Memory;
using SharpEmu.Core.Runtime;
using Xunit;

namespace SharpEmu.Libs.Tests.Runtime;

public sealed class ImportedDataRebindTests
{
    private const ulong Slots = 0x1000;
    private const ulong AllocatorHook = 0x5_0000, LateSymbol = 0x6_0000, GamesOwnHook = 0x7777;

    [Fact]
    public void AModuleLoadedDuringTheGameLeavesPointersTheGameReplacedAlone()
    {
        var memory = new VirtualMemory();
        memory.Map(Slots, 0x100, 0, [], ProgramHeaderFlags.Read | ProgramHeaderFlags.Write);
        var image = new SelfImage(false, default, [], [], importedRelocations:
        [
            new ImportedSymbolRelocation(Slots, 0x10, "hook", IsData: true),
            new ImportedSymbolRelocation(Slots + 8, 0, "late", IsData: true),
            new ImportedSymbolRelocation(Slots + 16, 0, "hook", IsData: false),
        ]);
        var symbols = new Dictionary<string, ulong> { ["hook"] = AllocatorHook };
        var bound = new HashSet<ulong>();

        var unresolved = 0;
        Assert.Equal(1, SharpEmuRuntime.RebindImportedDataSymbols(memory, image, symbols, bound, ref unresolved));
        Assert.Equal(1, unresolved);
        Assert.Equal(AllocatorHook + 0x10, Read(memory, Slots));

        // The game puts its own pointer into the writable slot, then loads a module that defines the missing symbol.
        Assert.True(memory.TryWrite(Slots, BitConverter.GetBytes(GamesOwnHook)));
        symbols["late"] = LateSymbol;
        unresolved = 0;
        Assert.Equal(1, SharpEmuRuntime.RebindImportedDataSymbols(memory, image, symbols, bound, ref unresolved));

        Assert.Equal(0, unresolved);
        Assert.Equal(GamesOwnHook, Read(memory, Slots));
        Assert.Equal(LateSymbol, Read(memory, Slots + 8));
        Assert.Equal(0UL, Read(memory, Slots + 16));
    }

    private static ulong Read(VirtualMemory memory, ulong address)
    {
        Span<byte> value = stackalloc byte[8];
        Assert.True(memory.TryRead(address, value));
        return BinaryPrimitives.ReadUInt64LittleEndian(value);
    }
}
