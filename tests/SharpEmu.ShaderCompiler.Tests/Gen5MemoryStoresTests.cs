// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests;

public sealed partial class Gen5MemoryStoresTests
{
    [Theory]
    [InlineData("BufferStoreDword", true)]
    [InlineData("TBufferStoreFormatXyzw", true)]
    [InlineData("BufferAtomicAdd", true)]
    [InlineData("ImageStoreMip", true)]
    [InlineData("ImageAtomicSmax", true)]
    [InlineData("GlobalStoreDwordx2", true)]
    [InlineData("GlobalAtomicCmpswap", true)]
    [InlineData("StoreDword", true)]
    [InlineData("AtomicOrX2", true)]
    [InlineData("DsAppend", true)]
    [InlineData("DsOrderedCount", true)]
    [InlineData("SSwappcB64", true)]
    [InlineData("SSetpcB64", true)]
    [InlineData("SCallB64", true)]
    [InlineData("ScratchStoreDword", false)]
    [InlineData("BufferLoadDword", false)]
    [InlineData("ImageSample", false)]
    [InlineData("VInterpP1llF16", false)]
    [InlineData("Exp", false)]
    [InlineData("SEndpgm", false)]
    public void AnInstructionThatCanStoreIsNamed(string opcode, bool stores)
    {
        Gen5ShaderInstruction Instruction(uint pc, string name) => new(pc, Gen5ShaderEncoding.Sopp, name, [0], [], [], null);

        Assert.Equal(stores, Gen5MemoryStores.MayStore(opcode));
        Assert.Equal(stores, Gen5MemoryStores.MayStore(
            new Gen5ShaderProgram(0x1000, [Instruction(0, "SNop"), Instruction(4, opcode), Instruction(8, "SEndpgm")])));
    }

    // buffer_store_dword v0, s[0:3], 0 against buffer_load_dword of the same operands, as the decoder names them.
    [Theory]
    [InlineData(0x1Cu, true)]
    [InlineData(0x0Cu, false)]
    public void ADecodedProgramIsAskedByItsInstructions(uint operation, bool stores) =>
        Assert.Equal(stores, Gen5MemoryStores.MayStore(DecodeHarness.Decode(0xE0000000u | (operation << 18), 0x80000000u, 0xBF810000u)));

    // Every name the decoder has for an instruction that reaches memory: what is not asked for as a store has to be one of
    // the reads, so a store with another spelling, or a new one, does not go by unnoticed.
    [Fact]
    public void WhatTheDecoderNamesIsAReadOrMayStore()
    {
        List<(uint Word, uint Extra)> words = [];
        for (var op = 0u; op < 256; op++)
        {
            words.Add((0xD8000000u | (op << 18), 0));                               // DS, LDS
            words.Add((0xD8020000u | (op << 18), 0));                               // DS, GDS
            words.Add((0xE0000000u | (op << 18), 0));                               // MUBUF
            words.Add((0xF0000000u | ((op & 0x7F) << 18) | (op >> 7), 0));          // MIMG
            words.Add((0xF4000000u | (op << 18), 0));                               // SMEM
            if (op < 128) words.AddRange(Enumerable.Range(0, 3).Select(segment => (0xDC000000u | (op << 18) | ((uint)segment << 14), 0u))); // FLAT
            if (op < 32) words.Add((0xC0000000u | (op << 22), 0));                  // SMRD
            if (op < 16) words.Add((0xE8000000u | ((op & 7) << 16), (op >> 3) << 21)); // MTBUF
        }

        var names = Names(words);
        Assert.Superset(new HashSet<string>
        {
            "BufferStoreDwordx3", "BufferStoreFormatD16HiX", "BufferAtomicFcmpswapX2", "TBufferStoreFormatD16Xyzw", "GlobalAtomicCsub",
            "GlobalStoreDwordAddtid", "FlatStoreByteD16Hi", "ImageStoreMipPck", "ImageAtomicFmin", "DsOrderedCount", "ScratchStoreDword",
        }, names);
        foreach (var name in names)
        {
            Assert.True(Gen5MemoryStores.MayStore(name) != ReadsOnly().IsMatch(name), name);
        }
    }

    // And for one that goes on at an address, in code that is not part of the program.
    [Fact]
    public void WhatTheDecoderNamesAsAJumpToAnAddressMayStore()
    {
        List<(uint Word, uint Extra)> words = [];
        for (var op = 0u; op < 256; op++)
        {
            words.Add((0xBE800000u | (op << 8), 0));                                // SOP1
            if (op < 128) words.Add((0xBF000000u | (op << 16), 0));                 // SOPC
            if (op < 128) words.Add((0xBF800000u | (op << 16), 0));                 // SOPP
            if (op < 32) words.Add((0xB0000000u | (op << 23), 0));                  // SOPK
            if (op < 0x60) words.Add((0x80000000u | (op << 23), 0));                // SOP2
        }

        var names = Names(words);
        Assert.Equal(["SCallB64", "SRfeB64", "SSetpcB64", "SSwappcB64"], names.Where(Gen5MemoryStores.MayStore).Order(StringComparer.Ordinal));
        Assert.All(names.Where(static name => LeavesTheProgram().IsMatch(name)), static name => Assert.True(Gen5MemoryStores.MayStore(name), name));
    }

    // Scratch is the thread's own; the last ones write back or drop what caches hold, and read a clock or a mapping.
    [GeneratedRegex("^(T?Buffer|Flat|Global|S|SBuffer)Load|^Image(Load|MsaaLoad|Sample|Gather4|GetLod|GetResinfo|Bvh)|^Scratch|" +
        "^BufferGl[01]Inv$|^S(Gl1Inv|DcacheInv|DcacheWb|Memtime|Memrealtime|AtcProbe|AtcProbeBuffer)$")]
    private static partial Regex ReadsOnly();

    [GeneratedRegex("Setpc|Swappc|Call|Rfe|Fork|Join")]
    private static partial Regex LeavesTheProgram();

    private static HashSet<string> Names(IEnumerable<(uint Word, uint Extra)> words)
    {
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (var (word, extra) in words)
        {
            if (DecodeHarness.TryName(word, extra, out var name)) names.Add(name);
        }

        return names;
    }
}
