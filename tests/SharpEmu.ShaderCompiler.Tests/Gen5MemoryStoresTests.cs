// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.ShaderCompiler.Tests;

public sealed class Gen5MemoryStoresTests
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
}
