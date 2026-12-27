// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

/// <summary>What a program can store through a buffer is only narrowed down where its code leaves no other place for a store.</summary>
public sealed class FixedBufferStoresTests
{
    // The runs of the buffer whose V# is in s[register:register + 3].
    private static (uint Offset, uint Size)[]? Runs(uint register, params Gen5ShaderInstruction[] code)
    {
        var plan = Extract(Program([.. code, EndProgram(0x100)]), userDataCount: 12);
        var access = Array.FindIndex(plan.Memory.Entries.ToArray(), memory =>
            code.First(instruction => instruction.Pc == memory.Pc).Control is Gen5BufferMemoryControl control && control.ScalarResource == register);
        return FixedBufferStores.Find(plan)?[plan.Memory[access].Resource]?.Select(static run => (run.Offset, run.Size)).ToArray();
    }

    [Fact]
    public void StoresAtConstantOffsetsAreTheirOwnBytes()
    {
        Assert.Equal([(0x10u, 8u), (0x68u, 4u), (0x78u, 12u)],
            Runs(0, BufferStore(0, 0, 0x7C, 2), BufferStore(8, 0, 0x68), BufferStore(16, 0, 0x10, 2), BufferStore(24, 0, 0x78)));
        Assert.Equal([(0x20u, 4u)], Runs(0, BufferLoad(0, 0, 0x40), BufferAtomicAdd(8, 0, 0x20)));
        // Part of a dword is the dword.
        Assert.Equal([(4u, 4u)], Runs(0, BufferAccess(0, "BufferStoreShort", 0, 6)));
    }

    [Fact]
    public void OneStoreThatMayLandAnywhereMakesItTheWholeBuffer()
    {
        var known = BufferStore(0, 0, 0x10);
        Assert.NotNull(Runs(0, known));
        Assert.Null(Runs(0, known, BufferAccess(8, "BufferStoreDword", 0, 0x20, indexEnabled: true)));
        Assert.Null(Runs(0, known, BufferAccess(8, "BufferStoreDword", 0, 0x20, offsetEnabled: true)));
        Assert.Null(Runs(0, known, BufferAccess(8, "BufferAtomicAdd", 0, 0x20, indexEnabled: true)));
        // The scalar offset is a register's.
        var store = BufferStore(8, 0, 0x20);
        Assert.Null(Runs(0, known, store with { Sources = [store.Sources[0], store.Sources[1], Gen5Operand.Scalar(9), .. store.Sources.Skip(3)] }));
        // How much a formatted store writes is the V#'s to say.
        Assert.Null(Runs(0, known, BufferStore(8, 0, 0x20, formatted: true)));
    }

    [Fact]
    public void EachBufferIsJudgedByItsOwnStores()
    {
        Gen5ShaderInstruction[] code = [BufferStore(0, 0, 0x10), BufferAccess(8, "BufferStoreDword", 4, 0, indexEnabled: true)];
        Assert.Equal([(0x10u, 4u)], Runs(0, code));
        Assert.Null(Runs(4, code));
    }

    [Fact]
    public void ManyRunsAreOneWrite()
    {
        Gen5ShaderInstruction[] Stores(int count) => [.. Enumerable.Range(0, count).Select(static index => BufferStore((uint)index * 8, 0, index * 8))];
        Assert.Equal(FixedBufferStores.MaxRuns, Runs(0, Stores(FixedBufferStores.MaxRuns))!.Length);
        Assert.Null(Runs(0, Stores(FixedBufferStores.MaxRuns + 1)));
    }
}
