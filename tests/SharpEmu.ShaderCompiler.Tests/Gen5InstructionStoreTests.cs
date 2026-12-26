// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests;

public sealed class Gen5InstructionStoreTests
{
    private static IReadOnlyList<Gen5ShaderInstruction> Decode() => [MoveScalar(0, 4, 1), MoveScalar(4, 5, 2), EndProgram(8)];

    // Its own method: the caller's frame would keep the list alive.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Gen5ShaderProgram Program() => new(0x1000, Decode());

    // Two looks without a read in between; the timer may add looks of its own, which only release sooner.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void LetGo(Gen5InstructionStore store)
    {
        store.ReleaseIfUnused();
        store.ReleaseIfUnused();
        Assert.False(store.IsHeld);
    }

    [Fact]
    public void AnUnusedListIsCollectedAndTheNextReaderDecodesItAgain()
    {
        var decodes = 0;
        var program = Program();
        program.DecodeAgainWith(() =>
        {
            decodes++;
            return Decode();
        });
        var before = First(program);
        var pcs = Pcs(program);

        LetGo(program.InstructionStore);
        GC.Collect();

        Assert.False(before.IsAlive);
        Assert.Equal(3, program.InstructionCount);
        Assert.Equal(0, decodes);
        Assert.Equal(pcs, Pcs(program));
        Assert.Same(program.Instructions, program.Instructions);
        Assert.Equal(1, decodes);
    }

    [Fact]
    public void AListReadSinceTheLastLookStays()
    {
        var program = Program();
        program.DecodeAgainWith(static () => throw new InvalidOperationException("not needed"));
        var store = program.InstructionStore;
        for (var look = 0; look < 4; look++)
        {
            Assert.Equal(3, program.Instructions.Count);
            Assert.False(store.ReleaseIfUnused());
            Assert.True(store.IsHeld);
        }
    }

    [Fact]
    public void WhoeverStillHoldsTheListGetsTheSameObjectsAgain()
    {
        var program = Program();
        program.DecodeAgainWith(static () => throw new InvalidOperationException("not needed"));
        var held = program.Instructions;

        LetGo(program.InstructionStore);
        GC.Collect();

        Assert.Same(held, program.Instructions);
        GC.KeepAlive(held);
    }

    [Fact]
    public void ACopyWithOtherPropertiesSharesTheListAndOneWithOtherInstructionsDoesNot()
    {
        var program = Program();
        program.DecodeAgainWith(Decode);
        var moved = program with { Address = 0x2000 };
        var rewritten = program with { Instructions = [EndProgram(0)] };

        LetGo(program.InstructionStore);

        Assert.Same(program.Instructions, moved.Instructions);
        Assert.Same(program.InstructionStore, moved.InstructionStore);
        Assert.Single(rewritten.Instructions);
        Assert.True(rewritten.InstructionStore.IsHeld);
    }

    [Fact]
    public void AProgramStaysTheSameKeyWhileItsListComesAndGoes()
    {
        var program = Program();
        program.DecodeAgainWith(Decode);
        var known = new Dictionary<Gen5ShaderProgram, bool> { [program] = true };

        LetGo(program.InstructionStore);
        Assert.True(known.ContainsKey(program));
        Assert.Equal(3, program.Instructions.Count);
        Assert.True(known.ContainsKey(program));
        Assert.True(known.ContainsKey(program with { }));
        Assert.False(known.ContainsKey(Program()));
    }

    [Fact]
    public void OtherInstructionsFromTheSecondDecodeAreRefused()
    {
        var program = Program();
        program.DecodeAgainWith(static () => [EndProgram(0)]);
        LetGo(program.InstructionStore);
        GC.Collect();

        Assert.Throws<InvalidOperationException>(() => program.Instructions);
    }

    [Fact]
    public void ManyReadersAtOnceGetOneList()
    {
        var program = Program();
        var decodes = 0;
        program.DecodeAgainWith(() =>
        {
            Interlocked.Increment(ref decodes);
            return Decode();
        });
        for (var round = 0; round < 50; round++)
        {
            LetGo(program.InstructionStore);
            var lists = new IReadOnlyList<Gen5ShaderInstruction>[4];
            Parallel.For(0, lists.Length, index => lists[index] = program.Instructions);
            Assert.All(lists, list => Assert.Same(lists[0], list));
        }

        Assert.InRange(decodes, 0, 50);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference First(Gen5ShaderProgram program) => new(program.Instructions[0]);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static uint[] Pcs(Gen5ShaderProgram program) => [.. program.Instructions.Select(static instruction => instruction.Pc)];
}
