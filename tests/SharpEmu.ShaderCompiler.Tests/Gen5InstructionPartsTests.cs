// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.ShaderCompiler.Tests;

// Equal parts of decoded instructions are one object, and sharing never changes what an instruction says.
public sealed class Gen5InstructionPartsTests
{
    private const uint MoveV1ToV0 = 0x7E000301;     // v_mov_b32 v0, v1
    private const uint MoveV1ToV2 = 0x7E040301;     // v_mov_b32 v2, v1
    private const uint EndProgram = 0xBF810000;

    [Fact]
    public void EqualInstructionsShareTheirPartsAndKeepTheirOwnPlace()
    {
        var program = DecodeHarness.Decode(MoveV1ToV0, MoveV1ToV2, MoveV1ToV0, EndProgram);
        var (first, other, again) = (program.Instructions[0], program.Instructions[1], program.Instructions[2]);

        Assert.Same(first.Words, again.Words);
        Assert.Same(first.Sources, again.Sources);
        Assert.Same(first.Destinations, again.Destinations);
        Assert.Same(first.Sources, other.Sources);
        Assert.NotEqual(first.Pc, again.Pc);

        Assert.Equal([MoveV1ToV0], first.Words);
        Assert.Equal([MoveV1ToV2], other.Words);
        Assert.Equal([Gen5Operand.Vector(1)], first.Sources);
        Assert.Equal([Gen5Operand.Vector(0)], first.Destinations);
        Assert.Equal([Gen5Operand.Vector(2)], other.Destinations);
    }

    [Fact]
    public void AnotherProgramSharesThemToo()
    {
        var one = DecodeHarness.Decode(MoveV1ToV0, EndProgram).Instructions[0];
        var two = DecodeHarness.Decode(MoveV1ToV0, EndProgram).Instructions[0];

        Assert.NotSame(one, two);
        Assert.Same(one.Words, two.Words);
        Assert.Same(one.Sources, two.Sources);
    }

    // Far more contents than slots, from several threads at once: whatever a slot held, the answer has the asked content.
    [Fact]
    public void TheAnswerAlwaysHasTheAskedContent()
    {
        const int contents = Gen5InstructionParts.Slots * 3;
        Parallel.For(0, 4, worker =>
        {
            var random = new Random(worker);
            for (var round = 0; round < contents; round++)
            {
                var value = (uint)random.Next(contents);
                uint[] words = (value % 3) switch { 0 => [value], 1 => [value, value ^ 7], _ => [value, 0, value] };
                if (!Gen5InstructionParts.Share([.. words]).AsSpan().SequenceEqual(words)) throw new InvalidOperationException($"words of {value}");

                var kind = (value & 1) == 0 ? Gen5OperandKind.ScalarRegister : Gen5OperandKind.VectorRegister;
                IReadOnlyList<Gen5Operand> operands = (value % 3) switch
                {
                    0 => [new(kind, value)],
                    1 => [new(kind, value), new(Gen5OperandKind.LiteralConstant, value)],
                    _ => [new(kind, value), new(kind, value), new(kind, value + 1)],
                };
                if (!Gen5InstructionParts.Share([.. operands]).SequenceEqual(operands)) throw new InvalidOperationException($"operands of {value}");

                var control = new ShaderLinkedBranchControl(value);
                if (!control.Equals(Gen5InstructionParts.Share(control))) throw new InvalidOperationException($"control of {value}");
            }
        });
    }

    [Fact]
    public void KindAndOrderAndLengthTellListsApart()
    {
        IReadOnlyList<Gen5Operand>[] lists =
        [
            [Gen5Operand.Scalar(1)], [Gen5Operand.Vector(1)], [new(Gen5OperandKind.EncodedConstant, 1)], [new(Gen5OperandKind.LiteralConstant, 1)],
            [Gen5Operand.Scalar(1), Gen5Operand.Scalar(2)], [Gen5Operand.Scalar(2), Gen5Operand.Scalar(1)], [Gen5Operand.Scalar(1), Gen5Operand.Scalar(2), Gen5Operand.Scalar(0)],
        ];

        Assert.All(lists, static list => Assert.Equal(list, Gen5InstructionParts.Share([.. list])));
        Assert.Equal([0u], Gen5InstructionParts.Share([0u]));
        Assert.Equal([0u, 0u], Gen5InstructionParts.Share([0u, 0u]));
        Assert.Empty(Gen5InstructionParts.Share(Array.Empty<uint>()));
        Assert.Null(Gen5InstructionParts.Share((Gen5InstructionControl?)null));
    }
}
