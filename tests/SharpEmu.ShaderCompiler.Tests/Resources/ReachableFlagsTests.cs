// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

// ReachableFlags answers every value of a graph from one visit of it. Its answers are those of a walk per question.
public sealed class ReachableFlagsTests
{
    // Values with forward, backward and self dependencies: every fourth is a phi whose operands may be any value.
    private static ScalarValue[] RandomGraph(Random random, int count)
    {
        var values = new List<ScalarValue> { ScalarValue.UserData(0), ScalarValue.UserData(1), ScalarValue.ConstantOf(3u) };
        var phis = new List<ScalarValue>();
        while (values.Count < count)
        {
            var left = values[random.Next(values.Count)];
            var right = values[random.Next(values.Count)];
            ScalarValue value;
            switch (random.Next(8))
            {
                case 0 or 1:
                    value = ScalarValue.Phi(phis.Count, ScalarValueType.U32);
                    phis.Add(value);
                    break;
                case 2:
                    value = ScalarValue.MemoryRead(ScalarValueKind.ScalarAddressWord, left, right, values.Count);
                    break;
                default:
                    value = ScalarValue.MakeOperation(ScalarOperation.IAdd32, ScalarValueType.U32, left, right);
                    break;
            }

            values.Add(value);
        }

        foreach (var phi in phis)
        {
            phi.SetPhiOperands([0, 1], [values[random.Next(values.Count)], values[random.Next(values.Count)]]);
        }

        return [.. values];
    }

    private static HashSet<ScalarValue> Reachable(ScalarValue from)
    {
        var seen = new HashSet<ScalarValue>();
        var pending = new Stack<ScalarValue>([from]);
        while (pending.TryPop(out var value))
        {
            if (seen.Add(value))
            {
                foreach (var operand in value.Operands) pending.Push(operand);
            }
        }

        return seen;
    }

    // Whether the phi is reached again below a memory read reached from its own operands, walked for this phi alone.
    private static bool IsLoopCarried(ScalarValue phi)
    {
        var seen = new HashSet<(ScalarValue, bool)>();
        var pending = new Stack<(ScalarValue Value, bool ThroughRead)>(phi.Operands.Select(static operand => (operand, false)));
        while (pending.TryPop(out var entry))
        {
            if (!seen.Add(entry)) continue;
            if (ReferenceEquals(entry.Value, phi))
            {
                if (entry.ThroughRead) return true;
                continue;
            }

            var throughRead = entry.ThroughRead || entry.Value.Kind == ScalarValueKind.ScalarAddressWord;
            foreach (var operand in entry.Value.Operands) pending.Push((operand, throughRead));
        }

        return false;
    }

    [Fact]
    public void EveryAnswerIsThatOfAWalkPerQuestion()
    {
        var random = new Random(20261230);
        var (carried, answers) = (0, 0);
        for (var round = 0; round < 400; round++)
        {
            var values = RandomGraph(random, random.Next(4, 60));
            var bits = values.Select((value, index) => (value, index)).ToDictionary(
                static entry => entry.value, entry => entry.index % 5 == 0 ? 1u << (entry.index % 32) : 0u);
            var flags = new ReachableFlags(static value => value.Operands, value => bits[value]);
            var loops = new LoopCarriedReads(static value => value.Operands);
            // In any order: an answer kept for one value must not change another's.
            foreach (var value in values.OrderBy(_ => random.Next()))
            {
                var reachable = Reachable(value);
                Assert.Equal(reachable.Aggregate(0u, (all, one) => all | bits[one]), flags.Of(value));
                var expected = reachable.Any(static one => one.Kind == ScalarValueKind.Phi && IsLoopCarried(one));
                Assert.Equal(expected, loops.DependsOn(value));
                carried += expected ? 1 : 0;
                answers++;
            }

            Assert.Equal(values.Length, flags.Visited);
        }

        // Both answers occur often enough for the comparison to say something.
        Assert.InRange(carried, answers / 10, answers * 9 / 10);
    }

    // A chain far deeper than a recursive visit could go.
    [Fact]
    public void ADeepGraphIsVisitedWithoutRecursion()
    {
        var value = ScalarValue.UserData(0);
        for (var depth = 0; depth < 200_000; depth++)
        {
            value = ScalarValue.MakeOperation(ScalarOperation.IAdd32, ScalarValueType.U32, value, ScalarValue.ConstantOf(1u));
        }

        var flags = new ReachableFlags(static one => one.Operands, static one => one.Kind == ScalarValueKind.UserData ? 4u : 0u);
        Assert.Equal(4u, flags.Of(value));
    }
}
