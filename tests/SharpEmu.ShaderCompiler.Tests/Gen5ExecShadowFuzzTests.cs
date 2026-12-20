// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Differential fuzz of Gen5ExecShadowAnalysis (SHARPEMU_MSL_EXEC_SHADOWS), on the generator and lane simulator of the
// nested-mask fuzz: every write guarded, against the shadow plan as the translator emits it (merges before the
// instructions it names, the writes it picks done in every lane with a poison value in the masked-off ones), together
// with the unobserved writes the translator also leaves unguarded. Any difference in a value a lane reads (an active
// lane, or a quad neighbour an implicit-LOD sample reads) is a counterexample.

using System.Text;
using SharpEmu.ShaderCompiler.Ir;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests;

public sealed partial class Gen5LaneObservationNestedMaskFuzzTests
{
    // everyWrite: every write the plan could drop its guard from does, whatever the merges cost, so the merges are
    // checked against far more clobbered registers than the cost rule leaves.
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void ExecShadowPlansNeverChangeAValueALaneReads(bool wave32, bool everyWrite)
    {
        var checkedPrograms = 0;
        var unguarded = 0L;
        var selects = 0L;
        for (var seed = 1; seed <= 40000; seed++)
        {
            var random = new Random(seed);
            var gen = new Gen(random);
            if (random.Next(3) != 0)
            {
                gen.Ops.Add(new Op(K.CmpxLe, (uint)random.Next(0, 4), 1));
            }

            gen.Block(3, random.Next(3, 14));
            var (code, pcs) = Build(gen.Ops, wave32);
            var program = Program(code);
            var plan = Gen5LaneObservationAnalysis.Analyze(program, wave32, trackLaneSpills: true,
                trackWholeWave: true, nestedMasks: true);
            var shadows = Gen5ExecShadowAnalysis.Analyze(program, wave32, trackLaneSpills: true, trackWholeWave: true,
                nestedMasks: true,
                unguardable: static instruction => instruction.Opcode == "VAddU32",
                guarded: instruction => plan is null || !plan.UnobservedWrites(instruction.Pc).Contains(instruction.Destinations[0].Value),
                everyWrite);
            if (shadows is null)
            {
                continue;
            }

            for (var input = 0; input < 6; input++)
            {
                var reference = Run(gen.Ops, null, pcs, seed * 31 + input, wave32);
                if (reference is null)
                {
                    break;
                }

                var test = Run(gen.Ops, plan, pcs, seed * 31 + input, wave32, shadows)!;
                if (!reference.SequenceEqual(test))
                {
                    var text = new StringBuilder();
                    for (var i = 0; i < gen.Ops.Count; i++)
                    {
                        text.AppendLine($"{pcs[i],4}: {gen.Ops[i].Kind} {gen.Ops[i].A} {gen.Ops[i].B} target={gen.Ops[i].Target} " +
                            $"unguarded={shadows.Unguarded.Contains(pcs[i])} selects={shadows.SelectsBefore(pcs[i]).Count} " +
                            $"copies={shadows.CopiesBefore(pcs[i]).Count}");
                    }

                    var first = reference.Zip(test).Select((pair, index) => (pair, index)).FirstOrDefault(x => x.pair.First != x.pair.Second);
                    Assert.Fail($"wave32={wave32} seed {seed} input {input}: first difference at trace {first.index}: {first.pair.First} vs {first.pair.Second}\n{text}");
                }

                checkedPrograms++;
            }

            unguarded += shadows.Unguarded.Count;
            selects += shadows.SelectCount;
        }

        output.WriteLine($"wave32={wave32} everyWrite={everyWrite}: checked {checkedPrograms} program/input pairs, {unguarded} unguarded writes, {selects} selects");
        Assert.True(checkedPrograms > (everyWrite ? 50000 : 5000));
        Assert.True(everyWrite || unguarded > selects, "the fuzz must reach plans that trade guards for fewer merges");
    }
}
