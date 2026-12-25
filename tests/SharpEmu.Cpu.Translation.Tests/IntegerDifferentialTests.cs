// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using Xunit;
using Xunit.Abstractions;
using static SharpEmu.Cpu.Translation.Tests.RandomPrograms;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Every integer instruction form the translator accepts, on random inputs, against Rosetta.</summary>
public sealed class IntegerDifferentialTests(ITestOutputHelper output)
{
    private const int ExpectedForms = 506;

    /// <summary>
    /// Pins what the tests below cover, so a form that stops being supported, or tested, is noticed.
    /// Raise the numbers when support grows.
    /// </summary>
    [Fact]
    public void TheTestedFormsAreTheExpectedOnes()
    {
        var forms = Forms(false).ToArray();
        output.WriteLine($"{forms.Length} forms, {forms.Select(f => f.Mnemonic()).Distinct().Count()} mnemonics");
        Assert.Contains(Code.Add_rm64_r64, forms);
        Assert.Contains(Code.Bt_rm64_r64, forms);
        Assert.Contains(Code.Btc_rm32_r32, forms);
        Assert.Contains(Code.Xchg_rm64_r64, forms);
        Assert.Contains(Code.Xchg_rm8_r8, forms);
        Assert.Equal(ExpectedForms, forms.Length);
    }

    /// <summary>Shifts by cl with a count of one, where OF is defined.</summary>
    [OracleFact]
    public void ShiftsByOneInClMatchRosetta()
    {
        var shifts = Forms(false).Where(f => IsShift(new Instruction { Code = f }) && f.ToString().EndsWith("_CL", StringComparison.Ordinal));
        var cases = shifts.SelectMany(code => Build(code, 40, 1)).Select(c =>
        {
            c.Before.Gpr[1] = 1;
            return c with { Undefined = c.Undefined & ~RflagsBits.OF };
        }).Where(c => c.Listing[0].Op0Kind == OpKind.Memory || c.Listing[0].Op0Register.GetFullRegister() != Register.RCX).ToList();
        Assert.True(cases.Count > 500);
        Compare(output, cases, MemoryOrdering.Hardware);
    }

    /// <summary>Random forward branches: flags must survive every path to whatever reads them.</summary>
    [OracleFact]
    public void BranchingProgramsMatchRosetta()
    {
        var forms = Forms(false).ToArray();
        var random = new Random(99);
        Compare(output, Enumerable.Range(0, 3000).SelectMany(_ => Build(forms[random.Next(forms.Length)], 1, 30, forms, random.Next(), true)),
            MemoryOrdering.Hardware);
    }

    [OracleFact]
    public void EachFormAloneMatchesRosetta() => Compare(output, Forms(false).SelectMany(code => Build(code, 24, 1)), MemoryOrdering.Hardware);

    [OracleFact]
    public void SequencesMatchRosetta()
    {
        var forms = Forms(false).ToArray();
        var random = new Random(20261224);
        Compare(output, Enumerable.Range(0, 3000).SelectMany(_ => Build(forms[random.Next(forms.Length)], 1, 24, forms, random.Next())),
            MemoryOrdering.Hardware);
    }

    [OracleFact]
    public void SequencesWithBarriersMatchRosetta()
    {
        var forms = Forms(false).ToArray();
        var random = new Random(4);
        Compare(output, Enumerable.Range(0, 500).SelectMany(_ => Build(forms[random.Next(forms.Length)], 1, 24, forms, random.Next())),
            MemoryOrdering.Barriers);
    }

    [NativeFact]
    public void MovsxdWithoutRexWIsAPlainMove()
    {
        var before = new Machine();
        before.Gpr[0] = 0x1111_1111_8000_0001;
        before.Gpr[3] = ulong.MaxValue;
        lock (GuestMemory.Gate)
        {
            var (after, exit) = GuestProgram.Translate(GuestProgram.WithExit([0x63, 0xD8]), before, MemoryOrdering.Hardware);
            Assert.Equal(GuestExit.StopAddress, exit);
            Assert.Equal(0x8000_0001ul, after.Gpr[3]);
        }
    }
}
