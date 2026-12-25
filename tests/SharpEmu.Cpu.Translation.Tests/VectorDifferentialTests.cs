// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Iced.Intel;
using Xunit;
using Xunit.Abstractions;
using static Iced.Intel.AssemblerRegisters;
using static SharpEmu.Cpu.Translation.Tests.RandomPrograms;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Every vector instruction form the translator accepts, on random inputs, against Rosetta.</summary>
public sealed class VectorDifferentialTests(ITestOutputHelper output)
{
    private const int ExpectedForms = 935;

    /// <summary>The estimates, whose bits x86 leaves open.</summary>
    private static bool IsEstimate(Code code) => code.Mnemonic() is Mnemonic.Rcpps or Mnemonic.Rcpss or Mnemonic.Rsqrtps or
        Mnemonic.Rsqrtss or Mnemonic.Vrcpps or Mnemonic.Vrcpss or Mnemonic.Vrsqrtps or Mnemonic.Vrsqrtss;

    private static Code[] Exact() => [.. Forms(true).Where(f => !IsEstimate(f))];

    /// <summary>
    /// The instructions whose NaN results ARM64 gives another sign or payload without its alternate floating-point mode
    /// (M1 to M3). Compared alone that is one register; in a sequence every later instruction carries it on.
    /// </summary>
    private static bool MakesNaNs(Code code)
    {
        var name = code.Mnemonic().ToString().ToLowerInvariant();
        name = name.StartsWith('v') ? name[1..] : name;
        return Array.Exists(["add", "sub", "mul", "div", "sqrt", "min", "max", "hadd", "hsub", "dpp", "fm", "fnm", "round"], name.StartsWith);
    }

    [Fact]
    public void TheTestedFormsAreTheExpectedOnes()
    {
        var forms = Forms(true).ToArray();
        output.WriteLine($"{forms.Length} forms, {forms.Select(f => f.Mnemonic()).Distinct().Count()} mnemonics");
        Assert.Contains(Code.VEX_Vfmadd213ps_ymm_ymm_ymmm256, forms);
        Assert.Contains(Code.VEX_Vperm2f128_ymm_ymm_ymmm256_imm8, forms);
        Assert.Contains(Code.Ucomiss_xmm_xmmm32, forms);
        Assert.Contains(Code.VEX_Vzeroupper, forms);
        Assert.Equal(ExpectedForms, forms.Length);
    }

    [OracleFact]
    public void EachFormAloneMatchesRosetta() =>
        Compare(output, Exact().SelectMany(code => Build(code, 40, 1, vectors: true)), MemoryOrdering.Hardware);

    [OracleFact]
    public void EachFormAloneMatchesRosettaWithoutAlternateFloat() =>
        Compare(output, Exact().SelectMany(code => Build(code, 20, 1, vectors: true)), MemoryOrdering.Hardware, false);

    /// <summary>
    /// Vector and integer instructions mixed, so flags, masks and moves meet their users. Without arithmetic where its NaNs
    /// are different: <see cref="EachFormAloneMatchesRosetta"/> covers that.
    /// </summary>
    [OracleFact]
    public void SequencesMatchRosetta() => Compare(output, Sequences(3000, 7), MemoryOrdering.Hardware);

    [OracleFact]
    public void SequencesWithBarriersMatchRosetta() => Compare(output, Sequences(500, 8), MemoryOrdering.Barriers);

    private static IEnumerable<Case> Sequences(int count, int seed)
    {
        var random = new Random(seed);
        var vectors = GuestProgram.AlternateFloat ? Exact() : [.. Exact().Where(form => !MakesNaNs(form))];
        var integers = Forms(false).ToArray();
        var pool = vectors.Concat(Enumerable.Range(0, vectors.Length / 3).Select(_ => integers[random.Next(integers.Length)])).ToArray();
        return Enumerable.Range(0, count)
            .SelectMany(_ => Build(vectors[random.Next(vectors.Length)], 1, 24, pool, random.Next(), vectors: true));
    }

    /// <summary>Intel and AMD clear SF, OF, PF and AF here; Rosetta keeps them, so it is no reference for this.</summary>
    [NativeFact]
    public void PackedTestsClearTheOtherFlags()
    {
        Action<Assembler>[] tests =
        [
            a => a.vtestps(xmm0, xmm1), a => a.vtestpd(ymm0, ymm1), a => a.ptest(xmm0, xmm1), a => a.vptest(ymm0, ymm1),
        ];
        foreach (var build in tests)
        {
            foreach (var flags in new[] { 0u, 0x8D5u })
            {
                lock (GuestMemory.Gate)
                {
                    // All zero: nothing in common (ZF) and nothing left over (CF).
                    var (after, exit) = GuestProgram.Translate(ControlFlowTests.Assemble(build), new Machine { Flags = flags }, MemoryOrdering.Hardware);
                    Assert.Equal(GuestExit.StopAddress, exit);
                    Assert.Equal(0x41u, after.Flags);
                }
            }
        }
    }

    /// <summary>All 64 bits of a count matter; Rosetta looks at 32.</summary>
    [NativeFact]
    public void VariableShiftsUseAllOfTheCount()
    {
        ulong[] counts = [0, 1, 63, 64, 65, 0x100, 0x1_0000_0001, 1ul << 63, ulong.MaxValue, 0xFFFF_FFC0, 32, 0x4008_0000_0000_0000];
        const ulong value = 0x8123_4567_89AB_CDEF;
        foreach (var count in counts)
        {
            var before = ControlFlowTests.Start();
            for (var n = 0; n < 4; n++)
            {
                BitConverter.TryWriteBytes(before.Ymm.AsSpan(n * 8), value);
                BitConverter.TryWriteBytes(before.Ymm.AsSpan(32 + (n * 8)), n == 2 ? 4 : count);
                BitConverter.TryWriteBytes(before.Data.AsSpan(40 + (n * 8)), n == 2 ? 4 : count);
            }

            lock (GuestMemory.Gate)
            {
                var (after, exit) = GuestProgram.Translate(ControlFlowTests.Assemble(a =>
                {
                    a.vpsllvq(ymm2, ymm0, ymm1);
                    a.vpsrlvq(ymm3, ymm0, __ymmword_ptr[r15 + 40]);
                    a.vpsrlvq(xmm1, xmm0, xmm1);
                }), before, MemoryOrdering.Hardware);
                Assert.Equal(GuestExit.StopAddress, exit);
                var (left, right) = count > 63 ? (0, 0) : (value << (int)count, value >> (int)count);
                for (var n = 0; n < 4; n++)
                {
                    Assert.Equal((count, n == 2 ? value << 4 : left), (count, BitConverter.ToUInt64(after.Ymm, 64 + (n * 8))));
                    Assert.Equal((count, n == 2 ? value >> 4 : right), (count, BitConverter.ToUInt64(after.Ymm, 96 + (n * 8))));
                    Assert.Equal((count, n < 2 ? right : 0), (count, BitConverter.ToUInt64(after.Ymm, 32 + (n * 8))));
                }
            }
        }
    }

    /// <summary>A load of one scalar clears the rest, which these then copy. Rosetta loses that.</summary>
    [NativeFact]
    public void ScalarsTakeTheUpperHalfOfALoadedSource()
    {
        Action<Assembler>[] operations =
        [
            a => a.vsqrtsd(xmm1, xmm2, xmm3), a => a.vroundsd(xmm1, xmm2, xmm3, 1), a => a.vaddsd(xmm1, xmm2, xmm3),
            a => a.vsqrtss(xmm1, xmm2, xmm3), a => a.vroundss(xmm1, xmm2, xmm3, 1), a => a.vcvtsd2ss(xmm1, xmm2, xmm3),
        ];
        for (var n = 0; n < operations.Length; n++)
        {
            foreach (var single in new[] { false, true })
            {
                var before = ControlFlowTests.Start();
                before.Ymm.AsSpan().Fill(0x41);
                before.Data.AsSpan(0, 8).Fill(0x40);
                lock (GuestMemory.Gate)
                {
                    var (after, exit) = GuestProgram.Translate(ControlFlowTests.Assemble(a =>
                    {
                        if (single)
                        {
                            a.vmovss(xmm2, __dword_ptr[r15]);
                        }
                        else
                        {
                            a.vmovsd(xmm2, __qword_ptr[r15]);
                        }

                        operations[n](a);
                    }), before, MemoryOrdering.Hardware);
                    Assert.Equal(GuestExit.StopAddress, exit);
                    Assert.Equal((n, 0ul), (n, BitConverter.ToUInt64(after.Ymm, 32 + 8)));
                    Assert.NotEqual(0u, BitConverter.ToUInt32(after.Ymm, 32 + (n < 3 ? 4 : 0)));
                }
            }
        }
    }

    /// <summary>Only the lowest three bits of the immediate say how to round.</summary>
    [NativeFact]
    public void HalfConversionsIgnoreReservedBits()
    {
        var before = new Machine { Mxcsr = 0x5F80 };
        BitConverter.TryWriteBytes(before.Ymm, -93.68269f);
        foreach (var (immediate, want) in new (byte, ushort)[] { (0x01, 0xD5DB), (0x61, 0xD5DB), (0x03, 0xD5DA), (0xFB, 0xD5DA), (0x04, 0xD5DA), (0xFC, 0xD5DA) })
        {
            lock (GuestMemory.Gate)
            {
                var (after, exit) = GuestProgram.Translate(ControlFlowTests.Assemble(a => a.vcvtps2ph(xmm1, xmm0, immediate)), before, MemoryOrdering.Hardware);
                Assert.Equal(GuestExit.StopAddress, exit);
                Assert.Equal((immediate, want), (immediate, BitConverter.ToUInt16(after.Ymm, 32)));
            }
        }
    }

    /// <summary>Some instructions of other CPUs share a mnemonic with supported ones. They must not run as those.</summary>
    [Theory]
    [InlineData("8FEA7810C004030000")] // bextr eax, eax, 304h (TBM)
    [InlineData("C4E275DCC2")] // vaesenc ymm0, ymm1, ymm2 (VAES)
    [InlineData("C4E37544C200")] // vpclmulqdq ymm0, ymm1, ymm2, 0 (VPCLMULQDQ)
    [InlineData("62F1740858C2")] // vaddps xmm0, xmm1, xmm2 (AVX-512)
    public void InstructionsTheConsoleLacksAreRefused(string bytes)
    {
        var decoder = Decoder.Create(64, Convert.FromHexString(bytes));
        var instruction = decoder.Decode();
        Assert.False(instruction.IsInvalid);
        Assert.False(RegionTranslator.Supports(instruction));
    }

    /// <summary>x86 allows a relative error of 1.5 * 2^-12.</summary>
    [NativeFact]
    public void EstimatesAreWithinTheAllowedError()
    {
        var code = ControlFlowTests.Assemble(a =>
        {
            a.vrcpps(ymm1, ymm0);
            a.vrsqrtps(ymm2, ymm0);
            a.vrcpss(xmm3, xmm0, xmm0);
            a.rsqrtss(xmm4, xmm0);
        });
        float[] inputs = [1f, 3f, 0.1f, 1e-20f, 7e19f, 0f, float.PositiveInfinity, 1234.5f];
        var before = new Machine();
        for (var n = 0; n < 8; n++)
        {
            BitConverter.TryWriteBytes(before.Ymm.AsSpan(n * 4), inputs[n]);
        }

        foreach (var alternateFloat in new[] { true, false })
        {
            Machine after;
            lock (GuestMemory.Gate)
            {
                (after, var exit) = GuestProgram.Translate(code, before, MemoryOrdering.Hardware, alternateFloat);
                Assert.Equal(GuestExit.StopAddress, exit);
            }

            for (var n = 0; n < 8; n++)
            {
                Near(1f / inputs[n], Single(1, n));
                Near(1f / MathF.Sqrt(inputs[n]), Single(2, n));
            }

            Near(1f, Single(3, 0));
            Assert.Equal(3f, Single(3, 1));
            Near(1f, Single(4, 0));
            Assert.Equal(0f, Single(4, 1));

            float Single(int register, int element) => BitConverter.ToSingle(after.Ymm, (register * 32) + (element * 4));
        }

        static void Near(float want, float got) =>
            Assert.True(want.Equals(got) || Math.Abs(want - got) <= Math.Abs(want) * 1.5f / 4096, $"want {want}, got {got}");
    }

    /// <summary>To the estimates denormals are zeros, as operands and as results, whatever MXCSR says.</summary>
    [OracleFact]
    public void EstimatesOfTheSmallestAndLargestNumbersMatchRosetta()
    {
        var code = ControlFlowTests.Assemble(a =>
        {
            a.vrcpps(ymm1, ymm0);
            a.vrsqrtps(ymm2, ymm0);
            a.vrcpss(xmm3, xmm0, xmm0);
            a.vrsqrtss(xmm4, xmm0, xmm0);
        });
        uint[] inputs =
        [
            0x0000_0001, 0x8000_0001, 0x007F_FFFF, 0x0040_0000, 0x8000_0000, 0x7F00_0000, 0x7F7F_FFFF, 0xFF7F_FFFF,
            0x7F00_0000, 0x007F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x0000_0000, 0x807F_FFFF, 0xFF00_0000, 0x0000_0002,
        ];
        var cases = new List<(byte[], Machine)>();
        foreach (var mxcsr in new[] { 0x1F80u, 0x1FC0u, 0x9F80u, 0x9FC0u })
        {
            for (var n = 0; n < inputs.Length; n += 8)
            {
                var before = new Machine { Mxcsr = mxcsr };
                MemoryMarshal.AsBytes(inputs.AsSpan(n, 8)).CopyTo(before.Ymm);
                cases.Add((code, before));
            }
        }

        var expected = RosettaOracle.Run(cases);
        foreach (var alternateFloat in new[] { true, false })
        {
            for (var n = 0; n < cases.Count; n++)
            {
                lock (GuestMemory.Gate)
                {
                    var (after, _) = GuestProgram.Translate(code, cases[n].Item2, MemoryOrdering.Hardware, alternateFloat);
                    var want = Values(expected[n]);
                    var got = Values(after);
                    for (var element = 0; element < want.Length; element++)
                    {
                        Assert.True(IsNear(want[element], got[element]),
                            $"case {n}, element {element}: want {want[element]:X8}, got {got[element]:X8}");
                    }
                }
            }
        }

        static uint[] Values(Machine machine) => MemoryMarshal.Cast<byte, uint>(machine.Ymm.AsSpan(32, 4 * 32)).ToArray();

        // Zeros and infinities are exact, two estimates of a number are each within 1.5 * 2^-12 of it, and the sign and
        // payload of a NaN need FEAT_AFP.
        static bool IsNear(uint want, uint got)
        {
            var (a, b) = (BitConverter.UInt32BitsToSingle(want), BitConverter.UInt32BitsToSingle(got));
            return want == got || (float.IsNaN(a) && float.IsNaN(b)) ||
                (float.IsNormal(a) && float.IsNormal(b) && Math.Abs((double)a - b) <= Math.Abs((double)a) * 3 / 4096);
        }
    }

    /// <summary>Of anything and a NaN, minps gives the second operand as it is, even if it is a signaling NaN.</summary>
    [NativeFact]
    public void MinAndMaxKeepTheBitsOfASecondNaN()
    {
        var before = new Machine();
        for (var n = 0; n < 8; n++)
        {
            BitConverter.TryWriteBytes(before.Ymm.AsSpan(n * 4), 0x3F80_0000);
            BitConverter.TryWriteBytes(before.Ymm.AsSpan(32 + (n * 4)), n % 2 == 0 ? 0x7F80_0001u : 0xFFF0_1234u);
        }

        var code = ControlFlowTests.Assemble(a =>
        {
            a.vminps(ymm2, ymm0, ymm1);
            a.vmaxps(ymm3, ymm0, ymm1);
            a.vminpd(ymm4, ymm0, ymm1);
            a.vmaxsd(xmm5, xmm1, xmm1);
        });
        foreach (var alternateFloat in new[] { true, false })
        {
            lock (GuestMemory.Gate)
            {
                var (after, _) = GuestProgram.Translate(code, before, MemoryOrdering.Hardware, alternateFloat);
                var want = Convert.ToHexString(before.Ymm, 32, 32);
                foreach (var register in new[] { 2, 3, 4 })
                {
                    Assert.Equal(want, Convert.ToHexString(after.Ymm, register * 32, 32));
                }

                Assert.Equal(want[..32], Convert.ToHexString(after.Ymm, 5 * 32, 16));
            }
        }
    }

    [NativeFact]
    public void TheControlRegisterRoundsAndCollectsFlags()
    {
        // 1/3 rounded down and up, and what the division leaves in the status flags.
        var code = ControlFlowTests.Assemble(a =>
        {
            a.ldmxcsr(__dword_ptr[r15]);
            a.divss(xmm0, xmm1);
            a.ldmxcsr(__dword_ptr[r15 + 4]);
            a.divss(xmm2, xmm1);
            a.stmxcsr(__dword_ptr[r15 + 8]);
            a.divss(xmm3, xmm4);
            a.stmxcsr(__dword_ptr[r15 + 12]);
        });
        var before = new Machine();
        before.Gpr[15] = GuestMemory.Data;
        BitConverter.TryWriteBytes(before.Data, 0x3F80u);
        BitConverter.TryWriteBytes(before.Data.AsSpan(4), 0x5F80u);
        foreach (var (register, value) in new[] { (0, 1f), (1, 3f), (2, 1f), (3, 1f), (4, 0f) })
        {
            BitConverter.TryWriteBytes(before.Ymm.AsSpan(register * 32), value);
        }

        foreach (var alternateFloat in new[] { true, false })
        {
            lock (GuestMemory.Gate)
            {
                var (after, exit) = GuestProgram.Translate(code, before, MemoryOrdering.Hardware, alternateFloat);
                Assert.Equal(GuestExit.StopAddress, exit);
                Assert.Equal(0x3EAAAAAAu, BitConverter.ToUInt32(after.Ymm, 0));
                Assert.Equal(0x3EAAAAABu, BitConverter.ToUInt32(after.Ymm, 64));
                Assert.Equal(0x5FA0u, BitConverter.ToUInt32(after.Data, 8));
                Assert.Equal(0x5FA4u, BitConverter.ToUInt32(after.Data, 12));
                Assert.Equal(0x5FA4u, after.Mxcsr);
            }
        }
    }

    /// <summary>x86 reports a result that FTZ makes zero as underflow and as inexact, ARM64 as underflow alone.</summary>
    [NativeFact]
    public void AFlushedResultIsInexact()
    {
        var code = ControlFlowTests.Assemble(a =>
        {
            a.ldmxcsr(__dword_ptr[r15]);
            a.mulss(xmm0, xmm0);
            a.stmxcsr(__dword_ptr[r15 + 4]);
        });
        var before = new Machine();
        before.Gpr[15] = GuestMemory.Data;
        foreach (var alternateFloat in new[] { true, false })
        {
            // The second time underflow is there from before, which says nothing about the first result.
            foreach (var (mxcsr, factor, expected) in new[] { (0x9FC0u, 1e-30f, 0x9FF0u), (0x9FD0u, 1f, 0x9FD0u) })
            {
                BitConverter.TryWriteBytes(before.Data, mxcsr);
                BitConverter.TryWriteBytes(before.Ymm, factor);
                lock (GuestMemory.Gate)
                {
                    var (after, exit) = GuestProgram.Translate(code, before, MemoryOrdering.Hardware, alternateFloat);
                    Assert.Equal(GuestExit.StopAddress, exit);
                    Assert.Equal(expected, BitConverter.ToUInt32(after.Data, 4));
                    Assert.Equal(expected, after.Mxcsr);
                }
            }
        }
    }

    /// <summary>
    /// x86 reports no denormal operand that DAZ makes zero, and ARM64 has a flag for just that. A flag that was set before
    /// stays set.
    /// </summary>
    [NativeTheory]
    [InlineData(0x1FC0u, 0x1FC0u)] // DAZ: none.
    [InlineData(0x1FC2u, 0x1FC2u)] // DAZ, and the flag from before.
    [InlineData(0x9FC0u, 0x9FC0u)] // DAZ and FTZ, as games run.
    [InlineData(0x9F80u, 0x9F82u)] // FTZ alone: the operand counts.
    public void AFlushedOperandIsNotReported(uint mxcsr, uint expected)
    {
        var code = ControlFlowTests.Assemble(a =>
        {
            a.ldmxcsr(__dword_ptr[r15]);
            a.ucomiss(xmm0, xmm1);
            a.stmxcsr(__dword_ptr[r15 + 4]);
        });
        var before = new Machine();
        before.Gpr[15] = GuestMemory.Data;
        BitConverter.TryWriteBytes(before.Data, mxcsr);
        BitConverter.TryWriteBytes(before.Ymm, 1u); // The smallest denormal.
        foreach (var alternateFloat in new[] { true, false })
        {
            lock (GuestMemory.Gate)
            {
                var (after, exit) = GuestProgram.Translate(code, before, MemoryOrdering.Hardware, alternateFloat);
                Assert.Equal(GuestExit.StopAddress, exit);
                Assert.Equal(expected, BitConverter.ToUInt32(after.Data, 4));
                Assert.Equal(expected, after.Mxcsr);
            }
        }
    }

    /// <summary>Apple's cores do not trap on floating-point exceptions, so asking for that is refused.</summary>
    [NativeFact]
    public void UnmaskingExceptionsIsRefused()
    {
        var code = ControlFlowTests.Assemble(a => a.ldmxcsr(__dword_ptr[r15]));
        var before = new Machine { Mxcsr = 0x9FC0 };
        before.Gpr[15] = GuestMemory.Data;
        BitConverter.TryWriteBytes(before.Data, 0x1F00u);
        lock (GuestMemory.Gate)
        {
            var (after, exit) = GuestProgram.Translate(code, before, MemoryOrdering.Hardware);
            Assert.Equal(GuestExit.Unsupported, exit);
            Assert.Equal(0x9FC0u, after.Mxcsr);
        }
    }

    /// <summary>
    /// The host's own floating-point mode and registers must survive guest code that changes them.
    /// </summary>
    [NativeFact]
    public void TheHostKeepsItsFloatingPointState()
    {
        var code = ControlFlowTests.Assemble(a =>
        {
            a.vpcmpeqd(ymm8, ymm8, ymm8);
            a.vmovaps(ymm15, ymm8);
        });
        var before = new Machine { Mxcsr = 0xFFC0 };
        lock (GuestMemory.Gate)
        {
            var sum = 0.0;
            for (var n = 1; n <= 50; n++)
            {
                sum += 1.0 / n;
                Assert.Equal(GuestExit.StopAddress, GuestProgram.Translate(code, before, MemoryOrdering.Hardware).Exit);
                sum += (double)float.Epsilon / n;
            }

            var expected = 0.0;
            for (var n = 1; n <= 50; n++)
            {
                expected += 1.0 / n;
                expected += (double)float.Epsilon / n;
            }

            Assert.Equal(expected, sum);
            Assert.NotEqual(0f, float.Epsilon * MathF.Sqrt((float)sum));
        }
    }
}
