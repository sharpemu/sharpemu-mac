// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using Iced.Intel;
using Xunit;
using Xunit.Abstractions;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>x87 instructions, bit for bit against Rosetta: values, status word, tags and stack position.</summary>
public sealed unsafe class X87Tests(ITestOutputHelper output)
{
    private const int ExpectedForms = 134;

    // The data: control word, room for a word in ax's place, the operands, and the registers at the end.
    private const int ControlAt = 0;
    private const int OperandsAt = 64;
    private const int SaveAt = 2048;
    private const int ScratchAt = 3000;

    private static readonly Mnemonic[] Remainders = [Mnemonic.Fprem, Mnemonic.Fprem1];

    /// <summary>These store fields that are reserved or name an exception's place, and are compared field by field.</summary>
    private static readonly Mnemonic[] Environments = [Mnemonic.Fnstenv, Mnemonic.Fnsave, Mnemonic.Fldenv, Mnemonic.Frstor];

    /// <summary>Encodings that repeat another one. Every CPU runs them, and Rosetta does not.</summary>
    private static readonly Code[] Aliases =
    [
        Code.Fcom_st0_sti_DCD0, Code.Fcomp_st0_sti_DCD8, Code.Fxch_st0_sti_DDC8, Code.Fcomp_st0_sti_DED0, Code.Fxch_st0_sti_DFC8,
        Code.Fstp_sti_DFD0, Code.Fstp_sti_DFD8, Code.Ffreep_sti, Code.Fnsetpm,
    ];

    private sealed record Program(byte[] Code, Machine Before, List<Instruction> Listing);

    private static Code[] Forms() =>
    [
        .. Enum.GetValues<Code>().Distinct().Where(code => code.ToOpCode() is { IsInstruction: true, Mode64: true } &&
            code.Encoding() == EncodingKind.Legacy && X87Unit.Supports(new Instruction { Code = code })),
    ];

    [Fact]
    public void TheTestedFormsAreTheExpectedOnes()
    {
        var forms = Forms();
        Assert.Contains(Code.Fld_m80fp, forms);
        Assert.Contains(Code.Fucomip_st0_sti, forms);
        Assert.DoesNotContain(Code.Fsin, forms);
        Assert.Equal(ExpectedForms, forms.Length);
    }

    [OracleFact]
    public void EachFormAloneMatchesRosetta()
    {
        var programs = new List<Program>();
        foreach (var form in Forms().Where(f => !Environments.Contains(f.Mnemonic()) && !Aliases.Contains(f)))
        {
            var random = new Random((int)form);
            for (var n = 0; n < 250; n++)
            {
                programs.Add(Build(random, random.Next(8) == 0 ? random.Next(9) : 2 + random.Next(3), [form]));
            }
        }

        Compare(programs);
    }

    [OracleFact]
    public void SequencesMatchRosetta()
    {
        Compare(Sequences(6000));
    }

    private static List<Program> Sequences(int count)
    {
        var random = new Random(11);
        var pool = Forms().Where(f => !Environments.Contains(f.Mnemonic()) && !Remainders.Contains(f.Mnemonic()) && !Aliases.Contains(f)).ToArray();
        var programs = new List<Program>();
        for (var n = 0; n < count; n++)
        {
            programs.Add(Build(random, random.Next(6), [.. Enumerable.Range(0, 24).Select(_ => pool[random.Next(pool.Length)])], keepStack: true));
        }

        return programs;
    }

    /// <summary>
    /// The process that settles a disagreement runs only the disputed programs. Its answers count only if they do not
    /// depend on what ran before, such as the values left in registers that are empty.
    /// </summary>
    [OracleFact]
    public void RosettasAnswerDoesNotDependOnTheProgramsBefore()
    {
        var cases = Sequences(600).ConvertAll(p => (p.Code, p.Before));
        var inOrder = RosettaOracle.Run(cases);
        cases.Reverse();
        var reversed = RosettaOracle.Run(cases);
        reversed.Reverse();
        var different = Enumerable.Range(0, cases.Count).Where(n => !RosettaOracle.Same(inOrder[n], reversed[n])).ToArray();
        Assert.True(different.Length == 0, $"{different.Length} programs, the first is {different.FirstOrDefault()}");
    }

    /// <summary>fnstenv, fldenv, fnsave and frstor bring everything back that they saved.</summary>
    [OracleFact]
    public void TheStateSurvivesASaveAndRestore()
    {
        var random = new Random(12);
        var programs = new List<Program>();
        foreach (var (save, restore) in new[] { (Code.Fnstenv_m28byte, Code.Fldenv_m28byte), (Code.Fnsave_m108byte, Code.Frstor_m108byte) })
        {
            for (var n = 0; n < 200; n++)
            {
                programs.Add(Build(random, random.Next(9), [Code.Fsqrt, save, Code.Fninit, restore, Code.Fadd_st0_sti], ScratchAt));
            }
        }

        Compare(programs);
    }

    /// <summary>fxsave64 writes what Rosetta writes, and fxrstor64 brings it back over other values.</summary>
    [OracleFact]
    public void TheWholeStateSurvivesFxsave()
    {
        const int first = 1024;
        const int second = 1536;
        const int control = 0;
        const int mxcsr = 4;
        const int written = 416;
        var random = new Random(13);
        var cases = new List<(byte[] Code, Machine Before)>();
        var filled = new int[200];
        for (var n = 0; n < filled.Length; n++)
        {
            var before = ControlFlowTests.Start((15, GuestMemory.Data));
            random.NextBytes(before.Ymm);
            BitConverter.TryWriteBytes(before.Data.AsSpan(control), (ushort)(0x007F | (random.Next(4) << 10) | 0x300));
            BitConverter.TryWriteBytes(before.Data.AsSpan(mxcsr), 0x1F80 | (random.Next(4) << 13) | random.Next(64));
            var registers = random.Next(9);
            filled[n] = registers;
            for (var register = 0; register < registers; register++)
            {
                FillExtended(before.Data.AsSpan(OperandsAt + (register * 16), 10), random);
            }

            cases.Add((ControlFlowTests.Assemble(a =>
            {
                a.fninit();
                a.fldcw(__word_ptr[r15 + control]);
                a.ldmxcsr(__dword_ptr[r15 + mxcsr]);
                for (var register = 0; register < registers; register++)
                {
                    a.fld(__tbyte_ptr[r15 + OperandsAt + (register * 16)]);
                }

                a.fxsave64(__[r15 + first]);
                a.fninit();
                a.fldpi();
                a.xorps(xmm3, xmm3);
                a.fxrstor64(__[r15 + first]);
                a.fxsave64(__[r15 + second]);
                a.stmxcsr(__dword_ptr[r15 + mxcsr]);
            }), before));
        }

        var expected = RosettaOracle.Run(cases);
        lock (GuestMemory.Gate)
        {
            for (var n = 0; n < cases.Count; n++)
            {
                var (after, exit) = GuestProgram.Translate(cases[n].Code, cases[n].Before, MemoryOrdering.Hardware);
                Assert.Equal(GuestExit.StopAddress, exit);
                foreach (var data in new[] { after.Data, expected[n].Data })
                {
                    foreach (var image in new[] { first, second })
                    {
                        // The last x87 instruction and its operand, and MXCSR_MASK, which is the CPU's and not Rosetta's.
                        data.AsSpan(image + 6, 18).Clear();
                        data.AsSpan(image + 28, 4).Clear();
                        // An empty register holds what some earlier code left in it.
                        data.AsSpan(image + 32 + (filled[n] * 16), (8 - filled[n]) * 16).Clear();
                    }
                }

                Assert.Equal(expected[n].Data, after.Data);
                Assert.Equal(expected[n].Ymm, after.Ymm);
                Assert.Equal(expected[n].Mxcsr, after.Mxcsr);
                Assert.Equal(after.Data.AsSpan(first, written), after.Data.AsSpan(second, written));
            }
        }
    }

    /// <summary>What a C library does with long double: exact decimal digits and a parsed number.</summary>
    [OracleFact]
    public void ALoopWithBranchesMatchesRosetta()
    {
        var code = ControlFlowTests.Assemble(a =>
        {
            // The digits of [r15 + 64] in base 10, times ten each round, and their sum put together again.
            var again = a.CreateLabel();
            a.fninit();
            a.fld(__qword_ptr[r15 + 64]);
            a.fldz();
            a.mov(ecx, 24);
            a.Label(ref again);
            a.fld(st1);
            a.fisttp(__dword_ptr[r15 + (rcx * 4) + 128]);
            a.fxch(st0, st1);
            a.fisub(__dword_ptr[r15 + (rcx * 4) + 128]);
            a.fimul(__dword_ptr[r15 + 72]);
            a.fxch(st0, st1);
            a.fimul(__dword_ptr[r15 + 72]);
            a.fiadd(__dword_ptr[r15 + (rcx * 4) + 128]);
            a.dec(ecx);
            a.jnz(again);
            a.fstp(__tbyte_ptr[r15 + 512]);
            a.fldz();
            a.fucomip(st0, st1);
            a.setne(al);
            a.fstp(__qword_ptr[r15 + 528]);
        });
        var cases = new List<(byte[] Code, Machine Before)>();
        foreach (var number in new[] { 3.14159265358979, 0.1, 9.999999999999998, 1e-300 })
        {
            var before = ControlFlowTests.Start((15, GuestMemory.Data));
            BitConverter.TryWriteBytes(before.Data.AsSpan(64), number);
            BitConverter.TryWriteBytes(before.Data.AsSpan(72), 10);
            cases.Add((code, before));
        }

        var expected = RosettaOracle.Run(cases);
        lock (GuestMemory.Gate)
        {
            for (var n = 0; n < cases.Count; n++)
            {
                var (after, exit) = GuestProgram.Translate(cases[n].Code, cases[n].Before, MemoryOrdering.Hardware);
                Assert.Equal(GuestExit.StopAddress, exit);
                Assert.Equal(expected[n].Data, after.Data);
                Assert.Equal(expected[n].Gpr, after.Gpr);
            }
        }
    }

    /// <summary>A store that fails must not have popped anything, and the instructions before it must not run twice.</summary>
    [NativeFact]
    public void AFaultLeavesTheStackFromBeforeTheInstruction()
    {
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a =>
            {
                a.fld1();
                a.fldpi();
                a.fstp(__qword_ptr[rdi]);
                a.fld(__dword_ptr[rdi]);
            }).CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            var state = runner.State;
            state->Rip = GuestMemory.Code;
            state->Gpr[7] = 0x40;
            Assert.Equal(GuestExit.MemoryFault, runner.Run());
            Assert.Equal(GuestMemory.Code + 4, state->Rip);
            Assert.Equal((0x40ul, 1u), (state->FaultAddress, state->FaultIsWrite));
            Assert.Equal((6, 0b1100_0000), (state->X87.Status >> 11 & 7, state->X87.Full));

            state->Gpr[7] = GuestMemory.Data;
            Assert.Equal(GuestExit.StopAddress, runner.Run());
            Assert.Equal(Math.PI, BitConverter.ToDouble(GuestMemory.DataBytes));
            Assert.Equal((6, 0b1100_0000), (state->X87.Status >> 11 & 7, state->X87.Full));

            var asked = new List<(ulong, bool)>();
            runner.FaultResolver = (address, write) =>
            {
                asked.Add((address, write));
                return false;
            };
            state->Rip = GuestMemory.Code + 6;
            state->Gpr[7] = 0x80;
            Assert.Equal(GuestExit.MemoryFault, runner.Run());
            Assert.Equal(new List<(ulong, bool)> { (0x80, false) }, asked);
        }
    }

    [NativeFact]
    public void TheSecondEncodingsDoTheSame()
    {
        // fld1; fldpi; then xch with 2 in st(2), compare, and store over st(1), each written in its unusual way.
        byte[] code = [0xD9, 0xE8, 0xD8, 0xC0, 0xD9, 0xE8, 0xD9, 0xEB, 0xDD, 0xCA, 0xDF, 0xC9, 0xDC, 0xD1, 0xDF, 0xD1, 0xDF, 0xC0];
        lock (GuestMemory.Gate)
        {
            GuestProgram.WithExit(code).CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            var state = runner.State;
            state->Rip = GuestMemory.Code;
            Assert.Equal(GuestExit.StopAddress, runner.Run());

            // Stack after the exchanges: 1, 2, pi. fcom: below. fstp st(1): 1, pi. ffreep: pi.
            Assert.Equal(0b1000_0000, state->X87.Full);
            Assert.Equal(7, state->X87.Status >> 11 & 7);
            Assert.Equal(0x0100, state->X87.Status & 0x4500);
            Assert.Equal((0xC90F_DAA2_2168_C235, 0x4000ul), (state->X87.Registers[14], state->X87.Registers[15]));
        }
    }

    /// <summary>C1 says how the last instruction rounded, and one that does not round clears it. Rosetta forgets that in two cases.</summary>
    [NativeFact]
    public void LoadsClearTheRoundingBit()
    {
        Action<Assembler>[] loads =
        [
            a => a.nop(), a => a.fild(__word_ptr[r15 + 8]), a => a.fild(__dword_ptr[r15 + 8]), a => a.fild(__qword_ptr[r15 + 8]), a => a.fld(st0),
        ];
        for (var n = 0; n < loads.Length; n++)
        {
            var before = ControlFlowTests.Start((15, GuestMemory.Data));
            BitConverter.TryWriteBytes(before.Data, 3.0);
            lock (GuestMemory.Gate)
            {
                // 2/3 rounds up.
                var (after, exit) = GuestProgram.Translate(ControlFlowTests.Assemble(a =>
                {
                    a.fld1();
                    a.fadd(st0, st0);
                    a.fdiv(__qword_ptr[r15]);
                    loads[n](a);
                    a.fnstsw(ax);
                }), before, MemoryOrdering.Hardware);
                Assert.Equal(GuestExit.StopAddress, exit);
                Assert.Equal((n, n == 0 ? 0x200ul : 0), (n, after.Gpr[0] & 0x200));
            }
        }
    }

    /// <summary>What an instruction writes that pushes onto a full stack is the indefinite value, all of it.</summary>
    [OracleFact]
    public void PushesOntoAFullStackMatchRosetta()
    {
        foreach (var (top, build) in new (double, Action<Assembler>)[]
                 {
                     (12, a => a.fxtract()), (0, a => a.fxtract()), (1, a => a.fild(__qword_ptr[r15])), (1, a => a.fldpi()), (1, a => a.fld(st0)),
                 })
        {
            var before = ControlFlowTests.Start((15, GuestMemory.Data));
            BitConverter.TryWriteBytes(before.Data, top);
            var code = ControlFlowTests.Assemble(a =>
            {
                a.fninit();
                for (var n = 0; n < 7; n++)
                {
                    a.fld1();
                }

                a.fld(__qword_ptr[r15]);
                build(a);
                a.fxsave(__[r15 + 512]);
            });
            var want = RosettaOracle.Run([(code, before)])[0];
            lock (GuestMemory.Gate)
            {
                var (after, exit) = GuestProgram.Translate(code, before, MemoryOrdering.Hardware);
                Assert.Equal(GuestExit.StopAddress, exit);
                Assert.Equal(Registers(want), Registers(after));
            }
        }

        // The status and tag words, and the ten bytes of each register.
        static string Registers(Machine machine) => Convert.ToHexString(machine.Data, 512 + 2, 3) + " " +
            string.Join(' ', Enumerable.Range(0, 8).Select(n => Convert.ToHexString(machine.Data, 512 + 32 + (n * 16), 10)));
    }

    /// <summary>An image that lets a floating-point exception through is refused, as fldcw and ldmxcsr refuse one.</summary>
    [NativeTheory]
    [InlineData(0x037F, 0x1F80, true)]
    [InlineData(0x037F, 0x1F81, true)]
    [InlineData(0x037E, 0x1F80, false)]
    [InlineData(0x037F, 0x1D80, false)]
    public void FxrstorRefusesUnmaskedExceptions(int control, int mxcsr, bool isAccepted)
    {
        var before = ControlFlowTests.Start((15, GuestMemory.Data));
        BitConverter.TryWriteBytes(before.Data, (ushort)control);
        BitConverter.TryWriteBytes(before.Data.AsSpan(24), mxcsr);
        var code = ControlFlowTests.Assemble(a => a.fxrstor64(__[r15]));
        lock (GuestMemory.Gate)
        {
            var (after, exit) = GuestProgram.Translate(code, before, MemoryOrdering.Hardware);
            Assert.Equal(isAccepted ? GuestExit.StopAddress : GuestExit.Unsupported, exit);
            Assert.Equal(isAccepted ? (uint)mxcsr : before.Mxcsr, after.Mxcsr);
        }
    }

    /// <summary>To x86 an aligned access of up to eight bytes is one, also when managed code makes it for the guest.</summary>
    [NativeTheory]
    [InlineData(2)]
    [InlineData(4)]
    [InlineData(8)]
    public void AlignedStoresDoNotTear(int size)
    {
        var memory = (byte*)NativeMemory.AlignedAlloc(1024, 1024);
        try
        {
            new Span<byte>(memory, 1024).Clear();
            *(long*)(memory + 256) = -1;
            lock (GuestMemory.Gate)
            {
                ControlFlowTests.Assemble(a =>
                {
                    var loop = a.CreateLabel();
                    a.Label(ref loop);
                    foreach (var from in new[] { 128, 256 })
                    {
                        switch (size)
                        {
                            case 2:
                                a.fild(__word_ptr[rdi + from]);
                                a.fistp(__word_ptr[rdi]);
                                break;
                            case 4:
                                a.fild(__dword_ptr[rdi + from]);
                                a.fistp(__dword_ptr[rdi]);
                                break;
                            default:
                                a.fild(__qword_ptr[rdi + from]);
                                a.fistp(__qword_ptr[rdi]);
                                break;
                        }
                    }

                    a.dec(rcx);
                    a.jnz(loop);
                    a.mov(__dword_ptr[rdi + 768], 1);
                }).CopyTo(GuestMemory.CodeBytes);
                var exit = GuestExit.NeedsTranslation;
                var thread = new Thread(() =>
                {
                    using var runner = GuestProgram.Runner(MemoryOrdering.Barriers);
                    runner.State->Rip = GuestMemory.Code;
                    runner.State->Gpr[7] = (ulong)memory;
                    runner.State->Gpr[1] = 200_000;
                    exit = runner.Run();
                    Volatile.Write(ref *(int*)(memory + 768), 1);
                });
                thread.Start();
                var torn = 0;
                while (Volatile.Read(ref *(int*)(memory + 768)) == 0)
                {
                    var value = size switch
                    {
                        2 => Volatile.Read(ref *(short*)memory),
                        4 => Volatile.Read(ref *(int*)memory),
                        _ => Volatile.Read(ref *(long*)memory),
                    };
                    torn += value is 0 or -1 ? 0 : 1;
                }

                thread.Join();
                Assert.Equal((GuestExit.StopAddress, 0), (exit, torn));
            }
        }
        finally
        {
            NativeMemory.AlignedFree(memory);
        }
    }

    /// <summary>Nothing here can deliver an x87 exception, so asking for one is refused.</summary>
    [NativeFact]
    public void UnmaskingExceptionsIsRefused()
    {
        lock (GuestMemory.Gate)
        {
            var before = ControlFlowTests.Start((15, GuestMemory.Data));
            BitConverter.TryWriteBytes(before.Data, (ushort)0x0372);
            var (_, exit) = GuestProgram.Translate(ControlFlowTests.Assemble(a => a.fldcw(__word_ptr[r15])), before, MemoryOrdering.Hardware);
            Assert.Equal(GuestExit.Unsupported, exit);
        }
    }

    /// <summary>Loads some registers, runs the forms on random operands and saves everything.</summary>
    /// <param name="random">The source of everything.</param>
    /// <param name="registers">How many registers to load first.</param>
    /// <param name="forms">What to run.</param>
    /// <param name="memory">Where the memory operands are, or 0 for one place each.</param>
    /// <param name="keepStack">
    /// Leaves out what would push onto a full stack or read an empty register. Rosetta reports such a mistake correctly
    /// but gives a NaN operand back instead of the indefinite value, and everything behind it differs.
    /// </param>
    private static Program Build(Random random, int registers, Code[] forms, int memory = 0, bool keepStack = false)
    {
        var before = ControlFlowTests.Start((15, GuestMemory.Data), (0, (ulong)random.NextInt64()));
        before.Flags = (uint)random.Next() & 0x8D5;
        var control = 0x007F | (random.Next(4) switch { 0 => 0, 1 => 2, _ => 3 }) << 8 | random.Next(4) << 10;
        BitConverter.TryWriteBytes(before.Data.AsSpan(ControlAt), (ushort)control);
        var listing = new List<Instruction> { Instruction.Create(Code.Fninit), Memory(Code.Fldcw_m2byte, ControlAt) };
        for (var n = 0; n < registers; n++)
        {
            listing.Add(Memory(Code.Fld_m80fp, OperandsAt + (n * 16)));
            FillExtended(before.Data.AsSpan(OperandsAt + (n * 16), 10), random);
        }

        var depth = registers;
        for (var n = 0; n < forms.Length; n++)
        {
            var at = OperandsAt + ((registers + n) * 16);
            var instruction = Create(forms[n], random, memory != 0 ? memory : at);
            if (keepStack && !TryFollow(instruction, ref depth))
            {
                continue;
            }

            Fill(before.Data.AsSpan(at, 16), instruction.MemorySize, random);
            if (keepStack && (instruction.Mnemonic == Mnemonic.Fild || instruction.Code == Code.Fld_sti))
            {
                // These clear C1, but not on Rosetta. LoadsClearTheRoundingBit covers it, and here others do it first.
                listing.Add(Instruction.Create(Code.Fincstp));
                listing.Add(Instruction.Create(Code.Fdecstp));
            }

            listing.Add(instruction);
        }

        listing.Add(Memory(Code.Fnsave_m108byte, SaveAt));
        var writer = new ByteWriter();
        var encoder = Iced.Intel.Encoder.Create(64, writer);
        foreach (var instruction in listing)
        {
            encoder.Encode(instruction, 0);
            if (Remainders.Contains(instruction.Mnemonic))
            {
                // CPUs differ in how much of the division one instruction does, so it runs until C2 is clear:
                // fnstsw ax; test ah, 4; jnz back to it.
                foreach (var value in new byte[] { 0xDF, 0xE0, 0xF6, 0xC4, 0x04, 0x75, 0xF7 })
                {
                    writer.WriteByte(value);
                }
            }
        }

        return new Program(GuestProgram.WithExit(writer.Bytes.ToArray()), before, listing);
    }

    /// <summary>Says whether an instruction keeps to the registers in use, and how many there are after it.</summary>
    private static bool TryFollow(in Instruction instruction, ref int depth)
    {
        if (instruction.Mnemonic is Mnemonic.Ffree or Mnemonic.Fincstp or Mnemonic.Fdecstp)
        {
            return false;
        }

        if (instruction.Mnemonic == Mnemonic.Fninit)
        {
            depth = 0;
            return true;
        }

        var stack = instruction.GetFpuStackIncrementInfo();
        var reads = instruction.Mnemonic switch
        {
            Mnemonic.Fnstcw or Mnemonic.Fldcw or Mnemonic.Fnstsw or Mnemonic.Fnclex or Mnemonic.Fnop or Mnemonic.Wait or
                Mnemonic.Fneni or Mnemonic.Fndisi or Mnemonic.Fnsetpm => 0,
            Mnemonic.Fcompp or Mnemonic.Fucompp or Mnemonic.Fscale => 2,
            _ when stack.Increment < 0 && instruction.Mnemonic != Mnemonic.Fxtract => 0,
            _ => 1,
        };
        for (var n = 0; n < instruction.OpCount; n++)
        {
            if (instruction.GetOpKind(n) == OpKind.Register && instruction.GetOpRegister(n) is >= Register.ST0 and <= Register.ST7 and var register &&
                !(n == 0 && instruction.Mnemonic is Mnemonic.Fst or Mnemonic.Fstp))
            {
                reads = Math.Max(reads, register - Register.ST0 + 1);
            }
        }

        // A store past the last register would fill one that the count here does not know.
        var writes = instruction.Mnemonic is Mnemonic.Fst or Mnemonic.Fstp && instruction.Op0Kind == OpKind.Register ? instruction.Op0Register - Register.ST0 + 1 : 0;
        if (reads > depth || writes > depth || depth - stack.Increment > 8)
        {
            return false;
        }

        depth -= stack.Increment;
        return true;
    }

    private static Instruction Memory(Code code, int offset) =>
        Instruction.Create(code, new MemoryOperand(Register.R15, offset, 8));

    private static Instruction Create(Code code, Random random, int offset)
    {
        var instruction = new Instruction { Code = code };
        var info = code.ToOpCode();
        for (var n = 0; n < info.OpCount; n++)
        {
            switch (info.GetOpKind(n))
            {
                case OpCodeOperandKind.st0:
                    instruction.SetOpRegister(n, Register.ST0);
                    break;
                case OpCodeOperandKind.sti_opcode:
                    instruction.SetOpRegister(n, Register.ST0 + (random.Next(5) == 0 ? random.Next(8) : random.Next(3)));
                    break;
                case OpCodeOperandKind.ax:
                    instruction.SetOpRegister(n, Register.AX);
                    break;
                case OpCodeOperandKind.mem:
                    instruction.SetOpKind(n, OpKind.Memory);
                    instruction.MemoryBase = Register.R15;
                    instruction.MemoryDisplSize = 8;
                    instruction.MemoryDisplacement64 = (ulong)offset;
                    break;
                default:
                    throw new InvalidOperationException($"{code} has an operand of kind {info.GetOpKind(n)}.");
            }
        }

        return instruction;
    }

    private static void Fill(Span<byte> bytes, MemorySize size, Random random)
    {
        switch (size)
        {
            case MemorySize.Float80:
                FillExtended(bytes, random);
                break;
            case MemorySize.Float64:
                BitConverter.TryWriteBytes(bytes, random.Next(3) switch
                {
                    0 => BitConverter.DoubleToUInt64Bits((random.NextDouble() - 0.5) * 100),
                    1 => (ulong)random.Next(4) << 62 | (ulong)random.Next(2) * 0x3FF0_0000_0000_0000 | (ulong)random.Next(3),
                    _ => (ulong)(uint)(random.Next(2) * 0x800 + (random.Next(2) == 0 ? 0 : 0x7FF)) << 52 | (ulong)random.NextInt64() >> 12 >> random.Next(52),
                });
                break;
            case MemorySize.Float32:
                BitConverter.TryWriteBytes(bytes, random.Next(3) switch
                {
                    0 => BitConverter.SingleToUInt32Bits((random.NextSingle() - 0.5f) * 100),
                    1 => (uint)random.Next(4) << 30 | (uint)random.Next(2) * 0x3F80_0000 | (uint)random.Next(3),
                    _ => (uint)(random.Next(2) * 0x100 + (random.Next(2) == 0 ? 0 : 0xFF)) << 23 | (uint)random.Next() >> 8 >> random.Next(23),
                });
                break;
            case MemorySize.UInt16 or MemorySize.Unknown:
                // A control word, everything masked.
                BitConverter.TryWriteBytes(bytes, (ushort)(0x7F | random.Next(4) << 10 | 0x300));
                break;
            default:
                BitConverter.TryWriteBytes(bytes, random.Next(3) switch
                {
                    0 => (long)random.Next(-5, 6),
                    1 => long.MinValue >> random.Next(64),
                    _ => random.NextInt64(long.MinValue, long.MaxValue),
                });
                break;
        }
    }

    /// <summary>Numbers of every kind, often close enough to each other to cancel, round and carry.</summary>
    private static void FillExtended(Span<byte> bytes, Random random)
    {
        var significand = random.Next(6) switch
        {
            0 => 1ul << 63,
            1 => ulong.MaxValue - (ulong)random.Next(3),
            2 => (1ul << 63) | (1ul << random.Next(63)),
            3 => (1ul << 63) | (uint)random.Next(3),
            4 => ulong.MaxValue << random.Next(64),
            _ => (1ul << 63) | (ulong)random.NextInt64(),
        };
        var exponent = random.Next(16) switch
        {
            < 7 => 16383 + random.Next(-4, 5),
            < 9 => 16383 + random.Next(-70, 70),
            9 => 16383 + (random.Next(2) == 0 ? -1022 : 1023) + random.Next(-60, 3),
            10 => 16383 + (random.Next(2) == 0 ? -126 : 127) + random.Next(-30, 3),
            11 => random.Next(4),
            12 => 0x7FFE - random.Next(3),
            13 => 0x7FFF,
            14 => 0,
            _ => random.Next(0x8000),
        };
        significand = random.Next(24) switch
        {
            // Zeros, denormals and patterns that no longer mean anything.
            0 => 0,
            1 => significand & long.MaxValue,
            2 => significand >> random.Next(64),
            _ => exponent == 0 && random.Next(3) != 0 ? significand >> random.Next(1, 64) : significand,
        };
        BitConverter.TryWriteBytes(bytes, significand);
        BitConverter.TryWriteBytes(bytes[8..], (ushort)(exponent | random.Next(2) << 15));
    }

    private void Compare(List<Program> programs)
    {
        var expected = RosettaOracle.Run(programs.ConvertAll(p => (p.Code, p.Before)));
        var failures = new StringBuilder();
        var byInstruction = new Dictionary<string, int>();
        var failed = 0;
        lock (GuestMemory.Gate)
        {
            for (var n = 0; n < programs.Count; n++)
            {
                var (after, exit) = GuestProgram.Translate(programs[n].Code, programs[n].Before, MemoryOrdering.Hardware);
                var difference = exit != GuestExit.StopAddress ? $"stopped with {exit}" : Difference(programs[n], expected[n], after);
                if (difference is null)
                {
                    continue;
                }

                failed++;
                var name = programs[n].Listing[^2].Mnemonic.ToString();
                byInstruction[name] = byInstruction.GetValueOrDefault(name) + 1;
                if (byInstruction[name] <= 3)
                {
                    failures.Append($"\n    {string.Join("; ", programs[n].Listing.Skip(1).SkipLast(1).Select(l => l + Operand(l, programs[n].Before)))}\n      {difference}");
                }
            }
        }

        output.WriteLine($"{programs.Count} programs, {failed} differ");
        Assert.True(failed == 0, $"{failed} of {programs.Count} programs differ: " +
            string.Join(", ", byInstruction.OrderByDescending(b => b.Value).Select(b => $"{b.Key} {b.Value}")) + failures);
    }

    private static string Operand(in Instruction instruction, Machine before) => instruction.OpCount != 1 || instruction.Op0Kind != OpKind.Memory
        ? ""
        : $" = {Text(before.Data.AsSpan((int)instruction.MemoryDisplacement64, Math.Clamp(instruction.MemorySize.GetSize(), 2, 10)))}";

    private static string Text(ReadOnlySpan<byte> bytes)
    {
        var reversed = bytes.ToArray();
        Array.Reverse(reversed);
        return Convert.ToHexString(reversed);
    }

    /// <summary>
    /// fprem1 leaves at most half of the divisor. Rosetta sometimes leaves more, and then the right remainder is the
    /// other one: on the other side of zero, with a quotient that is one larger.
    /// </summary>
    private static bool IsTheNearerRemainder(Machine expected, Machine actual)
    {
        var (theirs, ours, divisor) = (Number(expected, 0), Number(actual, 0), BigInteger.Abs(Number(expected, 1)));
        return BigInteger.Abs(theirs) * 2 > divisor && BigInteger.Abs(ours) * 2 <= divisor && ours == theirs - (theirs.Sign * divisor) &&
            Quotient(actual) == ((Quotient(expected) + 1) & 7);

        static BigInteger Number(Machine machine, int index)
        {
            var bytes = machine.Data.AsSpan(SaveAt + 28 + (index * 10), 10);
            var head = BitConverter.ToUInt16(bytes[8..]);
            var value = new BigInteger(BitConverter.ToUInt64(bytes)) << Math.Max(head & 0x7FFF, 1);
            return (head & 0x8000) != 0 ? -value : value;
        }

        // C0, C3 and C1 are its lowest three bits.
        static int Quotient(Machine machine)
        {
            var status = BitConverter.ToUInt16(machine.Data, SaveAt + 4);
            return (status >> 8 & 1) << 2 | (status >> 14 & 1) << 1 | (status >> 9 & 1);
        }
    }

    private static string? Difference(Program program, Machine expected, Machine actual)
    {
        var text = new StringBuilder();
        var last = program.Listing[^2].Mnemonic;
        if (last == Mnemonic.Fprem1 && IsTheNearerRemainder(expected, actual))
        {
            return null;
        }

        var emptyExamined = last == Mnemonic.Fxam && (BitConverter.ToUInt16(expected.Data, SaveAt + 4) & 0x4500) == 0x4100;
        foreach (var (name, at) in new[] { ("control", 0), ("status", 4), ("tags", 8) })
        {
            var (want, got) = (BitConverter.ToUInt16(expected.Data, SaveAt + at), BitConverter.ToUInt16(actual.Data, SaveAt + at));
            if (name == "status" && emptyExamined)
            {
                // C1 is the sign of what an empty register happens to hold.
                (want, got) = ((ushort)(want & ~0x200), (ushort)(got & ~0x200));
            }

            if (want != got)
            {
                text.Append($"{name}: want {want:X4}, got {got:X4}. ");
            }
        }

        var (top, tags) = (BitConverter.ToUInt16(expected.Data, SaveAt + 4) >> 11 & 7, BitConverter.ToUInt16(expected.Data, SaveAt + 8));
        var fault = (BitConverter.ToUInt16(expected.Data, SaveAt + 4) & 0x40) != 0;
        for (var n = 0; n < 8; n++)
        {
            // Nobody can see what an empty register held. After a stack fault, see Build.
            var want = expected.Data.AsSpan(SaveAt + 28 + (n * 10), 10);
            var got = actual.Data.AsSpan(SaveAt + 28 + (n * 10), 10);
            if ((tags >> (((top + n) & 7) * 2) & 3) != 3 && !want.SequenceEqual(got) &&
                !(fault && new ExtendedNumber(BitConverter.ToUInt16(got[8..]), BitConverter.ToUInt64(got)) == ExtendedNumber.Indefinite))
            {
                text.Append($"st{n}: want {Text(want)}, got {Text(got)}. ");
            }
        }

        var memory = expected.Data.AsSpan(0, SaveAt).CommonPrefixLength(actual.Data.AsSpan(0, SaveAt));
        if (memory < SaveAt)
        {
            text.Append($"memory at +{memory:X}: want {Text(expected.Data.AsSpan(memory & ~15, 16))}, got {Text(actual.Data.AsSpan(memory & ~15, 16))}. ");
        }

        // The loop around fprem ends with a test, which leaves AF undefined.
        var flags = Remainders.Contains(last) ? ~0x10u : ~0u;
        if (expected.Gpr[0] != actual.Gpr[0] || (expected.Flags & flags) != (actual.Flags & flags))
        {
            text.Append($"rax: want {expected.Gpr[0]:X}, got {actual.Gpr[0]:X}, flags: want {expected.Flags:X}, got {actual.Flags:X}. ");
        }

        return text.Length == 0 ? null : text.ToString();
    }

    private sealed class ByteWriter : CodeWriter
    {
        public List<byte> Bytes { get; } = [];

        public override void WriteByte(byte value) => Bytes.Add(value);
    }
}
