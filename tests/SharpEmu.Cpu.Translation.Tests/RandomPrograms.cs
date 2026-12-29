// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using Iced.Intel;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Makes random programs from instruction forms and compares their results with Rosetta's.</summary>
internal static class RandomPrograms
{
    public const RflagsBits Tracked =
        RflagsBits.CF | RflagsBits.PF | RflagsBits.AF | RflagsBits.ZF | RflagsBits.SF | RflagsBits.OF;

    // r15 points at the data, r14 is a small index, and rsp stays a stack: programs never write them.
    private static readonly int[] Writable = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13];

    /// <summary>
    /// These leave other exception flags in MXCSR than x86, which compares, rounds and estimates without some of them, and
    /// does not look at elements it does not use. docs/macos/arm64-execution.md lists the cases.
    /// </summary>
    private static readonly string[] OtherExceptions =
        ["cmpp", "cmps", "vcmp", "addsub", "vaddsub", "vfmaddsub", "vfmsubadd", "dpp", "vdpp", "rcp", "vrcp", "rsqrt", "vrsqrt", "round", "vround"];

    /// <summary>These look at elements they do not use as well, where the CPU has no alternate floating-point mode.</summary>
    private static readonly string[] OtherExceptionsWithoutAlternateFloat = ["min", "vmin", "max", "vmax"];

    private const uint InvalidFlag = 0x0001;
    private const uint DenormalFlag = 0x0002;
    private const uint UnderflowFlag = 0x0010;
    private const uint InexactFlag = 0x0020;
    private const uint FlushOperands = 0x0040;
    private const uint FlushResults = 0x8000;

    public sealed record Case(byte[] Code, Machine Before, RflagsBits Undefined, List<Instruction> Listing);

    /// <param name="output">Where the counts go.</param>
    /// <param name="source">The programs.</param>
    /// <param name="ordering">The memory ordering to translate for.</param>
    /// <param name="alternateFloat">
    /// False translates for a CPU without FEAT_AFP, which is also what happens on one. NaNs then only have to be NaNs in
    /// the same places, and what docs/macos/arm64-execution.md says of those CPUs may be different.
    /// </param>
    public static void Compare(ITestOutputHelper output, IEnumerable<Case> source, MemoryOrdering ordering, bool alternateFloat = true)
    {
        var cases = source.ToList();
        var failures = new List<string>();
        var mnemonics = new Dictionary<Mnemonic, int>();
        var failed = 0;
        foreach (var (index, difference) in Differences(cases, ordering, alternateFloat))
        {
            failed++;
            var first = cases[index].Listing[0].Mnemonic;
            mnemonics[first] = mnemonics.GetValueOrDefault(first) + 1;
            if (failures.Count < 40 && mnemonics[first] <= 3)
            {
                failures.Add(string.Join("; ", cases[index].Listing.Select(l => l.ToString())) + "\n      " + difference);
            }
        }

        output.WriteLine($"{cases.Count} programs, {failed} differ");
        Assert.True(failed == 0, $"{failed} of {cases.Count} programs differ, by first instruction: " +
            string.Join(", ", mnemonics.OrderByDescending(m => m.Value).Take(40).Select(m => $"{m.Key} {m.Value}")) +
            "\n    " + string.Join("\n    ", failures));
    }

    /// <summary>The programs whose results are not Rosetta's, and what is different.</summary>
    public static List<(int Index, string Difference)> Differences(IReadOnlyList<Case> cases, MemoryOrdering ordering, bool alternateFloat)
    {
        alternateFloat &= GuestProgram.AlternateFloat;
        var expected = RosettaOracle.Run([.. cases.Select(c => (c.Code, c.Before))]);
        var differences = new List<(int, string)>();
        lock (GuestMemory.Gate)
        {
            for (var i = 0; i < cases.Count; i++)
            {
                var (after, exit) = GuestProgram.Translate(cases[i].Code, cases[i].Before, ordering, alternateFloat);
                var difference = exit != GuestExit.StopAddress ? $"stopped with {exit}" : Difference(cases[i], expected[i], after, alternateFloat);
                if (difference is not null)
                {
                    differences.Add((i, difference));
                }
            }
        }

        return differences;
    }

    private static string? Difference(Case program, Machine expected, Machine actual, bool alternateFloat)
    {
        var text = new StringBuilder();
        for (var r = 0; r < 16; r++)
        {
            if (expected.Gpr[r] != actual.Gpr[r])
            {
                text.Append($"{Register.RAX + r}: before {program.Before.Gpr[r]:X}, want {expected.Gpr[r]:X}, got {actual.Gpr[r]:X}. ");
            }
        }

        var mask = Rflags(Tracked & ~program.Undefined);
        if ((expected.Flags & mask) != (actual.Flags & mask))
        {
            text.Append($"flags: before {program.Before.Flags:X}, want {expected.Flags & mask:X}, got {actual.Flags & mask:X}. ");
        }

        var wanted = expected.Mxcsr;
        if (!alternateFloat)
        {
            // A denormal operand leaves no flag while nothing is flushed.
            if ((program.Before.Mxcsr & (FlushOperands | FlushResults)) == 0 && (actual.Mxcsr & DenormalFlag) == 0)
            {
                wanted &= ~DenormalFlag;
            }

            // A result that rounds up to the smallest normal number was already too small.
            if ((wanted & InexactFlag) != 0)
            {
                wanted |= actual.Mxcsr & UnderflowFlag;
            }

            // Zero times infinity is invalid even when a NaN is added to it.
            if (program.Listing.Any(instruction => Is(instruction, ["vfm", "vfnm"])))
            {
                wanted |= actual.Mxcsr & InvalidFlag;
            }
        }

        if (wanted != actual.Mxcsr && !program.Listing.Any(HasOtherExceptions) &&
            (alternateFloat || !program.Listing.Any(HasOtherExceptionsWithoutAlternateFloat)))
        {
            text.Append($"mxcsr: before {program.Before.Mxcsr:X}, want {wanted:X}, got {actual.Mxcsr:X}. ");
        }

        var at = expected.Data.AsSpan().CommonPrefixLength(actual.Data);
        if (at < Machine.DataSize)
        {
            text.Append($"memory at +{at:X}: want {expected.Data[at]:X2}, got {actual.Data[at]:X2}. ");
        }

        for (var r = 0; r < 16; r++)
        {
            var want = expected.Ymm.AsSpan(r * 32, 32);
            var got = actual.Ymm.AsSpan(r * 32, 32);
            if (!want.SequenceEqual(got) && !(!alternateFloat && SameWithoutAlternateFloat(want, got)))
            {
                text.Append($"ymm{r}: before {Words(program.Before.Ymm.AsSpan(r * 32, 32))}\n      want {Words(want)}\n      got  {Words(got)}. ");
            }
        }

        return text.Length == 0 ? null : text + SourcesOf(program);
    }

    private static bool HasOtherExceptions(Instruction instruction) => Is(instruction, OtherExceptions);

    private static bool HasOtherExceptionsWithoutAlternateFloat(Instruction instruction) =>
        Is(instruction, OtherExceptionsWithoutAlternateFloat);

    private static bool Is(Instruction instruction, string[] names) => !instruction.IsStringInstruction &&
        Array.Exists(names, name => instruction.Mnemonic.ToString().StartsWith(name, StringComparison.OrdinalIgnoreCase));

    /// <summary>For a single instruction, the vector registers and memory it read.</summary>
    private static string SourcesOf(Case program)
    {
        if (program.Listing.Count != 1)
        {
            return "";
        }

        var text = new StringBuilder($"\n      mxcsr {program.Before.Mxcsr:X}");
        var instruction = program.Listing[0];
        for (var n = 0; n < instruction.OpCount; n++)
        {
            if (instruction.GetOpKind(n) == OpKind.Register && (instruction.GetOpRegister(n).IsXMM() || instruction.GetOpRegister(n).IsYMM()))
            {
                var index = instruction.GetOpRegister(n).GetFullRegister() - Register.ZMM0;
                text.Append($"\n      op{n} = {Words(program.Before.Ymm.AsSpan(index * 32, 32))}");
            }
            else if (instruction.GetOpKind(n) == OpKind.Memory)
            {
                var address = instruction.GetVirtualAddress(n, 0, (register, _, _) =>
                    register is >= Register.RAX and <= Register.R15 ? program.Before.Gpr[register - Register.RAX] : 0);
                var size = Math.Min(instruction.MemorySize.GetSize(), 32);
                text.Append($"\n      op{n} = {Words(program.Before.Data.AsSpan((int)(address - GuestMemory.Data), size))}");
            }
        }

        return text.ToString();
    }

    private static string Words(ReadOnlySpan<byte> bytes)
    {
        var text = new StringBuilder();
        for (var n = 0; n + 4 <= bytes.Length; n += 4)
        {
            text.Append($"{BitConverter.ToUInt32(bytes[n..]):X8} ");
        }

        return text.Length == 0 ? Convert.ToHexString(bytes) : text.ToString();
    }

    /// <summary>Equal, taken as singles or as doubles, except that any NaN equals any other.</summary>
    private static bool SameWithoutAlternateFloat(ReadOnlySpan<byte> want, ReadOnlySpan<byte> got)
    {
        var singles = true;
        for (var n = 0; n < want.Length; n += 4)
        {
            singles &= want.Slice(n, 4).SequenceEqual(got.Slice(n, 4)) ||
                Same(BitConverter.ToSingle(want[n..]), BitConverter.ToSingle(got[n..]), 1.17549435E-38f);
        }

        var doubles = true;
        for (var n = 0; n < want.Length; n += 8)
        {
            doubles &= want.Slice(n, 8).SequenceEqual(got.Slice(n, 8)) ||
                Same(BitConverter.ToDouble(want[n..]), BitConverter.ToDouble(got[n..]), 2.2250738585072014E-308);
        }

        return singles || doubles;

        // Flushed is what was too small before it was rounded, on x86 after.
        static bool Same<T>(T want, T got, T smallest) where T : System.Numerics.IFloatingPointIeee754<T> =>
            (T.IsNaN(want) && T.IsNaN(got)) || (T.IsZero(got) && T.Abs(want) == smallest && T.IsNegative(got) == T.IsNegative(want));
    }

    private static uint Rflags(RflagsBits bits) =>
        ((bits & RflagsBits.CF) != 0 ? 0x001u : 0) | ((bits & RflagsBits.PF) != 0 ? 0x004u : 0) |
        ((bits & RflagsBits.AF) != 0 ? 0x010u : 0) | ((bits & RflagsBits.ZF) != 0 ? 0x040u : 0) |
        ((bits & RflagsBits.SF) != 0 ? 0x080u : 0) | ((bits & RflagsBits.OF) != 0 ? 0x800u : 0);

    /// <summary>All 64-bit-mode encodings of the instructions a program can hold without extra setup.</summary>
    public static IEnumerable<Code> Forms(bool vectors)
    {
        foreach (var code in Enum.GetValues<Code>().Distinct())
        {
            var info = code.ToOpCode();
            // DecoderOption: encodings only other processors have (Knights Corner's VEX popcnt, for one).
            // Movsxd without REX.W is a plain move on hardware (AMD APM vol. 3), but Rosetta sign-extends to 64 bits;
            // MovsxdWithoutRexWIsAPlainMove covers it. The no-ops are left out because Rosetta refuses some of their register forms.
            if (!(vectors ? IsVector(info) : IsInteger(info)) || !info.IsInstruction || !info.Mode64 || info.DecoderOption != DecoderOptions.None ||
                !IsComparable(code))
            {
                continue;
            }

            // Several tries: some forms are supported with a register operand and not with a memory one.
            for (var attempt = 0; attempt < 32; attempt++)
            {
                if (TryCreate(code, new Random(attempt), out var probe) && probe.FlowControl == FlowControl.Next &&
                    RegionTranslator.Supports(probe))
                {
                    yield return code;
                    break;
                }
            }
        }
    }

    /// <summary>Whether the oracle can run it like any other instruction, and answers what the manuals say.</summary>
    public static bool IsComparable(Code code) =>
        !(IsNoOp(code.Mnemonic()) || code is Code.Movsxd_r16_rm16 or Code.Movsxd_r32_rm32 || code.Mnemonic() is Mnemonic.Leave or Mnemonic.Div or Mnemonic.Idiv or
              Mnemonic.Push or Mnemonic.Pop or Mnemonic.Lfence or Mnemonic.Mfence or Mnemonic.Sfence or Mnemonic.Pushfq or Mnemonic.Popfq or
              Mnemonic.Enter || HasATestOfItsOwn(code) || RegionTranslator.IsSystem(code.Mnemonic()) || DiffersOnRosetta(code) ||
          X87Unit.Supports(new Instruction { Code = code }));

    /// <summary>
    /// Rosetta compares the wrong way round for cmpxchg's flags and also writes the registers that keep their value,
    /// and it ignores the upper half of a 64-bit shift count. AtomicTests and VectorDifferentialTests have tests that
    /// follow the manuals instead.
    /// </summary>
    private static bool DiffersOnRosetta(Code code) => code.Mnemonic() is Mnemonic.Cmpxchg or Mnemonic.Vpsllvq or Mnemonic.Vpsrlvq;

    /// <summary>
    /// In ExtensionTests: what Rosetta refuses, what needs an address in a register, and shifts whose result is open
    /// for most counts. In X87Tests: fxsave and fxrstor, whose image has reserved parts and must be a valid one.
    /// </summary>
    private static bool HasATestOfItsOwn(Code code) => code is Code.Shld_rm16_r16_CL or Code.Shrd_rm16_r16_CL ||
        code.Mnemonic() is Mnemonic.Adcx or Mnemonic.Adox or Mnemonic.Clwb or Mnemonic.Clzero or Mnemonic.Monitorx or Mnemonic.Mwaitx or
            Mnemonic.Rdfsbase or Mnemonic.Rdgsbase or Mnemonic.Wrfsbase or Mnemonic.Wrgsbase or
            Mnemonic.Fxsave or Mnemonic.Fxsave64 or Mnemonic.Fxrstor or Mnemonic.Fxrstor64;

    private static bool IsNoOp(Mnemonic mnemonic) => mnemonic is Mnemonic.Nop or Mnemonic.Endbr64 or Mnemonic.Pause or
        Mnemonic.Prefetch or Mnemonic.Prefetcht0 or Mnemonic.Prefetcht1 or Mnemonic.Prefetcht2 or Mnemonic.Prefetchnta or Mnemonic.Prefetchw;

    private static bool IsInteger(OpCodeInfo info) => info.Code.Mnemonic() == Mnemonic.Movnti ||
        (!info.Code.CpuidFeatures().Any(f => f.ToString() is var name && (name.StartsWith("SSE", StringComparison.Ordinal) ||
             name.StartsWith("AVX", StringComparison.Ordinal))) &&
         !Enumerable.Range(0, info.OpCount).Any(n => info.GetOpKind(n).ToString() is var name && (name.StartsWith("xmm", StringComparison.Ordinal) ||
             name.StartsWith("ymm", StringComparison.Ordinal))));

    /// <summary>Uses vector registers, in an encoding and with features the oracle has.</summary>
    private static bool IsVector(OpCodeInfo info) => info.Encoding is EncodingKind.Legacy or EncodingKind.VEX &&
        info.Code.CpuidFeatures().All(f => f is CpuidFeature.SSE or CpuidFeature.SSE2 or CpuidFeature.SSE3 or CpuidFeature.SSSE3 or
            CpuidFeature.SSE4_1 or CpuidFeature.SSE4_2 or CpuidFeature.AVX or CpuidFeature.AVX2 or CpuidFeature.FMA or
            CpuidFeature.F16C or CpuidFeature.AES or CpuidFeature.PCLMULQDQ) &&
        info.Code.Mnemonic() is not (Mnemonic.Movnti or Mnemonic.Ldmxcsr or Mnemonic.Vldmxcsr or Mnemonic.Stmxcsr or Mnemonic.Vstmxcsr);

    private static readonly Code[] Branches =
    [
        Code.Jo_rel32_64, Code.Jno_rel32_64, Code.Jb_rel32_64, Code.Jae_rel32_64, Code.Je_rel32_64, Code.Jne_rel32_64,
        Code.Jbe_rel32_64, Code.Ja_rel32_64, Code.Js_rel32_64, Code.Jns_rel32_64, Code.Jp_rel32_64, Code.Jnp_rel32_64,
        Code.Jl_rel32_64, Code.Jge_rel32_64, Code.Jle_rel32_64, Code.Jg_rel32_64, Code.Jmp_rel32_64,
    ];

    public static IEnumerable<Case> Build(Code first, int programs, int length, Code[]? pool = null, int? seed = null,
        bool branches = false, bool vectors = false)
    {
        var random = new Random(seed ?? (int)first);
        for (var p = 0; p < programs; p++)
        {
            var listing = new List<Instruction>();
            var single = Iced.Intel.Encoder.Create(64, new ListWriter());
            var arriving = new Dictionary<ulong, RflagsBits>();
            RflagsBits undefined = 0;
            var pointer = true;
            var rules = new OracleRules();
            for (var n = 0; n < length; n++)
            {
                // Instructions are numbered from 1; a branch names the number it jumps to.
                var number = (ulong)listing.Count + 1;
                undefined |= arriving.GetValueOrDefault(number);
                Instruction instruction;
                if (branches && random.Next(4) == 0)
                {
                    instruction = Instruction.CreateBranch(Branches[random.Next(Branches.Length)], number + (ulong)random.Next(1, 6));
                    if ((instruction.RflagsRead & undefined) != 0)
                    {
                        continue;
                    }

                    arriving[instruction.NearBranchTarget] = arriving.GetValueOrDefault(instruction.NearBranchTarget) | undefined;
                }
                else
                {
                    var code = n == 0 || pool is null ? first : pool[random.Next(pool.Length)];
                    if (!TryCreate(code, random, out instruction, pointer) || (instruction.RflagsRead & undefined) != 0 ||
                        !RegionTranslator.Supports(instruction))
                    {
                        continue;
                    }

                    if (!rules.Allow(instruction))
                    {
                        continue;
                    }

                    if (!single.TryEncode(instruction, GuestMemory.Code, out _, out var problem))
                    {
                        // ah, ch, dh and bh do not go with the registers that need a REX prefix. Anything else is
                        // a mistake of this generator, which would quietly test less.
                        Assert.True(UsesHighByte(instruction), $"{instruction}: {problem}");
                        continue;
                    }

                    rules.Note(instruction);

                    // Once anything writes r13 it is no longer a pointer.
                    pointer &= !Writes(instruction, Register.R13);
                    undefined = UndefinedAfter(instruction, undefined);
                }

                instruction.IP = number;
                listing.Add(instruction);
            }

            if (listing.Count == 0)
            {
                continue;
            }

            foreach (var mask in arriving.Values)
            {
                undefined |= mask;
            }

            // Branches past the end land on these.
            for (var n = 0; branches && n < 6; n++)
            {
                var nop = Instruction.Create(Code.Nopd);
                nop.IP = (ulong)listing.Count + 1;
                listing.Add(nop);
            }

            var writer = new ListWriter();
            if (!BlockEncoder.TryEncode(64, new InstructionBlock(writer, listing, GuestMemory.Code), out var error, out _,
                    BlockEncoderOptions.None))
            {
                throw new InvalidOperationException(error);
            }

            yield return new Case(GuestProgram.WithExit(writer.Bytes.ToArray()), RandomMachine(random, vectors), undefined, listing);
        }
    }

    /// <summary>The flags whose value nothing defines behind an instruction, given those before it.</summary>
    public static RflagsBits UndefinedAfter(in Instruction instruction, RflagsBits undefined)
    {
        if (!(IsShift(instruction) && instruction.GetOpKind(instruction.OpCount - 1) == OpKind.Register))
        {
            // A shift by cl may have a count of zero, and then it defines nothing.
            undefined &= ~(instruction.RflagsWritten | instruction.RflagsCleared | instruction.RflagsSet);
        }

        undefined |= instruction.RflagsUndefined | ShiftUndefined(instruction);
        if (instruction.Mnemonic is Mnemonic.Ptest or Mnemonic.Vptest or Mnemonic.Vtestps or Mnemonic.Vtestpd)
        {
            // Cleared, according to Intel and AMD; Rosetta leaves them alone.
            // VectorDifferentialTests.PackedTestsClearTheOtherFlags covers it.
            undefined |= RflagsBits.SF | RflagsBits.OF | RflagsBits.PF | RflagsBits.AF;
        }

        return undefined;
    }

    /// <summary>Knows the sequences of instructions that Rosetta gets wrong.</summary>
    public sealed class OracleRules
    {
        private readonly HashSet<Register> _loaded = [];
        private bool _multiplied;

        public bool Allow(in Instruction instruction)
        {
            // Rosetta's mulx can miss what a 16-bit multiplication before it wrote to dx.
            // MulxSeesTheResultOfASmallMultiplication covers it.
            _multiplied |= instruction.OpCount == 1 && instruction.Mnemonic is Mnemonic.Mul or Mnemonic.Imul;
            return !(_multiplied && instruction.Mnemonic == Mnemonic.Mulx) &&
                !(LosesUpperHalf(instruction) && _loaded.Contains(instruction.Op1Register));
        }

        /// <summary>The instruction becomes part of the program.</summary>
        public void Note(Instruction instruction)
        {
            // It also forgets the zeros behind another scalar operation on such a register.
            var stays = instruction.Op0Kind == OpKind.Register && instruction.OpCount == 3 && instruction.Op1Kind == OpKind.Register &&
                instruction.Op0Register.IsXMM() && _loaded.Contains(instruction.Op1Register);
            _loaded.RemoveWhere(register => Writes(instruction, register.GetFullRegister()));
            if (stays || instruction.Mnemonic is Mnemonic.Vmovd or Mnemonic.Vmovq ||
                instruction.Mnemonic is Mnemonic.Vmovss or Mnemonic.Vmovsd && instruction.Op1Kind == OpKind.Memory ||
                instruction.Mnemonic is Mnemonic.Vxorps or Mnemonic.Vxorpd or Mnemonic.Vpxor && instruction.Op1Register == instruction.Op2Register &&
                    instruction.Op2Kind == OpKind.Register)
            {
                _loaded.Add(instruction.Op0Register);
            }
        }
    }

    /// <summary>
    /// These take bits 64 to 127 from their first source. If that has just been loaded or cleared, Rosetta keeps the
    /// destination's own instead of the zeros. VectorDifferentialTests.ScalarsTakeTheUpperHalfOfALoadedSource covers it.
    /// </summary>
    private static bool LosesUpperHalf(in Instruction instruction) => instruction.Mnemonic is Mnemonic.Vsqrtss or Mnemonic.Vsqrtsd or
        Mnemonic.Vroundss or Mnemonic.Vroundsd or Mnemonic.Vcvtsd2ss or Mnemonic.Vcvtss2sd;

    public static bool UsesHighByte(in Instruction instruction)
    {
        for (var n = 0; n < instruction.OpCount; n++)
        {
            if (instruction.GetOpKind(n) == OpKind.Register && instruction.GetOpRegister(n) is Register.AH or Register.CH or Register.DH or Register.BH)
            {
                return true;
            }
        }

        return false;
    }

    public static bool Writes(in Instruction instruction, Register register)
    {
        foreach (var used in new InstructionInfoFactory().GetInfo(instruction).GetUsedRegisters())
        {
            if (used.Register.GetFullRegister() == register && used.Access is not (OpAccess.Read or OpAccess.CondRead or OpAccess.None))
            {
                return true;
            }
        }

        return false;
    }

    public static bool IsShift(in Instruction instruction) => instruction.Mnemonic is Mnemonic.Shl or Mnemonic.Sal or
        Mnemonic.Shr or Mnemonic.Sar or Mnemonic.Rol or Mnemonic.Ror or Mnemonic.Rcl or Mnemonic.Rcr or Mnemonic.Shld or
        Mnemonic.Shrd;

    /// <summary>What a shift leaves undefined depends on its count, which Iced knows only for immediates.</summary>
    private static RflagsBits ShiftUndefined(in Instruction instruction)
    {
        if (!IsShift(instruction))
        {
            return 0;
        }

        var operand = instruction.OpCount - 1;
        var bits = instruction.Op0Kind == OpKind.Memory
            ? instruction.MemorySize.GetSize() * 8
            : instruction.Op0Register.GetSize() * 8;
        var rotate = instruction.Mnemonic is Mnemonic.Rol or Mnemonic.Ror or Mnemonic.Rcl or Mnemonic.Rcr;
        var variable = instruction.GetOpKind(operand) == OpKind.Register;
        var count = variable ? 31 : (int)instruction.GetImmediate(operand) & (bits == 64 ? 63 : 31);
        if (count is 0 or 1)
        {
            return 0;
        }

        return RflagsBits.OF | (rotate ? 0 : RflagsBits.AF) | (!rotate && bits < 32 && count >= bits ? RflagsBits.CF : 0);
    }

    public static bool TryCreate(Code code, Random random, out Instruction instruction, bool pointer = true)
    {
        instruction = new Instruction { Code = code };
        var info = code.ToOpCode();
        for (var n = 0; n < info.OpCount; n++)
        {
            var kind = info.GetOpKind(n);
            var name = kind.ToString();
            if (kind is OpCodeOperandKind.mem ||
                name.EndsWith("_or_mem", StringComparison.Ordinal) && name[0] is 'r' or 'x' or 'y' && random.Next(2) == 0)
            {
                instruction.SetOpKind(n, OpKind.Memory);
                instruction.HasLockPrefix = info.CanUseLockPrefix && random.Next(2) == 0;
                if (NeedsAlignment(instruction))
                {
                    var step = Math.Clamp(instruction.MemorySize.GetSize() * 2, 8, 32);
                    instruction.MemoryBase = random.Next(3) == 0 ? Register.RIP : Register.R15;
                    instruction.MemoryDisplSize = 8;
                    instruction.MemoryDisplacement64 = (instruction.MemoryBase == Register.RIP ? GuestMemory.Data : 0) +
                        (ulong)(random.Next(0, 3840 / step) * step);
                    continue;
                }

                // r13 starts as a pointer into the data that programs may overwrite: "mov r13, [r13]".
                instruction.MemoryBase = pointer && random.Next(3) == 0 ? Register.R13 : Register.R15;
                instruction.MemoryDisplSize = 8;
                switch (random.Next(6))
                {
                    case 0:
                        instruction.MemoryDisplacement64 = (ulong)random.Next(0, 2000);
                        break;
                    case 1:
                        instruction.MemoryDisplacement64 = (ulong)random.Next(0, 40) * 8;
                        break;
                    case 2 when instruction.MemoryBase == Register.R13:
                        instruction.MemoryDisplacement64 = (ulong)-(long)random.Next(1, 1000);
                        break;
                    case 3:
                        instruction.MemoryBase = Register.RIP;
                        instruction.MemoryDisplacement64 = GuestMemory.Data + (ulong)random.Next(0, 3000);
                        break;
                    default:
                        instruction.MemoryIndex = Register.R14;
                        instruction.MemoryIndexScale = 1 << random.Next(4);
                        instruction.MemoryDisplacement64 = (ulong)random.Next(0, 1500);
                        break;
                }

                continue;
            }

            Register? register = name.Split('_')[0] switch
            {
                "r8" => random.Next(4) == 0 ? Register.AH + random.Next(4) : Narrow(random, 8),
                "r16" => Narrow(random, 16),
                "r32" => Narrow(random, 32),
                "r64" => Narrow(random, 64),
                "al" => Register.AL,
                "cl" => Register.CL,
                "ax" => Register.AX,
                "eax" => Register.EAX,
                "rax" => Register.RAX,
                "xmm" => Vector(Register.XMM0, instruction, n, random),
                "ymm" => Vector(Register.YMM0, instruction, n, random),
                _ => null,
            };
            if (register is { } r)
            {
                instruction.SetOpKind(n, OpKind.Register);
                instruction.SetOpRegister(n, r);
                continue;
            }

            var small = random.Next(3) switch { 0 => random.Next(-128, 128), 1 => random.Next(0, 4), _ => random.Next(-8, 65) };
            long wide = random.Next(2) == 0 ? small : random.Next(int.MinValue, int.MaxValue);
            switch (kind)
            {
                case OpCodeOperandKind.imm8:
                    instruction.SetOpKind(n, OpKind.Immediate8);
                    instruction.Immediate8 = (byte)small;
                    if (instruction.Mnemonic is Mnemonic.Cmpps or Mnemonic.Cmppd or Mnemonic.Cmpss or Mnemonic.Cmpsd)
                    {
                        // SSE has eight predicates and reserves the other bits.
                        instruction.Immediate8 &= 7;
                    }
                    else if (instruction.Mnemonic == Mnemonic.Vcvtps2ph)
                    {
                        // The rest is ignored, but makes Rosetta round as MXCSR says.
                        instruction.Immediate8 &= 7;
                    }
                    else if (code is Code.Shld_rm16_r16_imm8 or Code.Shrd_rm16_r16_imm8)
                    {
                        // The count is five bits wide, and nothing says what happens above 16.
                        instruction.Immediate8 &= 0xEF;
                    }

                    break;
                case OpCodeOperandKind.imm8_const_1:
                    instruction.SetOpKind(n, OpKind.Immediate8);
                    instruction.Immediate8 = 1;
                    break;
                case OpCodeOperandKind.imm8sex16:
                    instruction.SetOpKind(n, OpKind.Immediate8to16);
                    instruction.Immediate8to16 = (short)(sbyte)small;
                    break;
                case OpCodeOperandKind.imm8sex32:
                    instruction.SetOpKind(n, OpKind.Immediate8to32);
                    instruction.Immediate8to32 = (sbyte)small;
                    break;
                case OpCodeOperandKind.imm8sex64:
                    instruction.SetOpKind(n, OpKind.Immediate8to64);
                    instruction.Immediate8to64 = (sbyte)small;
                    break;
                case OpCodeOperandKind.imm16:
                    instruction.SetOpKind(n, OpKind.Immediate16);
                    instruction.Immediate16 = (ushort)wide;
                    break;
                case OpCodeOperandKind.imm32:
                    instruction.SetOpKind(n, OpKind.Immediate32);
                    instruction.Immediate32 = (uint)wide;
                    break;
                case OpCodeOperandKind.imm32sex64:
                    instruction.SetOpKind(n, OpKind.Immediate32to64);
                    instruction.Immediate32to64 = (int)wide;
                    break;
                case OpCodeOperandKind.imm64:
                    instruction.SetOpKind(n, OpKind.Immediate64);
                    instruction.Immediate64 = (ulong)random.NextInt64() * (ulong)random.Next(1, 3);
                    break;
                default:
                    return false;
            }
        }

        // A random bit number would reach far outside the data; AtomicTests has sensible ones.
        return !(instruction.Op0Kind == OpKind.Memory && instruction.Op1Kind == OpKind.Register &&
            instruction.Mnemonic is Mnemonic.Bt or Mnemonic.Bts or Mnemonic.Btr or Mnemonic.Btc);
    }

    /// <summary>Often a register the instruction already uses, because overlap is where mistakes hide.</summary>
    private static Register Vector(Register first, in Instruction instruction, int operand, Random random)
    {
        if (operand > 0 && random.Next(3) == 0 && instruction.GetOpKind(operand - 1) == OpKind.Register)
        {
            var previous = instruction.GetOpRegister(operand - 1);
            if (previous.IsXMM() || previous.IsYMM())
            {
                return first + (previous.GetFullRegister() - Register.ZMM0);
            }
        }

        return first + random.Next(16);
    }

    /// <summary>SSE instructions with 16 bytes of memory fault unless it is aligned; VEX ones mostly do not care.</summary>
    public static bool NeedsAlignment(in Instruction instruction)
    {
        if (instruction.HasLockPrefix || instruction.Mnemonic is Mnemonic.Xchg or Mnemonic.Xadd or Mnemonic.Cmpxchg or
                Mnemonic.Cmpxchg8b or Mnemonic.Cmpxchg16b)
        {
            // Not on x86, but ARM64 faults on an atomic across a 16-byte boundary, which is not handled yet.
            return true;
        }

        var name = instruction.Mnemonic.ToString();
        if (instruction.Code.Encoding() == EncodingKind.VEX)
        {
            return name.StartsWith("Vmova", StringComparison.Ordinal) || name.StartsWith("Vmovnt", StringComparison.Ordinal) ||
                instruction.Mnemonic == Mnemonic.Vmovdqa;
        }

        return instruction.MemorySize.GetSize() == 16 &&
            instruction.Mnemonic is not (Mnemonic.Movups or Mnemonic.Movupd or Mnemonic.Movdqu or Mnemonic.Lddqu);
    }

    private static Register Narrow(Random random, int bits)
    {
        var index = Writable[random.Next(Writable.Length)];
        return bits switch
        {
            64 => Register.RAX + index,
            32 => Register.EAX + index,
            16 => Register.AX + index,
            _ => (Register.RAX + index) switch
            {
                Register.RAX => Register.AL,
                Register.RCX => Register.CL,
                Register.RDX => Register.DL,
                Register.RBX => Register.BL,
                Register.RBP => Register.BPL,
                Register.RSI => Register.SIL,
                Register.RDI => Register.DIL,
                var high => Register.R8L + (high - Register.R8),
            },
        };
    }

    public static Machine RandomMachine(Random random, bool vectors)
    {
        var machine = new Machine { Flags = (uint)random.Next() & 0x8D5 };
        for (var r = 0; r < 16; r++)
        {
            machine.Gpr[r] = random.Next(6) switch
            {
                0 => 0,
                1 => (ulong)random.Next(0, 70),
                2 => ulong.MaxValue - (ulong)random.Next(0, 3),
                3 => 1ul << random.Next(64),
                4 => (ulong)random.Next(int.MinValue, int.MaxValue),
                _ => (ulong)random.NextInt64() ^ ((ulong)random.Next() << 40),
            };
        }

        machine.Gpr[4] = GuestMemory.Data + 3072;
        machine.Gpr[13] = GuestMemory.Data + 1024;
        machine.Gpr[14] = (ulong)random.Next(0, 64);
        machine.Gpr[15] = GuestMemory.Data;
        random.NextBytes(machine.Data);
        machine.Data.AsSpan(0, 512).Clear();
        if (vectors)
        {
            FillVectors(machine.Data.AsSpan(512), random);
            FillVectors(machine.Ymm, random);
            // Denormals kept or flushed, and the four rounding modes.
            machine.Mxcsr = 0x1F80 | (random.Next(2) == 0 ? 0x8040u : 0) | ((uint)random.Next(4) << 13);
        }

        return machine;
    }

    private static readonly float[] Singles =
    [
        0f, -0f, 1f, -1f, 0.5f, 1.5f, 2.5f, -2.5f, 3f, 100.25f, 1e10f, -1e10f, 2147483648f, -2147483648f, 9.2233720368547758e18f, 1e-40f,
        -1e-40f, 1.17549435e-38f, float.MaxValue, float.MinValue, float.PositiveInfinity, float.NegativeInfinity, float.NaN, -float.NaN,
        BitConverter.UInt32BitsToSingle(0x7F800001), BitConverter.UInt32BitsToSingle(0xFFC12345),
    ];

    private static readonly double[] Doubles =
    [
        0, -0d, 1, -1, 0.5, 1.5, 2.5, -2.5, 3, 100.25, 1e100, -1e100, 2147483647.5, -2147483648.5, 9223372036854775807d, 1e-310, -1e-310, 1e-40,
        2.2250738585072014e-308, double.MaxValue, double.MinValue, double.PositiveInfinity, double.NegativeInfinity, double.NaN, -double.NaN,
        BitConverter.UInt64BitsToDouble(0x7FF0000000000001), BitConverter.UInt64BitsToDouble(0xFFF8123456789ABC),
    ];

    /// <summary>Raw bits, small integers and both kinds of numbers, plain and difficult.</summary>
    private static void FillVectors(Span<byte> bytes, Random random)
    {
        for (var at = 0; at + 16 <= bytes.Length; at += 16)
        {
            var kind = random.Next(8);
            var part = bytes.Slice(at, 16);
            for (var n = 0; n < 16; n += 8)
            {
                switch (kind)
                {
                    case 0 or 1:
                        random.NextBytes(part.Slice(n, 8));
                        break;
                    case 2:
                        BitConverter.TryWriteBytes(part[n..], random.Next(-300, 300));
                        BitConverter.TryWriteBytes(part[(n + 4)..], random.Next(-40, 70));
                        break;
                    case 3:
                        BitConverter.TryWriteBytes(part[n..], (ulong)random.Next(0, 70));
                        break;
                    case 4 or 5:
                        BitConverter.TryWriteBytes(part[n..], kind == 4 ? Singles[random.Next(Singles.Length)] : (float)((random.NextDouble() - 0.5) * 1000));
                        BitConverter.TryWriteBytes(part[(n + 4)..], random.Next(2) == 0 ? Singles[random.Next(Singles.Length)] : random.NextSingle());
                        break;
                    default:
                        BitConverter.TryWriteBytes(part[n..], kind == 6 ? Doubles[random.Next(Doubles.Length)] : (random.NextDouble() - 0.5) * 1e6);
                        break;
                }
            }
        }
    }

    public sealed class ListWriter : CodeWriter
    {
        public List<byte> Bytes { get; } = [];

        public override void WriteByte(byte value) => Bytes.Add(value);
    }
}
