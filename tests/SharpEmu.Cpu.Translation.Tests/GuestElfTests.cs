// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;
using Iced.Intel;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>
/// Runs the straight pieces of a real program on the translator and on Rosetta: the instructions, registers and overlaps
/// that compilers make, which random programs rarely hit.
/// </summary>
/// <remarks>
/// SHARPEMU_TEST_GUEST_ELF names a decrypted x86-64 ELF, SHARPEMU_TEST_GUEST_RANGE optionally the addresses to take,
/// "1ec0000-1f04000". Every memory operand becomes a place in the test's data, the same one for the same operand, and what
/// the oracle cannot answer for is left out.
/// </remarks>
public sealed class GuestElfTests(ITestOutputHelper output)
{
    private const int Batch = 2000;
    private const int MaxLength = 24;
    private const int FirstSlot = 512;
    private const int SlotSize = 64;
    private const int Slots = 36;

    [GuestElfTheory]
    [InlineData(MemoryOrdering.Hardware)]
    [InlineData(MemoryOrdering.Barriers)]
    public void ThePiecesOfAProgramDoWhatTheyDoOnRosetta(MemoryOrdering ordering)
    {
        var seen = new HashSet<UInt128>();
        var pieces = 0;
        var differ = 0;
        var firsts = new Dictionary<string, (int Count, string Text)>();
        foreach (var batch in Pieces().Where(piece => seen.Add(Hash(piece.Code))).Chunk(Batch))
        {
            pieces += batch.Length;
            foreach (var (index, _) in RandomPrograms.Differences(batch, ordering, true))
            {
                differ++;
                var (first, text) = FirstToDiffer(batch[index], ordering);
                var (count, sample) = firsts.GetValueOrDefault(first, (0, text));
                firsts[first] = (count + 1, sample);
            }
        }

        output.WriteLine($"{pieces} pieces, {differ} differ");
        Assert.True(differ == 0, $"{differ} of {pieces} pieces differ:\n" + string.Join("\n", firsts.OrderByDescending(f => f.Value.Count)
            .Take(40).Select(f => $"{f.Value.Count,6} {f.Key}\n       {f.Value.Text}")));
    }

    /// <summary>The instruction after which the results are different, and how.</summary>
    private static (string First, string Text) FirstToDiffer(RandomPrograms.Case piece, MemoryOrdering ordering)
    {
        var prefixes = new List<RandomPrograms.Case>();
        RflagsBits undefined = 0;
        for (var n = 0; n < piece.Listing.Count; n++)
        {
            undefined = RandomPrograms.UndefinedAfter(piece.Listing[n], undefined);
            var listing = piece.Listing[..(n + 1)];
            prefixes.Add(new RandomPrograms.Case(Encode(listing), piece.Before, undefined, listing));
        }

        foreach (var (index, text) in RandomPrograms.Differences(prefixes, ordering, true))
        {
            return (piece.Listing[index].Code.ToString(), string.Join("; ", prefixes[index].Listing.Select(l => l.ToString())) + "\n       " + text);
        }

        return ("only as a whole", string.Join("; ", piece.Listing.Select(l => l.ToString())));
    }

    private static UInt128 Hash(byte[] code)
    {
        Span<byte> hash = stackalloc byte[32];
        System.Security.Cryptography.SHA256.HashData(code, hash);
        return MemoryMarshal.Read<UInt128>(hash);
    }

    private static IEnumerable<RandomPrograms.Case> Pieces()
    {
        var (bytes, address) = Read();
        var decoder = Decoder.Create(64, bytes, address);
        var random = new Random(1);
        var piece = new List<Instruction>();
        var slots = new Dictionary<(Register, Register, int, ulong), int>();
        RflagsBits undefined = 0;
        var rules = new RandomPrograms.OracleRules();
        while (decoder.IP < address + (ulong)bytes.Length)
        {
            var instruction = decoder.Decode();
            if (instruction.IsInvalid)
            {
                piece.Clear();
            }
            else if (instruction.FlowControl == FlowControl.Next)
            {
                if (IsUsable(instruction) && Redirect(ref instruction, slots, random) && (instruction.RflagsRead & undefined) == 0 &&
                    rules.Allow(instruction))
                {
                    undefined = RandomPrograms.UndefinedAfter(instruction, undefined);
                    rules.Note(instruction);
                    piece.Add(instruction);
                }

                if (piece.Count < MaxLength)
                {
                    continue;
                }
            }

            if (piece.Count > 1)
            {
                yield return new RandomPrograms.Case(Encode(piece), RandomPrograms.RandomMachine(random, true), undefined, [.. piece]);
            }

            piece.Clear();
            slots.Clear();
            undefined = 0;
            rules = new RandomPrograms.OracleRules();
        }
    }

    private static bool IsUsable(in Instruction instruction)
    {
        var mnemonic = instruction.Mnemonic;
        if (!RandomPrograms.IsComparable(instruction.Code) || instruction.IsStringInstruction || instruction.IsVsib ||
            instruction.CpuidFeatures.Any(f => f is CpuidFeature.SSE4A or CpuidFeature.SHA or CpuidFeature.MMX) || // Rosetta has none of them
            mnemonic is Mnemonic.Xlatb or Mnemonic.Maskmovdqu or Mnemonic.Vmaskmovdqu or Mnemonic.Rcpps or Mnemonic.Rcpss or
                Mnemonic.Rsqrtps or Mnemonic.Rsqrtss or Mnemonic.Vrcpps or Mnemonic.Vrcpss or Mnemonic.Vrsqrtps or Mnemonic.Vrsqrtss or
                Mnemonic.Ldmxcsr or Mnemonic.Vldmxcsr or Mnemonic.Stmxcsr or Mnemonic.Vstmxcsr)
        {
            return false;
        }

        // A bit number in a register reaches anywhere, and rsp has to stay a stack.
        return !(instruction.Op0Kind == OpKind.Memory && mnemonic is Mnemonic.Bt or Mnemonic.Bts or Mnemonic.Btr or Mnemonic.Btc) &&
            !RandomPrograms.Writes(instruction, Register.RSP) && RegionTranslator.Supports(instruction);
    }

    /// <summary>Gives a memory operand its place in the data, which r15 points at.</summary>
    private static bool Redirect(ref Instruction instruction, Dictionary<(Register, Register, int, ulong), int> slots, Random random)
    {
        for (var n = 0; n < instruction.OpCount; n++)
        {
            if (instruction.GetOpKind(n) == OpKind.Register && instruction.GetOpRegister(n).GetFullRegister() == Register.R15)
            {
                var register = instruction.GetOpRegister(n);
                instruction.SetOpRegister(n, register switch
                {
                    Register.R15 => Register.R14,
                    Register.R15D => Register.R14D,
                    Register.R15W => Register.R14W,
                    _ => Register.R14L,
                });
            }
        }

        if (instruction.Mnemonic == Mnemonic.Lea)
        {
            if (instruction.MemoryBase is Register.RIP or Register.EIP or Register.R15)
            {
                instruction.MemoryBase = Register.R14;
                instruction.MemoryDisplacement64 &= 0xFFFF;
                instruction.MemoryDisplSize = 8;
            }

            if (instruction.MemoryIndex == Register.R15)
            {
                instruction.MemoryIndex = Register.R14;
            }

            return true;
        }

        if (!Enumerable.Range(0, instruction.OpCount).Any(new Operands(instruction).IsMemory))
        {
            return true;
        }

        // The base's REX prefix makes ah another register.
        var size = instruction.MemorySize.GetSize();
        if (size is 0 or > 32 || RandomPrograms.UsesHighByte(instruction))
        {
            return false;
        }

        var key = (instruction.MemoryBase, instruction.MemoryIndex, instruction.MemoryIndexScale, instruction.MemoryDisplacement64);
        if (!slots.TryGetValue(key, out var place))
        {
            place = FirstSlot + (slots.Count % Slots * SlotSize) + random.Next(0, 32);
            slots[key] = place;
        }

        instruction.SegmentPrefix = Register.None;
        instruction.MemoryBase = Register.R15;
        instruction.MemoryIndex = Register.None;
        instruction.MemoryIndexScale = 1;
        instruction.MemoryDisplacement64 = (ulong)(RandomPrograms.NeedsAlignment(instruction) ? place & -32 : place);
        instruction.MemoryDisplSize = 8;
        return true;
    }

    private readonly struct Operands(Instruction instruction)
    {
        private readonly Instruction _instruction = instruction;

        public bool IsMemory(int n) => _instruction.GetOpKind(n) == OpKind.Memory;
    }

    private static byte[] Encode(List<Instruction> listing)
    {
        var writer = new RandomPrograms.ListWriter();
        if (!BlockEncoder.TryEncode(64, new InstructionBlock(writer, listing, GuestMemory.Code), out var error, out _))
        {
            throw new InvalidOperationException(error);
        }

        return GuestProgram.WithExit(writer.Bytes.ToArray());
    }

    /// <summary>The program's code, cut to the range asked for.</summary>
    private static (byte[] Bytes, ulong Address) Read()
    {
        var file = File.ReadAllBytes(GuestElfTheoryAttribute.File!);
        var headers = (int)BitConverter.ToUInt64(file, 32);
        for (var n = 0; n < BitConverter.ToUInt16(file, 56); n++)
        {
            var header = headers + (n * 56);
            if (BitConverter.ToUInt32(file, header) != 1 || (BitConverter.ToUInt32(file, header + 4) & 1) == 0)
            {
                continue;
            }

            var (offset, start, size) = (BitConverter.ToUInt64(file, header + 8), BitConverter.ToUInt64(file, header + 16), BitConverter.ToUInt64(file, header + 32));
            var (first, last) = (start, start + size);
            if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_GUEST_RANGE") is { Length: > 0 } range)
            {
                var ends = range.Split('-');
                first = Math.Max(first, ulong.Parse(ends[0], NumberStyles.HexNumber, CultureInfo.InvariantCulture));
                last = Math.Min(last, ulong.Parse(ends[1], NumberStyles.HexNumber, CultureInfo.InvariantCulture));
            }

            return (file[(int)(offset + first - start)..(int)(offset + last - start)], first);
        }

        throw new InvalidDataException("The file has no code.");
    }
}

/// <summary>A test that needs a program of the user's.</summary>
[AttributeUsage(AttributeTargets.Method)]
internal sealed class GuestElfTheoryAttribute : TheoryAttribute
{
    public GuestElfTheoryAttribute() =>
        Skip = File is null ? "SHARPEMU_TEST_GUEST_ELF does not name a decrypted ELF." : RosettaOracle.SkipReason;

    public static string? File => Environment.GetEnvironmentVariable("SHARPEMU_TEST_GUEST_ELF") is { Length: > 0 } file ? file : null;
}
