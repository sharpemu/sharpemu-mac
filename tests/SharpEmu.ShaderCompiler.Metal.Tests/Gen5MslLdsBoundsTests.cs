// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// Data share accesses at and past the end of what the guest owns: the group's LDS allocation, and the GDS window in M0.
// A read there returns 0, a write is dropped, an atomic does nothing and returns 0. The programs run on the device against
// a C# model. Instruction words are llvm-mc -mcpu=gfx1030 output.
public sealed class Gen5MslLdsBoundsTests
{
    private const int Lanes = 128;
    // Not a power of two, so the array (128 dwords) is larger: dwords 100..127 exist but are not the guest's, and an
    // address from 512 on would wrap back onto a word that is.
    private const uint Allocated = 100;
    private const uint Untouched = 0xA5A5A5A5;
    private const int ResultOffset = 512;
    private const int InputOffset = 768;
    private const int BufferBytes = 1024;

    private static readonly uint[] Data = [0x0000_0011, 0x0000_0022, 0x0000_0033, 0x0000_0044];

    /// <summary>One DS operation: which dwords each of its addresses covers, and what it does with them.</summary>
    private sealed record Operation(uint Opcode, uint Offset0, uint Offset1, uint[] Offsets, uint Dwords, Access Access, uint DataStride = 2);

    private enum Access { Read, Write, Add, AddReturn, Swap, CompareSwap, MinReturn, ConditionalSwap }

    private static readonly Dictionary<string, Operation> Operations = new()
    {
        ["read_b32"] = new(0x36, 0, 0, [0], 1, Access.Read),
        ["read_b32 offset:32"] = new(0x36, 32, 0, [32], 1, Access.Read),
        ["read_b64"] = new(0x76, 0, 0, [0], 2, Access.Read),
        ["read_b96"] = new(0xFE, 0, 0, [0], 3, Access.Read),
        ["read_b128"] = new(0xFF, 0, 0, [0], 4, Access.Read),
        ["read2_b32"] = new(0x37, 0, 3, [0, 12], 1, Access.Read),
        ["read2st64_b32"] = new(0x38, 0, 1, [0, 256], 1, Access.Read),
        ["read2_b64"] = new(0x77, 0, 1, [0, 8], 2, Access.Read),
        ["write_b32"] = new(0x0D, 0, 0, [0], 1, Access.Write),
        ["write_b32 offset:32"] = new(0x0D, 32, 0, [32], 1, Access.Write),
        ["write_b64"] = new(0x4D, 0, 0, [0], 2, Access.Write),
        ["write_b96"] = new(0xDE, 0, 0, [0], 3, Access.Write),
        ["write_b128"] = new(0xDF, 0, 0, [0], 4, Access.Write),
        ["write2_b32"] = new(0x0E, 0, 3, [0, 12], 1, Access.Write),
        ["write2_b64"] = new(0x4E, 0, 1, [0, 8], 2, Access.Write),
        ["add_u32"] = new(0x00, 0, 0, [0], 1, Access.Add),
        ["add_rtn_u32"] = new(0x20, 0, 0, [0], 1, Access.AddReturn),
        ["wrxchg_rtn_b32"] = new(0x2D, 0, 0, [0], 1, Access.Swap),
        ["cmpst_rtn_b32"] = new(0x30, 0, 0, [0], 1, Access.CompareSwap),
        ["wrxchg2_rtn_b32"] = new(0x2E, 0, 3, [0, 12], 1, Access.Swap),
        ["add_u64"] = new(0x40, 0, 0, [0], 2, Access.Add),
        ["add_rtn_u64"] = new(0x60, 0, 0, [0], 2, Access.AddReturn),
        ["min_rtn_u64"] = new(0x67, 0, 0, [0], 2, Access.MinReturn),
        ["wrxchg_rtn_b64"] = new(0x6D, 0, 0, [0], 2, Access.Swap),
        ["wrxchg2_rtn_b64"] = new(0x6E, 0, 1, [0, 8], 2, Access.Swap),
        ["cmpst_rtn_b64"] = new(0x70, 0, 0, [0], 2, Access.CompareSwap),
        ["condxchg32_rtn_b64"] = new(0x7E, 0, 0, [0], 2, Access.ConditionalSwap),
    };

    public static TheoryData<string> OperationNames() => new(Operations.Keys);

    [Theory]
    [MemberData(nameof(OperationNames))]
    public void AnLdsOperandPastTheAllocationReadsZeroAndWritesNothing(string name)
    {
        var operation = Operations[name];
        var shader = CompileProbe(name, [Ds(operation.Opcode, operation.Offset0, operation.Offset1), DsOperands]);
        if (!RequireDevice())
        {
            return;
        }

        var aligned = operation.Dwords == 3 ? 4u : operation.Dwords;
        foreach (var address in new[]
                 {
                     16u,
                     (Allocated - aligned) * 4,          // the last operand that fits
                     (Allocated - operation.Dwords + 1) * 4, // its last dword is the first one outside
                     Allocated * 4,                      // in the array, not in the allocation
                     512u + 16u,                         // wraps onto dword 4
                     0xFFFF_FFF0u,                       // wraps onto the array's end; with an offset, back to a valid word
                 })
        {
            var memory = Seeded();
            var returned = Model(operation, address, memory);
            AssertProbe($"{name} at 0x{address:X}", shader, address, memory, returned);
        }
    }

    // The addressed bytes decide, down to the last one.
    [Theory]
    [InlineData("read_u8", 0x3Au, 1u, false)]
    [InlineData("read_u16", 0x3Cu, 2u, false)]
    [InlineData("read_u16_d16", 0xA6u, 2u, false)]
    [InlineData("write_b8", 0x1Eu, 1u, true)]
    [InlineData("write_b16", 0x1Fu, 2u, true)]
    public void ASubDwordLdsAccessPastTheAllocationReadsZeroAndWritesNothing(string name, uint opcode, uint bytes, bool write)
    {
        var shader = CompileProbe(name, [Ds(opcode), DsOperands]);
        if (!RequireDevice())
        {
            return;
        }

        foreach (var address in new[] { 18u, (Allocated * 4) - bytes, Allocated * 4, 512u + 18u, 0xFFFF_FFF2u })
        {
            var memory = Seeded();
            var returned = new[] { Untouched, Untouched, Untouched, Untouched };
            var inside = address <= (Allocated * 4) - bytes;
            var mask = bytes == 1 ? 0xFFu : 0xFFFFu;
            var shift = (int)(address & 3) * 8;
            if (write && inside)
            {
                memory[address >> 2] = memory[address >> 2] & ~(mask << shift) | (Data[0] & mask) << shift;
            }
            else if (!write)
            {
                var value = inside ? memory[address >> 2] >> shift & mask : 0;
                returned[0] = opcode == 0xA6 ? Untouched & 0xFFFF0000 | value : value;
            }

            AssertProbe($"{name} at 0x{address:X}", shader, address, memory, returned);
        }
    }

    [Theory]
    [InlineData("append", 0xD8F80004u, 1u)]
    [InlineData("consume", 0xD8F40004u, 0xFFFF_FFFFu)]
    public void AnLdsCounterPastTheAllocationIsLeftAlone(string name, uint word0, uint delta)
    {
        // The word is M0's base plus 4: inside, the first dword outside, and one that wraps onto dword 5.
        foreach (var address in new[] { 16u, (Allocated * 4) - 4, 512u + 16u })
        {
            var shader = CompileProbe($"{name}-{address}", [0xBEFC03FFu, address << 16 | 0x40u, word0, 0x08000000u]);
            if (!RequireDevice())
            {
                return;
            }

            var memory = Seeded();
            var index = (address + 4) >> 2;
            var returned = new[] { index < Allocated ? memory[index] : 0, Untouched, Untouched, Untouched };
            if (index < Allocated)
            {
                memory[index] += delta;
            }

            AssertProbe($"{name} at 0x{address:X}", shader, address, memory, returned);
        }
    }

    // A buffer load with LDS=1 stores DATA's first dword at M0 (lane 0's place) and leaves VDATA as it is.
    [Theory]
    [InlineData(16u)]
    [InlineData((Allocated - 1) * 4)]
    [InlineData(Allocated * 4)]
    [InlineData(512u + 16u)]
    public void ABufferLoadToLdsPastTheAllocationWritesNothing(uint address)
    {
        var shader = CompileProbe($"buffer-{address}",
        [
            0xBEFC03FF, address,        // s_mov_b32 m0, address
            0x7E1C02FF, InputOffset + 16, // v_mov_b32 v14, 784
            0xE0311000, 0x8002080E,     // buffer_load_dword v8, v14, s[8:11], 0 offen lds
            0xBF8C3F70,                 // s_waitcnt vmcnt(0)
        ]);
        if (!RequireDevice())
        {
            return;
        }

        var memory = Seeded();
        if (address < Allocated * 4)
        {
            memory[address >> 2] = Data[0];
        }

        AssertProbe($"buffer load at 0x{address:X}", shader, address, memory, [Untouched, Untouched, Untouched, Untouched]);
    }

    [Theory]
    [InlineData("flat_load_dword", 0xDC300000u, 0x087D000Cu, 1u, false)]
    [InlineData("flat_load_dwordx2", 0xDC340000u, 0x087D000Cu, 2u, false)]
    [InlineData("flat_load_dwordx4", 0xDC380000u, 0x087D000Cu, 4u, false)]
    [InlineData("flat_store_dword", 0xDC700000u, 0x007D040Cu, 1u, true)]
    [InlineData("flat_store_dwordx2", 0xDC740000u, 0x007D040Cu, 2u, true)]
    [InlineData("flat_store_dwordx4", 0xDC780000u, 0x007D040Cu, 4u, true)]
    public void AFlatAccessPastTheAllocationReadsZeroAndWritesNothing(string name, uint word0, uint word1, uint dwords, bool write)
    {
        var shader = CompileProbe(name,
        [
            0x7E180303,             // v_mov_b32 v12, v3
            word0, word1,
        ]);
        if (!RequireDevice())
        {
            return;
        }

        var operation = new Operation(0, 0, 0, [0], dwords, write ? Access.Write : Access.Read);
        foreach (var address in new[] { 16u, (Allocated - dwords) * 4, (Allocated - dwords + 1) * 4, Allocated * 4, 512u + 16u })
        {
            var memory = Seeded();
            var returned = Model(operation, address, memory);
            AssertProbe($"{name} at 0x{address:X}", shader, address, memory, returned);
        }
    }

    // V_MIN_U32 with a constant bounds the address. At the last address whose operands all fit no test is left; one dword
    // further the operand that can now leave keeps its test, and only it. Both read and write what the model says.
    [Theory]
    [MemberData(nameof(OperationNames))]
    public void AnLdsAddressTheProgramBoundsIsTestedOnlyWhereItCanLeaveTheAllocation(string name)
    {
        var operation = Operations[name];
        var last = ((Allocated - operation.Dwords) * 4) - operation.Offsets.Max();
        var tested = operation.Offsets.Length;
        foreach (var (limit, left) in new[] { (last, 0), (last + 3, 0), (last + 4, 1) })
        {
            uint[] code = [Vop2(MinU32), limit, Ds(operation.Opcode, operation.Offset0, operation.Offset1), DsOperands];
            var on = CompileProbe($"{name}-{limit}", code, options: Proof(true));
            var off = CompileProbe($"{name}-{limit}", code, options: Proof(false));
            Assert.Equal(tested - left, RangeTests(off) - RangeTests(on));
            if (!RequireDevice())
            {
                continue;
            }

            foreach (var address in new[] { 16u, limit & ~3u, limit + 4, 0xFFFF_FFF0u })
            {
                // A qword operand starts on a qword, a B128 on four dwords, as the hardware requires.
                var place = Math.Min(address, limit);
                if (place % (operation.Dwords == 3 ? 4 : operation.Dwords * 4) != 0)
                {
                    continue;
                }

                var memory = Seeded();
                var returned = Model(operation, place, memory);
                AssertProbe($"{name} at min(0x{address:X}, {limit}), proven", on, address, memory, returned);
                AssertProbe($"{name} at min(0x{address:X}, {limit}), tested", off, address, memory, returned);
            }
        }
    }

    // The bytes the access covers count, not its first one.
    [Theory]
    [InlineData("read_u8", 0x3Au, 1u, false)]
    [InlineData("read_u16", 0x3Cu, 2u, false)]
    [InlineData("write_b8", 0x1Eu, 1u, true)]
    [InlineData("write_b16", 0x1Fu, 2u, true)]
    public void ASubDwordLdsAddressTheProgramBoundsIsTestedOnlyWhereItCanLeaveTheAllocation(string name, uint opcode, uint bytes, bool write)
    {
        var last = (Allocated * 4) - bytes;
        foreach (var (limit, proven) in new[] { (last, true), (last + 1, false) })
        {
            uint[] code = [Vop2(MinU32), limit, Ds(opcode), DsOperands];
            var on = CompileProbe($"{name}-{limit}", code, options: Proof(true));
            var off = CompileProbe($"{name}-{limit}", code, options: Proof(false));
            Assert.Equal(proven, on.Source != off.Source);
            if (!RequireDevice() || !proven)
            {
                continue;
            }

            foreach (var address in new[] { 18u, limit, 0xFFFF_FFFFu })
            {
                var place = Math.Min(address, limit);
                var memory = Seeded();
                var returned = new[] { Untouched, Untouched, Untouched, Untouched };
                var mask = bytes == 1 ? 0xFFu : 0xFFFFu;
                var shift = (int)(place & 3) * 8;
                if (write)
                {
                    memory[place >> 2] = memory[place >> 2] & ~(mask << shift) | (Data[0] & mask) << shift;
                }
                else
                {
                    returned[0] = memory[place >> 2] >> shift & mask;
                }

                AssertProbe($"{name} at min(0x{address:X}, {limit}), proven", on, address, memory, returned);
                AssertProbe($"{name} at min(0x{address:X}, {limit}), tested", off, address, memory, returned);
            }
        }
    }

    // The address of an ADDTID access is M0's low half plus four bytes for each lane before this one: a wave of 32 reaches
    // 124 bytes past M0.
    [Theory]
    [InlineData("read_addtid_b32", 0xB1u, false)]
    [InlineData("write_addtid_b32", 0xB0u, true)]
    public void AnAddtidAccessIsProvenForTheWholeWave(string name, uint opcode, bool write)
    {
        const uint last = ((Allocated - 1) * 4) - 124;
        var operation = new Operation(opcode, 0, 0, [0], 1, write ? Access.Write : Access.Read);
        foreach (var (m0, proven) in new[] { (16u, true), (last, true), (last + 4, false) })
        {
            uint[] code = [0xBEFC03FF, m0, Ds(opcode), DsOperands];
            var on = CompileProbe($"{name}-{m0}", code, options: Proof(true));
            var off = CompileProbe($"{name}-{m0}", code, options: Proof(false));
            Assert.Equal(proven ? 1 : 0, RangeTests(off) - RangeTests(on));
            if (!RequireDevice())
            {
                continue;
            }

            var memory = Seeded();
            var returned = Model(operation, m0, memory);
            AssertProbe($"{name} at {m0}, proven", on, 0, memory, returned);
            AssertProbe($"{name} at {m0}, tested", off, 0, memory, returned);
        }
    }

    // Random address arithmetic, some of it bounded and some not, some of it wrapping: with the proof and without it, a
    // read and a write do what the model says.
    [Theory]
    [InlineData(0x36u)]
    [InlineData(0x0Du)]
    public void ARandomLdsAddressDoesTheSameWithTheProofAndWithoutIt(uint opcode)
    {
        var operation = Operations.Values.First(candidate => candidate.Opcode == opcode && candidate.Offset0 == 0);
        var random = new Random(unchecked((int)opcode * 7919));
        var proven = 0;
        const int programs = 24;
        for (var program = 0; program < programs; program++)
        {
            var steps = Enumerable.Range(0, random.Next(1, 5)).Select(_ => RandomStep(random)).ToArray();
            uint[] code = [.. steps.SelectMany(static step => new[] { Vop2(step.Opcode), step.Constant }), Ds(opcode), DsOperands];
            var on = CompileProbe($"random-{program}", code, options: Proof(true));
            var off = CompileProbe($"random-{program}", code, options: Proof(false));
            proven += on.Source != off.Source ? 1 : 0;
            if (!RequireDevice())
            {
                continue;
            }

            foreach (var input in new[] { 0u, (uint)random.NextInt64(1L << 32), 0xFFFF_FFFFu, (uint)random.Next(1024) })
            {
                var place = steps.Aggregate(input, static (value, step) => step.Apply(value)) & ~3u;
                var memory = Seeded();
                var returned = Model(operation, place, memory);
                var what = $"program {program} ({string.Join(", ", steps.Select(static step => $"{step.Opcode:X}:{step.Constant:X}"))}) of 0x{input:X}";
                AssertProbe($"{what}, proven", on, input, memory, returned);
                AssertProbe($"{what}, tested", off, input, memory, returned);
            }
        }

        // Both kinds, or the comparison shows nothing.
        Assert.InRange(proven, 1, programs - 1);
    }

    // The allocation is what the guest declared: an unknown one proves nothing, and the index still wraps.
    [Fact]
    public void AnUnknownAllocationProvesNothing()
    {
        uint[] code = [Vop2(MinU32), 16, Ds(0x36), DsOperands];
        Assert.Equal(
            CompileProbe("unknown-bounded", code, allocated: 0, options: Proof(false)).Source,
            CompileProbe("unknown-bounded", code, allocated: 0, options: Proof(true)).Source);
    }

    private const uint MinU32 = 0x13;

    // One step of v3 = op(constant, v3), and what it does.
    private readonly record struct Step(uint Opcode, uint Constant)
    {
        public uint Apply(uint value) => unchecked(Opcode switch
        {
            MinU32 => Math.Min(Constant, value),
            0x14 => Math.Max(Constant, value),
            0x16 => value >> (int)(Constant & 31),
            0x1A => value << (int)(Constant & 31),
            0x1B => value & Constant,
            0x1C => value | Constant,
            0x1D => value ^ Constant,
            0x25 => value + Constant,
            0x26 => Constant - value,
            _ => throw new ArgumentOutOfRangeException(nameof(value)),
        });
    }

    private static Step RandomStep(Random random) => random.Next(9) switch
    {
        0 => new(MinU32, (uint)random.Next(600)),
        1 => new(0x14, (uint)random.Next(500)),
        2 => new(0x16, (uint)random.Next(20, 32)),
        3 => new(0x1A, (uint)random.Next(4)),
        4 or 5 => new(0x1B, (uint)random.Next(600)),
        6 => new(random.Next(2) == 0 ? 0x1Cu : 0x1Du, (uint)random.Next(256)),
        7 => new(0x25, random.Next(3) == 0 ? unchecked((uint)-random.Next(256)) : (uint)random.Next(256)),
        _ => new(0x26, (uint)random.Next(600)),
    };

    private static uint Vop2(uint opcode) => opcode << 25 | 3u << 17 | 3u << 9 | 0xFFu; // v3 = op(literal, v3)

    private static Gen5MslCodegenOptions Proof(bool on) => Gen5MslCodegenOptions.FromEnvironment with { LdsRangeProof = on };

    private static int RangeTests(Gen5MslShader shader) =>
        System.Text.RegularExpressions.Regex.Count(shader.Source, @"bool t\d+ = \(.*>> 2\) <= \d+u;");

    // A dispatch whose LDS size is not known has no bound to check: the address wraps into the 32 KB array, as before.
    [Fact]
    public void AnUnknownAllocationWrapsIntoTheArray()
    {
        var shader = CompileProbe("unknown", [Ds(0x36), DsOperands], allocated: 0);
        Assert.Contains("threadgroup uint sharpemu_lds[8192];", shader.Source, StringComparison.Ordinal);
        if (!RequireDevice())
        {
            return;
        }

        var result = Run(shader, 32768 + 16, null);
        Assert.Equal(0x1004u, Word(result, ResultOffset));
    }

    // The window: M0[31:16] is its base, M0[15:0] its size in bytes. GDS dword i holds 0x5000 + i, and lane 0 accesses it.
    [Theory]
    [InlineData("read_b32", 0x36u, 0u, 0u, new[] { 0u }, 1u, false)]
    [InlineData("read_b64", 0x76u, 0u, 0u, new[] { 0u }, 2u, false)]
    [InlineData("read2_b32", 0x37u, 0u, 2u, new[] { 0u, 8u }, 1u, false)]
    [InlineData("read2_b64", 0x77u, 0u, 1u, new[] { 0u, 8u }, 2u, false)]
    [InlineData("read2st64_b64", 0x78u, 0u, 1u, new[] { 0u, 512u }, 2u, false)]
    [InlineData("write_b32", 0x0Du, 0u, 0u, new[] { 0u }, 1u, true)]
    [InlineData("write_b64", 0x4Du, 0u, 0u, new[] { 0u }, 2u, true)]
    [InlineData("write2_b32", 0x0Eu, 0u, 2u, new[] { 0u, 8u }, 1u, true)]
    [InlineData("write2_b64", 0x4Eu, 0u, 1u, new[] { 0u, 8u }, 2u, true)]
    public void AGdsDwordPastTheWindowReadsZeroAndIsNotWritten(
        string name, uint opcode, uint offset0, uint offset1, uint[] offsets, uint dwords, bool write)
    {
        const uint baseBytes = 0x20;
        const uint size = 0x18;
        var shader = CompileProbe($"gds-{name}",
            [0xBEFC03FFu, baseBytes << 16 | size, Ds(opcode, offset0, offset1) | 1u << 17, DsOperands]);
        if (!RequireDevice())
        {
            return;
        }

        foreach (var address in new[] { 0u, 8u, size - 8, size - 4, size, 0x40u, 0xFFFF_FFF8u })
        {
            var gds = GdsWords();
            var returned = new[] { Untouched, Untouched, Untouched, Untouched };
            for (var unit = 0; unit < offsets.Length; unit++)
            {
                for (uint dword = 0; dword < dwords; dword++)
                {
                    var relative = unchecked(address + offsets[unit] + (dword * 4));
                    var inside = relative < size;
                    if (write && inside)
                    {
                        gds[(baseBytes + relative) >> 2] = Data[(unit * 2) + dword];
                    }
                    else if (!write)
                    {
                        returned[(unit * dwords) + dword] = inside ? gds[(baseBytes + relative) >> 2] : 0;
                    }
                }
            }

            AssertGds($"{name} at 0x{address:X}", shader, address, gds, returned);
        }
    }

    [Fact]
    public void AGdsAtomicPastTheWindowDoesNothingAndReturnsZero()
    {
        var shader = CompileProbe("gds-add-rtn", [0xBEFC03FFu, 0x0020_0010u, Ds(0x20) | 1u << 17, DsOperands]);
        if (!RequireDevice())
        {
            return;
        }

        foreach (var address in new[] { 0u, 12u, 16u, 0xFFFF_FFF0u })
        {
            var gds = GdsWords();
            var index = 8 + (address >> 2);
            var returned = new[] { address < 16 ? gds[index] : 0, Untouched, Untouched, Untouched };
            if (address < 16)
            {
                gds[index] += Data[0];
            }

            AssertGds($"add_rtn_u32 at 0x{address:X}", shader, address, gds, returned);
        }
    }

    // ds_read_u8 returns the byte as it is; ds_read_i8 extends its sign.
    [Theory]
    [InlineData(0x3Au, 0x0000_0081u)]
    [InlineData(0x39u, 0xFFFF_FF81u)]
    public void AGdsByteReadExtendsByItsOpcode(uint opcode, uint expected)
    {
        var shader = CompileProbe($"gds-byte-{opcode:X}", [0xBEFC03FFu, 0x0020_0010u, Ds(opcode) | 1u << 17, DsOperands]);
        if (!RequireDevice())
        {
            return;
        }

        var gds = GdsWords();
        gds[9] = 0x1234_8156;
        var table = Table(gds);
        Assert.Equal(expected, Word(Run(shader, 5, table), ResultOffset));
        Assert.Equal(0u, Word(Run(shader, 17, table), ResultOffset));
    }

    // The counter is OFFSET0's dword past M0's base. M0's low half is the wave's launch order, so it bounds nothing; for a
    // pixel wave (OFFSET1 bit 2) its two low bits are the packer, which picks the counter.
    [Theory]
    [InlineData(0xD8FE0004u, 0x0020_0002u, 9u)]
    [InlineData(0xD8FE0404u, 0x0020_0002u, 11u)]
    public void AnOrderedCountStartsAtMZerosBase(uint word0, uint m0, uint counter)
    {
        var shader = CompileProbe($"gds-ordered-{word0:X}", [0xBEFC03FFu, m0, word0, 0x08000004u]);
        if (!RequireDevice())
        {
            return;
        }

        // Every wave runs the operation; only wave 0 has a lane, and an empty wave adds nothing.
        var gds = GdsWords();
        var returned = new[] { gds[counter], Untouched, Untouched, Untouched };
        gds[counter] += Data[0];
        AssertGds("ordered_count", shader, 0, gds, returned);
    }

    private const uint DsOperands = 0x08060403; // vdst v8, data1 v6, data0 v4, addr v3

    private static uint Ds(uint opcode, uint offset0 = 0, uint offset1 = 0) => 0xD8000000u | opcode << 18 | offset1 << 8 | offset0;

    private static uint[] Seeded() => Enumerable.Range(0, (int)Allocated).Select(static index => 0x1000u + (uint)index).ToArray();

    private static uint[] GdsWords() => Enumerable.Range(0, 256).Select(static index => 0x5000u + (uint)index).ToArray();

    // Every lane seeds its dword of LDS; lane 0 alone runs the operation with ADDR and DATA from the buffer; every lane
    // reads its dword back.
    private static Gen5MslShader CompileProbe(string name, uint[] operation, uint allocated = Allocated,
        Gen5MslCodegenOptions? options = null) =>
        Gen5ComputeFixtures.CompileRequestOrThrow(new Gen5ComputeFixture($"lds-bounds-{name}",
        [
            0x34020082,                 // v_lshlrev_b32 v1, 2, v0
            0x4A0400FF, 0x00001000,     // v_add_nc_u32 v2, 0x1000, v0
            0xD8340000, 0x00000201,     // ds_write_b32 v1, v2
            0xBF8CC07F,                 // s_waitcnt lgkmcnt(0)
            0xBF8A0000,                 // s_barrier
            0x7E1A02EB,                 // v_mov_b32 v13, src_shared_base   for the FLAT accesses; every lane sets it
            0x7D840080,                 // v_cmp_eq_u32 vcc_lo, 0, v0
            0xBE953C6A,                 // s_and_saveexec_b32 s21, vcc_lo
            0xE0300300, 0x80020300,     // buffer_load_dword v3, off, s[8:11], 0 offset:768
            0xE0380310, 0x80020400,     // buffer_load_dwordx4 v[4:7], off, s[8:11], 0 offset:784
            0xBF8C3F70,                 // s_waitcnt vmcnt(0)
            0x7E1002FF, Untouched,      // v_mov_b32 v8, 0xa5a5a5a5
            0x7E1202FF, Untouched,      // v_mov_b32 v9, 0xa5a5a5a5
            0x7E1402FF, Untouched,      // v_mov_b32 v10, 0xa5a5a5a5
            0x7E1602FF, Untouched,      // v_mov_b32 v11, 0xa5a5a5a5
            .. operation,
            0xBF8CC07F,                 // s_waitcnt lgkmcnt(0)
            0xE0780200, 0x80020800,     // buffer_store_dwordx4 v[8:11], off, s[8:11], 0 offset:512
            0xBEFE0315,                 // s_mov_b32 exec_lo, s21
            0xBF8A0000,                 // s_barrier
            0xD8D80000, 0x0C000001,     // ds_read_b32 v12, v1
            0xBF8CC07F,                 // s_waitcnt lgkmcnt(0)
            0xE0701000, 0x80020C01,     // buffer_store_dword v12, v1, s[8:11], 0 offen
            0xBF810000,                 // s_endpgm
        ], 8, BufferBytes), localSizeX: Lanes, localDataShareDwords: allocated, options: options);

    private static uint[] Model(Operation operation, uint address, uint[] memory)
    {
        var returned = new[] { Untouched, Untouched, Untouched, Untouched };
        for (var unit = 0; unit < operation.Offsets.Length; unit++)
        {
            var index = unchecked(address + operation.Offsets[unit]) >> 2;
            var inside = index <= Allocated - operation.Dwords;
            var old = new uint[operation.Dwords];
            if (inside)
            {
                Array.Copy(memory, index, old, 0, old.Length);
            }

            if (operation.Access is not (Access.Write or Access.Add))
            {
                old.CopyTo(returned, unit * operation.Dwords);
            }

            if (inside && operation.Access != Access.Read)
            {
                Combine(operation, unit, old).CopyTo(memory, index);
            }
        }

        return returned;
    }

    private static uint[] Combine(Operation operation, int unit, uint[] old)
    {
        var data = Data.AsSpan(unit * (int)operation.DataStride);
        if (operation.Dwords > 2 || operation.Access is Access.Write or Access.Swap)
        {
            return data[..(int)operation.Dwords].ToArray();
        }

        static ulong Join(ReadOnlySpan<uint> words) => words.Length == 1 ? words[0] : words[0] | (ulong)words[1] << 32;
        var memory = Join(old);
        var first = Join(data[..(int)operation.Dwords]);
        var result = operation.Access switch
        {
            Access.Add or Access.AddReturn => memory + first,
            Access.MinReturn => Math.Min(memory, first),
            Access.CompareSwap => memory == first ? Join(Data.AsSpan(2, (int)operation.Dwords)) : memory,
            // Each dword whose data has bit 31 takes the other 31 bits; no data here has it.
            Access.ConditionalSwap => memory,
            _ => throw new ArgumentOutOfRangeException(nameof(operation)),
        };
        return operation.Dwords == 1 ? [(uint)result] : [(uint)result, (uint)(result >> 32)];
    }

    private static void AssertProbe(string what, Gen5MslShader shader, uint address, uint[] memory, uint[] returned)
    {
        var result = Run(shader, address, null);
        AssertWords($"{what}, returned", returned, result, ResultOffset);
        AssertWords($"{what}, LDS", [.. memory, .. new uint[Lanes - Allocated]], result, 0);
    }

    private static void AssertGds(string what, Gen5MslShader shader, uint address, uint[] gds, uint[] returned)
    {
        var table = Table(GdsWords());
        AssertWords($"{what}, returned", returned, Run(shader, address, table), ResultOffset);
        Assert.Equal(gds, MetalNative.ReadWords(table.Buffer, gds.Length));
    }

    private static void AssertWords(string what, uint[] expected, byte[] actual, int offset)
    {
        for (var word = 0; word < expected.Length; word++)
        {
            var value = Word(actual, offset + (word * 4));
            Assert.True(expected[word] == value, $"{what}, dword {word}: 0x{value:X}, expected 0x{expected[word]:X}");
        }
    }

    private static DeviceTable Table(uint[] words)
    {
        var bytes = new byte[words.Length * sizeof(uint)];
        Buffer.BlockCopy(words, 0, bytes, 0, bytes.Length);
        return MetalNative.CreateTable(DescriptorBindingKind.GlobalDataShare, bytes, (uint)words.Length);
    }

    private static uint Word(byte[] bytes, int offset) => BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(offset));

    private static byte[] Run(Gen5MslShader shader, uint address, DeviceTable? gds)
    {
        var input = new byte[BufferBytes];
        BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan(InputOffset), address);
        Buffer.BlockCopy(Data, 0, input, InputOffset + 16, Data.Length * sizeof(uint));
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), $"{error}\n{shader.Source}");
        try
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, input,
                new byte[PushData.ByteSize], shader.ArgumentLayout!, Lanes, out var result, out _, out var runError,
                threadgroupCount: 1, tables: gds is { } table ? [table] : null), runError);
            return result;
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }

    private static bool RequireDevice()
    {
        if (MetalNative.IsAvailable)
        {
            return true;
        }

        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "a Metal device is required");
        return false;
    }
}
