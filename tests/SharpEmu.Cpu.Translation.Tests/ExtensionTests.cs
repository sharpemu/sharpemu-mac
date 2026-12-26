// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Iced.Intel;
using Xunit;
using Xunit.Abstractions;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>
/// The instructions the random programs leave out: Rosetta lacks them, or they take an address from a register.
/// </summary>
public sealed unsafe class ExtensionTests(ITestOutputHelper output)
{
    private const int Vector = 32;

    // SHA

    private static readonly AssemblerRegisterXMM[] Message = [xmm3, xmm4, xmm5, xmm6];

    /// <summary>The usual loop never uses one register for both operands, which has to work as well.</summary>
    [NativeFact]
    public void Sha256Msg2ReadsItsSourceBeforeItWrites()
    {
        var before = new Machine();
        new Random(5).NextBytes(before.Ymm);
        var code = ControlFlowTests.Assemble(a =>
        {
            a.movdqa(xmm2, xmm1);
            a.movdqa(xmm3, xmm1);
            a.sha256msg2(xmm1, xmm1);
            a.sha256msg2(xmm2, xmm3);
        });
        lock (GuestMemory.Gate)
        {
            var (after, exit) = GuestProgram.Translate(code, before, MemoryOrdering.Hardware);
            Assert.Equal(GuestExit.StopAddress, exit);
            Assert.Equal(Convert.ToHexString(after.Ymm, 2 * Vector, 16), Convert.ToHexString(after.Ymm, Vector, 16));
            Assert.NotEqual(Convert.ToHexString(before.Ymm, Vector, 16), Convert.ToHexString(after.Ymm, Vector, 16));
        }
    }

    /// <summary>The usual loop for SHA-256 against .NET's, with the last operands in registers or in memory.</summary>
    [NativeTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Sha256OfRandomMessages(bool memory)
    {
        uint[] constants =
        [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
            0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
            0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
            0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
            0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
            0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];
        uint[] initial = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
        const int constantsAt = 256;
        const int scratchAt = 1024;
        var code = ControlFlowTests.Assemble(a =>
        {
            for (var n = 0; n < 4; n++)
            {
                a.movdqa(Message[n], __xmmword_ptr[r15 + (n * 16)]);
            }

            for (var n = 0; n < 16; n++)
            {
                var current = Message[n % 4];
                var last = Message[(n + 3) % 4];
                if (n >= 4)
                {
                    a.movdqa(xmm7, last);
                    a.palignr(xmm7, Message[(n + 2) % 4], 4);
                    if (memory)
                    {
                        a.movdqa(__xmmword_ptr[r15 + scratchAt], Message[(n + 1) % 4]);
                        a.sha256msg1(current, __xmmword_ptr[r15 + scratchAt]);
                        a.paddd(current, xmm7);
                        a.movdqa(__xmmword_ptr[r15 + scratchAt + 16], last);
                        a.sha256msg2(current, __xmmword_ptr[r15 + scratchAt + 16]);
                    }
                    else
                    {
                        a.sha256msg1(current, Message[(n + 1) % 4]);
                        a.paddd(current, xmm7);
                        a.sha256msg2(current, last);
                    }
                }

                a.movdqa(xmm0, current);
                a.paddd(xmm0, __xmmword_ptr[r15 + constantsAt + (n * 16)]);
                a.sha256rnds2(xmm2, xmm1);
                a.pshufd(xmm0, xmm0, 0x0E);
                if (memory)
                {
                    a.movdqa(__xmmword_ptr[r15 + scratchAt + 32], xmm2);
                    a.sha256rnds2(xmm1, __xmmword_ptr[r15 + scratchAt + 32]);
                }
                else
                {
                    a.sha256rnds2(xmm1, xmm2);
                }
            }
        });
        var random = new Random(1);
        for (var round = 0; round < 60; round++)
        {
            var (text, block) = RandomBlock(random, round % 56);
            var before = ControlFlowTests.Start();
            for (var n = 0; n < 16; n++)
            {
                BitConverter.TryWriteBytes(before.Data.AsSpan(n * 4), BinaryPrimitives.ReadUInt32BigEndian(block.AsSpan(n * 4)));
            }

            MemoryMarshal.AsBytes<uint>(constants).CopyTo(before.Data.AsSpan(constantsAt));
            // From the highest element down: A, B, E, F and C, D, G, H.
            int[] order = [5, 4, 1, 0, 7, 6, 3, 2];
            for (var n = 0; n < 8; n++)
            {
                BitConverter.TryWriteBytes(before.Ymm.AsSpan((n < 4 ? Vector : Vector * 2) + (n % 4 * 4)), initial[order[n]]);
            }

            var after = Run(code, before);
            var digest = new byte[32];
            for (var n = 0; n < 8; n++)
            {
                var word = BitConverter.ToUInt32(after.Ymm, (n < 4 ? Vector : Vector * 2) + (n % 4 * 4));
                BinaryPrimitives.WriteUInt32BigEndian(digest.AsSpan(order[n] * 4), word + initial[order[n]]);
            }

            Assert.Equal(Convert.ToHexString(SHA256.HashData(text)), Convert.ToHexString(digest));
        }
    }

    /// <summary>All three functions of SHA-1's rounds and its schedule, against .NET's.</summary>
    [NativeTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Sha1OfRandomMessages(bool memory)
    {
        uint[] initial = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
        const int scratchAt = 1024;
        var code = ControlFlowTests.Assemble(a =>
        {
            for (var n = 0; n < 4; n++)
            {
                a.movdqa(Message[n], __xmmword_ptr[r15 + (n * 16)]);
            }

            // xmm1 has A to D, xmm2 has E, and xmm0 keeps the A to D of four rounds earlier.
            for (var n = 0; n < 20; n++)
            {
                var current = Message[n % 4];
                if (n >= 4)
                {
                    a.sha1msg1(current, Message[(n + 1) % 4]);
                    a.pxor(current, Message[(n + 2) % 4]);
                    a.sha1msg2(current, Message[(n + 3) % 4]);
                }

                if (n == 0)
                {
                    a.paddd(xmm2, current);
                }
                else if (memory)
                {
                    a.movdqa(__xmmword_ptr[r15 + scratchAt], current);
                    a.sha1nexte(xmm2, __xmmword_ptr[r15 + scratchAt]);
                }
                else
                {
                    a.sha1nexte(xmm2, current);
                }

                a.movdqa(xmm0, xmm1);
                a.sha1rnds4(xmm1, xmm2, (byte)(n / 5));
                a.movdqa(xmm2, xmm0);
            }

            // Adds E's initial value to the last E.
            a.sha1nexte(xmm2, xmm7);
        });
        var random = new Random(2);
        for (var round = 0; round < 60; round++)
        {
            var (text, block) = RandomBlock(random, round % 56);
            var before = ControlFlowTests.Start();
            for (var n = 0; n < 16; n++)
            {
                // The first word of four goes into the highest element.
                BitConverter.TryWriteBytes(before.Data.AsSpan((n ^ 3) * 4), BinaryPrimitives.ReadUInt32BigEndian(block.AsSpan(n * 4)));
            }

            for (var n = 0; n < 4; n++)
            {
                BitConverter.TryWriteBytes(before.Ymm.AsSpan(Vector + ((3 - n) * 4)), initial[n]);
            }

            BitConverter.TryWriteBytes(before.Ymm.AsSpan((Vector * 2) + 12), initial[4]);
            BitConverter.TryWriteBytes(before.Ymm.AsSpan((Vector * 7) + 12), initial[4]);
            var after = Run(code, before);
            var digest = new byte[20];
            for (var n = 0; n < 4; n++)
            {
                BinaryPrimitives.WriteUInt32BigEndian(digest.AsSpan(n * 4), BitConverter.ToUInt32(after.Ymm, Vector + ((3 - n) * 4)) + initial[n]);
            }

            BinaryPrimitives.WriteUInt32BigEndian(digest.AsSpan(16), BitConverter.ToUInt32(after.Ymm, (Vector * 2) + 12));
            Assert.Equal(Convert.ToHexString(SHA1.HashData(text)), Convert.ToHexString(digest));
        }
    }

    private static (byte[] Text, byte[] Block) RandomBlock(Random random, int length)
    {
        var text = new byte[length];
        random.NextBytes(text);
        var block = new byte[64];
        text.CopyTo(block, 0);
        block[length] = 0x80;
        BinaryPrimitives.WriteInt32BigEndian(block.AsSpan(60), length * 8);
        return (text, block);
    }

    // Integers

    /// <summary>Two independent carry chains: each changes only its own flag.</summary>
    [NativeFact]
    public void AdcxAndAdoxKeepTheirCarriesApart()
    {
        var random = new Random(3);
        ulong[] values = [0, 1, uint.MaxValue, 1ul << 31, 1ul << 32, ulong.MaxValue, 1ul << 63, ulong.MaxValue - 1, long.MaxValue];
        foreach (var overflow in new[] { false, true })
        {
            foreach (var is64 in new[] { false, true })
            {
                var code = ControlFlowTests.Assemble(a =>
                {
                    switch (overflow, is64)
                    {
                        case (false, false): a.adcx(ebx, ecx); break;
                        case (false, true): a.adcx(rbx, __qword_ptr[r15 + 8]); break;
                        case (true, false): a.adox(ebx, __dword_ptr[r15 + 8]); break;
                        default: a.adox(rbx, rcx); break;
                    }
                });
                for (var n = 0; n < 300; n++)
                {
                    var (x, y) = (Pick(), Pick());
                    var flags = (uint)random.Next() & 0x8D5;
                    var before = ControlFlowTests.Start((3, x), (1, y));
                    BitConverter.TryWriteBytes(before.Data.AsSpan(8), y);
                    before.Flags = flags;
                    var after = Run(code, before);
                    var mask = overflow ? 0x800u : 0x001u;
                    var sum = (is64 ? (UInt128)x + y : (UInt128)(uint)x + (uint)y) + ((flags & mask) != 0 ? 1u : 0u);
                    Assert.Equal(is64 ? (ulong)sum : (uint)sum, after.Gpr[3]);
                    Assert.Equal((flags & ~mask) | (sum >> (is64 ? 64 : 32) != 0 ? mask : 0), after.Flags);
                }
            }
        }

        ulong Pick() => random.Next(2) == 0 ? values[random.Next(values.Length)] : (ulong)random.NextInt64() << random.Next(2);
    }

    /// <summary>shld and shrd on 16 bits by the counts whose result is defined.</summary>
    [OracleFact]
    public void SmallDoubleShiftsByClMatchRosetta()
    {
        var cases = new List<RandomPrograms.Case>();
        foreach (var code in new[] { Code.Shld_rm16_r16_CL, Code.Shrd_rm16_r16_CL })
        {
            var count = 0;
            foreach (var program in RandomPrograms.Build(code, 600, 1))
            {
                // Of cl, the lowest five bits count.
                var by = count++ % 17;
                program.Before.Gpr[1] = (program.Before.Gpr[1] & ~0xFFul) | (uint)by | (uint)(count % 8 << 5);
                cases.Add(program with { Undefined = by switch { 0 => 0, 1 => RflagsBits.AF, _ => RflagsBits.AF | RflagsBits.OF } });
            }
        }

        RandomPrograms.Compare(output, cases, MemoryOrdering.Hardware);
    }

    /// <summary>pop to memory, 16-bit pushes and pops, xlatb, and the branches that count in ecx.</summary>
    [OracleFact]
    public void UnusualIntegerFormsMatchRosetta()
    {
        (string Name, Action<Assembler> Build)[] programs =
        [
            ("pop [rsp + 8]", a => a.pop(__qword_ptr[rsp + 8])),
            ("pop word [rsp]", a => a.pop(__word_ptr[rsp])),
            ("pop [r15 + rcx * 8 + 16]", a => a.pop(__qword_ptr[r15 + (rcx * 8) + 16])),
            ("push and pop 16 bits", a =>
            {
                a.push(bx);
                a.push(__word_ptr[r15 + 40]);
                a.pop(__word_ptr[r15 + 48]);
                a.pop(dx);
                a.db(0x66, 0x6A, 0xFE); // push word -2
                a.db(0x66, 0x68, 0x34, 0x12); // push word 1234h
                a.pop(rax);
            }),
            ("pop rsp", a => a.pop(rsp)),
            ("xlatb", a => a.xlatb()),
            ("loop", a =>
            {
                var again = a.CreateLabel();
                a.mov(rcx, 0x1_0000_0005);
                a.Label(ref again);
                a.add(rdx, 3);
                a.db(0x67, 0xE2, 0xF9); // loop again, with ecx
            }),
            ("jecxz", a =>
            {
                a.mov(rcx, 0x1_0000_0000);
                a.db(0x67, 0xE3, 0x03); // jecxz over the inc
                a.inc(rdx);
                a.inc(rdx);
                a.db(0xE3, 0x03); // jrcxz over the inc
                a.inc(rdx);
            }),
        ];
        var random = new Random(5);
        var cases = new List<(byte[] Code, Machine Before)>();
        foreach (var (_, build) in programs)
        {
            var before = ControlFlowTests.Start((3, GuestMemory.Data + 512), (1, 3), (2, 7), (0, 0x1234_5678_9ABC_DE81));
            random.NextBytes(before.Data);
            before.Gpr[4] = GuestMemory.Data + 2048;
            BitConverter.TryWriteBytes(before.Data.AsSpan(2048), GuestMemory.Data + 3072);
            cases.Add((ControlFlowTests.Assemble(build), before));
        }

        var expected = RosettaOracle.Run(cases);
        for (var n = 0; n < cases.Count; n++)
        {
            var after = Run(cases[n].Code, cases[n].Before);
            Assert.Equal((programs[n].Name, Text(expected[n])), (programs[n].Name, Text(after)));
        }
    }

    [NativeFact]
    public void SegmentBasesAreRegisters()
    {
        lock (GuestMemory.Gate)
        {
            var assembler = new Assembler(64);
            assembler.rdfsbase(rax);
            assembler.rdgsbase(ecx);
            assembler.wrgsbase(rbx);
            assembler.wrfsbase(edx);
            assembler.mov(rsi, __qword_ptr.gs[8]);
            ControlFlowTests.AssembleAt(assembler, GuestMemory.Code).CopyTo(GuestMemory.CodeBytes);
            GuestMemory.DataBytes.Clear();
            BitConverter.TryWriteBytes(GuestMemory.DataBytes[8..], 0x55AA);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            var state = runner.State;
            state->FsBase = 0x1111_2222_3333_4444;
            state->GsBase = 0x5555_6666_7777_8888;
            state->Gpr[1] = ulong.MaxValue;
            state->Gpr[3] = GuestMemory.Data;
            state->Gpr[2] = 0xFFFF_FFFF_1234_5678;
            state->Rip = GuestMemory.Code;
            Assert.Equal(GuestExit.StopAddress, runner.Run());
            Assert.Equal((0x1111_2222_3333_4444ul, 0x7777_8888ul), (state->Gpr[0], state->Gpr[1]));
            Assert.Equal((0x1234_5678ul, GuestMemory.Data), (state->FsBase, state->GsBase));
            Assert.Equal(0x55AAul, state->Gpr[6]);
        }
    }

    /// <summary>What is left of cache control: clzero clears its line, and the rest do nothing to valid memory.</summary>
    [NativeFact]
    public void CacheControlTouchesOnlyItsLine()
    {
        var before = ControlFlowTests.Start((0, GuestMemory.Data + 1024 + 37));
        before.Data.AsSpan().Fill(0xCC);
        var after = Run(ControlFlowTests.Assemble(a =>
        {
            a.clzero();
            a.clflush(__byte_ptr[r15]);
            a.clflushopt(__byte_ptr[r15]);
            a.clwb(__byte_ptr[r15]);
            a.prefetchw(__byte_ptr[r15]);
            a.monitorx();
            a.mwaitx();
        }), before);
        var want = before.Data.ToArray();
        want.AsSpan(1024, 64).Clear();
        Assert.Equal(want, after.Data);
        Assert.Equal(before.Gpr, after.Gpr);
    }

    // Vectors

    [NativeFact]
    public void ScalarNonTemporalStoresWriteOneElement()
    {
        var before = ControlFlowTests.Start();
        for (var n = 0; n < 32; n++)
        {
            before.Ymm[n] = (byte)(n + 1);
        }

        var after = Run(ControlFlowTests.Assemble(a =>
        {
            a.movntss(__dword_ptr[r15 + 3], xmm0);
            a.movntsd(__qword_ptr[r15 + 32], xmm0);
        }), before);
        var want = new byte[Machine.DataSize];
        before.Ymm.AsSpan(0, 4).CopyTo(want.AsSpan(3));
        before.Ymm.AsSpan(0, 8).CopyTo(want.AsSpan(32));
        Assert.Equal(want, after.Data);
    }

    private static readonly Code[] Gathers =
    [
        Code.VEX_Vgatherdps_xmm_vm32x_xmm, Code.VEX_Vgatherdps_ymm_vm32y_ymm, Code.VEX_Vgatherdpd_xmm_vm32x_xmm, Code.VEX_Vgatherdpd_ymm_vm32x_ymm,
        Code.VEX_Vgatherqps_xmm_vm64x_xmm, Code.VEX_Vgatherqps_xmm_vm64y_xmm, Code.VEX_Vgatherqpd_xmm_vm64x_xmm, Code.VEX_Vgatherqpd_ymm_vm64y_ymm,
        Code.VEX_Vpgatherdd_xmm_vm32x_xmm, Code.VEX_Vpgatherdd_ymm_vm32y_ymm, Code.VEX_Vpgatherdq_xmm_vm32x_xmm, Code.VEX_Vpgatherdq_ymm_vm32x_ymm,
        Code.VEX_Vpgatherqd_xmm_vm64x_xmm, Code.VEX_Vpgatherqd_xmm_vm64y_xmm, Code.VEX_Vpgatherqq_xmm_vm64x_xmm, Code.VEX_Vpgatherqq_ymm_vm64y_ymm,
    ];

    /// <summary>Every gather with registers of every kind, positive and negative indices and some elements masked out.</summary>
    [OracleFact]
    public void GathersMatchRosetta()
    {
        var random = new Random(6);
        var cases = new List<RandomPrograms.Case>();
        foreach (var code in Gathers)
        {
            var info = code.ToOpCode();
            var wideIndex = info.GetOpKind(1).ToString().EndsWith('y');
            var longIndex = info.GetOpKind(1).ToString().Contains("64", StringComparison.Ordinal);
            var first = info.GetOpKind(0).ToString().StartsWith("ymm", StringComparison.Ordinal) ? Register.YMM0 : Register.XMM0;
            for (var n = 0; n < 60; n++)
            {
                var registers = Enumerable.Range(0, 16).OrderBy(_ => random.Next()).Take(3).ToArray();
                var before = ControlFlowTests.Start((13, GuestMemory.Data + 1500));
                random.NextBytes(before.Data);
                random.NextBytes(before.Ymm);
                var scale = 1 << random.Next(4);
                var index = before.Ymm.AsSpan(registers[1] * Vector, Vector);
                for (var at = 0; at < Vector; at += longIndex ? 8 : 4)
                {
                    var value = random.Next(-1000 / scale, 2000 / scale);
                    _ = longIndex ? BitConverter.TryWriteBytes(index[at..], (long)value) : BitConverter.TryWriteBytes(index[at..], value);
                }

                var instruction = new Instruction { Code = code };
                instruction.Op0Register = first + registers[0];
                instruction.Op1Kind = OpKind.Memory;
                instruction.MemoryBase = Register.R13;
                instruction.MemoryIndex = (wideIndex ? Register.YMM0 : Register.XMM0) + registers[1];
                instruction.MemoryIndexScale = scale;
                instruction.MemoryDisplSize = 8;
                instruction.MemoryDisplacement64 = random.Next(3) switch { 0 => 0, 1 => 100, _ => 500 };
                instruction.Op2Register = first + registers[2];
                cases.Add(new RandomPrograms.Case(Encode(instruction), before, 0, [instruction]));
            }
        }

        RandomPrograms.Compare(output, cases, MemoryOrdering.Hardware);
        RandomPrograms.Compare(output, cases.Take(200), MemoryOrdering.Barriers);
    }

    [OracleFact]
    public void MaskedByteStoresMatchRosetta()
    {
        var random = new Random(7);
        var cases = new List<RandomPrograms.Case>();
        foreach (var code in new[] { Code.Maskmovdqu_rDI_xmm_xmm, Code.VEX_Vmaskmovdqu_rDI_xmm_xmm })
        {
            for (var n = 0; n < 200; n++)
            {
                var before = ControlFlowTests.Start((7, GuestMemory.Data + (ulong)random.Next(3000)));
                random.NextBytes(before.Data);
                random.NextBytes(before.Ymm);
                var instruction = new Instruction
                {
                    Code = code,
                    Op0Kind = OpKind.MemorySegRDI,
                    Op1Register = Register.XMM0 + random.Next(16),
                    Op2Register = Register.XMM0 + random.Next(16),
                };
                cases.Add(new RandomPrograms.Case(Encode(instruction), before, 0, [instruction]));
            }
        }

        RandomPrograms.Compare(output, cases, MemoryOrdering.Hardware);
    }

    /// <summary>A gather that faults has changed nothing, and goes through once the address is there.</summary>
    [NativeFact]
    public void AGatherThatFaultsRunsAgain()
    {
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a => a.vpgatherdd(ymm1, __dword_ptr[r15 + (ymm2 * 4)], ymm3)).CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            var state = runner.State;
            GuestMemory.DataBytes.Clear();
            BitConverter.TryWriteBytes(GuestMemory.DataBytes[20..], 0x1234_5678);
            state->Gpr[15] = GuestMemory.Data;
            state->Rip = GuestMemory.Code;
            for (var n = 0; n < 2; n++)
            {
                state->Lower[2 + n] = state->Upper[2 + n] = 0xAAAA_AAAA_AAAA_AAAA;
                state->Lower[4 + n] = state->Upper[4 + n] = 0x0000_0005_0000_0005;
                state->Lower[6 + n] = state->Upper[6 + n] = ulong.MaxValue;
            }

            // The sixth element is a gigabyte further on.
            state->Upper[4] = 0x1000_0000_0000_0005;
            Assert.Equal(GuestExit.MemoryFault, runner.Run());
            Assert.Equal((GuestMemory.Data + 0x4000_0000, 0u), (state->FaultAddress, state->FaultIsWrite));
            Assert.Equal((0xAAAA_AAAA_AAAA_AAAA, ulong.MaxValue), (state->Lower[2], state->Lower[6]));

            state->Upper[4] = 0x0000_0005_0000_0005;
            Assert.Equal(GuestExit.StopAddress, runner.Run());
            Assert.Equal((0x1234_5678_1234_5678ul, 0x1234_5678_1234_5678ul), (state->Lower[2], state->Upper[3]));
            Assert.Equal((0ul, 0ul), (state->Lower[6], state->Upper[7]));
        }
    }

    /// <summary>A string comparison runs in managed code; its memory faults must still be the guest's.</summary>
    [NativeFact]
    public void AStringComparisonCanFault()
    {
        lock (GuestMemory.Gate)
        {
            ControlFlowTests.Assemble(a => a.pcmpistri(xmm1, __xmmword_ptr[rdi + 16], 0x18)).CopyTo(GuestMemory.CodeBytes);
            using var runner = GuestProgram.Runner(MemoryOrdering.Hardware);
            var state = runner.State;
            GuestMemory.DataBytes.Clear();
            "translate"u8.CopyTo(GuestMemory.DataBytes[16..]);
            state->Lower[2] = BitConverter.ToUInt64("transfer"u8);
            state->Lower[3] = 's';
            state->Gpr[1] = 99;
            state->Gpr[7] = 0x100;
            state->Rip = GuestMemory.Code;
            Assert.Equal(GuestExit.MemoryFault, runner.Run());
            Assert.Equal((0x110ul, 99ul), (state->FaultAddress, state->Gpr[1]));
            state->Gpr[7] = GuestMemory.Data;
            Assert.Equal(GuestExit.StopAddress, runner.Run());

            // "transfers" and "translate" differ at the sixth letter.
            Assert.Equal(5ul, state->Gpr[1]);
            Assert.Equal(0x0C1u, state->Flags);
        }
    }

    private static Machine Run(byte[] code, Machine before)
    {
        lock (GuestMemory.Gate)
        {
            var (after, exit) = GuestProgram.Translate(code, before, MemoryOrdering.Hardware);
            Assert.Equal(GuestExit.StopAddress, exit);
            return after;
        }
    }

    private static byte[] Encode(in Instruction instruction)
    {
        var writer = new ControlFlowTests.ArrayWriter();
        Iced.Intel.Encoder.Create(64, writer).Encode(instruction, GuestMemory.Code);
        return GuestProgram.WithExit(writer.ToArray());
    }

    private static string Text(Machine machine) =>
        $"{string.Join(' ', machine.Gpr.Select(g => g.ToString("X")))} {machine.Flags:X} {Convert.ToHexString(machine.Data)}";
}
