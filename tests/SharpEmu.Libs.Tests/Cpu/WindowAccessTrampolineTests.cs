// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE.GuestMemory;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// What a blocked-window trampoline may contain, without running one (BlockedWindowExecutionTests runs them): the
/// guest's instruction once and otherwise unchanged, nothing else that changes the flags, no store above RSP minus
/// what the guest may still use, and a refusal with a reason for every form that is not modelled.
/// </summary>
public sealed class WindowAccessTrampolineTests
{
    private const ulong Site = 0x8_0000_1000;
    private const ulong Table = 0x1_2345_0000;

    private static Instruction Decode(params byte[] code)
    {
        var decoder = Decoder.Create(64, new ByteArrayCodeReader(code), Site);
        decoder.Decode(out var instruction);
        Assert.False(instruction.IsInvalid);
        Assert.Equal(code.Length, instruction.Length);
        return instruction;
    }

    private static byte[] Encode(Action<Assembler> emit)
    {
        var assembler = new Assembler(64);
        emit(assembler);
        using var stream = new MemoryStream();
        assembler.Assemble(new StreamCodeWriter(stream), Site);
        return stream.ToArray();
    }

    public static TheoryData<string, byte[]> PlainAccesses()
    {
        var data = new TheoryData<string, byte[]>();
        void Add(string name, Action<Assembler> emit) => data.Add(name, Encode(emit));
        Add("mov [r15], 0 (the title's first store)", c => c.mov(__qword_ptr[r15], 0));
        Add("mov rax, [rbx]", c => c.mov(rax, __qword_ptr[rbx]));
        Add("mov [rcx+rdx*8+0x1234], r9d", c => c.mov(__dword_ptr[rcx + rdx * 8 + 0x1234], r9d));
        Add("mov [rbx], ah", c => c.mov(__byte_ptr[rbx], ah));
        Add("add [rsp+8], rax", c => c.add(__qword_ptr[rsp + 8], rax));
        Add("lock cmpxchg [rdi], rsi", c => c.@lock.cmpxchg(__qword_ptr[rdi], rsi));
        Add("lock cmpxchg16b [rsi]", c => c.@lock.cmpxchg16b(__xmmword_ptr[rsi]));
        Add("vmovdqu [rax+r8], ymm9", c => c.vmovdqu(__ymmword_ptr[rax + r8], ymm9));
        Add("adc rax, [rax]", c => c.adc(rax, __qword_ptr[rax]));
        return data;
    }

    [Theory]
    [MemberData(nameof(PlainAccesses))]
    public void TheAccessIsTheGuestsOwnInstructionAndNothingElseTouchesFlagsOrTheRedZone(string name, byte[] code)
    {
        var original = Decode(code);
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, 0, out var body, out var refusal), $"{name}: {refusal}");
        var factory = new InstructionInfoFactory();
        var accesses = 0;
        var moved = 0L;
        foreach (var instruction in body.Code)
        {
            var restores = instruction.Code == Code.Mov_r64_rm64 && instruction.MemoryBase == Register.RSP && original.MemoryBase != Register.RSP;
            if (instruction.Code == original.Code && !restores)
            {
                accesses++;
                Assert.Equal(original.HasLockPrefix, instruction.HasLockPrefix);
                Assert.Equal(original.MemorySize, instruction.MemorySize);
                continue;
            }

            Assert.True(instruction.RflagsModified == RflagsBits.None, $"{name}: {instruction} changes the flags");
            if (instruction.Code == Code.Lea_r64_m && instruction.Op0Register == Register.RSP)
            {
                moved += unchecked((long)instruction.MemoryDisplacement64);
                continue;
            }

            foreach (var memory in factory.GetInfo(instruction).GetUsedMemory())
            {
                if (memory.Access is OpAccess.Write or OpAccess.ReadWrite)
                {
                    // A signal may use anything below RSP minus the red zone, and the guest what is above it.
                    Assert.Equal(Register.RSP, memory.Base);
                    var fromGuestStack = moved + unchecked((long)memory.Displacement);
                    Assert.InRange(fromGuestStack, moved, -128 - 8);
                }
            }
        }

        Assert.Equal(1, accesses);
        Assert.Equal(0, moved);
        Assert.Equal(original.NextIP, body.Code[^1].NearBranchTarget);
    }

    [Theory]
    [InlineData("mov edx, 4", new byte[] { 0xBA, 4, 0, 0, 0 }, 2)]
    [InlineData("mov rdi, rbx", new byte[] { 0x48, 0x89, 0xDF }, 2)]
    [InlineData("lea rdx, [rax+8]", new byte[] { 0x48, 0x8D, 0x50, 8 }, 2)]
    [InlineData("mov rdx, [rsp+8]", new byte[] { 0x48, 0x8B, 0x54, 0x24, 8 }, 2)]
    [InlineData("mov rdx, [rip+16]", new byte[] { 0x48, 0x8B, 0x15, 16, 0, 0, 0 }, 2)]
    [InlineData("push rax", new byte[] { 0x50 }, 2)]
    [InlineData("je +16", new byte[] { 0x74, 16 }, 2)]
    [InlineData("jmp +16", new byte[] { 0xEB, 16 }, 1)]
    [InlineData("ret", new byte[] { 0xC3 }, 1)]
    [InlineData("jmp rax", new byte[] { 0xFF, 0xE0 }, 1)]
    [InlineData("call +0x1000", new byte[] { 0xE8, 0, 0x10, 0, 0 }, 3)]
    [InlineData("call rax", new byte[] { 0xFF, 0xD0 }, 3)]
    [InlineData("vaddps ymm0, ymm1, ymm2", new byte[] { 0xC5, 0xF4, 0x58, 0xC2 }, 2)]
    [InlineData("mov rdx, [rbx]", new byte[] { 0x48, 0x8B, 0x13 }, 0)]
    [InlineData("call [rax+8]", new byte[] { 0xFF, 0x50, 8 }, 0)]
    [InlineData("leave", new byte[] { 0xC9 }, 0)]
    [InlineData("rep movsb", new byte[] { 0xF3, 0xA4 }, 0)]
    [InlineData("mov rax, fs:[0]", new byte[] { 0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0 }, 0)]
    [InlineData("rdtsc", new byte[] { 0x0F, 0x31 }, 0)]
    [InlineData("cpuid", new byte[] { 0x0F, 0xA2 }, 0)]
    [InlineData("syscall", new byte[] { 0x0F, 0x05 }, 0)]
    [InlineData("int3", new byte[] { 0xCC }, 0)]
    [InlineData("int 0x41", new byte[] { 0xCD, 0x41 }, 0)]
    [InlineData("ud2", new byte[] { 0x0F, 0x0B }, 0)]
    [InlineData("pause", new byte[] { 0xF3, 0x90 }, 0)]
    [InlineData("extrq xmm0, 8, 8", new byte[] { 0x66, 0x0F, 0x78, 0xC0, 8, 8 }, 0)]
    [InlineData("adcx rax, rcx", new byte[] { 0x66, 0x48, 0x0F, 0x38, 0xF6, 0xC1 }, 0)]
    [InlineData("loop -2", new byte[] { 0xE2, 0xFE }, 0)]
    [InlineData("jmp fword ptr [rax]", new byte[] { 0xFF, 0x28 }, 0)]
    public void OnlyAnInstructionThatDoesTheSameElsewhereIsMoved(string name, byte[] code, int instructions)
    {
        var decoder = Decoder.Create(64, new ByteArrayCodeReader(code), Site);
        decoder.Decode(out var guest);
        Assert.Equal(code.Length, guest.Length);
        Assert.True(WindowAccessTrampoline.TryBuildCopy(in guest, out var body) == (instructions != 0), name);
        if (instructions == 0)
        {
            return;
        }

        Assert.Equal(instructions, body.Code.Count);
        using var stream = new MemoryStream();
        const ulong Elsewhere = Site - 0x12_3450;
        Assert.True(BlockEncoder.TryEncode(64, new InstructionBlock(new StreamCodeWriter(stream), body.Code, Elsewhere), out var error, out _), $"{name}: {error}");
        var copy = Decoder.Create(64, new ByteArrayCodeReader(stream.ToArray()), Elsewhere);
        copy.Decode(out var first);
        if (guest.FlowControl is FlowControl.Call or FlowControl.IndirectCall)
        {
            // It pushes the address it always pushed and goes where it always went.
            Assert.Equal(Code.Push_rm64, first.Code);
            var pushed = (int)(first.IPRelativeMemoryAddress - Elsewhere);
            Assert.Equal(guest.NextIP, BitConverter.ToUInt64(stream.ToArray(), pushed));
            copy.Decode(out var jump);
            Assert.Equal(guest.FlowControl == FlowControl.Call ? guest.NearBranchTarget : 0, jump.NearBranchTarget);
            Assert.True(copy.IP <= Elsewhere + (ulong)pushed);
            return;
        }

        Assert.Equal((guest.Mnemonic, guest.MemoryBase, guest.MemoryDisplacement64, guest.NearBranchTarget), (first.Mnemonic, first.MemoryBase, first.MemoryDisplacement64, first.NearBranchTarget));
        if (instructions == 2)
        {
            copy.Decode(out var back);
            Assert.Equal(guest.NextIP, back.NearBranchTarget);
        }
    }

    [Fact]
    public void WhateverRegistersAnInstructionNamesAndWhicheverAreFreeItFindsItsOperandsAndLeavesTheRest()
    {
        // A title's `mov [rcx+rdx], ah` could not be encoded: only R15 was free, and AH has no encoding beside it.
        var random = new System.Random(20261222);
        Code[] codes =
        [
            Code.Mov_rm8_r8, Code.Mov_r8_rm8, Code.Add_rm8_r8, Code.Xchg_rm8_r8, Code.Cmpxchg_rm8_r8, Code.Mov_rm16_r16, Code.Cmp_r16_rm16, Code.Mov_rm32_r32,
            Code.Mov_r32_rm32, Code.Mov_rm64_r64, Code.Mov_r64_rm64, Code.Adc_r64_rm64, Code.Xadd_rm64_r64, Code.Xchg_rm64_r64, Code.Cmpxchg_rm64_r64,
            Code.Movzx_r32_rm8, Code.Movsxd_r64_rm32, Code.Cmovb_r64_rm64, Code.Bsf_r64_rm64, Code.Imul_r64_rm64, Code.Mov_rm32_imm32, Code.Mul_rm64, Code.Div_rm64,
            Code.Inc_rm8, Code.Shl_rm64_CL, Code.Cmpxchg16b_m128, Code.Push_rm64, Code.Pop_rm64, Code.Call_rm64, Code.Jmp_rm64, Code.Movups_xmm_xmmm128,
            Code.Movups_xmmm128_xmm, Code.Cvttsd2si_r64_xmmm64, Code.Pextrd_rm32_xmm_imm8, Code.VEX_Vmovdqu_ymmm256_ymm, Code.VEX_Vaddps_ymm_ymm_ymmm256,
            Code.VEX_Vmaskmovps_m256_ymm_ymm, Code.VEX_Shlx_r64_rm64_r64, Code.VEX_Andn_r64_r64_rm64, Code.VEX_Mulx_r64_r64_rm64, Code.VEX_Vgatherdps_ymm_vm32y_ymm, Code.VEX_Vpgatherqq_xmm_vm64x_xmm,
            Code.VEX_Vgatherqps_xmm_vm64y_xmm, Code.Stosb_m8_AL, Code.Stosq_m64_RAX, Code.Lodsb_AL_m8, Code.Lodsd_EAX_m32, Code.Lodsq_RAX_m64, Code.Movsb_m8_m8, Code.Movsq_m64_m64,
            Code.Scasb_AL_m8, Code.Cmpsb_m8_m8, Code.Maskmovdqu_rDI_xmm_xmm,
        ];
        var checkedForms = new Dictionary<Code, int>();
        var problems = new Dictionary<Code, string>();
        for (var round = 0; round < 40_000; round++)
        {
            var code = codes[round % codes.Length];
            if (RandomInstruction(code, random) is not { } guest)
            {
                continue;
            }

            var dead = (round / codes.Length % 4) switch { 0 => (ushort)0, 1 => ushort.MaxValue, 2 => (ushort)(1 << random.Next(16)), _ => (ushort)random.Next(0x10000) };
            dead &= 0xFFEF; // never RSP
            var label = $"{guest} with 0x{dead:X4} free";
            var problem = !WindowAccessTrampoline.TryBuild(in guest, Table, dead, out var body, out var refusal) ? $"refused: {refusal}"
                : WindowAccessTrampolineChecker.Check(in guest, body, Table, dead)
                    ?? (BlockEncoder.TryEncode(64, new InstructionBlock(new StreamCodeWriter(new MemoryStream()), body.Code, Site + 0x100_0000), out var error, out _) ? null : error);
            checkedForms[code] = checkedForms.GetValueOrDefault(code) + 1;
            if (problem is not null && problems.Count < 20)
            {
                problems.TryAdd(code, $"{label}: {problem}");
            }
        }

        Assert.True(problems.Count == 0, string.Join(Environment.NewLine, problems.Values));
        Assert.All(codes, code => Assert.True(checkedForms.GetValueOrDefault(code) > 50, $"{code}: {checkedForms.GetValueOrDefault(code)}"));
    }

    // An instruction of that form with random registers and a random address, as the decoder gives it; null where they exclude each other.
    private static Instruction? RandomInstruction(Code code, System.Random random)
    {
        var instruction = new Instruction { Code = code };
        var info = code.ToOpCode();
        for (var operand = 0; operand < info.OpCount; operand++)
        {
            var kind = info.GetOpKind(operand).ToString();
            if (kind.StartsWith("imm", StringComparison.Ordinal))
            {
                instruction.SetOpKind(operand, code == Code.Mov_rm32_imm32 ? OpKind.Immediate32 : OpKind.Immediate8);
                instruction.SetImmediate(operand, 5);
            }
            else if (kind.Contains("mem", StringComparison.Ordinal) && !kind.StartsWith("seg_", StringComparison.Ordinal) && !kind.StartsWith("es_", StringComparison.Ordinal))
            {
                instruction.SetOpKind(operand, OpKind.Memory);
                var vectorIndex = kind.Contains("vsib", StringComparison.Ordinal);
                instruction.MemoryBase = Register.RAX + random.Next(16);
                instruction.MemoryIndex = vectorIndex ? (kind.Contains("y", StringComparison.Ordinal) ? Register.YMM0 : Register.XMM0) + random.Next(16)
                    : random.Next(2) == 0 ? Register.None : Register.RAX + random.Next(16);
                instruction.MemoryIndexScale = instruction.MemoryIndex == Register.None ? 1 : 1 << random.Next(4);
                var displacement = random.Next(3) switch { 0 => 0L, 1 => random.Next(-128, 128), _ => random.Next(-0x10_0000, 0x10_0000) };
                instruction.MemoryDisplacement64 = unchecked((ulong)displacement);
                instruction.MemoryDisplSize = displacement == 0 ? 0 : displacement is >= -128 and < 128 ? 1 : 8;
                if (instruction.MemoryIndex == Register.RSP) return null;
            }
            else
            {
                var register = kind.StartsWith("r8", StringComparison.Ordinal) ? Register.AL + random.Next(20)
                    : kind.StartsWith("r16", StringComparison.Ordinal) ? Register.AX + random.Next(16)
                    : kind.StartsWith("r32", StringComparison.Ordinal) ? Register.EAX + random.Next(16)
                    : kind.StartsWith("r64", StringComparison.Ordinal) ? Register.RAX + random.Next(16)
                    : kind.StartsWith("xmm", StringComparison.Ordinal) ? Register.XMM0 + random.Next(code.ToString().StartsWith("VEX", StringComparison.Ordinal) ? 16 : 8)
                    : kind.StartsWith("ymm", StringComparison.Ordinal) ? Register.YMM0 + random.Next(16)
                    : kind == "cl" ? Register.CL
                    : Register.None;
                if (register is Register.ESP or Register.SP or Register.SPL) return null;
                if (register == Register.None) continue; // a string instruction's own, encoded by hand below
                instruction.SetOpKind(operand, OpKind.Register);
                instruction.SetOpRegister(operand, register);
            }
        }

        using var stream = new MemoryStream();
        var encoder = Encoder.Create(64, new StreamCodeWriter(stream));
        var known = info.Mnemonic is Mnemonic.Stosb or Mnemonic.Stosq or Mnemonic.Lodsb or Mnemonic.Lodsd or Mnemonic.Lodsq or Mnemonic.Movsb or Mnemonic.Movsq or Mnemonic.Scasb or Mnemonic.Cmpsb;
        byte[] bytes;
        if (known)
        {
            byte[] opcode = info.Mnemonic switch
            {
                Mnemonic.Stosb => [0xAA], Mnemonic.Stosq => [0x48, 0xAB], Mnemonic.Lodsb => [0xAC], Mnemonic.Lodsd => [0xAD], Mnemonic.Lodsq => [0x48, 0xAD],
                Mnemonic.Movsb => [0xA4], Mnemonic.Movsq => [0x48, 0xA5], Mnemonic.Scasb => [0xAE], _ => [0xA6],
            };
            bytes = random.Next(2) == 0 ? opcode : [0xF3, .. opcode];
        }
        else if (code == Code.Maskmovdqu_rDI_xmm_xmm)
        {
            bytes = [0x66, 0x0F, 0xF7, (byte)(0xC0 | random.Next(64))];
        }
        else if (!encoder.TryEncode(instruction, Site, out _, out _))
        {
            return null; // AH beside R8, for one
        }
        else
        {
            bytes = stream.ToArray();
        }

        var decoder = Decoder.Create(64, new ByteArrayCodeReader(bytes), Site);
        decoder.Decode(out var decoded);
        // A gather whose destination, index and mask are not three registers raises #UD.
        return decoded.IsInvalid || decoded.Code != code ? null : decoded;
    }

    [Fact]
    public void RegistersTheGuestNoLongerNeedsAreUsedWithoutSavingThem()
    {
        // mov rax, [rbx]: RAX is the instruction's own to overwrite, and RCX is known dead behind it.
        var original = Decode(0x48, 0x8B, 0x03);
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, 1 << 1, out var body, out _));
        Assert.DoesNotContain(body.Code, instruction => instruction.Op0Register == Register.RSP || instruction.MemoryBase == Register.RSP);

        // Without that knowledge RCX is not free.
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, 0, out body, out _));
        Assert.Contains(body.Code, instruction => instruction.MemoryBase == Register.RSP);
    }

    [Theory]
    [InlineData("call [r13+0x10]", new byte[] { 0x41, 0xFF, 0x55, 0x10 })]
    [InlineData("jmp [rax]", new byte[] { 0xFF, 0x20 })]
    public void WhatTheCodeBehindACallOrJumpOverwritesIsStillReadWhereItGoes(string name, byte[] code)
    {
        var original = Decode(code);
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, 0, out var careful, out _), name);
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, ushort.MaxValue, out var body, out _), name);
        Assert.Equal(careful.Code.Select(instruction => instruction.ToString()), body.Code.Select(instruction => instruction.ToString()));
    }

    [Theory]
    [InlineData("vpgatherdd xmm0, [rax+xmm1], xmm2", 1, new byte[] { 0xC4, 0xE2, 0x69, 0x90, 0x04, 0x08 })]
    [InlineData("vgatherdps ymm0, [rax+ymm1], ymm2", 2, new byte[] { 0xC4, 0xE2, 0x6D, 0x92, 0x04, 0x08 })]
    [InlineData("vgatherqpd ymm0, [rsp+ymm1], ymm2", 1, new byte[] { 0xC4, 0xE2, 0xED, 0x93, 0x04, 0x0C })]
    public void AGatherIsDoneByGathersOfWholeAddressesWithoutTouchingTheFlags(string name, int gathers, byte[] code)
    {
        var original = Decode(code);
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, 0, out var body, out var refusal), $"{name}: {refusal}");
        Assert.All(body.Code, instruction => Assert.True(instruction.RflagsModified == RflagsBits.None, $"{name}: {instruction}"));
        var done = body.Code.Where(instruction => instruction.MemoryIndex.IsVectorRegister()).ToArray();
        Assert.Equal(gathers, done.Length);
        Assert.All(done, gather => Assert.True(gather.MemoryBase == Register.None && gather.MemoryIndexScale == 1 && gather.MemoryDisplacement64 == 0));
        Assert.Equal(original.NextIP, body.Code[^1].NearBranchTarget);
    }

    [Theory]
    [InlineData("lodsd", new byte[] { 0xAD })]
    [InlineData("lodsq", new byte[] { 0x48, 0xAD })]
    [InlineData("rep movsq", new byte[] { 0xF3, 0x48, 0xA5 })]
    public void AStringInstructionLeavesTheComplementsOfItsPointersAlone(string name, byte[] code)
    {
        var original = Decode(code);
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, ushort.MaxValue, out var body, out _), name);
        var used = new InstructionInfoFactory().GetInfo(original).GetUsedRegisters().Select(register => register.Register.GetFullRegister()).ToArray();
        Assert.All(body.Pointers, pointer => Assert.DoesNotContain(pointer.Complement, used));
    }

    [Theory]
    [InlineData("mov rax, fs:[0]", "segment", new byte[] { 0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0 })]
    [InlineData("mov eax, [ebx]", "32-bit address", new byte[] { 0x67, 0x8B, 0x03 })]
    [InlineData("rep movsb with ESI, EDI", "32-bit address", new byte[] { 0x67, 0xF3, 0xA4 })]
    [InlineData("vpgatherdd xmm0{k1}, [rax+xmm1]", "vector-indexed", new byte[] { 0x62, 0xF2, 0x7D, 0x09, 0x90, 0x04, 0x08 })]
    [InlineData("mov rax, [rip+0]", "instruction-relative", new byte[] { 0x48, 0x8B, 0x05, 0, 0, 0, 0 })]
    [InlineData("add rax, rbx", "no single memory operand", new byte[] { 0x48, 0x01, 0xD8 })]
    [InlineData("xlatb", "unsupported form", new byte[] { 0xD7 })]
    [InlineData("jmp far [rax]", "unsupported form", new byte[] { 0x48, 0xFF, 0x28 })]
    [InlineData("mov esp, [rax]", "partial stack pointer", new byte[] { 0x8B, 0x20 })]
    public void AFormThatIsNotModelledIsRefusedWithItsReason(string name, string reason, byte[] code)
    {
        var instruction = Decode(code);
        Assert.False(WindowAccessTrampoline.TryBuild(in instruction, Table, 0, out _, out var refusal), name);
        Assert.Contains(reason, refusal);
    }

    [Fact]
    public void ARegisterIsDeadOnlyWhenItIsOverwrittenWholeBeforeAnythingReadsIt()
    {
        static ushort Dead(Action<Assembler> emit) => WindowAccessTrampoline.FindDeadRegisters(Encode(emit), Site);

        // Written whole: 64-bit and 32-bit (which clears the upper half).
        Assert.Equal((1 << 0) | (1 << 1), Dead(c => { c.mov(rax, 1); c.mov(ecx, 2); c.ret(); }) & 0b11);
        // Read first, partly written, conditionally written, or possibly left alone.
        Assert.Equal(0, Dead(c => { c.add(rax, 1); c.mov(rax, 2); }) & 1);
        Assert.Equal(0, Dead(c => { c.mov(al, 1); c.mov(rbx, rax); }) & 1);
        Assert.Equal(0, Dead(c => c.cmove(rax, rbx)) & 1);
        Assert.Equal(0, Dead(c => c.bsf(rax, rbx)) & 1);
        // Used as an address by the instruction that overwrites it.
        Assert.Equal(0, Dead(c => c.mov(rax, __qword_ptr[rax])) & 1);
        // What is behind a branch is not known to run.
        Assert.Equal(0, Dead(c => { var away = c.CreateLabel(); c.jne(away); c.mov(rax, 1); c.Label(ref away); c.nop(); }) & 1);
        // Bytes cut off in the middle of an instruction say nothing.
        Assert.Equal(0, WindowAccessTrampoline.FindDeadRegisters([0x48, 0xB8, 0x01, 0x00], Site));
    }

    [Fact]
    public void TheLookupAddsTheTwinOffsetInsideTheWindowAndNothingElsewhere()
    {
        // The rotations and the table the trampolines use, on the addresses at every edge.
        static ulong Looked(ulong address)
        {
            var granule = (ushort)((address >> GuestAddressWindow.GranuleShift) | (address << (64 - GuestAddressWindow.GranuleShift)));
            var inside = (ulong)granule << GuestAddressWindow.GranuleShift is var start &&
                start >= GuestAddressWindow.Start && start < GuestAddressWindow.End ? 1UL : 0;
            return address + (inside << GuestAddressWindow.TwinBit);
        }

        foreach (var address in new[]
        {
            0UL, 0x7FFF_FFFFUL, 0x8_0000_0000UL, GuestAddressWindow.Start - 1, GuestAddressWindow.Start, 0x10_0000_0000UL,
            0x11_0020_0000UL, 0x20_0000_FFFFUL, GuestAddressWindow.End - 1, GuestAddressWindow.End, 0x7FFF_FFFF_FFFFUL,
        })
        {
            var expected = GuestAddressWindow.Contains(address) ? address + GuestAddressWindow.TwinOffset : address;
            Assert.Equal(expected, Looked(address));
        }

        Assert.Equal(0UL, GuestAddressWindow.Start & ((1UL << GuestAddressWindow.GranuleShift) - 1));
        Assert.Equal(0UL, GuestAddressWindow.End & ((1UL << GuestAddressWindow.GranuleShift) - 1));
    }
}
