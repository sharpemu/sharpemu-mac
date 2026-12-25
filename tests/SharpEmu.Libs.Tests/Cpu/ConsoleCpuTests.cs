// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Iced.Intel;
using SharpEmu.Core.Cpu;
using SharpEmu.Cpu.Translation;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>What translated guest code learns about the CPU it runs on.</summary>
public sealed unsafe class ConsoleCpuTests
{
    private const ulong Address = 0x8_0000_1000;

    [Theory]
    [InlineData(0u)]
    [InlineData(0x8000_0000u)]
    public void TheVendorIsTheConsoles(uint leaf)
    {
        var (_, ebx, ecx, edx) = ConsoleCpu.Identify(leaf, 0);
        Assert.Equal("AuthenticAMD", System.Text.Encoding.ASCII.GetString(MemoryMarshal.AsBytes<uint>([ebx, edx, ecx])));
    }

    /// <summary>A guest that asks before it uses an instruction must not be told of one the console does not have.</summary>
    [Fact]
    public void OnlyWhatTheConsoleHasIsReported()
    {
        const int avx = 28, sse42 = 20, osXsave = 27, avx2 = 5, sha = 29, avx512 = 16, sse4a = 6, xop = 11, fma4 = 16, tbm = 21;
        var basic = ConsoleCpu.Identify(1, 0).Ecx;
        var structured = ConsoleCpu.Identify(7, 0);
        var extended = ConsoleCpu.Identify(0x8000_0001, 0).Ecx;
        Assert.All([avx, sse42, osXsave], bit => Assert.True(IsSet(basic, bit), $"leaf 1, ecx bit {bit}"));
        Assert.All([avx2, sha], bit => Assert.True(IsSet(structured.Ebx, bit), $"leaf 7, ebx bit {bit}"));
        Assert.True(IsSet(extended, sse4a));
        Assert.False(IsSet(structured.Ebx, avx512));
        Assert.All([xop, fma4, tbm], bit => Assert.False(IsSet(extended, bit), $"leaf 0x80000001, ecx bit {bit}"));

        // 256-bit AES and carry-less multiplication, which came later.
        Assert.False(IsSet(structured.Ecx, 9) || IsSet(structured.Ecx, 10));

        // Every leaf up to the highest is valid, and what is behind it says nothing.
        Assert.Equal(default, ConsoleCpu.Identify(0x4000_0000, 0));

        static bool IsSet(uint value, int bit) => (value >> bit & 1) != 0;
    }

    [Fact]
    public void CpuidFillsFourRegistersAndClearsTheirUpperHalves()
    {
        var state = NewState();
        state->Gpr[0] = 0xFFFF_FFFF_0000_0001;
        state->Gpr[1] = ulong.MaxValue;
        Assert.True(Execute(state, a => a.cpuid(), out var length));
        var (eax, ebx, ecx, edx) = ConsoleCpu.Identify(1, uint.MaxValue);
        Assert.Equal((eax, ecx, edx, ebx), (state->Gpr[0], state->Gpr[1], state->Gpr[2], state->Gpr[3]));
        Assert.Equal(Address + length, state->Rip);
        NativeMemory.Free(state);
    }

    [Fact]
    public void TheTimeGoesOn()
    {
        var state = NewState();
        ulong previous = 0;
        for (var n = 0; n < 3; n++)
        {
            state->Gpr[0] = state->Gpr[2] = ulong.MaxValue;
            Assert.True(Execute(state, a => a.rdtsc(), out _));
            Assert.True(state->Gpr[0] <= uint.MaxValue && state->Gpr[2] <= uint.MaxValue);
            var now = state->Gpr[2] << 32 | state->Gpr[0];
            Assert.True(now > previous);
            previous = now;
            Thread.Sleep(1);
        }

        NativeMemory.Free(state);
    }

    [Fact]
    public void RandomNumbersKeepTheWidthOfTheirRegister()
    {
        var state = NewState();
        const ulong old = 0x1122_3344_5566_7788;
        state->Gpr[3] = state->Gpr[9] = state->Gpr[15] = old;
        state->Flags = 0x8D4;
        Assert.True(Execute(state, a => a.rdrand(bx), out _));
        Assert.Equal(old >> 16, state->Gpr[3] >> 16);
        Assert.Equal(1u, state->Flags);
        Assert.True(Execute(state, a => a.rdseed(r9d), out _));
        Assert.True(state->Gpr[9] <= uint.MaxValue);
        Assert.True(Execute(state, a => a.rdrand(r15), out _));
        Assert.NotEqual(old, state->Gpr[15]);
        NativeMemory.Free(state);
    }

    /// <summary>What it cannot answer is left for the caller to refuse, with nothing changed.</summary>
    [Fact]
    public void OtherInstructionsAndRegistersAreRefused()
    {
        var state = NewState();
        state->Gpr[1] = 1;
        Assert.False(Execute(state, a => a.xgetbv(), out _));
        Assert.False(Execute(state, a => a.hlt(), out _));
        Assert.Equal((Address, 0ul, 1ul, 0ul), (state->Rip, state->Gpr[0], state->Gpr[1], state->Gpr[2]));
        state->Gpr[1] = 0;
        Assert.True(Execute(state, a => a.xgetbv(), out _));
        Assert.Equal((7ul, 0ul), (state->Gpr[0], state->Gpr[2]));
        NativeMemory.Free(state);
    }

    private static GuestState* NewState() => (GuestState*)NativeMemory.AllocZeroed((nuint)sizeof(GuestState));

    private static bool Execute(GuestState* state, Action<Assembler> build, out ulong length)
    {
        var assembler = new Assembler(64);
        build(assembler);
        using var stream = new MemoryStream();
        assembler.Assemble(new StreamCodeWriter(stream), Address);
        var instruction = Decoder.Create(64, stream.ToArray(), Address, DecoderOptions.None).Decode();
        length = (ulong)instruction.Length;
        state->Rip = Address;
        return ConsoleCpu.TryExecute(state, instruction);
    }
}
