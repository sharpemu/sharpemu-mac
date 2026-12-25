// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Cpu.Native;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>Which ranges a guest fault asks the write ring about (DirectExecutionBackend.FaultRing.cs).</summary>
public sealed class FaultRingRangeTests
{
    private const ulong Object = 0xC9_211F_3360;
    private const ulong Stack = 0x6FFF_DE1F_F938;
    private const ulong Return = 0x8_02C8_7948;

    private static bool Readable(ulong address) => address is >= 0xC8_0000_0000 and < 0xCA_0000_0000 or >= Stack - 0x100 and < Stack + 0x1000;

    // One title: call qword ptr [r13 + r15 + 0x66D8] took a clobbered pointer 0x68A0 bytes into r13's object, so
    // the fault is at the bad target and only the call before the return address names the word.
    [Fact]
    public void ABadCallTargetNamesTheWordItCameFrom()
    {
        var registers = new Dictionary<string, ulong>(StringComparer.OrdinalIgnoreCase)
        {
            ["rip"] = 0xC_00A3_EFD0, ["rsp"] = Stack, ["rbp"] = Stack + 0x398, ["r13"] = Object, ["r15"] = 0x1C8, ["rax"] = Object + 0x6620,
            ["rdx"] = Object, ["rcx"] = 0,
        };
        byte[] call = [0x43, 0xFF, 0x94, 0x3D, 0xD8, 0x66, 0x00, 0x00];

        var ranges = DirectExecutionBackend.FaultRingRanges(
            registers,
            (address, bytes) =>
            {
                if (address != Return - 16)
                {
                    return false;
                }

                Array.Fill(bytes, (byte)0x90);
                call.CopyTo(bytes, bytes.Length - call.Length);
                return true;
            },
            (ulong address, out ulong value) =>
            {
                value = address == Stack ? Return : address == Stack + 0x28 ? 0xC9_2216_A000UL : 0UL;
                return Readable(address);
            });

        const ulong word = Object + 0x1C8 + 0x66D8;
        Assert.Contains(ranges, range => range.Start == (word & ~0x3FUL) && range.Label == $"operand of the call at 0x802C87940 = 0x{word:X}");
        // The object's own range reaches the word too; registers that point at the same bytes share a range.
        var held = Assert.Single(ranges, range => range.Label.StartsWith("r13", StringComparison.Ordinal));
        Assert.Equal("r13,rdx", held.Label);
        Assert.Contains(ranges, range => range.Label == "rax");
        Assert.True(held.Start <= Object && word + 8 <= held.Start + held.Size);
        Assert.Contains(ranges, range => range.Label == "rsp+0x28" && range.Start <= 0xC9_2216_A000);
        Assert.DoesNotContain(ranges, range => range.Label.Contains("rbp") || range.Label.Contains("rcx") || range.Label.Contains("r15"));
    }

    [Fact]
    public void AFaultingLoadNamesItsOperand()
    {
        var registers = new Dictionary<string, ulong>(StringComparer.OrdinalIgnoreCase) { ["rip"] = 0x8_0000_1000, ["rsp"] = Stack, ["r15"] = Object };

        // mov rcx, qword ptr [r15 + 0x18]
        byte[] load = [0x49, 0x8B, 0x4F, 0x18];
        var ranges = DirectExecutionBackend.FaultRingRanges(
            registers,
            (address, bytes) =>
            {
                load.CopyTo(bytes, 0);
                return address == 0x8_0000_1000;
            },
            (ulong address, out ulong value) =>
            {
                value = 0;
                return Readable(address);
            });

        Assert.Contains(ranges, range => range.Label == $"operand of the instruction at 0x800001000 = 0x{Object + 0x18:X}");
    }
}
