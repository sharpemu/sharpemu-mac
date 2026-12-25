// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

public sealed class OneRegisterResultTests
{
    // s4 = the count or bit found in s[0:1], then s6 = s5: the 64 bits are the source's, and s5 still holds the caller's
    // user data. Counted as a pair, the result hid s5 and the shader read a value nobody had passed.
    [Theory]
    [InlineData("SBcnt0I32B64")]
    [InlineData("SBcnt1I32B64")]
    [InlineData("SFF0I32B64")]
    [InlineData("SFF1I32B64")]
    [InlineData("SFlbitI32B64")]
    [InlineData("SFlbitI32I64")]
    public void TheRegisterAfterTheResultStaysUserData(string opcode)
    {
        var program = Program(
            Sop1(0, opcode, 4, Gen5Operand.Scalar(0)),
            Sop1(4, "SMovB32", 6, Gen5Operand.Scalar(5)),
            EndProgram(8));

        Assert.Equal(1u, program.Instructions[0].DestinationWidth);
        Assert.Equal([0u, 1u, 5u], BindingLayout.CollectUserDataRegisters(program, 0, 8));
    }

    [Theory]
    [InlineData("SMovB64")]
    [InlineData("SBrevB64")]
    public void ARealPairStillCoversBoth(string opcode)
    {
        var program = Program(
            Sop1(0, opcode, 4, Gen5Operand.Scalar(0)),
            Sop1(4, "SMovB32", 6, Gen5Operand.Scalar(5)),
            EndProgram(8));

        Assert.Equal([0u, 1u], BindingLayout.CollectUserDataRegisters(program, 0, 8));
    }
}
