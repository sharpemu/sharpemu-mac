// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Ir;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests;

// Gen5LaunchMaskAnalysis.ExecStaysWithinLaunch: a program it answers true for keeps EXEC inside the lanes active at launch.
public sealed class Gen5LaunchMaskAnalysisTests
{
    private static Gen5ShaderInstruction Sop1(uint pc, string opcode, uint destination, uint source) =>
        new(pc, Gen5ShaderEncoding.Sop1, opcode, [0], [Gen5Operand.Scalar(destination)], [Gen5Operand.Scalar(source)], null);

    private static Gen5ShaderProgram Program(params Gen5ShaderInstruction[] instructions) =>
        new(0, [.. instructions, new(0xFFF0, Gen5ShaderEncoding.Sopp, "SEndpgm", [0], [], [], null)]);

    [Fact]
    public void AnOrdinaryScalarMoveKeepsExecWithinTheLaunch() =>
        Assert.True(Gen5LaunchMaskAnalysis.ExecStaysWithinLaunch(Program(Sop1(0, "SMovB32", 0, 1))));

    // S_MOVRELD_* and S_MOVRELSD_2_B32 write a register picked at run time (M0 + the listed base), which may be EXEC; the
    // analysis only clears the listed destination, so it must give up on them. It rejected only S_MOVRELD_*, so a program
    // whose S_MOVRELSD_2_B32 lists s0 as its base was answered "stays within the launch". S_MOVRELS_* (relative source)
    // are given up on as well, as Gen5ExecFullAnalysis does: every SMovrel* opcode.
    [Theory]
    [InlineData("SMovrelsd2B32")]
    [InlineData("SMovreldB32")]
    [InlineData("SMovreldB64")]
    [InlineData("SMovrelsB32")]
    [InlineData("SMovrelsB64")]
    public void ARelativeMoveMayWidenExec(string opcode) =>
        Assert.False(Gen5LaunchMaskAnalysis.ExecStaysWithinLaunch(Program(Sop1(0, opcode, 0, 1))));
}
