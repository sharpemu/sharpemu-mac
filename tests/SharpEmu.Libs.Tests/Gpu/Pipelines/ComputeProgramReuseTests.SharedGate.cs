// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

public sealed partial class ComputeProgramReuseTests
{
    // Every full resolution, one in 64 dispatches of a kept program, asks whether the program is one of a few short kernels.
    // That needs its length only: a program that let go of its instructions is not decoded again for it.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AFullResolutionOfAKnownProgramLeavesItsInstructionsLetGo(bool ahead)
    {
        using var fatal = new FatalScope();
        var (cache, _) = CreateCache();
        var banks = Banks();
        Dispatch(0);
        var program = ShaderProgramCache.LastEntry!.Program;
        program.DecodeAgainWith(static () => throw new InvalidOperationException("The program was decoded again."));
        program.InstructionStore.ReleaseIfUnused();
        program.InstructionStore.ReleaseIfUnused();
        Assert.False(program.InstructionStore.IsHeld);
        for (var use = 1u; use <= 130; use++)
        {
            Dispatch(use);
        }

        Assert.Same(program, ShaderProgramCache.LastEntry!.Program);
        Assert.False(program.InstructionStore.IsHeld);

        void Dispatch(uint value)
        {
            banks.Shader.Compute.UserScalars.Set(0, value, UserScalarKind.Unknown);
            var resolved = ahead
                ? cache.ResolveComputeProgramAhead(banks, 0x8001, 1, 1, 1, indirect: false, out _)
                : cache.GetComputeProgram(banks, 0x8001, 1, 1, 1);
            Assert.True(resolved!.Available);
        }
    }
}
