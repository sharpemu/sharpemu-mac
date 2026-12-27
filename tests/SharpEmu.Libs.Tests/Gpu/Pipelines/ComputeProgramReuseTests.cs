// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

[Collection(SchedulingStateCollection.Name)]
public sealed partial class ComputeProgramReuseTests
{
    private const ulong CodeAddress = PipelineTestGuest.MemoryBase + 0x1000;
    private const ulong HeaderAddress = PipelineTestGuest.MemoryBase + 0x8000;

    [Fact]
    public void RepeatedRegisterWritesWithTheSameValuesKeepTheProgram()
    {
        using var fatal = new FatalScope();
        var (cache, guest) = CreateCache();
        var banks = Banks();
        var first = cache.GetComputeProgram(banks, 0x8001, 1, 1, 1);
        banks.MarkWritten(RegisterStamps.AllBits);
        var second = cache.GetComputeProgram(banks, 0x8001, 1, 1, 1);

        Assert.True(first.Available);
        Assert.Equal(first.Program, second.Program);
        Assert.Single(guest.Host.Modules);
    }

    [Fact]
    public void ChangedUserDataResolvesTheResourcesAgainOnTheSameProgram()
    {
        using var fatal = new FatalScope();
        var (cache, guest) = CreateCache();
        var banks = Banks();
        var first = cache.GetComputeProgram(banks, 0x8001, 1, 1, 1);
        banks.Shader.Compute.UserScalars.Set(0, 0x1234, UserScalarKind.Unknown);
        var second = cache.GetComputeProgram(banks, 0x8001, 1, 1, 1);

        Assert.True(second.Available);
        Assert.NotSame(first, second);
        Assert.Equal(0x1234u, second.Input.Stage.Resources.UserData[0]);
        Assert.Single(guest.Host.Modules);
    }

    [Fact]
    public void ChangedDispatchShapeIsNotKept()
    {
        using var fatal = new FatalScope();
        var (cache, _) = CreateCache();
        var banks = Banks();
        var first = cache.GetComputeProgram(banks, 0x8001, 1, 1, 1);
        banks.Shader.Compute.ThreadsX = 64;
        var second = cache.GetComputeProgram(banks, 0x8001, 1, 1, 1);

        Assert.NotSame(first, second);
        Assert.Equal(64u, second.Input.ThreadsX);
    }

    public static TheoryData<string> ComputeRegisters =>
        [.. typeof(ComputeStageRegisters).GetFields(BindingFlags.Instance | BindingFlags.Public).Select(static register => register.Name)];

    // A kept dispatch answers for one whose registers are the same, so a register added to the stage has to be compared as
    // well, or be named here with why the resolution does not depend on it.
    [Theory]
    [MemberData(nameof(ComputeRegisters))]
    public void EveryComputeRegisterIsInTheKeptShape(string name)
    {
        // The user scalars are compared beside the shape; the ring's size is read for raw programs only, which are not kept.
        var beside = name is nameof(ComputeStageRegisters.UserScalars) or nameof(ComputeStageRegisters.ScratchRingSize);
        var kept = Banks().Shader.Compute;
        var current = kept.Copy();
        Assert.True(ShaderPipelineCache.SameComputeShape(kept, current));
        var register = typeof(ComputeStageRegisters).GetField(name)!;
        switch (register.GetValue(current))
        {
            case bool value: register.SetValue(current, !value); break;
            case byte value: register.SetValue(current, (byte)(value ^ 1)); break;
            case ushort value: register.SetValue(current, (ushort)(value ^ 1)); break;
            case uint value: register.SetValue(current, value ^ 1); break;
            case ulong value: register.SetValue(current, value ^ 0x100); break;
            case UserScalarRegisters value: value.Set(0, 0x1234, UserScalarKind.Unknown); break;
            default: Assert.Fail($"{register.FieldType} is not known to this test."); break;
        }

        Assert.Equal(beside, ShaderPipelineCache.SameComputeShape(kept, current));
    }

    [Fact]
    public void AKeptDescriptorLayoutUsesTheCurrentDispatchAndGuestWords()
    {
        using var fatal = new FatalScope();
        var guest = new PipelineTestGuest();
        guest.Host.ResidentReads = true;
        guest.Host.ComputeImageDescriptorLimits = ImageBindingTestProgram.Limits;
        guest.RegisterProgram(CodeAddress, HeaderAddress, ImageBindingTestProgram.Code());
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = Banks();
        const ulong table = PipelineTestGuest.MemoryBase + 0x40000;
        ImageBindingTestProgram.WriteDescriptors(guest, table, ImageBindingTestProgram.Partitions[0]);
        var user = banks.Shader.Compute.UserScalars;
        user.Set(0, unchecked((uint)table), UserScalarKind.Unknown);
        user.Set(1, (uint)(table >> 32), UserScalarKind.Unknown);

        var first = cache.GetComputeProgram(banks, 0x8021, 17, 1, 1);
        var resized = cache.GetComputeProgram(banks, 0x8021, 19, 1, 1);
        Assert.Equal(17u, first.Input.Stage.ThreadLimits!.Value.X);
        Assert.Equal(19u, resized.Input.Stage.ThreadLimits!.Value.X);
        Assert.Equal(first.Program, resized.Program);

        guest.WriteWords(table, 0x83);
        var rebound = cache.GetComputeProgram(banks, 0x8021, 19, 1, 1);
        Assert.Equal(0x83u, rebound.Input.Stage.Resources.Images[0][0]);
        Assert.Equal(0x20u, resized.Input.Stage.Resources.Images[0][0]);

        ImageBindingTestProgram.WriteDescriptors(guest, table + 0x1000, ImageBindingTestProgram.Partitions[0]);
        user.Set(0, unchecked((uint)(table + 0x1000)), UserScalarKind.Unknown);
        var moved = cache.GetComputeProgram(banks, 0x8021, 19, 1, 1);
        Assert.Equal(0x20u, moved.Input.Stage.Resources.Images[0][0]);
        Assert.Equal(0x83u, rebound.Input.Stage.Resources.Images[0][0]);
    }

    // A kept program hands its entry in at every dispatch: once planned again for what it learned, it goes on with that plan.
    [Theory]
    [InlineData(true, 1)]
    [InlineData(false, 6)]
    public void AKeptProgramIsPlannedAgainOnceForWhatItLearned(bool keeps, int replans)
    {
        using var fatal = new FatalScope();
        var saved = ShaderProgramCache.KeepsReplannedPrograms;
        try
        {
            ShaderProgramCache.KeepsReplannedPrograms = keeps;
            var guest = new PipelineTestGuest();
            guest.Host.DataWritePending = static _ => false;
            // s_nop, s_endpgm: a program of its own, since what a hash learned is kept for the process.
            guest.RegisterProgram(CodeAddress, HeaderAddress, [keeps ? 0xBF800011u : 0xBF800012u, 0xBF810000u]);
            var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
            var banks = Banks();
            Assert.True(Dispatch(0));
            Assert.True(Dispatch(1));
            var before = DeviceDataLoads.Replans;
            Assert.True(DeviceDataLoads.Learn(guest.Host.Modules[0].Hash, [0]));
            for (var use = 2u; use < 8; use++)
            {
                Assert.True(Dispatch(use));
            }

            Assert.Equal(replans, DeviceDataLoads.Replans - before);

            // What it learns later is planned in once more.
            Assert.True(DeviceDataLoads.Learn(guest.Host.Modules[0].Hash, [1]));
            Assert.True(Dispatch(8));
            Assert.Equal(replans + 1, DeviceDataLoads.Replans - before);

            bool Dispatch(uint value)
            {
                banks.Shader.Compute.UserScalars.Set(0, value, UserScalarKind.Unknown);
                return cache.GetComputeProgram(banks, 0x8001, 1, 1, 1).Available;
            }
        }
        finally
        {
            ShaderProgramCache.KeepsReplannedPrograms = saved;
        }
    }

    private static (ShaderPipelineCache Cache, PipelineTestGuest Guest) CreateCache()
    {
        var guest = new PipelineTestGuest();
        guest.RegisterProgram(CodeAddress, HeaderAddress, PipelineTestGuest.EndProgram);
        return (new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry), guest);
    }

    private static RegisterBanks Banks()
    {
        var banks = new RegisterBanks(static message => new InvalidOperationException(message));
        var compute = banks.Shader.Compute;
        compute.Address = CodeAddress;
        compute.ThreadsX = 1;
        compute.ThreadsY = 1;
        compute.ThreadsZ = 1;
        compute.UserScalarCount = 8;
        return banks;
    }
}
