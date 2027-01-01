// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

/// <summary>
/// Marked dispatches that append to counters of the global data share (SHARPEMU_DISPATCH_OVERLAP_APPENDS): beside each other as
/// long as appending is all they do there, whatever else they write is apart, and no other rule orders them.
/// </summary>
[Collection(SchedulingStateCollection.Name)]
public sealed class DispatchChainAppendTests : IDisposable
{
    private const ulong Particles = RecordingRenderHost.MemoryBase + 0x70_0000;
    private const ulong Emitters = RecordingRenderHost.MemoryBase + 0x71_0000;

    private readonly RecordingRenderHost _host = new() { DeferBarriers = true };
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();
    private readonly int _saved = LiveSwitches.OverlapAppends.Value;
    private ulong _submit;

    public DispatchChainAppendTests()
    {
        _executor = new RenderExecutor(_host, _pipelines);
        LiveSwitches.OverlapAppends.SetNow(1);
        _ = DispatchChainTally.TakeOverlapReport();
    }

    public void Dispose()
    {
        LiveSwitches.OverlapAppends.SetNow(_saved);
        _fatal.Dispose();
    }

    private static BufferResourceInfo Written => new(false, true, false, false, false, 4);

    private static BufferResourceInfo Read => new(true, false, false, false, false, 4);

    // A dispatch of a program with these operations on the global data share, writing the particles they all fill.
    private void Dispatch(ulong hash, string[] operations, bool readsParticles = false, bool spillsLocal = false)
    {
        var plan = Extract(Program([.. operations.Select(static (opcode, index) => new Gen5ShaderInstruction(
            (uint)index * 8, Gen5ShaderEncoding.Ds, opcode, [0u, 0u], [Gen5Operand.Vector(0)], [Gen5Operand.Vector(1)],
            new Gen5DataShareControl(0, 0, Gds: true))), EndProgram((uint)operations.Length * 8)]));
        List<DescriptorBinding> bindings = [];
        if (operations.Length != 0) bindings.Add(new DescriptorBinding(DescriptorBindingKind.GlobalDataShare, []));
        if (spillsLocal) bindings.Add(new DescriptorBinding(DescriptorBindingKind.LocalDataShareSpill, []));
        var program = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute, Hash = hash, Plan = plan,
            Buffers = readsParticles ? [Written, Read] : [Written],
            Bindings = new BindingLayout { Descriptors = bindings },
        };
        uint[] emitter = BufferDescriptor(Emitters + (_submit * 0x100), 4, 64);
        uint[] particles = BufferDescriptor(Particles, 16, 256);
        _pipelines.Compute = ComputeProgram(new ShaderStageResources(program, new ResourceSnapshot
        {
            Buffers = readsParticles ? [emitter, particles] : [particles],
        }));
        _executor.Dispatch(++_submit, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ProgramsThatAppendToOneArrayRunBesideEachOther(bool enabled)
    {
        LiveSwitches.OverlapAppends.SetNow(enabled ? 1 : 0);
        Dispatch(0xA, ["DsAppend"]);
        Dispatch(0xB, ["DsAppend"]);
        Dispatch(0xB, ["DsAppend", "DsAppend"]);
        Dispatch(0xA, ["DsAppend"]);

        // Off, each of them is unknown by itself, the first as well.
        Assert.Equal([enabled, enabled, enabled, enabled], _host.DispatchOverlaps);
        var report = DispatchChainTally.TakeOverlapReport();
        Assert.Contains(enabled ? "shared_data:0," : "shared_data:4,", report);
        // The third repeats the program of the second, but not of the whole group.
        Assert.EndsWith(enabled ? "appends_apart=3" : "appends_apart=0", report);
    }

    // Who takes from a counter, reads it or orders itself by it needs the appends before it done.
    [Theory]
    [InlineData("DsConsume")]
    [InlineData("DsReadB32")]
    [InlineData("DsWriteB32")]
    [InlineData("DsAddU32")]
    [InlineData("DsOrderedCount")]
    public void AnyOtherUseOfTheCountersIsOrderedOnEitherSide(string other)
    {
        Dispatch(0xA, ["DsAppend"]);
        Dispatch(0xB, ["DsAppend", other]);
        Dispatch(0xA, ["DsAppend"]);
        Assert.Equal([true, false, false], _host.DispatchOverlaps);
    }

    [Fact]
    public void AReaderOfWhatWasAppendedAndAProgramWithSpilledLdsAreOrdered()
    {
        Dispatch(0xA, ["DsAppend"]);
        Dispatch(0xB, ["DsAppend"], readsParticles: true);
        Dispatch(0xA, ["DsAppend"], spillsLocal: true);
        Dispatch(0xB, ["DsAppend"]);
        Assert.Equal([true, false, false, false], _host.DispatchOverlaps);
    }

    // A dispatch that uses no counter meets none.
    [Fact]
    public void ADispatchWithoutCountersRunsBesideAnAppend()
    {
        Dispatch(0xA, ["DsAppend"]);
        Dispatch(0xB, []);
        Dispatch(0xA, ["DsAppend"]);
        Assert.Equal([true, true, true], _host.DispatchOverlaps);
    }
}
