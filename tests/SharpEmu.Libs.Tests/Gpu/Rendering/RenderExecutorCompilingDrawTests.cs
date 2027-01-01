// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using BindingLayout = SharpEmu.ShaderCompiler.Resources.BindingLayout;
using DescriptorBinding = SharpEmu.ShaderCompiler.Resources.DescriptorBinding;
using DescriptorBindingKind = SharpEmu.ShaderCompiler.Resources.DescriptorBindingKind;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// Which draws are left out while their pipeline compiles (RenderExecutor.MayLeaveOutWhileCompiling),
// which of those that wait the host is told of before their preparation opens, and the dispatch
// that suspends on its pipeline running again on the program it prepared.
[Collection(SchedulingStateCollection.Name)]
public sealed class RenderExecutorCompilingDrawTests : IDisposable
{
    private readonly RecordingRenderHost _host = new() { LeavesOutDrawsWhileCompiling = true };
    private readonly FakePipelineProvider _pipelines = new() { PendingGraphicsCompiles = 1 };
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();

    public RenderExecutorCompilingDrawTests()
    {
        _executor = new RenderExecutor(_host, _pipelines);
    }

    public void Dispose() => _fatal.Dispose();

    private bool Drawn => _host.Calls.Any(call => call.StartsWith("draw ", StringComparison.Ordinal));

    private bool AskedWithoutWaiting => _pipelines.Calls.Contains("try_create_graphics_pipeline");

    [Fact]
    public void ADrawIntoRebuiltTargetsIsLeftOutWhileItsPipelineCompiles()
    {
        _executor.DrawAuto(1, Banks(), Auto(3));

        Assert.True(AskedWithoutWaiting);
        Assert.False(Drawn);
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("begin_rendering", StringComparison.Ordinal));
        // Nothing of it stays bound for the next draw.
        Assert.Equal("reset_bindings", _host.Calls[^1]);

        _executor.DrawAuto(2, Banks(), Auto(3));
        Assert.True(Drawn);
    }

    [Fact]
    public void AHostThatLeavesNothingOutWaits()
    {
        _host.LeavesOutDrawsWhileCompiling = false;
        _executor.DrawAuto(1, Banks(), Auto(3));

        Assert.False(AskedWithoutWaiting);
        Assert.True(Drawn);
    }

    [Fact]
    public void TargetsTheHostDoesNotKnowAreRebuiltEveryFrameWait()
    {
        _host.TargetsRebuiltEveryFrame = false;
        _executor.DrawAuto(1, Banks(), Auto(3));

        Assert.Contains("may_leave_out", _host.Calls);
        Assert.False(AskedWithoutWaiting);
        Assert.True(Drawn);
    }

    [Fact]
    public void APredicatedDrawOrOneInsideAnOcclusionQueryWaits()
    {
        _executor.DrawAuto(1, Banks(), Auto(3) with { MustExecute = true });

        Assert.False(AskedWithoutWaiting);
        Assert.True(Drawn);
    }

    [Fact]
    public void ADrawWhoseTargetCarriesAClearWaits()
    {
        _host.ColorMetadataClears[ColorBase] = default;
        _executor.DrawAuto(1, Banks(), Auto(3));

        Assert.False(AskedWithoutWaiting);
        Assert.True(Drawn);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADrawThatWritesDepthWaits(bool writes)
    {
        var banks = Banks(withDepth: true);
        // Test on, LESS; the write bit is what differs.
        banks.Context.DepthTarget = banks.Context.DepthTarget with { DepthControl = (1u << 1) | (1u << 4) | (writes ? 1u << 2 : 0) };
        _executor.DrawAuto(1, banks, Auto(3));

        Assert.Equal(!writes, AskedWithoutWaiting);
        Assert.Equal(writes, Drawn);
    }

    private int AwaitedPrograms => _host.Calls.IndexOf("await_programs");

    [Fact]
    public void ADrawKnownToWaitBeforeItAcquiresAnythingAwaitsItsProgramsBeforeItsPreparation()
    {
        var banks = Banks(withDepth: true);
        banks.Context.DepthTarget = banks.Context.DepthTarget with { DepthControl = (1u << 1) | (1u << 2) | (1u << 4) };
        _executor.DrawAuto(1, banks, Auto(3));

        Assert.True(Drawn);
        Assert.InRange(AwaitedPrograms, 0, _host.Calls.IndexOf("preparation_begin") - 1);
    }

    [Fact]
    public void ADrawThatMayBeLeftOutAwaitsNoProgramsUpFront()
    {
        // Left out, and (the host's say, a clear it consumes) waiting only once it acquired its
        // targets: neither is held up before its preparation, which would draw what is left out.
        _executor.DrawAuto(1, Banks(), Auto(3));
        _host.TargetsRebuiltEveryFrame = false;
        _executor.DrawAuto(2, Banks(), Auto(3));
        _host.TargetsRebuiltEveryFrame = true;
        _host.ColorMetadataClears[ColorBase] = default;
        _executor.DrawAuto(3, Banks(), Auto(3));

        Assert.Equal(-1, AwaitedPrograms);
    }

    // A host that leaves out depth writes too answers for the depth target with the colour targets:
    // the draw is left out when it says the targets are rebuilt every frame, and waits when not.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADrawThatWritesDepthIsLeftOutWhenTheHostLeavesOutDepthWrites(bool rebuilt)
    {
        _host.LeavesOutDepthWritesWhileCompiling = true;
        _host.TargetsRebuiltEveryFrame = rebuilt;
        var banks = Banks(withDepth: true);
        banks.Context.DepthTarget = banks.Context.DepthTarget with { DepthControl = (1u << 1) | (1u << 4) | (1u << 2) };
        _executor.DrawAuto(1, banks, Auto(3));

        Assert.Contains("may_leave_out", _host.Calls);
        Assert.Equal(rebuilt, AskedWithoutWaiting);
        Assert.Equal(!rebuilt, Drawn);
    }

    // A depth write without a colour target (a shadow map, a prepass) is a question of its own, answered before the draw
    // acquires anything, so its programs are awaited up front like any other draw's that waits.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADepthWriteWithoutAColourTargetIsAskedAboutApart(bool allowed)
    {
        _host.LeavesOutDepthWritesWhileCompiling = true;
        _host.LeavesOutDepthOnly = allowed;
        var banks = Banks(withDepth: true);
        banks.Context.RenderTargetMask = 0;
        banks.Context.ColorTargets[0] = default;
        banks.Context.DepthTarget = banks.Context.DepthTarget with { DepthControl = (1u << 1) | (1u << 4) | (1u << 2) };
        _executor.DrawAuto(1, banks, Auto(3));

        Assert.Equal(allowed, AskedWithoutWaiting);
        Assert.Equal(!allowed, Drawn);
        Assert.Equal(!allowed, AwaitedPrograms >= 0);
    }

    // The host is told whether the draw tests and writes depth, through which viewport, and whether it only blends.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheHostIsToldWhatTheDrawDoesToItsTargets(bool blends)
    {
        _host.LeavesOutDepthWritesWhileCompiling = true;
        var banks = Banks(withDepth: true);
        banks.Context.DepthTarget = banks.Context.DepthTarget with { DepthControl = (1u << 1) | (1u << 4) | (blends ? 0 : 1u << 2) };
        banks.Context.BlendControls[0] = BlendRegisters.Decode(blends ? (1u << 30) | 1u : 1u);
        _executor.DrawAuto(1, banks, Auto(3));

        Assert.NotNull(_host.AskedAboutDraw);
        var (draw, blended) = _host.AskedAboutDraw.Value;
        Assert.Equal(blends, blended);
        Assert.Equal((true, !blends, GpuCompareOp.Less), (draw.DepthTestEnabled, draw.DepthWriteEnabled, draw.DepthCompare));
        Assert.Equal((64f, 64f), (draw.ViewportWidth, Math.Abs(draw.ViewportHeight)));
    }

    [Fact]
    public void ADrawWhoseProgramWritesMemoryWaits()
    {
        var pixel = Program(ShaderStageKind.Pixel, buffers: [new BufferResourceInfo(true, true, false, false, false, 16, 0)]);
        _pipelines.Graphics = Programs(pixelStage: Stage(pixel, buffers: [BufferDescriptor(VertexBase, 16, 1)]));
        _executor.DrawAuto(1, Banks(), Auto(3));

        Assert.False(AskedWithoutWaiting);
        Assert.True(Drawn);
    }

    public static TheoryData<string, ShaderProgramInfo, bool> Programs_() => new()
    {
        { "read-only buffer and texture", Program(ShaderStageKind.Pixel,
            buffers: [new BufferResourceInfo(true, false, false, false, false, 16, 0)],
            images: [new ImageResourceInfo(ImageResourceClass.Sampled, false)]), false },
        { "written buffer", Program(ShaderStageKind.Pixel, buffers: [new BufferResourceInfo(false, true, false, false, false, 16, 0)]), true },
        { "atomic buffer", Program(ShaderStageKind.Pixel, buffers: [new BufferResourceInfo(true, false, true, false, false, 16, 0)]), true },
        { "storage image", Program(ShaderStageKind.Pixel, images: [new ImageResourceInfo(ImageResourceClass.Storage, false)]), true },
        { "written image", Program(ShaderStageKind.Pixel, images: [new ImageResourceInfo(ImageResourceClass.Sampled, true)]), true },
        { "device-address stores", Program(ShaderStageKind.Vertex, usesDeviceAddresses: true, writesDeviceAddresses: true), true },
        { "device-address loads", Program(ShaderStageKind.Vertex, usesDeviceAddresses: true), false },
        { "global data share", WithBindings(Program(ShaderStageKind.Pixel), new BindingLayout
            {
                Descriptors = [new DescriptorBinding(DescriptorBindingKind.GlobalDataShare, [])],
            }), true },
        { "mip statistics", WithBindings(Program(ShaderStageKind.Pixel), new BindingLayout { MipStatisticsCount = 1 }), true },
    };

    [Theory]
    [MemberData(nameof(Programs_))]
    public void WritesOutsideTargets_ReadsTheProgramConservatively(string what, ShaderProgramInfo program, bool writes)
    {
        _ = what;
        Assert.Equal(writes, RenderExecutor.WritesOutsideTargets(Stage(program)));
    }

    // Mip statistics alone do not count when the host leaves those draws out too; any other write still does.
    [Fact]
    public void WritesOutsideTargets_LeavesMipStatisticsOutOnlyWhenAllowed()
    {
        var statistics = Stage(WithBindings(Program(ShaderStageKind.Pixel), new BindingLayout { MipStatisticsCount = 1 }));
        Assert.Equal("mip-statistics", RenderExecutor.WriteOutsideTargets(statistics));
        Assert.Null(RenderExecutor.WriteOutsideTargets(statistics, mipStatisticsAllowed: true));

        var both = Stage(WithBindings(
            Program(ShaderStageKind.Pixel, buffers: [new BufferResourceInfo(false, true, false, false, false, 16, 0)]),
            new BindingLayout { MipStatisticsCount = 1 }));
        Assert.Equal("written-buffer", RenderExecutor.WriteOutsideTargets(both, mipStatisticsAllowed: true));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADrawThatWritesMipStatisticsIsLeftOutOnlyWhenTheHostLeavesThoseOut(bool allowed)
    {
        _host.LeavesOutMipStatisticsWhileCompiling = allowed;
        var pixel = WithBindings(Program(ShaderStageKind.Pixel), new BindingLayout { MipStatisticsCount = 1 });
        _pipelines.Graphics = Programs(pixelStage: Stage(pixel));
        _executor.DrawAuto(1, Banks(), Auto(3));

        Assert.Equal(allowed, AskedWithoutWaiting);
        Assert.Equal(!allowed, Drawn);
    }

    private static ShaderProgramInfo WithBindings(ShaderProgramInfo program, BindingLayout bindings) => new()
    {
        Stage = program.Stage,
        Hash = program.Hash,
        Buffers = program.Buffers,
        Images = program.Images,
        Bindings = bindings,
    };

    [Fact]
    public void ASuspendedDispatchRunsAgainOnTheProgramItPrepared()
    {
        var completion = new TaskCompletionSource();
        _host.SupportsPipelineSuspend = true;
        _pipelines.ReuseRetries = true;
        _pipelines.PendingComputeCompletion = completion.Task;

        _executor.Dispatch(5, Banks(), 4, 1, 1, 0x41);
        Assert.Contains("pipeline_not_ready", _host.Calls);
        // Still compiling at the retry: the program is not prepared again.
        _executor.Dispatch(5, Banks(), 4, 1, 1, 0x41);
        completion.SetResult();
        _executor.Dispatch(5, Banks(), 4, 1, 1, 0x41);

        Assert.Contains("dispatch 4 1 1", _host.Calls);
        Assert.Single(_pipelines.Calls, call => call.StartsWith("get_compute_program", StringComparison.Ordinal));
        Assert.Equal(3, _pipelines.ComputeRetries.Count);
        Assert.Same(_pipelines.ComputeRetries[0], _pipelines.ComputeRetries[2]);
        Assert.Equal(2, _executor.ComputeRetriesReused);
    }

    // It would run again without the constants the host still has to check with it, so it waits for its pipeline instead.
    [Fact]
    public void ADispatchWithConstantsToCheckIsNotSuspended()
    {
        _host.SupportsPipelineSuspend = true;
        _host.ReadsConstantsAhead = true;
        _pipelines.ReuseRetries = true;
        _pipelines.PendingComputeCompletion = Task.CompletedTask;

        _executor.Dispatch(5, Banks(), 4, 1, 1, 0x41);

        Assert.DoesNotContain("pipeline_not_ready", _host.Calls);
        Assert.Contains("dispatch 4 1 1", _host.Calls);
    }

    // A dispatch that may not suspend asks again and again, every millisecond when the host hands out no completion. That
    // is one wait: a scope for each ask would date the end of something finished each time, and the guest's stall watchdog
    // would never take a hung compile for one (GuestGpuProgressState.CompileLimit).
    [Fact]
    public void ADispatchThatPollsForItsPipelineIsOneCompileWait()
    {
        var compiles = new List<long>();
        _host.SupportsPipelineSuspend = false;
        _pipelines.PendingComputeCompletion = Task.CompletedTask;
        _pipelines.ComputePipelineAsked = ask =>
        {
            if (ask > 1) compiles.Add(SharpEmu.HLE.GuestGpuProgress.Shared.Sample().Compiles);
        };

        _executor.Dispatch(5, Banks(), 4, 1, 1, 0x41);

        Assert.Contains("dispatch 4 1 1", _host.Calls);
        Assert.NotEmpty(compiles);
        Assert.All(compiles, static running => Assert.True(running > 0, "the wait was over while it still asked"));
    }

    [Fact]
    public void AnotherSubmissionDoesNotTakeASuspendedDispatchsProgram()
    {
        _host.SupportsPipelineSuspend = true;
        _pipelines.ReuseRetries = true;
        _pipelines.PendingComputeCompletion = new TaskCompletionSource().Task;

        _executor.Dispatch(5, Banks(), 4, 1, 1, 0x41);
        _executor.Dispatch(6, Banks(), 4, 1, 1, 0x41);

        Assert.Equal(2, _pipelines.Calls.Count(call => call.StartsWith("get_compute_program", StringComparison.Ordinal)));
        Assert.NotSame(_pipelines.ComputeRetries[0], _pipelines.ComputeRetries[1]);
        Assert.Equal(0, _executor.ComputeRetriesReused);
    }
}
