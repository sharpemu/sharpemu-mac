// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Metal.Tests;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The compile TryCreateComputePipeline leaves running is handed out (IShaderPipelineHost.GetComputePipelineCompletion),
/// as upstream's host hands out its in-flight compute compile: a dispatch that may not be left out and a linked module's
/// bounded wait then wake when it finishes instead of polling every millisecond. The task never faults; the re-ask takes
/// the pipeline. SHARPEMU_METAL_COMPUTE_COMPILE_WAIT=0 hands out nothing. Device work is behind the exclusive device gate.
/// </summary>
public sealed class MetalComputeCompileWaitTests(ITestOutputHelper output)
{
    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    [Fact]
    public void AComputeCompileInFlightHandsOutItsCompletionAndTheReaskTakesThePipeline()
    {
        if (!RequireDevice()) return;
        // Declared before the rig, so it is disposed after it: a compiler thread may still reach this gate until the
        // rig's host has joined its threads, and waiting on a disposed gate throws on that thread and ends the process.
        using var gate = new ManualResetEventSlim(false);
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        IShaderPipelineHost pipelines = host;
        var description = Description(host, 0x5EED);
        Assert.Null(pipelines.GetComputePipelineCompletion(description.Program));

        host.PipelineCompiler.Gate = gate;
        Assert.False(host.TryCreateComputePipeline(description, out _));
        var completion = pipelines.GetComputePipelineCompletion(description.Program);
        Assert.NotNull(completion);
        Assert.False(completion!.IsCompleted);
        // Another program's compile is not this one's.
        Assert.Null(pipelines.GetComputePipelineCompletion(new ShaderProgram(description.Program.Id + 1, 0)));

        gate.Set();
        Assert.True(completion.Wait(TimeSpan.FromSeconds(60)), "The compute compile never finished.");
        Assert.False(completion.IsFaulted);
        Assert.True(host.TryCreateComputePipeline(description, out var handle));
        Assert.NotEqual(0L, (long)handle.Pipeline);
        Assert.Null(pipelines.GetComputePipelineCompletion(description.Program));
    }

    [Fact]
    public void WithTheSwitchOffNoCompletionIsHandedOut()
    {
        if (!RequireDevice()) return;
        using var gate = new ManualResetEventSlim(false);
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        IShaderPipelineHost pipelines = host;
        var description = Description(host, 0x5EEE);
        host.PipelineCompiler.Gate = gate;
        Assert.False(host.TryCreateComputePipeline(description, out _));
        var previous = MetalRenderHost.ComputeCompileWait;
        try
        {
            MetalRenderHost.ComputeCompileWait = false;
            Assert.Null(pipelines.GetComputePipelineCompletion(description.Program));
        }
        finally
        {
            MetalRenderHost.ComputeCompileWait = previous;
            gate.Set();
        }
    }

    // A dispatch resolved ahead of the worker starts its pipeline's compile (ShaderPipelineCache.StartComputePipeline,
    // TryStartComputePipeline): a second resolve of it starts nothing more, and the worker's request, whether the compile
    // is still running or done, takes that one compile.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AResolvedDispatchStartsItsCompileAndTheWorkersRequestTakesIt(bool finishedBeforeTheWorker)
    {
        if (!RequireDevice()) return;
        using var gate = new ManualResetEventSlim(false);
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        IShaderPipelineHost pipelines = host;
        var description = Description(host, finishedBeforeTheWorker ? 0x5EF1UL : 0x5EF0UL);
        host.StartsComputePipelinesAtResolve = true;
        Assert.True(pipelines.CompilesComputePipelinesAsynchronously);
        host.PipelineCompiler.Gate = gate;
        _ = host.TakeCompilerCounters();

        Assert.True(pipelines.TryStartComputePipeline(description));
        Assert.True(pipelines.TryStartComputePipeline(description));
        Assert.Equal(1, host.PipelinesCompiling);
        var completion = pipelines.GetComputePipelineCompletion(description.Program);
        Assert.NotNull(completion);
        if (!finishedBeforeTheWorker)
        {
            // The worker reaches the dispatch while it compiles: it finds that compile and starts none.
            Assert.False(host.TryCreateComputePipeline(description, out _));
            Assert.Equal(1, host.PipelinesCompiling);
        }

        gate.Set();
        Assert.True(completion!.Wait(TimeSpan.FromSeconds(60)), "The compute compile never finished.");
        Assert.True(host.TryCreateComputePipeline(description, out var handle));
        Assert.NotEqual(0L, (long)handle.Pipeline);
        var (started, finished, _, _) = host.TakeCompilerCounters();
        Assert.Equal((1L, 1L), (started, finished));
    }

    // SHARPEMU_METAL_V2_RESOLVE_COMPUTE_PIPELINES=0: the host no longer opts in, a resolve starts nothing, and the
    // worker's request starts the compile as before.
    [Fact]
    public void WithTheResolveStartOffTheWorkerStartsTheCompile()
    {
        if (!RequireDevice()) return;
        using var gate = new ManualResetEventSlim(false);
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        IShaderPipelineHost pipelines = host;
        var description = Description(host, 0x5EF2);
        host.StartsComputePipelinesAtResolve = false;
        host.PipelineCompiler.Gate = gate;
        _ = host.TakeCompilerCounters();

        Assert.False(pipelines.CompilesComputePipelinesAsynchronously);
        Assert.False(pipelines.TryStartComputePipeline(description));
        Assert.Equal(0, host.PipelinesCompiling);
        Assert.Null(pipelines.GetComputePipelineCompletion(description.Program));

        Assert.False(host.TryCreateComputePipeline(description, out _));
        Assert.Equal(1, host.PipelinesCompiling);
        gate.Set();
        Assert.True(pipelines.GetComputePipelineCompletion(description.Program)!.Wait(TimeSpan.FromSeconds(60)));
        Assert.True(host.TryCreateComputePipeline(description, out _));
        Assert.Equal(1L, host.TakeCompilerCounters().Started);
    }

    // The shader cache bound releases idle modules only with no compile in flight (TrimShaderCache), a check made on the
    // worker; a compile started where its dispatch is resolved (TryStartComputePipeline) can start just after it. Its build
    // pins its module (PinModule): the trim keeps the module while the build holds its function, and a later trim releases it.
    [Fact]
    public void AComputeCompileStartedAfterTheTrimsCheckKeepsItsModuleUntilItsBuildEnds()
    {
        if (!RequireDevice()) return;
        using var building = new ManualResetEventSlim(false);
        using var trimmed = new ManualResetEventSlim(false);
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        IShaderPipelineHost pipelines = host;
        var description = Description(host, 0x5EF3);
        host.StartsComputePipelinesAtResolve = true;
        // Its library is compiled and nothing compiles: the trim would release the module.
        host.AwaitProgramsBeforePreparation(description.Program, default);
        Assert.Equal(0, host.PipelinesCompiling);
        Assert.Equal(1, host.ShaderCacheCounters.ResidentModules);

        var releaseEverything = new MetalShaderCacheLimits(0, 1, 0, 1, 0);
        var anHourFromNow = System.Diagnostics.Stopwatch.GetTimestamp() + 3600 * System.Diagnostics.Stopwatch.Frequency;
        var releasedUnderTheBuild = false;
        host.WhileComputePipelineBuilds = () =>
        {
            building.Set();
            trimmed.Wait(TimeSpan.FromSeconds(60));
            // A trim that released the module took the function this build is about to hand the driver: stop here.
            releasedUnderTheBuild = host.ShaderCacheCounters.ResidentModules == 0;
            if (releasedUnderTheBuild)
            {
                throw new InvalidOperationException("The trim released the module of a build in flight.");
            }
        };
        host.AfterModuleTrimCheck = () =>
        {
            // The resolving thread starts the compile after the worker found none in flight, and its build has its module.
            Assert.True(pipelines.TryStartComputePipeline(description));
            Assert.True(building.Wait(TimeSpan.FromSeconds(60)), "The compute pipeline build never reached its module.");
        };

        int modules;
        try
        {
            (_, modules) = host.TrimShaderCache(host.CompletedSerial, anHourFromNow, releaseEverything);
        }
        finally
        {
            host.AfterModuleTrimCheck = null;
            trimmed.Set();
        }

        Assert.Equal(0, modules);
        Assert.True(pipelines.GetComputePipelineCompletion(description.Program)!.Wait(TimeSpan.FromSeconds(60)));
        Assert.False(releasedUnderTheBuild);
        Assert.True(host.TryCreateComputePipeline(description, out var handle));
        Assert.NotEqual(0L, (long)handle.Pipeline);
        Assert.Equal(0, host.ShaderCacheCounters.ModuleRebuilds);

        // Its build done, the module is released by the next trim.
        host.WhileComputePipelineBuilds = null;
        Assert.Equal(1, host.TrimShaderCache(host.CompletedSerial, anHourFromNow, releaseEverything).Modules);
        Assert.Equal(0, host.ShaderCacheCounters.ResidentModules);
    }

    internal static ComputePipelineDescription Description(MetalRenderHost host, ulong hash)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(Gen5ComputeFixtures.ExecStore);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var compiled, out var error), error);
        var shader = new MetalCompiledGuestShader(compiled, request);
        var program = new ShaderProgram(hash, host.CreateShaderModule(shader, ShaderStage.Compute, hash, hash));
        return new ComputePipelineDescription
        {
            Input = new ComputeInputInfo { ThreadsX = 32, ThreadsY = 1, ThreadsZ = 1 },
            Program = program,
            Stage = new ShaderProgramInfo { Stage = ShaderStageKind.Compute, Hash = hash },
        };
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Pipeline compiles run on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }
}
