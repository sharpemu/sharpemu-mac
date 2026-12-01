// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Pipelines;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A module's library compile is the module's whoever runs it: a speculative compute pipeline build (a compile started where
/// its dispatch is resolved, TryStartComputePipeline) that runs the queued library job inline fails it for real, as a pool
/// thread would, instead of storing an abandoned failure that the dispatch's own request then takes for a speculative one and
/// compiles again, for ever, without reporting it. Device work is behind the exclusive device gate.
/// </summary>
public sealed class MetalLibraryCompileFatalTests(ITestOutputHelper output)
{
    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    private static readonly FieldInfo FatalHook =
        typeof(SharpEmu.Libs.Gpu.Scheduling.GpuFatal).GetField("OnFatal", BindingFlags.Static | BindingFlags.NonPublic)!;

    private sealed class TestFatalException(string message) : Exception(message);

    [Fact]
    public void ALibraryCompileThatFailsInsideASpeculativeBuildIsReportedNotAbandoned()
    {
        if (!RequireDevice()) return;
        var fatals = new List<string>();
        var savedFatal = FatalHook.GetValue(null);
        // A fatal ends the process in the emulator; here it is recorded and thrown.
        FatalHook.SetValue(null, (Action<string>)(message =>
        {
            lock (fatals)
            {
                fatals.Add(message);
            }

            throw new TestFatalException(message);
        }));
        try
        {
            using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
            var host = rig.Host;
            IShaderPipelineHost pipelines = host;
            // A deferred library job is run only by whoever needs the module, so the speculative build is the one that runs it.
            host.DeferLibraryCompiles = true;
            host.BeforeLibraryCompile = () => throw host.Fatal("The library compile failed.");
            var description = MetalComputeCompileWaitTests.Description(host, 0x5EF4);
            host.StartsComputePipelinesAtResolve = true;

            Assert.True(pipelines.TryStartComputePipeline(description));
            Assert.True(pipelines.GetComputePipelineCompletion(description.Program)!.Wait(TimeSpan.FromSeconds(60)));

            // The dispatch's own request reports the library's failure instead of compiling again.
            var thrown = Assert.Throws<TestFatalException>(() => host.TryCreateComputePipeline(description, out _));
            Assert.Equal("The library compile failed.", thrown.Message);
            Assert.Equal(["The library compile failed."], fatals);
        }
        finally
        {
            FatalHook.SetValue(null, savedFatal);
        }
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
