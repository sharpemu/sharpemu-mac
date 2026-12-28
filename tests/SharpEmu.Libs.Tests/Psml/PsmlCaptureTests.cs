// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Psml;
using SharpEmu.Libs.VideoOut.Upscaling;
using Xunit;

namespace SharpEmu.Libs.Tests.Psml;

[CollectionDefinition("PSML capture", DisableParallelization = true)]
public sealed class PsmlCaptureCollection;

[Collection("PSML capture")]
public sealed class PsmlCaptureTests : IDisposable
{
    private const string CaptureVariable = "SHARPEMU_PSSR_CAPTURE";
    private const ulong MemoryBase = 0x1000;
    private readonly bool _previousPro = ConsoleHardware.IsPro;
    private readonly string? _previousCapture = Environment.GetEnvironmentVariable(CaptureVariable);
    private readonly string? _previousQuality = Environment.GetEnvironmentVariable(SuperResolutionSettings.QualityVariable);
    private readonly string? _previousUpscaler = Environment.GetEnvironmentVariable(SuperResolutionSettings.UpscalerVariable);
    private readonly CpuContext _cpu = new(new FakeCpuMemory(MemoryBase, 0x1000), Generation.Gen5);

    public PsmlCaptureTests()
    {
        ConsoleHardware.Configure(pro: true);
        Environment.SetEnvironmentVariable(CaptureVariable, "1");
    }

    public void Dispose()
    {
        ConsoleHardware.Configure(_previousPro);
        Environment.SetEnvironmentVariable(CaptureVariable, _previousCapture);
        Environment.SetEnvironmentVariable(SuperResolutionSettings.QualityVariable, _previousQuality);
        Environment.SetEnvironmentVariable(SuperResolutionSettings.UpscalerVariable, _previousUpscaler);
        SuperResolutionSettings.SetForTests(null, null);
    }

    [Fact]
    public void GuestCaptureTracksItsContextUntilTheLastReadbackCompletes()
    {
        var (handle, id) = CreateContext();
        var (otherHandle, otherId) = CreateContext();
        try
        {
            Assert.Equal(unchecked((int)0x8A810005), Request(0, 1));
            Assert.Equal((int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT, Request(handle, 0));
            Assert.Equal(0, Request(handle, 2));
            Assert.Equal(1, InProgress(handle));
            Assert.Equal(0, InProgress(otherHandle));
            Assert.Equal((int)OrbisGen2Result.ORBIS_GEN2_ERROR_BUSY, Request(otherHandle, 1));
            Assert.Null(PsmlExports.BeginCaptureFrame(otherId));

            var first = PsmlExports.BeginCaptureFrame(id);
            var second = PsmlExports.BeginCaptureFrame(id);
            Assert.NotNull(first);
            Assert.NotNull(second);
            Assert.Null(PsmlExports.BeginCaptureFrame(id));
            first.Value.Complete();
            Assert.Equal(1, InProgress(handle));
            second.Value.Complete();
            Assert.Equal(0, InProgress(handle));

            Assert.Equal(0, Request(handle, 2));
            var pending = PsmlExports.BeginCaptureFrame(id);
            Assert.NotNull(pending);
            Release(handle);
            Assert.Null(PsmlExports.BeginCaptureFrame(id));
            Assert.Equal(0, InProgress(handle));
            Assert.Equal((int)OrbisGen2Result.ORBIS_GEN2_ERROR_BUSY, Request(otherHandle, 1));
            pending.Value.Complete();
            Assert.Equal(0, Request(otherHandle, 1));
        }
        finally
        {
            Release(handle);
            Release(otherHandle);
        }
    }

    [Fact]
    public void AFileThatAppearsCapturesTheNextFourDispatchesOnce()
    {
        var trigger = Path.Combine(Path.GetTempPath(), $"sharpemu-pssr-{Guid.NewGuid():N}");
        Environment.SetEnvironmentVariable(CaptureVariable, trigger);
        var (handle, id) = CreateContext();
        try
        {
            Assert.Null(PsmlExports.BeginCaptureFrame(id));
            File.WriteAllText(trigger, "");
            for (var frame = 0; frame < 4; frame++)
            {
                var captured = PsmlExports.BeginCaptureFrame(id);
                Assert.NotNull(captured);
                captured.Value.Complete();
            }

            Assert.False(File.Exists(trigger));
            Assert.Null(PsmlExports.BeginCaptureFrame(id));
        }
        finally
        {
            File.Delete(trigger);
            Release(handle);
        }
    }

    [Theory]
    [InlineData(false, "1")]
    [InlineData(true, null)]
    public void GuestCaptureRequiresProAndTheDiagnosticSetting(bool pro, string? setting)
    {
        ConsoleHardware.Configure(pro);
        Environment.SetEnvironmentVariable(CaptureVariable, setting);
        var (handle, id) = CreateContext();
        try
        {
            PsmlExports.RequestCaptureFromWindow();
            Assert.Equal(0, Request(handle, 1));
            Assert.Equal(0, InProgress(handle));
            Assert.Null(PsmlExports.BeginCaptureFrame(id));
        }
        finally
        {
            Release(handle);
        }
    }

    [Fact]
    public void Ps5ModeUpscalingCapturesWithoutAProConsole()
    {
        ConsoleHardware.Configure(pro: false);
        Assert.False(PsmlExports.CaptureEnabled);
        SuperResolutionSettings.SetForTests(SuperResolutionQuality.Quality, new SuperResolutionPlan(1280, 720, 1920, 1080));
        Assert.True(SuperResolutionSettings.Enabled);
        Assert.True(PsmlExports.CaptureEnabled);
        var (handle, id) = CreateContext();
        try
        {
            Assert.Equal(0, Request(handle, 1));
            Assert.Equal(1, InProgress(handle));
            PsmlExports.BeginCaptureFrame(id)!.Value.Complete();
            Assert.Equal(0, InProgress(handle));
        }
        finally
        {
            Release(handle);
        }
    }

    // macOS needs no runtime files: the quality holds for a supported game unless the basic upscaler is chosen.
    [Theory]
    [InlineData("quality", null, false, true, SuperResolutionQuality.Quality)]
    [InlineData("dlaa", "metalfx-spatial", false, true, SuperResolutionQuality.Dlaa)]
    [InlineData("dlaa", "basic", false, true, null)]
    [InlineData("quality", null, false, false, null)]
    [InlineData("quality", null, true, true, null)]
    [InlineData("ultra", null, false, true, null)]
    [InlineData(null, null, false, true, null)]
    public void OnMacOSTheQualityHoldsForASupportedGameWithMetalFx(
        string? quality, string? upscaler, bool pro, bool supported, SuperResolutionQuality? expected)
    {
        if (!OperatingSystem.IsMacOS() || Environment.GetEnvironmentVariable(SuperResolutionSettings.MetalFxVariable) is not null)
        {
            return;
        }

        ConsoleHardware.Configure(pro);
        Environment.SetEnvironmentVariable(SuperResolutionSettings.QualityVariable, quality);
        Environment.SetEnvironmentVariable(SuperResolutionSettings.UpscalerVariable, upscaler);
        SuperResolutionSettings.SetForTests(SuperResolutionQuality.Dlaa, new SuperResolutionPlan(1, 1, 1, 1)); // an earlier game's
        SuperResolutionSettings.SelectQuality(() => supported);
        Assert.Equal(expected, SuperResolutionSettings.Quality);
        Assert.Null(SuperResolutionSettings.Plan);
        Assert.Equal(pro || expected is not null, SuperResolutionSettings.Enabled);
    }

    private (ulong Handle, uint Id) CreateContext()
    {
        _cpu[CpuRegister.Rdi] = MemoryBase;
        _cpu[CpuRegister.Rsi] = MemoryBase + 0x100;
        Assert.Equal(0, PsmlExports.PsmlMfsrCreateContext1100(_cpu));
        Assert.True(_cpu.TryReadUInt64(MemoryBase, out var handle));
        Assert.True(_cpu.TryReadUInt32(handle + sizeof(uint), out var id));
        return (handle, id);
    }

    private int Request(ulong handle, byte frames)
    {
        _cpu[CpuRegister.Rdi] = handle;
        _cpu[CpuRegister.Rsi] = frames;
        return PsmlExports.PsmlMfsrRequestCapture(_cpu);
    }

    private int InProgress(ulong handle)
    {
        _cpu[CpuRegister.Rdi] = handle;
        return PsmlExports.PsmlMfsrIsCaptureInProgress(_cpu);
    }

    private void Release(ulong handle)
    {
        _cpu[CpuRegister.Rdi] = handle;
        PsmlExports.PsmlMfsrReleaseContext(_cpu);
    }
}
