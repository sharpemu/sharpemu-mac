// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Application;
using Xunit;

namespace SharpEmu.Application.Tests;

public sealed class ProModeAndSandboxSettingsTests
{
    [Fact]
    public void MacListsMetalFxAndBasicButNoVendorRuntimes()
    {
        Assert.Equal(["Auto", "MetalFxTemporal", "MetalFxSpatial", "Basic"], PssrUpscalerChoices.For(macOS: true));
        Assert.DoesNotContain("Dlss", PssrUpscalerChoices.For(macOS: true));
        Assert.DoesNotContain("Fsr", PssrUpscalerChoices.For(macOS: true));
        Assert.DoesNotContain("Xess", PssrUpscalerChoices.For(macOS: true));
    }

    [Fact]
    public void OtherSystemsKeepUpstreamsListWithoutMetalFx()
    {
        Assert.Equal(["Auto", "Dlss", "Fsr", "Xess", "Basic"], PssrUpscalerChoices.For(macOS: false));
    }

    [Theory]
    [InlineData("Dlss")]
    [InlineData("Fsr")]
    [InlineData("Xess")]
    [InlineData("MetalFxTemporal")]
    [InlineData("MetalFxSpatial")]
    [InlineData("Basic")]
    public void EveryOsValueSurvivesLoading(string saved)
    {
        var settings = ApplicationSettings.NormalizeFromJson($"{{\"PssrUpscaler\":\"{saved}\"}}");
        Assert.Equal(saved, settings.PssrUpscaler);
    }

    [Theory]
    [InlineData("DLSS5")]
    [InlineData("")]
    public void UnknownValuesLoadAsAuto(string saved)
    {
        Assert.Equal("Auto", ApplicationSettings.NormalizeFromJson($"{{\"PssrUpscaler\":\"{saved}\"}}").PssrUpscaler);
    }

    // The Metal backend runs DLSS/FSR/XeSS requests as MetalFX temporal (SuperResolutionSettings.Choose, metal: true);
    // the Vulkan backend reads a MetalFX request as Auto.
    [Theory]
    [InlineData("Dlss", true, "MetalFxTemporal", "metalfx")]
    [InlineData("Fsr", true, "MetalFxTemporal", "metalfx")]
    [InlineData("Xess", true, "MetalFxTemporal", "metalfx")]
    [InlineData("Auto", true, "Auto", "auto")]
    [InlineData("MetalFxSpatial", true, "MetalFxSpatial", "metalfx-spatial")]
    [InlineData("Basic", true, "Basic", "basic")]
    [InlineData("MetalFxTemporal", false, "Auto", "auto")]
    [InlineData("MetalFxSpatial", false, "Auto", "auto")]
    [InlineData("Dlss", false, "Dlss", "dlss")]
    [InlineData("xess", false, "Xess", "xess")]
    [InlineData("nonsense", false, "Auto", "auto")]
    public void ASavedValueResolvesTheWayThisOsBackendReadsIt(string saved, bool macOS, string effective, string variable)
    {
        Assert.Equal(effective, PssrUpscalerChoices.Effective(saved, macOS));
        Assert.Contains(PssrUpscalerChoices.Effective(saved, macOS), PssrUpscalerChoices.For(macOS));
        Assert.Equal(variable, PssrUpscalerChoices.VariableValue(saved, macOS));
    }

    // e9f0a90c60: a RunInSandbox=true written by the old default-on launcher is reset; one the user chose is kept.
    [Theory]
    [InlineData("{\"RunInSandbox\":true}", false)]
    [InlineData("{\"RunInSandbox\":true,\"RunInSandboxChosenByUser\":false}", false)]
    [InlineData("{\"RunInSandbox\":true,\"RunInSandboxChosenByUser\":true}", true)]
    [InlineData("{\"RunInSandbox\":false,\"RunInSandboxChosenByUser\":true}", false)]
    [InlineData("{}", false)]
    public void TheOldSavedSandboxDefaultIsResetUnlessTheUserChoseIt(string json, bool expected)
    {
        Assert.Equal(expected, ApplicationSettings.NormalizeFromJson(json).RunInSandbox);
    }

    [Fact]
    public void ExitFiveWithTheSplitRefusalAsksForTheGpuProcess()
    {
        var run = new SandboxRunTracker();
        run.ObserveLine("[SANDBOX][ERROR] SHARPEMU_SANDBOX=1 needs the GPU in its own process (SHARPEMU_GPU_PROCESS=1, the default on " +
            "Apple silicon with the GPU host beside the emulator); refusing to run without the sandbox.");
        Assert.Equal(SandboxExitReason.NeedsGpuProcess, run.ExitReason(5));
        Assert.Equal("Sandbox.Exit.NeedsGpuProcess", SandboxFeedback.MessageKey(run.ExitReason(5)));
    }

    [Fact]
    public void ExitFiveWithAPlanErrorIsASetupFailure()
    {
        var run = new SandboxRunTracker();
        run.ObserveLine("[SANDBOX][ERROR] Could not set up the sandbox: no such folder");
        Assert.Equal(SandboxExitReason.SetupFailed, run.ExitReason(5));
        Assert.Equal("Sandbox.Exit.SetupFailed", SandboxFeedback.MessageKey(SandboxExitReason.SetupFailed));
    }

    [Fact]
    public void ExitThreeAfterTheProfileWasRefusedNamesTheProfile()
    {
        var run = new SandboxRunTracker();
        run.ObserveLine("[LOADER][ERROR] SharpEmu failed to run.");
        run.ObserveLine("System.InvalidOperationException: sandbox_init_with_parameters refused the profile: unbound variable P3");
        Assert.Equal(SandboxExitReason.ProfileRefused, run.ExitReason(3));
        Assert.Equal("Sandbox.Exit.ProfileRefused", SandboxFeedback.MessageKey(run.ExitReason(3)));
    }

    [Fact]
    public void ExitThreeWithoutTheGpuHostIsASetupFailure()
    {
        var run = new SandboxRunTracker();
        run.ObserveLine("System.InvalidOperationException: the GPU host is not running, and the sandbox cannot start it later");
        Assert.Equal(SandboxExitReason.SetupFailed, run.ExitReason(3));
    }

    [Theory]
    [InlineData(3)]
    [InlineData(5)]
    [InlineData(0)]
    [InlineData(4)]
    public void ExitCodesWithoutSandboxLinesAreNotSandboxFailures(int exitCode)
    {
        var run = new SandboxRunTracker();
        run.ObserveLine("[LOADER][ERROR] SharpEmu failed to run.");
        run.ObserveLine("[SANDBOX][INFO] guest process sandboxed=True; 31 planned paths");
        Assert.Equal(SandboxExitReason.None, run.ExitReason(exitCode));
        Assert.Null(SandboxFeedback.MessageKey(run.ExitReason(exitCode)));
    }

    [Fact]
    public void TheSandboxLineIsNotReadAsAnotherExitCode()
    {
        var run = new SandboxRunTracker();
        run.ObserveLine("sandbox_init_with_parameters refused the profile: x");
        Assert.Equal(SandboxExitReason.None, run.ExitReason(5));
        Assert.Equal(SandboxExitReason.None, run.ExitReason(1));
    }

    [Fact]
    public void TheEmulatorsBlockedAccessLineIsAFileTheGameAskedFor()
    {
        Assert.True(SandboxFeedback.TryParseEmulatorLine(
            "12:00:01 [SANDBOX][WARN] blocked access to /Users/me/Documents/secret.txt", out var violation));
        Assert.Equal(new SandboxViolation(SandboxViolationKind.File, "/Users/me/Documents/secret.txt", FromGame: true), violation);
    }

    [Fact]
    public void TheSelfTestsBlockedSpawnIsAProcessStart()
    {
        Assert.True(SandboxFeedback.TryParseEmulatorLine(
            "[SANDBOX][WARN] blocked process start: /usr/bin/true (Operation not permitted)", out var violation));
        Assert.Equal(new SandboxViolation(SandboxViolationKind.ProcessStart, "/usr/bin/true", FromGame: true), violation);
    }

    [Theory]
    [InlineData("[SANDBOX][INFO] guest process sandboxed=True")]
    [InlineData("[SANDBOX][WARN] blocked access to ")]
    [InlineData("[KERNEL][INFO] blocked access to nothing")]
    public void OtherLinesAreNotViolations(string line)
    {
        Assert.False(SandboxFeedback.TryParseEmulatorLine(line, out _));
    }

    [Fact]
    public void AKernelExecDenialIsAProcessStartOfThatProcess()
    {
        Assert.True(SandboxFeedback.TryParseDenyMessage("Sandbox: SharpEmu(4242) deny(1) process-exec* /usr/bin/true", out var pid, out var violation));
        Assert.Equal(4242, pid);
        Assert.Equal(new SandboxViolation(SandboxViolationKind.ProcessStart, "/usr/bin/true", FromGame: false), violation);
    }

    [Fact]
    public void AKernelFileDenialKeepsPathsWithSpaces()
    {
        Assert.True(SandboxFeedback.TryParseDenyMessage(
            "Sandbox: Demon's Souls(77) deny(1) file-read-data /Users/me/My Games/save.dat", out var pid, out var violation));
        Assert.Equal(77, pid);
        Assert.Equal(new SandboxViolation(SandboxViolationKind.File, "/Users/me/My Games/save.dat", FromGame: false), violation);
    }

    [Fact]
    public void OtherKernelDenialsKeepTheirOperation()
    {
        Assert.True(SandboxFeedback.TryParseDenyMessage(
            "Sandbox: SharpEmu.GpuHost(9) deny(1) mach-lookup com.apple.uiintelligencesupport.agent", out var pid, out var violation));
        Assert.Equal(9, pid);
        Assert.Equal(SandboxViolationKind.Other, violation.Kind);
        Assert.Equal("mach-lookup com.apple.uiintelligencesupport.agent", violation.Target);
        Assert.True(SandboxFeedback.TryParseDenyMessage("Sandbox: SharpEmu(9) deny(1) process-fork", out _, out var fork));
        Assert.Equal(new SandboxViolation(SandboxViolationKind.ProcessStart, "process-fork", FromGame: false), fork);
    }

    [Theory]
    [InlineData("1 duplicate report for Sandbox: SharpEmu(4242) deny(1) process-exec* /usr/bin/true")]
    [InlineData("Sandbox: SharpEmu deny(1) process-exec* /usr/bin/true")]
    [InlineData("Sandbox: SharpEmu(x) deny(1) file-read-data /a")]
    [InlineData("kernel: something else")]
    public void SummariesAndMalformedReportsAreSkipped(string message)
    {
        Assert.False(SandboxFeedback.TryParseDenyMessage(message, out _, out _));
    }

    [Fact]
    public void NotificationsAreRaisedOncePerKindPerRun()
    {
        var run = new SandboxRunTracker();
        run.Report(new SandboxViolation(SandboxViolationKind.ProcessStart, "/bin/sh", false), out var list1, out var notify1);
        run.Report(new SandboxViolation(SandboxViolationKind.ProcessStart, "/bin/zsh", false), out var list2, out var notify2);
        run.Report(new SandboxViolation(SandboxViolationKind.File, "/etc/hosts", true), out _, out var notifyFile1);
        run.Report(new SandboxViolation(SandboxViolationKind.File, "/etc/passwd", true), out _, out var notifyFile2);
        Assert.True(list1);
        Assert.True(notify1);
        Assert.True(list2);
        Assert.False(notify2);
        Assert.True(notifyFile1);
        Assert.False(notifyFile2);
        Assert.Equal(4, run.BlockedCount);

        // A fresh run notifies again.
        new SandboxRunTracker().Report(new SandboxViolation(SandboxViolationKind.ProcessStart, "/bin/sh", false), out _, out var again);
        Assert.True(again);
    }

    [Fact]
    public void LogFileDenialsAndOtherOperationsNeverNotify()
    {
        var run = new SandboxRunTracker();
        run.Report(new SandboxViolation(SandboxViolationKind.File, "/private/tmp", FromGame: false), out var listed, out var fileNotify);
        run.Report(new SandboxViolation(SandboxViolationKind.Other, "mach-lookup x", false), out var otherListed, out var otherNotify);
        Assert.True(listed);
        Assert.False(fileNotify);
        Assert.True(otherListed);
        Assert.False(otherNotify);
        Assert.Equal(1, run.BlockedCount);
    }

    [Fact]
    public void EachViolationIsListedOnceAndAtMostFifty()
    {
        var run = new SandboxRunTracker();
        run.Report(new SandboxViolation(SandboxViolationKind.File, "/a", true), out var first, out _);
        run.Report(new SandboxViolation(SandboxViolationKind.File, "/a", false), out var repeat, out _);
        Assert.True(first);
        Assert.False(repeat);
        var listed = 1;
        for (var i = 0; i < 100; i++)
        {
            run.Report(new SandboxViolation(SandboxViolationKind.File, "/f" + i, true), out var list, out _);
            listed += list ? 1 : 0;
        }

        Assert.Equal(SandboxRunTracker.MaxListed, listed);
        Assert.Equal(102, run.BlockedCount);
    }
}
