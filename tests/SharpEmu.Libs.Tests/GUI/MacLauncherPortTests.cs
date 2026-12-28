// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Avalonia;
using SharpEmu.Application;
using SharpEmu.GUI;
using SharpEmu.HLE;
using SharpEmu.Libs.VideoOut.Upscaling;
using Xunit;

namespace SharpEmu.Libs.Tests.GUI;

// The launcher's half of the macOS ports (sync e0a109650 wave gui): the PSSR upscaler choice it launches with, the
// game window it puts its banners over, the unified-log records it reads, and the compile notice's input lines.
public sealed class MacLauncherPortTests
{
    // Application cannot reference Libs, so PssrUpscalerChoices repeats the enum names and variable values; this
    // checks every listed choice against SuperResolutionSettings, the backend's own reading.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void EveryListedChoiceIsAnUpscalerTheBackendParsesBack(bool macOS)
    {
        foreach (var choice in PssrUpscalerChoices.For(macOS))
        {
            var upscaler = Enum.Parse<SuperResolutionUpscaler>(choice);
            Assert.Equal(SuperResolutionSettings.ToVariableValue(upscaler), PssrUpscalerChoices.VariableValue(choice, macOS));
            Assert.Equal(upscaler, SuperResolutionSettings.Parse(PssrUpscalerChoices.VariableValue(choice, macOS)));
        }

        Assert.All(PssrUpscalerChoices.All, value => Assert.True(Enum.TryParse<SuperResolutionUpscaler>(value, out _), value));
    }

    // A value saved on another OS launches with a variable that the backend runs exactly as it would run the raw
    // saved value: the same SuperResolutionBackend on Metal (macOS) and on Vulkan (elsewhere).
    [Theory]
    [InlineData("Auto")]
    [InlineData("Dlss")]
    [InlineData("Fsr")]
    [InlineData("Xess")]
    [InlineData("Basic")]
    [InlineData("MetalFxTemporal")]
    [InlineData("MetalFxSpatial")]
    public void TheLaunchVariableRunsTheSameBackendAsTheSavedValue(string saved)
    {
        foreach (var macOS in new[] { true, false })
        {
            foreach (var vendor in Enum.GetValues<SharpEmu.Logging.HostGpuVendor>())
            {
                var raw = Enum.Parse<SuperResolutionUpscaler>(saved);
                var launched = SuperResolutionSettings.Parse(PssrUpscalerChoices.VariableValue(saved, macOS));
                Assert.Equal(
                    SuperResolutionSettings.Choose(raw, vendor, metal: macOS),
                    SuperResolutionSettings.Choose(launched, vendor, metal: macOS));
            }
        }
    }

    [Theory]
    [InlineData("Dlss", true, "metalfx")]
    [InlineData("MetalFxSpatial", true, "metalfx-spatial")]
    [InlineData("Basic", true, "basic")]
    [InlineData("MetalFxTemporal", false, "auto")]
    [InlineData("Fsr", false, "fsr")]
    public void TheUpscalerReachesTheChildEnvironment(string saved, bool macOS, string expected)
    {
        var variables = EmulatorLaunchVariables.Build(new ApplicationSettings { PssrUpscaler = saved }, macOS);
        Assert.Equal(expected, variables[SuperResolutionSettings.UpscalerVariable]);
        Assert.Equal(PssrUpscalerChoices.Variable, SuperResolutionSettings.UpscalerVariable);
    }

    [Theory]
    [InlineData(true, true, "1")]
    [InlineData(false, true, null)]
    [InlineData(true, false, null)] // a file saved on a Mac: only the Metal backend has the frame interpolator
    public void FrameInterpolationReachesTheChildEnvironmentOnMacOSOnly(bool saved, bool macOS, string? expected)
    {
        var variables = EmulatorLaunchVariables.Build(new ApplicationSettings { FrameInterpolation = saved }, macOS);
        Assert.Equal(expected, variables[SuperResolutionSettings.FrameInterpolationVariable]);
        Assert.False(new ApplicationSettings().FrameInterpolation);
        Assert.True(ApplicationSettings.NormalizeFromJson("{\"FrameInterpolation\":true}").FrameInterpolation);
    }

    [Theory]
    [InlineData("Off", null, null)]
    [InlineData("Quality", "quality", SuperResolutionQuality.Quality)]
    [InlineData("dlaa", "dlaa", SuperResolutionQuality.Dlaa)]
    [InlineData("Ultra", null, null)]
    public void UpscalingQualityComesFromTheLauncherSettings(string saved, string? expected, SuperResolutionQuality? parsed)
    {
        foreach (var macOS in new[] { true, false })
        {
            var variables = EmulatorLaunchVariables.Build(new ApplicationSettings { PssrQuality = saved }, macOS);
            Assert.Equal(expected, variables[SuperResolutionSettings.QualityVariable]);
        }

        Assert.Equal(parsed, SuperResolutionSettings.ParseQuality(expected));
        Assert.Equal(PssrQualityChoices.Variable, SuperResolutionSettings.QualityVariable);
    }

    [Theory]
    [InlineData(false, "Quality", "Auto", true, null)]
    [InlineData(false, "Dlaa", "Auto", true, null)]
    [InlineData(false, "Quality", "MetalFxSpatial", true, null)]
    [InlineData(false, "Dlaa", "MetalFxSpatial", true, "Options.Pssr.Quality.SpatialFull")]
    [InlineData(false, "Off", "MetalFxSpatial", true, null)]
    [InlineData(false, "Off", "Basic", true, null)]
    [InlineData(false, "Off", "Auto", false, null)]
    [InlineData(false, "Quality", "Basic", true, "Options.Pssr.Quality.NeedsUpscaler")]
    [InlineData(false, "Quality", "Basic", false, "Options.Pssr.Quality.NeedsUpscaler")]
    [InlineData(false, "Quality", "Auto", false, "Options.Pssr.Quality.MetalFxOff")]
    [InlineData(false, "Dlaa", "Dlss", false, "Options.Pssr.Quality.MetalFxOff")]
    [InlineData(true, "Quality", "Auto", true, "Options.Pssr.Quality.ProNotice")]
    public void TheQualityNoticeOnMacOSSaysWhatKeepsTheQualityFromWorking(
        bool pro, string quality, string upscaler, bool metalFxAllowed, string? expected)
    {
        var requested = MainWindow.RequestedUpscaler(upscaler, macOS: true);
        var backend = SuperResolutionSettings.Choose(requested, SharpEmu.Logging.HostGpuVendor.Apple, metal: true, metalFxAllowed);

        Assert.Equal(expected, MainWindow.PssrQualityNoticeKey(pro, quality, requested, backend, filesFound: true));
    }

    [Fact]
    public void MissingRuntimeFilesAreNamedOnlyWhereARuntimeIsUsed()
    {
        Assert.Equal("Options.Pssr.Quality.FilesMissing", MainWindow.PssrQualityNoticeKey(
            pro: false, "Quality", SuperResolutionUpscaler.Auto, SuperResolutionBackend.Fsr, filesFound: false));
        Assert.Null(MainWindow.PssrQualityNoticeKey(
            pro: false, "Quality", SuperResolutionUpscaler.Auto, SuperResolutionBackend.Fsr, filesFound: true));
    }

    [Fact]
    public void TheGameWindowIsTheLargestNormalWindowOfTheEmulatorOrItsGpuHost()
    {
        MacOverlayWindows.WindowInfo[] windows =
        [
            new(100, 0, new Rect(0, 0, 800, 600)),        // the launcher (not an owner)
            new(200, 0, new Rect(10, 20, 640, 360)),      // the emulator's small window
            new(201, 0, new Rect(50, 40, 1280, 720)),     // the GPU host's game window
            new(201, 25, new Rect(0, 0, 3000, 2000)),     // an overlay layer of the GPU host
            new(201, 0, new Rect(0, 0, 20, 20)),          // a tiny helper window
        ];
        var owners = new HashSet<int> { 200, 201 };

        Assert.Equal(new PixelRect(100, 80, 2560, 1440), MacOverlayWindows.PickGameWindow(windows, owners, scale: 2));
        Assert.Equal(new PixelRect(50, 40, 1280, 720), MacOverlayWindows.PickGameWindow(windows, owners, scale: 1));
        Assert.Null(MacOverlayWindows.PickGameWindow(windows, new HashSet<int> { 300 }, scale: 2));
    }

    [Fact]
    public void ChildProcessesOfThisProcessAreListed()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        // Fork-free: this test host may be x64 under Rosetta.
        using var child = SharpEmu.GpuRemote.HostChildProcess.Start(new SharpEmu.GpuRemote.HostChildProcessStartInfo("/bin/sleep", ["5"]));
        try
        {
            Assert.Contains(child.Id, MacOverlayWindows.ChildProcessIds(Environment.ProcessId));
        }
        finally
        {
            child.Kill();
        }
    }

    [Fact]
    public void TheReduceMotionSettingIsReadFromTheSharedWorkspace()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        // Null would mean the class or the shared workspace was not found; a wrong selector aborts the process.
        Assert.NotNull(MacOverlayWindows.ReduceMotion());
    }

    [Fact]
    public void TheUnifiedLogRecordsEventMessageIsRead()
    {
        const string record = "{\"messageType\":\"Error\",\"senderImagePath\":\"\\/System\\/Library\\/Extensions\\/Sandbox.kext\\/Contents\\/MacOS\\/Sandbox\"," +
            "\"eventMessage\":\"Sandbox: bash(63608) deny(1) process-exec* \\/usr\\/bin\\/true\",\"processID\":0}";
        Assert.Equal("Sandbox: bash(63608) deny(1) process-exec* /usr/bin/true", MacSandboxDenyMonitor.EventMessage(record));
        Assert.Null(MacSandboxDenyMonitor.EventMessage("Filtering the log data using \"sender == \\\"Sandbox\\\"\""));
        Assert.Null(MacSandboxDenyMonitor.EventMessage("{not json"));
        Assert.Null(MacSandboxDenyMonitor.EventMessage("{\"eventType\":\"logEvent\"}"));
    }

    // The compile notice is driven by the guest process's held/released lines (A prints them for B's compile waits
    // under the split); the launcher reads them from the emulator's stderr as forwarded, prefixes and all.
    [Fact]
    public void TheCompileNoticeFollowsTheHeldAndReleasedLines()
    {
        string[] output =
        [
            "[GPU-SPLIT][INFO] GPU process ready: Metal, title PPSA00000",
            "12:00:00.100 " + HostCompileStallLog.HeldLine,
            "[KERNEL][INFO] something unrelated",
            HostCompileStallLog.ReleasedLine,
            "[GPU][WARN] " + HostCompileStallLog.HeldLine,
        ];
        var states = new List<bool>();
        foreach (var line in output)
        {
            if (HostCompileStallLog.TryParse(line, out var held))
            {
                states.Add(held);
            }
        }

        Assert.Equal([true, false, true], states);
    }
}
