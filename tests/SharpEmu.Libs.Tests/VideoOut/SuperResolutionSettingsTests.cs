// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.VideoOut.Upscaling;
using SharpEmu.Logging;
using Xunit;

namespace SharpEmu.Libs.Tests.VideoOut;

public sealed class SuperResolutionSettingsTests
{
    [Theory]
    [InlineData("metalfx", SuperResolutionUpscaler.MetalFxTemporal)]
    [InlineData("MetalFX-Temporal", SuperResolutionUpscaler.MetalFxTemporal)]
    [InlineData("metalfx-spatial", SuperResolutionUpscaler.MetalFxSpatial)]
    [InlineData("basic", SuperResolutionUpscaler.Basic)]
    [InlineData("off", SuperResolutionUpscaler.Basic)]
    [InlineData("dlss", SuperResolutionUpscaler.Dlss)]
    [InlineData(null, SuperResolutionUpscaler.Auto)]
    [InlineData("auto", SuperResolutionUpscaler.Auto)]
    public void TheUpscalerVariableParsesTheMetalFxValues(string? value, SuperResolutionUpscaler expected)
    {
        Assert.Equal(expected, SuperResolutionSettings.Parse(value));
        Assert.Equal(expected, SuperResolutionSettings.Parse(SuperResolutionSettings.ToVariableValue(expected)));
    }

    // On Metal (an Apple GPU, or an unknown vendor), auto must not become DLSS.
    [Theory]
    [InlineData(SuperResolutionUpscaler.Auto, SuperResolutionBackend.MetalFxTemporal)]
    [InlineData(SuperResolutionUpscaler.MetalFxTemporal, SuperResolutionBackend.MetalFxTemporal)]
    [InlineData(SuperResolutionUpscaler.MetalFxSpatial, SuperResolutionBackend.MetalFxSpatial)]
    [InlineData(SuperResolutionUpscaler.Basic, SuperResolutionBackend.Basic)]
    [InlineData(SuperResolutionUpscaler.Dlss, SuperResolutionBackend.MetalFxTemporal)]
    [InlineData(SuperResolutionUpscaler.Fsr, SuperResolutionBackend.MetalFxTemporal)]
    [InlineData(SuperResolutionUpscaler.Xess, SuperResolutionBackend.MetalFxTemporal)]
    public void OnMetalTheChoiceIsMetalFxOrBasic(SuperResolutionUpscaler requested, SuperResolutionBackend expected)
    {
        Assert.Equal(expected, SuperResolutionSettings.Choose(requested, HostGpuVendor.Unknown, metal: true));
        Assert.Equal(expected, SuperResolutionSettings.Choose(requested, HostGpuVendor.Apple, metal: true));
    }

    [Theory]
    [InlineData(SuperResolutionUpscaler.Auto)]
    [InlineData(SuperResolutionUpscaler.MetalFxTemporal)]
    [InlineData(SuperResolutionUpscaler.MetalFxSpatial)]
    [InlineData(SuperResolutionUpscaler.Dlss)]
    public void TheMetalFxOffSwitchForcesTheBasicPath(SuperResolutionUpscaler requested)
    {
        Assert.Equal(SuperResolutionBackend.Basic,
            SuperResolutionSettings.Choose(requested, HostGpuVendor.Unknown, metal: true, metalFxAllowed: false));
    }

    [Theory]
    [InlineData(HostGpuVendor.Unknown, SuperResolutionBackend.Dlss)]
    [InlineData(HostGpuVendor.Nvidia, SuperResolutionBackend.Dlss)]
    [InlineData(HostGpuVendor.Amd, SuperResolutionBackend.Fsr)]
    [InlineData(HostGpuVendor.Intel, SuperResolutionBackend.Fsr)]
    [InlineData(HostGpuVendor.Apple, SuperResolutionBackend.Fsr)]
    public void ElsewhereAutoKeepsUpstreamsVendorChoiceAndAMetalFxChoiceIsReadAsAuto(HostGpuVendor vendor, SuperResolutionBackend expected)
    {
        Assert.Equal(expected, SuperResolutionSettings.Choose(SuperResolutionUpscaler.Auto, vendor, metal: false));
        Assert.Equal(expected, SuperResolutionSettings.Choose(SuperResolutionUpscaler.MetalFxTemporal, vendor, metal: false));
    }

    [Fact]
    public void OnThisMacTheDefaultChoiceIsMetalFx()
    {
        if (!OperatingSystem.IsMacOS() ||
            Environment.GetEnvironmentVariable(SuperResolutionSettings.UpscalerVariable) is not null ||
            Environment.GetEnvironmentVariable(SuperResolutionSettings.MetalFxVariable) is not null)
        {
            return;
        }

        Assert.Equal(SuperResolutionBackend.MetalFxTemporal, SuperResolutionSettings.Choose(SuperResolutionUpscaler.Auto, HostSystemInfo.GpuVendor));
        Assert.False(SuperResolutionSettings.WantsDlss);
    }

    // On a Retina screen the plan was made for every pixel of the panel, 3600x2024, while the game had a 1080p display.
    [Theory]
    [InlineData(3600, 2252, 1920u, 1080u, 1280u, 720u, 1920u, 1080u)]
    [InlineData(3600, 2252, 3840u, 2160u, 2432u, 1368u, 3600u, 2024u)]
    [InlineData(1280, 720, 1920u, 1080u, 832u, 468u, 1280u, 720u)]
    [InlineData(0, 0, 1920u, 1080u, 1280u, 720u, 1920u, 1080u)]
    public void ThePlanIsForTheScreenButNotMoreThanTheGamesDisplay(
        int screenWidth, int screenHeight, uint guestWidth, uint guestHeight, uint renderWidth, uint renderHeight, uint outputWidth, uint outputHeight)
    {
        (int, int)? screen = screenWidth == 0 ? null : (screenWidth, screenHeight);
        var (width, height) = SuperResolutionSettings.PlannedDisplay(screen, (guestWidth, guestHeight));

        Assert.Equal(
            new SuperResolutionPlan(renderWidth, renderHeight, outputWidth, outputHeight),
            SuperResolutionPlan.Create(SuperResolutionQuality.Quality, width, height, 3840, 2160));
    }
}
