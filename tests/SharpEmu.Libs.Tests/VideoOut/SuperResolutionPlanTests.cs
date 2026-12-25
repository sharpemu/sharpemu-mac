// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.VideoOut.Upscaling;
using Xunit;

namespace SharpEmu.Libs.Tests.VideoOut;

public sealed class SuperResolutionPlanTests
{
    [Theory]
    [InlineData(SuperResolutionQuality.Quality, 3840, 2160, 2560, 1440, 3840, 2160)]
    [InlineData(SuperResolutionQuality.Quality, 2560, 1440, 1728, 972, 2560, 1440)]
    [InlineData(SuperResolutionQuality.Quality, 1920, 1080, 1280, 720, 1920, 1080)]
    [InlineData(SuperResolutionQuality.Quality, 1600, 900, 1088, 612, 1600, 900)]
    [InlineData(SuperResolutionQuality.Quality, 3440, 1440, 1728, 972, 2560, 1440)]
    [InlineData(SuperResolutionQuality.Quality, 7680, 4320, 2560, 1440, 3840, 2160)]
    [InlineData(SuperResolutionQuality.Dlaa, 3840, 2160, 3840, 2160, 3840, 2160)]
    [InlineData(SuperResolutionQuality.Dlaa, 2560, 1440, 2560, 1440, 2560, 1440)]
    [InlineData(SuperResolutionQuality.Dlaa, 1920, 1080, 1920, 1080, 1920, 1080)]
    [InlineData(SuperResolutionQuality.Dlaa, 3440, 1440, 2560, 1440, 2560, 1440)]
    [InlineData(SuperResolutionQuality.Dlaa, 1366, 768, 1344, 756, 1344, 756)]
    public void SizesFollowTheDisplayAndStayInTheModeRange(SuperResolutionQuality quality, uint displayWidth, uint displayHeight,
        uint renderWidth, uint renderHeight, uint outputWidth, uint outputHeight)
    {
        var plan = SuperResolutionPlan.Create(quality, displayWidth, displayHeight, 3840, 2160);

        Assert.Equal(new SuperResolutionPlan(renderWidth, renderHeight, outputWidth, outputHeight), plan);
        Assert.True(plan.RenderWidth * 2 >= plan.OutputWidth && plan.RenderHeight * 2 >= plan.OutputHeight);
    }

    [Theory]
    [InlineData(1920, 1080, 32)]
    [InlineData(1280, 720, 72)]
    [InlineData(3840, 2160, 8)]
    public void JitterPhasesGrowWithTheUpscaleRatio(uint renderWidth, uint renderHeight, uint phases) =>
        Assert.Equal(phases, new SuperResolutionPlan(renderWidth, renderHeight, 3840, 2160).JitterPhases);

    [Theory]
    [InlineData("quality", SuperResolutionQuality.Quality)]
    [InlineData(" DLAA ", SuperResolutionQuality.Dlaa)]
    [InlineData("balanced", null)]
    [InlineData("performance", null)]
    [InlineData("ultra_performance", null)]
    [InlineData(null, null)]
    public void QualityNamesAreParsed(string? value, SuperResolutionQuality? expected) =>
        Assert.Equal(expected, SuperResolutionSettings.ParseQuality(value));

    [Theory]
    [InlineData(1280, 720, 3840, 2160, true)]
    [InlineData(1920, 1080, 3840, 2160, true)]
    [InlineData(1921, 1080, 3840, 2160, false)]
    [InlineData(1280, 720, 1920, 1080, false)]
    [InlineData(1280, 720, 3840, 1080, false)]
    public void ThePlanCoversTheRequestsItSized(uint renderWidth, uint renderHeight, uint outputWidth, uint outputHeight, bool covered)
    {
        Assert.Equal(covered, new SuperResolutionPlan(1280, 720, 1920, 1080).Covers(renderWidth, renderHeight, outputWidth, outputHeight));
        Assert.False(default(SuperResolutionPlan).Covers(renderWidth, renderHeight, outputWidth, outputHeight));
    }

    [Theory]
    [InlineData(true, true, "MetalFX")]
    [InlineData(true, false, "SHARPEMU_METAL_V2_METALFX=0")]
    [InlineData(false, true, "DLSS, FSR or XeSS")]
    public void TheRefusalOfTheBasicUpscalerNamesWhatThisHostHas(bool metal, bool metalFxAllowed, string expected) =>
        Assert.Contains(expected, SuperResolutionSettings.BasicRefusal(metal, metalFxAllowed), StringComparison.Ordinal);

    [Theory]
    [InlineData(SuperResolutionQuality.Dlaa, SuperResolutionBackend.MetalFxSpatial, true)]
    [InlineData(SuperResolutionQuality.Dlaa, SuperResolutionBackend.MetalFxTemporal, false)]
    [InlineData(SuperResolutionQuality.Quality, SuperResolutionBackend.MetalFxSpatial, false)]
    [InlineData(null, SuperResolutionBackend.MetalFxSpatial, false)]
    public void TheSpatialScalerHasNothingToDoAtTheFullResolution(SuperResolutionQuality? quality, SuperResolutionBackend backend, bool expected) =>
        Assert.Equal(expected, SuperResolutionSettings.HasNoEffect(quality, backend));
}
