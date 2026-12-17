// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.Tests.Scenes;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A min/max FILTER_MODE sampler is reduced in MSL when its program was specialized for it (SamplerSpecialization.Reduction,
/// TextureSceneTests.AReductionSampler*). The host counts in unported.sampler_minmax only the bindings left averaged: a
/// bound S# asking for a reduction its program does not do (a heap S#, a point XY filter with a linear mip filter).
/// </summary>
public sealed class MetalSamplerReductionTests
{
    [Theory]
    // A bilinear min or max S# its program reduces: honoured, not counted.
    [InlineData(1u, 1u, 0u, 1u, false, false)]
    [InlineData(2u, 1u, 0u, 2u, false, false)]
    // The program was not specialized (heap S#, or another S# than the one it was built for): counted.
    [InlineData(1u, 1u, 0u, 0u, false, true)]
    [InlineData(2u, 1u, 0u, 1u, false, true)]
    // Point XY with a linear mip filter: the program does not reduce across levels then, counted.
    [InlineData(1u, 0u, 2u, 0u, false, true)]
    // One texel either way: a point filter, an integer view, or no reduction asked.
    [InlineData(1u, 0u, 0u, 0u, false, false)]
    [InlineData(2u, 1u, 0u, 0u, true, false)]
    [InlineData(0u, 1u, 0u, 0u, false, false)]
    public void OnlyAReductionItsProgramDoesNotDoIsCounted(
        uint filterMode, uint xyFilter, uint mipFilter, uint shaderReduction, bool integerView, bool counted)
    {
        var words = Descriptors.Sampler(magFilter: xyFilter, minFilter: xyFilter, mipFilter: mipFilter, filterMode: filterMode);
        var before = MetalRenderHost.UnhonouredSamplerReductions;
        Assert.Equal(counted, MetalRenderHost.NoteSamplerReduction(new SamplerDescriptorWords(words), integerView, shaderReduction));
        Assert.True(MetalRenderHost.UnhonouredSamplerReductions - before >= (counted ? 1 : 0));
    }
}
