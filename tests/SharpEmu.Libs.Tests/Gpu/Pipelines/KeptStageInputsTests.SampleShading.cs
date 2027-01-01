// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

public sealed partial class KeptStageInputsTests
{
    private GraphicsPrograms Programs(ShaderPipelineCache cache, DrawSampleShading sampleShading)
    {
        var programs = cache.GetGraphicsPrograms(_banks, [], pixelActive: true, depthBound: false, depthAspectBound: false,
            stencilAspectBound: false, triangleList: true, startInstanceUserData: -1, baseVertexUserData: -1, sampleShading);
        Assert.True(programs.Available);
        return programs;
    }

    // The draw's DrawSampleShading reaches the pixel compile request (the Metal and SPIR-V translators read
    // PixelSampleZeroState and PixelPerPixelSampleInputs from it) and is part of the program's identity: a program
    // translated without the sample-0 offset is never handed to a draw that needs it, nor the reverse, kept programs, memo
    // and program cache alike.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PixelPrograms_FollowTheDrawsSampleShading(bool memo)
    {
        var cache = MemoCache(memo ? ResolveMemoMode.On : ResolveMemoMode.Off);
        uint[] locations = [0xEA, 0, 0, 0, 0x54, 0, 0, 0, 0x78, 0, 0, 0, 0x87, 0, 0, 0];
        var sampleZero = new DrawSampleShading(false, PixelSampleZero.Create(true, locations, 1u, 1u, 0));
        var otherLocations = new DrawSampleShading(false, PixelSampleZero.Create(true, [0xAE, 0, 0, 0, 0xAE, 0, 0, 0, 0xAE, 0, 0, 0, 0xAE], 1u, 1u, 0));
        var mixed = new DrawSampleShading(true, 0);
        Assert.NotEqual(0ul, sampleZero.SampleZero);
        Assert.NotEqual(sampleZero.SampleZero, otherLocations.SampleZero);

        _ = Programs(cache, default(DrawSampleShading));
        var centre = Programs(cache, default(DrawSampleShading));
        PixelRequestHas(0, false);

        var moved = Programs(cache, sampleZero);
        Assert.NotEqual(centre.Pixel, moved.Pixel);
        PixelRequestHas(sampleZero.SampleZero, false);
        Assert.Same(moved, Programs(cache, sampleZero));

        var other = Programs(cache, otherLocations);
        Assert.NotEqual(moved.Pixel, other.Pixel);
        PixelRequestHas(otherLocations.SampleZero, false);

        var perPixel = Programs(cache, mixed);
        Assert.NotEqual(centre.Pixel, perPixel.Pixel);
        PixelRequestHas(0, true);

        // Back to the centre: the program built without the state, not one of the others.
        var requests = _guest.Compiler.Requests.Count;
        var again = Programs(cache, default(DrawSampleShading));
        Assert.Equal(centre.Pixel, again.Pixel);
        Assert.NotEqual(moved.Pixel, again.Pixel);
        Assert.Equal(requests, _guest.Compiler.Requests.Count);
    }

    // On a host that takes the locations with the draw, the two frames of a checkerboard ask for one program.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PixelPrograms_AreOneWhereTheDrawBringsTheLocations(bool memo)
    {
        var cache = MemoCache(memo ? ResolveMemoMode.On : ResolveMemoMode.Off);
        WriteContext(ContextRegisterOffset.PaScAaConfig, 1u);
        WriteContext(ContextRegisterOffset.SpiPsInputEna, 1u);
        WriteContext(ContextRegisterOffset.SpiPsInputAddr, 1u);
        DrawSampleShading Frame(uint locations, bool perDraw)
        {
            WriteContext(ContextRegisterOffset.PaScAaSampleLocations0, locations, 0, 0, 0, locations, 0, 0, 0, locations, 0, 0, 0, locations, 0, 0, 0);
            return RenderExecutor.SampleShadingOf(_banks, 1, 0, perDraw);
        }

        var even = Frame(4, perDraw: true);
        Assert.Equal(even, Frame(12, perDraw: true));
        Assert.Equal(PixelSampleZero.BarycentricsFlag | PixelSampleZero.PerDrawFlag, even.SampleZero);
        Assert.NotEqual(Frame(4, perDraw: false), Frame(12, perDraw: false));

        var baked = Programs(cache, Frame(4, perDraw: false));
        var first = Programs(cache, even);
        PixelRequestHas(even.SampleZero, false);
        Assert.NotEqual(baked.Pixel, first.Pixel);
        var requests = _guest.Compiler.Requests.Count;
        Assert.Equal(first.Pixel, Programs(cache, Frame(12, perDraw: true)).Pixel);
        Assert.Equal(requests, _guest.Compiler.Requests.Count);
    }

    // RenderExecutor.SampleShadingOf from the pass's colour and depth sample counts, which are what the Metal host
    // rasterizes: the guest's target counts, a one-sample proxy pass for mixed counts with
    // SHARPEMU_METAL_V2_MIXED_TEMPORARIES=0, or temporaries of the depth count with it on (both mixed: shaded once per
    // pixel). The state is set exactly when PA_SC_AA_CONFIG declares more samples than that and PS_ITER_SAMPLE is off.
    [Theory]
    [InlineData(1u, 0u, 2u, false, false, true)]   // EQAA: 4x coverage over a 1x target
    [InlineData(2u, 0u, 2u, false, false, true)]   // 2x target, 4x declared
    [InlineData(4u, 4u, 2u, false, false, false)]  // the pass rasterizes every declared sample
    [InlineData(1u, 4u, 2u, false, true, true)]    // mixed colour/depth (proxy or temporaries)
    [InlineData(1u, 4u, 2u, true, true, false)]    // PS_ITER_SAMPLE: per-sample shading, no sample-0 reads
    [InlineData(1u, 0u, 0u, false, false, false)]  // one declared sample
    [InlineData(0u, 0u, 2u, false, false, true)]   // no attachments: a one-sample pass
    public void SampleShading_SetsSampleZeroExactlyWhenTheGuestDeclaresMoreSamplesThanThePass(
        uint colorSamples, uint depthSamples, uint aaSamplesLog2, bool iterateSamples, bool mixed, bool sampleZero)
    {
        WriteContext(ContextRegisterOffset.PaScAaConfig, aaSamplesLog2);
        // PA_SC_MODE_CNTL_1.PS_ITER_SAMPLE (bit 16), written by SET_CONTEXT_REG (which used to drop it).
        WriteContext(ContextRegisterOffset.PaScModeCntl1, iterateSamples ? 1u << 16 : 0u);
        Assert.Equal(iterateSamples ? 1u << 16 : 0u, _banks.Context.ScanModeControl1);
        WriteContext(ContextRegisterOffset.PaScAaSampleLocations0,
            0xEA, 0, 0, 0, 0x54, 0, 0, 0, 0x78, 0, 0, 0, 0x87, 0, 0, 0);
        WriteContext(ContextRegisterOffset.SpiPsInputEna, 1u);
        WriteContext(ContextRegisterOffset.SpiPsInputAddr, 1u);

        var shading = RenderExecutor.SampleShadingOf(_banks, colorSamples, depthSamples);
        Assert.Equal(mixed, shading.Mixed);
        Assert.Equal(sampleZero ? PixelSampleZero.BarycentricsFlag | 0x877854EAul : 0ul, shading.SampleZero);
    }

    private void PixelRequestHas(ulong sampleZero, bool perPixel)
    {
        var request = _guest.Compiler.Requests.Last(request => request.Stage == ShaderStage.Pixel);
        Assert.Equal(sampleZero, request.PixelSampleZeroState);
        Assert.Equal(perPixel, request.PixelPerPixelSampleInputs);
    }
}
