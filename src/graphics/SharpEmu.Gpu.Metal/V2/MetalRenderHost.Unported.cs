// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// Guest render state the shared engine now hands every host (upstream sync ae261989d) that Metal does not implement
// yet. Each is counted and reported once instead of drawn as something else without a word; the port packages named
// below implement them.
internal sealed partial class MetalRenderHost
{
    private static long _unhonouredSamplerReductions;

    internal static long UnhonouredSamplerReductions => Interlocked.Read(ref _unhonouredSamplerReductions);

    internal static string FormatUnportedCounters() =>
        $"unported=[sampler_minmax={UnhonouredSamplerReductions} " +
        $"sampler_minmax_unreduced_accesses={SharpEmu.ShaderCompiler.Metal.Gen5MslTranslator.UnreducedSamplerAccesses} " +
        $"stencil_ref_exports={SharpEmu.Libs.Gpu.Rendering.DepthTargetResolver.UnhonouredStencilExports}]";

    // FILTER_MODE (S# word 0 bits 30:29) Minimum or Maximum: the filter takes the smallest or largest of the texels it
    // weighs (a depth pyramid's downsample). A Metal sampler has no reduction mode; the translator reduces the footprint
    // in MSL for a sampler the program was specialized with (SamplerSpecialization.Reduction: a direct S# whose XY filter
    // is bilinear, on a 2D or 2D-array image). What is left averages and is counted here, at each binding: a bound S#
    // asking for a reduction its program was not specialized for (a heap S#, or a point XY filter with a linear mip
    // filter, whose two-level reduction is not emulated). Cube, 3D and compare accesses of a specialized sampler are
    // counted by the translator (Gen5MslTranslator.UnreducedSamplerAccesses). A point-sampled or integer view reads one
    // texel either way.
    internal static bool NoteSamplerReduction(in SamplerDescriptorWords words, bool integerView, uint shaderReduction)
    {
        var weighsSeveralTexels = (words[2] >> 20 & 1) != 0 || (words[2] >> 22 & 1) != 0 || (words[2] >> 26 & 3) == 2;
        if (integerView || !weighsSeveralTexels || words.FilterMode is not (1 or 2) || shaderReduction == words.FilterMode)
        {
            return false;
        }

        Interlocked.Increment(ref _unhonouredSamplerReductions);
        MetalV2Diagnostics.WarnOnce(
            $"sampler-reduction:{words.FilterMode}:{shaderReduction}",
            $"A sampler asks for the {(words.FilterMode == 1 ? "minimum" : "maximum")} of the texels it filters and its " +
            $"program was not specialized to reduce them, so they are averaged: words={words[0]:X8},{words[1]:X8}," +
            $"{words[2]:X8},{words[3]:X8} (counted in unported.sampler_minmax).");
        return true;
    }
}
