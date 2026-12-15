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
    private static long _unhonouredMaskedHtileClears;

    internal static long UnhonouredSamplerReductions => Interlocked.Read(ref _unhonouredSamplerReductions);

    internal static long UnhonouredMaskedHtileClears => Interlocked.Read(ref _unhonouredMaskedHtileClears);

    internal static string FormatUnportedCounters() =>
        $"unported=[sampler_minmax={UnhonouredSamplerReductions} masked_htile_clears={UnhonouredMaskedHtileClears} " +
        $"stencil_ref_exports={SharpEmu.Libs.Gpu.Rendering.DepthTargetResolver.UnhonouredStencilExports}]";

    // FILTER_MODE (S# word 0 bits 30:29) Minimum or Maximum: the filter takes the smallest or largest of the texels it
    // weighs (a depth pyramid's downsample). A Metal sampler has no reduction mode, so it averages them instead. Only a
    // filter that weighs more than one texel differs: a point-sampled or integer view reads one texel either way.
    // Port: B4 metal-render-state (emulate in MSL from the 2x2 footprint, upstream SamplerStore.ReductionMode).
    private static void NoteSamplerReduction(in SamplerDescriptorWords words, bool integerView, bool weighsSeveralTexels)
    {
        if (integerView || !weighsSeveralTexels || words.FilterMode is not (1 or 2))
        {
            return;
        }

        Interlocked.Increment(ref _unhonouredSamplerReductions);
        MetalV2Diagnostics.WarnOnce(
            $"sampler-reduction:{words.FilterMode}",
            $"A sampler asks for the {(words.FilterMode == 1 ? "minimum" : "maximum")} of the texels it filters; Metal " +
            $"samplers average them: words={words[0]:X8},{words[1]:X8},{words[2]:X8},{words[3]:X8} (counted in unported.sampler_minmax).");
    }

    // The shared engine recognised a masked HTILE depth clear dispatch (RenderExecutor.DecodeMaskedHtileClear) and asks
    // the host to treat the depth image under that HTILE as cleared to depth. The dispatch itself still ran; Metal keeps
    // HTILE only for its clear state and does not update the depth image from it, so a later sample can read the depth
    // from before the clear. Port: B5 metal-images (upstream GuestImageCache.NoteMaskedHtileDepthClear).
    public void NoteMaskedHtileDepthClear(ulong address, ulong size, float depth)
    {
        Interlocked.Increment(ref _unhonouredMaskedHtileClears);
        MetalV2Diagnostics.WarnOnce(
            "masked-htile-clear",
            $"A masked HTILE depth clear (htile=0x{address:X16}+0x{size:X}, depth {depth}) is not applied to its depth image " +
            "on Metal (counted in unported.masked_htile_clears).");
    }
}
