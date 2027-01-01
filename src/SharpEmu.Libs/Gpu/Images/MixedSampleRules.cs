// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Libs.Gpu.Images;

// The backend-neutral half of upstream's MixedSampleColorResolver: whether a draw that pairs one-sample color attachments
// with a multisample depth attachment has to render its colors through temporaries of the depth sample count, and which
// depth sample counts such a scope can resolve back. The shared recorder asks these; the Vulkan backend's
// MixedSampleColorResolver (SharpEmu.Gpu.Vulkan.Images) records the passes.
internal static class MixedSampleRules
{
    // The resolve shaders unroll one step per sample.
    internal const uint MaxSamples = 16;

    // A draw is substituted when the device cannot mix the counts and the colors hold fewer samples than the depth.
    internal static bool NeedsSubstitution(bool supportsMixedAttachmentSamples, uint colorSamples, uint depthSamples) =>
        !supportsMixedAttachmentSamples && colorSamples != 0 && colorSamples < depthSamples;

    // The fewest and the most samples a draw's bound color targets hold; zeros when it binds none.
    internal static (uint Fewest, uint Most) ColorSampleRange(ReadOnlySpan<ColorTargetState> colors)
    {
        if (colors.IsEmpty)
        {
            return default;
        }

        uint fewest = uint.MaxValue, most = 0;
        foreach (ref readonly var color in colors)
        {
            fewest = Math.Min(fewest, color.Resolution.Samples);
            most = Math.Max(most, color.Resolution.Samples);
        }

        return (fewest, most);
    }

    // How many samples, from sample 0 on, write color sample 0 where they are covered, of a draw that rasterizes more samples
    // than its color targets hold. Color sample i takes the coverage of sample i alone (Vulkan's description of
    // VK_AMD_mixed_attachment_samples), or of the 2^DB_EQAA.OVERRASTERIZATION_AMOUNT samples of its group: drivers set that to
    // smooth lines with one color sample and sixteen of coverage.
    internal static uint CoverageSamples(ContextRegisters context, uint rasterSamples) =>
        Math.Min(1u << context.EnhancedQualityAntialiasing.OverRasterizationSamples, Math.Max(rasterSamples, 1));

    // Whether a draw into one-sample color targets leaves the same picture when it is rasterized at one sample against sample 0
    // of its depth target. Color sample 0 then takes the coverage of sample 0 alone, and nothing else about the draw is per
    // sample: it writes no depth or stencil, counts no samples, draws no alpha-to-mask coverage, and its pixel program, which
    // runs where any sample is covered, stores nothing.
    internal static bool SameAtOneSample(ContextRegisters context, in DrawState state) =>
        state.Depth.HasTarget && CoverageSamples(context, state.Depth.Target.Target.Samples) == 1 &&
        state.Depth.Target.State.IsReadOnly(state.Depth.Target.Target.Format) && !state.CountsSamples &&
        !context.ShaderInterface.AlphaToMask && !(state.PixelActive && state.Programs?.PixelInput.Stage.Program is { } program &&
            RenderExecutor.StageMayWriteMemory(program));

    // The sample counts a draw's scope is recorded with (RenderingState's fields of the same names), or null for color
    // targets with more samples than the depth target, which no host draws. The one rule for the draw itself
    // (RenderRecorder.AcquireAttachments) and for the pipeline started ahead of it (RenderExecutor.TryPredictRendering).
    //   fewest, most        the color targets' (ColorSampleRange)
    //   depth               the depth target's; zero when the draw binds none, or is drawn without it
    //   mixesAttachments    IRenderHost.SupportsMixedAttachmentSamples
    //   standsInForDepth    IRenderHost.SupportsMixedDepthSamples for that depth target and draw
    internal static ScopeSampleCounts? ScopeSamples(uint fewest, uint most, uint depth, bool mixesAttachments, bool standsInForDepth)
    {
        var mixedColors = fewest != most;
        var substituted = mixedColors ? fewest : 0;
        if (most == 0 || depth == 0 || most == depth || (most < depth && standsInForDepth && !mixedColors))
        {
            return new ScopeSampleCounts(most != 0 ? most : Math.Max(depth, 1), 0, substituted);
        }

        if (most > depth)
        {
            return null;
        }

        // Rasterized at the depth target's count. The color targets keep theirs where the device mixes them; elsewhere the
        // host draws through temporaries of the depth target's count and resolves them back.
        return mixesAttachments && !mixedColors
            ? new ScopeSampleCounts(depth, ColorSamples: most, SubstitutedColorSamples: 0)
            : new ScopeSampleCounts(depth, ColorSamples: 0, SubstitutedColorSamples: fewest);
    }

    internal readonly record struct ScopeSampleCounts(uint Samples, uint ColorSamples, uint SubstitutedColorSamples);

    // Whether a scope can resolve back: the scope may span only these sample counts and color texel sizes.
    internal static bool IsSupportedSampleCount(uint depthSamples) => depthSamples >= 2 && depthSamples <= MaxSamples &&
        (depthSamples & (depthSamples - 1)) == 0;
}
