// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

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

    // Whether a scope can resolve back: the scope may span only these sample counts and color texel sizes.
    internal static bool IsSupportedSampleCount(uint depthSamples) => depthSamples >= 2 && depthSamples <= MaxSamples &&
        (depthSamples & (depthSamples - 1)) == 0;
}
