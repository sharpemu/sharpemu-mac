// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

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

    // Whether a scope can resolve back: the scope may span only these sample counts and color texel sizes.
    internal static bool IsSupportedSampleCount(uint depthSamples) => depthSamples >= 2 && depthSamples <= MaxSamples &&
        (depthSamples & (depthSamples - 1)) == 0;
}
