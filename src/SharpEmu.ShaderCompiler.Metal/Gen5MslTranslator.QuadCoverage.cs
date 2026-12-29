// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;

namespace SharpEmu.ShaderCompiler.Metal;

// The draw's quad mask (PA_SC_AA_MASK, BindingLayout.UsesQuadCoverage, upstream 6bf91ac0b): the rasterizer leaves out samples
// by the pixel's place in its 2x2 quad. Metal has no such mask, so the program drops them itself: a pixel left no sample is a
// helper of its quad from the start. An early discard_fragment does that: the fragment runs on, for its neighbours'
// derivatives, and nothing it writes afterwards lands (color, depth, buffers, textures, atomics; measured on an M4,
// macOS 27). simd_is_helper_thread() stays false for it all the same, so the program asks HelperThread.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        private const string QuadSamples = "sharpemu_quad_samples";
        private const string DroppedPixel = "sharpemu_quad_dropped";

        private bool WritesSampleMask => _pixelSampleMaskExport || _request.PixelQuadSamples;

        // Whether the pixel thread's memory accesses have no effect.
        private string HelperThread =>
            _request.Bindings.UsesQuadCoverage ? $"(simd_is_helper_thread() || {DroppedPixel})" : "simd_is_helper_thread()";

        // Whole window coordinates start at the target's origin, which is the guest's too when its window offset is even.
        private void EmitQuadCoverage(StringBuilder source)
        {
            if (!_request.Bindings.UsesQuadCoverage)
            {
                return;
            }

            const string position = "sharpemu_in.sharpemu_frag_coord";
            source.AppendLine(
                $"    const uint {QuadSamples} = ({ShaderDataDword(_request.Bindings.QuadCoverageDword())} >> " +
                $"(((uint({position}.x) & 1u) | ((uint({position}.y) & 1u) << 1)) * 8u)) & 0xFFu;");
            source.AppendLine($"    const bool {DroppedPixel} = {QuadSamples} == 0u;");
            source.AppendLine($"    if ({DroppedPixel}) discard_fragment();");
        }
    }
}
