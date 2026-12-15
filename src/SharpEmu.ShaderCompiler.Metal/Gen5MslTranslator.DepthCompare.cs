// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal;

// Run-time depth compare (RuntimeDepthCompare, upstream #1210), the MSL twin of Gen5SpirvTranslator's
// EmulatedDepthCompare, CompareColorAtZeroLod and the compare-pair view select in TryEmitImage.
//
// An image whose EmulatedCompareFunction is RuntimeDepthCompare.SamplerFunction (8) is compared in the shader with
// the function of the S# bound at draw time, which the host writes into the shader data (RuntimeDepthCompare.Write):
// - CompareSamplers (BindingLayout.CompareSamplersDword, CompareSamplerCount entries, 8 per dword, 4 bits each):
//   bits 0..2 the S# DEPTH_COMPARE_FUNC, bit 3 set when the S# filters bilinear in both XY directions with
//   normalized coordinates. The entry of an access is its memory record's dense sampler (MemoryAccessInfo.Sampler).
// - CompareImages (BindingLayout.CompareImagesDword, CompareImageCount bits, 32 per dword): for an image with a
//   colour twin (ImageResource.ColorCompareView), bit set when the bound T# has no depth-equivalent format
//   (RuntimeDepthCompare.UsesColor), so the access reads the colour twin; clear reads the native depth view.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        // The dense sampler of the image access TryResolveLayoutImage resolved last (its memory record's Sampler,
        // the plan's S# index RuntimeDepthCompare.Write packs), or -1 when the access has none.
        private int _compareSampler = -1;

        // The four-bit CompareSamplers entry of the resolved access, shifted to bits 0..3 (the caller masks).
        private bool TryRuntimeCompareWord(out string word, out string error)
        {
            word = string.Empty;
            var layout = _request.Bindings;
            if (_compareSampler < 0 || (uint)_compareSampler >= layout.CompareSamplerCount)
            {
                error = $"a run-time depth compare reads sampler {_compareSampler}, but the layout has " +
                    $"{layout.CompareSamplerCount} compare sampler entries";
                return false;
            }

            var sampler = (uint)_compareSampler;
            word = Temp("uint", $"{ShaderDataDword(layout.CompareSamplersDword + sampler / 8)} >> {sampler % 8 * 4}u");
            error = string.Empty;
            return true;
        }

        // "reference <function> texel" for the function in bits 0..2 of a CompareSamplers entry. Each bit of the
        // mask names a function in VkCompareOp/MTLCompareFunction order; an unordered pair (a NaN) passes only
        // NOT_EQUAL and ALWAYS, as the literal forms do.
        private static string RuntimeCompareExpression(string word, string reference, string texel) =>
            $"((select(select(select(0xA0u, 0xF0u, {reference} > {texel}), 0xCCu, {reference} == {texel}), 0xAAu, " +
            $"{reference} < {texel}) >> ({word} & 7u)) & 1u) != 0u";

        // SAMPLE_C_LZ of a colour view through a run-time function: a bilinear S# over a single exposed level
        // tests each of the four footprint texels and blends the verdicts with the bilinear weights (the PCF a
        // depth sampler does), anything else compares the filtered first channel. Emits the declaration of the
        // verdict and the gather branch, then opens the else branch the caller fills with the filtered sample
        // and closes after assigning the verdict.
        private string BeginBilinearCompareAtZeroLod(
            string texture,
            string samplerName,
            string coordinates,
            string layerArgument,
            string offsetArgument,
            string reference,
            string word)
        {
            var verdict = Temp("float", "0.0f");
            Line($"if (({word} & 8u) != 0u && {texture}.get_num_mip_levels() == 1u)");
            Line("{");
            _indent++;
            var offset = offsetArgument.Length == 0 ? ", int2(0)" : offsetArgument;
            var gathered = Temp("float4", $"{texture}.gather({samplerName}, {coordinates}{layerArgument}{offset}, component::x)");
            var size = Temp("float2", $"float2((float){texture}.get_width(0), (float){texture}.get_height(0))");
            var weight = Temp("float2", $"fract({coordinates} * {size} - 0.5f)");
            var taps = Enumerable.Range(0, 4)
                .Select(texel => Temp("float", $"({RuntimeCompareExpression(word, reference, $"{gathered}[{texel}]")}) ? 1.0f : 0.0f"))
                .ToArray();
            // Gather orders the lower row as w, z and the upper row as x, y.
            Line($"{verdict} = mix(mix({taps[3]}, {taps[2]}, {weight}.x), mix({taps[0]}, {taps[1]}, {weight}.x), {weight}.y);");
            _indent--;
            Line("}");
            Line("else");
            Line("{");
            _indent++;
            return verdict;
        }

        private void EndBilinearCompareAtZeroLod(string verdict, string passes)
        {
            Line($"{verdict} = {passes} ? 1.0f : 0.0f;");
            _indent--;
            Line("}");
        }

        // An access to the native view of a compare pair reads the view the bound T# selects (CompareImages): the
        // colour twin for a colour format, the native depth view otherwise. The host binds the unused view as null.
        private bool TryEmitCompareViewPair(Gen5ShaderInstruction instruction, Gen5ImageControl image, out bool emitted, out string error)
        {
            emitted = false;
            error = string.Empty;
            var request = _request;
            var info = request.Resources.Info;
            if (!request.Memory.TryGetIndex(MemoryPc(instruction.Pc), 0, out var memoryIndex))
            {
                return false;
            }

            var view = request.Memory[memoryIndex].Resource;
            if (view >= (uint)info.Images.Count || info.Images[(int)view].ColorCompareView is not (>= 0 and var color))
            {
                return false;
            }

            if (color >= info.Images.Count || view >= request.Bindings.CompareImageCount)
            {
                error = $"compare pair {view}/{color} has no CompareImages bit (layout has {request.Bindings.CompareImageCount})";
                return true;
            }

            var mask = Temp("uint", ShaderDataDword(request.Bindings.CompareImagesDword + view / 32));
            Line($"if (({mask} & {1u << (int)(view % 32)}u) != 0u)");
            var failure = string.Empty;
            if (EmitView(color))
            {
                Line("else");
                emitted = EmitView((int)view);
            }

            error = failure;
            return true;

            bool EmitView(int selected)
            {
                string error;
                Line("{");
                _indent++;
                var success =
                    TryResolveLayoutImage(instruction, image, out var texture, out var samplerName, out var imageClass, out var dstSelect,
                        out var mipLevel, out var compareFunction, out var packedFormat, out var samplerInfo, out error, out var resourceIndex,
                        compareView: selected) &&
                    EmitImageOperation(instruction, image, texture, samplerName, imageClass, dstSelect, mipLevel, compareFunction,
                        packedFormat, samplerInfo, resourceIndex, out error);
                _indent--;
                Line("}");
                failure = error;
                return success;
            }
        }
    }
}
