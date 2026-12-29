// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

/// <summary>
/// The S# LOD_BIAS as shader data. A program only knows that a sampler is biased (<see cref="SamplerResource.LodBias"/>)
/// and reads by how much from <see cref="BindingLayout.SamplerBiasesDword"/>, which the host writes from the S#s bound for
/// each draw. Titles that scale their render size bias their material samplers by it, so a bias in the program text built
/// every material shader again at each new size.
/// </summary>
public static class RuntimeSamplerBias
{
    /// <summary>
    /// The whole bias in signed fixed point with 8 fraction bits: LOD_BIAS (word 2 bits 13:0, signed 6.8) and LOD_BIAS_SEC
    /// (bits 19:14, signed 2.4), which is added to it. A texture can scale the second down; it counts in full here, as
    /// upstream does (5f2787d6b). Zero for a descriptor too short to hold one.
    /// </summary>
    public static int FixedPoint(ReadOnlySpan<uint> samplerWords) =>
        samplerWords.Length < 4 ? 0 : ((int)(samplerWords[2] << 18) >> 18) + ((int)(samplerWords[2] << 12) >> 26) * 16;

    internal static uint DwordCount(uint slots) => (slots + 1) / 2;

    // One slot per sampler up to the last biased one: the shader data can be push data, which is short.
    internal static uint SlotCount(List<SamplerResource> samplers)
    {
        for (var index = samplers.Count; index > 0; index--)
        {
            if (samplers[index - 1].LodBias != 0)
            {
                return (uint)index;
            }
        }

        return 0;
    }

    /// <summary>
    /// Writes the bias of each sampler with a slot, over whatever the words held; false, writing nothing, when the layout
    /// names more samplers than are bound, which is a program built from another plan.
    /// </summary>
    public static bool TryWrite(uint[] data, BindingLayout layout, IReadOnlyList<uint[]> samplerWords)
    {
        if (layout.SamplerBiasCount > (uint)samplerWords.Count)
        {
            return false;
        }

        var first = layout.SamplerBiasesDword();
        for (var index = 0; index < layout.SamplerBiasCount; index++)
        {
            var bias = (uint)(ushort)FixedPoint(samplerWords[index]);
            data[first + index / 2] = index % 2 == 0 ? bias : data[first + index / 2] | bias << 16;
        }

        return true;
    }
}
