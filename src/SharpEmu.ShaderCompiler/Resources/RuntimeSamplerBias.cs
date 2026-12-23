// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

/// <summary>
/// The S# LOD_BIAS as shader data. A program only knows that a sampler is biased (<see cref="SamplerResource.LodBiased"/>)
/// and reads by how much from <see cref="BindingLayout.SamplerBiasesDword"/>, one float per sampler of the program, which
/// the host writes from the S#s bound for each draw. Titles that scale their render size bias their material samplers by it,
/// so a bias in the program text built every material shader again at each new size.
/// </summary>
public static class RuntimeSamplerBias
{
    /// <summary>LOD_BIAS (word 2 bits 13:0), signed 6.8 fixed point; zero for a descriptor too short to hold one.</summary>
    public static int FixedPoint(ReadOnlySpan<uint> samplerWords) =>
        samplerWords.Length < 4 ? 0 : (int)(samplerWords[2] << 18) >> 18;

    internal static uint SlotCount(List<SamplerResource> samplers)
    {
        foreach (var sampler in samplers)
        {
            if (sampler.LodBiased)
            {
                return (uint)samplers.Count;
            }
        }

        return 0;
    }

    /// <summary>
    /// Writes the bias of every sampler; false, writing nothing, when the layout names more samplers than are bound, which
    /// is a program built from another plan.
    /// </summary>
    public static bool TryWrite(uint[] data, BindingLayout layout, IReadOnlyList<uint[]> samplerWords)
    {
        if (layout.SamplerBiasCount > (uint)samplerWords.Count)
        {
            return false;
        }

        for (var index = 0; index < layout.SamplerBiasCount; index++)
        {
            data[layout.SamplerBiasesDword + index] = BitConverter.SingleToUInt32Bits(FixedPoint(samplerWords[index]) / 256.0f);
        }

        return true;
    }
}
