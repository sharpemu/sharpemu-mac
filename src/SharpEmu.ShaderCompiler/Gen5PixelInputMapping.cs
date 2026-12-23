// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler;

public static class Gen5PixelInputMapping
{
    // SPI_PS_INPUT_CNTL_n. OFFSET is 6 bits, and bit 5 has two meanings. Without FLAT_SHADE no parameter export feeds the
    // slot, which reads its DEFAULT_VAL instead (0000, 0001, 1110 or 1111). With FLAT_SHADE the parameter the low bits name
    // is read in passthrough mode, one value per vertex, which is how a custom-interpolated input is set up.
    // sceAgcCreateInterpolantMapping writes both, the first for an input the vertex stage does not export, and so does Mesa
    // (offset_to_ps_input).
    private const uint DefaultBit = 1u << 5;
    private const uint HalfInterpolationBit = 1u << 19;
    private const uint SecondDefaultBit = 1u << 20;
    private const uint BothHalvesValid = 3u << 24;

    /// <summary>
    /// The bits of an input slot's 32-bit channel that come from DEFAULT_VAL rather than from the parameter it names,
    /// and their value. A slot of two halves (FP16_INTERP_MODE with ATTR0_VALID and ATTR1_VALID) has one default per half.
    /// </summary>
    public static (uint Mask, uint Bits) DefaultChannel(uint control, uint channel)
    {
        uint On(int field) => (control >> (channel == 3 ? field : field + 1)) & 1u;
        if ((control & FlatShadeBit) != 0)
        {
            return (0, 0);
        }

        var low = (control & DefaultBit) != 0;
        if ((control & HalfInterpolationBit) == 0)
        {
            return low ? (uint.MaxValue, On(8) * 0x3F800000u) : (0, 0);
        }

        var high = (control & BothHalvesValid) == BothHalvesValid ? (control & SecondDefaultBit) != 0 : low;
        return ((low ? 0xFFFFu : 0u) | (high ? 0xFFFF0000u : 0u),
            (low ? On(8) * 0x3C00u : 0u) | (high ? On(21) * 0x3C000000u : 0u));
    }

    /// <summary>Whether a slot reads no parameter at all.</summary>
    public static bool ReadsOnlyDefaults(uint control) => DefaultChannel(control, 0).Mask == uint.MaxValue;

    public static uint PackedLocations(Gen5ShaderProgram program, ReadOnlySpan<uint> controls)
    {
        // Runs on every draw's pixel resolve: the program keeps the attributes its f16 interpolations read, so this
        // neither allocates nor scans the program.
        var mask = 0u;
        var high = program.HighHalfInterpolationAttributes;
        for (var attributes = program.HalfInterpolationAttributes; attributes != 0; attributes &= attributes - 1)
        {
            var attribute = (uint)System.Numerics.BitOperations.TrailingZeroCount(attributes);
            var control = attribute < (uint)controls.Length ? controls[(int)attribute] : attribute;
            if (ReadsOnlyDefaults(control))
            {
                continue;
            }

            // SPI_PS_INPUT_CNTL.FP16_INTERP_MODE interprets each exported dword as two halves.
            if ((high & (1ul << (int)attribute)) != 0 || (control & (1u << 19)) != 0)
                mask |= 1u << (int)(control & 0x1Fu);
        }
        return mask;
    }

    public static bool IsHalfInterpolation(string opcode) =>
        opcode is "VInterpP1llF16" or "VInterpP1lvF16" or "VInterpP2F16";

    public static uint[] ResolveLocations(
        ReadOnlySpan<uint> controls,
        ReadOnlySpan<uint> activeInputs)
    {
        var locations = new uint[activeInputs.Length];
        ResolveLocations(controls, activeInputs, locations);
        return locations;
    }

    // Fills `locations` (one slot per active input) without allocating.
    public static void ResolveLocations(
        ReadOnlySpan<uint> controls,
        ReadOnlySpan<uint> activeInputs,
        Span<uint> locations)
    {
        Span<bool> usedLocations = stackalloc bool[32];

        for (var index = 0; index < activeInputs.Length; index++)
        {
            var input = activeInputs[index];
            var location = input < (uint)controls.Length
                ? controls[(int)input] & 0x1Fu
                : input;
            if (location < 32u && usedLocations[(int)location])
            {
                location = input;
                while (location < 32u && usedLocations[(int)location])
                {
                    location++;
                }

                if (location >= 32u)
                {
                    throw new InvalidOperationException(
                        "pixel input locations exceed the hardware interface limit");
                }
            }

            locations[index] = location;
            if (location < 32u)
            {
                usedLocations[(int)location] = true;
            }
        }
    }

    /// <summary>
    /// Whether what a pixel program computes can depend on which vertex of its primitive comes first: it reads an input
    /// slot that is flat (SPI_PS_INPUT_CNTL.FLAT_SHADE, a packed or f16 slot, a slot read through V_INTERP_MOV, which a
    /// translator declares flat when it reads only P0) or per vertex (a custom-interpolated slot, V_INTERP_MOV P10/P20,
    /// an f16 interpolation or modified I/J, whose vertex values and barycentrics follow the vertex order). A program
    /// that reads only plain V_INTERP_P1/P2 slots interpolates the same value in any vertex order. A superset of the
    /// slots the Metal translator declares flat or per vertex (Gen5MslTranslator.ClassifyPixelInputs, NeedsVertexValues).
    /// </summary>
    public static bool ReadsVertexOrder(Gen5ShaderProgram program, ReadOnlySpan<uint> controls, uint customInterpolationMask)
    {
        var packed = program.HalfInterpolationAttributes != 0 ? PackedLocations(program, controls) : 0u;
        var instructions = program.Instructions;
        for (var index = 0; index < instructions.Count; index++)
        {
            var instruction = instructions[index];
            if (instruction.Control is not Gen5InterpolationControl control)
            {
                continue;
            }

            // An attribute past the 32 slots has no control word; treat it as order-dependent rather than guess.
            if (control.Attribute >= 32u)
            {
                return true;
            }

            var attribute = (int)control.Attribute;
            var slot = attribute < controls.Length ? controls[attribute] : (uint)attribute;
            if (ReadsOnlyDefaults(slot))
            {
                continue;
            }

            if ((slot & FlatShadeBit) != 0 || (customInterpolationMask & (1u << attribute)) != 0 ||
                (packed & (1u << (int)(slot & 0x1Fu))) != 0 ||
                instruction.Opcode == "VInterpMovF32" || IsHalfInterpolation(instruction.Opcode) ||
                control.Modifiers is { } modifiers && ((modifiers.AbsoluteMask | modifiers.NegateMask) & 0x6u) != 0)
            {
                return true;
            }
        }

        return false;
    }

    // SPI_PS_INPUT_CNTL_n.FLAT_SHADE.
    private const uint FlatShadeBit = 1u << 10;

    /// <summary>
    /// The parameter exports (SPI_PS_INPUT_CNTL.OFFSET, one bit each) whose three vertex
    /// values a pixel program reads: an input slot it reads with V_INTERP_MOV P10/P20, an
    /// f16 interpolation or modified I/J needs every vertex of the primitive, unlike one it
    /// reads only through P0 (the provoking vertex, which a flat input gives).
    /// </summary>
    public static uint PerVertexParameterMask(Gen5ShaderProgram program, ReadOnlySpan<uint> controls)
    {
        Span<bool> needsVertices = stackalloc bool[32];
        Span<bool> otherThanP0 = stackalloc bool[32];
        // Indexed: foreach over the interface boxed the list's enumerator on every draw.
        var instructions = program.Instructions;
        for (var index = 0; index < instructions.Count; index++)
        {
            var instruction = instructions[index];
            if (instruction.Control is not Gen5InterpolationControl control || control.Attribute >= 32u)
            {
                continue;
            }

            var attribute = (int)control.Attribute;
            if (instruction.Opcode is "VInterpMovF32" or "VInterpP1llF16" or "VInterpP1lvF16" or "VInterpP2F16" ||
                control.Modifiers is { } modifiers && ((modifiers.AbsoluteMask | modifiers.NegateMask) & 0x6u) != 0)
            {
                needsVertices[attribute] = true;
            }

            if (instruction.Opcode != "VInterpMovF32" || control.Parameter != ProvokingVertexParameter)
            {
                otherThanP0[attribute] = true;
            }
        }

        var mask = 0u;
        for (var attribute = 0; attribute < 32; attribute++)
        {
            var control = attribute < controls.Length ? controls[attribute] : (uint)attribute;
            if (needsVertices[attribute] && otherThanP0[attribute] && !ReadsOnlyDefaults(control))
            {
                mask |= 1u << (int)(control & 0x1Fu);
            }
        }

        return mask;
    }

    // V_INTERP_MOV's P0 selector.
    private const uint ProvokingVertexParameter = 2;
}
