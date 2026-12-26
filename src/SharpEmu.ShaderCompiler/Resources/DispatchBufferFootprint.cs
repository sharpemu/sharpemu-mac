// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

// Abstract execution of address calculations, never execution of guest memory. Loaded data is
// unknown. The result includes every path and lane, including paths disabled by a device count.
// Refusing a program or exhausting the analysis budget leaves its ordinary host count read intact.
public static partial class DispatchBufferFootprint
{
    public readonly record struct Span(ulong Base, ulong Size);
    public sealed record Dispatch(uint GroupsX, uint GroupsY, uint GroupsZ,
        uint ThreadsX, uint ThreadsY, uint ThreadsZ, uint WaveSize, int ThreadIdCount,
        Gen5ComputeSystemRegisters Registers);

    /// <param name="refinedReciprocal">V_RCP_IFLAG_F32 is what the translators emit for it (FloatResults), not any result
    /// Vulkan's OpFDiv allows.</param>
    public static bool TryEvaluate(Gen5ShaderProgram program, IReadOnlyList<uint> userData, uint userDataBase,
        Dispatch dispatch, IReadOnlySet<uint> accesses, out Dictionary<uint, Span> spans, bool refinedReciprocal = false)
    {
        spans = [];
        if (!Analysis.Supports(dispatch) || Analysis.TryCreate(program, userDataBase, userData.Count, accesses) is not { } analysis)
        {
            return false;
        }

        var bounds = new Dictionary<uint, Analysis.Bound>();
        if (!analysis.TryEvaluate(userData, dispatch, refinedReciprocal, Analysis.MaxSteps, bounds, out _))
        {
            return false;
        }

        foreach (var (pc, bound) in bounds)
        {
            if (!bound.TryResolve(userData, out var span))
            {
                return false;
            }

            spans.Add(pc, span);
        }

        return true;
    }

    private enum FloatOperation : byte { FromUnsigned, Reciprocal, Multiply, ToUnsigned }

    private static bool FloatResults(FloatOperation operation, Word a, Word b, bool refinedReciprocal, out uint first, out uint last)
    {
        first = last = 0;
        if (!a.Exact) return false;
        if (operation == FloatOperation.ToUnsigned)
        {
            var value = BitConverter.UInt32BitsToSingle(a.Min);
            first = last = float.IsNaN(value) || value <= 0 ? 0 : value >= 4294967296d ? uint.MaxValue : (uint)value;
            return true;
        }
        if (operation == FloatOperation.FromUnsigned)
        {
            // Exact integer conversion needs no floating-point rounding-mode assumptions.
            var converted = (float)a.Min;
            if ((double)converted != a.Min) return false;
            first = last = BitConverter.SingleToUInt32Bits(converted);
            return true;
        }
        var left = BitConverter.UInt32BitsToSingle(a.Min);
        if (!float.IsNormal(left) || left <= 0) return false;
        double exact;
        uint radius;
        if (operation == FloatOperation.Reciprocal)
        {
            if (left < Math.ScaleB(1, -126) || left > Math.ScaleB(1, 126)) return false;
            exact = 1d / left;
            // Vulkan OpFDiv permits 2.5 ULP. Eight adjacent representations also cover a binade boundary.
            // Both translators follow the division with one fma Newton step (Gen5MslTranslator.EmitIntegerReciprocal,
            // Gen5SpirvTranslator's V_RCP_IFLAG_F32), which squares its relative error d: the step rounds (1/x)(1 - d^2),
            // and d^2 < 2^-40. A power of two has an exact reciprocal, far nearer than any other value, so the result is
            // that one; any other reciprocal comes out as one of the two values around it. The eight steps let the estimate
            // of an integer division by a power of two pass the true quotient, which its unsigned corrections turn into a
            // wild index: a merge sort's pass over a stride of 4 was refused for it, and its count read from memory.
            radius = !refinedReciprocal ? 8u : BitConverter.SingleToUInt32Bits(left) << 9 == 0 ? 0u : 1u;
        }
        else
        {
            if (!b.Exact) return false;
            var right = BitConverter.UInt32BitsToSingle(b.Min);
            if (!float.IsNormal(right) || right <= 0) return false;
            exact = (double)left * right;
            radius = 1; // Both directed and nearest rounding of the exact 48-bit product.
        }
        var center = BitConverter.SingleToUInt32Bits((float)exact);
        if (center < 0x00800000 + radius || center >= 0x7F800000 - radius) return false;
        first = center - radius;
        last = center + radius;
        return true;
    }
}
