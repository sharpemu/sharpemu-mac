// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;

namespace SharpEmu.ShaderCompiler;

// The per-vertex and per-primitive outputs a mesh program writes beyond its position and parameters, read from
// its POS1-POS3 exports and SPI_SHADER_POS_FORMAT/PA_CL_VS_OUT_CNTL (ShaderCompileRequest.PositionExportControl).
// Backend independent: the shared engine sizes the mesh output memory from it and a translator that emits mesh
// programs declares exactly these outputs.
public readonly record struct MeshAuxiliaryOutputs(bool Layer, bool PointSize, uint ClipDistances, uint CullDistances)
{
    // Point size takes one vertex location; clip and cull distances take one per four scalars each.
    public int VertexLocations => (PointSize ? 1 : 0) + (int)((ClipDistances + 3) / 4) + (int)((CullDistances + 3) / 4);

    public static MeshAuxiliaryOutputs Describe(ShaderCompileRequest request)
    {
        var layer = false;
        var pointSize = false;
        var clip = 0u;
        var cull = 0u;
        foreach (var instruction in request.Program.Instructions)
        {
            if (instruction.Control is not Gen5ExportControl { Target: >= 13 and < 16 } export) continue;
            for (var component = 0u; component < 4; component++)
            {
                if ((export.EnableMask & (1u << (int)component)) == 0) continue;
                var output = DecodePositionExport(request.PositionExportControl, export.Target - 12, component);
                layer |= output.Layer;
                pointSize |= output.PointSize;
                if (output.ClipDistance != uint.MaxValue) clip = Math.Max(clip, output.ClipDistance + 1);
                if (output.CullDistance != uint.MaxValue) cull = Math.Max(cull, output.CullDistance + 1);
            }
        }
        return new(layer, pointSize, clip, cull);
    }

    public readonly record struct PositionExportComponent(uint ClipDistance, uint CullDistance, bool PointSize, bool Layer, bool Viewport);

    // One component of POS<positionIndex>. VS_OUT_MISC_VEC_ENA, VS_OUT_CCDIST0_VEC_ENA and VS_OUT_CCDIST1_VEC_ENA
    // (bits 21-23) pack the enabled vectors into POS1 onwards in that order. Unused fields are uint.MaxValue/false.
    public static PositionExportComponent DecodePositionExport(uint control, uint positionIndex, uint component)
    {
        var none = new PositionExportComponent(uint.MaxValue, uint.MaxValue, false, false, false);
        if (positionIndex == 0 || component >= 4) return none;
        var slot = positionIndex - 1;
        var vector = 3u;
        for (var index = 0u; index < 3; index++)
        {
            if ((control & (1u << (int)(21 + index))) == 0) continue;
            if (slot == 0)
            {
                vector = index;
                break;
            }
            slot--;
        }
        if (vector == 3) return none;
        if (vector == 0)
        {
            // The misc vector: point size in x (USE_VTX_POINT_SIZE, bit 16), the render target array index and
            // the viewport index share z (bits 18 and 19).
            return new(uint.MaxValue, uint.MaxValue,
                component == 0 && (control & (1u << 16)) != 0,
                component == 2 && (control & (1u << 18)) != 0,
                component == 2 && (control & (1u << 19)) != 0);
        }
        var scalar = (vector - 1) * 4 + component;
        var lower = scalar == 0 ? 0u : (1u << (int)scalar) - 1u;
        var clip = control & 0xffu;
        var cull = (control >> 8) & 0xffu;
        return new(
            (clip & (1u << (int)scalar)) != 0 ? (uint)BitOperations.PopCount(clip & lower) : uint.MaxValue,
            (cull & (1u << (int)scalar)) != 0 ? (uint)BitOperations.PopCount(cull & lower) : uint.MaxValue,
            false, false, false);
    }
}
