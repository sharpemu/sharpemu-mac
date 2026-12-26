// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Primitive shaders of an instanced draw, sized the way compiled ones are: the subgroup's vertex and primitive counts
/// come from the merged group info (s2) and go to GS_ALLOC_REQ, so a program exports what its subgroup was given.
/// </summary>
/// <remarks>
/// Instance i covers column i of an 8 x 8 grid over the target, and vertex 4r + k is corner k of the cell in row r of it.
/// param0 is (i, r, 0, 1), or (i, the GS primitive id, 0, 1) with a GS half.
/// </remarks>
internal static class Gen5NggInstanceFixtures
{
    public const uint Columns = 8;
    private const float CellSize = 2.0f / Columns;
    private const uint EsRecordBytes = 16;
    private const uint GsOutputOffset = 64 * EsRecordBytes;

    /// <summary>Two waves of 32, 21 triangles over 63 vertices.</summary>
    public static Gen5NggStageInfo Wave32StageInfo { get; } =
        Gen5NggFixtures.StageInfo with { PrimitivesPerSubgroup = 21, PrimitiveGroupSize = 21 };

    /// <summary>A GS half that emits one triangle for each input primitive.</summary>
    public static Gen5NggStageInfo GeometryStageInfo { get; } = Gen5NggFixtures.StageInfo with
    {
        PrimitivesPerSubgroup = 64,
        PrimitiveGroupSize = 64,
        GeometryVerticesOut = 3,
        LocalDataShareBytes = 4096,
    };

    /// <summary>No GS half: each primitive lane exports the vertices v0/v1 name, or v0 as it is with
    /// <paramref name="passthrough"/>.</summary>
    public static Gen5ShaderProgram Cells(bool passthrough = false)
    {
        var program = new Builder();
        // Only a program that uses LDS runs as a subgroup.
        program.Ds("DsWriteB32", 0, [V(11), V(10)], []);
        program.Corner();
        program.Vop2("VMovB32", [Inline(0)], V(18), vop1: true);
        program.Vop2("VMovB32", [F(1)], V(19), vop1: true);
        program.Sop2("SBfeU32", S(2), Literal(Gen5NggExports.GroupVertexCountShift | (9u << 16)), S(21));
        program.Sop2("SBfeU32", S(2), Literal(Gen5NggExports.GroupPrimitiveCountShift | (9u << 16)), S(20));
        program.Allocate();
        program.Export(Gen5NggExports.FirstPositionTarget, V(16), V(17), V(18), V(19));
        program.Export(Gen5NggExports.FirstParameterTarget, V(14), V(15), V(18), V(19));
        if (!passthrough)
        {
            program.Vop2("VLshrrevB32", [Inline(2), V(Gen5NggExports.GsVertexOffset01Register)], V(30));
            program.Vop2("VAndB32", [Literal(0x3FFF), V(30)], V(30));
            program.Vop2("VLshrrevB32", [Inline(18), V(Gen5NggExports.GsVertexOffset01Register)], V(31));
            program.Vop2("VLshlrevB32", [Inline(Gen5NggExports.PrimitiveIndexStride), V(31)], V(31));
            program.Vop2("VLshrrevB32", [Inline(2), V(Gen5NggExports.GsVertexOffset23Register)], V(32));
            program.Vop2("VLshlrevB32", [Inline(2 * Gen5NggExports.PrimitiveIndexStride), V(32)], V(32));
            program.Vop2("VOrB32", [V(31), V(30)], V(22));
            program.Vop2("VOrB32", [V(32), V(22)], V(22));
        }

        program.ExportPrimitive(V(passthrough ? Gen5NggExports.GsVertexOffset01Register : 22));
        return program.End();
    }

    /// <summary>
    /// A fused program: the ES half leaves its vertices in LDS, the GS half reads the ones its lane's offsets name and
    /// emits their triangle, or with <paramref name="points"/> the triangle in the lower left of the point's cell.
    /// </summary>
    public static Gen5ShaderProgram GeometryCells(bool points)
    {
        var program = new Builder();
        var all = new Gen5Operand(Gen5OperandKind.EncodedConstant, 193);
        // v11 = the lane in the subgroup.
        program.Add("VMbcntLoU32B32", Gen5ShaderEncoding.Vop3, [all, Inline(0)], [V(10)]);
        program.Sop2("SBfeU32", S(Gen5NggExports.MergedWaveInfoRegister), Literal(Gen5NggExports.MergedWaveSubgroupIdShift | (4u << 16)), S(20));
        program.Add("VLshlAddU32", Gen5ShaderEncoding.Vop3, [S(20), Inline(5), V(10)], [V(11)]);
        program.Corner();
        program.Vop2("VLshlrevB32", [Inline(4), V(11)], V(12));
        for (uint word = 0; word < 3; word++)
        {
            program.Ds("DsWriteB32", word * 4, [V(12), V(word == 2 ? 14 : 16 + word)], []);
        }

        program.Add("SBarrier", Gen5ShaderEncoding.Sopp, [], []);

        // Lane n's triangle is output vertices 3n .. 3n + 2.
        program.Vop2("VLshlrevB32", [Inline(5), V(11)], V(13));
        program.Vop2("VAddI32", [V(12), V(13)], V(13));
        program.Vop2("VCvtF32U32", [V(Gen5NggExports.GsPrimitiveIdRegister)], V(35), vop1: true);
        for (uint corner = 0; corner < 3; corner++)
        {
            var register = corner == 2 && !points ? Gen5NggExports.GsVertexOffset23Register : Gen5NggExports.GsVertexOffset01Register;
            // The offsets count dwords of the ESGS ring.
            program.Vop2(corner == 1 && !points ? "VLshrrevB32" : "VAndB32", [corner == 1 && !points ? Inline(16) : Literal(0xFFFF), V(register)], V(30));
            program.Vop2("VLshlrevB32", [Inline(2), V(30)], V(30));
            for (uint word = 0; word < 3; word++)
            {
                program.Ds("DsReadB32", word * 4, [V(30)], [V(31 + word)]);
            }

            if (points && corner != 0)
            {
                program.Vop2("VAddF32", [F(CellSize), V(30 + corner)], V(30 + corner));
            }

            for (uint word = 0; word < 4; word++)
            {
                program.Ds("DsWriteB32", GsOutputOffset + (corner * EsRecordBytes) + (word * 4), [V(13), V(word == 3 ? 35 : 31 + word)], []);
            }
        }

        program.Add("SBarrier", Gen5ShaderEncoding.Sopp, [], []);
        program.Sop2("SBfeU32", S(2), Literal(Gen5NggExports.GroupPrimitiveCountShift | (9u << 16)), S(20));
        program.Sop2("SAddI32", S(20), S(20), S(21));
        program.Sop2("SAddI32", S(21), S(20), S(21));
        program.Allocate();
        for (uint word = 0; word < 4; word++)
        {
            program.Ds("DsReadB32", GsOutputOffset + (word * 4), [V(12)], [V(36 + word)]);
        }

        program.Vop2("VMovB32", [Inline(0)], V(18), vop1: true);
        program.Vop2("VMovB32", [F(1)], V(19), vop1: true);
        program.Export(Gen5NggExports.FirstPositionTarget, V(36), V(37), V(18), V(19));
        program.Export(Gen5NggExports.FirstParameterTarget, V(38), V(39), V(18), V(19));
        program.Vop2("VLshlrevB32", [Inline(1), V(11)], V(22));
        program.Vop2("VAddI32", [V(11), V(22)], V(22));
        // 3n | (3n + 1) << 10 | (3n + 2) << 20
        program.Add("VMulLoU32", Gen5ShaderEncoding.Vop3, [V(22), Literal(1u | (1u << 10) | (1u << 20))], [V(22)]);
        program.Vop2("VAddI32", [Literal((1u << 10) | (2u << 20)), V(22)], V(22));
        program.ExportPrimitive(V(22));
        return program.End();
    }

    private static Gen5Operand V(uint index) => Gen5Operand.Vector(index);

    private static Gen5Operand S(uint index) => Gen5Operand.Scalar(index);

    private static Gen5Operand Literal(uint value) => new(Gen5OperandKind.LiteralConstant, value);

    private static Gen5Operand Inline(uint value) => new(Gen5OperandKind.EncodedConstant, 128 + value);

    private static Gen5Operand F(float value) => Literal(BitConverter.SingleToUInt32Bits(value));

    private sealed class Builder
    {
        private readonly List<Gen5ShaderInstruction> _instructions = [];

        public void Add(string opcode, Gen5ShaderEncoding encoding, Gen5Operand[] sources, Gen5Operand[] destinations,
            Gen5InstructionControl? control = null, uint word = 0) =>
            _instructions.Add(new Gen5ShaderInstruction(
                (uint)_instructions.Count * 4, encoding, opcode, [word], sources, destinations, control));

        public void Vop2(string opcode, Gen5Operand[] sources, Gen5Operand destination, bool vop1 = false) =>
            Add(opcode, vop1 ? Gen5ShaderEncoding.Vop1 : Gen5ShaderEncoding.Vop2, sources, [destination]);

        public void Sop2(string opcode, Gen5Operand first, Gen5Operand second, Gen5Operand destination) =>
            Add(opcode, Gen5ShaderEncoding.Sop2, [first, second], [destination]);

        public void Ds(string opcode, uint offset, Gen5Operand[] sources, Gen5Operand[] destinations) =>
            Add(opcode, Gen5ShaderEncoding.Ds, sources, destinations, new Gen5DataShareControl(offset & 0xFF, offset >> 8, false));

        /// <summary>v16/v17 = the lane's vertex in clip space, v14 = its instance and v15 = its row, both as floats.</summary>
        public void Corner()
        {
            var (index, instance) = (V(Gen5NggExports.EsVertexIndexRegister), V(Gen5NggExports.EsInstanceIndexRegister));
            Vop2("VAndB32", [Inline(1), index], V(16));
            Vop2("VAddI32", [instance, V(16)], V(16));
            Vop2("VLshrrevB32", [Inline(1), index], V(17));
            Vop2("VAndB32", [Inline(1), V(17)], V(17));
            Vop2("VLshrrevB32", [Inline(2), index], V(15));
            Vop2("VAddI32", [V(15), V(17)], V(17));
            foreach (var axis in (uint[])[16, 17])
            {
                Vop2("VCvtF32U32", [V(axis)], V(axis), vop1: true);
                Vop2("VMulF32", [F(CellSize), V(axis)], V(axis));
                Vop2("VAddF32", [F(-1), V(axis)], V(axis));
            }

            Vop2("VCvtF32U32", [instance], V(14), vop1: true);
            Vop2("VCvtF32U32", [V(15)], V(15), vop1: true);
        }

        /// <summary>GS_ALLOC_REQ of s21 vertices and s20 primitives.</summary>
        public void Allocate()
        {
            Sop2("SLshlB32", S(20), Inline(Gen5NggExports.AllocationPrimitiveCountShift), S(22));
            Sop2("SOrB32", S(21), S(22), S(124));
            Add("SSendmsg", Gen5ShaderEncoding.Sopp, [], [], word: 0xBF90_0000u | Gen5NggExports.GsAllocRequestMessage);
        }

        public void Export(uint target, params Gen5Operand[] sources) =>
            Add("Exp", Gen5ShaderEncoding.Exp, sources, [], new Gen5ExportControl(target, 0xF, false, false, false));

        public void ExportPrimitive(Gen5Operand packed) =>
            Add("Exp", Gen5ShaderEncoding.Exp, [packed, packed, packed, packed], [],
                new Gen5ExportControl(Gen5NggExports.PrimitiveTarget, 0x1, false, true, false));

        public Gen5ShaderProgram End()
        {
            Add("SEndpgm", Gen5ShaderEncoding.Sopp, [], [], word: 0xBF81_0000u);
            return new Gen5ShaderProgram(0, _instructions);
        }
    }
}
