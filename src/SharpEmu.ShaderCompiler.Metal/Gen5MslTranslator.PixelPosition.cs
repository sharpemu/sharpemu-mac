// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;

namespace SharpEmu.ShaderCompiler.Metal;

// The pixel's number from its position.
//
// Dither and tile look-ups begin with V_CVT_U32_F32 of POS_X_FLOAT and POS_Y_FLOAT. The conversion saturates and makes a NaN
// zero (SaturatedFloatToUint), but a fragment's window position is a number between 0 and the size of the target, which the
// cast alone converts. The Metal compiler does not know the range, so the tests are left out here.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        private const int PositionXInput = 8;
        private const int PositionYInput = 9;

        private HashSet<uint>? _positionConversions;

        /// <summary>Whether the instruction converts POS_X_FLOAT or POS_Y_FLOAT as the fragment started with it.</summary>
        private bool ConvertsPixelPosition(Gen5ShaderInstruction instruction) =>
            _options.NativeFloatEdges && _stage == Gen5MslStage.Pixel && !SampleZeroMovesPosition &&
            (_positionConversions ??= FindPositionConversions()).Contains(instruction.Pc);

        private HashSet<uint> FindPositionConversions()
        {
            var found = new HashSet<uint>();
            var positions = new HashSet<uint>();
            // The registers in front of the position: two for each pair of barycentrics, three for PERSP_PULL_MODEL, one for
            // LINE_STIPPLE_TEX (EmitPixelInputState).
            var register = 0u;
            for (var bit = 0; bit <= PositionYInput; bit++)
            {
                if ((_pixelInputAddress & (1u << bit)) == 0)
                {
                    continue;
                }

                if (bit >= PositionXInput && (_pixelInputEnable & (1u << bit)) != 0)
                {
                    positions.Add(register);
                }

                register += bit switch { 3 => 3u, < 7 => 2u, _ => 1u };
            }

            // The straight line the program starts with, up to the first branch or the first place one jumps to.
            var end = uint.MaxValue;
            foreach (var instruction in _request.Program.Instructions)
            {
                if (IsBranch(instruction.Opcode))
                {
                    end = Math.Min(end, instruction.Pc);
                    end = Math.Min(end, TryGetBranchTargetPc(instruction, out var target) ? target : 0u);
                }
                else if (instruction.Opcode is "SSetpcB64" or "SSwappcB64" or "SCallB64")
                {
                    return found;
                }
            }

            foreach (var instruction in _request.Program.Instructions)
            {
                if (instruction.Pc >= end || positions.Count == 0)
                {
                    break;
                }

                if (instruction is { Opcode: "VCvtU32F32", Control: null, Sources: [{ Kind: Gen5OperandKind.VectorRegister } source, ..] } &&
                    positions.Contains(source.Value))
                {
                    found.Add(instruction.Pc);
                }

                positions.RemoveWhere(position => !Gen5VectorObservationAnalysis.LeavesVector(instruction, position));
            }

            return found;
        }
    }
}
