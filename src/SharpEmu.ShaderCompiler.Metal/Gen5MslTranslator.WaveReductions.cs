// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;

namespace SharpEmu.ShaderCompiler.Metal;

// Row reductions (ShaderCompileRequest.SubgroupArithmetic), ported from
// Gen5SpirvTranslator.WaveReductions with the same pattern and the same proofs:
//   S_AND_B32 mask, x, entry            entry holds a subset of the entry EXEC (IsEntryExecSubset), or the entry EXEC
//                                       read back from the VGPR lanes it was spilled to (IsSpilledEntryExec)
//   S_ORN2_SAVEEXEC_B32 saved, x        EXEC = x | ~EXEC, every lane (x holds EXEC)
//   V_CNDMASK_B32 v, identity, value, mask   (VOP3)
//   V_<op> v, v, v                      DPP row_shr:1, 2, 4 and 8, full masks, FI and BOUND_CTRL clear
//   [S_MOV_B32 exec_lo, saved]
//   V_READLANE_B32 s, v, 15 and/or V_READLANE_B32 s, v, 31
// The wave64 form of a pixel shader (the _B64 scalar operations; also lanes 47 and 63) may combine the two rows of each
// half before the reads,
//   V_PERMLANEX16_B32 t, v, -1, -1      every lane reads lane 15 of the other row of its half
//   V_<op> v, v, t
// and then reads lanes 31 and 63: the operation over lanes 0-31 and over lanes 32-63.
// On the PS5 every lane of the wave exists and V_CNDMASK gives each lane outside mask the identity, so lane 15 (31)
// holds the operation over row 0 (1). A fragment simdgroup holds only the fragments (and helpers) the rasterizer
// packed into it: a lane that never ran has no register to read, and a row can have none at all. Neither the
// nearest-running-lane read of a pixel V_READLANE (sharpemu_present_lane) nor the scan over the running lanes gives
// the PS5's value then. Each read is replaced by a SIMD-group reduction (MSL 6.10.2: simd_sum, simd_min, simd_max,
// simd_and, simd_or, simd_xor over the active threads, kernel and fragment functions, Apple7 and later) of the
// V_CNDMASK result over its row, the other rows taking the identity. mask selects only lanes of the entry EXEC,
// which are running threads, so a lane missing from the simdgroup takes the identity on the PS5 too and leaving it
// out changes nothing. A wave64 pixel shader runs as 32-wide waves, which have no lanes 32-63 (their mask bits belong to
// no fragment): a read of that half is the identity. The scan itself is emitted unchanged.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        // Rows: a bit per row of 16 lanes the read covers, 0 for the V_CNDMASK.
        private readonly record struct WaveReduction(int CndmaskIndex, uint Vector, string Operation, bool Signed, uint Identity, uint Rows);

        // Rows of the V_PERMLANEX16 between the two rows' scans.
        private const uint RowExchange = uint.MaxValue;

        // VCC_LO: SGPRs from here on (VCC, trap registers, M0, NULL, EXEC) are written by instructions that do not name them.
        private const uint FirstSpecialScalarRegister = VccLoRegister;

        // The V_CNDMASK results kept for the reads after them, by instruction index.
        private readonly Dictionary<int, string> _waveReductionValues = new();

        // Guest lane = simdgroup lane, one guest wave32 per simdgroup: a pixel stage with real lanes, or a wave32
        // compute program. Vertex runs one lane per thread; a wave64 or a mesh wave is not one simdgroup.
        private bool WaveReductionsApply =>
            _request.SubgroupArithmetic && _waveLaneCount == 32 && HasRealWaveLanes && !IsWave64 && !IsNarrowWave64 &&
            _stage is Gen5MslStage.Pixel or Gen5MslStage.Compute;

        // The reductions of a block by instruction index: the V_CNDMASK and each replaced V_READLANE. Null when the
        // block has none or the stage cannot compute them.
        private Dictionary<int, WaveReduction>? FindWaveReductions(ShaderBlock block)
        {
            if (!WaveReductionsApply)
            {
                return null;
            }

            Dictionary<int, WaveReduction>? found = null;
            for (var index = block.StartIndex; index < block.EndIndex; index++)
            {
                TryMatchWaveReduction(block, index, ref found);
            }

            return found;
        }

        // After the instruction at index was emitted: keeps a V_CNDMASK result, or replaces a row read.
        private void ApplyWaveReduction(Dictionary<int, WaveReduction> reductions, int index)
        {
            if (!reductions.TryGetValue(index, out var reduction))
            {
                return;
            }

            if (reduction.Rows == 0)
            {
                _waveReductionValues[reduction.CndmaskIndex] = Temp("uint", VectorExpression(reduction.Vector));
                return;
            }

            if (!_waveReductionValues.TryGetValue(reduction.CndmaskIndex, out var value))
            {
                return;
            }

            var destination = _request.Program.Instructions[index].Destinations[0].Value;
            _reducedLaneReads.Add(index);
            if (reduction.Rows == RowExchange)
            {
                // Lane 15 of a row that has no thread at all: every lane of it had the identity, and so has the scan. A wave that
                // is one quad never has the other row; the SIMD-group's text stays as it was without them.
                if (_options.QuadWaves)
                {
                    StoreVector(destination,
                        $"((sharpemu_ballot(true) >> ((sharpemu_lane & 16u) ^ 16u)) & 0xFFFFu) == 0u ? " +
                        $"{FormatUInt(reduction.Identity)} : {VectorExpression(destination)}");
                }

                return;
            }

            var rows = reduction.Rows & 3u;
            if (rows == 0)
            {
                StoreScalar(destination, FormatUInt(reduction.Identity));
                return;
            }

            var contribution = rows == 3
                ? value
                : Temp("uint", $"select({FormatUInt(reduction.Identity)}, {value}, (sharpemu_lane >> 4u) == {rows >> 1}u)");
            var reduced = reduction.Signed
                ? $"as_type<uint>({reduction.Operation}(as_type<int>({contribution})))"
                : $"{reduction.Operation}({contribution})";
            StoreScalar(destination, Temp("uint", reduced));
        }

        // index names the S_ORN2_SAVEEXEC_B32 (_B64) of a reduction.
        private void TryMatchWaveReduction(ShaderBlock block, int index, ref Dictionary<int, WaveReduction>? found)
        {
            var instructions = _request.Program.Instructions;
            var saveexec = instructions[index];
            var wave64 = saveexec.Opcode == "SOrn2SaveexecB64" && _stage == Gen5MslStage.Pixel;
            if ((saveexec.Opcode != "SOrn2SaveexecB32" && !wave64) ||
                saveexec.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } saved] ||
                saveexec.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } execSource] ||
                !HoldsExec(block, index, execSource.Value, wave64))
            {
                return;
            }

            var at = index + 1;
            while (at < block.EndIndex && instructions[at].Opcode is "SWaitcnt" or "SNop") at++;
            // The VOP3 form, whose mask is a named SGPR: the VOP2 form reads VCC, which compares and carries write unnamed.
            if (at >= block.EndIndex ||
                instructions[at] is not { Opcode: "VCndmaskB32" } cndmask ||
                cndmask.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } scanned] ||
                cndmask.Sources is not [var identitySource, _, { Kind: Gen5OperandKind.ScalarRegister } mask] ||
                cndmask.Control is not Gen5Vop3Control { AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false } ||
                !TryGetReductionConstant(identitySource, out var identity) ||
                !SelectsEntryLanes(block, at, mask.Value, wave64))
            {
                return;
            }

            var cndmaskIndex = at;
            var vector = scanned.Value;
            string? scan = null;
            foreach (var shift in new uint[] { 1, 2, 4, 8 })
            {
                if (++at >= block.EndIndex ||
                    instructions[at] is not { Control: Gen5DppControl dpp } step ||
                    dpp is not { FetchInactive: false, BoundControl: false, AbsoluteMask: 0, NegateMask: 0, BankMask: 15, RowMask: 15 } ||
                    dpp.Control != 0x110 + shift ||
                    step.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } written] || written.Value != vector ||
                    step.Sources is not [{ Kind: Gen5OperandKind.VectorRegister } left, { Kind: Gen5OperandKind.VectorRegister } right] ||
                    left.Value != vector || right.Value != vector ||
                    (scan ??= step.Opcode) != step.Opcode)
                {
                    return;
                }
            }

            var (operation, signed, expectedIdentity) = scan switch
            {
                "VMaxU32" => ("simd_max", false, 0u),
                "VMinU32" => ("simd_min", false, uint.MaxValue),
                "VMaxI32" => ("simd_max", true, 0x8000_0000u),
                "VMinI32" => ("simd_min", true, 0x7FFF_FFFFu),
                "VOrB32" => ("simd_or", false, 0u),
                "VAndB32" => ("simd_and", false, uint.MaxValue),
                "VXorB32" => ("simd_xor", false, 0u),
                // V_ADD_NC_U32 decodes as VAddI32 in its VOP2 form, the only one DPP has (VOP3 0x125 is VAddU32): both
                // are the same wrapping add. The SPIR-V matcher names VAddU32 only, so it never sees a decoded DPP add.
                "VAddU32" or "VAddI32" => ("simd_sum", false, 0u),
                _ => ((string?)null, false, 1u),
            };
            if (operation is null || identity != expectedIdentity)
            {
                return;
            }

            at++;
            var halves = wave64 && IsRowExchange(block, at, vector, scan!);
            var exchangeIndex = at;
            if (halves)
            {
                at += 2;
            }

            if (at < block.EndIndex && instructions[at] is var restore && restore.Opcode == (wave64 ? "SMovB64" : "SMovB32") &&
                restore.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecLoRegister }] &&
                restore.Sources is [{ Kind: Gen5OperandKind.ScalarRegister } restored] && restored.Value == saved.Value)
            {
                at++;
            }

            // Each read covers its row, or its half once the rows of each half are combined.
            var reads = new List<(int Index, uint Rows)>();
            for (; at < block.EndIndex && reads.Count < (wave64 ? 4 : 2); at++)
            {
                if (instructions[at] is not { Opcode: "VReadlaneB32" } readlane ||
                    readlane.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister }] ||
                    readlane.Sources.Count < 2 ||
                    readlane.Sources[0] is not { Kind: Gen5OperandKind.VectorRegister } source || source.Value != vector ||
                    !TryGetFixedReductionLane(readlane.Sources[1], wave64 ? 63u : 31u, out var lane) || (lane & 15) != 15)
                {
                    break;
                }

                var rows = halves ? 3u << (int)(lane >> 5 << 1) : 1u << (int)(lane >> 4);
                if (reads.Exists(read => read.Rows == rows))
                {
                    break;
                }

                reads.Add((at, rows));
            }

            if (reads.Count == 0)
            {
                return;
            }

            found ??= new Dictionary<int, WaveReduction>();
            found[cndmaskIndex] = new WaveReduction(cndmaskIndex, vector, operation, signed, identity, 0);
            if (halves)
            {
                found[exchangeIndex] = new WaveReduction(cndmaskIndex, vector, operation, signed, identity, RowExchange);
            }

            foreach (var (readIndex, rows) in reads)
            {
                found[readIndex] = new WaveReduction(cndmaskIndex, vector, operation, signed, identity, rows);
            }
        }

        // V_PERMLANEX16_B32 t, v, -1, -1 (every lane reads lane 15 of the other row of its half; FI and BOUND_CTRL do
        // not matter with every lane on) followed by V_<scan> v, v, t in either order.
        private bool IsRowExchange(ShaderBlock block, int at, uint vector, string scan)
        {
            var instructions = _request.Program.Instructions;
            if (at + 1 >= block.EndIndex ||
                instructions[at] is not { Opcode: "VPermlanex16B32" } exchange ||
                exchange.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } exchanged] || exchanged.Value == vector ||
                exchange.Sources is not [{ Kind: Gen5OperandKind.VectorRegister } exchangeSource, var low, var high] ||
                exchangeSource.Value != vector ||
                !TryGetReductionConstant(low, out var lowSelect) || lowSelect != uint.MaxValue ||
                !TryGetReductionConstant(high, out var highSelect) || highSelect != uint.MaxValue ||
                exchange.Control is not Gen5Vop3Control { AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false } ||
                instructions[at + 1] is not { Control: null } combine || !IsSameScan(combine.Opcode, scan) ||
                combine.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } combined] || combined.Value != vector ||
                combine.Sources is not [{ Kind: Gen5OperandKind.VectorRegister } left, { Kind: Gen5OperandKind.VectorRegister } right])
            {
                return false;
            }

            return left.Value == vector && right.Value == exchanged.Value ||
                   left.Value == exchanged.Value && right.Value == vector;
        }

        // VAddI32 and VAddU32 are the two decoded names of one wrapping add.
        private static bool IsSameScan(string opcode, string scan) =>
            opcode == scan || opcode is "VAddU32" or "VAddI32" && scan is "VAddU32" or "VAddI32";

        // Whether the scalar register holds EXEC when the instruction at index runs: it is EXEC itself, or the last
        // instruction of the block that may write EXEC before it is S_MOV_B32 exec_lo, register (S_MOV_B64 exec, register
        // for a wave64) and nothing between them writes the register.
        private bool HoldsExec(ShaderBlock block, int index, uint register, bool wave64)
        {
            if (register == ExecLoRegister)
            {
                return true;
            }

            if (register >= FirstSpecialScalarRegister)
            {
                return false;
            }

            var instructions = _request.Program.Instructions;
            for (var at = index - 1; at >= block.StartIndex; at--)
            {
                var instruction = instructions[at];
                if (instruction.Opcode == (wave64 ? "SMovB64" : "SMovB32") &&
                    instruction.Sources is [{ Kind: Gen5OperandKind.ScalarRegister } source] &&
                    instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecLoRegister }] &&
                    source.Value == register)
                {
                    return true;
                }

                if (MayWriteExec(instruction) || MayWriteReductionScalar(instruction, register, wave64))
                {
                    return false;
                }
            }

            return false;
        }

        // Whether the SGPR mask that V_CNDMASK reads at cndmaskIndex selects only lanes of the wave's entry EXEC: its last
        // write in the block is S_AND_B32 (S_AND_B64 for a wave64) mask, x, entry (in either order), entry holding a subset
        // of the entry EXEC or the entry EXEC restored from a lane spill.
        private bool SelectsEntryLanes(ShaderBlock block, int cndmaskIndex, uint mask, bool wave64)
        {
            if (mask >= FirstSpecialScalarRegister)
            {
                return false;
            }

            var instructions = _request.Program.Instructions;
            for (var at = cndmaskIndex - 1; at >= block.StartIndex; at--)
            {
                var instruction = instructions[at];
                if (MayWriteReductionScalar(instruction, mask, wave64))
                {
                    return instruction.Opcode == (wave64 ? "SAndB64" : "SAndB32") &&
                        instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister } written] && written.Value == mask &&
                        instruction.Sources is [var left, var right] &&
                        (IsEntryExec(block, left, at, wave64) || IsEntryExec(block, right, at, wave64));
                }
            }

            return false;
        }

        private bool IsEntryExec(ShaderBlock block, Gen5Operand operand, int useIndex, bool wave64) =>
            IsEntryExecSubset(operand, useIndex, wave64) ||
            (operand.Kind == Gen5OperandKind.ScalarRegister &&
                IsSpilledEntryExec(block, operand.Value, useIndex, 0) &&
                (!wave64 || IsSpilledEntryExec(block, operand.Value + 1, useIndex, 1)));

        // Whether the operand is an SGPR that holds a subset of the wave's entry EXEC when the instruction at useIndex runs.
        // Its one copy S_MOV_B32 register, exec_lo (S_MOV_B64 register, exec for a wave64) comes before useIndex, in the entry block (which no branch reaches) and
        // before any EXEC write; every other write of it is S_AND_B32 or S_ANDN2_B32 of itself, which keeps a subset.
        private bool IsEntryExecSubset(Gen5Operand operand, int useIndex, bool wave64)
        {
            if (operand.Kind != Gen5OperandKind.ScalarRegister || operand.Value >= FirstSpecialScalarRegister)
            {
                return false;
            }

            var register = operand.Value;
            var instructions = _request.Program.Instructions;
            var copy = -1;
            var execWritten = false;
            for (var at = 0; at < instructions.Count; at++)
            {
                var instruction = instructions[at];
                if (instruction.Opcode == (wave64 ? "SMovB64" : "SMovB32") &&
                    instruction.Sources is [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecLoRegister }] &&
                    instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister } destination] &&
                    destination.Value == register)
                {
                    if (copy >= 0 || execWritten)
                    {
                        return false;
                    }

                    copy = at;
                }
                else if (MayWriteReductionScalar(instruction, register, wave64) && !KeepsSubset(instruction, register, wave64))
                {
                    return false;
                }

                execWritten |= MayWriteExec(instruction);
            }

            return copy >= 0 && copy < useIndex && RunsOnceAtEntry(copy);
        }

        // Whether the SGPR holds half (0 exec_lo, 1 exec_hi) of the entry EXEC when the instruction at useIndex runs, read
        // back from a lane spill: its last write in the block is V_READLANE_B32 register, v, lane with a constant lane that
        // on every path a V_WRITELANE_B32 v, s, lane wrote last (LaneSpillPlan). The one such write runs once at entry,
        // before the read, and stores s, whose last write before it is S_MOV_B64 (S_MOV_B32 for exec_lo) of EXEC with no
        // EXEC write before that copy. No other V_WRITELANE of v selects that lane or a lane chosen at run time.
        private bool IsSpilledEntryExec(ShaderBlock block, uint register, int useIndex, uint half)
        {
            if (register >= FirstSpecialScalarRegister || LaneSpillPlan() is not { } spills)
            {
                return false;
            }

            var instructions = _request.Program.Instructions;
            var read = LastScalarWrite(block.StartIndex, useIndex, register);
            if (read < 0 || instructions[read] is not { Opcode: "VReadlaneB32" } readlane ||
                readlane.Sources is not [{ Kind: Gen5OperandKind.VectorRegister } slot, var readSelect, ..] ||
                !TryGetFixedReductionLane(readSelect, 63u, out var lane) || !spills.CopyReads.ContainsKey(readlane.Pc))
            {
                return false;
            }

            var spill = -1;
            for (var at = 0; at < instructions.Count; at++)
            {
                var instruction = instructions[at];
                if (instruction.Opcode != "VWritelaneB32" ||
                    instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } written, ..] || written.Value != slot.Value)
                {
                    continue;
                }

                if (!TryGetFixedReductionLane(instruction.Sources[1], 63u, out var writtenLane) || (writtenLane == lane && spill >= 0))
                {
                    return false;
                }

                if (writtenLane == lane)
                {
                    spill = at;
                }
            }

            if (spill < 0 || spill >= read || !RunsOnceAtEntry(spill) ||
                instructions[spill].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } stored, ..])
            {
                return false;
            }

            var copy = LastScalarWrite(0, spill, stored.Value);
            if (copy < 0 ||
                instructions[copy] is not { Sources: [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecLoRegister }] } move ||
                move.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } destination] ||
                !((move.Opcode == "SMovB64" && stored.Value == destination.Value + half) ||
                  (move.Opcode == "SMovB32" && half == 0 && stored.Value == destination.Value)))
            {
                return false;
            }

            for (var at = 0; at < copy; at++)
            {
                if (MayWriteExec(instructions[at]))
                {
                    return false;
                }
            }

            return true;
        }

        // The index of the last instruction in [start, end) that may write the SGPR, or -1.
        private int LastScalarWrite(int start, int end, uint register)
        {
            for (var at = end - 1; at >= start; at--)
            {
                if (MayWriteReductionScalar(_request.Program.Instructions[at], register))
                {
                    return at;
                }
            }

            return -1;
        }

        // Whether the instructions 0 to index run once, in order, before any other: none before index branches, ends the
        // program, waits at a barrier or is a call entry, and no branch reaches one of them.
        private bool RunsOnceAtEntry(int index)
        {
            var instructions = _request.Program.Instructions;
            for (var at = 0; at < index; at++)
            {
                if (IsBranch(instructions[at].Opcode) || instructions[at].Opcode is "SEndpgm" or "SBarrier" ||
                    instructions[at].Control is ShaderCallEntryControl)
                {
                    return false;
                }
            }

            for (var at = 0; at < instructions.Count; at++)
            {
                if (!IsBranch(instructions[at].Opcode) || !TryGetBranchTargetPc(instructions[at], out var target))
                {
                    continue;
                }

                for (var entry = 0; entry <= index; entry++)
                {
                    if (instructions[entry].Pc == target)
                    {
                        return false;
                    }
                }
            }

            return true;
        }

        // S_AND_B32 register, register, x (either order) and S_ANDN2_B32 register, register, x (the _B64 forms for a
        // wave64's pair) keep a subset of register.
        private static bool KeepsSubset(Gen5ShaderInstruction instruction, uint register, bool wave64)
        {
            if (instruction.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } destination] || destination.Value != register ||
                instruction.Sources is not [var left, var right])
            {
                return false;
            }

            return instruction.Opcode == (wave64 ? "SAndB64" : "SAndB32")
                ? IsScalarOperand(left, register) || IsScalarOperand(right, register)
                : instruction.Opcode == (wave64 ? "SAndn2B64" : "SAndn2B32") && IsScalarOperand(left, register);
        }

        private static bool IsScalarOperand(Gen5Operand operand, uint register) =>
            operand.Kind == Gen5OperandKind.ScalarRegister && operand.Value == register;

        // MayWriteScalar (an over-approximation: full-width destinations, a vector instruction's lane-mask pair and VCC,
        // anything relative-addressed), exact for a lane read, which writes the one SGPR it names, and, as the SPIR-V
        // matcher has it, a linked call's instructions, which set registers they do not name.
        private static bool MayWriteReductionScalar(Gen5ShaderInstruction instruction, uint register) =>
            instruction.Control is ShaderCallEntryControl or ShaderCallMatchControl or ShaderCallGroupControl or ShaderCallFaultControl ||
            (instruction is { Opcode: "VReadlaneB32" or "VReadfirstlaneB32", Destinations: [{ Kind: Gen5OperandKind.ScalarRegister } read] }
                ? read.Value == register
                : MayWriteScalar(instruction, register));

        // The register, or the pair it names in a wave64.
        private static bool MayWriteReductionScalar(Gen5ShaderInstruction instruction, uint register, bool pair) =>
            MayWriteReductionScalar(instruction, register) || (pair && MayWriteReductionScalar(instruction, register + 1));

        private static bool TryGetReductionConstant(Gen5Operand operand, out uint value)
        {
            value = operand.Value;
            return operand.Kind == Gen5OperandKind.LiteralConstant ||
                   operand.Kind == Gen5OperandKind.EncodedConstant && Gen5InlineConstants.TryDecode(operand.Value, out value);
        }

        // A lane select that is a constant (Gen5SpirvTranslator.TryGetFixedLane), in a wave of laneMask + 1 lanes.
        private static bool TryGetFixedReductionLane(Gen5Operand operand, uint laneMask, out uint lane)
        {
            lane = operand.Value;
            if (operand.Kind == Gen5OperandKind.EncodedConstant && operand.Value is >= 128 and <= 192)
                lane -= 128;
            else if (operand.Kind == Gen5OperandKind.EncodedConstant && operand.Value is >= 193 and <= 208)
                lane = unchecked(192u - operand.Value);
            else if (operand.Kind != Gen5OperandKind.LiteralConstant)
                return false;
            lane &= laneMask;
            return true;
        }
    }
}
