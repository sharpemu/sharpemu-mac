// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;

namespace SharpEmu.ShaderCompiler.Metal;

// Wave reductions of a wave64 compute program (Ir/Gen5WaveScanAnalysis.cs has the guest's form and the proof).
//
// Emitted as written, one costs four shuffles with a source test each, a fifth for the other row of the half, and one
// exchange for the two reads. Here it is one SIMD-group reduction where the scan starts: every lane of the half runs then,
// so the half's result is the operation over the register in all its threads. The scan is not emitted: the analysis found
// no reader for it but the two V_READLANEs. The halves meet once, at the first of those, and hand each other their results;
// a second reduction already computed by then goes through the same barrier.
//
// Bits, not values, are what has to match:
//   - the integer operations are associative and commutative, so the order of the lanes does not show;
//   - V_MIN_F32 and V_MAX_F32 outside IEEE mode answer the number when one operand is NaN and order -0 below +0
//     (sharpemu_min_f32). MSL leaves both open for simd_min and simd_max of floats, so the reduction runs on an integer
//     that orders as the floats do: the bits with all but the sign flipped in a negative number. A NaN takes the value
//     no number has at the end that never wins. A denormal is flushed first where FLOAT_MODE says so, as each step does;
//   - of NaNs only, a step answers its second operand, the lane's own value. Lane 31 is then left with its own or, through
//     the last combine, lane 15's: that lane's bits are read;
//   - in IEEE mode a signalling NaN wins over a number, so the order of the steps shows. Those scans stay.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        private static readonly bool WaveScanReport = Environment.GetEnvironmentVariable("SHARPEMU_MSL_WAVE_SCAN_REPORT") == "1";

        /// <summary>A reduction whose half's result is in <paramref name="Reduced"/>; once exchanged, both halves' are in
        /// <see cref="Halves"/>.</summary>
        private sealed record WaveScanResult(Ir.Gen5WaveScan Scan, string Reduced)
        {
            public string[]? Halves { get; set; }
        }

        private bool _waveScansFound;
        private readonly Dictionary<uint, Ir.Gen5WaveScan> _waveScanStarts = [];
        private readonly HashSet<uint> _waveScanRemoved = [];
        private readonly HashSet<uint> _waveScanReads = [];

        // The reductions of the block being emitted, in the order their scans start.
        private readonly List<WaveScanResult> _waveScanResults = [];

        /// <summary>Whether all 64 lanes of every wave run in two simdgroups: what is left out would be the scan of lanes
        /// that have no thread, as in the last wave of a group of 96.</summary>
        private bool WaveScansApply =>
            _options.WaveScanReductions && _stage == Gen5MslStage.Compute && _waveLaneCount == 64 && IsWave64 && !LanesLeaveAtEntry &&
            (ComputeThreads == 64 || IsBridgedComputeWaves);

        private void FindWaveScans(IReadOnlyList<ShaderBlock> blocks)
        {
            if (_waveScansFound || !WaveScansApply)
            {
                return;
            }

            _waveScansFound = true;
            void Refused(uint pc, string reason)
            {
                if (WaveScanReport)
                {
                    Console.Error.WriteLine($"[MSL][WAVE-SCAN] 0x{_request.Hash:X16} pc=0x{pc:X4} refused: {reason}");
                }
            }

            var scans = Ir.Gen5WaveScanAnalysis.Analyze(_request.Program, blocks.Select(static block => block.StartPc).ToHashSet(),
                entryFull: !LaunchesWithExecMask, ExactLanesApply, _options.BoundedRelativeMoves ? MoveRelativeOffsets() : null, Refused);
            foreach (var scan in scans)
            {
                if (_request.IeeeMode && scan.Operation is Ir.Gen5WaveScanOperation.MinF32 or Ir.Gen5WaveScanOperation.MaxF32)
                {
                    Refused(scan.StartPc, "a float minimum or maximum in IEEE mode");
                    continue;
                }

                if (WaveScanReport)
                {
                    Console.Error.WriteLine($"[MSL][WAVE-SCAN] 0x{_request.Hash:X16} pc=0x{scan.StartPc:X4} {scan.Operation} v{scan.Vector} reads={scan.Reads.Count}");
                }

                _waveScanStarts.Add(scan.StartPc, scan);
                _waveScanRemoved.UnionWith(scan.RemovedPcs);
                _waveScanReads.UnionWith(scan.Reads.Keys);
            }
        }

        private bool IsWaveScanInstruction(Gen5ShaderInstruction instruction) =>
            _waveScanRemoved.Contains(instruction.Pc) || _waveScanReads.Contains(instruction.Pc);

        /// <summary>Emits an instruction of a reduction (<see cref="IsWaveScanInstruction"/>): the SIMD-group reduction for the first step, nothing for
        /// the rest of the scan, and the half's result for a lane read.</summary>
        private void EmitWaveScanInstruction(Gen5ShaderInstruction instruction)
        {
            if (_waveScanStarts.TryGetValue(instruction.Pc, out var scan))
            {
                _waveScanResults.Add(new WaveScanResult(scan, EmitHalfReduction(scan)));
                return;
            }

            if (!_waveScanReads.Contains(instruction.Pc))
            {
                return;
            }

            var result = _waveScanResults.Find(result => result.Scan.Reads.ContainsKey(instruction.Pc))
                ?? throw new InvalidOperationException($"the wave scan read at 0x{instruction.Pc:X} has no scan in its block");
            if (result.Halves is null)
            {
                ExchangeReductions(result, _waveScanResults.Find(other => other != result && other.Halves is null));
            }

            StoreScalar(instruction.Destinations[0].Value, result.Halves![result.Scan.Reads[instruction.Pc]]);
        }

        private string EmitHalfReduction(Ir.Gen5WaveScan scan)
        {
            var value = Temp("uint", VectorExpression(scan.Vector));
            return scan.Operation switch
            {
                Ir.Gen5WaveScanOperation.MaxU32 => Temp("uint", $"simd_max({value})"),
                Ir.Gen5WaveScanOperation.MinU32 => Temp("uint", $"simd_min({value})"),
                Ir.Gen5WaveScanOperation.MaxI32 => Temp("uint", $"as_type<uint>(simd_max(as_type<int>({value})))"),
                Ir.Gen5WaveScanOperation.MinI32 => Temp("uint", $"as_type<uint>(simd_min(as_type<int>({value})))"),
                Ir.Gen5WaveScanOperation.Or => Temp("uint", $"simd_or({value})"),
                Ir.Gen5WaveScanOperation.And => Temp("uint", $"simd_and({value})"),
                Ir.Gen5WaveScanOperation.Xor => Temp("uint", $"simd_xor({value})"),
                Ir.Gen5WaveScanOperation.Add => Temp("uint", $"simd_sum({value})"),
                _ => EmitHalfFloatReduction(scan, FlushInputDenormalF32(value)),
            };
        }

        private string EmitHalfFloatReduction(Ir.Gen5WaveScan scan, string bits)
        {
            var max = scan.Operation == Ir.Gen5WaveScanOperation.MaxF32;
            var none = max ? "0x80000000u" : "0x7FFFFFFFu";
            var order = Temp("uint", OrderedFloatBits(bits));
            var reduced = Temp("uint",
                $"as_type<uint>({(max ? "simd_max" : "simd_min")}(as_type<int>(select({order}, {none}, ({bits} & 0x7FFFFFFFu) > 0x7F800000u))))");
            var lane = scan.OwnOperandLast ? 31u : 15u;
            return Temp("uint", $"select({OrderedFloatBits(reduced)}, {ShuffleLane(bits, $"{lane}u")}, {reduced} == {none})");
        }

        /// <summary>Bits that compare as int as the floats do, -0 below +0; the same step takes them back.</summary>
        private static string OrderedFloatBits(string bits) => $"({bits} ^ (uint(as_type<int>({bits}) >> 31) >> 1u))";

        /// <summary>Hands the halves each other's result of <paramref name="first"/> and, in the same exchange, of
        /// <paramref name="second"/>. Numbered slots carry one value a half.</summary>
        private void ExchangeReductions(WaveScanResult first, WaveScanResult? second)
        {
            Line(WaveSetFlip);
            if (UsesNumberedWaveSlots)
            {
                Line($"sharpemu_wave_mine = {first.Reduced};");
                foreach (var statement in NumberedWaveSwap())
                {
                    Line(statement);
                }

                first.Halves = [Temp("uint", NumberedWaveValue(0)), Temp("uint", NumberedWaveValue(1))];
                return;
            }

            Line($"{WaveHalfBallotSlot} = {first.Reduced};");
            if (second is not null)
            {
                Line($"{WaveHalfValueSlot} = {second.Reduced};");
            }

            Line(WaveExchangeBarrier);
            first.Halves = [Temp("uint", WaveSlot(0)), Temp("uint", WaveSlot(1))];
            if (second is not null)
            {
                second.Halves = [Temp("uint", WaveSlot(2)), Temp("uint", WaveSlot(3))];
            }
        }
    }
}
