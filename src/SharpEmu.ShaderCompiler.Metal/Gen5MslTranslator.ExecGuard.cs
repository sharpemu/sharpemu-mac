// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;

namespace SharpEmu.ShaderCompiler.Metal;

// EXEC guard elision.
//
// A vector instruction only writes the lanes EXEC has set, so every VALU result and
// every vector memory store is emitted behind "if (exec)". That is the single most
// common construct in translated Metal: a profile of Octopath Traveler II's shaders
// counted 7951 of them across 67 programs, 505 in the dispatch that spends 19% of the
// frame's GPU time. Each one is a per-lane branch or select around the write, and it
// also keeps the register's previous value live up to the write, which is what the
// old value is for when a lane is masked off.
//
// EXEC starts full and most programs never narrow it. Gen5ExecFullAnalysis — the same
// analysis the SPIR-V translator uses, in the shared IR — says which instructions are
// reached only with every lane set: it follows EXEC through S_WQM of a full mask and
// through a saved copy moved or ORed back, and gives up at V_CMPX or S_AND_SAVEEXEC.
// Where it says full, the guard is dead: no lane keeps its old value, so neither the
// branch nor the old value needs to exist.
//
// Wave64 compute is the one case to be careful with. A 64-lane guest wave runs as two
// 32-wide Apple simdgroups, so "every lane set" means both halves; the analysis is
// told the wave size and the host can withhold the elision per request
// (EnableExecGuardElision), which is how the Vulkan backend handles a driver that
// needs the guards.
//
// EXEC runs. Where EXEC is not provably full, a guard per write is a select per VALU
// result: about a quarter of the GPU time of Black Myth: Wukong's hottest pixel
// programs (2.5 -> 1.9 ms on the shader bench with every guard removed). A run of
// consecutive VALU instructions that only read and write their own lane's registers
// leaves EXEC alone, so one "if (exec) { ... }" around the run writes exactly the lanes
// the per-write guards did: the hardware masks the lanes off instead, and a simdgroup
// whose lanes are all off skips the run. The run ends before anything that is not
// lane-local - a lane read across the wave, a write to VCC, SCC or a scalar register (a
// lane that skipped it would keep a stale copy of a value every lane must agree on), a
// derivative, a barrier - so those keep running in every lane. The emitted text of a
// run is checked for such constructs as well, and a program where one slipped through
// is translated again with a guard per write (ExecRunRefused).
public static partial class Gen5MslTranslator
{
    private static long _execRunsRefused;

    /// <summary>Programs translated again with a guard per write because an EXEC run met
    /// something that is not lane-local.</summary>
    public static long ExecRunsRefused => Interlocked.Read(ref _execRunsRefused);

    private sealed partial class CompilationContext
    {
        private bool _execRunOpen;
        private int _execRunStart;

        /// <summary>A run's text held a construct that is not lane-local; the program is
        /// not used and is translated again without runs.</summary>
        internal bool ExecRunRefused { get; private set; }

        /// <summary>Pcs the analysis proved run with every EXEC lane set, computed on
        /// first use because most programs never ask.</summary>
        private IReadOnlySet<uint>? _execFullPcs;

        /// <summary>Set while the instruction being emitted is one of those: its vector
        /// writes need no guard.</summary>
        private bool _execKnownFull;
        private Ir.Gen5VectorObservationPlan? _observationPlan;
        private bool _observationPlanBuilt;
        private Ir.VectorRegisterSet _unobservedAluWrites;

        private Ir.Gen5VectorObservationPlan? _laneObservationPlan;
        private bool _laneObservationPlanBuilt;

        private void BeginInstruction(Gen5ShaderInstruction instruction)
        {
            _execKnownFull = _execRunOpen || IsExecKnownFull(instruction.Pc);
            _unobservedAluWrites = default;
            if (UnguardedWrites(instruction) is { IsEmpty: false } unguarded)
            {
                _unobservedAluWrites = unguarded;
                return;
            }

            // Only pure ALU destination writes participate. Memory, exports and
            // mask updates retain their guards even when their result is dead.
            if (_options.UnobservedAluWrites && _options.ExecGuardElision && _request.EnableExecGuardElision &&
                !PixelExecExcludesHelpers && !LaunchesWithExecMask && UnobservedWritesApply() &&
                instruction.Encoding is (Gen5ShaderEncoding.Vop1 or Gen5ShaderEncoding.Vop2 or
                    Gen5ShaderEncoding.Vop3 or Gen5ShaderEncoding.Vop3p) &&
                instruction.Control is not (Gen5DppControl or Gen5Dpp8Control))
            {
                if (!_observationPlanBuilt)
                {
                    _observationPlan = Ir.Gen5VectorObservationAnalysis.Analyze(
                        _request.Program, wave32: _waveLaneCount == 32, trackLaneSpills: _options.ExecLaneSpills);
                    _observationPlanBuilt = true;
                }
                _unobservedAluWrites = _observationPlan?.UnobservedWrites(instruction.Pc) ?? default;
            }
        }

        private bool UnobservedWritesApply() =>
            _options.UnobservedAluAllStages
                ? _stage is Gen5MslStage.Compute or Gen5MslStage.Pixel or Gen5MslStage.Vertex ||
                    (_stage == Gen5MslStage.Mesh && _waveLaneCount == 32 && Mesh.ThreadsPerThreadgroup <= 32)
                : _waveLaneCount == 32 && (_stage == Gen5MslStage.Compute ||
                    (_stage == Gen5MslStage.Mesh && Mesh.ThreadsPerThreadgroup <= 32));

        // Upstream 8b5ac76eb: a pixel wave starts with only its covered lanes in EXEC. A helper thread's memory atomic
        // has no effect and returns an undefined value, so a helper kept in the entry EXEC can spin for ever in a lock
        // its atomic never takes; a pixel program with a memory atomic (or DS_APPEND/DS_CONSUME) leaves its helpers out
        // of the entry EXEC. Whole-quad mode still brings them back for derivatives (ClampExecToLanes ballots every
        // running thread). EXEC then does not start full, so the elisions that assume it does are off.
        private bool PixelExecExcludesHelpers => _pixelExecExcludesHelpers ??=
            _stage == Gen5MslStage.Pixel &&
            _request.Program.Instructions.Any(static instruction => instruction.Opcode is "DsAppend" or "DsConsume" ||
                instruction.Opcode.StartsWith("ImageAtomic", StringComparison.Ordinal) ||
                instruction.Opcode.StartsWith("BufferAtomic", StringComparison.Ordinal) ||
                instruction.Opcode.StartsWith("GlobalAtomic", StringComparison.Ordinal) ||
                instruction.Opcode.StartsWith("FlatAtomic", StringComparison.Ordinal));

        private bool? _pixelExecExcludesHelpers;

        // The lanes the entry EXEC ballots: every running thread, or only the covered ones (PixelExecExcludesHelpers).
        // A compute thread outside the dispatch is in its simdgroup at entry (it leaves at the program's first
        // statement) but the hardware never launched it, so it has no EXEC bit.
        private string EntryLaneCondition =>
            _stage == Gen5MslStage.Compute ? "active" :
            PixelExecExcludesHelpers ? "!simd_is_helper_thread()" : "true";

        private bool IsExecKnownFull(uint pc)
        {
            if (!_options.ExecGuardElision || !_request.EnableExecGuardElision || PixelExecExcludesHelpers ||
                LaunchesWithExecMask)
            {
                return false;
            }

            _execFullPcs ??= Ir.Gen5ExecFullAnalysis.Analyze(
                _request.Program,
                wave32: _waveLaneCount == 32,
                trackLaneSpills: _options.ExecLaneSpills,
                trackWholeWave: _options.ExecWholeWave);
            return _execFullPcs.Contains(pc);
        }

        private bool ExecRunsApply => _options.ExecRuns && _options.ExecGuardElision && _request.EnableExecGuardElision;

        /// <summary>
        /// Whether a lane-local ALU instruction writes only registers no masked-off lane reads
        /// back (<see cref="Ir.Gen5LaneObservationAnalysis"/>): it is emitted unguarded, outside
        /// any EXEC run, so its destination's old value need not stay alive for the lanes
        /// EXEC clears. Multi-wave mesh shaders are left out, as for the older analysis.
        /// </summary>
        private bool IsUnobservedAluInstruction(Gen5ShaderInstruction instruction) =>
            !UnguardedWrites(instruction).IsEmpty;

        /// <summary>The registers a lane-local ALU instruction may write without its EXEC guard -
        /// the ones no masked-off lane reads back, and the shadowed ones (see
        /// <see cref="ShadowPlan"/>) - when they cover everything it writes; empty otherwise.</summary>
        private Ir.VectorRegisterSet UnguardedWrites(Gen5ShaderInstruction instruction)
        {
            if (!_options.ExecGuardElision || !_request.EnableExecGuardElision ||
                PixelExecExcludesHelpers || LaunchesWithExecMask ||
                IsExecKnownFull(instruction.Pc) || !IsLaneLocalAlu(instruction))
            {
                return default;
            }

            var dead = UnobservedLaneWrites(instruction.Pc);
            if (ShadowPlan is { } shadows && shadows.Unguarded.Contains(instruction.Pc))
            {
                dead = dead.Union(shadows.Shadowed);
            }

            return CoversVectorDestinations(instruction, dead) ? dead : default;
        }

        private Ir.VectorRegisterSet UnobservedLaneWrites(uint pc)
        {
            if (!_options.LaneExactUnobservedWrites ||
                !(_stage is Gen5MslStage.Compute or Gen5MslStage.Pixel or Gen5MslStage.Vertex ||
                    (_stage == Gen5MslStage.Mesh && _waveLaneCount == 32 && Mesh.ThreadsPerThreadgroup <= 32)))
            {
                return default;
            }

            if (!_laneObservationPlanBuilt)
            {
                _laneObservationPlan = Ir.Gen5LaneObservationAnalysis.Analyze(
                    _request.Program, wave32: _waveLaneCount == 32, trackLaneSpills: _options.ExecLaneSpills,
                    trackWholeWave: _options.ExecWholeWave, nestedMasks: _options.NestedMaskUnobservedWrites);
                _laneObservationPlanBuilt = true;
            }

            return _laneObservationPlan?.UnobservedWrites(pc) ?? default;
        }

        private static bool CoversVectorDestinations(Gen5ShaderInstruction instruction, Ir.VectorRegisterSet set)
        {
            if (set.IsEmpty)
            {
                return false;
            }

            var wide = instruction.Opcode.Contains("64", StringComparison.Ordinal);
            var any = false;
            foreach (var destination in instruction.Destinations)
            {
                if (destination.Kind != Gen5OperandKind.VectorRegister ||
                    !set.Contains(destination.Value) || (wide && !set.Contains(destination.Value + 1)))
                {
                    return false;
                }

                any = true;
            }

            return any;
        }

        private Ir.Gen5ExecShadowAnalysis.Plan? _shadowPlan;
        private bool _shadowPlanBuilt;

        /// <summary>
        /// EXEC shadows (<see cref="Ir.Gen5ExecShadowAnalysis"/>), for compute programs: the
        /// shadowed registers' lane-local ALU writes run unguarded and their masked-off lanes'
        /// values live in "vshN" between merges, which <see cref="EmitShadowMerges"/> writes before
        /// the instructions that may change EXEC or read the register across lanes. Left out where
        /// EXEC does not start full, for wave32 row reductions (their kept V_CNDMASK value is read
        /// in other lanes outside the instruction stream) and for linked shader calls.
        /// </summary>
        private Ir.Gen5ExecShadowAnalysis.Plan? ShadowPlan
        {
            get
            {
                if (_shadowPlanBuilt)
                {
                    return _shadowPlan;
                }

                _shadowPlanBuilt = true;
                if (!_options.ExecShadows || !_options.ExecGuardElision || !_request.EnableExecGuardElision ||
                    _stage != Gen5MslStage.Compute || LaunchesWithExecMask || WaveReductionsApply ||
                    _request.Program.Instructions.Any(static instruction => instruction.Control is
                        ShaderCallEntryControl or ShaderCallFaultControl or ShaderCallMatchControl or ShaderCallGroupControl))
                {
                    return null;
                }

                _shadowPlan = Ir.Gen5ExecShadowAnalysis.Analyze(
                    _request.Program,
                    wave32: _waveLaneCount == 32,
                    trackLaneSpills: _options.ExecLaneSpills,
                    trackWholeWave: _options.ExecWholeWave,
                    nestedMasks: _options.NestedMaskUnobservedWrites,
                    unguardable: IsLaneLocalAlu,
                    guarded: instruction => !IsExecKnownFull(instruction.Pc) &&
                        !CoversVectorDestinations(instruction, UnobservedLaneWrites(instruction.Pc)));
                _shadowPlan = RestrictShadows(_shadowPlan);
                return _shadowPlan;
            }
        }

        // Diagnostic, for bisecting a shadow plan on captured inputs: SHARPEMU_DIAG_MSL_EXEC_SHADOW_REGISTERS=<n,n-m,...>
        // keeps only those registers' shadows (their writes stay guarded otherwise, which is always sound).
        private static Ir.Gen5ExecShadowAnalysis.Plan? RestrictShadows(Ir.Gen5ExecShadowAnalysis.Plan? plan)
        {
            var text = Environment.GetEnvironmentVariable("SHARPEMU_DIAG_MSL_EXEC_SHADOW_REGISTERS");
            if (plan is null || string.IsNullOrWhiteSpace(text))
            {
                return plan;
            }

            Ir.VectorRegisterSet keep = default;
            foreach (var part in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                var bounds = part.Split('-');
                for (var register = uint.Parse(bounds[0]); register <= uint.Parse(bounds[^1]); register++)
                {
                    keep = keep.With(register);
                }
            }

            Ir.VectorRegisterSet Keep(Ir.VectorRegisterSet set) => set.Except(set.Except(keep));
            return plan with
            {
                Shadowed = Keep(plan.Shadowed),
                Selects = plan.Selects.ToDictionary(pair => pair.Key, pair => Keep(pair.Value)),
                Copies = plan.Copies.ToDictionary(pair => pair.Key, pair => Keep(pair.Value)),
            };
        }

        private readonly HashSet<uint> _shadowMergePcs = [];

        private static bool IsBranchTerminator(Gen5ShaderInstruction instruction) =>
            instruction.Opcode is "SEndpgm" or "SBranch" || instruction.Opcode.StartsWith("SCbranch", StringComparison.Ordinal);

        /// <summary>Refuses a block whose instructions the plan merges before but whose merges were
        /// never written: the plan's later writes run unguarded on the merge having happened, and
        /// a lost merge hands masked-off lanes another lane's value.</summary>
        private bool ShadowMergesEmitted(ShaderBlock block, out string error)
        {
            error = string.Empty;
            if (!_shadowPlanBuilt || _shadowPlan is not { } shadows)
            {
                return true;
            }

            var instructions = _request.Program.Instructions;
            for (var index = block.StartIndex; index < block.EndIndex; index++)
            {
                var pc = instructions[index].Pc;
                if ((!shadows.SelectsBefore(pc).IsEmpty || !shadows.CopiesBefore(pc).IsEmpty) && !_shadowMergePcs.Contains(pc))
                {
                    error = $"EXEC shadow merge before pc=0x{pc:X} ({instructions[index].Opcode}) was not emitted";
                    return false;
                }
            }

            return true;
        }

        private static string ShadowName(uint register) => $"vsh{register}";

        /// <summary>Merges the shadowed registers the plan names before an instruction: lanes EXEC
        /// has on keep the register, the others take the shadow, and both hold the result. Where
        /// no lane EXEC has off reads the register later (EXEC provably full, or the plan's
        /// copies) the register already holds every value a lane uses and the shadow takes a
        /// copy.</summary>
        private void EmitShadowMerges(Gen5ShaderInstruction instruction)
        {
            if (ShadowPlan is not { } shadows)
            {
                return;
            }

            _shadowMergePcs.Add(instruction.Pc);
            var selects = shadows.SelectsBefore(instruction.Pc);
            var copies = shadows.CopiesBefore(instruction.Pc);
            if (selects.IsEmpty && copies.IsEmpty)
            {
                return;
            }

            CloseExecRun();
            if (IsExecKnownFull(instruction.Pc))
            {
                copies = copies.Union(selects);
                selects = default;
            }

            foreach (var register in Ir.Gen5ExecShadowAnalysis.Members(selects))
            {
                Line($"v[{register}] = exec ? v[{register}] : {ShadowName(register)};");
                Line($"{ShadowName(register)} = v[{register}];");
            }

            foreach (var register in Ir.Gen5ExecShadowAnalysis.Members(copies))
            {
                Line($"{ShadowName(register)} = v[{register}];");
            }
        }

        /// <summary>The shadow variables' declarations. The initial value is never one a lane uses
        /// (the first merge after entry runs with every lane on), it only keeps the variable defined.</summary>
        private void DeclareShadows(StringBuilder source)
        {
            if (_shadowPlanBuilt && _shadowPlan is { } shadows)
            {
                foreach (var register in Ir.Gen5ExecShadowAnalysis.Members(shadows.Shadowed))
                {
                    source.AppendLine($"    uint {ShadowName(register)} = 0u;");
                }
            }
        }

        /// <summary>
        /// Whether an instruction may sit inside an EXEC run: a VALU operation whose every
        /// operand and result is a register of its own lane (no DPP, lane reads or writes,
        /// relative register numbers, interpolation), with no scalar result - no compare,
        /// carry, VCC write or scalar destination.
        /// </summary>
        private bool IsExecRunInstruction(Gen5ShaderInstruction instruction) =>
            ExecRunsApply && !IsExecKnownFull(instruction.Pc) && IsLaneLocalAlu(instruction);

        /// <summary>The instructions an EXEC run may hold, whatever EXEC is.</summary>
        private static bool IsLaneLocalAlu(Gen5ShaderInstruction instruction)
        {
            if (instruction.Encoding is not (Gen5ShaderEncoding.Vop1 or Gen5ShaderEncoding.Vop2 or
                    Gen5ShaderEncoding.Vop3 or Gen5ShaderEncoding.Vop3p) ||
                instruction.Control is Gen5DppControl or Gen5Dpp8Control or
                    Gen5Vop3Control { ScalarDestination: not null } or Gen5SdwaControl { ScalarDestination: not null })
            {
                return false;
            }

            var opcode = instruction.Opcode;
            if (opcode.StartsWith("VCmp", StringComparison.Ordinal) ||
                opcode.StartsWith("VReadlane", StringComparison.Ordinal) ||
                opcode.StartsWith("VReadfirstlane", StringComparison.Ordinal) ||
                opcode.StartsWith("VWritelane", StringComparison.Ordinal) ||
                opcode.StartsWith("VPermlane", StringComparison.Ordinal) ||
                opcode.StartsWith("VMovrel", StringComparison.Ordinal) ||
                opcode.StartsWith("VSwaprel", StringComparison.Ordinal) ||
                opcode.StartsWith("VInterp", StringComparison.Ordinal) ||
                opcode.StartsWith("VDivScale", StringComparison.Ordinal) ||
                opcode.Contains("Co", StringComparison.Ordinal) ||
                opcode is "VAddcU32" or "VSubbU32" or "VSubbrevU32" or "VMadU64U32" or "VMadI64I32" or "VNop")
            {
                return false;
            }

            foreach (var destination in instruction.Destinations)
            {
                if (destination.Kind != Gen5OperandKind.VectorRegister)
                {
                    return false;
                }
            }

            return true;
        }

        private void OpenExecRun()
        {
            if (_execRunOpen)
            {
                return;
            }

            Line("if (exec)");
            Line("{");
            _indent++;
            _execRunOpen = true;
            _execRunStart = _body.Length;
        }

        private void CloseExecRun()
        {
            if (!_execRunOpen)
            {
                return;
            }

            CheckExecRun(_execRunStart);
            _indent--;
            Line("}");
            _execRunOpen = false;
        }

        // What must never run in only some lanes: a cross-lane read, a wave-uniform result,
        // a derivative, a barrier or control flow out of the run.
        private static readonly string[] NotLaneLocal =
        [
            "sharpemu_ballot", "simd_", "quad_", "threadgroup_barrier", "sharpemu_wave", "sharpemu_lane <",
            "vcc =", "exec =", "scc =", "atomic_", "sharpemu_lds", "dfdx", "dfdy", "fwidth", ".sample(",
            "discard_fragment", "return", "break;", "continue;", "goto ", "pc =", "active =",
        ];

        private void CheckExecRun(int start)
        {
            if (ExecRunRefused)
            {
                return;
            }

            var text = _body.ToString(start, _body.Length - start);
            foreach (var token in NotLaneLocal)
            {
                if (text.Contains(token, StringComparison.Ordinal))
                {
                    ExecRunRefused = true;
                    return;
                }
            }

            // A scalar register written inside the run ("s[12] = ..." before renaming).
            for (var index = text.IndexOf("s[", StringComparison.Ordinal); index >= 0;
                 index = text.IndexOf("s[", index + 2, StringComparison.Ordinal))
            {
                if (index > 0 && (char.IsLetterOrDigit(text[index - 1]) || text[index - 1] == '_'))
                {
                    continue;
                }

                var close = text.IndexOf(']', index);
                if (close > 0 && close + 3 < text.Length && text.AsSpan(close + 1).TrimStart(' ').StartsWith("= "))
                {
                    ExecRunRefused = true;
                    return;
                }
            }
        }

        /// <summary>One statement behind the per-lane EXEC guard, or the statement alone
        /// where every lane is provably set.</summary>
        private string ExecGuarded(string statement) =>
            _execKnownFull ? statement : $"if (exec) {{ {statement} }}";

        /// <summary>Opens a multi-statement EXEC guard, or nothing where every lane is
        /// provably set. Paired with <see cref="EndExecGuard"/>.</summary>
        private void BeginExecGuard()
        {
            if (_execKnownFull)
            {
                return;
            }

            Line("if (exec)");
            Line("{");
            _indent++;
        }

        private void EndExecGuard()
        {
            if (_execKnownFull)
            {
                return;
            }

            _indent--;
            Line("}");
        }

        /// <summary>The EXEC term of a condition that also guards on something else, as a
        /// prefix that disappears when every lane is provably set.</summary>
        private string ExecCondition(string rest) =>
            _execKnownFull ? rest : $"exec && {rest}";

        /// <summary>A value that survives only where EXEC has the lane set — the form an
        /// export or a stage output takes, since those assign unconditionally.</summary>
        private string ExecSelect(string value, string previous) =>
            _execKnownFull ? value : $"exec ? {value} : {previous}";
    }
}
