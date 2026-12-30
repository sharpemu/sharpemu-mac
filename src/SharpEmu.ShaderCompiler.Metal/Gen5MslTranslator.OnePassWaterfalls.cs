// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;

namespace SharpEmu.ShaderCompiler.Metal;

// Waterfall loops run once (Ir/Gen5OnePassWaterfallAnalysis.cs has the guest's forms and the proof).
//
// A scalar register is a variable of the thread here, and Metal takes a texture, a buffer and an array index that differ between the
// lanes of a SIMD-group. So V_READFIRSTLANE gives each lane its own value, the instructions that count the lanes left are not
// emitted, EXEC ends without a lane, and the branch back is never taken. The rest of the body is emitted as ever.
//
// A lane outside EXEC now has an index of its own, made from whatever its registers hold. A bound buffer tests every offset, and the
// descriptor heap records nothing for a lane that is off; a scalar load through a guest address would report that address as a
// fault, so in such a body it asks EXEC first (PerLaneScalars).
public static partial class Gen5MslTranslator
{
    private static int _onePassWaterfalls;
    private static int _keptWaterfalls;

    /// <summary>Waterfall loops emitted as one pass since the process started, and those that stayed loops.</summary>
    public static (int OnePass, int Kept) WaterfallCounts => (Volatile.Read(ref _onePassWaterfalls), Volatile.Read(ref _keptWaterfalls));

    private sealed partial class CompilationContext
    {
        private static readonly bool WaterfallReport = Environment.GetEnvironmentVariable("SHARPEMU_MSL_WATERFALL_REPORT") == "1";

        private enum WaterfallRole : byte
        {
            FirstLane,
            Removed,
            Clear,
            Branch,
        }

        private Dictionary<uint, WaterfallRole>? _waterfallRoles;
        private List<(uint Head, uint Branch)> _waterfallRanges = [];

        private Dictionary<uint, WaterfallRole> WaterfallRoles
        {
            get
            {
                if (_waterfallRoles is not null)
                {
                    return _waterfallRoles;
                }

                _waterfallRoles = [];
                if (!_options.OnePassWaterfalls)
                {
                    return _waterfallRoles;
                }

                // The guest's wave, not the lanes that run here: a pixel wave64 runs as groups of 32 and keeps masks of 64. Only a
                // vertex program without a primitive shader does not say.
                bool? wave32 = VccIsLowHalfOnly ? true : _stage == Gen5MslStage.Vertex && _request.PrimitiveShader is null ? null : false;
                var singleMasks = MasksAreSingleWrites;
                var loops = Ir.Gen5OnePassWaterfallAnalysis.Analyze(_request.Program, wave32, singleMasks,
                    instruction => ScalarEffects(instruction, singleMasks).Reads, (pc, reason) =>
                    {
                        Interlocked.Increment(ref _keptWaterfalls);
                        if (WaterfallReport)
                        {
                            Console.Error.WriteLine($"[MSL][WATERFALL] 0x{_request.Hash:X16} pc=0x{pc:X4} kept: {reason}");
                        }
                    });
                foreach (var loop in loops)
                {
                    foreach (var pc in loop.FirstLanes)
                    {
                        _waterfallRoles.Add(pc, WaterfallRole.FirstLane);
                    }

                    foreach (var pc in loop.RemovedPcs)
                    {
                        _waterfallRoles.Add(pc, WaterfallRole.Removed);
                    }

                    _waterfallRoles.Add(loop.ClearPc, WaterfallRole.Clear);
                    _waterfallRoles.Add(loop.BranchPc, WaterfallRole.Branch);
                    _waterfallRanges.Add((loop.HeadPc, loop.BranchPc));
                    Interlocked.Increment(ref _onePassWaterfalls);
                    if (WaterfallReport)
                    {
                        Console.Error.WriteLine($"[MSL][WATERFALL] 0x{_request.Hash:X16} pc=0x{loop.HeadPc:X4} one pass: {loop.Kinds}");
                    }
                }

                return _waterfallRoles;
            }
        }

        /// <summary>Whether the instruction is one of those a waterfall loop run once has no use for, or has in another form.</summary>
        private bool IsWaterfallInstruction(Gen5ShaderInstruction instruction) => WaterfallRoles.ContainsKey(instruction.Pc);

        private bool IsUntakenWaterfallBranch(Gen5ShaderInstruction instruction) =>
            WaterfallRoles.TryGetValue(instruction.Pc, out var role) && role == WaterfallRole.Branch;

        /// <summary>Whether the scalars at an instruction are each lane's own.</summary>
        private bool PerLaneScalars(uint pc) => WaterfallRoles.Count != 0 && _waterfallRanges.Exists(range => pc >= range.Head && pc <= range.Branch);

        // The derivatives of the address of the image instruction at hand, where a lane may run it apart from its quad; else null.
        private (string X, string Y)? _quadGradients;

        /// <summary>The derivatives of a sample whose level comes from the quad, in a loop that runs once. Each lane has a texture of
        /// its own there, so a null one or the kind of texture makes lanes of one quad branch apart, and a derivative taken behind
        /// such a branch is not the quad's. This one is taken before all of them, from the four addresses the hardware takes.</summary>
        private (string X, string Y)? GradientsBeforeLaneBranches(Gen5ShaderInstruction instruction, Gen5ImageControl image)
        {
            if (!PerLaneScalars(instruction.Pc) || image.Unorm || !Ir.Gen5SingleLaneAnalysis.UsesImplicitDerivatives(instruction.Opcode))
            {
                return null;
            }

            var flags = Gen5ImageOpcodes.FlagsOf(instruction.Opcode);
            var fromLanes = TakesLevelFromLanes(flags);
            if (!fromLanes && _stage != Gen5MslStage.Pixel)
            {
                return null;
            }

            var address = SampleAddressOf(image, flags);
            var coordinates = Temp("float3", $"float3({string.Join(", ", Enumerable.Range(0, 3)
                .Select(component => component < address.Spatial ? ImageFloatAddress(image, address.Body + component) : "0.0f"))})");
            return fromLanes
                ? LaneQuadGradients(coordinates, "float3", null)
                : (Temp("float3", $"dfdx({coordinates})"), Temp("float3", $"dfdy({coordinates})"));
        }

        private bool TryEmitWaterfallInstruction(Gen5ShaderInstruction instruction, out string error)
        {
            error = string.Empty;
            switch (WaterfallRoles[instruction.Pc])
            {
                case WaterfallRole.FirstLane:
                    StoreScalar(instruction.Destinations[0].Value, Temp("uint", RawSource(instruction, 0)));
                    return true;
                case WaterfallRole.Clear:
                    // S_MOV EXEC, 0 in the encoding of the write it stands for, and the SCC of the count of lanes left.
                    if (!TryEmitInstruction(
                            instruction with
                            {
                                Encoding = Gen5ShaderEncoding.Sop1,
                                Opcode = instruction.Opcode.EndsWith("B64", StringComparison.Ordinal) ? "SMovB64" : "SMovB32",
                                Sources = [new Gen5Operand(Gen5OperandKind.EncodedConstant, 128)],
                            },
                            out error))
                    {
                        return false;
                    }

                    Line("scc = false;");
                    return true;
                default:
                    return true;
            }
        }
    }
}
