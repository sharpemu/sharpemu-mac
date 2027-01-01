// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.ShaderCompiler.Metal;

public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        // Pixel input slots V_INTERP_MOV reads one vertex of (P10/P20, or P1/P2 over
        // them), declared as metal::vertex_value<float4>: MSL 4.0 (macOS 26) on an Apple10
        // GPU. The request says whether the host can run that. Paired with a mesh function
        // that hands the vertex values over (PixelPerVertexInputsFromPrimitive), a slot is
        // instead three float4 inputs of per-primitive data, which every Apple7+ GPU reads.
        private readonly HashSet<uint> _perVertexAttributes = [];

        // Slots read only through P0, the provoking vertex, which a flat input gives.
        private readonly HashSet<uint> _flatParameterAttributes = [];

        // Slots that share a per-vertex input with a V_INTERP_MOV slot; true for a flat slot.
        private readonly Dictionary<uint, bool> _perVertexSourcedAttributes = [];

        // Slots that read another slot's declared input, keyed by slot.
        private readonly Dictionary<uint, uint> _sharedPixelInputs = [];

        // Smooth slots that read their param's vertices only because a flat slot shares the param.
        private readonly HashSet<uint> _smoothSharedOwners = [];

        // The [[barycentric_coord]] qualifiers, or null when the input is not declared.
        // MSL 3.2 allows only one barycentric input; the MSL 4.0 path accepts both.
        private string? _perspectiveBarycentric;
        private string? _linearBarycentric;

        private bool ReconstructPerspectiveBarycentrics => PerVertexInputsFromPrimitive &&
            _perspectiveBarycentric is not null && _linearBarycentric is not null;

        private string PerspectiveBarycentricField => ReconstructPerspectiveBarycentrics
            ? "sharpemu_bary_persp"
            : "sharpemu_in.sharpemu_bary_persp";
        private const string LinearBarycentricField = "sharpemu_in.sharpemu_bary_linear";
        private const string VertexWInputName = "sharpemu_vertex_w";

        private static readonly string[] VertexIndexNames = ["first", "second", "third"];

        // The host interpolants that replace the program's hand interpolations, and where
        // (ShaderCompileRequest.PixelManualInterpolation); the slots they read become flat.
        private Gen5ManualInterpolationPlan? _manualInterpolation;
        private ILookup<uint, Gen5InterpolationRewrite>? _interpolationRewrites;
        private string? _manualInterpolationFailure;

        // Set when a last-provoking-vertex draw reads a flat slot in a way this translator, like upstream's, cannot give.
        private string? _provokingVertexLastFailure;

        private bool IsFlatShadedSlot(uint attribute) => (PixelInputControl(attribute) & 0x400u) != 0;

        private bool IsCustomInterpolated(uint attribute) =>
            attribute < 32 && (_request.PixelCustomInterpolationMask & (1u << (int)attribute)) != 0;

        // Upstream Gen5SpirvTranslator.Interpolation.cs:70: with last-vertex flat shading the guest's P10 (V_INTERP_MOV
        // selector 0) of a FLAT_SHADE slot that is neither custom nor packed holds the flat value, so it reads the native
        // flat input and needs no vertex values. The host draws such a pipeline with each primitive rotated so that the
        // guest's last vertex is Metal's (first) provoking one (MetalPrimitiveRewrite.LastProvoking), which is the value
        // a flat input then holds.
        private bool IsLastVertexFlatMove(Gen5ShaderInstruction instruction, Gen5InterpolationControl control) =>
            _request.PixelProvokingVertexLast && instruction.Opcode == "VInterpMovF32" && control.Parameter == 0 &&
            IsFlatShadedSlot(control.Attribute) && !IsCustomInterpolated(control.Attribute) &&
            !IsPackedPixelAttribute(control.Attribute);

        // Upstream's refusal (Interpolation.cs:81, Gen5SpirvTranslator.cs:1139): in last provoking vertex mode a flat slot
        // read through its vertices (any other V_INTERP_MOV, a packed slot, an f16 form with per-vertex inputs) or sharing
        // a per-vertex slot's input has no defined per-vertex value order, so the shader is refused rather than given the
        // first vertex's values.
        private string? ProvokingVertexLastFailure()
        {
            if (!_request.PixelProvokingVertexLast)
            {
                return null;
            }

            var perVertexHost = _request.SupportsPerVertexPixelInputs || PerVertexInputsFromPrimitive;
            var instructions = _request.Program.Instructions;
            for (var index = 0; index < instructions.Count; index++)
            {
                var instruction = instructions[index];
                if (instruction.Control is not Gen5InterpolationControl control || !IsFlatShadedSlot(control.Attribute) ||
                    _defaultPixelAttributes.Contains(control.Attribute))
                {
                    continue;
                }

                // Upstream's liveFirst (Interpolation.cs:76-82): a custom-interpolated flat slot's V_INTERP_P1 whose
                // result is observed before a V_INTERP_P2 completes it reads the slot's vertices.
                if ((instruction.Opcode == "VInterpMovF32" && !IsLastVertexFlatMove(instruction, control)) ||
                    (instruction.Opcode == "VInterpP1F32" && IsCustomInterpolated(control.Attribute) &&
                        FirstPhaseNeedsVertices(index, control)) ||
                    IsPackedPixelAttribute(control.Attribute) ||
                    (IsHalfInterpolation(instruction.Opcode) && perVertexHost))
                {
                    return $"{instruction.Opcode} requires unsupported explicit per-vertex reads of flat attribute " +
                        $"{control.Attribute} in last provoking vertex mode";
                }
            }

            foreach (var (attribute, _) in _perVertexSourcedAttributes)
            {
                // Beside a slot that only interpolates, vertex 0 is the provoking vertex as in a flat input: the host
                // rotates each primitive's vertices together with their barycentrics.
                if (IsFlatShadedSlot(attribute) && !_smoothSharedOwners.Contains(_sharedPixelInputs[attribute]))
                {
                    return $"Flat attribute {attribute} shares a per-vertex input in last provoking vertex mode";
                }
            }

            return null;
        }

        // Upstream FirstPhaseNeedsVertices: whether the V_INTERP_P1 at index is observed on its own, i.e. its result is
        // read (or the program cannot be followed) before a V_INTERP_P2 of the same slot overwrites it as the pair's end.
        private bool FirstPhaseNeedsVertices(int index, Gen5InterpolationControl control)
        {
            var instructions = _request.Program.Instructions;
            if (instructions[index].Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } first, ..])
            {
                return true;
            }

            var register = first.Value;
            for (var next = index + 1; next < instructions.Count; next++)
            {
                var instruction = instructions[next];
                if (instruction.Opcode == "SEndpgm")
                {
                    return false;
                }

                if (instruction.Opcode == "VInterpP2F32" && instruction.Control == control &&
                    instruction.Destinations is [{ Kind: Gen5OperandKind.VectorRegister } destination, ..] &&
                    destination.Value == register && instruction.Sources[0] != Gen5Operand.Vector(register))
                {
                    return false;
                }

                if (!Ir.Gen5VectorObservationAnalysis.PreservesUnreadVector(instruction, register))
                {
                    return true;
                }
            }

            return false;
        }

        private bool IsManuallyInterpolated(uint attribute) =>
            _manualInterpolation is { } plan && attribute < 32 && (plan.Attributes & (1u << (int)attribute)) != 0;

        // A slot whose fetched values only feed interpolations the host does: its input is not declared, so the vertex
        // stage need not write the param.
        private bool IsUnreadInput(uint attribute) =>
            _manualInterpolation is { } plan && attribute < 32 && (plan.UnreadAttributes & (1u << (int)attribute)) != 0;

        private bool TravelsAsHalves(Gen5Interpolant interpolant) => interpolant.TravelsAsHalves(SampleZeroState);

        /// <summary>True when the program reads every vertex's value of some input.</summary>
        private bool UsesPerVertexPixelInputs => _perVertexAttributes.Count != 0;

        /// <summary>True when those values come from per-primitive data, not vertex_value.</summary>
        private bool PerVertexInputsFromPrimitive => _request.PixelPerVertexInputsFromPrimitive;

        /// <summary>True when the program declares a vertex_value input, which only MSL 4.0 compiles.</summary>
        private bool UsesVertexValueInputs => UsesPerVertexPixelInputs && !PerVertexInputsFromPrimitive;

        private uint EnabledPixelInputs => _pixelInputAddress & _pixelInputEnable;

        // The barycentrics whose input VGPRs are written: every one the draw enables when the program interpolates by
        // hand, else those it reads for something else than an interpolation.
        private uint SeededBarycentrics => EnabledPixelInputs &
            (Gen5ManualInterpolation.PerspectiveInputs | Gen5ManualInterpolation.LinearInputs) &
            (UsesPerVertexPixelInputs ? uint.MaxValue : _manualInterpolation?.Barycentrics ?? 0);

        // SPI_PS_INPUT_CNTL for a slot: OFFSET in [4:0], FLAT_SHADE in bit 10.
        private uint PixelInputControl(uint attribute) =>
            attribute < (uint)_pixelInputCntl.Length ? _pixelInputCntl[attribute] : attribute;

        // Packed FP16 interpolants (upstream 8c32abf9dd). A param the pixel program reads as two f16 halves per dword
        // (SPI_PS_INPUT_CNTL.FP16_INTERP_MODE or a V_INTERP_*_F16 HIGH read, Gen5PixelInputMapping.PackedLocations)
        // carries bit patterns, not floats: the vertex or mesh stage exports it as uint4 (the shared engine names it in
        // ShaderCompileRequest.PackedParameterMask, computed with the same function) and the pixel stage declares it
        // uint4, flat or per vertex. A float varying is not a safe carrier: an interpolated one turns f32 NaNs into
        // FLT_MAX and flushes f32 denormals (MetalPackedVaryingProbeTests, Apple9), and a pair whose high half is +0
        // or an f16 subnormal is an f32 denormal. The layout matches the SPIR-V translator's (uvec4 exports at the
        // guest location, uvec4 per-vertex pixel inputs).
        private uint _packedPixelLocations;

        private bool IsPackedParameter(uint location) =>
            _stage is Gen5MslStage.Vertex or Gen5MslStage.Mesh &&
            location < 32 && (_request.PackedParameterMask & (1u << (int)location)) != 0;

        private string ParameterType(uint location) => IsPackedParameter(location) ? "uint4" : "float4";

        private bool IsPackedPixelAttribute(uint attribute) =>
            _stage == Gen5MslStage.Pixel &&
            (_packedPixelLocations & (1u << (int)(PixelInputControl(attribute) & 0x1Fu))) != 0;

        // A flat slot of f16 halves (Gen5PixelInputMapping.FlatHalfSlots): its P10 and P20 are zero.
        private uint _flatHalfAttributes;

        private bool IsFlatHalfAttribute(uint attribute) =>
            attribute < 32 && (_flatHalfAttributes & (1u << (int)attribute)) != 0;

        // A packed param export: the four registers' bits, unconverted. A disabled component keeps what an earlier
        // export of the location wrote (zero before any), as the SPIR-V translator's does. A compressed export holds
        // one f16 per component, which has no packed pair to carry.
        private bool EmitPackedParameterExport(Gen5ShaderInstruction instruction, Gen5ExportControl export, string field)
        {
            if (export.Compressed)
            {
                throw new NotSupportedException(
                    $"A packed FP16 parameter export (target {export.Target}) needs two halves per component, but a compressed EXP supplies one.");
            }

            var values = new string[4];
            for (var component = 0; component < 4; component++)
            {
                values[component] = (export.EnableMask & (1u << component)) != 0
                    ? $"v[{instruction.Sources[component].Value}]"
                    : $"{field}[{component}]";
            }

            var exported = $"uint4({values[0]}, {values[1]}, {values[2]}, {values[3]})";
            if (_stage == Gen5MslStage.Mesh)
            {
                Line(ExecGuarded($"{field} = {exported};"));
                EmitInterpolantExports(export.Target - Gen5NggExports.FirstParameterTarget, field);
            }
            else
            {
                Line($"{field} = {ExecSelect(exported, field)};");
                EmitInterpolantExports(export.Target - 32, field);
            }

            return true;
        }

        /// <summary>
        /// Decides how every V_INTERP slot is declared, before any block is emitted.
        /// Mirrors the SPIR-V translator's DeclareInterpolationParameters and its slot
        /// grouping, except that a slot read only through P0 stays a flat input even
        /// when per-vertex inputs exist: flat is exactly P0 and needs no MSL 4.0.
        /// </summary>
        private void ClassifyPixelInputs()
        {
            _packedPixelLocations = Gen5PixelInputMapping.PackedLocations(_request.Program, _pixelInputCntl);
            _flatHalfAttributes = Gen5PixelInputMapping.FlatHalfSlots(
                _request.Program, _pixelInputCntl, _request.PixelCustomInterpolationMask);
            if (_request.PixelManualInterpolation)
            {
                _manualInterpolation = ManualInterpolationCache.Analyze(
                    _request.Program, _pixelInputCntl, _request.PixelCustomInterpolationMask, _pixelInputAddress,
                    _request.PixelGuestWave32, out var reason);
                _manualInterpolationFailure = _manualInterpolation is null ? reason : null;
                _interpolationRewrites = _manualInterpolation?.Rewrites.ToLookup(rewrite => rewrite.Pc);
                PackInterpolants();
            }

            foreach (var attribute in _pixelAttributes)
            {
                if (!NeedsVertexValues(attribute))
                {
                    if (IsManuallyInterpolated(attribute))
                    {
                        // A smooth slot of a param a flat slot reads: the host interpolates a copy of the param for
                        // it (Gen5ManualInterpolation), so the slot reads the flat slot's input.
                        _flatParameterAttributes.Add(attribute);
                    }

                    continue;
                }

                // A FLAT_SHADE slot of f16 halves has zero P10 and P20, so every read is of P0: a flat input is
                // exact, with or without per-vertex inputs.
                if (ReadsOnlyTheProvokingVertex(attribute) || IsManuallyInterpolated(attribute) || IsFlatHalfAttribute(attribute))
                {
                    _flatParameterAttributes.Add(attribute);
                }
                else if (_request.SupportsPerVertexPixelInputs || PerVertexInputsFromPrimitive)
                {
                    _perVertexAttributes.Add(attribute);
                }
            }

            // Several PS input slots may read one VS parameter (the guest compiler emits a
            // slot per use). Slots of one kind share one host input; when a V_INTERP_MOV
            // slot is among them, the others read the per-vertex values (interpolated as the
            // guest does, or vertex 0 for a flat slot).
            bool IsFlatSlot(uint attribute) =>
                (PixelInputControl(attribute) & 0x400u) != 0 ||
                _flatParameterAttributes.Contains(attribute);

            foreach (var group in _pixelAttributes.GroupBy(attribute =>
                         PixelInputControl(attribute) & 0x1Fu))
            {
                var perVertexOwner = group.Where(_perVertexAttributes.Contains).Cast<uint?>().FirstOrDefault();
                if (perVertexOwner is null && (_request.SupportsPerVertexPixelInputs || PerVertexInputsFromPrimitive) &&
                    Gen5PixelInputMapping.SharesSmoothFlatParameters && group.Any(IsFlatSlot))
                {
                    // A smooth and a flat slot of one param (one title's hair strands: coverage beside the strand number;
                    // its layered ground: a blend weight beside the material number). Metal gives a [[user]] name one
                    // interpolation and one member, and the vertex stage writes the param under its one name, so an
                    // input of its own for the second slot read zero: every strand dithered alike and shaded as the
                    // first one. The smooth slot reads the vertices instead, and the flat one vertex 0.
                    perVertexOwner = group.Where(attribute => !IsFlatSlot(attribute)).Cast<uint?>().FirstOrDefault();
                    if (perVertexOwner is { } smooth)
                    {
                        _perVertexAttributes.Add(smooth);
                        _smoothSharedOwners.Add(smooth);
                    }
                }

                var owners = new Dictionary<bool, uint>();
                foreach (var attribute in group)
                {
                    if (perVertexOwner is { } perVertex)
                    {
                        if (attribute != perVertex)
                        {
                            _sharedPixelInputs.Add(attribute, perVertex);
                            if (!_perVertexAttributes.Contains(attribute))
                            {
                                _perVertexSourcedAttributes.Add(attribute, IsFlatSlot(attribute));
                            }
                        }

                        continue;
                    }

                    // Smooth slots of one parameter share one input, interpolated where the
                    // first of them is: the vertex program writes the location once.
                    var flat = IsFlatSlot(attribute);
                    if (owners.TryGetValue(flat, out var owner))
                    {
                        _sharedPixelInputs.Add(attribute, owner);
                    }
                    else
                    {
                        owners.Add(flat, attribute);
                    }
                }
            }

            // A V_INTERP_P1/P2 over a per-vertex slot reads the I/J barycentrics from the
            // input VGPRs, so those are seeded from [[barycentric_coord]], as are the ones a
            // program reads for something else than an interpolation. MSL 3.2 only
            // accepts center_perspective/center_no_perspective on these built-ins, even
            // when SAMPLE or CENTROID is the only enabled guest location. Use the same
            // center approximation as mixed locations; exact multisample locations need
            // a separate implementation. Ordinary user interpolants keep their qualifiers.
            var seeded = SeededBarycentrics;
            if ((seeded & Gen5ManualInterpolation.PerspectiveInputs) != 0)
            {
                _perspectiveBarycentric = "center_perspective";
            }

            if ((seeded & Gen5ManualInterpolation.LinearInputs) != 0)
            {
                _linearBarycentric = "center_no_perspective";
            }
        }

        // Metal hands at most 124 scalars from one stage to the next, one float4 less than the guest's 32 parameters. A
        // pipeline over that cannot be created, which ends the process, so the program is refused instead. The pixel side
        // counts the inputs it declares; a mesh counts all it declares, read or not: its position is four scalars, every
        // other system field (all clip distances together) one.
        private const int MaximumInterfaceScalars = 124;

        private string? InterfaceLimitFailure()
        {
            int scalars;
            if (_stage == Gen5MslStage.Pixel)
            {
                scalars = 4 * (_manualInterpolation?.Interpolants.Count(interpolant => !IsPacked(interpolant)) ?? 0) + 4 * PackedVectorCount + (ReconstructPerspectiveBarycentrics ? 3 : 0) +
                    ((EnabledPixelInputs & (1u << 13)) != 0 ? 1 : 0) + // the layer, from ANCILLARY
                    _pixelAttributes.Where(attribute => !_sharedPixelInputs.ContainsKey(attribute) && !IsUnreadInput(attribute) && !IsPackedSmooth(attribute))
                        .Sum(attribute => PerVertexInputsFromPrimitive && _perVertexAttributes.Contains(attribute) ? 12 : 4);
            }
            else if (_stage == Gen5MslStage.Mesh)
            {
                var perVertex = MeshPerVertexLocations.Count();
                scalars = 4 + 4 * (_vertexOutputs.Count + Gen5InterpolantPacking.Count(_request.VertexInterpolants).Vectors) + 12 * perVertex + (perVertex != 0 ? 3 : 0) +
                    (_writesPointSize ? 1 : 0) + (_writesLayer ? 1 : 0) + (_writesViewportIndex ? 1 : 0) + (HostClipDistanceCount != 0 ? 1 : 0);
            }
            else
            {
                return null;
            }

            return scalars <= MaximumInterfaceScalars
                ? null
                : $"the {_stage} stage's interface takes {scalars} scalars, Metal allows {MaximumInterfaceScalars}";
        }

        /// <summary>The Gen5PsIn members for the V_INTERP slots and the pixel system inputs.</summary>
        private void EmitPixelInputMembers(StringBuilder source)
        {
            var attributes = _pixelAttributes.Where(attribute => !_sharedPixelInputs.ContainsKey(attribute)).ToArray();
            // A packed input keeps its guest export location even when another slot needs a host location of its
            // own (the SPIR-V translator's order): the vertex stage writes the packed param as uint4 only there.
            if (_packedPixelLocations != 0)
            {
                attributes = attributes.OrderByDescending(IsPackedPixelAttribute).ToArray();
            }

            var locations = Gen5PixelInputMapping.ResolveLocations(_pixelInputCntl, attributes);
            for (var index = 0; index < attributes.Length; index++)
            {
                var attribute = attributes[index];
                if (IsUnreadInput(attribute) || IsPackedSmooth(attribute))
                {
                    // Its location stays taken, so the other slots keep theirs.
                    continue;
                }

                if (_perVertexAttributes.Contains(attribute) && PerVertexInputsFromPrimitive)
                {
                    // Named by the param the slot reads (SPI_PS_INPUT_CNTL.OFFSET), as the
                    // mesh function names the primitive's copies of it.
                    for (var vertex = 0u; vertex < 3u; vertex++)
                    {
                        source.AppendLine(
                            $"    {PixelInputType(attribute)} attr{attribute}_v{vertex} " +
                            $"[[user({PerVertexInputName(PixelInputControl(attribute) & 0x1Fu, vertex)})]];");
                    }

                    continue;
                }

                if (locations[index] < 32)
                {
                    _pixelInputLocationMask |= 1u << (int)locations[index];
                }

                if (_perVertexAttributes.Contains(attribute))
                {
                    source.AppendLine(
                        $"    vertex_value<{PixelInputType(attribute)}> attr{attribute} [[user(locn{locations[index]})]];");
                    continue;
                }

                // An integer input is flat in Metal; a packed slot that is not flat refuses to interpolate it
                // (TryEmitInterpolation), so its bits are never weighted.
                var flatInput = (PixelInputControl(attribute) & 0x400u) != 0 ||
                    _flatParameterAttributes.Contains(attribute) || IsPackedPixelAttribute(attribute);
                if (!flatInput && SampleZeroInterpolant(InterpolationBit(attribute)) is { } sampleZero)
                {
                    // Read at sample 0's programmed location (PixelSampleZero) through interpolate_at_offset.
                    source.AppendLine($"    {sampleZero} attr{attribute} [[user(locn{locations[index]})]];");
                    continue;
                }

                var qualifier = flatInput
                    ? ", flat"
                    : HostBarycentricQualifier(InterpolationBit(attribute)) is { } mode ? $", {mode}" : string.Empty;
                source.AppendLine($"    {PixelInputType(attribute)} attr{attribute} [[user(locn{locations[index]}){qualifier}]];");
            }

            EmitPackedInputMembers(source);
            foreach (var interpolant in _manualInterpolation?.Interpolants ?? [])
            {
                if (IsPacked(interpolant))
                {
                    continue;
                }

                var field = InterpolantField(interpolant.Location, interpolant.Kind);
                var halves = TravelsAsHalves(interpolant);
                var name = InterpolantName(interpolant.Location, interpolant.Kind, halves);
                if (SampleZeroInterpolant((int)interpolant.Barycentric) is { } sampleZero)
                {
                    source.AppendLine($"    {sampleZero} {field} [[user({name})]];");
                    continue;
                }

                var mode = HostBarycentricQualifier((int)interpolant.Barycentric) is { } qualifier ? $", {qualifier}" : string.Empty;
                source.AppendLine($"    {(halves ? "half4" : "float4")} {field} [[user({name}){mode}]];");
            }

            if (ReconstructPerspectiveBarycentrics)
            {
                source.AppendLine($"    float3 sharpemu_vertex_w [[user({VertexWInputName}), flat]];");
            }
            else if (_perspectiveBarycentric is not null)
            {
                source.AppendLine($"    float3 sharpemu_bary_persp [[barycentric_coord, {_perspectiveBarycentric}]];");
            }

            if (_linearBarycentric is not null)
            {
                source.AppendLine($"    float3 sharpemu_bary_linear [[barycentric_coord, {_linearBarycentric}]];");
            }

            if (DeclaresSampleZeroEdgeInput)
            {
                source.AppendLine($"    float3 {SampleZeroEdgeInput} [[barycentric_coord, center_no_perspective]];");
            }

            // FRONT_FACE and ANCILLARY are VGPRs the hardware fills for pixel shaders that
            // enable them; SAMPLE_COVERAGE is the pixel's coverage mask.
            var enabled = EnabledPixelInputs;
            if ((enabled & (1u << 12)) != 0)
            {
                source.AppendLine("    bool sharpemu_front_facing [[front_facing]];");
            }

            if ((enabled & (1u << 13)) != 0)
            {
                source.AppendLine("    uint sharpemu_layer [[render_target_array_index]];");
            }

            if ((enabled & (1u << 14)) != 0)
            {
                source.AppendLine("    uint sharpemu_sample_mask [[sample_mask]];");
            }
        }

        private void EmitBarycentricReconstruction(StringBuilder source)
        {
            if (!ReconstructPerspectiveBarycentrics) return;

            // Perspective weights are (linear_i / clip_w_i) / sum(linear_j / clip_w_j).
            // The mesh hands clip W in primitive vertex order, so the 3.2 fragment needs
            // only one built-in instead of the illegal pair of barycentric declarations.
            source.AppendLine($"    float3 sharpemu_bary_persp = {LinearBarycentricField} / sharpemu_in.sharpemu_vertex_w;");
            source.AppendLine("    sharpemu_bary_persp /= dot(sharpemu_bary_persp, float3(1.0f));");
        }

        private string PixelInputField(uint attribute)
        {
            var owner = _sharedPixelInputs.TryGetValue(attribute, out var shared) ? shared : attribute;
            return ReadsAttributeAtSampleZero(owner) ? $"{SampleZeroLocalPrefix}attr{owner}" : $"sharpemu_in.attr{owner}";
        }

        private string PixelInputType(uint attribute) => IsPackedPixelAttribute(attribute) ? "uint4" : "float4";

        // One vertex's channel of an input as f32 (a packed input's bits reinterpreted, as the SPIR-V translator's
        // LoadVertex bitcasts them), and as its 32 bits.
        private string VertexValue(string field, uint vertex, uint channel, bool packed = false) => packed
            ? $"as_type<float>({StoredVertexValue(field, vertex, channel)})"
            : StoredVertexValue(field, vertex, channel);

        private string VertexBits(string field, uint vertex, uint channel, bool packed) => packed
            ? StoredVertexValue(field, vertex, channel)
            : $"as_type<uint>({StoredVertexValue(field, vertex, channel)})";

        private string StoredVertexValue(string field, uint vertex, uint channel) => PerVertexInputsFromPrimitive
            ? $"{field}_v{vertex}[{channel}]"
            : $"{field}.get(vertex_index::{VertexIndexNames[vertex]})[{channel}]";

        // A packed slot's bits, with the half no parameter feeds (SPI_PS_INPUT_CNTL) at its default value.
        private string WithDefaultHalf(uint attribute, uint channel, string bits)
        {
            var (mask, value) = Gen5PixelInputMapping.DefaultChannel(PixelInputControl(attribute), channel);
            return mask == 0 ? bits : $"(({bits} & 0x{~mask:X8}u) | 0x{value:X8}u)";
        }

        // A flat slot read from a per-vertex input: vertex 0, the provoking vertex.
        private void EmitPerVertexSourcedFlat(Gen5InterpolationControl interpolation, uint destination)
        {
            var field = PixelInputField(interpolation.Attribute);
            var packed = IsPackedPixelAttribute(interpolation.Attribute);
            StoreVector(destination, packed
                ? WithDefaultHalf(interpolation.Attribute, interpolation.Channel, VertexBits(field, 0, interpolation.Channel, packed))
                : AsUInt(VertexValue(field, 0, interpolation.Channel, packed)));
        }

        // V_INTERP_MOV P10/P20/P0 and V_INTERP_P1/P2 over the three vertex values: P0 + I(P1 - P0) + J(P2 - P0) in the
        // guest's order, so equal vertex values stay exact whatever the host's weights sum to, and with the guest's own
        // I/J registers (perspective or linear, and where they are evaluated). A custom-interpolated flat slot, or a move,
        // hands the raw vertex values instead of the deltas.
        private bool TryEmitInterpolationParameter(
            Gen5ShaderInstruction instruction,
            Gen5InterpolationControl interpolation,
            uint destination,
            out string error)
        {
            error = string.Empty;
            var custom = IsCustomInterpolated(interpolation.Attribute) &&
                (instruction.Opcode == "VInterpMovF32" || IsFlatShadedSlot(interpolation.Attribute));
            var field = PixelInputField(interpolation.Attribute);
            // A slot without a parameter holds one constant at every vertex.
            var defaults = _defaultPixelAttributes.Contains(interpolation.Attribute);
            var packed = defaults || IsPackedPixelAttribute(interpolation.Attribute);
            // A FLAT_SHADE slot of f16 halves has no vertex differences: P10 and P20 are zero, so every form gives P0
            // (the SPIR-V translator's LoadParameter), which its flat input holds, or vertex 0 of the per-vertex input
            // a smooth slot of the param has it share.
            var flatHalves = defaults ? !custom : IsFlatHalfAttribute(interpolation.Attribute);
            var flatInput = flatHalves && !_perVertexSourcedAttributes.ContainsKey(interpolation.Attribute);
            string VertexBits(string field, uint vertex, uint channel, bool packed) => defaults
                ? $"0x{Gen5PixelInputMapping.DefaultChannel(PixelInputControl(interpolation.Attribute), channel).Bits:X8}u"
                : packed
                    ? WithDefaultHalf(interpolation.Attribute, channel,
                        flatInput ? $"{field}[{channel}]" : this.VertexBits(field, vertex, channel, packed))
                    : flatInput ? $"as_type<uint>({field}[{channel}])" : this.VertexBits(field, vertex, channel, packed);
            string VertexValue(string field, uint vertex, uint channel, bool packed) => packed
                ? $"as_type<float>({VertexBits(field, vertex, channel, packed)})"
                : flatInput ? $"{field}[{channel}]" : this.VertexValue(field, vertex, channel);

            string Parameter(uint mode)
            {
                if (flatHalves && mode < 2)
                {
                    return "0.0f";
                }

                var value = VertexValue(field, (mode + 1) % 3, interpolation.Channel, packed);
                return !custom && mode < 2
                    ? $"({value} - {VertexValue(field, 0, interpolation.Channel, packed)})"
                    : value;
            }

            // The f16 forms read one half of each vertex's 32-bit parameter (HIGH picks the
            // upper one). P10/P20 are the vertex differences rounded to f16, as AnyPS5 reads
            // them; a custom-interpolated slot hands the raw vertex halves instead.
            var half = interpolation.High ? 1 : 0;
            string HalfVertex(uint vertex) =>
                $"(float)as_type<half2>({VertexBits(field, vertex, interpolation.Channel, packed)})[{half}]";
            string HalfParameter(uint mode)
            {
                if (flatHalves && mode < 2)
                {
                    return "0.0f";
                }

                var value = HalfVertex((mode + 1) % 3);
                return !custom && mode < 2 ? $"(float)half({value} - {HalfVertex(0)})" : value;
            }

            string result;
            switch (instruction.Opcode)
            {
                case "VInterpMovF32":
                {
                    var mode = interpolation.Parameter;
                    if (mode >= 3)
                    {
                        error = "reserved interpolation parameter selector";
                        return false;
                    }

                    if (packed && mode == 2 || flatHalves)
                    {
                        // P0 (or a flat slot's zero difference) is the bits themselves.
                        StoreVector(destination, mode == 2 ? VertexBits(field, 0, interpolation.Channel, packed) : "0u");
                        return true;
                    }

                    result = Parameter(mode);
                    break;
                }

                case "VInterpP1F32" or "VInterpP2F32" when defaults:
                    result = Parameter(2);
                    break;

                case "VInterpP1F32" or "VInterpP2F32":
                {
                    var firstPhase = instruction.Opcode == "VInterpP1F32";
                    var source = InterpolationSource(instruction, interpolation, 0);
                    result = $"({Parameter(firstPhase ? 0u : 1u)} * {source} + " +
                        $"{(firstPhase ? Parameter(2) : AsFloat($"v[{destination}]"))})";
                    break;
                }

                // P10 * I + P0 (or + S2's half), rounded once to f32 (AnyPS5 measured RDNA2).
                case "VInterpP1llF16":
                    result = $"fma({HalfParameter(0)}, {InterpolationSource(instruction, interpolation, 0)}, {HalfParameter(2)})";
                    break;
                case "VInterpP1lvF16":
                {
                    var origin = InterpolationSourceModifiers(interpolation, 1,
                        $"(float)as_type<half2>({SourceExpression(instruction.Sources[1], instruction)})[{half}]");
                    result = $"fma({HalfParameter(0)}, {InterpolationSource(instruction, interpolation, 0)}, {origin})";
                    break;
                }

                // P20 * J + S2.f32, rounded to f16 into the low half (the high one with
                // op_sel[3]); the other half is kept, like the other f16 VOP3 results.
                case "VInterpP2F16":
                {
                    var sum = $"fma({HalfParameter(1)}, {InterpolationSource(instruction, interpolation, 0)}, " +
                        $"{InterpolationSource(instruction, interpolation, 1)})";
                    StoreVector(destination,
                        HalfResult(destination, ApplyInterpolationOutputModifiers(interpolation, sum), interpolation.HighDestination));
                    return true;
                }

                default:
                    error = $"unsupported interpolation opcode {instruction.Opcode}";
                    return false;
            }

            StoreVector(destination, AsUInt(ApplyInterpolationOutputModifiers(interpolation, result)));
            return true;
        }

        // An f32 result rounded to f16 into one half of a register, which keeps the other.
        private static string HalfResult(uint register, string value, bool high)
        {
            var narrowed = $"(uint)as_type<ushort>(half({value}))";
            return high
                ? $"((v[{register}] & 0x0000FFFFu) | ({narrowed} << 16))"
                : $"((v[{register}] & 0xFFFF0000u) | {narrowed})";
        }

        private static bool IsHalfInterpolation(string opcode) =>
            opcode is "VInterpP1llF16" or "VInterpP1lvF16" or "VInterpP2F16";

        // A slot needs every vertex's value when a program reads its parameters (V_INTERP_MOV),
        // its 16-bit halves (the f16 forms), or modifies the I/J it is interpolated with.
        private bool NeedsVertexValues(uint attribute) =>
            IsPackedPixelAttribute(attribute) ||
            _request.Program.Instructions.Any(instruction =>
                instruction.Control is Gen5InterpolationControl control &&
                control.Attribute == attribute &&
                ((instruction.Opcode == "VInterpMovF32" && !IsLastVertexFlatMove(instruction, control)) ||
                 IsHalfInterpolation(instruction.Opcode) ||
                 control.Modifiers is { } modifiers && ((modifiers.AbsoluteMask | modifiers.NegateMask) & 0x6u) != 0));

        // Source operand index (0: I/J, 1: S2) as a float with its VOP3 abs/neg, which count
        // from src1 because src0 holds the attribute.
        private string InterpolationSource(Gen5ShaderInstruction instruction, Gen5InterpolationControl interpolation, int index) =>
            InterpolationSourceModifiers(interpolation, index,
                AsFloat(SourceExpression(instruction.Sources[index], instruction)));

        private static string InterpolationSourceModifiers(Gen5InterpolationControl interpolation, int index, string value)
        {
            var bit = 1u << (index + 1);
            if (interpolation.Modifiers is not { } modifiers)
            {
                return value;
            }

            if ((modifiers.AbsoluteMask & bit) != 0)
            {
                value = $"fabs({value})";
            }

            return (modifiers.NegateMask & bit) != 0 ? $"(-{value})" : value;
        }

        // The VOP3 forms' omod (ignored under IEEE mode, RDNA2 ISA 6.2.2) and clamp.
        private string ApplyInterpolationOutputModifiers(Gen5InterpolationControl interpolation, string expression)
        {
            if (interpolation.Modifiers is not { } modifiers)
            {
                return expression;
            }

            expression = (_request.IeeeMode ? 0u : modifiers.OutputModifier) switch
            {
                1 => $"(({expression}) * 2.0f)",
                2 => $"(({expression}) * 4.0f)",
                3 => $"(({expression}) * 0.5f)",
                _ => expression,
            };
            return modifiers.Clamp ? $"clamp({expression}, 0.0f, 1.0f)" : expression;
        }

        // The interpolation location of a host-interpolated slot: which barycentric input the
        // I/J VGPR of its V_INTERP_P1/P2 is. SPI_PS_INPUT_ADDR lays those out in bit order
        // (PERSP_SAMPLE/CENTER/CENTROID two VGPRs each, PULL_MODEL three, LINEAR_SAMPLE/
        // CENTER/CENTROID two each). PERSP_SAMPLE and LINEAR_SAMPLE interpolate at the
        // sample, which on a single-sample target is the pixel center, or at sample 0's
        // programmed location with PixelSampleZero (Gen5MslTranslator.SampleZero.cs). The
        // SPI_PS_INPUT_ADDR bit, or null when no P1/P2 of the slot reads a VGPR.
        private int? FindInterpolationBit(uint attribute)
        {
            foreach (var instruction in _request.Program.Instructions)
            {
                if (instruction.Control is not Gen5InterpolationControl control || control.Attribute != attribute ||
                    instruction.Opcode is not ("VInterpP1F32" or "VInterpP2F32") ||
                    instruction.Sources.Count == 0 || instruction.Sources[0].Kind != Gen5OperandKind.VectorRegister)
                {
                    continue;
                }

                if (Gen5PixelInputMapping.BarycentricOfRegister(_pixelInputAddress, instruction.Sources[0].Value) is { } bit)
                {
                    return bit;
                }
            }

            return null;
        }

        // The Metal qualifier of an SPI_PS_INPUT_ENA barycentric (null for PERSP_CENTER, the
        // default, and the pull model's).
        private static string? BarycentricQualifier(int bit) => bit switch
        {
            0 => "sample_perspective",
            2 => "centroid_perspective",
            4 => "sample_no_perspective",
            5 => "center_no_perspective",
            6 => "centroid_no_perspective",
            _ => null,
        };

        /// <summary>The [[user]] name of a host interpolant (ShaderCompileRequest.VertexInterpolants):
        /// param <paramref name="location"/>'s channels unpacked as <paramref name="kind"/>, as a half4 with
        /// <paramref name="halves"/> (Gen5Interpolant.TravelsAsHalves) and a float4 without.</summary>
        internal static string InterpolantName(uint location, Gen5InterpolantKind kind, bool halves = false) =>
            $"locn{location}_{(halves ? 'h' : 'i')}{(int)kind}";

        internal static string InterpolantField(uint location, Gen5InterpolantKind kind) => $"interp{location}_{(int)kind}";

        // A param's four channels as an interpolant kind, from the float4 that carries its bits.
        internal static string UnpackInterpolant(string param, Gen5InterpolantKind kind, bool packed = false, bool halves = false)
        {
            if (halves)
            {
                var values = Enumerable.Range(0, 4).Select(channel =>
                {
                    var bits = packed ? $"{param}[{channel}]" : $"as_type<uint>({param}[{channel}])";
                    return kind switch
                    {
                        Gen5InterpolantKind.HalfLow => $"as_type<half2>({bits})[0]",
                        Gen5InterpolantKind.HalfHigh => $"as_type<half2>({bits})[1]",
                        _ => $"(half)(({bits} >> {8 * (kind - Gen5InterpolantKind.Byte0)}u) & 0xFFu)",
                    };
                });
                return $"half4({string.Join(", ", values)})";
            }

            if (kind == Gen5InterpolantKind.Float)
            {
                return packed ? $"as_type<float4>({param})" : param;
            }

            var channels = new string[4];
            for (var channel = 0; channel < 4; channel++)
            {
                var bits = packed ? $"{param}[{channel}]" : $"as_type<uint>({param}[{channel}])";
                channels[channel] = kind switch
                {
                    Gen5InterpolantKind.HalfLow => $"(float)as_type<half2>({bits})[0]",
                    Gen5InterpolantKind.HalfHigh => $"(float)as_type<half2>({bits})[1]",
                    Gen5InterpolantKind.UInt => $"(float){bits}",
                    Gen5InterpolantKind.Int => $"(float)as_type<int>({bits})",
                    _ => $"(float)(({bits} >> {8 * (kind - Gen5InterpolantKind.Byte0)}u) & 0xFFu)",
                };
            }

            return $"float4({string.Join(", ", channels)})";
        }

        // After a hand interpolation completes, its register takes the host's interpolation of
        // the same channel instead.
        private void EmitInterpolationRewrites(uint pc)
        {
            if (_interpolationRewrites is null)
            {
                return;
            }

            foreach (var rewrite in _interpolationRewrites[pc])
            {
                var value = InterpolantInput(rewrite.Location, rewrite.Kind, rewrite.Channel);
                if (rewrite.Scale != 1f)
                {
                    value = $"({value} * as_type<float>(0x{BitConverter.SingleToUInt32Bits(rewrite.Scale):X8}u))";
                }

                if (rewrite.Offset != 0f)
                {
                    value = $"({value} + as_type<float>(0x{BitConverter.SingleToUInt32Bits(rewrite.Offset):X8}u))";
                }

                if (rewrite.Clamp)
                {
                    value = $"clamp({value}, 0.0f, 1.0f)";
                }

                StoreVector(rewrite.Register, rewrite.Bytes == 0xF
                    ? AsUInt(value)
                    : HalfResult(rewrite.Register, value, high: rewrite.Bytes == 0xC));
            }
        }

        // The param exports of a vertex stage also write the interpolants unpacked from them.
        private void EmitInterpolantExports(uint location, string param)
        {
            foreach (var encoded in _request.VertexInterpolants)
            {
                if (Gen5PackedChannel.IsPacked(encoded))
                {
                    EmitPackedExport(Gen5PackedChannel.Decode(encoded), location, param);
                    continue;
                }

                var (interpolantLocation, kind) = Gen5Interpolant.Decode(encoded);
                if (interpolantLocation == location)
                {
                    Line($"sharpemu_out.{InterpolantField(location, kind)} = " +
                        $"{UnpackInterpolant(param, kind, IsPackedParameter(location), Gen5Interpolant.IsEncodedAsHalves(encoded))};");
                }
            }
        }

        // The f32 ones first, so the struct has no padding between them.
        private void EmitInterpolantOutputMembers(StringBuilder source)
        {
            foreach (var encoded in _request.VertexInterpolants.OrderBy(Gen5Interpolant.IsEncodedAsHalves))
            {
                if (Gen5PackedChannel.IsPacked(encoded))
                {
                    EmitPackedOutputMember(source, Gen5PackedChannel.Decode(encoded));
                    continue;
                }

                var (location, kind) = Gen5Interpolant.Decode(encoded);
                var halves = Gen5Interpolant.IsEncodedAsHalves(encoded);
                source.AppendLine($"    {(halves ? "half4" : "float4")} {InterpolantField(location, kind)} " +
                    $"[[user({InterpolantName(location, kind, halves)})]];");
            }
        }

        private bool HasInterpolantOf(uint location) =>
            _request.VertexInterpolants.Any(encoded => Gen5Interpolant.Decode(encoded).Location == location);

        // Where a param export goes: the output of a param the pixel program reads, a local of one it only reads
        // interpolants of (EmitUnreadParameterLocals), nowhere (null) for any other.
        private string? ParameterExportField(uint location) =>
            _vertexOutputs.Contains(location) ? $"sharpemu_out.param{location}"
            : HasInterpolantOf(location) ? $"sharpemu_param{location}"
            : null;

        private void EmitUnreadParameterLocals(StringBuilder source)
        {
            foreach (var location in _request.VertexInterpolants.Select(static encoded => Gen5Interpolant.Decode(encoded).Location)
                .Distinct().Where(location => !_vertexOutputs.Contains(location)))
            {
                source.AppendLine($"    {ParameterType(location)} sharpemu_param{location} = {ParameterType(location)}(0);");
            }
        }

        /// <summary>
        /// The I/J barycentrics an interpolation slot's VGPRs carry when the program
        /// interpolates per-vertex inputs by hand or reads them for itself, or the I/W, J/W,
        /// 1/W of the pull model. Null when the slot keeps its registers unwritten.
        /// </summary>
        private string[]? BarycentricInputRegisters(int bit)
        {
            if (bit > 6 || (SeededBarycentrics & (1u << bit)) == 0)
            {
                return null;
            }

            if (bit == 3)
            {
                // [[position]].w is 1/W, and the perspective-correct barycentric times 1/W
                // is the screen-linear I/W the pull model interpolates.
                const string inverseW = "sharpemu_in.sharpemu_frag_coord.w";
                return
                [
                    $"{PerspectiveBarycentricField}.y * {inverseW}",
                    $"{PerspectiveBarycentricField}.z * {inverseW}",
                    inverseW,
                ];
            }

            var field = bit switch
            {
                0 when SampleZeroPerspectiveBarycentrics => SampleZeroPerspectiveField,
                4 when SampleZeroLinearBarycentrics => SampleZeroLinearField,
                < 4 => PerspectiveBarycentricField,
                _ => LinearBarycentricField,
            };
            return [$"{field}.y", $"{field}.z"];
        }

        // FRONT_FACE is 0xFFFFFFFF for a front face and 0 for a back face with
        // SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS (Mesa's RADV sets it and ACO tests the input with
        // v_cmp_lg_u32 0), and +1.0/-1.0 without it (Mesa's fgt 0 and fsign reads), as AnyPS5
        // reads both. ANCILLARY carries the render target array index in bits [28:16].
        // POS_FIXED_PT holds the integer pixel position: x in bits [15:0] and y in bits [31:16].
        private string? PixelSystemInput(int bit) => bit switch
        {
            12 => _request.PixelFrontFaceAllBits
                ? "(sharpemu_in.sharpemu_front_facing ? 0xFFFFFFFFu : 0u)"
                : "(sharpemu_in.sharpemu_front_facing ? 0x3F800000u : 0xBF800000u)",
            13 => "(sharpemu_in.sharpemu_layer << 16)",
            14 => "sharpemu_in.sharpemu_sample_mask",
            15 => "((uint(sharpemu_in.sharpemu_frag_coord.x) & 0xFFFFu) | " +
                "(uint(sharpemu_in.sharpemu_frag_coord.y) << 16))",
            _ => null,
        };
    }
}
