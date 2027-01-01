// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.ShaderCompiler.Metal;

public static partial class Gen5MslTranslator
{
    // Sample-rate pixel inputs (upstream ad3cecef7, the SPIR-V translator's EmitSampleZeroOffset and LoadBarycentricCoordinates).
    //
    // ShaderCompileRequest.PixelSampleZeroState (PixelSampleZero): the guest shades once per pixel while PA_SC_AA_CONFIG declares
    // more samples than the host pass rasterizes, so PERSP_SAMPLE and LINEAR_SAMPLE interpolate at the programmed location of
    // sample 0 (and POS_X/Y_FLOAT with PositionFlag) instead of at the pixel centre. The fragment's window coordinates pick one
    // of the four quad positions' offsets. They are constants of the program, as upstream's are, or with
    // PixelSampleZero.PerDrawFlag a small block the draw binds (SampleOffsetsBufferIndex), the same numbers either way.
    //  - A host-interpolated input at one of those locations is declared interpolant<float4, P> and read once at entry with
    //    interpolate_at_offset. Metal measures that offset from the pixel's upper-left corner, in pixels, y down, on 1x and
    //    4x targets alike (MetalInterpolateAtOffsetProbeTests), so the guest's offset from the centre gets +0.5.
    //  - The [[barycentric_coord]] built-ins accept only center qualifiers (MSL 3.2), so the I/J VGPRs of PERSP_SAMPLE and
    //    LINEAR_SAMPLE are moved with derivatives: linear barycentrics are screen-linear, and perspective ones times
    //    [[position]].w (the interpolated 1/W) are too, so a first-order step is exact; the perspective weights are then
    //    renormalised.
    //  - The host colours pixels whose sample 0 lies outside the triangle: its samples sit at other places than the guest's,
    //    which may alternate from pixel to pixel. There the inputs are read a little beside it, where the triangle still
    //    reaches, as an extrapolated one can leave the range of its vertices (a mask that ends at 0 turns negative). The
    //    guest gives such a pixel to whatever lies there instead, so neither value is the guest's; inside, nothing moves.
    //
    // ShaderCompileRequest.PixelPerPixelSampleInputs (DrawSampleShading.Mixed): the draw shades once per pixel, so a
    // sample-rate input reads the pixel centre (sample_* qualifiers would make Metal shade per sample) and no sample id is read;
    // the translator reads none in any case.

    /// <summary>
    /// Fragment-stage slot of the block a shader with <see cref="Gen5MslShader.ReadsSampleOffsets"/> takes: float2[4], sample 0's
    /// offset from the pixel centre in pixels (y down) for the quad positions (0,0), (1,0), (0,1) and (1,1).
    /// </summary>
    public const int SampleOffsetsBufferIndex = 29;

    /// <summary>Byte size of the block at <see cref="SampleOffsetsBufferIndex"/>.</summary>
    public const uint SampleOffsetsByteSize = 32;

    // The barycentrics declared only to tell on which side of the triangle's edges sample 0 lies. The order of the vertices does
    // not change that, so Gen5MslPixelVertexOrder passes over this one.
    internal const string SampleZeroEdgeInput = "sharpemu_s0_edge";

    private sealed partial class CompilationContext
    {
        private const string SampleZeroOffset = "sharpemu_s0_offset";
        // Where the barycentrics and the inputs are read: the offset, moved into the triangle.
        private const string SampleZeroPoint = "sharpemu_s0_point";
        private const string SampleZeroOffsets = "sharpemu_s0_offsets";
        private const string SampleZeroLocalPrefix = "sharpemu_s0_";
        private const string SampleZeroPerspectiveField = "sharpemu_s0_bary_persp";
        private const string SampleZeroLinearField = "sharpemu_s0_bary_linear";

        private readonly Dictionary<uint, int?> _interpolationBits = [];

        private ulong SampleZeroState => _stage == Gen5MslStage.Pixel ? _request.PixelSampleZeroState : 0;

        private bool SampleZeroBarycentrics => PixelSampleZero.InterpolatesBarycentrics(SampleZeroState);

        private bool PerPixelSampleInputs => _stage == Gen5MslStage.Pixel && _request.PixelPerPixelSampleInputs;

        private bool SampleZeroMovesPosition =>
            PixelSampleZero.MovesPosition(SampleZeroState) && (EnabledPixelInputs & ((1u << 8) | (1u << 9))) != 0;

        // The I/J registers of PERSP_SAMPLE / LINEAR_SAMPLE come from moved [[barycentric_coord]] values.
        private bool SampleZeroPerspectiveBarycentrics => SampleZeroBarycentrics &&
            (SeededBarycentrics & 1u) != 0 && (ReconstructPerspectiveBarycentrics || _perspectiveBarycentric is not null);

        private bool SampleZeroLinearBarycentrics => SampleZeroBarycentrics &&
            (SeededBarycentrics & (1u << 4)) != 0 && _linearBarycentric is not null;

        // The interpolant declaration of an input at a sample-rate location the draw moves to sample 0, else null.
        private string? SampleZeroInterpolant(int? bit) => SampleZeroBarycentrics
            ? bit switch
            {
                0 => "interpolant<float4, interpolation::perspective>",
                4 => "interpolant<float4, interpolation::no_perspective>",
                _ => null,
            }
            : null;

        // The Metal qualifier of a host-interpolated input: a sample-rate location reads the centre when the draw shades
        // once per pixel (DrawSampleShading.Mixed).
        private string? HostBarycentricQualifier(int? bit) => bit switch
        {
            null => null,
            0 when PerPixelSampleInputs => null,
            4 when PerPixelSampleInputs => "center_no_perspective",
            _ => BarycentricQualifier(bit.Value),
        };

        private int? InterpolationBit(uint attribute)
        {
            if (!_interpolationBits.TryGetValue(attribute, out var bit))
            {
                bit = FindInterpolationBit(attribute);
                _interpolationBits.Add(attribute, bit);
            }

            return bit;
        }

        // Whether the host input of slot `owner` is declared an interpolant read at sample 0 (EmitPixelInputMembers).
        private bool ReadsAttributeAtSampleZero(uint owner) =>
            SampleZeroBarycentrics &&
            !_perVertexAttributes.Contains(owner) &&
            (PixelInputControl(owner) & 0x400u) == 0 &&
            !_flatParameterAttributes.Contains(owner) &&
            !IsPackedPixelAttribute(owner) &&
            SampleZeroInterpolant(InterpolationBit(owner)) is not null;

        private bool ReadsInterpolantAtSampleZero(Gen5Interpolant interpolant) =>
            SampleZeroInterpolant((int)interpolant.Barycentric) is not null;

        // One channel of a host interpolant as an f32.
        private string InterpolantInput(uint location, Gen5InterpolantKind kind, uint channel)
        {
            if (PackedInput(location, kind, channel) is { } packed)
            {
                return packed;
            }

            var interpolant = _manualInterpolation!.Interpolants.First(interpolant =>
                interpolant.Location == location && interpolant.Kind == kind);
            var field = InterpolantField(location, kind);
            if (ReadsInterpolantAtSampleZero(interpolant))
            {
                return $"{SampleZeroLocalPrefix}{field}[{channel}]";
            }

            var value = $"sharpemu_in.{field}[{channel}]";
            return TravelsAsHalves(interpolant) ? $"(float){value}" : value;
        }

        // The host inputs and the interpolants read at sample 0; false when nothing of the entry is.
        private bool TryFindSampleZeroInputs(out uint[] owners, out Gen5Interpolant[] interpolants)
        {
            if (SampleZeroState == 0)
            {
                owners = [];
                interpolants = [];
                return false;
            }

            owners = _pixelAttributes
                .Where(attribute => !_sharedPixelInputs.ContainsKey(attribute) && ReadsAttributeAtSampleZero(attribute))
                .ToArray();
            interpolants = (_manualInterpolation?.Interpolants ?? []).Where(ReadsInterpolantAtSampleZero).ToArray();
            return owners.Length != 0 || interpolants.Length != 0 || SampleZeroPerspectiveBarycentrics ||
                SampleZeroLinearBarycentrics || SampleZeroMovesPosition;
        }

        // Any barycentrics the program declares serve; Metal accepts one such input, so one more is declared only without them.
        private bool DeclaresSampleZeroEdgeInput => _perspectiveBarycentric is null && _linearBarycentric is null &&
            TryFindSampleZeroInputs(out var owners, out var interpolants) && (owners.Length != 0 || interpolants.Length != 0);

        // The entry takes the offsets as draw state (SampleOffsetsBufferIndex).
        private bool ReadsSampleOffsets =>
            PixelSampleZero.TakesLocationsPerDraw(SampleZeroState) && TryFindSampleZeroInputs(out _, out _);

        private void EmitSampleOffsetsParameter(StringBuilder source)
        {
            if (ReadsSampleOffsets)
            {
                source.AppendLine($"    constant float2* {SampleZeroOffsets} [[buffer({SampleOffsetsBufferIndex})]],");
            }
        }

        // The entry's sample-0 offset and the inputs read at it, before the input VGPRs are seeded. Emits nothing for a
        // draw without the state, so those programs keep their source.
        private void EmitSampleZeroState(StringBuilder source)
        {
            if (!TryFindSampleZeroInputs(out var owners, out var interpolants))
            {
                return;
            }

            // PixelSampleZero.Offset per quad position (x & 1, y & 1): pixels from the centre, y down.
            string Offset(int quadX, int quadY)
            {
                var (x, y) = PixelSampleZero.Offset(SampleZeroState, quadX, quadY);
                return $"float2({FloatLiteral(x)}, {FloatLiteral(y)})";
            }

            source.AppendLine("    const uint sharpemu_s0_quad = (uint(sharpemu_in.sharpemu_frag_coord.x) & 1u) | " +
                "((uint(sharpemu_in.sharpemu_frag_coord.y) & 1u) << 1);");
            source.AppendLine(PixelSampleZero.TakesLocationsPerDraw(SampleZeroState)
                ? $"    const float2 {SampleZeroOffset} = {SampleZeroOffsets}[sharpemu_s0_quad];"
                : $"    const float2 {SampleZeroOffset} = sharpemu_s0_quad == 3u ? {Offset(1, 1)} : " +
                    $"sharpemu_s0_quad == 2u ? {Offset(0, 1)} : sharpemu_s0_quad == 1u ? {Offset(1, 0)} : {Offset(0, 0)};");

            if (owners.Length != 0 || interpolants.Length != 0 || SampleZeroPerspectiveBarycentrics || SampleZeroLinearBarycentrics)
            {
                EmitSampleZeroPoint(source);
            }

            // interpolate_at_offset measures from the pixel's upper-left corner (MetalInterpolateAtOffsetProbeTests).
            foreach (var owner in owners)
            {
                source.AppendLine($"    const float4 {SampleZeroLocalPrefix}attr{owner} = " +
                    $"sharpemu_in.attr{owner}.interpolate_at_offset({SampleZeroPoint} + 0.5f);");
            }

            foreach (var interpolant in interpolants)
            {
                var field = InterpolantField(interpolant.Location, interpolant.Kind);
                source.AppendLine($"    const float4 {SampleZeroLocalPrefix}{field} = " +
                    $"sharpemu_in.{field}.interpolate_at_offset({SampleZeroPoint} + 0.5f);");
            }

            if (SampleZeroPerspectiveBarycentrics)
            {
                // Perspective weights times 1/W are screen-linear; step them and renormalise.
                source.AppendLine($"    const float3 sharpemu_s0_persp_w = {PerspectiveBarycentricField} * sharpemu_in.sharpemu_frag_coord.w;");
                source.AppendLine($"    float3 {SampleZeroPerspectiveField} = sharpemu_s0_persp_w + " +
                    $"dfdx(sharpemu_s0_persp_w) * {SampleZeroPoint}.x + dfdy(sharpemu_s0_persp_w) * {SampleZeroPoint}.y;");
                source.AppendLine($"    {SampleZeroPerspectiveField} /= dot({SampleZeroPerspectiveField}, float3(1.0f));");
            }

            if (SampleZeroLinearBarycentrics)
            {
                source.AppendLine($"    const float3 {SampleZeroLinearField} = {LinearBarycentricField} + " +
                    $"dfdx({LinearBarycentricField}) * {SampleZeroPoint}.x + dfdy({LinearBarycentricField}) * {SampleZeroPoint}.y;");
            }
        }

        // Moves the point into the triangle where sample 0 lies outside. With the centre inside it slides from sample 0 towards
        // it, which ends on the edge in one step. The centre lies outside only where a pass of several samples covers the
        // pixel by another one; there each edge the point is beyond pulls it back, twice for a corner. Helper pixels keep
        // sample 0: they lie outside by nature, and the derivatives need the spacing.
        private void EmitSampleZeroPoint(StringBuilder source)
        {
            // Weights that are linear on the screen: a factor common to the three does not change the sides.
            var weights = _linearBarycentric is not null ? LinearBarycentricField
                : _perspectiveBarycentric is not null ? $"{PerspectiveBarycentricField} * sharpemu_in.sharpemu_frag_coord.w"
                : $"sharpemu_in.{SampleZeroEdgeInput}";
            source.AppendLine($"    const float3 sharpemu_s0_centre = {weights};");
            source.AppendLine("    const float3 sharpemu_s0_dx = dfdx(sharpemu_s0_centre);");
            source.AppendLine("    const float3 sharpemu_s0_dy = dfdy(sharpemu_s0_centre);");
            source.AppendLine($"    float2 {SampleZeroPoint} = {SampleZeroOffset};");
            source.AppendLine($"    const float3 sharpemu_s0_side = sharpemu_s0_centre + sharpemu_s0_dx * {SampleZeroOffset}.x + " +
                $"sharpemu_s0_dy * {SampleZeroOffset}.y;");
            source.AppendLine("    if (any(sharpemu_s0_side < 0.0f) && !simd_is_helper_thread())");
            source.AppendLine("    {");
            source.AppendLine("        if (all(sharpemu_s0_centre >= 0.0f))");
            source.AppendLine("        {");
            source.AppendLine("            const float3 back = select(float3(0.0f), sharpemu_s0_side / (sharpemu_s0_side - sharpemu_s0_centre), " +
                "sharpemu_s0_side < 0.0f);");
            source.AppendLine($"            {SampleZeroPoint} *= 1.0f - max3(back.x, back.y, back.z);");
            source.AppendLine("        }");
            source.AppendLine("        else");
            source.AppendLine("        {");
            source.AppendLine("            for (uint edge = 0u; edge < 6u; ++edge)");
            source.AppendLine("            {");
            source.AppendLine("                const float2 slope = float2(sharpemu_s0_dx[edge % 3u], sharpemu_s0_dy[edge % 3u]);");
            source.AppendLine($"                const float beyond = min(sharpemu_s0_centre[edge % 3u] + dot(slope, {SampleZeroPoint}), 0.0f);");
            source.AppendLine($"                {SampleZeroPoint} -= slope * (beyond / max(dot(slope, slope), FLT_MIN));");
            source.AppendLine("            }");
            source.AppendLine($"            {SampleZeroPoint} = clamp({SampleZeroPoint}, float2(-0.5f), float2(0.4375f));");
            source.AppendLine("        }");
            source.AppendLine("    }");
        }

        // Offsets are multiples of 1/16, exact in decimal.
        private static string FloatLiteral(float value) =>
            value.ToString("0.0######", CultureInfo.InvariantCulture) + "f";
    }
}
