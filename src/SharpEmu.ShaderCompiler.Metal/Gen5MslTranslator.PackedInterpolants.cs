// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.ShaderCompiler.Metal;

public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        // Pixel: where each packed channel lies (Gen5InterpolantPacking), and the params that moved there whole.
        private readonly Dictionary<(uint Location, Gen5InterpolantKind Kind, uint Channel), Gen5PackedChannel> _packedChannels = [];
        private uint _packedSmoothLocations;

        private int PackedVectorCount => _packedChannels.Values.Count(static channel => channel.Component == 0);

        private void PackInterpolants()
        {
            if (_manualInterpolation is not { } plan)
            {
                return;
            }

            foreach (var channel in Gen5InterpolantPacking.Pack(plan, SampleZeroState, _options.PackInterpolants))
            {
                _packedChannels.Add((channel.Location, channel.Kind, channel.Channel), channel);
            }

            foreach (var input in plan.SmoothInputs)
            {
                if (_packedChannels.Values.Any(channel => channel.Barycentric == input.Barycentric))
                {
                    _packedSmoothLocations |= 1u << (int)input.Location;
                }
            }
        }

        private bool IsPacked(Gen5Interpolant interpolant) =>
            _packedChannels.Values.Any(channel => channel.Location == interpolant.Location && channel.Kind == interpolant.Kind);

        private bool IsPackedSmooth(uint attribute) =>
            (_packedSmoothLocations & (1u << (int)(PixelInputControl(attribute) & 0x1Fu))) != 0 &&
            !IsManuallyInterpolated(attribute) && !_defaultPixelAttributes.Contains(attribute);

        private string? PackedInput(uint location, Gen5InterpolantKind kind, uint channel) =>
            _packedChannels.TryGetValue((location, kind, channel), out var packed)
                ? $"{(packed.Halves ? "(float)" : string.Empty)}sharpemu_in.pack{packed.Vector}[{packed.Component}]"
                : null;

        private static string PackedMember(Gen5PackedChannel vector, string qualifier) =>
            $"    {(vector.Halves ? "half4" : "float4")} pack{vector.Vector} [[user(pack{vector.Vector}){qualifier}]];";

        private void EmitPackedInputMembers(StringBuilder source)
        {
            foreach (var vector in _packedChannels.Values.Where(static channel => channel.Component == 0).OrderBy(static channel => channel.Vector))
            {
                source.AppendLine(PackedMember(vector,
                    HostBarycentricQualifier((int)vector.Barycentric) is { } mode ? $", {mode}" : string.Empty));
            }
        }

        private static void EmitPackedOutputMember(StringBuilder source, Gen5PackedChannel channel)
        {
            if (channel.Component == 0)
            {
                source.AppendLine(PackedMember(channel, string.Empty));
            }
        }

        // One channel of a param export into its packed component. The export gives the param's current four channels, so a
        // param exported in parts ends with every component written.
        private void EmitPackedExport(Gen5PackedChannel channel, uint location, string param)
        {
            if (channel.Location == location)
            {
                Line($"sharpemu_out.pack{channel.Vector}[{channel.Component}] = " +
                    $"{UnpackInterpolant(param, channel.Kind, IsPackedParameter(location), channel.Halves)}[{channel.Channel}];");
            }
        }
    }
}
