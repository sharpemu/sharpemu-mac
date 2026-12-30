// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;

namespace SharpEmu.ShaderCompiler;

/// <summary>A param whose slots the program only interpolates (V_INTERP_P1/P2_F32, all at SPI_PS_INPUT_ADDR barycentric
/// <paramref name="Barycentric"/>), and the channels it reads of it.</summary>
public readonly record struct Gen5SmoothInput(uint Location, uint Channels, uint Barycentric);

/// <summary>One component of a packed interpolant vector: channel <paramref name="Channel"/> of param
/// <paramref name="Location"/>, unpacked as <paramref name="Kind"/>. A vector of <paramref name="Halves"/> is a half4.</summary>
public readonly record struct Gen5PackedChannel(
    uint Vector, uint Component, uint Location, uint Channel, Gen5InterpolantKind Kind, uint Barycentric, bool Halves)
{
    // The vertex side's encoding: Gen5Interpolant's location and kind where that has them, and the component.
    private const uint PackedFlag = 1u << 31, HalvesFlag = 1u << 9;

    public uint Encoded => PackedFlag | (Vector << 14) | (Component << 12) | (Channel << 10) | (Halves ? HalvesFlag : 0) |
        (Location << 4) | (uint)Kind;

    public static bool IsPacked(uint encoded) => (encoded & PackedFlag) != 0;

    /// <summary>The component of an encoding <see cref="IsPacked"/> holds for. Its barycentric is the pixel side's.</summary>
    public static Gen5PackedChannel Decode(uint encoded) => new((encoded >> 14) & 0x1Fu, (encoded >> 12) & 3u,
        (encoded >> 4) & 0x1Fu, (encoded >> 10) & 3u, (Gen5InterpolantKind)(encoded & 0xFu), 0, (encoded & HalvesFlag) != 0);
}

/// <summary>
/// Puts what a pixel program interpolates into as few vectors as hold it. An Apple GPU pays for the vectors a pair of stages
/// declares, in the vertex stage and in each triangle's setup, whether the fragment reads one component of them or four
/// (M4, 1.1 M triangles: four float4 read in one component each 2.25 ms, one float4 read in four 1.33 ms). The guest reads a
/// param's halves channel by channel, so its usual surface pair passed nine halves in four vectors.
/// A component is interpolated by itself, so it has the same value wherever it lies: components share a vector when they
/// share the barycentric, a half in a float4 is the same number, and the hardware interpolates both in f32.
/// </summary>
public static class Gen5InterpolantPacking
{
    /// <summary>
    /// SHARPEMU_PACK_INTERPOLANTS (on unless "0"), process-wide: both stages of a pair have to decide alike. The vertex
    /// stage's key holds the packed components; the disk cache keys the variable.
    /// </summary>
    public static bool Enabled { get; set; } = PerfSwitches.Enabled("SHARPEMU_PACK_INTERPOLANTS");

    private const uint PullModel = 3;

    /// <summary>The components that move, by vector and component; none where a barycentric's vectors get no fewer.</summary>
    public static Gen5PackedChannel[] Pack(Gen5ManualInterpolationPlan plan, ulong sampleZeroState) =>
        Pack(plan, sampleZeroState, Enabled);

    public static Gen5PackedChannel[] Pack(Gen5ManualInterpolationPlan plan, ulong sampleZeroState, bool enabled)
    {
        if (!enabled)
        {
            return [];
        }

        var packed = new List<Gen5PackedChannel>();
        var vectors = 0u;
        foreach (var barycentric in plan.Interpolants.Select(static interpolant => interpolant.Barycentric)
            .Concat(plan.SmoothInputs.Select(static input => input.Barycentric)).Distinct().Order())
        {
            // An input read at sample 0 is an interpolant<> of its own (PixelSampleZero).
            if (barycentric == PullModel || (barycentric is 0 or 4 && PixelSampleZero.InterpolatesBarycentrics(sampleZeroState)))
            {
                continue;
            }

            var interpolants = plan.Interpolants.Where(interpolant => interpolant.Barycentric == barycentric).ToArray();
            var smooth = plan.SmoothInputs.Where(input => input.Barycentric == barycentric).ToArray();
            var channels = plan.Rewrites
                .Where(rewrite => interpolants.Any(interpolant =>
                    interpolant.Location == rewrite.Location && interpolant.Kind == rewrite.Kind))
                .Select(static rewrite => (rewrite.Location, rewrite.Kind, rewrite.Channel))
                .Concat(smooth.SelectMany(static input => Enumerable.Range(0, 4)
                    .Where(channel => (input.Channels & (1u << channel)) != 0)
                    .Select(channel => (input.Location, Gen5InterpolantKind.Float, (uint)channel))))
                .Distinct()
                .OrderBy(static channel => IsHalf(channel.Item2)).ThenBy(static channel => channel.Item1)
                .ThenBy(static channel => channel.Item2).ThenBy(static channel => channel.Item3)
                .ToArray();
            var count = (channels.Length + 3) / 4;
            if (count >= interpolants.Length + smooth.Length)
            {
                continue;
            }

            for (var index = 0; index < channels.Length; index++)
            {
                var (location, kind, channel) = channels[index];
                packed.Add(new(vectors + (uint)(index / 4), (uint)(index % 4), location, channel, kind, barycentric,
                    IsHalf(channels[index & ~3].Item2)));
            }

            vectors += (uint)count;
        }

        return [.. packed];
    }

    private static bool IsHalf(Gen5InterpolantKind kind) => kind is >= Gen5InterpolantKind.HalfLow and <= Gen5InterpolantKind.Byte3;

    /// <summary>The vectors a vertex stage outputs for <paramref name="encoded"/>, and those of them that are half4.</summary>
    public static (int Vectors, int Halves) Count(IReadOnlyList<uint> encoded)
    {
        int vectors = 0, halves = 0;
        for (var index = 0; index < encoded.Count; index++)
        {
            // A packed vector counts at its first component, which every one has.
            if (Gen5PackedChannel.IsPacked(encoded[index]) && Gen5PackedChannel.Decode(encoded[index]).Component != 0)
            {
                continue;
            }

            vectors++;
            halves += Gen5Interpolant.IsEncodedAsHalves(encoded[index]) ? 1 : 0;
        }

        return (vectors, halves);
    }

    /// <summary>
    /// The params whose every read is a plain interpolation at one location: no slot of them is flat, custom, read per
    /// vertex (<paramref name="planned"/>, the slots of the plan), of packed halves or a default value.
    /// </summary>
    internal static Gen5SmoothInput[] SmoothInputs(Gen5ShaderProgram program, ReadOnlySpan<uint> controls, uint customMask,
        uint inputAddress, uint planned)
    {
        var inputs = new SortedDictionary<uint, Gen5SmoothInput>();
        var refused = Gen5PixelInputMapping.PackedLocations(program, controls);
        foreach (var instruction in program.Instructions)
        {
            if (instruction.Control is not Gen5InterpolationControl control || control.Attribute >= 32u)
            {
                continue;
            }

            var settings = control.Attribute < controls.Length ? controls[(int)control.Attribute] : control.Attribute;
            if (Gen5PixelInputMapping.ReadsOnlyDefaults(settings))
            {
                continue;
            }

            var location = settings & 0x1Fu;
            var barycentric = instruction.Opcode is "VInterpP1F32" or "VInterpP2F32" &&
                instruction.Sources is [{ Kind: Gen5OperandKind.VectorRegister } weight, ..]
                    ? Gen5PixelInputMapping.BarycentricOfRegister(inputAddress, weight.Value)
                    : null;
            if (barycentric is not { } bit || ((planned | customMask) & (1u << (int)control.Attribute)) != 0 ||
                (settings & Gen5PixelInputMapping.FlatShadeBit) != 0 || Gen5PixelInputMapping.DefaultChannel(settings, 0).Mask != 0 ||
                (inputs.TryGetValue(location, out var known) && known.Barycentric != (uint)bit))
            {
                refused |= 1u << (int)location;
                continue;
            }

            inputs[location] = new(location, known.Channels | (1u << (int)control.Channel), (uint)bit);
        }

        return [.. inputs.Values.Where(input => (refused & (1u << (int)input.Location)) == 0)];
    }
}
