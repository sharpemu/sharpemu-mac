// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;

namespace SharpEmu.ShaderCompiler;

/// <summary>
/// The param channels a pixel program reads, as the vertex or mesh program linked with it needs to know them: bit
/// <c>4 * location + channel</c> of a <see cref="UInt128"/> for each channel of param <c>location</c> (0..31) the
/// pixel program reads in any form (interpolated, flat, per vertex, or through a host interpolant). The pre-rasterization
/// stage keeps exactly the params with a bit set and computes only the channels set
/// (<see cref="ShaderCompileRequest.PixelReadComponents"/>); position, point size, clip and cull distances, layer and
/// viewport index are not params and are never trimmed.
/// </summary>
public static class Gen5ParameterReads
{
    public const int Locations = 32;

    /// <summary>SHARPEMU_MSL_TRIM_UNREAD_OUTPUTS: drop the params and channels no linked pixel program reads (default
    /// on; "0" keeps every export, and the vertex and mesh translations are byte-identical to before).</summary>
    public static bool Enabled { get; set; } = PerfSwitches.Enabled("SHARPEMU_MSL_TRIM_UNREAD_OUTPUTS");

    /// <summary>The four channel bits of <paramref name="location"/>; none past the last location.</summary>
    public static uint Channels(UInt128 reads, uint location) =>
        location < Locations ? (uint)(reads >> (int)(4 * location)) & 0xFu : 0u;

    public static bool Reads(UInt128 reads, uint location) => Channels(reads, location) != 0;

    public static UInt128 With(UInt128 reads, uint location, uint channels) =>
        location < Locations
            ? reads | ((UInt128)(channels & 0xFu) << (int)(4 * location))
            : throw new ArgumentOutOfRangeException(nameof(location), location, "A param location is below 32.");

    /// <summary>One bit per location with any channel read.</summary>
    public static uint LocationMask(UInt128 reads)
    {
        var mask = 0u;
        for (var location = 0u; location < Locations; location++)
        {
            if (Reads(reads, location)) mask |= 1u << (int)location;
        }

        return mask;
    }

    /// <summary>The mask as four dwords, low first: what a cache key or a prewarm record holds.</summary>
    public static void Split(UInt128 reads, out uint word0, out uint word1, out uint word2, out uint word3)
    {
        word0 = (uint)reads;
        word1 = (uint)(reads >> 32);
        word2 = (uint)(reads >> 64);
        word3 = (uint)(reads >> 96);
    }

    public static UInt128 Join(uint word0, uint word1, uint word2, uint word3) =>
        word0 | ((UInt128)word1 << 32) | ((UInt128)word2 << 64) | ((UInt128)word3 << 96);

    public static int ChannelCount(UInt128 reads) => (int)(BitOperations.PopCount((ulong)reads) + BitOperations.PopCount((ulong)(reads >> 64)));

    /// <summary>"loc:channels" per read location, e.g. "0:xyz 2:x", for logs.</summary>
    public static string Describe(UInt128 reads)
    {
        var parts = new List<string>();
        for (var location = 0u; location < Locations; location++)
        {
            var channels = Channels(reads, location);
            if (channels == 0) continue;
            parts.Add($"{location}:{string.Concat(Enumerable.Range(0, 4).Where(c => (channels & (1u << c)) != 0).Select(c => "xyzw"[c]))}");
        }

        return parts.Count == 0 ? "none" : string.Join(' ', parts);
    }
}
