// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace SharpEmu.ShaderCompiler.Metal;

/// <summary>One vertex attribute as a vertex descriptor would give it: the attribute index (the program's
/// <c>[[attribute(n)]]</c>), the MTLVertexFormat value, the offset in the record, the vertex-stage buffer slot, and how
/// the slot is stepped. A stride of zero reads the same record for every vertex.</summary>
public readonly record struct Gen5MslVertexAttribute(
    uint Location, uint Format, uint Offset, uint BufferSlot, uint Stride, bool PerInstance);

/// <summary>
/// Reads a translated vertex program's attributes (its <c>Gen5VsIn</c>) from the vertex buffers in the shader, giving
/// what a vertex descriptor would. A vertex descriptor hands an invocation the attributes of its own vertex only; a
/// form that needs several vertices in one invocation (Gen5MslRectangleList) reads them with this. The layout is written
/// into the source, so a form is made per layout.
/// </summary>
internal static partial class Gen5MslVertexFetch
{
    internal const string FunctionName = "sharpemu_fetch_vertex";
    private const string BufferPrefix = "sharpemu_vertex_buffer";

    [GeneratedRegex(@"^\s*(float|uint|int)([234])?\s+in(\d+)\s*\[\[attribute\((\d+)\)\]\];\s*$")]
    private static partial Regex InputFieldPattern();

    private enum Component
    {
        Float,
        UInt,
        Int,
    }

    // What a format holds in memory and what the fetch makes of it: the packed type it is read as, its component count,
    // the kind of value it gives, and the conversion (none for a plain widening).
    private readonly record struct Format(string Packed, int Count, Component Kind, string? Unpack = null);

    private static Format FormatOf(uint format) => format switch
    {
        1 => new("packed_uchar2", 2, Component.UInt),
        2 => new("packed_uchar3", 3, Component.UInt),
        3 => new("packed_uchar4", 4, Component.UInt),
        4 => new("packed_char2", 2, Component.Int),
        5 => new("packed_char3", 3, Component.Int),
        6 => new("packed_char4", 4, Component.Int),
        7 => new("packed_uchar2", 2, Component.Float, "unorm8"),
        8 => new("packed_uchar3", 3, Component.Float, "unorm8"),
        9 => new("packed_uchar4", 4, Component.Float, "unorm8"),
        10 => new("packed_uchar2", 2, Component.Float, "snorm8"),
        11 => new("packed_uchar3", 3, Component.Float, "snorm8"),
        12 => new("packed_uchar4", 4, Component.Float, "snorm8"),
        13 => new("packed_ushort2", 2, Component.UInt),
        14 => new("packed_ushort3", 3, Component.UInt),
        15 => new("packed_ushort4", 4, Component.UInt),
        16 => new("packed_short2", 2, Component.Int),
        17 => new("packed_short3", 3, Component.Int),
        18 => new("packed_short4", 4, Component.Int),
        19 => new("packed_ushort2", 2, Component.Float, "unorm16"),
        20 => new("packed_ushort3", 3, Component.Float, "unorm16"),
        21 => new("packed_ushort4", 4, Component.Float, "unorm16"),
        22 => new("packed_ushort2", 2, Component.Float, "snorm16"),
        23 => new("packed_ushort3", 3, Component.Float, "snorm16"),
        24 => new("packed_ushort4", 4, Component.Float, "snorm16"),
        25 => new("packed_half2", 2, Component.Float),
        26 => new("packed_half3", 3, Component.Float),
        27 => new("packed_half4", 4, Component.Float),
        28 => new("float", 1, Component.Float),
        29 => new("packed_float2", 2, Component.Float),
        30 => new("packed_float3", 3, Component.Float),
        31 => new("packed_float4", 4, Component.Float),
        32 => new("int", 1, Component.Int),
        33 => new("packed_int2", 2, Component.Int),
        34 => new("packed_int3", 3, Component.Int),
        35 => new("packed_int4", 4, Component.Int),
        36 => new("uint", 1, Component.UInt),
        37 => new("packed_uint2", 2, Component.UInt),
        38 => new("packed_uint3", 3, Component.UInt),
        39 => new("packed_uint4", 4, Component.UInt),
        40 => new("uint", 4, Component.Float, "snorm10a2"),
        41 => new("uint", 4, Component.Float, "unorm10a2"),
        45 => new("uchar", 1, Component.UInt),
        46 => new("char", 1, Component.Int),
        47 => new("uchar", 1, Component.Float, "unorm8"),
        48 => new("uchar", 1, Component.Float, "snorm8"),
        49 => new("ushort", 1, Component.UInt),
        50 => new("short", 1, Component.Int),
        51 => new("ushort", 1, Component.Float, "unorm16"),
        52 => new("ushort", 1, Component.Float, "snorm16"),
        53 => new("half", 1, Component.Float),
        54 => new("uint", 3, Component.Float, "rg11b10"),
        _ => throw new NotSupportedException($"A vertex attribute of MTLVertexFormat {format} has no fetch in the shader."),
    };

    /// <summary>The names of the vertex-stage buffers the fetch reads, as entry parameters.</summary>
    public static IEnumerable<string> Parameters(IReadOnlyList<Gen5MslVertexAttribute> attributes) =>
        Slots(attributes).Select(slot => $"device const uchar* {BufferPrefix}{slot} [[buffer({slot})]]");

    /// <summary>A call of the function <see cref="Emit"/> writes.</summary>
    public static string Call(IReadOnlyList<Gen5MslVertexAttribute> attributes, string vertex, string instance) =>
        $"{FunctionName}({string.Join(", ", Slots(attributes).Select(slot => $"{BufferPrefix}{slot}").Prepend(instance).Prepend(vertex))})";

    /// <summary>
    /// Writes the function that fills a <c>Gen5VsIn</c> for one vertex and instance index (each with its base added, as
    /// <c>[[vertex_id]]</c> and <c>[[instance_id]]</c> give them). <paramref name="lines"/> is the program's source, whose
    /// struct says which components of which type the program takes; components the format lacks are 0, 0 and 1.
    /// </summary>
    public static void Emit(StringBuilder source, string[] lines, IReadOnlyList<Gen5MslVertexAttribute> attributes)
    {
        source.Append(Helpers);
        source.Append("static inline Gen5VsIn ").Append(FunctionName).Append("(uint vertex_index, uint instance_index");
        foreach (var slot in Slots(attributes))
        {
            source.Append(CultureInfo.InvariantCulture, $", device const uchar* {BufferPrefix}{slot}");
        }

        source.Append(")\n{\n    Gen5VsIn input;\n");
        foreach (var (component, count, location) in InputFields(lines))
        {
            var attribute = attributes.FirstOrDefault(entry => entry.Location == location, new(uint.MaxValue, 0, 0, 0, 0, false));
            if (attribute.Location == uint.MaxValue)
            {
                throw new InvalidOperationException($"The vertex program reads attribute {location}, which its vertex layout does not have.");
            }

            var format = FormatOf(attribute.Format);
            if (format.Kind == Component.Float && component != Component.Float)
            {
                throw new InvalidOperationException(
                    $"The vertex program reads attribute {location} as integers from MTLVertexFormat {attribute.Format}, which gives floats.");
            }

            // The index is signed: an indexed draw's negative vertex offset may put a vertex ahead of the binding's offset.
            var index = attribute.Stride == 0 ? string.Empty
                : $" + (long)(int){(attribute.PerInstance ? "instance_index" : "vertex_index")} * {attribute.Stride}L";
            var address = $"{BufferPrefix}{attribute.BufferSlot}{index} + {attribute.Offset}";
            var raw = $"raw{location}";
            source.Append(CultureInfo.InvariantCulture, $"    const {format.Packed} {raw} = *(device const {format.Packed}*)({address});\n");
            source.Append(CultureInfo.InvariantCulture,
                $"    input.in{location} = {Convert(component, Widen(format, raw))}{Select(count)};\n");
        }

        source.Append("    return input;\n}\n\n");
    }

    private static IEnumerable<uint> Slots(IReadOnlyList<Gen5MslVertexAttribute> attributes) =>
        attributes.Select(attribute => attribute.BufferSlot).Distinct().Order();

    private static IEnumerable<(Component Component, int Count, uint Location)> InputFields(string[] lines)
    {
        var start = Array.IndexOf(lines, "struct Gen5VsIn");
        if (start < 0)
        {
            throw new InvalidOperationException("The vertex program has no Gen5VsIn struct to fill.");
        }

        for (var index = start + 2; index < lines.Length && lines[index] != "};"; index++)
        {
            var match = InputFieldPattern().Match(lines[index]);
            if (!match.Success || match.Groups[3].Value != match.Groups[4].Value)
            {
                throw new InvalidOperationException($"A Gen5VsIn field has no fetch: '{lines[index].Trim()}'.");
            }

            var component = match.Groups[1].Value switch
            {
                "uint" => Component.UInt,
                "int" => Component.Int,
                _ => Component.Float,
            };
            yield return (
                component,
                match.Groups[2].Success ? int.Parse(match.Groups[2].Value, CultureInfo.InvariantCulture) : 1,
                uint.Parse(match.Groups[3].Value, CultureInfo.InvariantCulture));
        }
    }

    // Four components of the format's kind.
    private static (Component Kind, string Value) Widen(Format format, string raw)
    {
        if (format.Unpack is "snorm10a2" or "unorm10a2" or "rg11b10")
        {
            return (format.Kind, $"sharpemu_fetch_{format.Unpack}({raw})");
        }

        var (type, zero, one) = format.Unpack is not null ? ("uint", "0u", "0u") : format.Kind switch
        {
            Component.UInt => ("uint", "0u", "1u"),
            Component.Int => ("int", "0", "1"),
            _ => ("float", "0.0f", "1.0f"),
        };
        var value = format.Count switch
        {
            1 => $"{type}4({type}({raw}), {zero}, {zero}, {one})",
            2 => $"{type}4({type}2({raw}), {zero}, {one})",
            3 => $"{type}4({type}3({raw}), {one})",
            _ => $"{type}4({raw})",
        };
        // The normalized formats go through the packed form Metal unpacks; the missing components are put back after it.
        return format.Unpack is null
            ? (format.Kind, value)
            : (Component.Float, $"sharpemu_fetch_{format.Unpack}({value}, {format.Count}u)");
    }

    private static string Convert(Component wanted, (Component Kind, string Value) value) => (wanted, value.Kind) switch
    {
        (Component.Float, Component.UInt or Component.Int) => $"float4({value.Value})",
        (Component.UInt, Component.Int) => $"uint4({value.Value})",
        (Component.Int, Component.UInt) => $"int4({value.Value})",
        _ => value.Value,
    };

    private static string Select(int count) => count switch
    {
        1 => ".x",
        2 => ".xy",
        3 => ".xyz",
        _ => string.Empty,
    };

    private const string Helpers = """

        static inline float4 sharpemu_fetch_defaults(float4 value, uint count)
        {
            return float4(value.x, count > 1u ? value.y : 0.0f, count > 2u ? value.z : 0.0f, count > 3u ? value.w : 1.0f);
        }

        static inline float4 sharpemu_fetch_unorm8(uint4 value, uint count)
        {
            return sharpemu_fetch_defaults(unpack_unorm4x8_to_float(value.x | value.y << 8u | value.z << 16u | value.w << 24u), count);
        }

        static inline float4 sharpemu_fetch_snorm8(uint4 value, uint count)
        {
            return sharpemu_fetch_defaults(unpack_snorm4x8_to_float(value.x | value.y << 8u | value.z << 16u | value.w << 24u), count);
        }

        static inline float4 sharpemu_fetch_unorm16(uint4 value, uint count)
        {
            return sharpemu_fetch_defaults(float4(
                unpack_unorm2x16_to_float(value.x | value.y << 16u), unpack_unorm2x16_to_float(value.z | value.w << 16u)), count);
        }

        static inline float4 sharpemu_fetch_snorm16(uint4 value, uint count)
        {
            return sharpemu_fetch_defaults(float4(
                unpack_snorm2x16_to_float(value.x | value.y << 16u), unpack_snorm2x16_to_float(value.z | value.w << 16u)), count);
        }

        static inline float4 sharpemu_fetch_unorm10a2(uint value)
        {
            return unpack_unorm10a2_to_float(value);
        }

        static inline float4 sharpemu_fetch_snorm10a2(uint value)
        {
            const int3 color = int3(int(value << 22u), int(value << 12u), int(value << 2u)) >> 22;
            return max(float4(float3(color) / 511.0f, float(int(value) >> 30)), -1.0f);
        }

        static inline float4 sharpemu_fetch_rg11b10(uint value)
        {
            return float4(
                float(as_type<half>(ushort((value & 0x7FFu) << 4u))),
                float(as_type<half>(ushort(((value >> 11u) & 0x7FFu) << 4u))),
                float(as_type<half>(ushort((value >> 22u) << 5u))),
                1.0f);
        }


        """;
}
