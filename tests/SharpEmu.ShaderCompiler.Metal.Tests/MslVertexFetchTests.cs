// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Text;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The vertex fetch a program's rectangle-list form does in the shader (Gen5MslVertexFetch) against Metal's own: the
/// same records are read through a vertex descriptor and through the fetch, and must give the same bits.
/// </summary>
public sealed class MslVertexFetchTests(ITestOutputHelper output)
{
    // Every 16-bit value comes up in every component, and so does every pair of them somewhere in the random records.
    private const int Records = 1 << 16;
    private const uint Stride = 20;
    private const uint Offset = 4;
    private const uint BindingOffset = 8;

    // MTLVertexFormat values the backend maps guest formats to (MetalV2Formats.VertexFormat), with what they give.
    public static TheoryData<uint, string> Formats()
    {
        var data = new TheoryData<uint, string>();
        foreach (var format in (uint[])[1, 2, 3, 13, 14, 15, 36, 37, 38, 39, 45, 49])
        {
            data.Add(format, "uint");
        }

        foreach (var format in (uint[])[4, 5, 6, 16, 17, 18, 32, 33, 34, 35, 46, 50])
        {
            data.Add(format, "int");
        }

        foreach (var format in (uint[])[7, 8, 9, 10, 11, 12, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 40, 41, 47, 48, 51, 52, 53, 54])
        {
            data.Add(format, "float");
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(Formats))]
    public void TheFetchGivesTheBitsTheVertexDescriptorGives(uint format, string type)
    {
        if (SkipWithoutMetalDevice("the vertex fetch comparison")) return;
        foreach (var count in (int[])[1, 2, 3, 4])
        {
            Compare(format, type, count, stride: Stride, perInstance: false);
        }
    }

    // The guest's scaled formats give a program floats out of integers.
    [Theory]
    [InlineData(3u)]
    [InlineData(6u)]
    [InlineData(13u)]
    [InlineData(18u)]
    [InlineData(45u)]
    [InlineData(50u)]
    public void AnIntegerFormatReadAsFloatsIsConverted(uint format)
    {
        if (SkipWithoutMetalDevice("the vertex fetch comparison")) return;
        Compare(format, "float", 4, stride: Stride, perInstance: false);
    }

    // A buffer stepped per instance is read at the instance index, and one without a stride at its first record.
    [Theory]
    [InlineData(Stride, true)]
    [InlineData(0u, false)]
    public void AnInstanceBufferAndAConstantOneAreReadAsTheDescriptorReadsThem(uint stride, bool perInstance)
    {
        if (SkipWithoutMetalDevice("the vertex fetch comparison")) return;
        Compare(31, "float", 4, stride, perInstance);
    }

    [Fact]
    public void AnAttributeTheLayoutLacksIsRefused()
    {
        var lines = Struct("float", 4).Split('\n');
        Assert.Throws<InvalidOperationException>(() => Gen5MslVertexFetch.Emit(new StringBuilder(), lines, [new(1, 31, 0, 2, 16, false)]));
        Assert.Throws<NotSupportedException>(() => Gen5MslVertexFetch.Emit(new StringBuilder(), lines, [new(0, 0, 0, 2, 16, false)]));
        var integers = Struct("uint", 4).Split('\n');
        Assert.Throws<InvalidOperationException>(() => Gen5MslVertexFetch.Emit(new StringBuilder(), integers, [new(0, 31, 0, 2, 16, false)]));
    }

    private void Compare(uint format, string type, int count, uint stride, bool perInstance)
    {
        Gen5MslVertexAttribute[] attributes = [new(0, format, Offset, 2, stride, perInstance)];
        var input = Struct(type, count);
        var member = count == 1 ? type : $"{type}{count}";
        var source = new StringBuilder("#include <metal_stdlib>\nusing namespace metal;\n").Append(input);
        Gen5MslVertexFetch.Emit(source, input.Split('\n'), attributes);
        source.Append($$"""
            static inline void store(device uint4* results, uint slot, {{member}} value)
            {
                uint4 words = 0u;
                for (uint component = 0u; component < {{count}}u; component++)
                {
                    words[component] = as_type<uint>({{(count == 1 ? "value" : "value[component]")}});
                }

                results[slot] = words;
            }

            vertex void by_descriptor(
                Gen5VsIn input [[stage_in]], device uint4* results [[buffer(3)]],
                uint vertex_index [[vertex_id]], uint instance [[instance_id]])
            {
                store(results, {{(perInstance ? "instance" : "vertex_index")}}, input.in0);
            }

            vertex void by_fetch(
                {{string.Join(", ", Gen5MslVertexFetch.Parameters(attributes))}}, device uint4* results [[buffer(3)]],
                uint vertex_index [[vertex_id]], uint instance [[instance_id]])
            {
                const Gen5VsIn input = {{Gen5MslVertexFetch.Call(attributes, "vertex_index", "instance")}};
                store(results, {{(perInstance ? "instance" : "vertex_index")}}, input.in0);
            }

            """);
        Assert.True(MetalNative.TryCompileLibrary(source.ToString(), out var library, out var error), $"{error}\n{source}");
        var bytes = VertexBytes();
        Assert.True(MetalNative.TryStoreVertices(
            library, "by_descriptor", attributes[0], bytes, BindingOffset, Records, out var expected, out error, perInstance),
            $"format {format} as {member}: {error}");
        Assert.True(MetalNative.TryStoreVertices(
            library, "by_fetch", null, bytes, BindingOffset, Records, out var actual, out error, perInstance), error);
        var different = 0;
        var first = string.Empty;
        for (var index = 0; index < expected.Length; index++)
        {
            if (expected[index] == actual[index] || (type == "float" &&
                float.IsNaN(BitConverter.UInt32BitsToSingle(expected[index])) && float.IsNaN(BitConverter.UInt32BitsToSingle(actual[index]))))
            {
                continue;
            }

            if (different++ == 0)
            {
                first = $"record {index / 4} component {index % 4}: descriptor 0x{expected[index]:X8}, fetch 0x{actual[index]:X8}, " +
                    $"bytes {Convert.ToHexString(bytes, (int)(BindingOffset + ((uint)(index / 4) * stride) + Offset), 16)}";
            }
        }

        Assert.True(different == 0, $"format {format} as {member}: {different} words differ, first {first}");
        Assert.Contains(expected, static word => word != 0);
        output.WriteLine($"format {format} as {member}: {Records} records alike");
    }

    // As Gen5MslTranslator declares it.
    private static string Struct(string type, int count) =>
        $"struct Gen5VsIn\n{{\n    {type}{(count == 1 ? string.Empty : count)} in0 [[attribute(0)]];\n}};\n\n";

    // Each record's attribute starts with every 16-bit value in turn, moved on by an odd step in each half after it, so
    // each half takes all of them. The first record is not all zeros: a buffer without a stride is read there alone.
    private static byte[] VertexBytes()
    {
        var bytes = new byte[BindingOffset + (Records * Stride) + 16];
        for (var record = 0; record < Records; record++)
        {
            var halves = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan((int)(BindingOffset + (record * Stride) + Offset), 16));
            for (var half = 0; half < halves.Length; half++)
            {
                halves[half] = (ushort)(0x3FC1 + (record * (1 + (half * 40502))));
            }
        }

        return bytes;
    }

    private bool SkipWithoutMetalDevice(string activity)
    {
        if (MetalNative.IsAvailable) return false;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            $"The required gate cannot run {activity} without a Metal device.");
        output.WriteLine($"No Metal device on this host; {activity} skipped.");
        return true;
    }
}
