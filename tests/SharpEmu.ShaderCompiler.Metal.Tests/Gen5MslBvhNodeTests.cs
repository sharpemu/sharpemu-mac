// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>The node test of Templates/bvh_node_prelude.msl against the one of bvh_prelude.msl, which it replaces for the same
/// bits. The tests of <see cref="Gen5MslBvhIntersectTests"/> run through it as well: it is the default.</summary>
public sealed class Gen5MslBvhNodeTests(ITestOutputHelper output)
{
    private const uint Invalid = 0xFFFFFFFFu;

    // IMAGE_BVH64_INTERSECT_RAY v16..v19 <- v0..v11, s12..s15; S_ENDPGM.
    private static readonly uint[] FourChildren = [0xF0009F01u | (0x67u << 18), (16u << 8) | (3u << 16), 0xBF810000u];

    private static string Translate(uint[] words, bool node, bool floatBoxes = true)
    {
        var options = Gen5MslCodegenOptions.FromEnvironment with { InlineBvhNodeTest = node, FloatBvhBoxes = floatBoxes };
        return Gen5ComputeFixtures.CompileRequestOrThrow(new Gen5ComputeFixture("bvh-node", words, 0, 0), options: options).Source;
    }

    [Fact]
    public void TheSwitchKeepsTheOldTestAndItsSource()
    {
        const string Ranges = "sharpemu_ranges, ";
        const string before = "sharpemu_bvh_intersect_ray(";
        const string after = "sharpemu_bvh4_intersect_ray(";
        var words = FourChildren;
        var on = Translate(words, node: true);
        Assert.Contains(after + Ranges, on, StringComparison.Ordinal);
        var off = Translate(words, node: false);
        Assert.Contains(before + Ranges, off, StringComparison.Ordinal);
        Assert.DoesNotContain(after, off, StringComparison.Ordinal);
        Assert.DoesNotContain(after, Translate(words, node: true, floatBoxes: false), StringComparison.Ordinal);

        // Off is the source of before: on without the template and with the other name.
        Assert.Equal(off, on.Replace(MslTemplates.Render("bvh_node_prelude"), "", StringComparison.Ordinal).Replace(after + Ranges, before + Ranges, StringComparison.Ordinal));
    }

    // What makes the test fast is what it does without: a function out of line, or an array a loop indexes, gives every
    // thread of a traversal a stack, which costs more than the arithmetic it saves.
    [Fact]
    public void TheNodeTestCallsNothingOutOfLine()
    {
        var node = MslTemplates.Render("bvh_node_prelude");
        Assert.DoesNotContain("noinline", node, StringComparison.Ordinal);
        Assert.DoesNotContain("_apart(", node, StringComparison.Ordinal);
        Assert.DoesNotContain("_boxes_exact(", node, StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_bvh_fetch(", node, StringComparison.Ordinal);
    }

    // Nodes of every type with bounds that tie: flat boxes, children that share faces, planes and extents a few units around
    // one distance, rays along an axis, through a triangle's corners and along its edges, and values at the ends of what the
    // float unit takes. The node and the ray lie in the buffer the shader reads as guest memory.
    [Fact]
    public void EveryNodeTypeReturnsTheBitsOfTheOldTest()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Numerical execution requires the exclusive Metal device gate.");
            return;
        }

        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        const int Nodes = 1 << 15;
        const int Words = 64;
        const int RayWord = 32;
        const int AnswerWord = 47;
        var random = new Random(20261230);
        var input = new byte[Nodes * Words * 4];
        static uint Bits(float value) => BitConverter.SingleToUInt32Bits(value);
        uint[] edges = [0u, 1u << 31, 1u, 0x807FFFFFu, 0x00800000u, 0x307FFFFFu, 0x30800000u, 0x337FFFFFu, 0x33800000u, 0x717FFFFFu, 0x71800000u, 0x7F7FFFFFu,
            0x7F800000u, 0xFF800000u, 0x7FC00000u];
        for (var node = 0; node < Nodes; node++)
        {
            void Put(int word, uint value) => BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan((node * Words + word) * 4), value);
            float Coordinate() => random.Next(2) == 0 ? random.Next(-16, 17) / 4f : (random.NextSingle() - 0.5f) * 8;
            uint Near(float value, int units) => float.IsFinite(value) && value != 0f ? (uint)((int)Bits(value) + random.Next(-units, units + 1)) : Bits(value);
            var type = node % 3 == 0 ? random.Next(4) : 4 + node % 2;
            var origin = new[] { Coordinate() + 0.01f, Coordinate(), Coordinate() - 6f };
            var direction = new[] { Coordinate(), Coordinate(), 1f + random.NextSingle() * 4 };
            if (random.Next(8) == 0) direction[random.Next(3)] = 0f;
            var inverse = direction.Select(value => 1f / value).ToArray();
            var extent = new[] { 1e4f, 3f, 1f, float.PositiveInfinity }[random.Next(4)];
            if (type < 4)
            {
                var vertices = Enumerable.Range(0, 15).Select(_ => Coordinate()).ToArray();
                if (random.Next(6) == 0) Array.Copy(vertices, 0, vertices, 3 * (1 + random.Next(4)), 3);
                if (random.Next(3) != 0)
                {
                    // Through a vertex, an edge's middle or the middle of three.
                    var corners = Enumerable.Range(0, 1 + random.Next(3)).Select(_ => random.Next(5)).ToArray();
                    direction = Enumerable.Range(0, 3).Select(axis => corners.Average(corner => vertices[corner * 3 + axis]) - origin[axis]).ToArray();
                    inverse = direction.Select(value => 1f / value).ToArray();
                }

                for (var word = 0; word < 15; word++) Put(word, random.Next(200) == 0 ? edges[random.Next(edges.Length)] : Bits(vertices[word]));
                Put(15, (uint)random.NextInt64(1L << 32));
            }
            else
            {
                var bounds = new float[24];
                for (var slot = 0; slot < 24; slot += 6)
                for (var axis = 0; axis < 3; axis++)
                {
                    float a = Coordinate(), b = random.Next(4) == 0 ? a : Coordinate();
                    if (type == 4) (a, b) = ((float)(Half)a, (float)(Half)b);
                    (bounds[slot + axis], bounds[slot + axis + 3]) = random.Next(40) == 0 ? (MathF.Max(a, b), MathF.Min(a, b)) : (MathF.Min(a, b), MathF.Max(a, b));
                    if (slot > 0 && random.Next(3) == 0) (bounds[slot + axis], bounds[slot + axis + 3]) = (bounds[axis], bounds[axis + 3]);
                }

                if (random.Next(2) == 0)
                {
                    // One to three axes meet a plane of the node at nearly the same distance.
                    var distance = random.NextSingle() * 8 + 0.01f;
                    for (var axis = random.Next(3); axis < 3; axis++)
                        inverse[axis] = BitConverter.UInt32BitsToSingle(Near(distance / (bounds[random.Next(4) * 6 + random.Next(2) * 3 + axis] - origin[axis]), random.Next(2) * 6));
                    if (random.Next(3) == 0) extent = BitConverter.UInt32BitsToSingle(Near(distance, 6));
                }

                for (var child = 0; child < 4; child++) Put(child, random.Next(8) == 0 ? Invalid : (uint)(child * 8 + 5));
                for (var slot = 0; slot < 24; slot++)
                {
                    var value = random.Next(200) == 0 ? edges[random.Next(edges.Length)] : Bits(bounds[slot]);
                    if (type == 5) Put(4 + slot, value);
                    else BinaryPrimitives.WriteHalfLittleEndian(input.AsSpan((node * Words + 4) * 4 + slot * 2), (Half)BitConverter.UInt32BitsToSingle(value));
                }
            }

            for (var axis = 0; axis < 3; axis++)
            {
                Put(RayWord + axis, random.Next(60) == 0 ? edges[random.Next(edges.Length)] : Bits(origin[axis]));
                Put(RayWord + 4 + axis, Bits(direction[axis]));
                Put(RayWord + 8 + axis, random.Next(60) == 0 ? edges[random.Next(edges.Length)] : Bits(inverse[axis]));
            }

            Put(RayWord + 3, random.Next(60) == 0 ? edges[random.Next(edges.Length)] : Bits(extent));
            Put(RayWord + 7, (uint)type);
            Put(RayWord + 11, (random.Next(3) == 0 ? (uint)random.Next(256) << 23 : 0u) | (random.Next(5) == 0 ? 0u : 1u << 31));
            Put(RayWord + 12, 0x80000000u | (uint)random.Next(2) << 24);
        }

        // The answer: bit 0 a difference, bit 1 a hit, bit 2 a box node the rounded planes settle, bit 3 one the exact entries do.
        // A NaN's payload in a triangle's result is not the same from one compile to the next.
        var source = Gen5MslTranslator.DeviceAddressPrelude() + MslTemplates.Render("bvh_prelude") + MslTemplates.Render("bvh_node_prelude") + $$"""

            __attribute__((noinline)) static uint4 old_test(device const Gen5AddressRange* ranges, device uint* faults, uint4 descriptor, ulong node, float extent, float3 origin, float3 dir, float3 inverse)
            {
                Gen5RangeCache cache = { 0ul, 0ul, nullptr };
                return sharpemu_bvh_intersect_ray(ranges, 1u, faults, 0u, cache, descriptor, node, extent, origin, dir, inverse);
            }

            kernel void every_node(device uint* data [[buffer(0)]], uint lane [[thread_position_in_threadgroup]])
            {
                for (uint i = lane; i < {{Nodes}}u; i += 256u)
                {
                    device uint* node = data + i * {{Words}}u;
                    device uint* ray = node + {{RayWord}}u;
                    device Gen5AddressRange* range = (device Gen5AddressRange*)(ray + 16u);
                    range->first_page = 1024ul;
                    range->page_count = {{Nodes * Words * 4 / 0x4000}}ul;
                    range->base = data;
                    uint type = ray[7];
                    float3 origin = as_type<float3>(uint3(ray[0], ray[1], ray[2]));
                    float3 dir = as_type<float3>(uint3(ray[4], ray[5], ray[6]));
                    float3 inverse = as_type<float3>(uint3(ray[8], ray[9], ray[10]));
                    float extent = as_type<float>(ray[3]);
                    uint4 descriptor = uint4(1024u << 6, ray[11], {{Nodes * 4 - 1}}u, ray[12]);
                    ulong pointer = ((ulong)i << 5) | type;
                    Gen5RangeCache cache = { 0ul, 0ul, nullptr };
                    uint4 expected = old_test(range, data, descriptor, pointer, extent, origin, dir, inverse);
                    uint4 actual = sharpemu_bvh4_intersect_ray(range, 1u, data, 0u, cache, descriptor, pointer, extent, origin, dir, inverse);
                    bool4 same = expected == actual || (type < 4u && (expected & 0x7FFFFFFFu) > 0x7F800000u && (actual & 0x7FFFFFFFu) > 0x7F800000u);
                    uint answer = (all(same) ? 0u : 1u) | (any(expected != 0xFFFFFFFFu) && expected.x != 0x7F800000u ? 2u : 0u);
                    if (type > 3u && sharpemu_bvh4_float_ray(as_type<uint3>(origin), as_type<uint3>(inverse)) && sharpemu_bvh_float_extent(extent))
                    {
                        device const uint4* unit = (device const uint4*)node;
                        float factor = 1.0f + float((ray[11] >> 23) & 255u) * 0x1p-24f;
                        answer |= sharpemu_bvh4_rounded(sharpemu_bvh4_bounds(unit, unit + 4, type == 5u), factor, extent, origin, inverse).settled ? 4u
                            : (sharpemu_bvh4_close(unit, unit + 4, type == 5u, factor, extent, origin, inverse).settled ? 8u : 0u);
                    }
                    ray[{{AnswerWord - RayWord}}] = answer;
                }
            }
            """;
        Assert.True(MetalNative.TryCompileLibrary("#include <metal_stdlib>\nusing namespace metal;\n" + source, out var library, out var error), error);
        Assert.True(MetalNative.TryExecuteOnBuffer(library, "every_node", input, 256, out var result, out error), error);
        var answers = Enumerable.Range(0, Nodes).Select(node => BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan((node * Words + AnswerWord) * 4))).ToArray();
        int Count(uint bit) => answers.Count(answer => (answer & bit) != 0);
        output.WriteLine($"{Nodes} nodes, {Count(1)} different, {Count(2)} hit, {Count(4)} settled by the rounded planes, {Count(8)} by exact entries");
        Assert.Equal(0, Count(1));
        // Every step has nodes to decide.
        Assert.True(Count(2) > Nodes / 10);
        Assert.True(Count(4) > Nodes / 5);
        Assert.True(Count(8) > Nodes / 100);
    }
}
