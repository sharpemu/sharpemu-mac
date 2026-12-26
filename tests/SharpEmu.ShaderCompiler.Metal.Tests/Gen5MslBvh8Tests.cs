// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// IMAGE_BVH8_INTERSECT_RAY (MIMG 0xE5) and DS_BVH_STACK_PUSH8_POP1_RTN_B32 (DS 0xE1), upstream
// 3b5896ee4. The Metal twins of upstream's Gen5Bvh8Tests and DeviceAddressShaderTests.Bvh8 cases
// (same programs and expected values), then each lane of a dispatch runs one random node or stack
// step against Gen5Bvh8Reference, which mirrors upstream's SPIR-V lowering.
public sealed class Gen5MslBvh8Tests(ITestOutputHelper output)
{
    private const ulong GuestBase = 0x4000_0000;
    private const int GuestBytes = 0x8000;
    private const uint FaultWords = 0x1000;
    private const int Lanes = 32;
    private const int LaneBytes = 256;
    private const int NodeBytes = 512;
    private const uint Invalid = Gen5Bvh8Reference.Invalid;
    private const uint Sentinel = 0xC0FF_EEBA;

    private const uint Load4 = 0xE0381000;   // buffer_load_dwordx4 offen
    private const uint Load2 = 0xE0341000;   // buffer_load_dwordx2 offen
    private const uint Load1 = 0xE0301000;   // buffer_load_dword offen
    private const uint Store4 = 0xE0781000;  // buffer_store_dwordx4 offen
    private const uint Store2 = 0xE0741000;  // buffer_store_dwordx2 offen
    private const uint Store1 = 0xE0701000;  // buffer_store_dword offen

    private static uint Mubuf(uint data) => 1u | (data << 8) | (2u << 16) | (0x80u << 24);

    // ---- translation (upstream Gen5Bvh8Tests) ----

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Bvh8TranslatesWithResultsAndInstanceRayRegisters(bool nsa)
    {
        // image_bvh8_intersect_ray v[32:41], v[12:22] (or the NSA list), s[12:15]
        uint[] words = nsa
            ? [0xF1949F05, 0x0003200C, 0x301E1D1C, 0x00003E38, 0xBF810000]
            : [0xF1949F01, 0x0003200C, 0xBF810000];
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(new Gen5ComputeFixture("bvh8", words, 0, 0));
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_DUMP_MSL") == "1") output.WriteLine(shader.Source);
        Assert.Contains("sharpemu_bvh8_intersect_ray(", shader.Source, StringComparison.Ordinal);
        // The origin and direction registers are written back from the instance outputs.
        uint[] origin = nsa ? [48, 49, 50] : [16, 17, 18];
        foreach (var register in origin)
            Assert.Matches($@"\bv\[?{register}\]? = as_type<uint>\(", shader.Source);
        CompileOnDevice(shader.Source);
    }

    [Fact]
    public void BvhStackTranslatesToLdsReadsAndWrites()
    {
        // ds_bvh_stack_push8_pop1_rtn_b32 v0, v53, v60, v[0:7] offset:16
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(
            new Gen5ComputeFixture("bvh-stack", [0xDB840010, 0x00003C35, 0xBF810000], 0, 0), localDataShareDwords: 16 * 32);
        Assert.Contains("sharpemu_lds[", shader.Source, StringComparison.Ordinal);
        Assert.Contains("insert_bits(", shader.Source, StringComparison.Ordinal);
        CompileOnDevice(shader.Source);
    }

    // ---- upstream DeviceAddressShaderTests.Bvh8 twins ----

    [Theory]
    [InlineData(0u)]
    [InlineData(3u)]
    [InlineData(6u)]
    public void Bvh8_IntersectsMappedNodeAndReturnsRegisters(uint kind)
    {
        var bytes = new byte[GuestBytes];
        void Word(int index, uint value) => BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(index * 4), value);
        void Real(int index, float value) => Word(index, BitConverter.SingleToUInt32Bits(value));
        if (kind == 6)
        {
            Real(0, 1); Real(5, 1); Real(10, 1);
            Real(3, 10); Real(7, 20); Real(11, 30);
            Word(12, 0xa8); Word(13, 0x51); Word(14, 0x36); Word(15, 0x12040506);
        }
        else if (kind == 3)
        {
            // Two adjacent 64-byte compressed four-child blocks. Each bound spans 18 bits.
            for (var slot = 0; slot < 2; slot++)
            {
                void Pack(int offset, int count, uint value)
                {
                    for (var bit = 0; bit < count; bit++)
                        if ((value & (1u << bit)) != 0)
                            bytes[slot * 64 + (offset + bit) / 8] |= (byte)(1 << ((offset + bit) % 8));
                }
                Pack(0, 29, (uint)(0x120 + slot * 0x20));
                uint[] types = [2, 5, 6, 0];
                for (var axis = 0; axis < 3; axis++) Pack(56 + axis * 8, 8, 127);
                for (var child = 0; child < 4; child++)
                {
                    Pack(29 + child * 3, 3, types[child]);
                    for (var component = 0; component < 6; component++)
                        Pack(80 + child * 108 + component * 18, 18, component < 3 ? 0x30000u : 0x10000u);
                }
            }
        }
        else
        {
            Real(0, -1); Real(1, -1); Real(2, 2);
            Real(3, 1); Real(4, -1); Real(5, 2);
            Real(6, 0); Real(7, 1); Real(8, 2);
            Word(14, 0xd5); Word(15, 0x104);
        }

        float[] inputs = [0, 0, -2, 0.01f, 0.02f, 1];
        var lane = new Bvh8Lane(0, 0, 100f, 0x10, inputs[..3], inputs[3..], kind, Enumerable.Repeat(Sentinel, 10).ToArray());
        var run = RunBvh8(bytes, [(uint)(GuestBase >> 8), 0, 1, 0x80500000], [lane], out var faults);
        if (run is null) return;
        var actual = run[0];
        if (kind == 6)
        {
            Assert.Equal(new uint[] { Sentinel, Sentinel, 0xa8, 0x51, Sentinel, Sentinel, 0x40506, 0x36, Sentinel, Sentinel }, actual[..10]);
            Assert.Equal(new float[] { 10, 20, 28, 0.01f, 0.02f, 1 }, actual[10..].Select(BitConverter.UInt32BitsToSingle));
        }
        else
        {
            Assert.Equal(inputs, actual[10..].Select(BitConverter.UInt32BitsToSingle));
            if (kind == 3)
            {
                Assert.Equal(new uint[] { 0x902, 0x925, 0x936, 0x940, 0xa02, 0xa25, 0xa36, 0xa40, uint.MaxValue, uint.MaxValue }, actual[..10]);
            }
            else
            {
                Assert.Equal(4f, BitConverter.UInt32BitsToSingle(actual[0]) / BitConverter.UInt32BitsToSingle(actual[1]), 4);
                Assert.Equal(new uint[] { 0x104, 1, 0x7f800000, 0x3f800000, uint.MaxValue, 0, 0xd5, uint.MaxValue }, actual[2..10]);
            }
        }
        Assert.All(faults, word => Assert.Equal(0u, word));
    }

    [Theory]
    [InlineData(0xffffffffu, 0x18u, 0x20u)]
    [InlineData(0x18u, 0x20u, 0xfffffffeu)]
    [InlineData(0x30u, 0xfffffffeu, 0xfffffffeu)]
    public void BvhStack_PushesReverseOrderAndResumesAfterPreviousNode(uint previous, uint first, uint second)
    {
        // Upstream's program: a stack word of 0, then the step with children (0x18, 0x20, six
        // empty), then a step with no children and no previous node; capacity 8.
        var nodes = new uint[8];
        Array.Fill(nodes, uint.MaxValue);
        nodes[0] = 0x18;
        nodes[1] = 0x20;
        var empty = Enumerable.Repeat(uint.MaxValue, 8).ToArray();
        var lane = new StackLane(0, [(previous, nodes), (uint.MaxValue, empty)]);
        var run = RunStack([lane], capacity: 8);
        if (run is null) return;
        Assert.Equal(first, run[0][0].Node);
        Assert.Equal(second, run[0][1].Node);
    }

    // ---- random sweeps against the model ----

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(6)]
    [InlineData(7)]
    [InlineData(8)]
    public void RandomNodesMatchTheModel(int seed)
    {
        var random = new Random(seed * 7919);
        var guest = new byte[GuestBytes];
        var lanes = new Bvh8Lane[Lanes];
        // One descriptor per dispatch: a base at GuestBase and every lane's node inside it.
        var d1 = (uint)(GuestBase >> 40) | ((uint)random.Next(4) << 23) | ((uint)random.Next(4) << 21) |
            (random.Next(2) == 0 ? 0u : 1u << 20) | (random.Next(3) == 0 ? 0u : 1u << 31);
        var d3 = (8u << 28) | (random.Next(2) == 0 ? 0u : 1u << 24) | (random.Next(2) == 0 ? 0u : 1u << 23) |
            (random.Next(4) == 0 ? 0u : 1u << 22) | (random.Next(2) == 0 ? 0u : 1u << 21) | (random.Next(2) == 0 ? 0u : 1u << 20);
        uint[] descriptor = [(uint)(GuestBase >> 8), d1, (uint)(GuestBytes / 64 - 1), d3];
        for (var lane = 0; lane < Lanes; lane++)
        {
            var kind = (uint)(lane % 8);
            var offset = lane * NodeBytes;
            FillNode(random, guest, offset, kind);
            var flags = random.Next(3) == 0 ? (uint)random.Next(1024) : 0u;
            float[] origin = [Coordinate(random, 1f), Coordinate(random, 1f), -5f + Coordinate(random, 1f)];
            float[] direction = [Coordinate(random, 0.5f), Coordinate(random, 0.5f), 1f + Coordinate(random, 0.25f)];
            if (random.Next(8) == 0) direction[random.Next(2)] = random.Next(2) == 0 ? 0f : -0f;
            var extent = random.Next(6) == 0 ? 3f : 100f;
            var registers = Enumerable.Range(0, 10).Select(_ => (uint)random.NextInt64(1L << 32)).ToArray();
            lanes[lane] = new Bvh8Lane((uint)(offset >> 3), flags << 22, extent, (uint)random.Next(256), origin, direction,
                kind, registers);
        }

        // The sweep has to reach hits, not only the invalid and missed paths.
        int boxHits = 0, triangleHits = 0, instances = 0;
        for (var lane = 0; lane < Lanes; lane++)
        {
            var model = Expected(guest, descriptor, lanes[lane]);
            var kind = lanes[lane].Node;
            if (kind is >= 2 and <= 5 && model[..8].Any(word => word != Invalid)) boxHits++;
            if (kind < 2 && (model[0] != 0x7F80_0000 || model[4] != 0x7F80_0000)) triangleHits++;
            if (kind == 6 && model[2] != lanes[lane].Registers[2]) instances++;
        }
        output.WriteLine($"seed {seed}: box lanes with hits {boxHits}, triangle lanes with hits {triangleHits}, instances {instances}");
        Assert.True(boxHits > 0, "no box lane hit a child");

        var actual = RunBvh8(guest, descriptor, lanes, out _);
        if (actual is null) return;
        for (var lane = 0; lane < Lanes; lane++)
        {
            var expected = Expected(guest, descriptor, lanes[lane]);
            var triangle = lanes[lane].Node < 2;
            for (var dword = 0; dword < 16; dword++)
            {
                var same = actual[lane][dword] == expected[dword] || (triangle && dword < 10 &&
                    float.IsNaN(BitConverter.UInt32BitsToSingle(actual[lane][dword])) &&
                    float.IsNaN(BitConverter.UInt32BitsToSingle(expected[dword])));
                if (!same)
                    output.WriteLine($"lane {lane} kind {lanes[lane].Node} dword {dword}: gpu 0x{actual[lane][dword]:X8} model 0x{expected[dword]:X8}");
                Assert.True(same, $"seed {seed} lane {lane} kind {lanes[lane].Node} dword {dword}: gpu 0x{actual[lane][dword]:X8}, model 0x{expected[dword]:X8}");
            }
        }
    }

    // Every compressed bound decodes as the model decodes it: each exponent, each magnitude near a
    // power of two, both signs and both rounding directions.
    [Fact]
    public void CompressedBoundsDecodeLikeTheModel()
    {
        var random = new Random(18);
        var guest = new byte[GuestBytes];
        var lanes = new Bvh8Lane[Lanes];
        uint[] descriptor = [(uint)(GuestBase >> 8), (uint)(GuestBase >> 40), (uint)(GuestBytes / 64 - 1), (8u << 28) | (1u << 20)];
        for (var lane = 0; lane < Lanes; lane++)
        {
            var block = guest.AsSpan(lane * NodeBytes, 64);
            var words = new uint[16];
            for (var i = 0; i < 16; i++) words[i] = (uint)random.NextInt64(1L << 32);
            var bytes = new byte[64];
            for (var i = 0; i < 16; i++) BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(i * 4), words[i]);
            void Pack(int offset, int count, uint value)
            {
                for (var bit = 0; bit < count; bit++)
                {
                    var index = (offset + bit) / 8;
                    var mask = (byte)(1 << ((offset + bit) % 8));
                    bytes[index] = (value & (1u << bit)) != 0 ? (byte)(bytes[index] | mask) : (byte)(bytes[index] & ~mask);
                }
            }
            // Exponents across the whole range, children of kind 0 (one unit each) without flags.
            for (var axis = 0; axis < 3; axis++)
                Pack(56 + axis * 8, 8, (uint)((lane * 8 + axis * 3 + random.Next(3)) & 255));
            for (var child = 0; child < 4; child++)
            {
                Pack(29 + child * 3, 3, 0);
                Pack(41 + child * 4, child == 3 ? 3 : 4, 0);
                for (var component = 0; component < 6; component++)
                {
                    var magnitude = random.Next(4) switch
                    {
                        0 => 0u,
                        1 => 1u << random.Next(17),
                        2 => (1u << random.Next(1, 18)) - 1,
                        _ => (uint)random.Next(1 << 17),
                    };
                    Pack(80 + child * 108 + component * 18, 18, magnitude | (random.Next(2) == 0 ? 0u : 1u << 17));
                }
            }
            bytes.CopyTo(block);
            lanes[lane] = new Bvh8Lane((uint)(lane * NodeBytes >> 3), 0, float.PositiveInfinity, 0,
                [Coordinate(random, 4f), Coordinate(random, 4f), Coordinate(random, 4f)],
                [Coordinate(random, 1f), Coordinate(random, 1f), Coordinate(random, 1f)], 4, new uint[10]);
        }

        // The model and the device decide every child from the decoded bounds.
        var actual = RunBvh8(guest, descriptor, lanes, out _);
        if (actual is null) return;
        for (var lane = 0; lane < Lanes; lane++)
            Assert.Equal(Expected(guest, descriptor, lanes[lane])[..10], actual[lane][..10]);
    }

    // Box nodes are decided with floats where that gives the same bits, else on the bits. Both have to agree where one hands over
    // to the other: exponents at the ends of the float path's range, zero, subnormal, huge, infinite and NaN bounds, rays and extents.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(6)]
    [InlineData(7)]
    [InlineData(8)]
    public void EdgeValuesOfBoxesAreDecidedAsOnTheBits(int seed)
    {
        uint[] edges = [0u, 0x8000_0000, 1u, 0x8000_0001, 0x007F_FFFF, 0x0080_0000, 0x8080_0000, 0x3380_0000, 0x3F80_0000, 0x7F7F_FFFF, 0xFF7F_FFFF];
        uint[] bounds = [.. edges, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000];
        int[] exponents = [0, 1, 17, 18, 19, 126, 252, 253, 254, 255];
        var random = new Random(seed * 6151);
        float Edge(float usual, uint[] values) => random.Next(5) == 0 ? BitConverter.UInt32BitsToSingle(values[random.Next(values.Length)]) : usual;
        var compressed = seed % 2 == 0;
        uint[] descriptor = [(uint)(GuestBase >> 8), (uint)(GuestBase >> 40) | ((uint)random.Next(4) << 23) | ((uint)random.Next(4) << 21) |
            ((uint)random.Next(2) << 20) | (1u << 31), (uint)(GuestBytes / 64 - 1), (8u << 28) | (1u << 21) | (compressed ? 1u << 20 : 0u)];
        var guest = new byte[GuestBytes];
        var lanes = new Bvh8Lane[Lanes];
        for (var lane = 0; lane < Lanes; lane++)
        {
            var kind = (uint)(2 + lane % 4);
            var node = guest.AsSpan(lane * NodeBytes, NodeBytes);
            FillNode(random, guest, lane * NodeBytes, kind);
            if (kind is 2 or 5)
            {
                for (var dword = 0; dword < 64; dword++)
                {
                    if (dword % 32 is >= 4 and < 28 && random.Next(12) == 0)
                        BinaryPrimitives.WriteUInt32LittleEndian(node[(dword * 4)..], bounds[random.Next(bounds.Length)]);
                }
            }
            else if (compressed)
            {
                // Bytes 7, 8 and 9 of a block are its exponents.
                for (var block = 0; block < 2; block++)
                    for (var axis = 0; axis < 3; axis++)
                        if (random.Next(3) == 0) node[block * 64 + 7 + axis] = (byte)exponents[random.Next(exponents.Length)];
            }

            float[] origin = [Edge(Coordinate(random, 1f), edges), Edge(Coordinate(random, 1f), edges), Edge(-5f + Coordinate(random, 1f), edges)];
            float[] direction = [Edge(Coordinate(random, 0.5f), bounds[..^1]), Edge(Coordinate(random, 0.5f), bounds[..^1]), Edge(1f + Coordinate(random, 0.25f), bounds[..^1])];
            lanes[lane] = new Bvh8Lane((uint)(lane * NodeBytes >> 3), 0, Edge(100f, bounds[..^1]), 0, origin, direction, kind, new uint[10]);
        }

        var actual = RunBvh8(guest, descriptor, lanes, out _);
        var exact = RunBvh8(guest, descriptor, lanes, out _, integerBoxes: true);
        if (actual is null || exact is null) return;
        output.WriteLine($"seed {seed}: {exact.Count(static lane => lane[..8].Any(static word => word != Invalid))} of {Lanes} lanes hit a child");
        for (var lane = 0; lane < Lanes; lane++)
            Assert.Equal(exact[lane], actual[lane]);
    }

    [Theory]
    [InlineData(1, 8u)]
    [InlineData(2, 13u)]
    [InlineData(3, 31u)]
    [InlineData(4, 20u)]
    public void RandomStackStepsMatchTheModel(int seed, uint capacity)
    {
        var random = new Random(seed * 104729);
        var lanes = new StackLane[Lanes];
        for (var lane = 0; lane < Lanes; lane++)
        {
            // A fresh stack (count 0, so every pop reads a slot this lane pushed) on ring base = lane,
            // with arbitrary parent depth, cursor and flag bits.
            var control = ((uint)lane << 15) | ((uint)random.Next(32) << 5) | ((uint)random.Next((int)capacity) << 10) |
                ((uint)random.Next(8) << 29);
            var steps = new List<(uint, uint[])>();
            var history = new List<uint>();
            for (var step = 0; step < StackSteps; step++)
            {
                var nodes = new uint[8];
                for (var i = 0; i < 8; i++)
                {
                    nodes[i] = random.Next(5) switch
                    {
                        0 => 0xFFFF_FFF8u | (uint)random.Next(8),     // a sentinel marker
                        1 => (uint)random.Next(64) << 3 | 6u,          // an instance node
                        _ => ((uint)random.Next(1 << 20) << 3) | (uint)random.Next(6),
                    };
                    history.Add(nodes[i]);
                }
                var previous = random.Next(3) switch
                {
                    0 => 0xFFFF_FFFFu,
                    1 when history.Count > 0 => history[random.Next(history.Count)],
                    _ => 0xFFFF_FFF8u | (uint)random.Next(8),
                };
                steps.Add((previous, nodes));
            }
            lanes[lane] = new StackLane(control, [.. steps]);
        }

        var actual = RunStack(lanes, capacity);
        if (actual is null) return;
        var lds = new uint[8192];
        for (var lane = 0; lane < Lanes; lane++)
        {
            var control = lanes[lane].Control;
            for (var step = 0; step < StackSteps; step++)
            {
                var (previous, nodes) = lanes[lane].Steps[step];
                var expected = Gen5Bvh8Reference.Stack(lds, control, previous, nodes, capacity);
                Assert.True(expected == actual[lane][step],
                    $"seed {seed} lane {lane} step {step}: gpu (0x{actual[lane][step].Node:X8}, 0x{actual[lane][step].Stack:X8}), " +
                    $"model (0x{expected.Node:X8}, 0x{expected.Stack:X8})");
                control = expected.Stack;
            }
        }
    }

    // A ring dword past the LDS is neither written nor read: the push is dropped and the pop
    // returns zero, with the stack word advanced as if it had been written.
    [Fact]
    public void StackSlotsPastTheLdsAreDroppedAndPopZero()
    {
        var nodes = new uint[8];
        Array.Fill(nodes, uint.MaxValue);
        nodes[0] = 0x28;
        var lane = new StackLane(0x3FFFu << 15, [(uint.MaxValue, nodes)]);
        var run = RunStack([lane], capacity: 8);
        if (run is null) return;
        var expected = Gen5Bvh8Reference.Stack(new uint[8192], lane.Control, uint.MaxValue, nodes, 8);
        Assert.Equal(0u, expected.Node);
        Assert.Equal(expected, run[0][0]);
    }

    // ---- programs and execution ----

    private sealed record Bvh8Lane(uint LaneLo, uint LaneHi, float Extent, uint Mask, float[] Origin, float[] Direction,
        uint Node, uint[] Registers);

    private sealed record StackLane(uint Control, (uint Previous, uint[] Nodes)[] Steps);

    private const int StackSteps = 3;

    private static float Coordinate(Random random, float scale) => (float)(random.NextDouble() * 2 - 1) * scale;

    private static void FillNode(Random random, byte[] guest, int offset, uint kind)
    {
        var node = guest.AsMemory(offset, NodeBytes);
        void Word(int index, uint value) => BinaryPrimitives.WriteUInt32LittleEndian(node.Span[(index * 4)..], value);
        void Real(int index, float value) => Word(index, BitConverter.SingleToUInt32Bits(value));
        uint Read(int index) => BinaryPrimitives.ReadUInt32LittleEndian(node.Span[(index * 4)..]);
        uint Pointer() => ((uint)random.Next(1 << 16) << 3) | (uint)random.Next(8);
        switch (kind)
        {
            case 0 or 1:
                // A fan of five vertices near the ray's path, then dwords 14 and 15.
                for (var vertex = 0; vertex < 5; vertex++)
                {
                    Real(vertex * 3, Coordinate(random, 1.5f));
                    Real(vertex * 3 + 1, Coordinate(random, 1.5f));
                    Real(vertex * 3 + 2, random.Next(4) == 0 ? -4f : Coordinate(random, 3f));
                }
                Word(14, Pointer());
                Word(15, (uint)random.NextInt64(1L << 32));
                break;
            case 2 or 5:
                // Float32 boxes: one or two 128-byte blocks of four children.
                for (var block = 0; block < (kind == 2 ? 2 : 1); block++)
                {
                    var b = block * 32;
                    for (var child = 0; child < 4; child++)
                    {
                        Word(b + child, random.Next(6) == 0 ? Invalid : Pointer());
                        var box = RandomBox(random);
                        for (var component = 0; component < 6; component++)
                            Real(b + 4 + child * 6 + component, box[component]);
                    }
                }
                break;
            case 3 or 4:
                // Half boxes or (with compression on) the same bits read as a compressed block, whose
                // exponents are pinned near 2^0 so its bounds stay in range.
                for (var block = 0; block < (kind == 3 ? 2 : 1); block++)
                {
                    var b = block * 16;
                    for (var child = 0; child < 4; child++)
                    {
                        Word(b + child, Pointer());
                        var box = RandomBox(random);
                        for (var component = 0; component < 6; component++)
                        {
                            var slot = child * 6 + component;
                            var half = (uint)BitConverter.HalfToUInt16Bits((Half)box[component]);
                            var index = b + 4 + slot / 2;
                            var current = Read(index);
                            Word(index, slot % 2 == 0 ? (current & 0xFFFF0000) | half : (current & 0xFFFF) | (half << 16));
                        }
                    }
                    var exponents = Read(b + 1);
                    var word2 = Read(b + 2);
                    Word(b + 1, (exponents & 0x00FFFFFF) | ((uint)(124 + random.Next(6)) << 24));
                    Word(b + 2, (word2 & 0xFFFF0000) | (uint)(124 + random.Next(6)) | ((uint)(124 + random.Next(6)) << 8));
                }
                break;
            case 6:
                // An instance: a near-identity transform, BLAS pointer, flags, root and mask/user data.
                for (var row = 0; row < 3; row++)
                {
                    for (var column = 0; column < 3; column++)
                        Real(row * 4 + column, (row == column ? 1f : 0f) + Coordinate(random, 0.3f));
                    Real(row * 4 + 3, Coordinate(random, 20f));
                }
                Word(12, (uint)random.NextInt64(1L << 32));
                Word(13, (uint)random.NextInt64(1L << 32));
                Word(14, Pointer());
                Word(15, (uint)random.NextInt64(1L << 32));
                break;
            default:
                for (var index = 0; index < 32; index++) Word(index, (uint)random.NextInt64(1L << 32));
                break;
        }
    }

    private static float[] RandomBox(Random random)
    {
        float[] a = [Coordinate(random, 3f), Coordinate(random, 3f), Coordinate(random, 3f)];
        float[] b = [Coordinate(random, 3f), Coordinate(random, 3f), Coordinate(random, 3f)];
        var box = new float[6];
        for (var axis = 0; axis < 3; axis++)
        {
            box[axis] = MathF.Min(a[axis], b[axis]);
            box[axis + 3] = MathF.Max(a[axis], b[axis]);
        }
        if (random.Next(10) == 0)
            (box[0], box[3]) = (box[3], box[0]);
        if (random.Next(12) == 0)
            box[random.Next(6)] = float.NaN;
        return box;
    }

    private static uint[] Expected(byte[] guest, uint[] descriptor, Bvh8Lane lane)
    {
        uint Read(ulong address)
        {
            var offset = address - GuestBase;
            return address >= GuestBase && offset + 4 <= GuestBytes ? BinaryPrimitives.ReadUInt32LittleEndian(guest.AsSpan((int)offset)) : 0u;
        }

        var result = Gen5Bvh8Reference.Intersect(Read, address => address >= GuestBase && address - GuestBase < GuestBytes,
            descriptor, lane.LaneLo, lane.LaneHi, lane.Extent, lane.Mask, lane.Origin, lane.Direction, lane.Node, lane.Registers);
        var origin = result.Origin ?? lane.Origin;
        var direction = result.Direction ?? lane.Direction;
        return [.. result.Values, .. origin.Select(BitConverter.SingleToUInt32Bits), .. direction.Select(BitConverter.SingleToUInt32Bits)];
    }

    // Lane L at L * 256: VADDR v[2:12] (lane base, extent, mask, origin, direction, node) from +0, the
    // destination v[16:25] from +48; then image_bvh8_intersect_ray v[16:25], v[2:12], s[12:15], and
    // v[16:25] stored at +128 with the origin and direction registers v[6:11] at +168.
    private static Gen5MslShader CompileBvh8(uint[] descriptor)
    {
        var words = new List<uint>
        {
            0x34020088,                     // v_lshlrev_b32 v1, 8, v0
            Load4 | 0, Mubuf(2),
            Load4 | 16, Mubuf(6),
            Load4 | 32, Mubuf(10),
            Load4 | 48, Mubuf(16),
            Load4 | 64, Mubuf(20),
            Load2 | 80, Mubuf(24),
            0xBF8C3F70,                     // s_waitcnt vmcnt(0)
        };
        for (var dword = 0u; dword < 4; dword++)
        {
            words.Add(0xBE8003FFu | ((12 + dword) << 16));
            words.Add(descriptor[dword]);
        }
        words.Add(0xF1948F01);                          // image_bvh8_intersect_ray, dmask 0xf
        words.Add(2u | (16u << 8) | (3u << 16));
        words.Add(0xBF8C3F70);
        words.AddRange([Store4 | 128, Mubuf(16), Store4 | 144, Mubuf(20), Store2 | 160, Mubuf(24),
            Store2 | 168, Mubuf(6), Store4 | 176, Mubuf(8), 0xBF810000]);
        var fixture = new Gen5ComputeFixture("bvh8-intersect", [.. words], StoreScalarResourceBase: 8, StoreBackingBytes: Lanes * LaneBytes);
        var program = Gen5ComputeFixtures.DecodeOrThrow(fixture);
        Assert.Contains(program.Instructions, instruction =>
            instruction.Control is Gen5RayIntersectControl { Bvh8: true } && instruction.Opcode == "ImageBvh8IntersectRay");
        return Gen5ComputeFixtures.CompileRequestOrThrow(fixture);
    }

    private uint[][]? RunBvh8(byte[] guest, uint[] descriptor, IReadOnlyList<Bvh8Lane> lanes, out uint[] faults, bool integerBoxes = false)
    {
        faults = [];
        var shader = CompileBvh8(descriptor);
        if (integerBoxes) shader = shader with { Source = "#define SHARPEMU_BVH_INTEGER_BOXES\n" + shader.Source };
        var input = new byte[Lanes * LaneBytes];
        for (var lane = 0; lane < lanes.Count; lane++)
        {
            var l = lanes[lane];
            uint[] vaddr = [l.LaneLo, l.LaneHi, BitConverter.SingleToUInt32Bits(l.Extent), l.Mask,
                .. l.Origin.Select(BitConverter.SingleToUInt32Bits), .. l.Direction.Select(BitConverter.SingleToUInt32Bits), l.Node];
            for (var i = 0; i < vaddr.Length; i++)
                BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan(lane * LaneBytes + i * 4), vaddr[i]);
            for (var i = 0; i < 10; i++)
                BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan(lane * LaneBytes + 48 + i * 4), l.Registers[i]);
        }

        if (!RequireDevice()) return null;
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error);
        var (tables, faultBuffer) = MetalNative.CreateGuestMapping(GuestBase, guest, FaultWords);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, input, new byte[PushData.ByteSize],
            shader.ArgumentLayout!, Lanes, out var result, out _, out error, tables: tables), error);
        faults = MetalNative.ReadWords(faultBuffer, (int)FaultWords);
        var actual = new uint[lanes.Count][];
        for (var lane = 0; lane < lanes.Count; lane++)
        {
            actual[lane] = new uint[16];
            for (var i = 0; i < 16; i++)
                actual[lane][i] = BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(lane * LaneBytes + 128 + i * 4));
        }
        return actual;
    }

    // Lane L at L * 256: the stack word in v2 from +0; step k's previous node and eight children in
    // v[3:11] from +16 + 48k; ds_bvh_stack_push8_pop1_rtn_b32 v12, v2, v3, v[4:11]; v12 and v2 stored
    // at +176 + 8k.
    private static Gen5MslShader CompileStack(uint capacity)
    {
        var words = new List<uint>
        {
            0x34020088,                     // v_lshlrev_b32 v1, 8, v0
            Load1 | 0, Mubuf(2),
        };
        for (var step = 0u; step < StackSteps; step++)
        {
            var input = 16 + step * 48;
            var output = 176 + step * 8;
            words.AddRange([Load4 | input, Mubuf(3), Load4 | (input + 16), Mubuf(7), Load1 | (input + 32), Mubuf(11),
                0xBF8C3F70, 0xDB840000 | capacity, 0x0C040302, 0xBF8CC07F,
                Store1 | output, Mubuf(12), Store1 | (output + 4), Mubuf(2)]);
        }
        words.Add(0xBF810000);
        var fixture = new Gen5ComputeFixture("bvh-stack-steps", [.. words], StoreScalarResourceBase: 8, StoreBackingBytes: Lanes * LaneBytes);
        return Gen5ComputeFixtures.CompileRequestOrThrow(fixture, localDataShareDwords: 8192);
    }

    private (uint Node, uint Stack)[][]? RunStack(IReadOnlyList<StackLane> lanes, uint capacity)
    {
        var shader = CompileStack(capacity);
        var input = new byte[Lanes * LaneBytes];
        for (var lane = 0; lane < Lanes; lane++)
        {
            // Lanes the test does not use keep an empty stack on a ring past every used one.
            var l = lane < lanes.Count ? lanes[lane] : new StackLane((uint)(0x2000 + lane) << 15,
                Enumerable.Range(0, StackSteps).Select(_ => (uint.MaxValue, Enumerable.Repeat(uint.MaxValue, 8).ToArray())).ToArray());
            BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan(lane * LaneBytes), l.Control);
            for (var step = 0; step < StackSteps; step++)
            {
                var (previous, nodes) = step < l.Steps.Length ? l.Steps[step] : (uint.MaxValue, Enumerable.Repeat(uint.MaxValue, 8).ToArray());
                var at = lane * LaneBytes + 16 + step * 48;
                BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan(at), previous);
                for (var i = 0; i < 8; i++)
                    BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan(at + 4 + i * 4), nodes[i]);
            }
        }

        if (!RequireDevice()) return null;
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, input, new byte[PushData.ByteSize],
            shader.ArgumentLayout!, Lanes, out var result, out error), error);
        var actual = new (uint, uint)[lanes.Count][];
        for (var lane = 0; lane < lanes.Count; lane++)
        {
            actual[lane] = new (uint, uint)[lanes[lane].Steps.Length];
            for (var step = 0; step < lanes[lane].Steps.Length; step++)
            {
                var at = lane * LaneBytes + 176 + step * 8;
                actual[lane][step] = (BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(at)),
                    BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(at + 4)));
            }
        }
        return actual;
    }

    private void CompileOnDevice(string source)
    {
        if (!RequireDevice()) return;
        Assert.True(MetalNative.CompilesOnDevice(source, out var error), error);
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Numerical execution requires the exclusive Metal device gate.");
            return false;
        }

        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        return true;
    }
}
