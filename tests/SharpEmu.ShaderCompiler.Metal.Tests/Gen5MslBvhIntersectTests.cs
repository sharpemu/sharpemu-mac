// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// IMAGE_BVH_INTERSECT_RAY / IMAGE_BVH64_INTERSECT_RAY and their A16 forms run against small
// BVHs built here in AMD's node formats, mapped through the device-address page table the
// way the v2 host maps guest memory. Each lane tests one ray against one node; every result
// dword is compared with Gen5BvhReference, and the cases whose answer is known by
// construction also check that answer. GTA V's compute shader 0x4EE720FC4678FA19 aborted
// with "ImageBvhIntersectRay: unsupported instruction".
public sealed class Gen5MslBvhIntersectTests(ITestOutputHelper output)
{
    private const ulong GuestBase = 0x4000_0000;
    private const int GuestBytes = 0x8000;
    private const uint FaultWords = 0x1000;
    private const int Lanes = 32;
    private const int LaneBytes = 64;
    private const int OutputOffset = 2048;
    private const uint Invalid = Gen5BvhReference.Invalid;

    // Node indices (64-byte units from the BVH base).
    private const uint Box32 = 0;          // two units
    private const uint Box16 = 2;
    private const uint Triangles = 3;      // a quad: triangle 0 (v0, v1, v2), triangle 1 (v1, v3, v2)
    private const uint SpecialBox32 = 4;   // two units
    private const uint SpecialBox16 = 6;
    private const uint Swizzled = 7;
    private const uint Ties = 8;           // two units
    private const uint Fan = 10;           // five vertices, four triangles around v2
    private const uint Straddling = 255;   // a box32 node across the 16 KB page boundary
    private const uint LastNode = 511;

    private const uint TypeBox16 = 4;
    private const uint TypeBox32 = 5;
    private const uint TypeNull = 6;

    private readonly record struct Ray(ulong Pointer, float Extent, float[] Origin, float[] Direction, float[]? InverseDirection = null)
    {
        public float[] Inverse => InverseDirection ?? [1f / Direction[0], 1f / Direction[1], 1f / Direction[2]];
    }

    private sealed record Variant(bool Bvh64, bool A16, uint[] Descriptor);

    [Fact]
    public void TheInstructionCompilesToTheDevicePreludeOnlyWhereItIsUsed()
    {
        var shader = Compile(new Variant(true, false, Descriptor()));
        Assert.Contains("sharpemu_bvh4_intersect_ray(sharpemu_ranges", shader.Source, StringComparison.Ordinal);
        Assert.Contains("#pragma METAL fp contract(off)", shader.Source, StringComparison.Ordinal);

        var fixture = new Gen5ComputeFixture("no-bvh", [0x7E000280, 0xBF810000], 0, 0);
        Assert.DoesNotContain("sharpemu_bvh_", Gen5ComputeFixtures.CompileRequestOrThrow(fixture).Source, StringComparison.Ordinal);
        if (MetalNative.IsAvailable)
            Assert.True(MetalNative.CompilesOnDevice(shader.Source, out var error), error);
    }

    // A T# held in user-data SGPRs is read whole: all four registers are loaded, and the
    // node reads make the layout carry the device-address ranges.
    [Theory]
    [InlineData(0x66u)]
    [InlineData(0x67u)]
    public void ATSharpInUserDataIsLoadedWholeAndBindsTheAddressRanges(uint opcode)
    {
        var fixture = new Gen5ComputeFixture("bvh-user-data", [0xF0009F01u | (opcode << 18), 2u | (16u << 8) | (1u << 16), 0xBF810000], 0, 0);
        var program = Gen5ComputeFixtures.DecodeOrThrow(fixture);
        Assert.Equal([4u, 5u, 6u, 7u], BindingLayout.CollectUserDataRegisters(program, 0, 16, 0));
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture);
        Assert.NotNull(request.Bindings.Find(DescriptorBindingKind.DeviceAddressPageTable));
        Assert.NotNull(request.Bindings.Find(DescriptorBindingKind.FaultBuffer));
    }

    // Four children at increasing distance along +x, stored out of order; child 3 is
    // stored invalid although its box is in front of the ray.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Box32ChildrenComeBackSortedByEntryTimeWithInvalidOnesLast(bool sort)
    {
        var guest = BuildGuest();
        var rays = new[]
        {
            AlongX(Pointer(Box32, TypeBox32)),
            AlongX(Pointer(Box16, TypeBox16)),
        };
        var results = Run(guest, new Variant(false, false, Descriptor(sort: sort)), rays);
        if (results is null) return;

        uint[] expected = sort ? [0x30u, 0x10u, 0x20u, Invalid] : [0x10u, 0x20u, 0x30u, Invalid];
        Assert.Equal(expected, results[0]);
        Assert.Equal(expected, results[1]);
    }

    // Equal entry times keep the order GPURT's network (0-2, 1-3, 0-1, 2-3, 1-2) leaves
    // them in; Mesa's software network (0-1, 2-3, 0-2, 1-3, 1-2) would give D, B, A, C.
    [Fact]
    public void TiedChildrenFollowTheHardwareSortingNetwork()
    {
        var results = Run(BuildGuest(), new Variant(false, false, Descriptor(sort: true)), [AlongX(Pointer(Ties, TypeBox32))]);
        if (results is null) return;
        Assert.Equal([0x54u, 0x51u, 0x53u, 0x52u], results[0]);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void BoxNodesMatchTheReferenceForMissesEdgesAndSpecialValues(bool bvh64, bool a16)
    {
        var guest = BuildGuest();
        var rays = new List<Ray>();
        foreach (var node in new[] { Pointer(Box32, TypeBox32), Pointer(Box16, TypeBox16), Pointer(SpecialBox32, TypeBox32), Pointer(SpecialBox16, TypeBox16) })
        {
            rays.Add(AlongX(node));
            rays.Add(new Ray(node, 100f, [0.5f, 0.5f, 0.5f], [-1f, 0f, 0f]));           // pointing away: every box behind
            rays.Add(new Ray(node, 2.5f, [0f, 0.5f, 0.5f], [1f, 0f, 0f]));              // extent cuts off the far boxes
            rays.Add(new Ray(node, 100f, [0f, 1f, 0.5f], [1f, 0f, 0f]));                // along a face: 0 * inf planes
            rays.Add(new Ray(node, 100f, [0f, 0.5f, 0.5f], [float.NaN, 0f, 0f]));       // NaN direction
            rays.Add(new Ray(node, 100f, [0f, 0.5f, 0.5f], [1f, float.NaN, 1f]));
            rays.Add(new Ray(node, 100f, [-1f, -1f, -1f], [1f, 1f, 1f]));               // diagonal, edge-on corners
            rays.Add(new Ray(node, float.PositiveInfinity, [0f, 0.5f, 0.5f], [1f, -0f, 0f]));
        }

        var results = Run(guest, new Variant(bvh64, a16, Descriptor(sort: true)), rays);
        if (results is null) return;

        // A NaN box (RADV's empty child) never hits.
        Assert.DoesNotContain(0x41u, results[16]);
        Assert.DoesNotContain(0x61u, results[24]);
    }

    // A box whose exit lies a few ULPs before its entry only hits once box_grow_value
    // widens the exit by that many 2^-24 steps (grow 1 rounds away entirely).
    [Fact]
    public void BoxGrowingWidensTheExitByTheDescriptorsUlps()
    {
        var guest = BuildGuest();
        // Along +x, child 3 of SpecialBox32 is entered at x = 1 and left one ULP earlier.
        var ray = new Ray(Pointer(SpecialBox32, TypeBox32), 100f, [0f, 0.5f, 0.5f], [1f, 0f, 0f]);
        var hits = new List<uint[]>();
        foreach (var grow in new uint[] { 0, 1, 2, 8, 255 })
        {
            var results = Run(guest, new Variant(false, false, Descriptor(sort: false, grow: grow)), [ray]);
            if (results is null) return;
            hits.Add(results[0]);
        }

        Assert.Equal(Invalid, hits[0][3]);
        Assert.Equal(Invalid, hits[1][3]);
        Assert.Equal(0x44u, hits[2][3]);
    }

    [Theory]
    [InlineData(false, false, true)]
    [InlineData(false, false, false)]
    [InlineData(true, false, true)]
    [InlineData(false, true, true)]
    [InlineData(true, true, false)]
    public void TriangleNodesReturnTheirNumeratorsDenominatorAndId(bool bvh64, bool a16, bool barycentrics)
    {
        var guest = BuildGuest();
        var rays = new List<Ray>();
        foreach (var type in new uint[] { 0, 1 })
        {
            var node = Pointer(Triangles, type);
            rays.Add(new Ray(node, 100f, [0.25f, 0.25f, 2f], [0f, 0f, -1f]));         // inside triangle 0
            rays.Add(new Ray(node, 100f, [0.75f, 0.75f, 2f], [0f, 0f, -1f]));         // inside triangle 1
            rays.Add(new Ray(node, 100f, [0.5f, 0.5f, 2f], [0f, 0f, -1f]));           // on the shared edge
            rays.Add(new Ray(node, 100f, [1f, 0f, 2f], [0f, 0f, -1f]));               // on the shared vertex v1
            rays.Add(new Ray(node, 100f, [0.25f, 0.25f, -2f], [0f, 0f, 1f]));         // from below: back face
            rays.Add(new Ray(node, 100f, [0.25f, 0.25f, -2f], [0f, 0f, -1f]));        // triangle behind the origin
            rays.Add(new Ray(node, 100f, [2f, 2f, 2f], [0f, 0f, -1f]));               // miss
            rays.Add(new Ray(node, 100f, [-1f, 0.25f, 1f], [1f, 0f, 0f]));            // parallel to the plane
            rays.Add(new Ray(node, 100f, [-1f, 0.25f, 0f], [1f, 0f, 0f]));            // inside the plane
            rays.Add(new Ray(node, 100f, [0.25f, 0.25f, 2f], [0.125f, -0.25f, -1f])); // oblique
            rays.Add(new Ray(node, 100f, [0.25f, 0.25f, 2f], [float.NaN, 0f, -1f]));
            rays.Add(new Ray(node, 100f, [0.25f, 0.25f, 2f], [float.PositiveInfinity, 0f, -1f]));
        }

        rays.Add(new Ray(Pointer(Swizzled, 0), 100f, [0.25f, 0.5f, 2f], [0f, 0f, -1f]));
        rays.Add(new Ray(Pointer(Swizzled, 1), 100f, [0.75f, 0.75f, 2f], [0f, 0f, -1f]));
        var results = Run(guest, new Variant(bvh64, a16, Descriptor(barycentrics: barycentrics)), rays);
        if (results is null) return;

        // Straight down onto z = 0 from z = 2: t = t_num / t_denom = 2.
        Assert.Equal(2f, F(results[0][0]) / F(results[0][1]));
        Assert.True(F(results[0][1]) > 0f);
        if (barycentrics)
        {
            Assert.Equal(0.25f, F(results[0][2]) / F(results[0][1]));
            Assert.Equal(0.25f, F(results[0][3]) / F(results[0][1]));
        }
        else
        {
            Assert.Equal(0xA5A5_0009u, results[0][2]);
            Assert.Equal(1u, results[0][3]);
        }

        // The shared edge belongs to exactly one of the two triangles.
        Assert.NotEqual(IsHit(results[2], barycentrics), IsHit(results[14], barycentrics));
        // Back faces hit with a negative determinant; a triangle behind the origin misses.
        Assert.True(F(results[4][1]) < 0f);
        Assert.Equal([Bits(float.PositiveInfinity), Bits(1f), barycentrics ? 0u : 0xA5A5_0009u, 0u], results[5]);
        Assert.Equal([Bits(float.PositiveInfinity), Bits(1f), barycentrics ? 0u : 0xA5A5_0009u, 0u], results[6]);
        if (barycentrics)
        {
            // Swizzled: triangle 0 returns (w, u), triangle 1 (selector 3 -> 0, v).
            var det = F(results[24][1]);
            Assert.Equal(0.5f, F(results[24][2]) / det);
            Assert.Equal(0.25f, F(results[24][3]) / det);
            Assert.Equal(0u, results[25][2]);
        }
    }

    // Triangles 2 and 3 complete the five-vertex fan around v2, (v2, v3, v4) and (v2, v4, v0): a fan whose
    // four triangles cover the four quadrants around the centre answers each ray with exactly its own
    // triangle (one title's BVHs: about 40% of the triangles are types 2 and 3, which used to miss).
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FanTrianglesTwoAndThreeShareTheCentreVertex(bool barycentrics)
    {
        var guest = BuildGuest();
        // v0 +x, v1 +y, v2 the centre, v3 -x, v4 -y, all in z = 0.
        WriteTriangles(guest, Fan, [[1f, 0f, 0f], [0f, 1f, 0f], [0f, 0f, 0f], [-1f, 0f, 0f], [0f, -1f, 0f]], 0xA5A5_0009);
        float[][] quadrants = [[0.25f, 0.25f, 2f], [-0.25f, 0.25f, 2f], [-0.25f, -0.25f, 2f], [0.25f, -0.25f, 2f]];
        var rays = new List<Ray>();
        for (var type = 0u; type < 4u; type++)
            foreach (var origin in quadrants)
                rays.Add(new Ray(Pointer(Fan, type), 100f, origin, [0f, 0f, -1f]));
        var results = Run(guest, new Variant(false, false, Descriptor(barycentrics: barycentrics)), rays);
        if (results is null) return;

        for (var type = 0; type < 4; type++)
            for (var quadrant = 0; quadrant < 4; quadrant++)
            {
                var result = results[type * 4 + quadrant];
                Assert.Equal(type == quadrant, IsHit(result, barycentrics));
                if (type == quadrant)
                    Assert.Equal(2f, F(result[0]) / F(result[1]));
            }
    }

    // I and J of an unrotated triangle (selectors 1 and 2) weigh its second and third vertex. The rays hit at points whose
    // weights all differ, so a triangle whose vertices are taken in another order gives another pair.
    [Fact]
    public void EachFanTrianglesBarycentricsWeighItsOwnVertices()
    {
        var guest = BuildGuest();
        // v0 +x, v1 +y, v2 the centre, v3 -x, v4 -y, all in z = 0.
        WriteTriangles(guest, Fan, [[1f, 0f, 0f], [0f, 1f, 0f], [0f, 0f, 0f], [-1f, 0f, 0f], [0f, -1f, 0f]], 0x0909_0909);
        // 0.5 of the x vertex, 0.125 of the y one and 0.375 of the centre.
        Ray At(uint type, float x, float y) => new(Pointer(Fan, type), 100f, [x, y, 2f], [0f, 0f, -1f]);
        var results = Run(guest, new Variant(false, false, Descriptor(barycentrics: true)),
            [At(0, 0.5f, 0.125f), At(1, -0.5f, 0.125f), At(2, -0.5f, -0.125f), At(3, 0.5f, -0.125f)]);
        if (results is null) return;

        (float I, float J)[] expected =
        [
            (0.125f, 0.375f),   // (v0, v1, v2)
            (0.5f, 0.375f),     // (v1, v3, v2)
            (0.5f, 0.125f),     // (v2, v3, v4)
            (0.125f, 0.5f),     // (v2, v4, v0)
        ];
        for (var type = 0; type < 4; type++)
        {
            var determinant = F(results[type][1]);
            Assert.Equal(expected[type], (F(results[type][2]) / determinant, F(results[type][3]) / determinant));
        }
    }

    // User nodes (type 7), a node past the T#'s size and a float32 box whose second unit is past it
    // all return four 0xFFFFFFFF.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OtherNodeTypesAndOutOfBoundsNodesReturnAllOnes(bool bvh64)
    {
        var guest = BuildGuest();
        var rays = new[]
        {
            AlongX(Pointer(LastNode + 1, TypeNull)),
            AlongX(Pointer(Triangles, 7)),
            AlongX(Pointer(LastNode + 1, TypeBox16)),
            AlongX(Pointer(LastNode, TypeBox32)),
            AlongX(Pointer(LastNode, TypeBox16)),
            AlongX(Pointer(Straddling, TypeBox32)),
        };
        var results = Run(guest, new Variant(bvh64, false, Descriptor(sort: true)), rays);
        if (results is null) return;

        for (var lane = 0; lane < 4; lane++)
            Assert.Equal([Invalid, Invalid, Invalid, Invalid], results[lane]);
        Assert.Equal([0x30u, 0x10u, 0x20u, Invalid], results[4]);
        Assert.Equal([0x30u, 0x10u, 0x20u, Invalid], results[5]);
    }

    // RADV's layout: a zero base and the whole size, with 64-bit pointers that carry the
    // node's absolute address. A node on an unmapped page reads zeros and records the page.
    [Fact]
    public void AZeroBaseTakesAbsolutePointersAndAnUnmappedNodeFaults()
    {
        var guest = BuildGuest();
        ulong Absolute(uint index, uint type) => ((GuestBase + index * 64ul) >> 3) | type;
        var unmapped = GuestBase + 0x10_0000;
        var rays = new[]
        {
            AlongX(Absolute(Box32, TypeBox32)),
            new Ray(Absolute(Triangles, 0), 100f, [0.25f, 0.25f, 2f], [0f, 0f, -1f]),
            AlongX((unmapped >> 3) | TypeBox16),
        };
        var results = Run(guest, new Variant(true, false, [0u, 1u << 31, 0xFFFF_FFFFu, 0x3FFu | (1u << 24) | (8u << 28)]), rays, out var faults);
        if (results is null) return;

        Assert.Equal([0x30u, 0x10u, 0x20u, Invalid], results[0]);
        Assert.Equal(2f, F(results[1][0]) / F(results[1][1]));
        var page = (uint)(unmapped >> DeviceAddressPaging.PageBits);
        Assert.NotEqual(0u, faults[page >> 5] & (1u << (int)(page & 31)));
        var mappedPage = (uint)(GuestBase >> DeviceAddressPaging.PageBits);
        Assert.Equal(0u, faults[mappedPage >> 5] & (1u << (int)(mappedPage & 31)));
    }

    // A node is loaded only when each of its 64-byte units is mapped (upstream 7cf0ac568): a float32 box whose second
    // unit is on the unmapped page after the guest, and a box16 and a triangle on an unmapped page, return what the
    // hardware returns for no node (four invalid ids; a triangle's +inf / 1 and an invalid id), not a node of zeros.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ANodeWithAUnitOnAnUnmappedPageIsNotLoaded(bool bvh64)
    {
        var guest = BuildGuest();
        var node = guest.AsSpan((int)LastNode * 64, 64);
        node.Clear();
        uint[] children = [0x10, 0x20, 0x30, 0x40];
        float[][] firstUnitBoxes = [[0f, 0f, 0f, 1f, 1f, 1f], [0f, 0f, 0f, 2f, 1f, 1f]];
        for (var child = 0; child < 4; child++)
            BinaryPrimitives.WriteUInt32LittleEndian(node[(child * 4)..], children[child]);
        for (var child = 0; child < 2; child++)
        for (var component = 0; component < 6; component++)
            BinaryPrimitives.WriteSingleLittleEndian(node[(16 + (child * 6 + component) * 4)..], firstUnitBoxes[child][component]);

        var descriptor = Descriptor();
        descriptor[2] = 2000;
        const uint Unmapped = 1000;
        var rays = new[]
        {
            AlongX(Pointer(LastNode, TypeBox32)),
            AlongX(Pointer(Unmapped, TypeBox16)),
            AlongX(Pointer(Unmapped, TypeBox32)),
            new Ray(Pointer(Unmapped, 0), 100f, [0.25f, 0.25f, 2f], [0f, 0f, -1f]),
            AlongX(Pointer(Box32, TypeBox32)),
        };
        var results = Run(guest, new Variant(bvh64, false, descriptor), rays, out var faults);
        if (results is null) return;

        for (var lane = 0; lane < 3; lane++)
            Assert.Equal([Invalid, Invalid, Invalid, Invalid], results[lane]);
        // An unmapped triangle node misses with zeros after t = +inf over 1, as upstream 3b5896ee4
        // stores them (dword 2 was 0xFFFFFFFF before); a barycentric miss gives the same zeros.
        Assert.Equal([0x7F80_0000u, 0x3F80_0000u, 0u, 0u], results[3]);
        Assert.Equal([0x30u, 0x10u, 0x20u, Invalid], results[4]);
        var page = (uint)((GuestBase + GuestBytes) >> DeviceAddressPaging.PageBits);
        Assert.NotEqual(0u, faults[page >> 5] & (1u << (int)(page & 31)));
    }

    // Random boxes and triangles around the origin against random rays, some axis-aligned
    // (zero direction components, infinite inverse), in every variant.
    [Theory]
    [InlineData(false, false, 1)]
    [InlineData(true, false, 2)]
    [InlineData(false, true, 3)]
    [InlineData(true, true, 4)]
    public void RandomRaysAndNodesMatchTheReference(bool bvh64, bool a16, int seed)
    {
        var random = new Random(seed);
        var guest = BuildGuest();
        const uint first = 16;
        const uint count = 96;
        var pointers = new List<ulong>();
        for (var index = first; index < first + count; index += 2)
        {
            switch (random.Next(3))
            {
                case 0:
                    WriteBox32(guest, index, [index * 8 + 1, index * 8 + 2, index * 8 + 3, index * 8 + 4],
                        Enumerable.Range(0, 4).Select(_ => RandomBox(random)).ToArray());
                    pointers.Add(Pointer(index, TypeBox32));
                    break;
                case 1:
                    WriteBox16(guest, index, [index * 8 + 1, index * 8 + 2, index * 8 + 3, index * 8 + 4],
                        Enumerable.Range(0, 4).Select(_ => RandomBox(random)).ToArray());
                    pointers.Add(Pointer(index, TypeBox16));
                    break;
                default:
                    WriteTriangles(guest, index, Enumerable.Range(0, 5).Select(_ => RandomPoint(random, 4f)).ToArray(), (uint)random.Next());
                    pointers.Add(Pointer(index, (uint)random.Next(4)));
                    break;
            }
        }

        for (var round = 0; round < 6; round++)
        {
            var rays = new List<Ray>();
            for (var lane = 0; lane < Lanes; lane++)
            {
                var direction = RandomPoint(random, 1f);
                for (var axis = 0; axis < 3; axis++)
                    if (random.Next(6) == 0) direction[axis] = random.Next(2) == 0 ? 0f : -0f;
                rays.Add(new Ray(pointers[random.Next(pointers.Count)], random.Next(4) == 0 ? 3f : 100f, RandomPoint(random, 8f), direction));
            }

            var descriptor = Descriptor(sort: random.Next(2) == 0, grow: (uint)random.Next(4) * 3, barycentrics: random.Next(2) == 0);
            if (Run(guest, new Variant(bvh64, a16, descriptor), rays) is null) return;
        }
    }

    // ---- type 6, the base PS5's null node ----

    // The PSR library's qbvh::NODE_NULL: its traversal pushes ENCODED_DEV_NULL (node 3, inside
    // the BVH header, type 6) for a culled instance and as the third child of a two-child
    // node, and drops it on the all-ones return. Whatever bytes a type-6 pointer names, a box
    // node's or the header's, are not read as children.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheNullNodeReturnsAllOnesWhateverItPointsAt(bool bvh64)
    {
        const uint encodedDevNull = (3u << 3) | TypeNull;
        Assert.Equal(encodedDevNull, (uint)Pointer(Triangles, TypeNull));
        var rays = new[]
        {
            AlongX(encodedDevNull),
            AlongX(Pointer(Box32, TypeNull)),
            AlongX(Pointer(Box16, TypeNull)),
            AlongX(Pointer(Ties, TypeNull)),
            new Ray(Pointer(Box32, TypeNull), 100f, [0.5f, 0.5f, 2f], [0f, 0f, -1f]),
        };
        var results = Run(BuildGuest(), new Variant(bvh64, false, Descriptor(sort: true)), rays);
        if (results is null) return;

        foreach (var result in results)
            Assert.Equal([Invalid, Invalid, Invalid, Invalid], result);
    }

    // ---- guest BVH ----

    // ---- upstream 3b5896ee4 twins: BVH4 slab planes round toward zero ----

    // The plane distance (bound - origin) * inverse with each operation rounded toward zero, on the
    // device's integer sequence, against exact arithmetic (Gen5BvhReference.PlaneTowardZero): words of
    // every class, the limits of the exponent range, differences that nearly cancel or end near half
    // a unit, products near a rounding tie and at the edge of overflow (upstream's
    // NativePlaneDistanceMatchesTheExactOneWhereItIsInRange and
    // BoxPlaneDistancesMatchTruncationAcrossFiniteBinary32Inputs operand sets).
    [Fact]
    public void BoxPlaneDistancesRoundTowardZeroOnTheDevice()
    {
        var random = new Random(1030);
        var cases = new List<(float Bound, float Origin, float Inverse)>();
        static float Word(uint word) => BitConverter.UInt32BitsToSingle(word);
        float Any() => Word((uint)random.NextInt64(1L << 32));
        float Exponent(int exponent) => Word(((uint)random.Next(2) << 31) | ((uint)exponent << 23) | (uint)random.Next(0x800000));
        float Near(float value, int units) => Word((uint)((int)Bits(value) + units));
        float Largest(int exponent) => Word(((uint)random.Next(2) << 31) | ((uint)exponent << 23) | (0x7fffffu - (uint)random.Next(4)));
        cases.AddRange([(float.Epsilon, 0, 1), (float.MaxValue, -float.MaxValue, 0.5f), (MathF.BitIncrement(1), 1, float.Epsilon),
            (0, -0f, float.MaxValue), (-0f, 0f, 1f), (-0f, -0f, 1f), (1f, 1f, -1f)]);
        for (var i = 0; i < 4000; i++)
            cases.Add((Any(), Any(), Any()));
        int[] limits = [0, 1, 2, 23, 24, 25, 26, 102, 126, 127, 128, 152, 251, 252, 253, 254, 255];
        foreach (var bound in limits)
            foreach (var origin in limits)
                for (var i = 0; i < 2; i++)
                    cases.Add((Exponent(bound), Exponent(origin), Exponent(random.Next(0, 256))));
        float[] specials = [0f, -0f, float.Epsilon, -float.Epsilon, float.MaxValue, -float.MaxValue, float.PositiveInfinity,
            float.NegativeInfinity, float.NaN, 1f, -1f, MathF.ScaleB(1f, -102), MathF.ScaleB(1f, 126), MathF.ScaleB(1f, -126)];
        foreach (var bound in specials)
            foreach (var origin in specials)
                foreach (var inverse in specials)
                    cases.Add((bound, origin, inverse));
        for (var i = 0; i < 1500; i++)
        {
            var bound = Exponent(random.Next(25, 253));
            cases.Add((bound, Near(bound, random.Next(-3, 4)), Exponent(random.Next(1, 255))));
            var half = MathF.CopySign(MathF.ScaleB(1f, MathF.ILogB(bound) - 24), random.Next(2) == 0 ? bound : -bound);
            cases.Add((bound, Near(half, random.Next(-2, 3)), Exponent(random.Next(1, 255))));
            var exponent = random.Next(25, 200);
            cases.Add((Exponent(exponent), 0f, Exponent(Math.Clamp(174 - exponent + random.Next(-3, 4), 1, 254))));
            float[] factors = [1.5f, 1.25f, 0.75f, 3f, 1f - MathF.ScaleB(1f, -24), 1f + MathF.ScaleB(1f, -23)];
            cases.Add((bound, 0f, MathF.ScaleB(factors[random.Next(factors.Length)] * (random.Next(2) == 0 ? 1 : -1), random.Next(-60, 61))));
            var large = random.Next(236, 253);
            cases.Add((Largest(large), 0f, Largest(random.Next(100, 150))));
            cases.Add((Largest(large), 0f, Largest(Math.Clamp(380 - large + random.Next(-3, 3), 1, 254))));
            // Subnormal operands and results, which a flushing device would zero.
            cases.Add((Word((uint)random.Next(0x800000)), Word((uint)random.Next(0x800000) | 0x80000000u), Exponent(random.Next(0, 140))));
        }

        // Scene-sized operands, which the float unit's planes take, with near-cancelling differences among them.
        for (var i = 0; i < 40000; i++)
        {
            var bound = Exponent(random.Next(100, 145));
            cases.Add((bound, (i & 3) == 0 ? Near(bound, random.Next(-9, 10)) : Exponent(random.Next(100, 145)), Exponent(random.Next(115, 150))));
            cases.Add((Exponent(random.Next(20, 235)), Exponent(random.Next(20, 235)), Exponent(random.Next(20, 235))));
        }

        var input = new byte[cases.Count * 16];
        for (var i = 0; i < cases.Count; i++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan(i * 16), Bits(cases[i].Bound));
            BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan(i * 16 + 4), Bits(cases[i].Origin));
            BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan(i * 16 + 8), Bits(cases[i].Inverse));
        }
        if (!RequireDevice()) return;
        var source = Gen5MslTranslator.DeviceAddressPrelude() + MslTemplates.Render("bvh_prelude") + $$"""

            kernel void box_planes(device uint* data [[buffer(0)]], uint lane [[thread_position_in_threadgroup]])
            {
                for (uint i = lane; i < {{cases.Count}}u; i += 256u)
                {
                    data[i * 4u + 3u] = sharpemu_bvh_box_plane(data[i * 4u], data[i * 4u + 1u], data[i * 4u + 2u]);
                }
            }

            // The float unit's plane where the float path takes such a ray, else the integer one. The box test reads the value
            // of a plane before the ray, only the sign of one behind it, and no zero's sign: there the integer plane is
            // returned where the float one says the same.
            kernel void float_planes(device uint* data [[buffer(0)]], uint lane [[thread_position_in_threadgroup]])
            {
            #pragma METAL fp math_mode(safe)
                for (uint i = lane; i < {{cases.Count}}u; i += 256u)
                {
                    uint3 bits = uint3(data[i * 4u], data[i * 4u + 1u], data[i * 4u + 2u]);
                    bool taken = sharpemu_bvh_float_ray(bits.yyy, bits.zzz);
                    float inverse = as_type<float>(bits.z);
                    float side = inverse > 0.0f ? 1.0f : -1.0f;
                    uint plane = as_type<uint4>(sharpemu_bvh_float_plane(sharpemu_bvh_bound(uint4(bits.x)), as_type<float>(bits.y) * side, side, fabs(inverse))).z;
                    uint exact = sharpemu_bvh_box_plane(bits.x, bits.y, bits.z);
                    bool behind = as_type<float>(plane) < 0.0f && as_type<float>(exact) < 0.0f;
                    bool zero = (plane << 1u) == 0u && (exact << 1u) == 0u;
                    data[i * 4u] = taken ? 1u : 0u;
                    data[i * 4u + 3u] = taken && !behind && !zero ? plane : exact;
                }
            }
            """;
        Assert.True(MetalNative.TryCompileLibrary("#include <metal_stdlib>\nusing namespace metal;\n" + source, out var library, out var error), error);
        foreach (var kernel in new[] { "box_planes", "float_planes" })
        {
            Assert.True(MetalNative.TryExecuteOnBuffer(library, kernel, input, 256, out var result, out error), error);
            var failures = 0;
            var taken = 0;
            for (var i = 0; i < cases.Count; i++)
            {
                taken += BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(i * 16)) == 1 ? 1 : 0;
                var actual = BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(i * 16 + 12));
                var expected = Gen5BvhReference.PlaneTowardZero(cases[i].Bound, cases[i].Origin, cases[i].Inverse);
                if (actual == Bits(expected) || (float.IsNaN(F(actual)) && float.IsNaN(expected))) continue;
                if (failures++ < 8)
                    output.WriteLine($"{kernel}: bound=0x{Bits(cases[i].Bound):X8} origin=0x{Bits(cases[i].Origin):X8} inverse=0x{Bits(cases[i].Inverse):X8}: gpu 0x{actual:X8}, exact 0x{Bits(expected):X8}");
            }
            output.WriteLine($"{kernel}: {cases.Count} cases, {taken} on the float path");
            Assert.Equal(0, failures);
            Assert.True(kernel == "box_planes" || taken > 1000, $"{taken} cases took the float path");
        }
    }

    // The float unit's box test against the integer planes', over whole nodes: the hit children and their order. The
    // nodes are what makes entries tie or nearly tie (children on a grid that share faces, flat boxes, boxes a unit in the
    // last place apart), absent children with infinite bounds, the bounds a 64-byte two-child node's test reads from the
    // next node (its pointers, subnormal as floats), inverted boxes, arbitrary bits, and rays aimed so that a plane of every axis
    // and the extent lie a few units around one distance, inside and just outside the room the rounded planes leave. Some rays
    // have a zero, infinite, subnormal or barely taken component.
    [Fact]
    public void FloatBoxNodesReturnWhatTheIntegerPlanesDo()
    {
        if (!RequireDevice()) return;
        const int Nodes = 1 << 16;
        const int Words = 36;
        var random = new Random(48);
        var input = new byte[Nodes * Words * 4];
        void Put(int node, int word, uint value) => BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan((node * Words + word) * 4), value);
        for (var node = 0; node < Nodes; node++)
        {
            var kind = node % 7;
            var grid = new[] { 16f, 4f, 1f }[random.Next(3)];
            float Coordinate() => kind < 3 ? MathF.Round(random.NextSingle() * 8 * grid - 4 * grid) / grid : (random.NextSingle() - 0.5f) * 8;
            var first = new uint[6];
            for (var child = 0; child < 4; child++)
            {
                Put(node, child, random.Next(6) == 0 ? Invalid : (uint)(child * 8 + 5));
                for (var axis = 0; axis < 3; axis++)
                {
                    float a = Coordinate(), b = Coordinate();
                    if (random.Next(5) == 0) b = a;
                    var (low, high) = random.Next(40) == 0 ? (Bits(MathF.Max(a, b)), Bits(MathF.Min(a, b))) : (Bits(MathF.Min(a, b)), Bits(MathF.Max(a, b)));
                    if (kind == 2 && child > 1) (low, high) = ((uint)random.Next(0x9000), random.Next(2) == 0 ? 0x1Eu : high);
                    if (kind == 3 && random.Next(6) == 0) (low, high) = (0x7F800000u, 0xFF800000u);
                    if (kind == 4 && child > 0) (low, high) = (first[axis] + (uint)random.Next(3), first[3 + axis] + (uint)random.Next(3));
                    if (kind == 5 && random.Next(3) == 0) (low, high) = ((uint)random.NextInt64(1L << 32), (uint)random.NextInt64(1L << 32));
                    if (child == 0) (first[axis], first[3 + axis]) = (low, high);
                    Put(node, 4 + child * 6 + axis, low);
                    Put(node, 7 + child * 6 + axis, high);
                }
            }

            var direction = RandomPoint(random, 1f);
            if (random.Next(10) == 0) direction[random.Next(3)] = 0f;
            if (random.Next(10) == 0) direction[1] = direction[0];
            for (var axis = 0; axis < 3; axis++)
            {
                Put(node, 28 + axis, Bits(random.Next(12) == 0 ? Coordinate() : (random.NextSingle() - 0.5f) * 10));
                Put(node, 32 + axis, Bits(1f / direction[axis]));
            }

            Put(node, 31, Bits(new[] { 1e4f, 3f, float.PositiveInfinity, 0f }[random.Next(4)]));
            if (kind == 6)
            {
                // The planes as halves too: the bounds are rounded to one before the inverse is chosen.
                float Word(int word) => (float)(Half)BitConverter.UInt32BitsToSingle(BinaryPrimitives.ReadUInt32LittleEndian(input.AsSpan((node * Words + word) * 4)));
                uint Near(float value, int units) => (uint)((int)Bits(value) + random.Next(-units, units + 1));
                for (var word = 4; word < 28; word++) Put(node, word, Bits(Word(word)));
                var distance = random.NextSingle() * 8 + 0.01f;
                for (var axis = 0; axis < 3; axis++)
                {
                    var from = random.NextSingle() * 10 - 5;
                    Put(node, 28 + axis, Bits(from));
                    Put(node, 32 + axis, Near(distance / (Word(4 + random.Next(4) * 6 + random.Next(2) * 3 + axis) - from), 12));
                }

                if (random.Next(3) == 0) Put(node, 31, Near(distance, 12));
            }

            if (random.Next(16) == 0)
            {
                uint[] edges = [0u, 1u << 31, 1u, 0x807FFFFFu, 0x00800000u, 0x337FFFFFu, 0x33800000u, 0x717FFFFFu, 0x71800000u, 0x7F7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00000u];
                Put(node, 32 + random.Next(3), edges[random.Next(edges.Length)]);
            }

            Put(node, 35, (uint)random.Next(16) | (random.Next(4) == 0 ? 0u : 1u << 31));
        }

        // Bit 0 of word 35 becomes 0 where both agree, for float and for half bounds, else 1; bit 1 says that the float path took
        // the ray, bit 2 that it hit a child of the half node, bit 3 that the rounded planes settled the float node.
        var source = Gen5MslTranslator.DeviceAddressPrelude() + MslTemplates.Render("bvh_prelude") + $$"""

            kernel void box_nodes(device uint* data [[buffer(0)]], uint lane [[thread_position_in_threadgroup]])
            {
                for (uint i = lane; i < {{Nodes}}u; i += 256u)
                {
                    device uint* node = data + i * {{Words}}u;
                    uint4 row[7];
                    for (uint index = 0u; index < 7u; index++)
                    {
                        row[index] = uint4(node[index * 4u], node[index * 4u + 1u], node[index * 4u + 2u], node[index * 4u + 3u]);
                    }
                    uint3 origin = uint3(node[28], node[29], node[30]);
                    uint3 inverse = uint3(node[32], node[33], node[34]);
                    uint grow = node[35] & 0xFFu;
                    bool sort = (node[35] >> 31) != 0u;
                    uint4 actual = sharpemu_bvh_box(row[0], row[1], row[2], row[3], row[4], row[5], row[6], grow, sort,
                        as_type<float>(node[31]), as_type<float3>(origin), as_type<float3>(inverse));
                    uint4 expected = sharpemu_bvh_box_exact(row[0], row[1], row[2], row[3], row[4], row[5], row[6], grow, sort,
                        node[31], origin, inverse);
                    // The same bounds as halves: packed low half first, widened for the integer planes.
                    uint4 half_row[3];
                    uint4 wide[6];
                    for (uint index = 0u; index < 3u; index++)
                    {
                        half4 first = half4(as_type<float4>(row[1u + index * 2u]));
                        half4 second = half4(as_type<float4>(row[2u + index * 2u]));
                        half_row[index] = uint4(as_type<uint2>(first), as_type<uint2>(second));
                        wide[index * 2u] = as_type<uint4>(float4(first));
                        wide[index * 2u + 1u] = as_type<uint4>(float4(second));
                    }
                    uint4 actual_half = sharpemu_bvh_half_box(row[0], half_row[0], half_row[1], half_row[2], grow, sort,
                        as_type<float>(node[31]), as_type<float3>(origin), as_type<float3>(inverse));
                    uint4 expected_half = sharpemu_bvh_box_exact(row[0], wide[0], wide[1], wide[2], wide[3], wide[4], wide[5], grow, sort,
                        node[31], origin, inverse);
                    bool settled = false;
                    sharpemu_bvh_rounded_box(row[0], as_type<float4>(row[1]), as_type<float4>(row[2]), as_type<float4>(row[3]), as_type<float4>(row[4]),
                        as_type<float4>(row[5]), as_type<float4>(row[6]), grow, sort, as_type<float>(node[31]), as_type<float3>(origin), as_type<float3>(inverse), settled);
                    node[35] = (all(actual == expected) && all(actual_half == expected_half) ? 0u : 1u) |
                        (sharpemu_bvh_float_ray(origin, inverse) ? 2u : 0u) |
                        (any(expected_half != uint4(0xFFFFFFFFu)) ? 4u : 0u) | (settled ? 8u : 0u);
                }
            }
            """;
        Assert.True(MetalNative.TryCompileLibrary("#include <metal_stdlib>\nusing namespace metal;\n" + source, out var library, out var error), error);
        Assert.True(MetalNative.TryExecuteOnBuffer(library, "box_nodes", input, 256, out var result, out error), error);
        var answers = Enumerable.Range(0, Nodes).Select(node => BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan((node * Words + 35) * 4))).ToArray();
        output.WriteLine($"{answers.Count(answer => (answer & 2) != 0)} of {Nodes} nodes on the float path, {answers.Count(answer => (answer & 6) == 6)} of them hit as half nodes");
        Assert.DoesNotContain(answers, answer => (answer & 1) != 0);
        Assert.True(answers.Count(answer => (answer & 2) != 0) > Nodes / 2);
        Assert.True(answers.Count(answer => (answer & 6) == 6) > Nodes / 20);
        output.WriteLine($"{answers.Count(answer => (answer & 10) == 10)} nodes settled by the rounded planes, {answers.Count(answer => (answer & 10) == 2)} not");
        Assert.True(answers.Count(answer => (answer & 10) == 10) > Nodes / 4);
        Assert.True(answers.Count(answer => (answer & 10) == 2) > Nodes / 50);
    }

    [Fact]
    public void TheSwitchKeepsBoxNodesOnTheIntegerPlanes()
    {
        const string Define = "#define SHARPEMU_BVH_INTEGER_BOXES";
        var options = Gen5MslCodegenOptions.FromEnvironment;
        Assert.DoesNotContain(Define, Gen5MslTranslator.RenderModulePreludes(Gen5MslPreludes.Bvh, options with { FloatBvhBoxes = true }), StringComparison.Ordinal);
        Assert.Contains(Define, Gen5MslTranslator.RenderModulePreludes(Gen5MslPreludes.Bvh, options with { FloatBvhBoxes = false }), StringComparison.Ordinal);
    }

    // Upstream PointSlabRoundingControlsEntryToAnUnterminatedLeaf, the node half: a point box at
    // x = -2^-26 from x = -1 is 1 - 2^-24 away toward zero (1 to nearest), before the other planes
    // at 1, so the ray misses it; on the ray (x = 0) every plane is 1 and it hits.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PointSlabRoundingControlsEntry(bool bvh64)
    {
        var guest = new byte[GuestBytes];
        float[] point = [-1f / (1 << 26), 0, 0, -1f / (1 << 26), 0, 0];
        WriteBox32(guest, 0, [128, Invalid, Invalid, Invalid], [point, point, point, point]);
        float[] onRay = [0, 0, 0, 0, 0, 0];
        WriteBox32(guest, 2, [128, Invalid, Invalid, Invalid], [onRay, onRay, onRay, onRay]);
        var results = Run(guest, new Variant(bvh64, false, Descriptor()),
            [new Ray(Pointer(0, TypeBox32), 2f, [-1, -1, -1], [1, 1, 1]), new Ray(Pointer(2, TypeBox32), 2f, [-1, -1, -1], [1, 1, 1])]);
        if (results is null) return;
        Assert.Equal([Invalid, Invalid, Invalid, Invalid], results[0]);
        Assert.Equal([128u, Invalid, Invalid, Invalid], results[1]);
    }

    // Upstream RoundedProductAndInvertedSlabsUseTheirPlaneDistances: the supplied reciprocal of
    // x = 1 + 2^-23 is 1 - 2^-23 and the exact product 1 - 2^-46, which truncates below the planes
    // at 1; an inverted slab takes its planes as they are.
    [Fact]
    public void RoundedProductAndInvertedSlabsUseTheirPlaneDistances()
    {
        var guest = new byte[GuestBytes];
        var x = MathF.BitIncrement(1f);
        float[] point = [x, 1, 1, x, 1, 1];
        WriteBox32(guest, 0, [8, Invalid, Invalid, Invalid], [point, point, point, point]);
        float[] inverted = [1, -1, -1, 0, 1, 1];
        WriteBox32(guest, 2, [8, Invalid, Invalid, Invalid], [inverted, inverted, inverted, inverted]);
        var results = Run(guest, new Variant(true, false, Descriptor()),
        [
            new Ray(Pointer(0, TypeBox32), 100f, [0, 0, 0], [x, 1, 1]),
            new Ray(Pointer(2, TypeBox32), 1e8f, [-(1 << 25), 0, 0], [1, 0, 0]),
            new Ray(Pointer(2, TypeBox32), 100f, [-2, 0, 0], [1, 0, 0]),
        ]);
        if (results is null) return;
        Assert.Equal(Invalid, results[0][0]);
        Assert.Equal(8u, results[1][0]);
        Assert.Equal(Invalid, results[2][0]);
    }

    // Upstream ParallelRayTestsTheNearAndFarBoxFaces: a ray parallel to a face, on it (0 * inf is a
    // NaN plane that gives way) or beside it.
    [Theory]
    [InlineData(-1f, 0u, true)]
    [InlineData(1f, 0u, true)]
    [InlineData(1.5f, 0u, false)]
    [InlineData(1f, 0x80000000u, true)]
    public void ParallelRayTestsTheNearAndFarBoxFaces(float originY, uint directionBits, bool hit)
    {
        var guest = new byte[GuestBytes];
        float[] unit = [-1, -1, -1, 1, 1, 1];
        WriteBox32(guest, 0, [8, Invalid, Invalid, Invalid], [unit, unit, unit, unit]);
        var results = Run(guest, new Variant(true, false, Descriptor()),
            [new Ray(Pointer(0, TypeBox32), 100f, [-5, originY, 0], [1, F(directionBits), 0])]);
        if (results is null) return;
        Assert.Equal([hit ? 8u : Invalid, Invalid, Invalid, Invalid], results[0]);
    }

    // Upstream BoxAtRayOriginSkipsNanPlanesButRequiresOneNumberOnEachSide.
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void BoxAtRayOriginSkipsNanPlanesButRequiresOneNumberOnEachSide(bool half, bool bvh64)
    {
        var guest = new byte[GuestBytes];
        var n = float.NaN;
        float[][] bounds = [[0, 0, 0, 0, 0, 0], [n, 0, 0, 0, 0, 0], [n, n, n, 1, 1, 1], [-1, -1, -1, n, n, n]];
        if (half) WriteBox16(guest, 0, [8, 16, 24, 32], bounds);
        else WriteBox32(guest, 0, [8, 16, 24, 32], bounds);
        var type = half ? TypeBox16 : TypeBox32;
        var results = Run(guest, new Variant(bvh64, false, Descriptor(sort: false)),
            [new Ray(Pointer(0, type), 100f, [0, 0, 0], [1, 1, 1]), new Ray(Pointer(0, type), 100f, [0, 0, 0], [0, 0, 0])]);
        if (results is null) return;
        Assert.Equal([8u, 16u, Invalid, Invalid], results[0]);
        // A zero direction on every axis makes both sides of the point all NaN.
        Assert.Equal(Invalid, results[1][0]);
    }

    // Upstream AbsentBoxChildSortsAfterPresentHits.
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void AbsentBoxChildSortsAfterPresentHits(bool half, bool bvh64)
    {
        var guest = new byte[GuestBytes];
        float[][] boxes = [[1, -1, -1, 2, 1, 1], [7, -1, -1, 8, 1, 1], [3, -1, -1, 4, 1, 1], [5, 3, -1, 6, 4, 1]];
        if (half) WriteBox16(guest, 0, [Invalid, 0x28, 0x18, 0x38], boxes);
        else WriteBox32(guest, 0, [Invalid, 0x28, 0x18, 0x38], boxes);
        var results = Run(guest, new Variant(bvh64, false, Descriptor()),
            [new Ray(Pointer(0, half ? TypeBox16 : TypeBox32), 100f, [0, 0, 0], [1, 0, 0])]);
        if (results is null) return;
        Assert.Equal([0x18u, 0x28u, Invalid, Invalid], results[0]);
    }

    // Upstream SubnormalPlanesDecideTheChildByTheirValues: a child decides by its planes' IEEE values
    // even where a device flushes subnormal float operands: an entry of 2^-148 after an exit of
    // 2^-149 misses, and an exit of 2^-148 after an entry of 2^-149 hits.
    [Fact]
    public void SubnormalPlanesDecideTheChildByTheirValues()
    {
        var guest = new byte[GuestBytes];
        var e = float.Epsilon;
        WriteBox32(guest, 0, [8, Invalid, Invalid, Invalid], [[2 * e, 0, 0, 1, e, 1], [2 * e, 0, 0, 1, e, 1], [2 * e, 0, 0, 1, e, 1], [2 * e, 0, 0, 1, e, 1]]);
        WriteBox32(guest, 2, [8, Invalid, Invalid, Invalid], [[e, 0, 0, 1, 2 * e, 1], [e, 0, 0, 1, 2 * e, 1], [e, 0, 0, 1, 2 * e, 1], [e, 0, 0, 1, 2 * e, 1]]);
        var results = Run(guest, new Variant(true, false, Descriptor(sort: false)),
        [
            new Ray(Pointer(0, TypeBox32), 2f, [0, 0, 0], [1, 1, 1]),
            new Ray(Pointer(2, TypeBox32), 2f, [0, 0, 0], [1, 1, 1]),
        ]);
        if (results is null) return;
        Assert.Equal(Invalid, results[0][0]);
        Assert.Equal(8u, results[1][0]);
    }

    // Upstream BoxPlaneDistancesMatchTruncationAcrossFiniteBinary32Inputs, through nodes: a point box
    // whose x plane is the truncated distance hits when the other planes sit at that distance and
    // misses when they are one representable step farther.
    [Fact]
    public void BoxPlaneDistancesMatchTruncationAcrossFiniteBinary32Inputs()
    {
        var random = new Random(650);
        float Magnitude() => BitConverter.UInt32BitsToSingle((uint)random.Next(0x7f800000));
        var checks = new List<(float Bound, float Origin, float Reciprocal)>
        {
            (float.Epsilon, 0, 1), (float.MaxValue, -float.MaxValue, 0.5f), (MathF.BitIncrement(1), 1, float.Epsilon), (0, -0f, float.MaxValue),
        };
        for (var i = 0; i < 12; i++)
            checks.Add((i % 2 == 0 ? -Magnitude() : Magnitude(), Magnitude(), Magnitude()));
        var guest = new byte[GuestBytes];
        var rays = new List<Ray>();
        for (var i = 0; i < checks.Count; i++)
        {
            var (bound, origin, reciprocal) = checks[i];
            var distance = Gen5BvhReference.DifferenceTowardZero(bound, origin);
            var inverse = bound < origin ? -reciprocal : reciprocal;
            var expected = Gen5BvhReference.ProductTowardZero(distance, inverse);
            var next = MathF.BitIncrement(expected);
            WriteBox32(guest, (uint)(i * 4), [8, Invalid, Invalid, Invalid],
                [[bound, expected, expected, bound, expected, expected], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]);
            WriteBox32(guest, (uint)(i * 4 + 2), [8, Invalid, Invalid, Invalid],
                [[bound, next, expected, bound, next, expected], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]);
            float[] origins = [origin, 0, 0];
            float[] inverses = [inverse, 1, 1];
            rays.Add(new Ray(Pointer((uint)(i * 4), TypeBox32), float.PositiveInfinity, origins, [1, 1, 1], inverses));
            rays.Add(new Ray(Pointer((uint)(i * 4 + 2), TypeBox32), float.PositiveInfinity, origins, [1, 1, 1], inverses));
        }
        var results = Run(guest, new Variant(true, false, Descriptor(sort: false)), rays);
        if (results is null) return;
        for (var i = 0; i < checks.Count; i++)
        {
            Assert.True(results[i * 2][0] == 8u, $"check {i}: the truncated plane misses");
            Assert.True(results[i * 2 + 1][0] == Invalid, $"check {i}: the plane one step farther hits");
        }
    }

    // Upstream TriangleIdPlacementKeepsDistanceAndWeights (B3-2): the ID byte's I and J name where a
    // builder stored the input triangle's second and third vertices. The test runs on the stored
    // vertices in their stored order, so a rotation keeps every result and a reflection reverses
    // the winding: the same distance and normalized weights with every result's sign flipped.
    [Theory]
    [InlineData(1u, 2u, false)]
    [InlineData(2u, 0u, false)]
    [InlineData(0u, 1u, false)]
    [InlineData(2u, 1u, true)]
    [InlineData(0u, 2u, true)]
    [InlineData(1u, 0u, true)]
    public void TriangleIdPlacementKeepsDistanceAndWeights(uint i, uint j, bool reflected)
    {
        float[] a = [0, 2, 5], b = [2, -2, 5], c = [-2, -2, 5];
        var guest = new byte[GuestBytes];
        WriteTriangles(guest, 0, [a, b, c, [0, 0, 0]], 1 | 2 << 2);
        var stored = new float[4][];
        stored[3 - i - j] = a;
        stored[i] = b;
        stored[j] = c;
        stored[3] = [0, 0, 0];
        WriteTriangles(guest, 1, stored, i | j << 2);
        float[] origin = [0.5f, -0.25f, 0];
        float[] direction = [0, 0, 1];
        var results = Run(guest, new Variant(true, false, Descriptor()),
            [new Ray(Pointer(0, 0), 100f, origin, direction), new Ray(Pointer(1, 0), 100f, origin, direction)]);
        if (results is null) return;
        var plain = results[0];
        Assert.Equal(5f, F(plain[0]) / F(plain[1]));
        Assert.Equal(reflected ? plain.Select(word => word ^ 0x8000_0000u).ToArray() : plain, results[1]);
    }

    // Upstream MissingPage_ReadsAllOnesOnlyInAProgramThatWalksABvh (B3-3): in a program with a BVH
    // intersection a dword of a page no range backs reads all ones, the absent-node link, so a list
    // walk that ends on a negative link cannot spin over the missing page; the page still records its
    // fault. Other programs read zero. GLC loads take the coherent helper, which does the same.
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void MissingPageReadsAllOnesOnlyInAProgramThatWalksABvh(bool walksBvh, bool glc)
    {
        const ulong Missing = GuestBase + 0x10000;
        var words = new List<uint>
        {
            0x7E0402FF, (uint)Missing,              // v_mov_b32 v2, lo(Missing)
            0x7E0602FF, (uint)(Missing >> 32),      // v_mov_b32 v3, hi(Missing)
            0xDC308000u | (glc ? 1u << 16 : 0u),    // global_load_dword v4, v[2:3], off [glc]
            0x047D0002,
            0xBF8C3F70,                             // s_waitcnt vmcnt(0)
            0xE0700000, 0x80020400,                 // buffer_store_dword v4, off, s[8:11], 0
        };
        if (walksBvh)
            words.AddRange([0xF1948F01, 2u | (16u << 8) | (3u << 16)]); // image_bvh8_intersect_ray v[16:25], v[2:12], s[12:15]
        words.Add(0xBF810000);
        var fixture = new Gen5ComputeFixture("bvh-missing-page", [.. words], StoreScalarResourceBase: 8, StoreBackingBytes: 64);
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture);
        Assert.Contains($"valid ? *word : {(walksBvh ? "0xFFFFFFFFu" : "0u")};", shader.Source, StringComparison.Ordinal);
        if (!RequireDevice()) return;
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error);
        var (tables, faultBuffer) = MetalNative.CreateGuestMapping(GuestBase, new byte[GuestBytes], FaultWords);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[64], new byte[PushData.ByteSize],
            shader.ArgumentLayout!, Lanes, out var result, out _, out error, tables: tables), error);
        Assert.Equal(walksBvh ? uint.MaxValue : 0u, BinaryPrimitives.ReadUInt32LittleEndian(result));
        var page = (uint)(Missing >> DeviceAddressPaging.PageBits);
        Assert.NotEqual(0u, MetalNative.ReadWords(faultBuffer, (int)FaultWords)[page >> 5] & (1u << (int)(page & 31)));
    }

    private static ulong Pointer(uint index, uint type) => ((ulong)index << 3) | type;

    private static Ray AlongX(ulong pointer) => new(pointer, 100f, [0f, 0.5f, 0.5f], [1f, 0f, 0f]);

    // base_address = GuestBase / 256, size = LastNode, triangle_return_mode, sort, grow; type 8.
    private static uint[] Descriptor(bool sort = true, uint grow = 0, bool barycentrics = true) =>
    [
        (uint)(GuestBase >> 8),
        (uint)(GuestBase >> 40) | (grow << 23) | (sort ? 1u << 31 : 0u),
        LastNode,
        (barycentrics ? 1u << 24 : 0u) | (8u << 28),
    ];

    private static byte[] BuildGuest()
    {
        var guest = new byte[GuestBytes];
        // Boxes along +x at x in [1,2], [3,4], [0.5,6] and [0,1]; child 3 is stored invalid.
        float[][] row =
        [
            [1f, 0f, 0f, 2f, 1f, 1f],
            [3f, 0f, 0f, 4f, 1f, 1f],
            [0.5f, 0f, 0f, 6f, 1f, 1f],
            [0f, 0f, 0f, 1f, 1f, 1f],
        ];
        WriteBox32(guest, Box32, [0x10, 0x20, 0x30, Invalid], row);
        WriteBox16(guest, Box16, [0x10, 0x20, 0x30, Invalid], row);
        WriteBox16(guest, LastNode, [0x10, 0x20, 0x30, Invalid], row);
        WriteBox32(guest, Straddling, [0x10, 0x20, 0x30, Invalid], row);

        // A NaN box (RADV's empty child), an infinite one, an inverted one and one that
        // ends just before it starts along x, for the grow test.
        var nan = float.NaN;
        var inf = float.PositiveInfinity;
        float[][] special =
        [
            [nan, nan, nan, nan, nan, nan],
            [-inf, -inf, -inf, inf, inf, inf],
            [2f, 1f, 1f, 1f, 0f, 0f],
            [1f, 0f, 0f, BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(1f) - 1), 1f, 1f],
        ];
        WriteBox32(guest, SpecialBox32, [0x41, 0x42, 0x43, 0x44], special);
        WriteBox32(guest, Ties, [0x51, 0x52, 0x53, 0x54],
            [[1f, 0f, 0f, 2f, 1f, 1f], [1f, 0f, 0f, 3f, 1f, 1f], [1f, 0f, 0f, 4f, 1f, 1f], [0.5f, 0f, 0f, 5f, 1f, 1f]]);
        WriteBox16(guest, SpecialBox16, [0x61, 0x62, 0x63, 0x64], special);

        // The unit quad in z = 0 as two triangles sharing v1-v2; triangle id 0xA5A50009 is
        // RADV's identity swizzle (I = second vertex, J = third) for triangle 0.
        float[][] quad = [[0f, 0f, 0f], [1f, 0f, 0f], [0f, 1f, 0f], [1f, 1f, 0f]];
        WriteTriangles(guest, Triangles, quad, 0xA5A5_0009);
        // Triangle 0: I <- third vertex (2), J <- first (0); triangle 1: I <- 3, J <- second (1).
        WriteTriangles(guest, Swizzled, quad, (2u | (0u << 2)) | ((3u | (1u << 2)) << 8));
        return guest;
    }

    private static void WriteBox32(byte[] guest, uint index, uint[] children, float[][] boxes)
    {
        var node = guest.AsSpan((int)index * 64, 128);
        for (var child = 0; child < 4; child++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(node[(child * 4)..], children[child]);
            for (var component = 0; component < 6; component++)
                BinaryPrimitives.WriteSingleLittleEndian(node[(16 + (child * 6 + component) * 4)..], boxes[child][component]);
        }
    }

    // Halves rounded outward, as a builder stores them (RADV radv_f32_to_f16_neg_inf/pos_inf).
    private static void WriteBox16(byte[] guest, uint index, uint[] children, float[][] boxes)
    {
        var node = guest.AsSpan((int)index * 64, 64);
        for (var child = 0; child < 4; child++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(node[(child * 4)..], children[child]);
            for (var component = 0; component < 6; component++)
            {
                var value = boxes[child][component];
                var half = (Half)value;
                if (!float.IsNaN(value) && (component < 3 ? (float)half > value : (float)half < value))
                    half = component < 3 ? Half.BitDecrement(half) : Half.BitIncrement(half);
                BinaryPrimitives.WriteUInt16LittleEndian(node[(16 + (child * 6 + component) * 2)..], BitConverter.HalfToUInt16Bits(half));
            }
        }
    }

    private static void WriteTriangles(byte[] guest, uint index, float[][] vertices, uint triangleId)
    {
        var node = guest.AsSpan((int)index * 64, 64);
        for (var vertex = 0; vertex < Math.Min(vertices.Length, 5); vertex++)
            for (var axis = 0; axis < 3; axis++)
                BinaryPrimitives.WriteSingleLittleEndian(node[((vertex * 3 + axis) * 4)..], vertices[vertex][axis]);
        if (vertices.Length < 5)
        {
            // Without a fifth vertex, words 12-14 hold what a pair node's builder leaves there.
            BinaryPrimitives.WriteUInt32LittleEndian(node[48..], 0x8000_0003);
            BinaryPrimitives.WriteUInt32LittleEndian(node[52..], 11);
            BinaryPrimitives.WriteUInt32LittleEndian(node[56..], 12);
        }

        BinaryPrimitives.WriteUInt32LittleEndian(node[60..], triangleId);
    }

    private static float[] RandomPoint(Random random, float scale) =>
        [(float)(random.NextDouble() * 2 - 1) * scale, (float)(random.NextDouble() * 2 - 1) * scale, (float)(random.NextDouble() * 2 - 1) * scale];

    private static float[] RandomBox(Random random)
    {
        var a = RandomPoint(random, 6f);
        var b = RandomPoint(random, 6f);
        return [MathF.Min(a[0], b[0]), MathF.Min(a[1], b[1]), MathF.Min(a[2], b[2]), MathF.Max(a[0], b[0]), MathF.Max(a[1], b[1]), MathF.Max(a[2], b[2])];
    }

    // ---- program and execution ----

    // v1 = lane * 64; v[2:13] = the lane's VADDR words; s[12:15] = the T#; the four result
    // dwords go to OutputOffset + lane * 64.
    private static Gen5MslShader Compile(Variant variant)
    {
        const uint load = 0xE0381000;   // buffer_load_dwordx4 offen
        const uint store = 0xE0781000;  // buffer_store_dwordx4 offen
        uint MubufAddress(uint data) => 1u | (data << 8) | (2u << 16) | (0x80u << 24);
        var words = new List<uint>
        {
            0x34020086,                         // v_lshlrev_b32 v1, 6, v0
            load | 0, MubufAddress(2),          // v[2:5]
            load | 16, MubufAddress(6),         // v[6:9]
            load | 32, MubufAddress(10),        // v[10:13]
            0xBF8C3F70,                         // s_waitcnt vmcnt(0)
        };
        for (var dword = 0u; dword < 4; dword++)
        {
            words.Add(0xBE8003FFu | ((12 + dword) << 16)); // s_mov_b32 s[12 + n], literal
            words.Add(variant.Descriptor[dword]);
        }

        var opcode = variant.Bvh64 ? 0x67u : 0x66u;
        words.Add(0xF0009F01u | (opcode << 18));          // dmask 0xf, unorm, r128, opm
        words.Add(2u | (16u << 8) | (3u << 16) | (variant.A16 ? 1u << 30 : 0u));
        words.Add(0xBF8C3F70);
        words.Add(store | (uint)OutputOffset);
        words.Add(MubufAddress(16));
        words.Add(0xBF810000);                              // s_endpgm

        var fixture = new Gen5ComputeFixture("bvh-intersect", [.. words], StoreScalarResourceBase: 8, StoreBackingBytes: OutputOffset + Lanes * LaneBytes);
        var program = Gen5ComputeFixtures.DecodeOrThrow(fixture);
        var expected = variant.Bvh64 ? "ImageBvh64IntersectRay" : "ImageBvhIntersectRay";
        Assert.Contains(program.Instructions, instruction => instruction.Opcode == expected &&
            instruction.Control is Gen5RayIntersectControl { A16: var a16 } && a16 == variant.A16);
        return Gen5ComputeFixtures.CompileRequestOrThrow(fixture);
    }

    private static uint[] VaddrWords(Ray ray, Variant variant, out float[] direction, out float[] inverse)
    {
        var words = new List<uint> { (uint)ray.Pointer };
        if (variant.Bvh64) words.Add((uint)(ray.Pointer >> 32));
        words.Add(Bits(ray.Extent));
        words.AddRange(ray.Origin.Select(Bits));
        direction = ray.Direction;
        inverse = ray.Inverse;
        if (!variant.A16)
        {
            words.AddRange(direction.Select(Bits));
            words.AddRange(inverse.Select(Bits));
            return [.. words];
        }

        // The instruction sees the halves; the reference takes them widened back.
        var halves = direction.Concat(inverse).Select(value => (uint)BitConverter.HalfToUInt16Bits((Half)value)).ToArray();
        direction = [.. halves[..3].Select(Gen5BvhReference.Half)];
        inverse = [.. halves[3..].Select(Gen5BvhReference.Half)];
        for (var pair = 0; pair < 3; pair++)
            words.Add(halves[pair * 2] | (halves[pair * 2 + 1] << 16));
        return [.. words];
    }

    private uint[][]? Run(byte[] guest, Variant variant, IReadOnlyList<Ray> rays) => Run(guest, variant, rays, out _);

    private uint[][]? Run(byte[] guest, Variant variant, IReadOnlyList<Ray> rays, out uint[] faults)
    {
        faults = [];
        Assert.InRange(rays.Count, 1, Lanes);
        var shader = Compile(variant);
        var input = new byte[OutputOffset + Lanes * LaneBytes];
        var expected = new uint[rays.Count][];
        uint ReadGuest(ulong address)
        {
            var offset = address - GuestBase;
            return address >= GuestBase && offset + 4 <= GuestBytes ? BinaryPrimitives.ReadUInt32LittleEndian(guest.AsSpan((int)offset)) : 0u;
        }

        for (var lane = 0; lane < rays.Count; lane++)
        {
            var words = VaddrWords(rays[lane], variant, out var direction, out var inverse);
            for (var word = 0; word < words.Length; word++)
                BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan(lane * LaneBytes + word * 4), words[word]);
            expected[lane] = Gen5BvhReference.Intersect(ReadGuest, variant.Descriptor, rays[lane].Pointer, rays[lane].Extent,
                rays[lane].Origin, direction, inverse, address => address >= GuestBase && address - GuestBase < GuestBytes);
        }

        if (!RequireDevice()) return null;
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error);
        var (tables, faultBuffer) = MetalNative.CreateGuestMapping(GuestBase, guest, FaultWords);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, input, new byte[PushData.ByteSize],
            shader.ArgumentLayout!, Lanes, out var result, out _, out error, tables: tables), error);
        faults = MetalNative.ReadWords(faultBuffer, (int)FaultWords);

        var actual = new uint[rays.Count][];
        for (var lane = 0; lane < rays.Count; lane++)
        {
            actual[lane] = new uint[4];
            for (var component = 0; component < 4; component++)
                actual[lane][component] = BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(OutputOffset + lane * LaneBytes + component * 4));
            var box = (rays[lane].Pointer & 7) is TypeBox16 or TypeBox32;
            for (var component = 0; component < 4; component++)
            {
                var same = actual[lane][component] == expected[lane][component] ||
                    (!box && float.IsNaN(F(actual[lane][component])) && float.IsNaN(F(expected[lane][component])));
                if (!same)
                    output.WriteLine($"lane {lane} ptr=0x{rays[lane].Pointer:X} dword {component}: gpu 0x{actual[lane][component]:X8} reference 0x{expected[lane][component]:X8}");
                Assert.True(same, $"lane {lane} dword {component}: gpu 0x{actual[lane][component]:X8}, reference 0x{expected[lane][component]:X8}");
            }
        }

        return actual;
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

    private static bool IsHit(uint[] result, bool barycentrics) =>
        barycentrics ? result[0] != Bits(float.PositiveInfinity) : result[3] == 1u;

    private static uint Bits(float value) => BitConverter.SingleToUInt32Bits(value);

    private static float F(uint bits) => BitConverter.UInt32BitsToSingle(bits);
}
