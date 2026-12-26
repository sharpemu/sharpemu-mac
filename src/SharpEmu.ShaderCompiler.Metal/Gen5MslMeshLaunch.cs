// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

/// <summary>
/// How a draw of a primitive shader is launched: the subgroup count and the draw-info words
/// (Gen5MeshDrawInfo) of a draw of whole subgroups, and a
/// compute kernel that writes the very same words and the launch grid from a guest indirect
/// record on the GPU, so a draw whose counts a GPU culling pass just wrote need not wait for
/// them on the CPU.
/// </summary>
/// <remarks>
/// The kernel writes one launch slot per thread. A slot is <see cref="SlotBytes"/> bytes:
/// the draw-info block at 0 (or, for a non-indexed rectangle list, Gen5RectDraw), the grid at
/// <see cref="GridByteOffset"/> - MTLDrawMeshThreadgroupsIndirectArguments, or
/// MTLDrawPrimitivesIndirectArguments for a rectangle list - and the parameters the host fills at
/// <see cref="ParametersByteOffset"/>. Buffer 0 holds the guest records, buffer 1 the slots,
/// buffer 2 the index ranges the kernel found in them (<see cref="WriteObservedSlot"/>).
/// </remarks>
public static class Gen5MslMeshLaunch
{
    /// <summary>Bytes of one launch slot; also its alignment.</summary>
    public const uint SlotBytes = 256;

    /// <summary>Byte offset of the launch grid in a slot, just past the draw-info block.</summary>
    public const uint GridByteOffset = Gen5MslMeshInfo.DrawInfoByteSize;

    /// <summary>Byte offset of the parameters in a slot.</summary>
    public const uint ParametersByteOffset = 128;

    /// <summary>Dwords of the parameters (see <see cref="WriteMeshParameters"/>).</summary>
    public const int ParameterDwords = 26;

    /// <summary>Dwords of one observed index range: the index count and the first index.</summary>
    public const int ObservedDwords = 2;

    /// <summary>The kernel's function name in <see cref="KernelSource"/>.</summary>
    public const string KernelFunction = "sharpemu_mesh_indirect";

    /// <summary>
    /// The subgroups a draw of <paramref name="count"/> vertices or indices launches per
    /// instance: whole primitives per subgroup without a GS half, or the draw's input
    /// primitives split by <see cref="Gen5MslMeshInfo.InputPrimitivesPerSubgroup"/> with one.
    /// </summary>
    public static uint SubgroupCount(Gen5MslMeshInfo mesh, Gen5MslMeshInputTopology input, uint count)
    {
        if (mesh.Amplified)
        {
            // An amplified subgroup takes one input vertex: one workgroup per point.
            return count;
        }

        if (mesh.HasGeometryHalf)
        {
            // A GS half assembles its input primitives from the draw's own topology, so the
            // draw splits by input primitives.
            var inputPrimitivesPerSubgroup = mesh.InputPrimitivesPerSubgroup(input);
            var inputPrimitives = Gen5MslMeshInfo.InputPrimitiveCount(input, count);
            return (inputPrimitives + inputPrimitivesPerSubgroup - 1) / inputPrimitivesPerSubgroup;
        }

        // Without a GS half every primitive owns its vertices, so a subgroup is whole
        // primitives: the prologue maps slot -> index position from the same counts.
        var primitives = count / Math.Max(mesh.VerticesPerPrimitive, 1);
        var primitivesPerSubgroup = mesh.PrimitivesPerSubgroup;
        return (primitives + primitivesPerSubgroup - 1) / primitivesPerSubgroup;
    }

    /// <summary>
    /// The instances of a draw of <paramref name="count"/> vertices or indices that share one subgroup, as the geometry
    /// engine packs small instances: 1 when an instance needs more than half of a subgroup, or a workgroup of its own.
    /// A subgroup then holds that many copies of the whole draw, one after the other, and the grid
    /// <see cref="InstanceGroups"/> rows. The counts keep to <see cref="SubgroupCount"/>'s budget, so what a GS half may
    /// emit for its input primitives still fits.
    /// </summary>
    public static uint InstancesPerSubgroup(Gen5MslMeshInfo mesh, Gen5MslMeshInputTopology input, uint count)
    {
        if (mesh.Amplified)
        {
            return 1;
        }

        var primitives = mesh.HasGeometryHalf
            ? Gen5MslMeshInfo.InputPrimitiveCount(input, count)
            : count / Math.Max(mesh.VerticesPerPrimitive, 1);
        var budget = mesh.HasGeometryHalf ? mesh.InputPrimitivesPerSubgroup(input) : mesh.PrimitivesPerSubgroup;
        if (primitives == 0 || primitives > budget)
        {
            return 1;
        }

        // Every instance of a strip has two vertices more than triangles, so for strips the vertices are the tighter count.
        return mesh.HasGeometryHalf && input == Gen5MslMeshInputTopology.TriangleStrip
            ? (budget + 2) / (primitives + 2)
            : budget / primitives;
    }

    /// <summary>
    /// The same for a draw that is one cached meshlet, whose header word <paramref name="counts"/> holds its vertices in the
    /// low half and its primitives in the high half; 1 when that word is 0, which a draw of several meshlets passes.
    /// </summary>
    public static uint InstancesPerMeshlet(Gen5MslMeshInfo mesh, uint counts)
    {
        var (vertices, primitives) = (counts & 0xFFFF, counts >> 16);
        return vertices == 0 || primitives == 0
            ? 1
            : Math.Max(Math.Min(mesh.MaxVertices / vertices, mesh.MaxPrimitives / primitives), 1);
    }

    /// <summary>The grid rows of a draw that puts <paramref name="instancesPerSubgroup"/> instances in a subgroup.</summary>
    public static uint InstanceGroups(uint instanceCount, uint instancesPerSubgroup) =>
        (uint)(((ulong)instanceCount + instancesPerSubgroup - 1) / instancesPerSubgroup);

    /// <summary>
    /// Writes the draw-info words of a draw of whole subgroups (no cached meshlets: words
    /// 16-18 stay zero). <paramref name="words"/> is <see cref="Gen5MslMeshInfo.DrawInfoDwordCount"/>
    /// dwords the caller has cleared. <paramref name="indexType"/> is 1 for 16-bit and 2 for
    /// 32-bit indices; a non-indexed draw has no first index, and <paramref name="firstIndex"/> is its first
    /// vertex, which word 5 (the base vertex) carries. Word 19 is <paramref name="instancesPerSubgroup"/>
    /// (<see cref="InstancesPerSubgroup"/>), 0 when every instance has subgroups of its own.
    /// </summary>
    public static void FillDrawInfo(
        Gen5MslMeshInfo mesh,
        Gen5MslMeshInputTopology input,
        Span<uint> words,
        uint count,
        uint instanceCount,
        bool indexed,
        uint indexType,
        uint firstIndex,
        int baseVertex,
        uint firstInstance,
        uint instancesPerSubgroup = 1)
    {
        words[0] = VerticesPerSubgroup(mesh);
        words[1] = PrimitivesPerSubgroup(mesh);
        words[2] = indexed ? count : 0;
        words[3] = indexed ? indexType : 0;
        words[4] = indexed ? firstIndex : 0;
        // A non-indexed draw's vertex index counts on from its first vertex, which travels as
        // the base vertex (an amplified draw's workgroup index is its point's vertex index too),
        // as the vertex path's [[base_vertex]] is vertexStart for a non-indexed draw.
        words[5] = indexed ? unchecked((uint)baseVertex) : firstIndex;
        words[6] = instanceCount;
        words[7] = firstInstance;
        // A GS half learns where each subgroup's share of input primitives starts and how
        // many vertices the draw has.
        words[13] = (uint)input;
        words[14] = mesh.HasGeometryHalf ? mesh.InputPrimitivesPerSubgroup(input) : 0;
        words[15] = count;
        words[19] = instancesPerSubgroup > 1 ? instancesPerSubgroup : 0;
    }

    // A subgroup of a GS half has the program's whole budget; one without a GS half holds
    // whole primitives.
    private static uint VerticesPerSubgroup(Gen5MslMeshInfo mesh) =>
        mesh.HasGeometryHalf ? Math.Max(mesh.MaxVertices, 1) : mesh.VerticesPerSubgroup;

    private static uint PrimitivesPerSubgroup(Gen5MslMeshInfo mesh) =>
        mesh.HasGeometryHalf ? Math.Max(mesh.MaxPrimitives, 1) : mesh.PrimitivesPerSubgroup;

    /// <summary>
    /// The parameters of one mesh launch slot: <paramref name="argumentsOffset"/> is the byte
    /// offset of the guest record in buffer 0, (indexCount, instanceCount, firstIndex,
    /// vertexOffset, firstInstance) when <paramref name="indexed"/>, else (vertexCount,
    /// instanceCount, firstVertex, firstInstance). An indexed count stops at
    /// <paramref name="indexLimit"/> indices of the bound index range, and a first index past it draws nothing. More than
    /// <paramref name="maxInstances"/> instances, more than <paramref name="maxVertices"/> vertices of a draw without
    /// indices, or more than <paramref name="maxThreadgroups"/> threadgroups are not a real draw: the grid is empty.
    /// <paramref name="packInstances"/> lets small instances share subgroups (<see cref="InstancesPerSubgroup"/>).
    /// The guest's first index is index <paramref name="indexStart"/> of the buffer the program reads.
    /// </summary>
    public static void WriteMeshParameters(
        Span<uint> parameters,
        Gen5MslMeshInfo mesh,
        Gen5MslMeshInputTopology input,
        ulong argumentsOffset,
        bool indexed,
        uint indexType,
        uint indexLimit,
        ulong maxThreadgroups,
        uint maxInstances,
        uint maxVertices,
        bool packInstances = false,
        uint indexStart = 0)
    {
        parameters[..ParameterDwords].Clear();
        parameters[0] = unchecked((uint)argumentsOffset);
        parameters[1] = (uint)(argumentsOffset >> 32);
        parameters[2] = 0; // A mesh launch.
        parameters[3] = indexed ? 1u : 0u;
        parameters[4] = indexType;
        parameters[5] = indexLimit;
        parameters[6] = mesh.HasGeometryHalf ? 1u : 0u;
        parameters[7] = (uint)input;
        parameters[8] = VerticesPerSubgroup(mesh);
        parameters[9] = PrimitivesPerSubgroup(mesh);
        parameters[10] = Math.Max(mesh.VerticesPerPrimitive, 1);
        parameters[11] = mesh.HasGeometryHalf ? mesh.InputPrimitivesPerSubgroup(input) : 0;
        parameters[12] = unchecked((uint)maxThreadgroups);
        parameters[13] = (uint)(maxThreadgroups >> 32);
        parameters[14] = mesh.Amplified ? 1u : 0u;
        parameters[21] = maxInstances;
        parameters[22] = maxVertices;
        parameters[23] = packInstances ? 1u : 0u;
        parameters[25] = indexStart;
    }

    /// <summary>
    /// Offers a mesh launch the cached meshlets of <paramref name="indexCount"/> indices from
    /// <paramref name="firstIndex"/> on, which the host expects the record to name. The kernel
    /// launches them when the record names exactly that range (its count clamped to the index
    /// limit), and whole subgroups when it does not. <paramref name="instancesPerMeshlet"/> is
    /// <see cref="InstancesPerMeshlet"/>, which only a launch that packs instances uses.
    /// </summary>
    public static void WriteMeshlets(
        Span<uint> parameters, uint indexCount, uint firstIndex, uint meshletCount, uint vertexBase, uint primitiveBase,
        uint instancesPerMeshlet = 1)
    {
        parameters[15] = meshletCount;
        parameters[16] = indexCount;
        parameters[17] = firstIndex;
        parameters[18] = vertexBase;
        parameters[19] = primitiveBase;
        parameters[24] = instancesPerMeshlet;
    }

    /// <summary>
    /// Has the kernel store the index range it found in the record - the clamped index count and
    /// the first index - at entry <paramref name="slot"/> of buffer 2, unless the record draws
    /// nothing. Entry 0 is none.
    /// </summary>
    public static void WriteObservedSlot(Span<uint> parameters, uint slot) => parameters[20] = slot;

    /// <summary>
    /// The parameters of one non-indexed rectangle-list slot: the kernel writes Gen5RectDraw
    /// (vertex_base = base_vertex = firstVertex) and MTLDrawPrimitivesIndirectArguments with two triangles per
    /// rectangle, as the CPU draw does.
    /// </summary>
    public static void WriteRectangleParameters(
        Span<uint> parameters, ulong argumentsOffset, ulong maxThreadgroups, uint maxInstances, uint maxVertices)
    {
        parameters[..ParameterDwords].Clear();
        parameters[0] = unchecked((uint)argumentsOffset);
        parameters[1] = (uint)(argumentsOffset >> 32);
        parameters[2] = 1; // A rectangle list.
        parameters[12] = unchecked((uint)maxThreadgroups);
        parameters[13] = (uint)(maxThreadgroups >> 32);
        parameters[21] = maxInstances;
        parameters[22] = maxVertices;
    }

    /// <summary>
    /// One thread per launch slot. The arithmetic is <see cref="SubgroupCount"/>, <see cref="InstancesPerSubgroup"/> and
    /// <see cref="FillDrawInfo"/> in 32-bit unsigned integers, so it wraps where they do.
    /// </summary>
    public static readonly string KernelSource = $$"""
        #include <metal_stdlib>
        using namespace metal;

        struct sharpemu_mesh_launch_params
        {
            uint arguments_offset_low;
            uint arguments_offset_high;
            uint rectangle_list;
            uint indexed;
            uint index_type;
            uint index_limit;
            uint has_geometry_half;
            uint input_topology;
            uint vertices_per_subgroup;
            uint primitives_per_subgroup;
            uint vertices_per_primitive;
            uint input_primitives_per_subgroup;
            uint max_threadgroups_low;
            uint max_threadgroups_high;
            uint amplified;
            uint meshlet_count;
            uint meshlet_index_count;
            uint meshlet_first_index;
            uint meshlet_vertex_base;
            uint meshlet_prim_base;
            uint observed_slot;
            uint max_instances;
            uint max_vertices;
            uint pack_instances;
            uint instances_per_meshlet;
            uint index_start;
        };

        kernel void {{KernelFunction}}(
            device const uchar* records [[buffer(0)]],
            device uint* slots [[buffer(1)]],
            device uint* observed [[buffer(2)]],
            uint slot_index [[thread_position_in_grid]])
        {
            device uint* block = slots + slot_index * {{SlotBytes / 4}}u;
            device uint* grid = block + {{GridByteOffset / 4}}u;
            const device sharpemu_mesh_launch_params& p =
                *reinterpret_cast<const device sharpemu_mesh_launch_params*>(block + {{ParametersByteOffset / 4}}u);
            const ulong offset = ulong(p.arguments_offset_low) | (ulong(p.arguments_offset_high) << 32);
            const device uint* arguments = reinterpret_cast<const device uint*>(records + offset);
            const ulong limit = ulong(p.max_threadgroups_low) | (ulong(p.max_threadgroups_high) << 32);

            // A non-indexed rectangle list: Gen5RectDraw (vertex_base, vertex_offset,
            // index_type, first_index, base_vertex), then MTLDrawPrimitivesIndirectArguments (vertexCount,
            // instanceCount, vertexStart, baseInstance), {{Gen5MslRectangleList.DrawnVerticesPerRectangle}} drawn vertices per {{Gen5MslRectangleList.VerticesPerRectangle}} of the guest's.
            if (p.rectangle_list != 0u)
            {
                const bool real = arguments[1] != 0u && arguments[1] <= p.max_instances && arguments[0] <= p.max_vertices;
                const uint rectangles = real ? arguments[0] / {{Gen5MslRectangleList.VerticesPerRectangle}}u : 0u;
                block[0] = arguments[2];
                block[1] = 0u;
                block[2] = 0u;
                block[3] = 0u;
                block[4] = arguments[2];
                grid[0] = ulong(rectangles) * ulong(arguments[1]) > limit ? 0u : rectangles * {{Gen5MslRectangleList.DrawnVerticesPerRectangle}}u;
                grid[1] = arguments[1];
                grid[2] = 0u;
                grid[3] = arguments[3];
                return;
            }

            const uint instances = arguments[1];
            const bool in_range = p.indexed != 0u && arguments[2] < p.index_limit;
            const uint first_index = in_range ? arguments[2] : 0u;
            const uint count = p.indexed == 0u
                ? (arguments[0] <= p.max_vertices ? arguments[0] : 0u)
                : (in_range ? min(arguments[0], p.index_limit - first_index) : 0u);
            const uint base_vertex = p.indexed != 0u ? arguments[3] : 0u;
            const uint first_instance = p.indexed != 0u ? arguments[4] : arguments[3];

            uint subgroups;
            uint instances_per_subgroup = 1u;
            if (p.amplified != 0u)
            {
                subgroups = count;
            }
            else if (p.has_geometry_half != 0u)
            {
                uint input_primitives = count / 3u;
                if (p.input_topology == {{(uint)Gen5MslMeshInputTopology.TriangleStrip}}u)
                {
                    input_primitives = count > 2u ? count - 2u : 0u;
                }
                else if (p.input_topology == {{(uint)Gen5MslMeshInputTopology.PointList}}u)
                {
                    input_primitives = count;
                }

                subgroups = (input_primitives + p.input_primitives_per_subgroup - 1u) / p.input_primitives_per_subgroup;
                if (input_primitives != 0u && input_primitives <= p.input_primitives_per_subgroup)
                {
                    instances_per_subgroup = p.input_topology == {{(uint)Gen5MslMeshInputTopology.TriangleStrip}}u
                        ? (p.input_primitives_per_subgroup + 2u) / (input_primitives + 2u)
                        : p.input_primitives_per_subgroup / input_primitives;
                }
            }
            else
            {
                const uint primitives = count / p.vertices_per_primitive;
                subgroups = (primitives + p.primitives_per_subgroup - 1u) / p.primitives_per_subgroup;
                if (primitives != 0u && primitives <= p.primitives_per_subgroup)
                {
                    instances_per_subgroup = p.primitives_per_subgroup / primitives;
                }
            }

            // Cached meshlets stand for exactly the index range they were built from.
            const bool meshlets = p.meshlet_count != 0u && p.indexed != 0u && p.has_geometry_half == 0u && p.amplified == 0u &&
                count == p.meshlet_index_count && first_index == p.meshlet_first_index;
            if (meshlets)
            {
                subgroups = p.meshlet_count;
                instances_per_subgroup = p.instances_per_meshlet;
            }

            if (p.pack_instances == 0u || instances < 2u)
            {
                instances_per_subgroup = 1u;
            }

            const uint instance_groups = instances / instances_per_subgroup + (instances % instances_per_subgroup != 0u ? 1u : 0u);
            if (instances == 0u || instances > p.max_instances || ulong(subgroups) * ulong(instance_groups) > limit)
            {
                subgroups = 0u;
            }

            // Only what is launched: a record that draws nothing, or too much to be one, names no range to build.
            if (p.observed_slot != 0u && subgroups != 0u)
            {
                observed[p.observed_slot * {{ObservedDwords}}u] = count;
                observed[p.observed_slot * {{ObservedDwords}}u + 1u] = first_index;
            }

            block[0] = p.vertices_per_subgroup;
            block[1] = p.primitives_per_subgroup;
            block[2] = p.indexed != 0u ? count : 0u;
            block[3] = p.indexed != 0u ? p.index_type : 0u;
            block[4] = first_index + p.index_start;
            block[5] = p.indexed != 0u ? base_vertex : arguments[2];
            block[6] = instances;
            block[7] = first_instance;
            for (uint word = 8u; word < 13u; word++)
            {
                block[word] = 0u;
            }

            block[13] = p.input_topology;
            block[14] = p.input_primitives_per_subgroup;
            block[15] = count;
            // Without cached meshlets the program runs whole subgroups.
            block[16] = meshlets ? p.meshlet_count : 0u;
            block[17] = meshlets ? p.meshlet_vertex_base : 0u;
            block[18] = meshlets ? p.meshlet_prim_base : 0u;
            block[19] = instances_per_subgroup > 1u ? instances_per_subgroup : 0u;
            grid[0] = subgroups;
            grid[1] = subgroups == 0u ? 0u : instance_groups;
            grid[2] = 1u;
        }
        """;
}
