// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.ShaderCompiler.Metal;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A mesh pipeline whose pixel program reads the primitive index gets the mesh function that writes it
/// (MetalRenderHost.PrimitiveId.cs): the index counts over the draw, not over one mesh threadgroup, and a pipeline of the
/// same mesh program with another pixel program keeps the plain function.
/// </summary>
public sealed class MetalPrimitiveIdPipelineTests
{
    private const uint Size = 32;
    private const int Triangles = 8;
    private const uint TrianglesPerGroup = 2;
    private const ulong Target = MetalPassRig.GuestBase;

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    private static readonly Gen5MslMeshInfo Mesh = new(
        ThreadsPerThreadgroup: 32, WavesPerThreadgroup: 1, MaxVertices: TrianglesPerGroup * 3, MaxPrimitives: TrianglesPerGroup,
        VerticesPerPrimitive: 3, Topology: Gen5MslMeshTopology.Triangle, ThreadgroupMemoryBytes: 0, DrawInfoBufferIndex: 2,
        IndexBufferIndex: 3, ReadsIndexBuffer: false);

    // Triangle t covers the lower left half of column t. The lines Gen5MslPrimitiveId edits are the translator's.
    private static readonly string MeshSource = $$"""
        #include <metal_stdlib>
        using namespace metal;
        struct Gen5MeshVertex
        {
            float4 sharpemu_position [[position]];
        };

        using Gen5MeshOutput = mesh<Gen5MeshVertex, void, {{TrianglesPerGroup * 3}}, {{TrianglesPerGroup}}, topology::triangle>;

        [[mesh]] void gen5_ms(
            Gen5MeshOutput sharpemu_mesh,
            uint sharpemu_tg_index [[thread_index_in_threadgroup]],
            uint3 group [[threadgroup_position_in_grid]],
            constant uint* info [[buffer(2)]])
        {
            const uint sharpemu_mesh_prim_slot = group.x * info[1] + sharpemu_tg_index;
            sharpemu_mesh.set_primitive_count({{TrianglesPerGroup}});
            if (sharpemu_tg_index < {{TrianglesPerGroup}}u)
            {
                const float left = float(sharpemu_mesh_prim_slot) / {{Triangles / 2}}.0f - 1.0f;
                const uint base = sharpemu_tg_index * 3u;
                sharpemu_mesh.set_vertex(base, { float4(left, -1.0f, 0.5f, 1.0f) });
                sharpemu_mesh.set_vertex(base + 1u, { float4(left + 2.0f / {{Triangles}}.0f, -1.0f, 0.5f, 1.0f) });
                sharpemu_mesh.set_vertex(base + 2u, { float4(left, 1.0f, 0.5f, 1.0f) });
                sharpemu_mesh.set_index(base, base);
                sharpemu_mesh.set_index(base + 1u, base + 1u);
                sharpemu_mesh.set_index(base + 2u, base + 2u);
            }
        }
        """;

    [Fact]
    public void AMeshPipelineGivesThePixelProgramTheIndexInTheDraw()
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 0x40000);
        var target = rig.MakeTarget(Target, GpuFormat.R32Uint, Size, Size);
        var plain = rig.PipelineDescription([GpuFormat.R32Uint], ["100u"], meshProgram: (MeshSource, Mesh));
        var reads = rig.PipelineDescription(
            [GpuFormat.R32Uint], ["sharpemu_primitive_id + 1u"], meshProgram: (MeshSource, Mesh), readsPrimitiveId: true,
            vertexOf: plain);

        Assert.All(Columns(plain), static value => Assert.Equal(100u, value));
        Assert.Equal(Enumerable.Range(1, Triangles).Select(static value => (uint)value), Columns(reads));
        Assert.All(Columns(plain), static value => Assert.Equal(100u, value));

        uint[] Columns(Libs.Gpu.Pipelines.GraphicsPipelineDescription description)
        {
            rig.Draw(rig.Host.CreateGraphicsPipeline(description), [target], draw: static host => host.Draw(Triangles * 3, 1, 0, 0));
            rig.Host.FlushAndWaitForGpu();
            var texels = MemoryMarshal.Cast<byte, uint>(rig.Read(target.Address, target.Bytes));
            var columns = new uint[Triangles];
            for (var column = 0; column < Triangles; column++)
            {
                columns[column] = texels[(int)(((Size - 2) * Size) + (column * Size / Triangles) + 1)];
            }

            return columns;
        }
    }

    // As MetalIndirectMeshletTests: the paravirtual device of hosted CI runners draws no meshes.
    private static bool RequireDevice()
    {
        var demanded = Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1";
        if (Device.Value != 0 && (demanded || !DrawsNoMeshes.Value)) return true;
        Assert.False(demanded, "This test needs a Metal device.");
        return false;
    }

    private static readonly Lazy<bool> DrawsNoMeshes = new(() => Marshal.PtrToStringUTF8(MetalNative.Send(
            MetalNative.Send(Device.Value, MetalNative.Selector("name")), MetalNative.Selector("UTF8String")))
        ?.Contains("Paravirtual", StringComparison.OrdinalIgnoreCase) ?? false);
}
