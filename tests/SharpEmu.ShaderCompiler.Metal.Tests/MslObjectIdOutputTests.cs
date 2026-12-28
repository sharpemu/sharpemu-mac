// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The ObjPrimID write (Gen5PixelObjectId): a pixel program that exports nothing to a target still fills it with
/// VGT_OBJECT_ID from its shader data, plus the primitive's index in the draw when asked, on vertex, rectangle-list and
/// mesh pipelines.
/// </summary>
public sealed class MslObjectIdOutputTests(ITestOutputHelper output)
{
    private const uint ObjectId = 0x1234_5600;
    private const nuint Rgba32Uint = 123;
    private const uint Triangles = 8;

    private static ShaderCompileRequest Request(Gen5PixelObjectId objectId, bool layoutHasIt, Gen5PixelOutputKind kind = Gen5PixelOutputKind.Uint)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("object-id", [0xBF810000], 0, 0));
        var plan = ShaderResourcePlan.Extract(program, ShaderStage.Pixel, 0x4F42_4A49_4444, 0, 0);
        var resources = ResourceMaterializer.ApplyTo(plan, ResourceSpecialization.Default(plan.Info));
        var layout = BindingLayout.Allocate(resources.Info, [], false, ShaderCompileRequest.RequiresFlattenedTable(plan, resources), false,
            usesObjectId: layoutHasIt);
        return new ShaderCompileRequest(plan, resources, layout)
        {
            PixelOutputs = [new Gen5PixelOutputBinding(7, 0, kind) { ExportTarget = 15, ObjectId = objectId }],
        };
    }

    private static Gen5MslShader Compile(Gen5PixelObjectId objectId, Gen5PixelOutputKind kind = Gen5PixelOutputKind.Uint)
    {
        Assert.True(Gen5MslTranslator.TryCompileProgram(Request(objectId, objectId != Gen5PixelObjectId.None, kind), out var shader, out var error), error);
        return shader!;
    }

    [Fact]
    public void OnlyTheFormWithThePrimitiveIndexReadsIt()
    {
        var both = Compile(Gen5PixelObjectId.ObjectIdAndPrimitiveId);
        Assert.Contains("sharpemu_out.mrt7 = uint4(", both.Source, StringComparison.Ordinal);
        Assert.True(Gen5MslPrimitiveId.IsRead(both));

        var plain = Compile(Gen5PixelObjectId.ObjectId);
        Assert.Contains("sharpemu_out.mrt7 = uint4(", plain.Source, StringComparison.Ordinal);
        Assert.False(Gen5MslPrimitiveId.IsRead(plain));

        var none = Compile(Gen5PixelObjectId.None);
        Assert.DoesNotContain("sharpemu_out.mrt7 = ", none.Source, StringComparison.Ordinal);
        Assert.False(Gen5MslPrimitiveId.IsRead(none));
    }

    [Theory]
    [InlineData(Gen5PixelObjectId.None, true)]
    [InlineData(Gen5PixelObjectId.ObjectId, false)]
    public void TheOutputAndItsShaderDataDwordComeTogether(Gen5PixelObjectId objectId, bool layoutHasIt)
    {
        Assert.False(Gen5MslTranslator.TryCompileProgram(Request(objectId, layoutHasIt), out _, out var error));
        Assert.Contains("object id", error, StringComparison.Ordinal);
    }

    private const string ColumnTriangles = """

        struct ColumnVertex { float4 position [[position]]; };

        // Triangle n covers the pixel centre of column n of a target one pixel high.
        vertex ColumnVertex column_vs(uint id [[vertex_id]])
        {
            float x = float(id / 3u) + (id % 3u == 0u ? 0.0f : id % 3u == 1u ? 1.0f : 0.5f);
            return { float4(x / 4.0f - 1.0f, id % 3u == 2u ? 3.0f : -1.0f, 0.0f, 1.0f) };
        }
        """;

    [Theory]
    [InlineData(Gen5PixelObjectId.ObjectId, Gen5PixelOutputKind.Uint)]
    [InlineData(Gen5PixelObjectId.ObjectIdAndPrimitiveId, Gen5PixelOutputKind.Uint)]
    [InlineData(Gen5PixelObjectId.ObjectId, Gen5PixelOutputKind.Float)]
    [InlineData(Gen5PixelObjectId.ObjectIdAndPrimitiveId, Gen5PixelOutputKind.Float)]
    public void AVertexPipelineWritesTheObjectIdAndTheTriangleIndex(Gen5PixelObjectId objectId, Gen5PixelOutputKind kind)
    {
        if (SkipWithoutDevice()) return;
        var shader = Compile(objectId, kind);
        var layout = Request(objectId, true, kind).Bindings;
        Assert.True(layout.UsesPushData);
        var push = new byte[PushData.ByteSize];
        BitConverter.TryWriteBytes(push.AsSpan((int)(layout.PushDataStartDword + layout.ObjectIdDword()) * 4), ObjectId);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source + ColumnTriangles, out var library, out var error), error);
        Assert.True(MetalNative.TryRenderTriangles(library, "column_vs", shader.EntryPoint, [],
            [(new byte[Math.Max(shader.ArgumentLayout!.ByteSize, 16)], (uint)Gen5MslArgumentLayout.ResourcesBufferIndex),
                (push, (uint)Gen5MslArgumentLayout.PushDataBufferIndex)],
            Triangles * 3, Triangles, 1, kind == Gen5PixelOutputKind.Float ? 125u : Rgba32Uint, out var texels, out error), error);
        for (var column = 0; column < Triangles; column++)
        {
            var expected = ObjectId + (objectId == Gen5PixelObjectId.ObjectIdAndPrimitiveId ? (uint)column : 0u);
            Assert.Equal(expected, BitConverter.ToUInt32(texels, column * 16));
            Assert.Equal(0u, BitConverter.ToUInt32(texels, column * 16 + 4));
        }
    }

    private const string PrimitiveIdFragment = """

        fragment float4 primitive_id_fs(uint sharpemu_primitive_id [[primitive_id]])
        {
            return float4(float(sharpemu_primitive_id), 1.0f, 0.0f, 1.0f);
        }
        """;

    // A guest rectangle is one primitive, and is drawn as two triangles, which the rasterizer counts: a pixel program
    // drawn with one halves the count (Gen5MslPrimitiveId.BuildRectanglePixelSource).
    [Fact]
    public void BothTrianglesOfARectangleCarryTheRectanglesIndex()
    {
        if (SkipWithoutDevice()) return;
        const string Rectangles = $$"""
            #include <metal_stdlib>
            using namespace metal;
            struct RectangleVertex { float4 position [[position]]; };
            vertex RectangleVertex {{Gen5MslRectangleList.EntryPoint}}(uint id [[vertex_id]])
            {
                const float2 uv = float2(id % 6u == 1u || id % 6u >= 4u, id % 6u == 2u || id % 6u == 3u || id % 6u == 5u);
                return { float4((float(id / 6u) + uv.x) / 2.0f - 1.0f, uv.y * 2.0f - 1.0f, 0.0f, 1.0f) };
            }
            """;
        // In the shape the translator gives a pixel program's parameters.
        const string Fragment = """

            fragment float4 primitive_id_fs(
                uint sharpemu_primitive_id [[primitive_id]])
            {
                return float4(float(sharpemu_primitive_id), 1.0f, 0.0f, 1.0f);
            }
            """;
        Assert.True(
            MetalNative.TryCompileLibrary(Rectangles + Gen5MslPrimitiveId.BuildRectanglePixelSource(Fragment), out var library, out var error), error);
        Assert.True(
            MetalNative.TryRenderVertices(
                library, Gen5MslRectangleList.EntryPoint, "primitive_id_fs", 0, 0, 32, 8, 1, null, out var pixels, out error,
                MetalNative.DrawRectangles(4, 0, null, null)),
            error);
        Assert.Throws<InvalidOperationException>(() => Gen5MslPrimitiveId.BuildRectanglePixelSource(Rectangles));
        for (var y = 0; y < 8; y++)
        {
            for (var x = 0; x < 32; x++)
            {
                Assert.Equal((x / 8, 1f), (pixels[(y * 32 + x) * 4], pixels[(y * 32 + x) * 4 + 1]));
            }
        }
    }

    // Twelve triangles in two threadgroups of ten: the one through the centre carries its index in the draw, which a
    // mesh function has to write (Gen5MslPrimitiveId.BuildMeshSource).
    [Theory]
    [InlineData(0)]
    [InlineData(7)]
    [InlineData(10)]
    [InlineData(11)]
    public void AMeshPipelineCarriesTheTrianglesIndexInTheDraw(int visible)
    {
        if (SkipWithoutDevice()) return;
        var shader = Gen5NggFixtures.CompileOrThrow(Gen5NggFixtures.Wave64Triangles(), Gen5NggFixtures.Wave64StageInfo);
        Assert.Equal(visible, MeshPrimitiveId(shader, Gen5MslPrimitiveId.BuildMeshSource(shader), visible));
    }

    // The same beside other per-primitive data, which the form adds its member to.
    [Fact]
    public void AMeshProgramWithPrimitiveDataKeepsItBesideTheIndex()
    {
        var shader = Gen5NggFixtures.CompileOrThrow(Gen5NggFixtures.Wave64Triangles(), Gen5NggFixtures.Wave64StageInfo,
            meshPerVertexParameterMask: 1u);
        var source = Gen5MslPrimitiveId.BuildMeshSource(shader);
        Assert.Contains("param0_v0 [[user(locn0_v0)]]", source, StringComparison.Ordinal);
        if (SkipWithoutDevice()) return;
        Assert.Equal(11, MeshPrimitiveId(shader, source, 11));
    }

    [Fact]
    public void OnlyAMeshProgramHasThePrimitiveIdForm() =>
        Assert.Throws<ArgumentException>(() => Gen5MslPrimitiveId.BuildMeshSource(Compile(Gen5PixelObjectId.ObjectId)));

    private int MeshPrimitiveId(Gen5MslShader shader, string source, int visible)
    {
        var mesh = shader.MeshInfo!;
        Assert.Equal(10u, mesh.PrimitivesPerSubgroup);
        Assert.True(MetalNative.TryCompileLibrary(source + PrimitiveIdFragment, out var library, out var error), error);
        var indices = Enumerable.Repeat(3u, 36).ToArray();
        (indices[visible * 3], indices[visible * 3 + 1], indices[visible * 3 + 2]) = (0u, 1u, 2u);
        var indexBytes = new byte[indices.Length * sizeof(uint)];
        Buffer.BlockCopy(indices, 0, indexBytes, 0, indexBytes.Length);
        var words = new uint[Gen5MslMeshInfo.DrawInfoDwordCount];
        words[0] = mesh.VerticesPerSubgroup;
        words[1] = mesh.PrimitivesPerSubgroup;
        words[2] = (uint)indices.Length;
        words[3] = 2;
        words[6] = 1;
        words[15] = (uint)indices.Length;
        var drawInfo = new byte[words.Length * sizeof(uint)];
        Buffer.BlockCopy(words, 0, drawInfo, 0, drawInfo.Length);
        Assert.True(MetalNative.TryRenderMesh(library, shader.EntryPoint, "primitive_id_fs",
            [(NggMeshRuntimeTests.BuildArgumentBuffer(shader), 0u), (new byte[64], 1u), (drawInfo, mesh.DrawInfoBufferIndex),
                (indexBytes, mesh.IndexBufferIndex)],
            2, mesh.ThreadsPerThreadgroup, 32, 32, out var pixels, out error), error);
        var centre = (16 * 32 + 16) * 4;
        Assert.Equal(1f, pixels[centre + 1]);
        return (int)pixels[centre];
    }

    private bool SkipWithoutDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1")
        {
            Assert.True(MetalNative.IsAvailable, "The required gate needs a Metal device.");
            return false;
        }

        output.WriteLine("Rendering requires the exclusive Metal device gate; only the translation is checked.");
        return true;
    }
}
