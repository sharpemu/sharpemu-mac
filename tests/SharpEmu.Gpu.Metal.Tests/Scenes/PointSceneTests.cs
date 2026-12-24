// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Points on Metal, which draws a point only as wide as the vertex function's [[point_size]] says (none: no pixels on
/// Apple GPUs). Point pipelines draw through the point form of the vertex program (Gen5MslPointSize): the program's own
/// size clamped to PA_SU_POINT_MINMAX when it exports one (USE_VTX_POINT_SIZE), PA_SU_POINT_SIZE otherwise. Point polygon
/// mode (PA_SU_SC_MODE_CNTL.POLY_MODE with point types, upstream 458c18e18) draws each triangle's vertices as points
/// (MetalPrimitiveRewrite.TriangleVertexPoints).
/// </summary>
public sealed class PointSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 32;
    private const uint Red = 0xFF0000FF;
    private const uint PaSuPointSize = 0x280;
    private const uint PaSuPointMinMax = 0x281;
    // POLY_MODE = 1 (dual mode on), front and back polygon types 0 (points).
    private const uint PointPolygonMode = 1u << 3;
    // POLY_MODE = 1, front and back polygon types 2 (fill).
    private const uint FillPolygonMode = (1u << 3) | (2u << 5) | (2u << 8);
    private const uint GeMultiPrimIbResetEn = 0x24B;

    /// <summary>FetchVertex plus pos1 = (size, -, -, -): the misc vector's point size (PA_CL_VS_OUT_CNTL bits 16 and 21).</summary>
    private static uint[] FetchVertexWithPointSize(uint sizeConstant) =>
    [
        0xE0382000, 0x80020005,    // buffer_load_dwordx4 v[0:3], v5, s[8:11], 0 idxen
        0xE0382000, 0x80030A05,    // buffer_load_dwordx4 v[10:13], v5, s[12:15], 0 idxen
        0x7E1C0200 | sizeConstant, // v_mov_b32_e32 v14, <inline float constant>
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF80000CF, 0x03020100,    // exp pos0 v0, v1, v2, v3
        0xF80008D1, 0x0000000E,    // exp pos1 v14, off, off, off done
        0xF800020F, 0x0D0C0B0A,    // exp param0 v10, v11, v12, v13
        0xBF810000,                // s_endpgm
    ];

    private const uint InlineFour = 0xF6; // 4.0
    private const uint UseVertexPointSize = (1u << 16) | (1u << 21);

    // The centre of pixel (column, row): NDC y up maps to the top row (SceneState.Viewport).
    private static SceneVertex Centre(int column, int row) =>
        SceneVertex.At(((column + 0.5f) / (Size / 2f)) - 1f, 1f - ((row + 0.5f) / (Size / 2f)), 0.5f, 1f, 0f, 0f);

    // The corner shared by pixels (column - 1, row - 1) and (column, row).
    private static SceneVertex Corner(int column, int row) =>
        SceneVertex.At((column / (Size / 2f)) - 1f, 1f - (row / (Size / 2f)), 0.5f, 1f, 0f, 0f);

    private static uint[] Render(SceneRig rig, SceneVertex[] vertices, uint primitiveType, Action<SceneState>? setup = null,
        uint[]? vertexProgram = null, ushort[]? indices = null)
    {
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Uconfig[Uc.VgtPrimitiveType] = primitiveType;
        state.VertexShader(rig.Program(vertexProgram ?? ScenePrograms.FetchVertex), rig.UploadMesh(vertices));
        state.PixelShader(rig.Program(ScenePrograms.InterpolatedColor));
        setup?.Invoke(state);
        var pm4 = new ScenePm4();
        state.Emit(pm4);
        pm4.NumInstances(1);
        if (indices is null)
        {
            pm4.DrawAuto((uint)vertices.Length);
        }
        else
        {
            pm4.IndexType(0).DrawIndexed(rig.Memory.Upload<ushort>(indices, 16), (uint)indices.Length, (uint)indices.Length);
        }

        rig.Submit(pm4);
        return rig.ReadImage<uint>(target, Size, Size);
    }

    private static List<(int X, int Y)> Lit(uint[] pixels)
    {
        var lit = new List<(int X, int Y)>();
        for (var y = 0; y < Size; y++)
        {
            for (var x = 0; x < Size; x++)
            {
                if (pixels[(y * (int)Size) + x] != 0)
                {
                    Assert.Equal(Red, pixels[(y * (int)Size) + x]);
                    lit.Add((x, y));
                }
            }
        }

        return lit;
    }

    private static IEnumerable<(int X, int Y)> Square(int column, int row, int size)
    {
        // A point of an even size centred on the corner (column, row) covers size x size pixels around it.
        for (var y = row - (size / 2); y < row + (size / 2); y++)
        {
            for (var x = column - (size / 2); x < column + (size / 2); x++)
            {
                yield return (x, y);
            }
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void APointListWithoutAnExportedSizeDrawsOnePixelPoints(bool indexed)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var pixels = Render(rig, [Centre(8, 16), Centre(24, 16), Centre(16, 4)], Prim.PointList,
            indices: indexed ? [0, 1, 2] : null);
        Assert.Equal([(16, 4), (8, 16), (24, 16)], Lit(pixels));
    }

    // CULL_FRONT and CULL_BACK drop polygons by their facing; a point has none.
    [Fact]
    public void CullingBothFacesLeavesPointsAlone()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var pixels = Render(rig, [Centre(8, 16), Centre(24, 16)], Prim.PointList, state => state.Context[Cx.PaSuScModeCntl] = 3);
        Assert.Equal([(8, 16), (24, 16)], Lit(pixels));
    }

    [Fact]
    public void APointListWithoutAnExportedSizeTakesPaSuPointSize()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        // Width and height 4 pixels: half sizes of 2 in 12.4 fixed point.
        var pixels = Render(rig, [Corner(8, 16), Corner(24, 16)], Prim.PointList,
            state => state.Context[PaSuPointSize] = (32u << 16) | 32u);
        Assert.Equal(Square(8, 16, 4).Concat(Square(24, 16, 4)).OrderBy(p => p.Item2).ThenBy(p => p.Item1), Lit(pixels));
    }

    [Fact]
    public void APointListWithAnExportedSizeTakesTheProgramsSize()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        // PA_SU_POINT_SIZE stays 1 pixel; the program exports 4.
        var pixels = Render(rig, [Corner(8, 16), Corner(24, 16)], Prim.PointList,
            state => state.Context[Cx.PaClVsOutCntl] = UseVertexPointSize, FetchVertexWithPointSize(InlineFour));
        Assert.Equal(Square(8, 16, 4).Concat(Square(24, 16, 4)).OrderBy(p => p.Item2).ThenBy(p => p.Item1), Lit(pixels));
    }

    [Fact]
    public void AnExportedSizeIsClampedToPaSuPointMinMax()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        // The program exports 4; MAX_SIZE is a 2-pixel point (half size 1 = 16 in 12.4).
        var pixels = Render(rig, [Corner(8, 16)], Prim.PointList, state =>
        {
            state.Context[Cx.PaClVsOutCntl] = UseVertexPointSize;
            state.Context[PaSuPointMinMax] = 16u << 16;
        }, FetchVertexWithPointSize(InlineFour));
        Assert.Equal(Square(8, 16, 2), Lit(pixels));
    }

    private static readonly SceneVertex[] Triangle = [Centre(4, 4), Centre(28, 4), Centre(16, 28)];

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ATriangleInPointPolygonModeDrawsItsThreeVertices(bool indexed)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var pixels = Render(rig, Triangle, Prim.TriangleList, state => state.Context[Cx.PaSuScModeCntl] = PointPolygonMode,
            indices: indexed ? [0, 1, 2] : null);
        Assert.Equal([(4, 4), (28, 4), (16, 28)], Lit(pixels));
    }

    [Fact]
    public void ATriangleInFillPolygonModeIsStillFilled()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var pixels = Render(rig, Triangle, Prim.TriangleList, state => state.Context[Cx.PaSuScModeCntl] = FillPolygonMode);
        Assert.True(Lit(pixels).Count > 100);
    }

    [Fact]
    public void PointPolygonModeTakesPaSuPointSize()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        SceneVertex[] triangle = [Corner(6, 6), Corner(26, 6), Corner(16, 26)];
        var pixels = Render(rig, triangle, Prim.TriangleList, state =>
        {
            state.Context[Cx.PaSuScModeCntl] = PointPolygonMode;
            state.Context[PaSuPointSize] = (16u << 16) | 16u;
        });
        Assert.Equal(
            Square(6, 6, 2).Concat(Square(26, 6, 2)).Concat(Square(16, 26, 2)).OrderBy(p => p.Item2).ThenBy(p => p.Item1),
            Lit(pixels));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStripInPointPolygonModeDrawsEveryVertex(bool indexed)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        SceneVertex[] strip = [Centre(4, 4), Centre(4, 28), Centre(28, 4), Centre(28, 28)];
        var pixels = Render(rig, strip, Prim.TriangleStrip, state => state.Context[Cx.PaSuScModeCntl] = PointPolygonMode,
            indices: indexed ? [0, 1, 2, 3] : null);
        Assert.Equal([(4, 4), (28, 4), (4, 28), (28, 28)], Lit(pixels));
    }

    // A restart ends the first strip after one triangle; vertex 3 alone before it would make no triangle, so it is not
    // drawn, and the second strip draws vertices 4, 5 and 6.
    [Fact]
    public void ARestartInAPointModeStripDrawsOnlyWholeTriangles()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        SceneVertex[] vertices =
        [
            Centre(2, 2), Centre(2, 10), Centre(10, 2), Centre(30, 30), Centre(20, 20), Centre(20, 28), Centre(28, 20),
        ];
        var pixels = Render(rig, vertices, Prim.TriangleStrip, state =>
        {
            state.Context[Cx.PaSuScModeCntl] = PointPolygonMode;
            state.Uconfig[GeMultiPrimIbResetEn] = 1;
        }, indices: [0, 1, 2, 0xFFFF, 3, 0xFFFF, 4, 5, 6]);
        Assert.Equal([(2, 2), (10, 2), (2, 10), (20, 20), (28, 20), (20, 28)], Lit(pixels));
    }
}
