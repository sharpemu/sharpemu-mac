// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Last-provoking-vertex draws the host's CPU rewrite (MetalPrimitiveRewrite) used to miss: indirect draws whose record a
/// compute dispatch of the same submission writes, an indexed draw whose indices it writes, triangle fans and lines. The
/// executor reads such a draw's counts and indices in stream order (RenderExecutor.RewritesVertexOrderOnCpu), so each
/// draws with the guest's last vertex as its flat value. A flat interpolant (SPI_PS_INPUT_CNTL.FLAT_SHADE) shows it.
/// </summary>
public sealed class ProvokingVertexCoverageSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 32;
    private const uint Red = 0xFF0000FF;
    private const uint Green = 0xFF00FF00;
    private const uint Blue = 0xFFFF0000;
    private const uint White = 0xFFFFFFFF;
    private const uint ProvokingVertexLast = 1u << 19;
    private const uint FlatShade = 1u << 10;
    private const uint BufferFormat = 20;

    private static SceneVertex V(float x, float y, uint colour) =>
        SceneVertex.At(x, y, 0.5f, (colour & 0xFF) / 255f, ((colour >> 8) & 0xFF) / 255f, ((colour >> 16) & 0xFF) / 255f);

    // Two triangles left and right of the centre (as ProvokingVertexSceneTests.List): first vertex Red / Blue, last Blue / Green.
    private static readonly SceneVertex[] List =
    [
        V(-0.9f, -0.8f, Red), V(-0.1f, -0.8f, Green), V(-0.5f, 0.8f, Blue),
        V(0.1f, -0.8f, Blue), V(0.9f, -0.8f, Red), V(0.5f, 0.8f, Green),
    ];

    private static uint At(uint[] pixels, int x, int y) => pixels[(y * (int)Size) + x];

    // The words a dispatch of ComputeScenePrograms.GlobalLoadStore stores through its V# (s[4:7], a buffer the host knows
    // the GPU writes): each of the first 64 source dwords plus 1000. Returns the address of the written words.
    private static ulong WrittenByDispatch(SceneRig rig, ScenePm4 pm4, uint[] words)
    {
        var source = new uint[512];
        for (var index = 0; index < words.Length; index++)
        {
            source[index] = unchecked(words[index] - 1000u);
        }

        var data = rig.Memory.Upload<uint>(source, 256);
        var returned = rig.Memory.Upload<uint>(new uint[64], 256);
        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(ComputeScenePrograms.GlobalLoadStore), 64, 1, 1,
            [Descriptors.Lo(data), Descriptors.Hi(data), 0, 0, .. Descriptors.Buffer(returned, 4, 64, BufferFormat)], true);
        state.Emit(pm4).DispatchDirect(1, 1, 1);
        return returned;
    }

    private static (uint Left, uint Right) Draw(SceneRig rig, SceneVertex[] vertices, uint primitiveType, bool last,
        Action<SceneRig, ScenePm4> draw, Func<SceneRig, ScenePm4, ulong>? before = null)
    {
        var target = rig.ColorTarget(Size, Size);
        var pm4 = new ScenePm4();
        before?.Invoke(rig, pm4);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.PaSuScModeCntl] = last ? ProvokingVertexLast : 0;
        state.Context[Cx.SpiPsInputCntl0] = FlatShade;
        state.Uconfig[Uc.VgtPrimitiveType] = primitiveType;
        state.VertexShader(rig.Program(ScenePrograms.FetchVertex), rig.UploadMesh(vertices));
        state.PixelShader(rig.Program(ScenePrograms.InterpolatedColor));
        state.Emit(pm4);
        pm4.NumInstances(1);
        draw(rig, pm4);
        rig.Submit(pm4);
        var pixels = rig.ReadImage<uint>(target, Size, Size);
        return (At(pixels, 8, 16), At(pixels, 24, 16));
    }

    // DRAW_INDIRECT whose record {6, 1, 0, 0} a dispatch earlier in the submission writes: the record is GPU work's when the
    // draw packet is read, so before the fix the draw kept its counts on the GPU and drew Metal's first vertex.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnIndirectDrawWhoseRecordADispatchWritesTakesTheLastVertex(bool last)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        ulong record = 0;
        var (left, right) = Draw(rig, List, Prim.TriangleList, last,
            (_, pm4) => pm4.DrawIndirect(record),
            (r, pm4) => record = WrittenByDispatch(r, pm4, [6, 1, 0, 0]));
        Assert.Equal(last ? Blue : Red, left);
        Assert.Equal(last ? Green : Blue, right);
    }

    // DRAW_INDEX_INDIRECT whose record {6, 1, 0, 0, 0} a dispatch writes, over 16-bit indices the CPU uploaded.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnIndexedIndirectDrawWhoseRecordADispatchWritesTakesTheLastVertex(bool last)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        ulong record = 0;
        var (left, right) = Draw(rig, List, Prim.TriangleList, last,
            (r, pm4) =>
            {
                var indices = r.Memory.Upload<ushort>(new ushort[] { 0, 1, 2, 3, 4, 5 }, 16);
                pm4.IndexType(0).Packet(ScenePm4.OpIndexBase, (uint)indices, (uint)(indices >> 32))
                    .Packet(ScenePm4.OpIndexBufferSize, 6u);
                pm4.DrawIndexIndirect(record);
            },
            (r, pm4) => record = WrittenByDispatch(r, pm4, [6, 1, 0, 0, 0]));
        Assert.Equal(last ? Blue : Red, left);
        Assert.Equal(last ? Green : Blue, right);
    }

    // A direct indexed draw whose 32-bit indices {0..5} a dispatch earlier in the submission writes: before the fix the
    // host found the index range still being written, refused the rewrite and drew Metal's first vertex.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnIndexedDrawWhoseIndicesADispatchWritesTakesTheLastVertex(bool last)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        ulong indices = 0;
        var (left, right) = Draw(rig, List, Prim.TriangleList, last,
            (_, pm4) => pm4.IndexType(1).DrawIndexed(indices, 6, 6),
            (r, pm4) => indices = WrittenByDispatch(r, pm4, [0, 1, 2, 3, 4, 5]));
        Assert.Equal(last ? Blue : Red, left);
        Assert.Equal(last ? Green : Blue, right);
    }

    // A fan around the centre: triangle 0 (v0 v1 v2) is the left wedge, triangle 2 (v0 v3 v4) the right one. The first mode
    // takes v[i+1] (Red, Blue), the last v[i+2] (Green, Green), as VK_EXT_provoking_vertex and upstream's native fans do.
    // Before the fix the last mode took the hub (White): the triangulated list (v[i+1], v[i+2], v0) was rotated as a list.
    private static readonly SceneVertex[] Fan =
    [
        V(0f, 0f, White), V(-0.9f, -0.9f, Red), V(-0.9f, 0.9f, Green), V(0.9f, 0.9f, Blue), V(0.9f, -0.9f, Green),
    ];

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void AFlatTriangleFanTakesVertexIPlusOneOrIPlusTwo(bool last, bool indexed)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var (left, right) = Draw(rig, Fan, Prim.TriangleFan, last, (r, pm4) =>
        {
            if (indexed)
            {
                pm4.IndexType(0).DrawIndexed(r.Memory.Upload<ushort>(new ushort[] { 0, 1, 2, 3, 4 }, 16), 5, 5);
            }
            else
            {
                pm4.DrawAuto(5);
            }
        });
        Assert.Equal(last ? Green : Red, left);
        Assert.Equal(last ? Green : Blue, right);
    }

    // Lines at the centre of row 15 or 16 (whichever way y maps), left and right of the centre: a list (v0 v1) (v2 v3)
    // and a strip v0 v1 v2. A line takes its first or last vertex.
    private const float LineY = 1f / 32f;

    private static (uint Left, uint Right) DrawLines(SceneRig rig, SceneVertex[] vertices, uint primitiveType, bool last)
    {
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.PaSuScModeCntl] = last ? ProvokingVertexLast : 0;
        state.Context[Cx.SpiPsInputCntl0] = FlatShade;
        state.Uconfig[Uc.VgtPrimitiveType] = primitiveType;
        state.VertexShader(rig.Program(ScenePrograms.FetchVertex), rig.UploadMesh(vertices));
        state.PixelShader(rig.Program(ScenePrograms.InterpolatedColor));
        var pm4 = new ScenePm4();
        state.Emit(pm4);
        pm4.NumInstances(1).DrawAuto((uint)vertices.Length);
        rig.Submit(pm4);
        var pixels = rig.ReadImage<uint>(target, Size, Size);
        uint Lit(int x) => At(pixels, x, 16) != 0 ? At(pixels, x, 16) : At(pixels, x, 15);
        return (Lit(8), Lit(24));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFlatLineListTakesItsFirstOrLastVertex(bool last)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var (left, right) = DrawLines(rig,
            [V(-0.95f, LineY, Red), V(-0.05f, LineY, Green), V(0.05f, LineY, Blue), V(0.95f, LineY, White)],
            Prim.LineList, last);
        Assert.Equal(last ? Green : Red, left);
        Assert.Equal(last ? White : Blue, right);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFlatLineStripTakesVertexIOrIPlusOne(bool last)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var (left, right) = DrawLines(rig,
            [V(-0.95f, LineY, Red), V(0f, LineY, Green), V(0.95f, LineY, Blue)],
            Prim.LineStrip, last);
        Assert.Equal(last ? Green : Red, left);
        Assert.Equal(last ? Blue : Green, right);
    }

    // A rectangle list: v0 at the right angle, the fourth corner made by the host. Upstream draws it with a geometry
    // shader that gives every emitted corner the guest rectangle's v0 value for a flat output (RectangleGeometryShader:
    // LoadVertex(index, 0)), so the whole rectangle takes v0's value in either mode. Probed on both sides of the v1-v2
    // diagonal, away from it whichever way y maps.
    // Open: Metal's rectangle form (Gen5MslRectangleList) returns each corner's own value for every output, so a flat
    // input takes the tessellated triangle's first corner (v2 here, in both modes); it needs the pixel program's flat
    // slots to give flat outputs v0's value (port-twins.md, round 3).
    [Theory(Skip = "Open: the rectangle form does not know which outputs are flat (port-twins.md round 3); fails on the device.")]
    [InlineData(false)]
    [InlineData(true)]
    public void AFlatRectangleTakesItsFirstVertexInEitherMode(bool last)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.PaSuScModeCntl] = last ? ProvokingVertexLast : 0;
        state.Context[Cx.SpiPsInputCntl0] = FlatShade;
        state.Uconfig[Uc.VgtPrimitiveType] = Prim.RectangleList;
        state.VertexShader(rig.Program(ScenePrograms.FetchVertex),
            rig.UploadMesh([V(-0.8f, -0.8f, Red), V(0.8f, -0.8f, Green), V(-0.8f, 0.8f, Blue)]));
        state.PixelShader(rig.Program(ScenePrograms.InterpolatedColor));
        var pm4 = new ScenePm4();
        state.Emit(pm4);
        pm4.NumInstances(1).DrawAuto(3);
        rig.Submit(pm4);
        var pixels = rig.ReadImage<uint>(target, Size, Size);
        Assert.Equal(Red, At(pixels, 4, 10));
        Assert.Equal(Red, At(pixels, 27, 21));
    }
}
