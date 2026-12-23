// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Last-provoking-vertex draws the host's CPU rewrite (MetalPrimitiveRewrite) used to miss: indirect draws whose record a
/// compute dispatch of the same submission writes, an indexed draw whose indices it writes, triangle fans and lines. The
/// executor reads such a draw's counts and indices in stream order (RenderExecutor.RoutesForVertexOrderRewrite), so each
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
    private static ulong WrittenByDispatch(SceneRig rig, ScenePm4 pm4, uint[] words, bool throughPointer = false)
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
        // The program's global_store_dword writes the same words through the raw pointer s[0:1], 1024 bytes on.
        return throughPointer ? data + 1024 : returned;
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

    // The executor routes a last-provoking draw to its CPU read (RenderExecutor.RoutesForVertexOrderRewrite) only when the
    // rewrite can change it, judged from the pixel program earlier draws with the same pixel registers resolved; the first
    // such draw is routed because its program is not known yet. Each scene is therefore submitted twice, and the second
    // submission is the one measured: (rewrite CPU reads, rewrite CPU waits) the host counted during it, and its pixels.
    // `expectsWait`: the CPU reads what a dispatch of the submission writes. The GPU can finish that dispatch first, and then
    // there is nothing to wait for, so the scene is submitted again until a read did wait, a few times at most.
    private static (long Reads, long Waits, uint Left, uint Right) DrawTwice(SceneRig rig, bool last, bool flat, bool depthOnly,
        Action<SceneRig, ScenePm4> draw, Func<SceneRig, ScenePm4, ulong>? before = null, bool expectsWait = false)
    {
        var target = rig.ColorTarget(Size, Size);
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        (long, long) Submit()
        {
            var pm4 = new ScenePm4();
            before?.Invoke(rig, pm4);
            var state = depthOnly
                ? new SceneState(Size, Size).DepthTarget(depth, Size, Size, zFormat: 3).DepthControl(test: true, write: true, CompareFunc.Always)
                : new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
            state.Context[Cx.PaSuScModeCntl] = last ? ProvokingVertexLast : 0;
            state.Context[Cx.SpiPsInputCntl0] = flat ? FlatShade : 0;
            state.Uconfig[Uc.VgtPrimitiveType] = Prim.TriangleList;
            state.VertexShader(rig.Program(ScenePrograms.FetchVertex), rig.UploadMesh(List));
            if (!depthOnly)
            {
                state.PixelShader(rig.Program(ScenePrograms.InterpolatedColor));
            }

            state.Emit(pm4);
            pm4.NumInstances(1);
            draw(rig, pm4);
            var reads = rig.Host.RewriteCpuReads;
            var waits = rig.Host.RewriteCpuWaits;
            rig.Submit(pm4);
            return (rig.Host.RewriteCpuReads - reads, rig.Host.RewriteCpuWaits - waits);
        }

        Submit();
        var (measuredReads, measuredWaits) = Submit();
        for (var again = 0; expectsWait && measuredWaits == 0 && again < 10; again++)
        {
            (measuredReads, measuredWaits) = Submit();
        }

        if (depthOnly)
        {
            return (measuredReads, measuredWaits, 0, 0);
        }

        var pixels = rig.ReadImage<uint>(target, Size, Size);
        return (measuredReads, measuredWaits, At(pixels, 8, 16), At(pixels, 24, 16));
    }

    // A last-provoking indirect draw whose record a dispatch of the same submission writes, with a pixel program that
    // interpolates its input smoothly, or with no pixel program at all (depth only): the rotation changes nothing drawn, so
    // the draw keeps its record on the GPU (no CPU read, no queue drain). Before the routing looked at the pixel program,
    // each such draw read its record on the CPU and drained the queue. The smooth image is the same in both modes.
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void ALastProvokingIndirectDrawWithoutAFlatInputKeepsItsRecordOnTheGpu(bool indexed, bool depthOnly)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        (long Reads, long Waits, uint Left, uint Right) Scene(bool last)
        {
            ulong record = 0;
            return DrawTwice(rig, last, flat: false, depthOnly,
                (r, pm4) =>
                {
                    if (!indexed)
                    {
                        pm4.DrawIndirect(record);
                        return;
                    }

                    var indices = r.Memory.Upload<ushort>(new ushort[] { 0, 1, 2, 3, 4, 5 }, 16);
                    pm4.IndexType(0).Packet(ScenePm4.OpIndexBase, (uint)indices, (uint)(indices >> 32))
                        .Packet(ScenePm4.OpIndexBufferSize, 6u);
                    pm4.DrawIndexIndirect(record);
                },
                (r, pm4) => record = WrittenByDispatch(r, pm4, indexed ? [6, 1, 0, 0, 0] : [6, 1, 0, 0]));
        }

        var last = Scene(last: true);
        Assert.Equal(0, last.Reads);
        Assert.Equal(0, last.Waits);
        // The host does not rewrite a pipeline whose pixel program reads no flat input (or that has none) either, so the
        // draw reaching it with its record on the GPU is not an unrewritten draw.
        Assert.Equal(0, rig.Host.RewrittenDraws);
        Assert.Equal(0, rig.Host.UnrewrittenDraws);
        if (!depthOnly)
        {
            var first = Scene(last: false);
            Assert.NotEqual(0u, last.Left);
            Assert.Equal(first.Left, last.Left);
            Assert.Equal(first.Right, last.Right);
        }
    }

    // The same indirect draw with a flat input, after an earlier draw resolved its pixel program (the routing then knows
    // the program reads the provoking vertex): still read on the CPU in stream order, waiting for the dispatch, and drawn
    // with the last vertex.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ALastProvokingIndirectDrawWithAFlatInputIsStillReadOnTheCpuOnceItsProgramIsKnown(bool indexed)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        ulong record = 0;
        var (reads, waits, left, right) = DrawTwice(rig, last: true, flat: true, depthOnly: false,
            (r, pm4) =>
            {
                if (!indexed)
                {
                    pm4.DrawIndirect(record);
                    return;
                }

                var indices = r.Memory.Upload<ushort>(new ushort[] { 0, 1, 2, 3, 4, 5 }, 16);
                pm4.IndexType(0).Packet(ScenePm4.OpIndexBase, (uint)indices, (uint)(indices >> 32))
                    .Packet(ScenePm4.OpIndexBufferSize, 6u);
                pm4.DrawIndexIndirect(record);
            },
            (r, pm4) => record = WrittenByDispatch(r, pm4, indexed ? [6, 1, 0, 0, 0] : [6, 1, 0, 0]), expectsWait: true);
        Assert.Equal(Blue, left);
        Assert.Equal(Green, right);
        Assert.True(reads >= 1, $"reads={reads}");
        Assert.True(waits >= 1, $"waits={waits}");
        Assert.True(rig.Host.RewrittenDraws >= 2, $"rewritten={rig.Host.RewrittenDraws}");
        Assert.Equal(0, rig.Host.UnrewrittenDraws);
    }

    // InterpolatedColor with each channel moved from the parameter's P0 value (v_interp_mov_f32 vN, p0, attr0.c) instead
    // of interpolated: a per-vertex read, so the host rewrites a last-provoking pipeline of it.
    private static readonly uint[] MovedColor =
    [
        0xBEFC0300,                // s_mov_b32 m0, s0
        0xC80A0002,                // v_interp_mov_f32 v2, p0, attr0.x
        0xC80A0002,
        0xC80E0102,                // v_interp_mov_f32 v3, p0, attr0.y
        0xC80E0102,
        0xC8120202,                // v_interp_mov_f32 v4, p0, attr0.z
        0xC8120202,
        0xC8160302,                // v_interp_mov_f32 v5, p0, attr0.w
        0xC8160302,
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    // B1: a pixel program read as raw code (no shader header) is overwritten in place by one that reads the vertex order,
    // which moves no registration. The executor's remembered answer for that address still says "no" and leaves the next
    // indirect draw's record on the GPU; once the draw's own program is resolved it starts again on the CPU path, so it is
    // rewritten (not counted in unrewritten_draws) and draws what the same program draws at an address of its own.
    [Fact]
    public void AProgramWrittenOverRawCodeIsRewrittenFromItsFirstDraw()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var target = rig.ColorTarget(Size, Size);
        var record = rig.Memory.Upload<uint>(new uint[] { 6, 1, 0, 0 }, 16);
        var raw = rig.Memory.Upload<uint>(ScenePrograms.InterpolatedColor, 256);
        (uint Left, uint Right) Submit(ulong pixelProgram)
        {
            var pm4 = new ScenePm4();
            var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
            state.Context[Cx.PaSuScModeCntl] = ProvokingVertexLast;
            state.Uconfig[Uc.VgtPrimitiveType] = Prim.TriangleList;
            state.VertexShader(rig.Program(ScenePrograms.FetchVertex), rig.UploadMesh(List));
            state.PixelShader(pixelProgram);
            state.Emit(pm4);
            pm4.NumInstances(1);
            pm4.DrawIndirect(record);
            rig.Submit(pm4);
            var pixels = rig.ReadImage<uint>(target, Size, Size);
            return (At(pixels, 8, 16), At(pixels, 24, 16));
        }

        var expected = Submit(rig.Program(MovedColor));
        var smooth = Submit(raw);
        Submit(raw);
        Assert.NotEqual(expected, smooth);
        Assert.Equal(0, rig.Host.UnrewrittenDraws);

        rig.Memory.Write<uint>(raw, MovedColor);
        var rewritten = rig.Host.RewrittenDraws;
        var reads = rig.Host.RewriteCpuReads;
        var moved = Submit(raw);
        Assert.Equal(0, rig.Host.UnrewrittenDraws);
        Assert.Equal(rewritten + 1, rig.Host.RewrittenDraws);
        Assert.Equal(reads + 1, rig.Host.RewriteCpuReads);
        Assert.Equal(expected, moved);
    }

    // A direct last-provoking indexed draw with a flat input: indices the CPU uploaded are left in guest memory for the host
    // to read once (no executor copy); indices a dispatch of the same submission writes are copied in stream order, which
    // waits for the dispatch. Both draw the last vertex.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADirectIndexedDrawCopiesItsIndicesOnlyWhenGpuWorkWritesThem(bool gpuWritten)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        ulong indices = 0;
        var (reads, waits, left, right) = DrawTwice(rig, last: true, flat: true, depthOnly: false,
            (r, pm4) =>
            {
                if (!gpuWritten)
                {
                    indices = r.Memory.Upload<uint>(new uint[] { 0, 1, 2, 3, 4, 5 }, 16);
                }

                pm4.IndexType(1).DrawIndexed(indices, 6, 6);
            },
            gpuWritten ? (r, pm4) => indices = WrittenByDispatch(r, pm4, [0, 1, 2, 3, 4, 5]) : null, expectsWait: gpuWritten);
        Assert.Equal(Blue, left);
        Assert.Equal(Green, right);
        Assert.Equal(gpuWritten ? 1 : 0, reads);
        Assert.Equal(gpuWritten ? 1 : 0, waits);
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

    // The same reads of memory a dispatch writes, but through its global_store_dword (a raw pointer, no V#): an indexed
    // draw's indices, an indirect draw's record and an indexed indirect draw's record.
    // The last mode reads these bytes on the CPU in stream order. The dispatch's 16 MiB device-address range (from the
    // pointer) widened its V# store's record, noted just before in the same bind, but not the span MetalGpuWriteRanges.MayCover
    // answers from, so before the fix the three last-mode rows read the bytes from before the dispatch (nothing drawn).
    // The first mode reads them on the GPU, ordered by the command buffer, and passed either way.
    [Theory]
    [InlineData(false, 0)]
    [InlineData(true, 0)]
    [InlineData(false, 1)]
    [InlineData(true, 1)]
    [InlineData(false, 2)]
    [InlineData(true, 2)]
    public void ADrawReadsWhatADispatchStoredThroughARawPointer(bool last, int read)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        ulong written = 0;
        var (left, right) = Draw(rig, List, Prim.TriangleList, last,
            (r, pm4) =>
            {
                switch (read)
                {
                    case 0:
                        pm4.IndexType(1).DrawIndexed(written, 6, 6);
                        break;
                    case 1:
                        pm4.DrawIndirect(written);
                        break;
                    default:
                        var indices = r.Memory.Upload<ushort>(new ushort[] { 0, 1, 2, 3, 4, 5 }, 16);
                        pm4.IndexType(0).Packet(ScenePm4.OpIndexBase, (uint)indices, (uint)(indices >> 32))
                            .Packet(ScenePm4.OpIndexBufferSize, 6u);
                        pm4.DrawIndexIndirect(written);
                        break;
                }
            },
            (r, pm4) => written = WrittenByDispatch(r, pm4,
                read switch { 0 => [0, 1, 2, 3, 4, 5], 1 => [6, 1, 0, 0], _ => [6, 1, 0, 0, 0] }, throughPointer: true));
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

    // A legacy quad list (DI_PT_QUADLIST, 19): q0 q1 q2 q3 counter-clockwise. Upstream draws each quad as a four-vertex
    // VK triangle fan, triangles (q1 q2 q0) on the right of the q0-q2 diagonal and (q2 q3 q0) on the left, so the first
    // mode takes q1 and q2 (Green right, Blue left) and the last q2 and q3 (Blue right, White left). The fork listed
    // (q0 q1 q2) (q0 q2 q3) in both modes, so its first mode took q0 (Red) for both.
    private const uint QuadList = 19;

    private static readonly SceneVertex[] Quad =
    [
        V(-0.8f, -0.8f, Red), V(0.8f, -0.8f, Green), V(0.8f, 0.8f, Blue), V(-0.8f, 0.8f, White),
    ];

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void AFlatQuadTakesTheVerticesOfAFourVertexFan(bool last, bool indexed)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var (left, right) = Draw(rig, Quad, QuadList, last, (r, pm4) =>
        {
            if (indexed)
            {
                pm4.IndexType(0).DrawIndexed(r.Memory.Upload<ushort>(new ushort[] { 0, 1, 2, 3 }, 16), 4, 4);
            }
            else
            {
                pm4.DrawAuto(4);
            }
        });
        Assert.Equal(last ? White : Blue, left);
        Assert.Equal(last ? Blue : Green, right);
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
    // diagonal, away from it whichever way y maps: (4, 10) is in v0's triangle, (27, 21) in the generated corner's.
    // Metal's rectangle form returned each corner's own value, so the flat input was the tessellated triangle's first
    // corner (v2) in both modes; it now takes the pixel program's flat locations (Gen5MslRectangleList.FlatLocations).
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFlatRectangleTakesItsFirstVertexInEitherMode(bool last)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var (flat, _) = DrawRectangle(rig, rig.Program(ScenePrograms.FetchVertex), last, flat: true, twoOutputs: false);
        Assert.Equal(Red, At(flat, 4, 10));
        Assert.Equal(Red, At(flat, 27, 21));
    }

    // A flat and a smooth output of one rectangle: param 0 read flat into MRT0, param 1 (the same colours) read smooth
    // into MRT1. The smooth one keeps the rectangle's affine extension: green is u along v0-v1 everywhere, also past
    // the diagonal where the corner is generated (G + B - R there), while the flat one is v0 everywhere.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFlatAndASmoothOutputOfOneRectangleKeepTheirOwnRules(bool last)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var (flat, smooth) = DrawRectangle(rig, rig.Program(TwoParamVertex), last, flat: true, twoOutputs: true);
        Assert.Equal(Red, At(flat, 4, 10));
        Assert.Equal(Red, At(flat, 27, 21));
        AssertSmoothRectangle(smooth!);
    }

    // The rectangle form is per vertex program and flat-location set: the same vertex program drawn with the same pixel
    // code read flat and read smooth (two pixel programs that differ in SPI_PS_INPUT_CNTL.FLAT_SHADE only) must not share
    // a library, in either order.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OneVertexProgramDrawnWithAFlatAndASmoothPixelProgramKeepsBothRules(bool flatFirst)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var vertexProgram = rig.Program(ScenePrograms.FetchVertex);
        var (first, _) = DrawRectangle(rig, vertexProgram, last: false, flat: flatFirst, twoOutputs: false);
        var (second, _) = DrawRectangle(rig, vertexProgram, last: false, flat: !flatFirst, twoOutputs: false);
        var flat = flatFirst ? first : second;
        var smooth = flatFirst ? second : first;
        Assert.Equal(Red, At(flat, 4, 10));
        Assert.Equal(Red, At(flat, 27, 21));
        AssertSmoothRectangle(smooth);
    }

    // Green is u = (x_ndc + 0.8) / 1.6 at a pixel centre whichever way y maps, and in the generated corner's half too.
    private static void AssertSmoothRectangle(uint[] pixels)
    {
        foreach (var (x, y) in new[] { (4, 10), (27, 21) })
        {
            var u = (((x + 0.5) / (Size / 2.0)) - 1.0 + 0.8) / 1.6;
            var green = (At(pixels, x, y) >> 8) & 0xFF;
            Assert.True(Math.Abs(green - (u * 255.0)) <= 4.0, $"smooth green at ({x}, {y}) is {green}, expected {u * 255.0:F1}");
        }
    }

    private (uint[] Target0, uint[]? Target1) DrawRectangle(SceneRig rig, ulong vertexProgram, bool last, bool flat, bool twoOutputs)
    {
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        ulong second = 0;
        if (twoOutputs)
        {
            second = rig.ColorTarget(Size, Size);
            state.ColorTarget(1, second, Size, Size);
            state.Context[Cx.CbTargetMask] = 0xFF;
            state.Context[Cx.CbShaderMask] = 0xFF;
            state.Context[Cx.SpiShaderColFormat] = 0x99;
            state.Context[Cx.SpiVsOutConfig] = 1u << 1;
            state.Context[Cx.SpiPsInControl] = 2;
            state.Context[Cx.SpiPsInputCntl0 + 1] = 1;
        }

        state.Context[Cx.PaSuScModeCntl] = last ? ProvokingVertexLast : 0;
        state.Context[Cx.SpiPsInputCntl0] = flat ? FlatShade : 0;
        state.Uconfig[Uc.VgtPrimitiveType] = Prim.RectangleList;
        state.VertexShader(vertexProgram,
            rig.UploadMesh([V(-0.8f, -0.8f, Red), V(0.8f, -0.8f, Green), V(-0.8f, 0.8f, Blue)]));
        state.PixelShader(rig.Program(twoOutputs ? TwoParamColor : ScenePrograms.InterpolatedColor));
        var pm4 = new ScenePm4();
        state.Emit(pm4);
        pm4.NumInstances(1).DrawAuto(3);
        rig.Submit(pm4);
        return (rig.ReadImage<uint>(target, Size, Size), twoOutputs ? rig.ReadImage<uint>(second, Size, Size) : null);
    }

    // ScenePrograms.FetchVertex exporting the fetched colour as PARAM0 and PARAM1.
    private static readonly uint[] TwoParamVertex =
    [
        0xE0382000, 0x80020005,    // buffer_load_dwordx4 v[0:3], v5, s[8:11], 0 idxen
        0xE0382000, 0x80030A05,    // buffer_load_dwordx4 v[10:13], v5, s[12:15], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF80008CF, 0x03020100,    // exp pos0 v0, v1, v2, v3 done
        0xF800020F, 0x0D0C0B0A,    // exp param0 v10, v11, v12, v13
        0xF800021F, 0x0D0C0B0A,    // exp param1 v10, v11, v12, v13
        0xBF810000,                // s_endpgm
    ];

    // MRT0 = interpolated PARAM0 (input 0), MRT1 = interpolated input 1 (no user SGPRs, so the primitive mask is s0).
    private static readonly uint[] TwoParamColor =
    [
        0xBEFC0300,                // s_mov_b32 m0, s0
        0xC8080000,                // v_interp_p1_f32_e32 v2, v0, attr0.x
        0xC8090001,                // v_interp_p2_f32_e32 v2, v1, attr0.x
        0xC80C0100,                // v_interp_p1_f32_e32 v3, v0, attr0.y
        0xC80D0101,                // v_interp_p2_f32_e32 v3, v1, attr0.y
        0xC8100200,                // v_interp_p1_f32_e32 v4, v0, attr0.z
        0xC8110201,                // v_interp_p2_f32_e32 v4, v1, attr0.z
        0xC8140300,                // v_interp_p1_f32_e32 v5, v0, attr0.w
        0xC8150301,                // v_interp_p2_f32_e32 v5, v1, attr0.w
        0xC8180400,                // v_interp_p1_f32_e32 v6, v0, attr1.x
        0xC8190401,                // v_interp_p2_f32_e32 v6, v1, attr1.x
        0xC81C0500,                // v_interp_p1_f32_e32 v7, v0, attr1.y
        0xC81D0501,                // v_interp_p2_f32_e32 v7, v1, attr1.y
        0xC8200600,                // v_interp_p1_f32_e32 v8, v0, attr1.z
        0xC8210601,                // v_interp_p2_f32_e32 v8, v1, attr1.z
        0xC8240700,                // v_interp_p1_f32_e32 v9, v0, attr1.w
        0xC8250701,                // v_interp_p2_f32_e32 v9, v1, attr1.w
        0xF800001F, 0x09080706,    // exp mrt1 v6, v7, v8, v9
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];
}
