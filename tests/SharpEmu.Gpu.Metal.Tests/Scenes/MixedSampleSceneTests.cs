// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// One-sample colour drawn against four-sample depth (EQAA; upstream #1222 Horizon Zero Dawn Remastered): the pass
/// rasterises at four samples, a colour pixel is written when any of its samples is covered and passes, and depth keeps
/// every sample (upstream's MixedSampleColorResolver contract, MetalRenderHost.MixedSampleColor.cs). The opposite
/// mix (more colour samples than depth) is refused loudly by the shared recorder on every host.
/// </summary>
public sealed class MixedSampleSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 32;
    private const uint Black = 0xFF000000;
    private const uint Red = 0xFF0000FF;
    private const uint Green = 0xFF00FF00;
    // Pass 2's target is never cleared: a pixel it does not write keeps the zeroed allocation.
    private const uint Untouched = 0;
    // The coverage row and the depth column; edges cut them at 0.2 and 0.6 of a pixel.
    private const int Row = 6;
    private const int Column = 12;
    private const int DepthRowsFrom = Row + 4;

    private static SceneVertex[] Rect(float z, float r, float g, float b, float x0, float y0, float x1, float y1) =>
        SceneDraws.Quad(z, r, g, b, 1f, -1f + (2f * x0 / Size), 1f - (2f * y1 / Size), -1f + (2f * x1 / Size), 1f - (2f * y0 / Size));

    // overRasterize: DB_EQAA.OVERRASTERIZATION_AMOUNT, the log2 of the samples whose coverage writes the one-sample colour.
    private static SceneState State(ulong color, ulong depth, uint depthSamplesLog2, uint colorSamplesLog2 = 0, uint colorTile = 0,
        uint overRasterize = 0)
    {
        var state = new SceneState(Size, Size)
            .ColorTarget(0, color, Size, Size, tileMode: colorTile, samplesLog2: colorSamplesLog2)
            .DepthTarget(depth, Size, Size, zFormat: 3);
        state.Context[Cx.DbZInfo] |= depthSamplesLog2 << 2;
        var raster = Math.Max(depthSamplesLog2, colorSamplesLog2);
        state.Context[Cx.PaScAaConfig] = raster | (raster << 4);
        state.Context[Cx.DbEqaa] = overRasterize << 24;
        return state;
    }

    private (uint[] First, uint[] Second, long ColorPasses, long DepthPasses) Run(bool temporaries, uint overRasterize = 0)
    {
        using var rig = CreateRig()!;
        rig.Host.MixedColorTemporaries = temporaries;
        var first = rig.ColorTarget(Size, Size);
        var second = rig.ColorTarget(Size, Size);
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        var pm4 = new ScenePm4();
        // Pass 1: background depth 0.9 everywhere, then two red quads at 0.5 writing depth:
        //   a full-width band ending 0.2 into row Row: only the samples above 0.2 of that row are covered;
        //   a band below whose right edge ends 0.6 into column Column: that column's left samples are covered, its
        //   centre too, its right samples not.
        rig.DrawMesh(pm4, State(first, depth, 2, overRasterize: overRasterize).DepthControl(true, true, CompareFunc.Always), Rect(0.9f, 0, 0, 0, 0, 0, Size, Size));
        rig.DrawMesh(pm4, State(first, depth, 2, overRasterize: overRasterize).DepthControl(true, true, CompareFunc.Less), Rect(0.5f, 1, 0, 0, 0, 0, Size, Row + 0.2f));
        rig.DrawMesh(pm4, State(first, depth, 2, overRasterize: overRasterize).DepthControl(true, true, CompareFunc.Less),
            Rect(0.5f, 1, 0, 0, 0, DepthRowsFrom, Column + 0.6f, Size));
        // Pass 2 (another colour target, the same depth): a green full-screen quad at 0.75 tested LESS, no depth write.
        // It shows per sample what depth pass 1 left.
        rig.DrawMesh(pm4, State(second, depth, 2, overRasterize: overRasterize).DepthControl(true, false, CompareFunc.Less), Rect(0.75f, 0, 1, 0, 0, 0, Size, Size));
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        return (rig.ReadImage<uint>(first, Size, Size), rig.ReadImage<uint>(second, Size, Size),
            rig.Host.TakeMixedColorPasses(), rig.Host.TakeMixedDepthPasses());
    }

    private static void Expect(List<string> errors, uint[] image, string name, Func<int, int, uint> expected)
    {
        for (var y = 0; y < Size; y++)
        {
            for (var x = 0; x < Size; x++)
            {
                var got = image[(y * Size) + x];
                var want = expected(x, y);
                if (got != want && errors.Count < 24)
                {
                    errors.Add($"{name} ({x},{y}): got {SceneDraws.Hex(got)} want {SceneDraws.Hex(want)}");
                }
            }
        }
    }

    // Metal's standard four-sample pattern, (0.375, 0.125) (0.875, 0.375) (0.125, 0.625) (0.625, 0.875): row Row has one
    // sample above 0.2, sample 0, and column Column two left of 0.6, samples 0 and 2. Colour takes the coverage of sample 0
    // alone or, over-rasterized, of the first two or of all four.
    [Theory]
    [InlineData(0u)]
    [InlineData(1u)]
    [InlineData(2u)]
    public void OneSampleColourOverFourSampleDepthTakesItsSamplesCoverageAndKeepsDepthPerSample(uint overRasterize)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        var (first, second, colorPasses, depthPasses) = Run(temporaries: true, overRasterize);
        var errors = new List<string>();
        Expect(errors, first, "pass 1", (x, y) =>
            y <= Row || (y >= DepthRowsFrom && x <= Column) ? Red : Black);
        // Pass 2 shows where a sample that counts still holds the background: row Row's samples 1 to 3, column Column's 1 and 3.
        Expect(errors, second, "pass 2", (x, y) =>
            y < Row + (overRasterize == 0 ? 1 : 0) || (y >= DepthRowsFrom && x < Column + (overRasterize == 0 ? 1 : 0)) ? Untouched : Green);
        Assert.True(errors.Count == 0, string.Join('\n', errors));
        Assert.True(colorPasses >= 2, $"colour temporaries passes={colorPasses}");
        Assert.Equal(0, depthPasses);
    }

    // A pixel whose covered samples exclude sample 0 (a quad whose top edge is 0.2 into row Row covers samples 1-3 of that
    // row, not sample 0 at y 0.125) keeps its colour, and is written for every colour format where more samples than sample 0
    // count (DB_EQAA.OVERRASTERIZATION_AMOUNT). The resolve then compares each of them with the
    // framebuffer-fetched texel and writes the first that differs: for the one- and two-channel formats, sample 0 (left at
    // the target's value) compares equal only if the fetch and texture2d_ms::read fill the missing channels alike; if they
    // did not, row Row would keep the background. The target starts at the background's value, so this pass does not hit
    // the documented limit shared with upstream (two draws covering one pixel with different samples and colours resolve
    // to the lowest differing sample, not the later draw).
    [Theory]
    [InlineData(10u, 0xFF0000FFu, 0xFF000000u, 1u)]
    [InlineData(1u, 0xFFu, 0u, 1u)]
    [InlineData(3u, 0x00FFu, 0u, 1u)]
    [InlineData(10u, 0xFF0000FFu, 0xFF000000u, 0u)]
    public void APixelCoveredOnlyAtLaterSamplesIsWrittenWhereTheyCount(uint format, uint red, uint black, uint overRasterize)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        using var rig = CreateRig()!;
        rig.Host.MixedColorTemporaries = true;
        var bytes = format switch { 1u => 1u, 3u => 2u, _ => 4u };
        var color = rig.ColorTarget(Size, Size);
        rig.Memory.Write<uint>(color, Enumerable.Repeat(black, (int)(SceneDraws.LinearPitchBytes(Size, 4) * Size / 4)).ToArray());
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        SceneState Pass(CompareFunc compare)
        {
            var state = State(color, depth, 2, overRasterize: overRasterize).DepthControl(true, true, compare);
            state.ColorTarget(0, color, Size, Size, format: format, samplesLog2: 0);
            return state;
        }

        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, Pass(CompareFunc.Always), Rect(0.9f, 0, 0, 0, 0, 0, Size, Size));
        rig.DrawMesh(pm4, Pass(CompareFunc.Less), Rect(0.5f, 1, 0, 0, 0, Row + 0.2f, Size, Size));
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var raw = rig.ReadImage(color, Size, Size, bytes);
        var errors = new List<string>();
        for (var y = 0; y < Size; y++)
        {
            for (var x = 0; x < Size; x++)
            {
                uint got = 0;
                for (var b = 0; b < bytes; b++)
                {
                    got |= (uint)raw[(int)(((y * Size) + x) * bytes) + b] << (8 * b);
                }

                var want = y >= Row + (overRasterize == 0 ? 1 : 0) ? red : black;
                if (got != want && errors.Count < 24 && (errors.Count == 0 || !errors[^1].Contains($",{y})")))
                {
                    errors.Add($"format {format} ({x},{y}): got {SceneDraws.Hex(got)} want {SceneDraws.Hex(want)}");
                }
            }
        }

        var passes = rig.Host.TakeMixedColorPasses();
        Assert.True(errors.Count == 0, $"passes={passes}\n" + string.Join('\n', errors));
        Assert.True(passes >= 1, $"colour temporaries passes={passes}");
    }

    // SHARPEMU_METAL_V2_MIXED_TEMPORARIES=0: the one-sample depth proxy tests each pixel at its centre and writes that
    // depth to every sample: row Row stays unwritten and column Column is hidden from pass 2.
    [Fact]
    public void TheDepthProxyTestsPixelCentresOnly()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        var (first, second, colorPasses, depthPasses) = Run(temporaries: false);
        var errors = new List<string>();
        Expect(errors, first, "pass 1", (x, y) => y < Row || (y >= DepthRowsFrom && x <= Column) ? Red : Black);
        Expect(errors, second, "pass 2", (x, y) => y < Row || (y >= DepthRowsFrom && x <= Column) ? Untouched : Green);
        Assert.True(errors.Count == 0, string.Join('\n', errors));
        Assert.Equal(0, colorPasses);
        Assert.True(depthPasses >= 2, $"depth proxy passes={depthPasses}");
    }

    /// <summary>
    /// 8x8 threads: both samples of texel (x, y) of the two-sample T# in s[0:7] to records 2 * (y * width + x) and the next of
    /// the V# in s[8:11] (group ids in s12 and s13).
    /// </summary>
    private static uint[] ReadTwoSamples(uint width) =>
    [
        0x8F0E830C,                // s_lshl_b32 s14, s12, 3
        0x8F0F830D,                // s_lshl_b32 s15, s13, 3
        0x4A04000E,                // v_add_nc_u32_e32 v2, s14, v0
        0x4A06020F,                // v_add_nc_u32_e32 v3, s15, v1
        0x34100680 | (uint)System.Numerics.BitOperations.Log2(width),    // v_lshlrev_b32_e32 v8, log2(width), v3
        0x4A100508,                // v_add_nc_u32_e32 v8, v8, v2
        0x34101081,                // v_lshlrev_b32_e32 v8, 1, v8
        0x7E080280,                // v_mov_b32_e32 v4, 0
        0xF0001130, 0x00000502,    // image_load v5, v[2:4], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D_MSAA unorm
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xE0702000, 0x80020508,    // buffer_store_dword v5, v8, s[8:11], 0 idxen
        0x7E080281,                // v_mov_b32_e32 v4, 1
        0x38101081,                // v_or_b32_e32 v8, 1, v8
        0xF0001130, 0x00000502,    // image_load v5, v[2:4], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D_MSAA unorm
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xE0702000, 0x80020508,    // buffer_store_dword v5, v8, s[8:11], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    /// <summary>Both samples of every texel of a two-sample R32_UINT target, after each other.</summary>
    internal static uint[] ReadSamplePairs(SceneRig rig, ulong target, uint size)
    {
        const uint RenderTargetTile = 27;
        // A 2D_MSAA T# (type 14) counts its samples, as a log2, in LAST_LEVEL.
        var records = rig.Memory.Allocate(size * size * 2 * 4, 256);
        uint[] userData =
        [
            .. Descriptors.Texture(target, 20, size, size, type: 14, tileMode: RenderTargetTile, lastLevel: 1),
            .. Descriptors.Buffer(records, 4, size * size * 2, format: 20),
        ];
        var read = new SceneState(size, size);
        read.ComputeShader(rig.Program(ReadTwoSamples(size)), 8, 8, 1, userData, groupIdX: true, groupIdY: true, threadIdComponents: 1);
        rig.Submit(read.Emit(new ScenePm4()).DispatchDirect(size / 8, size / 8, 1));
        Assert.Empty(rig.Fatals);
        return rig.Read<uint>(records, (int)(size * size * 2));
    }

    // Ghost of Tsushima's checkerboard G-buffer: one-sample colour in slot 0 beside the two-sample 32-bit target in slot 7
    // that takes the object id (no export feeds it), over two-sample depth or none. The colour pixel is written when sample 0
    // is covered; the id target keeps the id of each sample. Sample 1 lies at y 0.25 and sample 0 at y 0.75, or at
    // the pixel centre over a depth target (CentreFirstDepthSample): a quad whose top edge is 0.4 into row Row covers sample
    // 0 of that row and not sample 1.
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void ATwoSampleIdTargetBesideOneSampleColourKeepsTheIdOfEachSample(bool withDepth, bool temporaries)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        const uint Background = 0x1100, Front = 0x2200, RenderTargetTile = 27, Format32 = 4, TypeUint = 4;
        using var rig = CreateRig()!;
        rig.Host.MixedColorTemporaries = temporaries;
        var color = rig.ColorTarget(Size, Size);
        var ids = rig.Memory.Allocate(0x40000, 0x10000);
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        SceneState Pass(uint objectId, CompareFunc compare)
        {
            var state = new SceneState(Size, Size)
                .ColorTarget(0, color, Size, Size)
                .ColorTarget(7, ids, Size, Size, Format32, TypeUint, RenderTargetTile, samplesLog2: 1);
            if (withDepth)
            {
                state.DepthTarget(depth, Size, Size, zFormat: 3).DepthControl(true, true, compare);
                state.Context[Cx.DbZInfo] |= 1u << 2;
            }

            state.Context[Cx.PaScAaConfig] = 1u | (1u << 4);
            state.Context[Cx.CbTargetMask] = 0xF000_000F;
            state.Context[Cx.VgtDrawPayloadCntl] = 1;
            state.Context[Cx.PaClObjPrimIdCntl] = 0;
            state.Uconfig[Uc.VgtObjectId] = objectId;
            return state;
        }

        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, Pass(Background, CompareFunc.Always), Rect(0.9f, 0, 0, 0, 0, 0, Size, Size));
        rig.DrawMesh(pm4, Pass(Front, CompareFunc.Less), Rect(0.5f, 1, 0, 0, 0, Row + 0.4f, Size, Size));
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);

        var errors = new List<string>();
        Expect(errors, rig.ReadImage<uint>(color, Size, Size), "colour", (_, y) => y >= Row ? Red : Black);
        var samples = ReadSamplePairs(rig, ids, Size);
        Expect(errors, samples.Where((_, index) => index % 2 == 0).ToArray(), "id sample 0", (_, y) => y >= Row ? Front : Background);
        Expect(errors, samples.Where((_, index) => index % 2 == 1).ToArray(), "id sample 1", (_, y) => y > Row ? Front : Background);
        Assert.True(errors.Count == 0, string.Join('\n', errors));
        Assert.True(rig.Host.TakeMixedColorPasses() >= 1);
        Assert.Equal(0, rig.Host.TakeMixedDepthPasses());
    }

    // A pixel program that reads its colour through a guest pointer, four words from 8 bytes below a page edge on, in a pass of
    // one-sample colour over two-sample depth: the form of the load without atomics and calls reads both pages.
    [Fact]
    public void AMixedPassReadsWordsThroughAPointerAcrossAPageEdge()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        // v_mov_b32 v1, 0; global_load_dwordx4 v[10:13], v1, s[0:1]; s_waitcnt vmcnt(0); exp mrt0 v10, v11, v12, v13 done vm.
        uint[] program = [0x7E020280, 0xDC388000, 0x0A000001, 0xBF8C3F70, 0xF800180F, 0x0D0C0B0A, 0xBF810000];
        using var rig = CreateRig()!;
        rig.Host.MixedColorTemporaries = true;
        var color = rig.ColorTarget(Size, Size);
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        var words = rig.Memory.Allocate(0x8000, 0x4000) + 0x3FF8;
        rig.Memory.Write<uint>(words, [SceneState.F(1f), SceneState.F(0f), SceneState.F(1f), SceneState.F(0.2f)]);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, State(color, depth, 1).DepthControl(true, true, CompareFunc.Always), Rect(0.5f, 0, 0, 0, 0, 0, Size, Size),
            program, [(uint)words, (uint)(words >> 32)]);
        rig.Submit(pm4);

        Assert.Empty(rig.Fatals);
        Assert.All(rig.ReadImage<uint>(color, Size, Size), static pixel => Assert.Equal(0x33FF00FFu, pixel));
        Assert.True(rig.Host.TakeMixedColorPasses() >= 1);
    }

    // SHARPEMU_METAL_V2_MIXED_ONE_SAMPLE: over two-sample depth the colour is drawn at one sample, at sample 0's position, and
    // a pass that writes no depth leaves both samples of the target as they were. The prepass puts a quad at 0.5 whose top
    // edge is 0.4 into row Row: it covers sample 0 of that row (y 0.5) and not sample 1 (y 0.25). The colour pass then tests
    // EQUAL against sample 0, and a last pass through temporaries shows which rows still have a sample at the background.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AOneSamplePassOverTwoSampleDepthKeepsTheSamplesItDoesNotWrite(bool writesDepth)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        using var rig = CreateRig()!;
        rig.Host.MixedColorTemporaries = true;
        rig.Host.OneSampleMixedPasses = true;
        var color = rig.ColorTarget(Size, Size);
        var last = rig.ColorTarget(Size, Size);
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        SceneState DepthOnly(CompareFunc compare)
        {
            var state = State(color, depth, 1).DepthControl(true, true, compare);
            state.Context[Cx.CbTargetMask] = 0;
            return state;
        }

        var front = Rect(0.5f, 1, 0, 0, 0, Row + 0.4f, Size, Size);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, DepthOnly(CompareFunc.Always), Rect(0.9f, 0, 0, 0, 0, 0, Size, Size));
        rig.DrawMesh(pm4, DepthOnly(CompareFunc.Less), front);
        rig.DrawMesh(pm4, State(color, depth, 1).DepthControl(true, writesDepth, CompareFunc.Equal), front);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal((0, 1), (rig.Host.TakeMixedColorPasses(), rig.Host.TakeMixedDepthPasses()));
        Assert.Equal(writesDepth ? 0 : 1, rig.Host.TakeMixedDepthKept());

        rig.Host.OneSampleMixedPasses = false;
        pm4 = new ScenePm4();
        rig.DrawMesh(pm4, State(last, depth, 1, overRasterize: 1).DepthControl(true, false, CompareFunc.Less), Rect(0.75f, 0, 1, 0, 0, 0, Size, Size));
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);

        var errors = new List<string>();
        Expect(errors, rig.ReadImage<uint>(color, Size, Size), "colour", (_, y) => y >= Row ? Red : Untouched);
        // Row Row keeps its background sample unless the pass's depth was copied over both.
        Expect(errors, rig.ReadImage<uint>(last, Size, Size), "depth left", (_, y) => y < Row || (y == Row && !writesDepth) ? Green : Untouched);
        Assert.True(errors.Count == 0, string.Join('\n', errors));
    }

    // Upstream refuses this mix too (RenderRecorder.AcquireAttachments): no host draws colour with more samples than depth.
    [Fact]
    public void FourSampleColourOverOneSampleDepthIsRefusedLoudly()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var color = rig.Memory.Allocate(Size * Size * 4 * 4 + 0x20000, 0x10000);
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, State(color, depth, 0, colorSamplesLog2: 2, colorTile: 27).DepthControl(true, true, CompareFunc.Always),
            Rect(0.5f, 1, 0, 0, 0, 0, Size, Size));
        Assert.ThrowsAny<Exception>(() => rig.Submit(pm4));
        Assert.Contains(rig.Fatals, message => message.Contains("Mixed color and depth sample counts are not supported: color=4 depth=1"));
    }
}
