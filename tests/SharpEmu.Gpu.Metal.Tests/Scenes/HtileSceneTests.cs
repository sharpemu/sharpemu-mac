// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// HTile words of depth Metal renders (upstream #1240 Rayman Legends Retold, GuestImageCache.Htile.cs; MetalImageCache.Htile.cs):
/// a depth-writing bind leaves its HTile stale, and a read of the words gets them generated from the depth texture, per 8x8
/// tile, as upstream's TilerShaders.CreateHtileGeneration writes them. Each scene compares every tile's dword with a CPU model
/// computed from the depth (and stencil) the scene reads back, for cleared, uniform and mixed tiles. Also the masked HTILE
/// depth clear (upstream GuestImageCache.NoteMaskedHtileDepthClear).
/// </summary>
public sealed class HtileSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const uint Garbage = 0xDEADBEEF;
    private const float Clear = 0.25f;
    private const byte StencilClear = 0x5A;

    private sealed class HtileRig
    {
        public DepthRig Depth { get; }
        public ulong Htile { get; }
        public ulong SliceSize { get; } = HtileAddressing.SliceSize(Size, Size);

        public HtileRig(SceneRig rig, uint zFormat, bool stencil)
        {
            Depth = new DepthRig(rig, Size, Size, zFormat, stencil);
            Htile = rig.Memory.Allocate(SliceSize, 0x8000);
            var words = new uint[SliceSize / 4];
            Array.Fill(words, Garbage);
            rig.Memory.Write(Htile, System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan()));
        }

        public SceneState State()
        {
            var state = Depth.State();
            state.Context[Cx.DbZInfo] |= 1u << 29;
            state.Context[Cx.DbHtileDataBase] = (uint)(Htile >> 8);
            state.Context[0x01E] = (uint)(Htile >> 40);
            state.Context[Cx.DbDepthClear] = SceneState.F(Clear);
            state.Context[Cx.DbStencilClear] = StencilClear;
            return state;
        }

        public uint[] Words(SceneRig rig) => rig.Read<uint>(Htile, (int)(SliceSize / 4));
    }

    // The scene: the clear depth everywhere, a uniform block of whole tiles, a block whose edges cut tiles, a sloped plane.
    private static void DrawDepth(HtileRig h, bool stencil)
    {
        var d = h.Depth;
        var always = h.State().DepthControl(true, true, CompareFunc.Always, stencil: stencil);
        if (stencil)
        {
            DepthSceneTests.SetStencil(always, new StencilFace(0, 4, 0, OpValue: StencilClear));
        }

        d.Draw(always, d.Full(Clear, 0, 0, 0));
        var uniform = h.State().DepthControl(true, true, CompareFunc.Always, stencil: stencil);
        if (stencil)
        {
            // REPLACE_OP with 0x11 in the uniform block only.
            DepthSceneTests.SetStencil(uniform, new StencilFace(0, 4, 0, OpValue: 0x11));
        }

        d.Draw(uniform, d.Rect(0.5f, 1, 0, 0, 16, 0, 32, 16));
        d.Draw(h.State().DepthControl(true, true, CompareFunc.Always), d.Rect(0.75f, 0, 1, 0, 37, 3, 61, 29));
        var plane = DepthRig.Plane(0.1f, 0.6f, 0.2f);
        var lower = new SceneVertex[plane.Length];
        for (var index = 0; index < plane.Length; index++)
        {
            // Lower half only: y in NDC [-1, 0].
            lower[index] = plane[index] with { Y = Math.Min(plane[index].Y, 0f) };
        }

        d.Draw(h.State().DepthControl(true, true, CompareFunc.Always), lower);
    }

    // Upstream's word for one tile, from the stored depth keys of its 64 pixels (past the extent: the last one inside).
    internal static uint ReferenceWord(Func<uint, uint, uint> stored, Func<uint, uint, byte>? stencil, bool unorm16, uint tileX,
        uint tileY, float clear, byte stencilClear)
    {
        var clearStored = unorm16 ? (uint)Math.Round(Math.Clamp((double)clear, 0.0, 1.0) * 65535.0) : BitConverter.SingleToUInt32Bits(clear);
        var clearQuantized = (uint)Math.Round(Math.Clamp(clear, 0f, 1f) * 16383.0);
        uint minimum = uint.MaxValue, maximum = 0, depthDifference = 0, stencilDifference = 0;
        for (uint index = 0; index < 64; index++)
        {
            var x = Math.Min((tileX * 8) + (index & 7), Size - 1);
            var y = Math.Min((tileY * 8) + (index >> 3), Size - 1);
            var word = stored(x, y);
            var key = unorm16 ? word : word > 0x7FFFFFFF ? 0 : Math.Min(word, 0x3F800000u);
            minimum = Math.Min(minimum, key);
            maximum = Math.Max(maximum, key);
            depthDifference |= word ^ clearStored;
            if (stencil is not null)
            {
                stencilDifference |= (uint)(stencil(x, y) ^ stencilClear);
            }
        }

        float Normalize(uint key) => unorm16 ? key / 65535f : BitConverter.UInt32BitsToSingle(key);
        uint Quantize(uint key, bool ceiling)
        {
            var scaled = Normalize(key) * 16383f;
            return Math.Min((uint)(ceiling ? MathF.Ceiling(scaled) : MathF.Floor(scaled)), 16383u);
        }

        var allClear = depthDifference == 0;
        var zMask = allClear ? 0u : 0xFu;
        if (stencil is not null)
        {
            var range = allClear ? clearQuantized << 6 : 0xFFFFFu;
            return zMask | 0xF0u | ((stencilDifference == 0 ? 0u : 3u) << 8) | (range << 12);
        }

        var low = allClear ? clearQuantized : Quantize(minimum, ceiling: false);
        var high = allClear ? clearQuantized : Quantize(maximum, ceiling: true);
        return (high << 18) | (low << 4) | zMask;
    }

    private void Run(uint zFormat, bool stencil)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var h = new HtileRig(rig, zFormat, stencil);
        DrawDepth(h, stencil);
        var depth = h.Depth.QueueDepthReadback();
        var stencils = stencil ? h.Depth.QueueStencilReadback() : null;
        rig.Submit(h.Depth.Pm4);
        // The host's read of the words: it publishes them first.
        var words = h.Words(rig);
        var depths = depth();
        var stencilBytes = stencils?.Invoke();
        Assert.Empty(rig.Fatals);
        var unorm16 = zFormat == 1;
        uint Stored(uint x, uint y)
        {
            var value = depths[(y * Size) + x];
            return unorm16 ? (uint)Math.Round(value * 65535.0) : BitConverter.SingleToUInt32Bits(value);
        }

        var errors = new List<string>();
        var kinds = new HashSet<string>();
        for (uint tileY = 0; tileY < Size / 8; tileY++)
        {
            for (uint tileX = 0; tileX < Size / 8; tileX++)
            {
                var expected = ReferenceWord(Stored, stencilBytes is null ? null : (x, y) => stencilBytes[(y * Size) + x], unorm16,
                    tileX, tileY, Clear, StencilClear);
                var got = words[HtileAddressing.TileOffset(tileX, tileY, 0, Size, Size) / 4];
                kinds.Add((expected & 0xF) == 0 ? "clear" : "written");
                if (got != expected && errors.Count < 16)
                {
                    errors.Add($"tile ({tileX},{tileY}): got 0x{got:X8} want 0x{expected:X8}");
                }
            }
        }

        Assert.True(errors.Count == 0, string.Join('\n', errors));
        Assert.Contains("clear", kinds);
        Assert.Contains("written", kinds);
        // Dwords of tiles past the extent are not the depth's: they keep the guest's bytes.
        Assert.Equal(Garbage, words[HtileAddressing.TileOffset(127, 63, 0, Size, Size) / 4]);
        var (generated, _) = rig.Host.ImageCache.TakeHtileGenerationCounters();
        Assert.True(generated >= 1, $"generated={generated}");
    }

    [Fact]
    public void RenderedFloatDepthPublishesTheHtileWordsTheDbWouldHaveLeft() => Run(zFormat: 3, stencil: false);

    [Fact]
    public void RenderedUnorm16DepthPublishesTheHtileWordsTheDbWouldHaveLeft() => Run(zFormat: 1, stencil: false);

    [Fact]
    public void RenderedDepthWithCompressedStencilPublishesTheStencilState() => Run(zFormat: 3, stencil: true);

    // Metal backs a Z16 target with stencil as Depth32FloatStencil8; the guest's memory holds the 16-bit codes the
    // writeback narrows the floats to. The HTile range must be the one of those codes (upstream keys the HTile by what
    // the image holds). The depth sits 0.525 codes above 12000, so it narrows to 12001 = 3000.11/16383, while the float
    // itself is 2999.99/16383: the unquantised float gives min/max 2999/3000, the codes 3000/3001.
    [Fact]
    public void A16BitDepthWithStencilKeysItsHtileByTheGuestCodes()
    {
        const float depth = 12000.525f / 65535f;
        static uint Floor(float value) => (uint)MathF.Floor(value * 16383f);
        Assert.NotEqual(Floor(depth), Floor(MathF.Round(depth * 65535f) / 65535f));

        using var rig = CreateRig();
        if (rig is null) return;
        var h = new HtileRig(rig, zFormat: 1, stencil: true);
        SceneState State()
        {
            var state = h.State();
            // TILE_STENCIL_DISABLE: the HTile words are the depth-only layout, which carries the Z range.
            state.Context[Cx.DbStencilInfo] |= 1u << 29;
            return state.DepthControl(true, true, CompareFunc.Always);
        }

        h.Depth.Draw(State(), h.Depth.Full(Clear, 0, 0, 0));
        h.Depth.Draw(State(), h.Depth.Rect(depth, 1, 0, 0, 0, 0, 32, 32));
        var readback = h.Depth.QueueDepthReadback();
        rig.Submit(h.Depth.Pm4);
        var words = h.Words(rig);
        var depths = readback();
        Assert.Empty(rig.Fatals);
        uint Stored(uint x, uint y) => (uint)Math.Round(depths[(y * Size) + x] * 65535.0);
        Assert.Equal(12001u, Stored(0, 0));

        var errors = new List<string>();
        for (uint tileY = 0; tileY < Size / 8; tileY++)
        {
            for (uint tileX = 0; tileX < Size / 8; tileX++)
            {
                var expected = ReferenceWord(Stored, null, unorm16: true, tileX, tileY, Clear, StencilClear);
                var got = words[HtileAddressing.TileOffset(tileX, tileY, 0, Size, Size) / 4];
                if (got != expected && errors.Count < 16)
                {
                    errors.Add($"tile ({tileX},{tileY}): got 0x{got:X8} want 0x{expected:X8}");
                }
            }
        }

        Assert.True(errors.Count == 0, string.Join('\n', errors));
        // Inside the block the range is the codes' 3000..3001; outside it the tiles read as cleared.
        Assert.Equal((3001u << 18) | (3000u << 4) | 0xFu, words[HtileAddressing.TileOffset(0, 0, 0, Size, Size) / 4]);
        Assert.Equal(0u, words[HtileAddressing.TileOffset(7, 7, 0, Size, Size) / 4] & 0xFu);
    }

    [Fact]
    public void ADepthBindThatWritesNothingLeavesTheGuestWords()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var h = new HtileRig(rig, zFormat: 3, stencil: false);
        h.Depth.Draw(h.State().DepthControl(true, false, CompareFunc.Always), h.Depth.Full(0.5f, 1, 0, 0));
        rig.Submit(h.Depth.Pm4);
        var words = h.Words(rig);
        Assert.Empty(rig.Fatals);
        Assert.All(words, word => Assert.Equal(Garbage, word));
    }

    // The masked clear dispatch reads the old words: preparing it generates the words a depth-writing bind still owes.
    [Fact]
    public void PreparingAMaskedHtileDepthClearPublishesTheOwedWords()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var h = new HtileRig(rig, zFormat: 3, stencil: false);
        h.Depth.Draw(h.State().DepthControl(true, true, CompareFunc.Always), h.Depth.Full(0.5f, 1, 0, 0));
        rig.Submit(h.Depth.Pm4);
        _ = rig.Host.ImageCache.TakeHtileGenerationCounters();
        Assert.True(rig.Host.ImageCache.HasStaleHtile(h.Htile, h.SliceSize));
        ((SharpEmu.Libs.Gpu.Rendering.IRenderHost)rig.Host).PrepareMaskedHtileDepthClear(h.Htile, h.SliceSize);
        Assert.False(rig.Host.ImageCache.HasStaleHtile(h.Htile, h.SliceSize));
        var (generated, _) = rig.Host.ImageCache.TakeHtileGenerationCounters();
        Assert.True(generated >= 1, $"generated={generated}");
        Assert.Empty(rig.Fatals);
    }

    // A masked HTILE clear (RenderExecutor.DecodeMaskedHtileClear) leaves the depth surface cleared to the dispatch's depth:
    // a sample before the next bind reads it.
    [Fact]
    public void AMaskedHtileDepthClearIsWhatTheNextSampleReads()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var h = new HtileRig(rig, zFormat: 3, stencil: false);
        h.Depth.Draw(h.State().DepthControl(true, true, CompareFunc.Always), h.Depth.Full(0.5f, 1, 0, 0));
        rig.Submit(h.Depth.Pm4);
        rig.Host.NoteMaskedHtileDepthClear(h.Htile, h.SliceSize, 0.875f);
        var readback = new DepthReadback(rig, h.Depth.Depth);
        rig.Submit(readback.Pm4);
        Assert.Empty(rig.Fatals);
        Assert.All(readback.Values(), value => Assert.Equal(0.875f, value));
    }

    // Samples a Z32F depth surface into an R32F target in a stream of its own.
    private sealed class DepthReadback
    {
        private readonly Func<float[]> _values;

        public ScenePm4 Pm4 { get; } = new();

        public DepthReadback(SceneRig rig, ulong depth)
        {
            var readback = rig.ColorTarget(Size, Size);
            var copy = new SceneState(Size, Size).ColorTarget(0, readback, Size, Size, format: 4, numberType: 7);
            uint[] userData = [.. Descriptors.Texture(depth, 22u, Size, Size, tileMode: 24), .. Descriptors.Sampler()];
            rig.DrawMesh(Pm4, copy, SceneDraws.TexturedQuad(), ScenePrograms.SampledTexture, userData);
            _values = () => rig.ReadImage<float>(readback, Size, Size);
        }

        public float[] Values() => _values();
    }
}
