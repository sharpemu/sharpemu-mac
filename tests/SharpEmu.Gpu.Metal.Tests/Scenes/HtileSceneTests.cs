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

        // ownPages: no image shares a 64 KiB page with the words.
        public HtileRig(SceneRig rig, uint zFormat, bool stencil, bool ownPages = false)
        {
            Depth = new DepthRig(rig, Size, Size, zFormat, stencil);
            Htile = ownPages ? rig.Memory.Allocate(Math.Max(SliceSize, 0x10000), 0x10000) : rig.Memory.Allocate(SliceSize, 0x8000);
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

    // The words of a multisampled depth target: the range of a tile is that of every sample in it, and a tile is clear only
    // when all of them are. Ghost of Tsushima draws its main depth with two samples, clears the HTile to zero each frame and
    // hands the words on to the pass that lists the tiles each shadow cascade reaches: kept at the clear, they put every tile
    // at depth zero, no tile was listed, and the moon cast no shadow. The words lie as for one sample (the title copies them
    // as they are to the HTile of a one-sample target of the size). A quad's edge cuts two pixel columns so that some of
    // their samples hold the near depth and some the far one, which only a read of each sample sees.
    [Theory]
    [InlineData(1u, 3u, false)]
    [InlineData(2u, 3u, false)]
    [InlineData(2u, 1u, false)]
    [InlineData(1u, 3u, true)]
    public void RenderedMultisampledDepthPublishesTheRangeOfItsSamples(uint samplesLog2, uint zFormat, bool stencil)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var h = new HtileRig(rig, zFormat, stencil);
        var color = rig.Memory.Allocate(0x100000, 0x10000);
        SceneState State(byte stencilValue)
        {
            var state = h.State();
            // 27 = 64KB_R_X: a multisampled colour target is tiled.
            state.ColorTarget(0, color, Size, Size, tileMode: 27, samplesLog2: samplesLog2);
            state.Context[Cx.DbZInfo] |= samplesLog2 << 2;
            state.Context[Cx.PaScAaConfig] = samplesLog2 | (samplesLog2 << 4);
            state.DepthControl(true, true, CompareFunc.Always, stencil: stencil);
            if (stencil)
            {
                DepthSceneTests.SetStencil(state, new StencilFace(0, 4, 0, OpValue: stencilValue));
            }

            return state;
        }

        SceneVertex[] Columns(float z, float left, float right) =>
            SceneDraws.Quad(z, 1, 0, 0, 1f, -1f + (2f * left / Size), -1f, -1f + (2f * right / Size), 1f);

        h.Depth.Draw(State(StencilClear), h.Depth.Full(Clear, 0, 0, 0));
        // Column 23 is the last of its tiles, and its left samples alone are covered; column 40 the first, by its right ones.
        h.Depth.Draw(State(0x11), Columns(0.75f, 16f, 23.5f));
        h.Depth.Draw(State(0x11), Columns(0.5f, 40.5f, 48f));
        rig.Submit(h.Depth.Pm4);
        var words = h.Words(rig);
        Assert.Empty(rig.Fatals);

        uint Word(float low, float high)
        {
            float Stored(float value) => zFormat == 1 ? MathF.Round(value * 65535f) / 65535f : value;
            if (stencil)
            {
                // The stencil layout has no range of its own once a sample left the clear.
                return 0xFu | 0xF0u | (3u << 8) | (0xFFFFFu << 12);
            }

            return ((uint)MathF.Ceiling(Stored(high) * 16383f) << 18) | ((uint)MathF.Floor(Stored(low) * 16383f) << 4) | 0xFu;
        }

        var quantized = (uint)Math.Round(Clear * 16383.0);
        var clear = stencil ? 0xF0u | (quantized << 18) : (quantized << 18) | (quantized << 4);
        var errors = new List<string>();
        for (uint tileY = 0; tileY < Size / 8; tileY++)
        {
            for (uint tileX = 0; tileX < Size / 8; tileX++)
            {
                var expected = tileX switch { 2 => Word(Clear, 0.75f), 5 => Word(Clear, 0.5f), _ => clear };
                var got = words[HtileAddressing.TileOffset(tileX, tileY, 0, Size, Size) / 4];
                if (got != expected && errors.Count < 16)
                {
                    errors.Add($"tile ({tileX},{tileY}): got 0x{got:X8} want 0x{expected:X8}");
                }
            }
        }

        Assert.True(errors.Count == 0, string.Join('\n', errors));
        var (generated, refused) = rig.Host.ImageCache.TakeHtileGenerationCounters();
        Assert.True(generated >= 1 && refused == 0, $"generated={generated} refused={refused}");
    }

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

    // One 64-thread group; thread t copies record t of the V# in s[0:3] to record t of the one in s[4:7].
    private static readonly uint[] CopyWords =
    [
        0xE0302000, 0x80000100,    // buffer_load_dword v1, v0, s[0:3], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xE0702000, 0x80010100,    // buffer_store_dword v1, v0, s[4:7], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    // A title copies the words of its depth every frame, through the same read-only binding, which is then answered from
    // the one before it (MetalReadBindingMemoV2; ranges: false, MetalReadBindingMemo). A depth pass in between leaves the
    // words stale and adds no image, and where no image owns the words' pages that was all the ranged memo asked: the words
    // were generated once and the copies kept the depth of that frame until the entry was evicted. Ghost of Tsushima lists
    // the tiles of each shadow cascade from such a copy; with the words of an earlier camera the tiles near the character
    // were in no list, and the moon shone on them through the rock.
    [Theory]
    [InlineData(true, true, false)]
    [InlineData(true, true, true)]
    [InlineData(true, false, true)]
    [InlineData(false, true, true)]
    public void AShaderReadsTheWordsOfThePassBeforeItThroughABindingItMadeEarlier(bool ranges, bool ownPages, bool laterSubmission)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.ReadBindingMemoRanges = ranges;
        var h = new HtileRig(rig, zFormat: 3, stencil: false, ownPages);
        var copies = rig.Memory.Allocate(0x10000, 0x10000);
        var words = h.Htile + HtileAddressing.TileOffset(0, 0, 0, Size, Size);
        float[] depths = [0.5f, 0.75f, 0.625f, 0.875f];
        var hits = rig.Host.ReadBindingMemoCounts.Hits;
        var pm4 = h.Depth.Pm4;
        for (var pass = 0; pass < depths.Length; pass++)
        {
            rig.DrawMesh(pm4, h.State().DepthControl(true, true, CompareFunc.Always), h.Depth.Full(depths[pass], 1, 0, 0));
            for (var copy = 0; copy < 2; copy++)
            {
                pm4.Event(ScenePm4.EventCsPartialFlush);
                rig.Dispatch(pm4, CopyWords,
                    [.. Descriptors.Buffer(words, 4, 64), .. Descriptors.Buffer(copies + (ulong)((pass * 2) + copy) * 0x100, 4, 64)], 1);
                pm4.Event(ScenePm4.EventCsPartialFlush);
            }

            if (laterSubmission && pass + 1 < depths.Length)
            {
                rig.Submit(pm4);
                pm4 = new ScenePm4();
            }
        }

        rig.Submit(pm4);
        var copied = rig.Read<uint>(copies, depths.Length * 2 * 64);
        Assert.Empty(rig.Fatals);
        // The second copy behind each pass is answered from the first: the memo gives up only the bindings that owe words.
        Assert.Equal(depths.Length, rig.Host.ReadBindingMemoCounts.Hits - hits);
        if (ranges && ownPages)
        {
            Assert.Equal(depths.Length - 1, rig.Host.ReadBindingMemoV2.MissHtileWords);
        }

        for (var copy = 0; copy < depths.Length * 2; copy++)
        {
            var depth = depths[copy / 2] * 16383f;
            Assert.Equal(((uint)MathF.Ceiling(depth) << 18) | ((uint)MathF.Floor(depth) << 4) | 0xFu, copied[copy * 64]);
        }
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
