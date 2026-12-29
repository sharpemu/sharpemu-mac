// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The clears of a depth array, layer by layer (upstream cf2625ac7, 041ecb6c2, 51a4401e9, 84f5fb3df; MetalImageCache.HtileClears.cs):
/// a pass clears and consumes the layers it renders, an HTile fill clears the layers whose words it covers, a texture read
/// through the HTile finds those cleared, and the stencil follows the stencil field of the fill.
/// </summary>
public sealed class DepthLayerClearSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const int Pixels = (int)(Size * Size);
    private const uint Layers = 4;
    private const ulong LayerBytes = 0x10000;
    private const float Clear = 0.25f;
    private const float Drawn = 0.5f;
    private const float Corner = 0.75f;
    private const byte StencilClear = 0x5A;
    private const byte StencilDrawn = 0x11;
    // An HTile word whose ZMask is 15: the tile's depth is in memory.
    private const uint Expanded = 0xFFFFFFFF;

    private static readonly ulong s_htileSlice = HtileAddressing.SliceSize(Size, Size);

    private sealed class Scene
    {
        public SceneRig Rig { get; }
        public DepthRig Depth { get; }
        public ulong Htile { get; }

        public Scene(SceneRig rig, bool stencil = false)
        {
            Rig = rig;
            Depth = new DepthRig(rig, Size, Size, zFormat: 3, stencil);
            Htile = rig.Memory.Allocate(s_htileSlice * Layers, 0x8000);
        }

        // A pass over the layers [first, last] of the array, with as many colour layers as named.
        public SceneState State(uint first, uint last, uint colorLayers = 0)
        {
            var layers = colorLayers == 0 ? last - first + 1 : colorLayers;
            var state = new SceneState(Size, Size)
                .ColorTarget(0, Rig.Memory.Allocate(LayerBytes * layers, 0x10000), Size, Size, lastSlice: layers - 1)
                .DepthTarget(Depth.Depth, Size, Size, zFormat: 3, Depth.Stencil);
            state.Context[Cx.DbDepthView] = first | (last << 13);
            return Tiled(state, Htile).DepthControl(true, true, CompareFunc.Always);
        }

        // The same layer as a surface of its own, by its own depth and HTile addresses.
        public SceneState OwnState(uint layer) => Tiled(
            new SceneState(Size, Size).ColorTarget(0, Rig.ColorTarget(Size, Size), Size, Size)
                .DepthTarget(Depth.Depth + (layer * LayerBytes), Size, Size, zFormat: 3), Htile + (layer * s_htileSlice))
            .DepthControl(true, true, CompareFunc.Always);

        private static SceneState Tiled(SceneState state, ulong htile)
        {
            state.Context[Cx.DbZInfo] |= 1u << 29;
            state.Context[Cx.DbHtileDataBase] = (uint)(htile >> 8);
            state.Context[0x01E] = (uint)(htile >> 40);
            state.Context[Cx.DbDepthClear] = SceneState.F(Clear);
            state.Context[Cx.DbStencilClear] = StencilClear;
            return state;
        }

        public Scene Draw(SceneState state, SceneVertex[] mesh)
        {
            Depth.Draw(state, mesh);
            return this;
        }

        // Every layer bound as the last of the array, so that the image has them all, and drawn whole.
        public Scene DrawEveryLayer()
        {
            for (var layer = Layers; layer-- > 0;)
            {
                Draw(State(layer, layer), Depth.Full(Drawn, 1, 0, 0));
            }

            return this;
        }

        // A surface of its own memory whose HTile begins at the same address and is larger.
        public Scene DrawLarger()
        {
            const uint width = 2048, height = 512;
            return Draw(
                Tiled(new SceneState(width, height).ColorTarget(0, Rig.ColorTarget(width, height), width, height)
                    .DepthTarget(Rig.Memory.Allocate(width * height * 4, 0x10000), width, height, zFormat: 3), Htile)
                    .DepthControl(true, true, CompareFunc.Always),
                Depth.Full(Drawn, 1, 0, 0));
        }

        public Scene DrawCorner(uint layer) => Draw(State(layer, layer), CornerMesh());

        public SceneVertex[] CornerMesh() => Depth.Rect(Corner, 0, 1, 0, 0, 0, 8, 8);

        // A DMA_DATA fill of the HTile words of these layers.
        public Scene FillHtile(uint first, uint count, uint word)
        {
            var address = Htile + (first * s_htileSlice);
            Depth.Pm4.Packet(0x50, 2u << 29, word, 0u, (uint)address, (uint)(address >> 32), (uint)(s_htileSlice * count));
            return this;
        }

        // The layer as a shader reads it, through its HTile or as it is in memory: a slice of the array, or a texture of its own.
        public Func<float[]> Sample(uint layer, bool throughHtile, bool ofArray = true)
        {
            var target = Rig.ColorTarget(Size, Size);
            var copy = new SceneState(Size, Size).ColorTarget(0, target, Size, Size, format: 4, numberType: 7);
            var texture = ofArray
                ? Descriptors.Texture(Depth.Depth, 22u, Size, Size, type: 13, tileMode: 24, depthOrLastLayer: Layers - 1, baseArray: layer)
                : Descriptors.Texture(Depth.Depth + (layer * LayerBytes), 22u, Size, Size, tileMode: 24);
            if (throughHtile)
            {
                var htile = (Htile + (ofArray ? 0 : layer * s_htileSlice)) >> 8;
                texture[6] |= (1u << 21) | ((uint)(htile & 0xFF) << 24);
                texture[7] = (uint)(htile >> 8);
            }

            Rig.DrawMesh(Depth.Pm4, copy, SceneDraws.TexturedQuad(), ScenePrograms.SampledTexture, [.. texture, .. Descriptors.Sampler()]);
            return () => Rig.ReadImage<float>(target, Size, Size);
        }

        // How the layer's 64x64 texels split, of the whole tiled layer (the rest of its block is never written).
        public (int Clear, int Drawn, int Corner) Texels(uint layer)
        {
            var values = Rig.Read<float>(Depth.Depth + (layer * LayerBytes), (int)(LayerBytes / 4));
            return (values.Count(static value => value == Clear), values.Count(static value => value == Drawn),
                values.Count(static value => value == Corner));
        }

        public int Stencils(uint layer, byte value) =>
            Rig.Read(Depth.Stencil + (layer * LayerBytes), (int)LayerBytes).AsSpan().Count(value);

        public void Submit()
        {
            Rig.Submit(Depth.Pm4);
            Assert.Empty(Rig.Fatals);
        }
    }

    // A layer that was rendered stays rendered when the image grows by a layer, or is made anew from the images of its layers:
    // the new registration of the HTile is not one of a fresh surface.
    [Theory]
    [InlineData("grown")]
    [InlineData("layers by their own addresses")]
    [InlineData("one layer by its own address")]
    public void ARenderedLayerIsNotClearedByALaterRegistrationOfItsWords(string order)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig);
        for (var layer = 0u; layer < (order == "one layer by its own address" ? 2 : Layers); layer++)
        {
            var own = order != "grown" && (layer != 0 || order == "layers by their own addresses");
            scene.Draw(own ? scene.OwnState(layer) : scene.State(layer, layer), scene.Depth.Full(Drawn, 1, 0, 0));
        }

        scene.DrawCorner(0).DrawCorner(1).Submit();
        Assert.Equal((0, Pixels - 64, 64), scene.Texels(0));
        Assert.Equal((0, Pixels - 64, 64), scene.Texels(1));
    }

    // The HTile of a small surface lies in the first slice of a larger one that was bound last: its fill is still its clear.
    [Theory]
    [InlineData(0u, true)]
    [InlineData(0u, false)]
    [InlineData(Expanded, true)]
    public void AFillOfASmallSurfaceClearsItAfterALargerOneUsedItsHtile(uint word, bool largerBetween)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig);
        scene.Draw(scene.State(0, 0), scene.Depth.Full(Drawn, 1, 0, 0));
        if (largerBetween)
        {
            scene.DrawLarger();
        }

        scene.FillHtile(0, 1, word).DrawCorner(0).Submit();
        Assert.Equal(word == 0 ? (Pixels - 64, 0, 64) : (0, Pixels - 64, 64), scene.Texels(0));
    }

    // cf2625ac7: DB_RENDER_CONTROL clears the slices of the pass, so a later pass over another one keeps its depth.
    [Fact]
    public void ARegisterClearOfOneLayerLeavesTheOthersToTheirPasses()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig).DrawEveryLayer();
        var clear = scene.State(1, 1);
        clear.Context[Cx.DbRenderControl] = 1;
        scene.Draw(clear, scene.CornerMesh()).DrawCorner(0).DrawCorner(2).Submit();

        Assert.Equal((0, Pixels - 64, 64), scene.Texels(0));
        // The clearing pass writes no depth of its own: with the clear on, every sample it covers takes the clear value.
        Assert.Equal(0, scene.Texels(1).Drawn);
        Assert.Equal((0, Pixels - 64, 64), scene.Texels(2));
        Assert.Equal((0, Pixels, 0), scene.Texels(3));
    }

    // cf2625ac7: the pass has as many layers as its smallest target.
    [Fact]
    public void AClearPassWithFewerColourLayersLeavesTheDepthLayersItDoesNotRender()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig).DrawEveryLayer().FillHtile(0, 2, 0);
        // Layer 1 keeps its pending clear, since no pass rendered it.
        scene.Draw(scene.State(0, 1, colorLayers: 1), scene.CornerMesh());
        scene.Submit();
        Assert.Equal((Pixels - 64, 0, 64), scene.Texels(0));
        Assert.Equal((0, Pixels, 0), scene.Texels(1));
        Assert.True(rig.Host.ImageCache.IsMetadataCleared(scene.Htile, 1));
    }

    [Fact]
    public void ARegisterClearPassWithFewerColourLayersClearsOnlyTheLayersItRenders()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig).DrawEveryLayer();
        var clear = scene.State(0, 2, colorLayers: 1);
        clear.Context[Cx.DbRenderControl] = 1;
        scene.Draw(clear, scene.CornerMesh()).DrawCorner(1).Submit();

        Assert.Equal(0, scene.Texels(0).Drawn);
        Assert.Equal((0, Pixels - 64, 64), scene.Texels(1));
        Assert.Equal((0, Pixels, 0), scene.Texels(2));
    }

    // cf2625ac7: the load clear of a layered pass covers all its layers, so none keeps the clear for its next bind.
    [Fact]
    public void ALayeredPassClearsAndConsumesEveryLayerItRenders()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig).DrawEveryLayer().FillHtile(0, Layers, 0);
        scene.Draw(scene.State(0, 1), scene.CornerMesh());
        scene.Submit();

        Assert.Equal((Pixels - 64, 0, 64), scene.Texels(0));
        Assert.Equal((Pixels, 0, 0), scene.Texels(1));
        Assert.Equal((0, Pixels, 0), scene.Texels(2));
        Assert.False(rig.Host.ImageCache.IsMetadataCleared(scene.Htile, 0));
        Assert.False(rig.Host.ImageCache.IsMetadataCleared(scene.Htile, 1));
        Assert.True(rig.Host.ImageCache.IsMetadataCleared(scene.Htile, 2));
    }

    // One load action cannot keep one layer and clear another.
    [Theory]
    [InlineData(0u)]
    [InlineData(1u)]
    public void ALayeredPassOverAClearedAndARenderedLayerClearsTheOneAlone(uint cleared)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig).DrawEveryLayer().FillHtile(cleared, 1, 0);
        scene.Draw(scene.State(0, 1), scene.CornerMesh());
        scene.Submit();

        Assert.Equal(cleared == 0 ? (Pixels - 64, 0, 64) : (0, Pixels - 64, 64), scene.Texels(0));
        Assert.Equal(cleared == 1 ? (Pixels, 0, 0) : (0, Pixels, 0), scene.Texels(1));
    }

    // 041ecb6c2: a fill clears the layers whose HTile words it covers, also through one layer's own address.
    [Theory]
    [InlineData(0u, 1u)]
    [InlineData(1u, 1u)]
    [InlineData(1u, 2u)]
    [InlineData(0u, 4u)]
    public void AnHtileFillClearsTheLayersItCovers(uint first, uint count)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig).DrawEveryLayer().FillHtile(first, count, 0);
        for (var layer = 0u; layer < Layers; layer++)
        {
            scene.DrawCorner(layer);
        }

        scene.Submit();
        for (var layer = 0u; layer < Layers; layer++)
        {
            var covered = layer >= first && layer < first + count;
            Assert.Equal(covered ? (Pixels - 64, 0, 64) : (0, Pixels - 64, 64), scene.Texels(layer));
        }
    }

    // The pass that renders the layer may name it by its own addresses, and the array's next pass must not clear it again.
    [Fact]
    public void ALayerFilledThroughTheArrayAndRenderedThroughItsOwnAddressIsClearedOnce()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig).DrawEveryLayer().FillHtile(0, Layers, 0);
        scene.Draw(scene.OwnState(2), scene.CornerMesh());
        scene.Draw(scene.State(2, 2), scene.Depth.Rect(Drawn, 0, 1, 0, 32, 32, 40, 40));
        // And its own name again, whose registration must not bring the clear back.
        scene.Draw(scene.OwnState(2), scene.Depth.Rect(Drawn, 0, 1, 0, 40, 32, 48, 40));
        scene.Submit();
        Assert.Equal((Pixels - 192, 128, 64), scene.Texels(2));
    }

    // 041ecb6c2: words that say the depth is in memory end the clear of the layers they cover, and of no other.
    [Fact]
    public void AnExpandedHtileFillEndsTheClearOfItsLayer()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig).DrawEveryLayer().FillHtile(0, Layers, 0).FillHtile(1, 1, Expanded).DrawCorner(1).DrawCorner(2);
        scene.Submit();
        Assert.Equal((0, Pixels - 64, 64), scene.Texels(1));
        Assert.Equal((Pixels - 64, 0, 64), scene.Texels(2));
    }

    // A fill between two draws of one pass's targets: the second draw finds the clear, and its own depth survives.
    [Fact]
    public void AFillBetweenTwoDrawsOnTheSameTargetsClearsBeforeTheSecond()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig).DrawEveryLayer();
        var state = scene.State(1, 1);
        scene.Draw(state, scene.Depth.Full(Drawn, 1, 0, 0)).FillHtile(1, 1, 0).Draw(state, scene.CornerMesh()).DrawCorner(0);
        scene.Draw(state, scene.Depth.Rect(Drawn, 0, 0, 1, 32, 32, 40, 40));
        scene.Submit();
        Assert.Equal((Pixels - 128, 64, 64), scene.Texels(1));
    }

    // 51a4401e9: the layers no pass rendered since the fill read as cleared through their HTile, the rendered ones as drawn.
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    public void ATextureReadFindsTheClearOfTheLayersNoPassRendered(bool throughHtile, bool ofArray)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig).DrawEveryLayer().FillHtile(0, Layers, 0).DrawCorner(1);
        var rendered = scene.Sample(1, throughHtile, ofArray);
        var filled = scene.Sample(2, throughHtile, ofArray);
        scene.Submit();

        var renderedValues = rendered();
        Assert.Equal(Pixels - 64, renderedValues.Count(static value => value == Clear));
        Assert.Equal(64, renderedValues.Count(static value => value == Corner));
        // Read without the HTile, the words do not matter: memory keeps what was drawn.
        Assert.All(filled(), value => Assert.Equal(throughHtile ? Clear : Drawn, value));
        // The read takes the clear of its own layer only.
        Assert.Equal((0, Pixels, 0), scene.Texels(3));
    }

    // A bind after the read must not clear what was drawn, nor lose the clear of the layer nobody read.
    [Fact]
    public void ABindAfterATextureReadLoadsTheClearOnce()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig).DrawEveryLayer().FillHtile(0, Layers, 0);
        var sampled = scene.Sample(2, throughHtile: true);
        scene.DrawCorner(2).DrawCorner(3).Submit();
        Assert.All(sampled(), static value => Assert.Equal(Clear, value));
        Assert.Equal((Pixels - 64, 0, 64), scene.Texels(2));
        Assert.Equal((Pixels - 64, 0, 64), scene.Texels(3));
    }

    // 84f5fb3df: the stencil field of the fill (bits 9:8) says whether the stencil reads as cleared, and a pass that leaves the
    // stencil alone leaves that clear to the first one that uses it.
    [Theory]
    [InlineData(0u, false, StencilClear)]
    [InlineData(0u, true, StencilClear)]
    [InlineData(0x300u, false, StencilDrawn)]
    [InlineData(0xFFFFFFF0u, true, StencilDrawn)]
    public void TheStencilOfAnHtileFillIsLoadedByTheFirstPassThatUsesIt(uint word, bool depthOnlyPassFirst, byte expected)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig, stencil: true);
        DrawStencil(scene, 0);
        scene.FillHtile(0, 1, word);
        if (depthOnlyPassFirst)
        {
            scene.DrawCorner(0);
        }

        // Tests the stencil and writes none of it.
        TestStencil(scene, 0);
        TestStencil(scene, 0);
        scene.Submit();
        Assert.Equal(Pixels, scene.Stencils(0, expected));
        Assert.Equal((Pixels - 64, 0, 64), scene.Texels(0));
    }

    // The stencil clear of one layer's words is that layer's.
    [Fact]
    public void TheStencilClearOfALayerLeavesTheOthers()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig, stencil: true);
        for (var layer = 3u; layer-- > 0;)
        {
            DrawStencil(scene, layer);
        }

        scene.FillHtile(1, 1, 0);
        for (var layer = 0u; layer < 3; layer++)
        {
            TestStencil(scene, layer);
        }

        scene.Submit();
        Assert.Equal(Pixels, scene.Stencils(0, StencilDrawn));
        Assert.Equal(Pixels, scene.Stencils(1, StencilClear));
        Assert.Equal(Pixels, scene.Stencils(2, StencilDrawn));
    }

    // An HTile that holds no stencil (DB_STENCIL_INFO.TILE_STENCIL_DISABLE) says nothing about it.
    [Fact]
    public void AnHtileWithoutStencilLeavesTheStencilAlone()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig, stencil: true) { };
        DrawStencil(scene, 0, tileStencil: false);
        scene.FillHtile(0, 1, 0);
        TestStencil(scene, 0, tileStencil: false);
        scene.Submit();
        Assert.Equal(Pixels, scene.Stencils(0, StencilDrawn));
        Assert.Equal((Pixels - 64, 0, 64), scene.Texels(0));
    }

    private static void DrawStencil(Scene scene, uint layer, bool tileStencil = true)
    {
        var state = StencilState(scene, layer, tileStencil);
        DepthSceneTests.SetStencil(state, new StencilFace(0, 4, 0, OpValue: StencilDrawn));
        scene.Draw(state, scene.Depth.Full(Drawn, 1, 0, 0));
    }

    private static void TestStencil(Scene scene, uint layer, bool tileStencil = true)
    {
        var state = StencilState(scene, layer, tileStencil);
        DepthSceneTests.SetStencil(state, new StencilFace(0, 0, 0, Write: 0));
        scene.Draw(state, scene.CornerMesh());
    }

    private static SceneState StencilState(Scene scene, uint layer, bool tileStencil)
    {
        var state = scene.State(layer, layer).DepthControl(true, true, CompareFunc.Always, stencil: true);
        if (!tileStencil)
        {
            state.Context[Cx.DbStencilInfo] |= 1u << 29;
        }

        return state;
    }
}
