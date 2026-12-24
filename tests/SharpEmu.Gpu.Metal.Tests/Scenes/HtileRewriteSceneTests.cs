// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// AGC's masked HTile fill (HtileMaskedFillDetector; upstream IRenderHost.ClearRewrittenHtile): Ghost of Yotei's own kernel,
/// dispatched over the HTile of a rendered depth surface. It keeps some bits of every word and zeroes the rest, the ZMask
/// among them, so the surface reads as its clear depth. The kernel's own store into the words must not end that clear.
/// </summary>
public sealed class HtileRewriteSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const int Size = 64;
    private const float Clear = 0.25f;
    private const float Drawn = 0.5f;
    private const uint KeptBits = 0x3F0;

    // The code of cs 0xB25B01FF1361E795 (HtileMaskedFillDetectorTests.YoteiHtileFill): s[0:3] the words, s[4:7] set,
    // s[8:11] keep, s12 the group.
    private static readonly uint[] MaskedFill =
    [
        0xD7460004, 0x04010C0C, 0xE00C2000, 0x80000004, 0xBF8C3F70,
        0xD7710000, 0x00120008, 0xD7710001, 0x00160209, 0xD7710002, 0x001A040A, 0xD7710003, 0x001E060B,
        0xE01C2000, 0x80000004, 0xBF810000,
    ];

    private sealed class Scene
    {
        private readonly SceneRig _rig;
        private readonly ulong _htile;
        private readonly uint _records = (uint)(HtileAddressing.SliceSize(Size, Size) / 16);

        public DepthRig Depth { get; }

        public Scene(SceneRig rig)
        {
            _rig = rig;
            Depth = new DepthRig(rig, Size, Size, zFormat: 3, stencil: false);
            _htile = rig.Memory.Allocate(HtileAddressing.SliceSize(Size, Size), 0x8000);
        }

        public SceneState State(CompareFunc compare = CompareFunc.Always)
        {
            var state = Depth.State();
            state.Context[Cx.DbZInfo] |= 1u << 29;
            state.Context[Cx.DbHtileDataBase] = (uint)(_htile >> 8);
            state.Context[0x01E] = (uint)(_htile >> 40);
            state.Context[Cx.DbDepthClear] = SceneState.F(Clear);
            return state.DepthControl(true, true, compare);
        }

        public void Fill(ScenePm4 pm4, bool whole = true) => FillGroups(pm4, (_records / 64) - (whole ? 0u : 1u));

        public void FillGroups(ScenePm4 pm4, uint groups)
        {
            const uint Uint32x4 = 75;
            uint[] userData =
                [.. Descriptors.Buffer(_htile, 16, _records, Uint32x4), 0, 0, 0, 0, KeptBits, KeptBits, KeptBits, KeptBits];
            _rig.Dispatch(pm4, MaskedFill, userData, groups);
        }

        public uint[] Words() => _rig.Read<uint>(_htile, (int)_records * 4);
    }

    // The depth surface as a shader samples it.
    private static Func<float[]> Sample(SceneRig rig, ScenePm4 pm4, ulong depth)
    {
        var target = rig.ColorTarget(Size, Size);
        var copy = new SceneState(Size, Size).ColorTarget(0, target, Size, Size, format: 4, numberType: 7);
        uint[] userData = [.. Descriptors.Texture(depth, 22u, Size, Size, tileMode: 24), .. Descriptors.Sampler()];
        rig.DrawMesh(pm4, copy, SceneDraws.TexturedQuad(), ScenePrograms.SampledTexture, userData);
        return () => rig.ReadImage<float>(target, Size, Size);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ASampleAfterTheMaskedFillReadsTheClearDepth(bool oneStream)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig);
        scene.Depth.Draw(scene.State(), scene.Depth.Full(Drawn, 1, 0, 0));
        var pm4 = scene.Depth.Pm4;
        if (!oneStream)
        {
            rig.Submit(pm4);
            pm4 = new ScenePm4();
        }

        scene.Fill(pm4);
        var sampled = Sample(rig, pm4, scene.Depth.Depth);
        rig.Submit(pm4);

        Assert.Empty(rig.Fatals);
        Assert.All(sampled(), static value => Assert.Equal(Clear, value));
        Assert.All(scene.Words(), static word => Assert.Equal(0u, word & ~KeptBits));
    }

    // The next frame's shadow pass: what it does not draw is the clear depth, and its depth test runs against that.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ABindAfterTheMaskedFillLoadsTheClearDepth(bool oneStream)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig);
        var depth = scene.Depth;
        depth.Draw(scene.State(), depth.Full(Drawn, 1, 0, 0));
        if (!oneStream)
        {
            rig.Submit(depth.Pm4);
        }

        var next = oneStream ? depth.Pm4 : new ScenePm4();
        scene.Fill(next);
        // Nearer than the clear depth on the left half; between the clear and the drawn depth, so hidden, on the right.
        rig.DrawMesh(next, scene.State(CompareFunc.Less), depth.Rect(0.125f, 0, 1, 0, 0, 0, Size / 2, Size));
        rig.DrawMesh(next, scene.State(CompareFunc.Less), depth.Rect(0.375f, 0, 0, 1, Size / 2, 0, Size, Size));
        var sampled = Sample(rig, next, depth.Depth);
        rig.Submit(next);

        Assert.Empty(rig.Fatals);
        var values = sampled();
        for (var index = 0; index < values.Length; index++)
        {
            Assert.Equal(index % Size < Size / 2 ? 0.125f : Clear, values[index]);
        }
    }

    // The fill comes before any bind named the HTile, as in a surface's first frame. Without all of its words zeroed the
    // surface starts as the fill left it, with the depth its memory holds: zero, which hides both rectangles.
    [Theory]
    [InlineData("none", true)]
    [InlineData("whole", true)]
    [InlineData("part", false)]
    public void AFirstBindAfterTheMaskedFillLoadsTheClearDepth(string fill, bool cleared)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig);
        var depth = scene.Depth;
        var next = depth.Pm4;
        if (fill != "none") scene.Fill(next, whole: fill == "whole");
        rig.DrawMesh(next, scene.State(CompareFunc.Less), depth.Rect(0.125f, 0, 1, 0, 0, 0, Size / 2, Size));
        rig.DrawMesh(next, scene.State(CompareFunc.Less), depth.Rect(0.375f, 0, 0, 1, Size / 2, 0, Size, Size));
        var sampled = Sample(rig, next, depth.Depth);
        rig.Submit(next);

        Assert.Empty(rig.Fatals);
        var values = sampled();
        for (var index = 0; index < values.Length; index++)
        {
            Assert.Equal(!cleared ? 0f : index % Size < Size / 2 ? 0.125f : Clear, values[index]);
        }
    }

    // A dispatch of no groups stores nothing, so the clear before it stands.
    [Fact]
    public void ADispatchOfNoGroupsOverTheWordsLeavesTheClear()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig);
        scene.Depth.Draw(scene.State(), scene.Depth.Full(Drawn, 1, 0, 0));
        scene.Fill(scene.Depth.Pm4);
        scene.FillGroups(scene.Depth.Pm4, 0);
        var sampled = Sample(rig, scene.Depth.Pm4, scene.Depth.Depth);
        rig.Submit(scene.Depth.Pm4);

        Assert.Empty(rig.Fatals);
        Assert.All(sampled(), static value => Assert.Equal(Clear, value));
    }

    // One group fewer leaves words as they were: no clear of the surface.
    [Fact]
    public void AMaskedFillOfPartOfTheWordsLeavesTheDepth()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig);
        scene.Depth.Draw(scene.State(), scene.Depth.Full(Drawn, 1, 0, 0));
        scene.Fill(scene.Depth.Pm4, whole: false);
        var sampled = Sample(rig, scene.Depth.Pm4, scene.Depth.Depth);
        rig.Submit(scene.Depth.Pm4);

        Assert.Empty(rig.Fatals);
        Assert.All(sampled(), static value => Assert.Equal(Drawn, value));
    }
}
