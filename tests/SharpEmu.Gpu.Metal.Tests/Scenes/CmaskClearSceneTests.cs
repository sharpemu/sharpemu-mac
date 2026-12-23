// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A target the guest clears through its tile mask, as registers and guest memory describe it: CB_COLOR0_INFO.FAST_CLEAR,
/// a CMASK of zeros, no DCC, the colour in CB_COLOR0_CLEAR_WORD0 (MetalImageCache.CmaskClears.cs).
/// </summary>
public sealed class CmaskClearSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 128;
    private const int Drawn = 32;
    private const uint RenderTargetTiles = 27; // 64KB_R_X
    private const int SurfaceBytes = 0x10000;
    private const int MaskBytes = 0x1000;
    private const uint ClearWord = 0xFF804020;
    private const uint Red = 0xFF0000FF;
    private const uint Stale = 0x55555555;

    [Fact]
    public void ATargetWithAMaskOfZerosHoldsItsClearColourWhereNothingWasDrawn()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var (target, mask) = Surface(rig, mask: 0x00);

        rig.Submit(rig.DrawMesh(new ScenePm4(), State(target, mask), SceneDraws.Quad(0.5f, 1, 0, 0, 1)));

        Assert.Equal((Drawn * Drawn, (int)(Size * Size) - (Drawn * Drawn), 0), Count(rig, target));
        Assert.All(rig.Read(mask, MaskBytes), value => Assert.Equal(0xFF, value));

        // The next pass finds the tiles drawn: what the first one left stays.
        var second = State(target, mask).ScreenScissor(64, 64, 64 + Drawn, 64 + Drawn);
        rig.Submit(rig.DrawMesh(new ScenePm4(), second, SceneDraws.Quad(0.5f, 1, 0, 0, 1)));
        Assert.Equal((2 * Drawn * Drawn, (int)(Size * Size) - (2 * Drawn * Drawn), 0), Count(rig, target));

        // The guest clears it again.
        rig.WriteGuest(mask, new byte[MaskBytes]);
        rig.Submit(rig.DrawMesh(new ScenePm4(), State(target, mask), SceneDraws.Quad(0.5f, 1, 0, 0, 1)));
        Assert.Equal((Drawn * Drawn, (int)(Size * Size) - (Drawn * Drawn), 0), Count(rig, target));
        Assert.Empty(rig.Fatals);
    }

    // A mask in use, and a target without FAST_CLEAR: the surface is what its bytes say.
    [Theory]
    [InlineData((byte)0xFF, true)]
    [InlineData((byte)0x00, false)]
    public void ATargetThatIsNotFastClearedKeepsItsBytes(byte mask, bool fastClear)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var (target, tiles) = Surface(rig, mask);

        rig.Submit(rig.DrawMesh(new ScenePm4(), State(target, tiles, fastClear), SceneDraws.Quad(0.5f, 1, 0, 0, 1)));

        Assert.Equal((Drawn * Drawn, 0, (int)(Size * Size) - (Drawn * Drawn)), Count(rig, target));
        Assert.All(rig.Read(tiles, MaskBytes), value => Assert.Equal(mask, value));
        Assert.Empty(rig.Fatals);
    }

    private static (ulong Target, ulong Mask) Surface(SceneRig rig, byte mask)
    {
        var target = rig.Memory.Allocate(SurfaceBytes, 0x10000);
        var stale = new byte[SurfaceBytes];
        Array.Fill(stale, (byte)0x55);
        rig.Memory.Write(target, stale);
        var tiles = rig.Memory.Allocate(MaskBytes, 0x1000);
        var bytes = new byte[MaskBytes];
        Array.Fill(bytes, mask);
        rig.Memory.Write(tiles, bytes);
        return (target, tiles);
    }

    private static SceneState State(ulong target, ulong mask, bool fastClear = true)
    {
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size, tileMode: RenderTargetTiles)
            .ScreenScissor(0, 0, Drawn, Drawn);
        state.Context[Cx.CbColor0Info] |= fastClear ? 1u << 13 : 0u;
        state.Context[Cx.CbColor0Cmask] = (uint)(mask >> 8);
        state.Context[Cx.CbColor0CmaskBaseExt] = (uint)(mask >> 40);
        state.Context[Cx.CbColor0ClearWord0] = ClearWord;
        return state;
    }

    private static (int Drawn, int Cleared, int Stale) Count(SceneRig rig, ulong target)
    {
        var texels = rig.Read<uint>(target, SurfaceBytes / 4);
        return (texels.Count(texel => texel == Red), texels.Count(texel => texel == ClearWord), texels.Count(texel => texel == Stale));
    }
}
