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
        Assert.Equal([(byte)0xFF], rig.Read(mask, MaskBytes).Distinct());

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
        Assert.Equal([mask], rig.Read(tiles, MaskBytes).Distinct());
        Assert.Empty(rig.Fatals);
    }

    // The guest zeroes the mask between two shaders that read it, and the target is bound after both. Every one of them sees
    // the mask as it was at its place in the stream: Unreal's decal pass reads the masks the next frame's clear zeroes.
    [Theory]
    [InlineData(MaskStore.ComputeFill, 128u)]
    [InlineData(MaskStore.ComputeFill, Tall)]
    [InlineData(MaskStore.DmaFill, 128u)]
    [InlineData(MaskStore.DmaFill, Tall)]
    public void AMaskIsZeroedAndConsumedInTheOrderOfTheShadersThatReadIt(MaskStore store, uint height)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var bytes = MaskBytesOf(height);
        var (target, mask) = Surface(rig, mask: 0x00, height);
        var seen = rig.Memory.Allocate(3 * (ulong)bytes, 0x10000);
        rig.Submit(rig.DrawMesh(new ScenePm4(), State(target, mask, height: height), SceneDraws.Quad(0.5f, 1, 0, 0, 1)));

        var pm4 = new ScenePm4();
        Copy(rig, pm4, mask, seen, bytes);
        Zero(rig, pm4, store, mask, bytes);
        Copy(rig, pm4, mask, seen + (ulong)bytes, bytes);
        var second = State(target, mask, height: height).ScreenScissor(64, 64, 64 + Drawn, 64 + Drawn);
        rig.DrawMesh(pm4, second, SceneDraws.Quad(0.5f, 1, 0, 0, 1));
        Copy(rig, pm4, mask, seen + (2 * (ulong)bytes), bytes);
        rig.Submit(pm4);

        Assert.Empty(rig.Fatals);
        var reads = Enumerable.Range(0, 3).Select(read =>
            Convert.ToHexString(rig.Read(seen + (ulong)(read * bytes), bytes).Distinct().ToArray()));
        Assert.Equal("FF 00 FF", string.Join(' ', reads));
        // A known fill is not waited for.
        Assert.Equal((0, 0), (rig.Host.ImageCache.TakeCmaskUnsettled(), rig.Host.ImageCache.TakeCmaskWaits()));
        Assert.Equal((Drawn * Drawn, (int)(Size * height) - (Drawn * Drawn), 0), Count(rig, target, height));
    }

    // A mask written before any target has named it: nothing kept what the fill left, so the first bind waits for it once.
    [Theory]
    [InlineData(MaskStore.ComputeFill)]
    [InlineData(MaskStore.DmaFill)]
    [InlineData(MaskStore.Copy)]
    public void AMaskZeroedBeforeItsTargetWasEverBoundClearsIt(MaskStore store)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var (target, mask) = Surface(rig, mask: 0xFF);
        var pm4 = new ScenePm4();
        Zero(rig, pm4, store, mask, MaskBytes);
        rig.DrawMesh(pm4, State(target, mask), SceneDraws.Quad(0.5f, 1, 0, 0, 1));
        rig.Submit(pm4);

        Assert.Empty(rig.Fatals);
        Assert.Equal((Drawn * Drawn, (int)(Size * Size) - (Drawn * Drawn), 0), Count(rig, target));
        Assert.Equal([(byte)0xFF], rig.Read(mask, MaskBytes).Distinct());
    }

    // Unreal's decal buffers: one fill zeroes three masks laid side by side, and the targets bind one after another while
    // it is in flight. Binding the first marks its own mask alone.
    [Theory]
    [InlineData(MaskStore.ComputeFill)]
    [InlineData(MaskStore.DmaFill)]
    public void OneFillOverTheMasksOfThreeTargetsClearsEachOfThem(MaskStore store)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var masks = rig.Memory.Allocate(3 * MaskBytes, 0x1000);
        rig.Memory.Write(masks, Enumerable.Repeat((byte)0xFF, 3 * MaskBytes).ToArray());
        var targets = Enumerable.Range(0, 3).Select(_ => Surface(rig, 0xFF).Target).ToArray();
        for (var frame = 0; frame < 3; frame++)
        {
            var pm4 = new ScenePm4();
            Zero(rig, pm4, store, masks, 3 * MaskBytes);
            for (var index = 0; index < 3; index++)
            {
                rig.DrawMesh(pm4, State(targets[index], masks + (ulong)(index * MaskBytes)), SceneDraws.Quad(0.5f, 1, 0, 0, 1));
                // The next bind of a target finds it drawn.
                var again = State(targets[index], masks + (ulong)(index * MaskBytes)).ScreenScissor(64, 64, 64 + Drawn, 64 + Drawn);
                rig.DrawMesh(pm4, again, SceneDraws.Quad(0.5f, 1, 0, 0, 1));
            }

            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            Assert.All(targets, target =>
                Assert.Equal((2 * Drawn * Drawn, (int)(Size * Size) - (2 * Drawn * Drawn), 0), Count(rig, target)));
        }
    }

    // Work the host does not know as a fill, or a store the CPU lands when the submission completes, zeroes the mask of a
    // target in use every frame. Each frame's first bind finds the clear, and no later one erases what was drawn since.
    [Theory]
    [InlineData(MaskStore.Copy, true)]
    [InlineData(MaskStore.WriteData, true)]
    [InlineData(MaskStore.WriteData, false)]
    public void AMaskZeroedEveryFrameByAnyStoreClearsItsTargetEveryFrame(MaskStore store, bool gpuLabels)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.GpuTimedLabels = gpuLabels;
        var (target, mask) = Surface(rig, mask: 0x00);
        rig.Submit(rig.DrawMesh(new ScenePm4(), State(target, mask).ScreenScissor(96, 96, 128, 128), SceneDraws.Quad(0.5f, 1, 0, 0, 1)));
        for (var frame = 0; frame < 3; frame++)
        {
            var pm4 = new ScenePm4();
            Zero(rig, pm4, store, mask, MaskBytes);
            rig.DrawMesh(pm4, State(target, mask), SceneDraws.Quad(0.5f, 1, 0, 0, 1));
            rig.Submit(pm4);
            rig.Submit(rig.DrawMesh(new ScenePm4(), State(target, mask).ScreenScissor(64, 64, 64 + Drawn, 64 + Drawn), SceneDraws.Quad(0.5f, 1, 0, 0, 1)));

            Assert.Empty(rig.Fatals);
            Assert.Equal((2 * Drawn * Drawn, (int)(Size * Size) - (2 * Drawn * Drawn), 0), Count(rig, target));
            Assert.Equal([(byte)0xFF], rig.Read(mask, MaskBytes).Distinct());
        }

        Assert.Equal((0, 0), (rig.Host.ImageCache.TakeCmaskUnsettled(), rig.Host.ImageCache.TakeCmaskClearsDropped()));
    }

    // An image lies exactly over the mask (a target the guest used there before). The mask's fill must reach guest memory,
    // not become a clear of that image: the clear would come again at every bind.
    [Theory]
    [InlineData(MaskStore.ComputeFill)]
    [InlineData(MaskStore.DmaFill)]
    public void AMaskUnderAnImageIsStillAMask(MaskStore store)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var (target, mask) = Surface(rig, mask: 0x00);
        rig.Submit(rig.DrawMesh(new ScenePm4(), State(target, mask), SceneDraws.Quad(0.5f, 1, 0, 0, 1)));
        var pm4 = new ScenePm4();
        // A linear row is 256 bytes, so this image is as large as the mask.
        var over = new SceneState(64, 16).ColorTarget(0, mask, 64, 16);
        rig.DrawMesh(pm4, over, SceneDraws.Quad(0.5f, 1, 0, 0, 1));
        Zero(rig, pm4, store, mask, MaskBytes);
        rig.DrawMesh(pm4, State(target, mask), SceneDraws.Quad(0.5f, 1, 0, 0, 1));
        rig.DrawMesh(pm4, State(target, mask).ScreenScissor(64, 64, 64 + Drawn, 64 + Drawn), SceneDraws.Quad(0.5f, 1, 0, 0, 1));
        rig.Submit(pm4);

        Assert.Empty(rig.Fatals);
        Assert.Equal((2 * Drawn * Drawn, (int)(Size * Size) - (2 * Drawn * Drawn), 0), Count(rig, target));
        Assert.Equal([(byte)0xFF], rig.Read(mask, MaskBytes).Distinct());
    }

    // CB_COLOR_CONTROL.MODE = CB_ELIMINATE_FAST_CLEAR: the draw writes the clear colour into every cleared tile and nothing
    // of its own. An integer target takes the register's value as an integer.
    [Theory]
    [InlineData(10u, 0u)]
    [InlineData(4u, 4u)]
    [InlineData(4u, 5u)]
    public void AnEliminateFastClearDrawWritesTheClearColour(uint format, uint numberType)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var (target, mask) = Surface(rig, mask: 0x00);
        var state = State(target, mask);
        state.Context[Cx.CbColor0Info] = (state.Context[Cx.CbColor0Info] & ~((0x1Fu << 2) | (7u << 8))) | (format << 2) | (numberType << 8);
        state.Context[Cx.CbColorControl] = (2u << 4) | (0xCCu << 16);
        rig.Submit(rig.DrawMesh(new ScenePm4(), state, SceneDraws.Quad(0.5f, 1, 0, 0, 1)));

        Assert.Empty(rig.Fatals);
        Assert.Equal((0, (int)(Size * Size), 0), Count(rig, target));
        Assert.Equal([(byte)0xFF], rig.Read(mask, MaskBytes).Distinct());
    }

    // The clear registers hold one packed texel of any format, the upper half of an 8-byte one in the second word. A velocity
    // target is cleared to -10000 in red, which says that nothing was drawn there.
    [Theory]
    [InlineData(5u, 7u, 0x0000F0E2u, 0u)]
    [InlineData(5u, 5u, 0x0001FFFEu, 0u)]
    [InlineData(6u, 7u, 0x781F_03C0u, 0u)]
    [InlineData(12u, 7u, 0xBC003C00u, 0x3C003800u)]
    [InlineData(12u, 4u, 0x00020001u, 0x00040003u)]
    public void AClearColourOfAnyFormatReachesTheTiles(uint format, uint numberType, uint word0, uint word1)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var wide = format == 12;
        var (target, mask) = Surface(rig, mask: 0x00, wide ? 2 * Size : Size);
        var state = State(target, mask);
        state.Context[Cx.CbColor0Info] = (state.Context[Cx.CbColor0Info] & ~((0x1Fu << 2) | (7u << 8))) | (format << 2) | (numberType << 8);
        state.Context[Cx.CbColor0ClearWord0] = word0;
        state.Context[Cx.CbColor0ClearWord1] = word1;
        state.Context[Cx.CbColorControl] = (2u << 4) | (0xCCu << 16);
        rig.Submit(rig.DrawMesh(new ScenePm4(), state, SceneDraws.Quad(0.5f, 1, 0, 0, 1)));

        Assert.Empty(rig.Fatals);
        Assert.Equal([(byte)0xFF], rig.Read(mask, MaskBytes).Distinct());
        if (wide)
        {
            Assert.Equal([((ulong)word1 << 32) | word0], rig.Read<ulong>(target, (int)(Size * Size)).Distinct());
        }
        else
        {
            Assert.Equal([word0], rig.Read<uint>(target, (int)(Size * Size)).Distinct());
        }
    }

    /// <summary>What writes a mask.</summary>
    public enum MaskStore
    {
        /// <summary>A compute shader that stores zero everywhere.</summary>
        ComputeFill,

        /// <summary>A DMA_DATA packet with an immediate source.</summary>
        DmaFill,

        /// <summary>A compute shader that copies zeros from a buffer.</summary>
        Copy,

        /// <summary>A WRITE_DATA packet, which the CPU may store when its submission completes.</summary>
        WriteData,
    }

    // 128 x 3072 texels are six mask blocks of 1024 x 512, more than a packet's fill.
    private const uint Tall = 3072;

    private static int MaskBytesOf(uint height) => (int)((height + 511) / 512) * MaskBytes;

    // AGC's constant fill, which the host knows as one: 64-thread groups, thread g stores zero in record g of the V# in
    // s[0:3] (group id X is s8).
    private static readonly uint[] ZeroWords =
    [
        0xD7460001, 0x04010C08,    // v_lshl_add_u32 v1, s8, 6, v0
        0x7E040280,                // v_mov_b32_e32 v2, 0
        0xE0102000, 0x80000201,    // buffer_store_format_x v2, v1, s[0:3], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    // Thread g copies record g of the V# in s[0:3] to record g of the one in s[4:7].
    private static readonly uint[] CopyWords =
    [
        0x8F098608,                // s_lshl_b32 s9, s8, 6
        0x4A020009,                // v_add_nc_u32_e32 v1, s9, v0
        0xE0302000, 0x80000201,    // buffer_load_dword v2, v1, s[0:3], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xE0702000, 0x80010201,    // buffer_store_dword v2, v1, s[4:7], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    private static uint[] Words(ulong address, int bytes) => Descriptors.Buffer(address, 4, (uint)bytes / 4, 20);

    private static void Copy(SceneRig rig, ScenePm4 pm4, ulong source, ulong destination, int bytes) =>
        rig.Dispatch(pm4, CopyWords, [.. Words(source, bytes), .. Words(destination, bytes)], (uint)bytes / 256);

    private static void Zero(SceneRig rig, ScenePm4 pm4, MaskStore store, ulong mask, int bytes)
    {
        switch (store)
        {
            case MaskStore.ComputeFill:
                rig.Dispatch(pm4, ZeroWords, [.. Words(mask, bytes), 0, 0, 0, 0], (uint)bytes / 256);
                break;
            case MaskStore.DmaFill:
                pm4.Packet(0x50, 2u << 29, 0u, 0u, (uint)mask, (uint)(mask >> 32), (uint)bytes);
                break;
            case MaskStore.WriteData:
                pm4.Packet(ScenePm4.OpWriteData, [1u << 8, (uint)mask, (uint)(mask >> 32), .. new uint[bytes / 4]]);
                break;
            default:
                Copy(rig, pm4, rig.Memory.Allocate((ulong)bytes, 0x1000), mask, bytes);
                break;
        }
    }

    private static (ulong Target, ulong Mask) Surface(SceneRig rig, byte mask, uint height = Size)
    {
        var surface = SurfaceBytes * (int)(height / Size);
        var target = rig.Memory.Allocate((ulong)surface, 0x10000);
        var stale = new byte[surface];
        Array.Fill(stale, (byte)0x55);
        rig.Memory.Write(target, stale);
        var bytes = new byte[MaskBytesOf(height)];
        var tiles = rig.Memory.Allocate((ulong)bytes.Length, 0x1000);
        Array.Fill(bytes, mask);
        rig.Memory.Write(tiles, bytes);
        return (target, tiles);
    }

    private static SceneState State(ulong target, ulong mask, bool fastClear = true, uint height = Size)
    {
        var state = new SceneState(Size, height).ColorTarget(0, target, Size, height, tileMode: RenderTargetTiles)
            .ScreenScissor(0, 0, Drawn, Drawn);
        state.Context[Cx.CbColor0Info] |= fastClear ? 1u << 13 : 0u;
        state.Context[Cx.CbColor0Cmask] = (uint)(mask >> 8);
        state.Context[Cx.CbColor0CmaskBaseExt] = (uint)(mask >> 40);
        state.Context[Cx.CbColor0ClearWord0] = ClearWord;
        return state;
    }

    private static (int Drawn, int Cleared, int Stale) Count(SceneRig rig, ulong target, uint height = Size)
    {
        var texels = rig.Read<uint>(target, SurfaceBytes / 4 * (int)(height / Size));
        return (texels.Count(texel => texel == Red), texels.Count(texel => texel == ClearWord), texels.Count(texel => texel == Stale));
    }
}
