// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// A surface of an integer format that is fast-cleared through its DCC keys. An open-world title keeps the nearest see-through
// surface of each pixel in an R32_UINT image and clears it to 0xFFFFFFFF ("nothing here") that way every frame; what the clear
// missed was read as depths, and the depth of field blurred the picture in blocks.
public sealed partial class ComputeSceneTests
{
    private const uint R32Uint = 20;
    private const uint DccSide = 128;          // one 64 KiB block of 4-byte texels
    private const uint DccStored = 8;          // the corner the first dispatch stores into
    private const uint OldTexel = 0x001D001D;

    /// <summary>
    /// The surface holds old memory and its keys hold <paramref name="key"/>; one dispatch stores a corner of it through a
    /// storage binding, a second loads all of it. Returns what the second one saw.
    /// </summary>
    private uint[]? StoreIntoAFastClearedIntegerSurface(byte key, bool integerClears, out long refused)
    {
        refused = 0;
        var saved = LiveSwitches.DccIntegerClears.Value;
        LiveSwitches.DccIntegerClears.SetNow(integerClears ? 1 : 0);
        try
        {
            using var rig = CreateRig();
            if (rig is null) return null;
            var surface = rig.Memory.Allocate(0x10000, 0x10000);
            rig.Memory.Write<uint>(surface, Enumerable.Repeat(OldTexel, 0x4000).ToArray());
            var keys = rig.Memory.Allocate(0x1000, 0x10000);
            rig.Memory.Write(keys, Enumerable.Repeat(key, 0x1000).ToArray());
            var compressed = Descriptors.Texture(surface, R32Uint, DccSide, DccSide, tileMode: 27);
            compressed[6] = (1u << 21) | ((uint)((keys >> 8) & 0xFF) << 24);
            compressed[7] = (uint)(keys >> 16);

            var values = rig.ColorTarget(DccStored, DccStored);
            var pitch = SceneDraws.LinearPitchBytes(DccStored, 4) / 4;
            rig.Memory.Write<uint>(values, Enumerable.Range(0, (int)(pitch * DccStored)).Select(static i => (uint)i).ToArray());
            var seen = rig.ColorTarget(DccSide, DccSide);

            var pm4 = new ScenePm4();
            Copy(rig, pm4, Descriptors.Texture(values, R32Uint, DccStored, DccStored), compressed, DccStored);
            Copy(rig, pm4, compressed, Descriptors.Texture(seen, R32Uint, DccSide, DccSide), DccSide);
            rig.Submit(pm4);

            Assert.Empty(rig.Fatals);
            refused = rig.Host.ImageCache.TakeDccClearsRefused();
            return rig.ReadImage<uint>(seen, DccSide, DccSide);
        }
        finally
        {
            LiveSwitches.DccIntegerClears.SetNow(saved);
        }

        static void Copy(SceneRig rig, ScenePm4 pm4, uint[] source, uint[] destination, uint side)
        {
            var table = rig.Memory.Upload<uint>([.. destination, side, side, side, side], 16);
            Setup(rig, pm4, ComputeScenePrograms.HzbCopy, [.. source, Descriptors.Lo(table), Descriptors.Hi(table)], 8, 8, 1,
                groupIdY: true, threadIdComponents: 1).DispatchDirect(side / 8, side / 8, 1);
            CsFlush(pm4);
        }
    }

    private static uint[] StoredCornerOver(uint background)
    {
        var pitch = SceneDraws.LinearPitchBytes(DccStored, 4) / 4;
        return [.. Enumerable.Range(0, (int)(DccSide * DccSide)).Select(i =>
        {
            var (x, y) = ((uint)i % DccSide, (uint)i / DccSide);
            return x < DccStored && y < DccStored ? (y * pitch) + x : background;
        })];
    }

    [Theory]
    [InlineData((byte)0xC0, 0xFFFFFFFFu)]
    [InlineData((byte)0x00, 0u)]
    public void AStoreIntoAFastClearedIntegerSurfaceLandsOverTheClear(byte key, uint background)
    {
        if (StoreIntoAFastClearedIntegerSurface(key, integerClears: true, out var refused) is not { } seen) return;
        Assert.Equal(StoredCornerOver(background), seen);
        Assert.Equal(0, refused);
    }

    // With the switch off the surface keeps its old memory, and that is counted.
    [Fact]
    public void ARefusedIntegerClearLeavesTheOldMemoryAndIsCounted()
    {
        if (StoreIntoAFastClearedIntegerSurface(0xC0, integerClears: false, out var refused) is not { } seen) return;
        Assert.Equal(StoredCornerOver(OldTexel), seen);
        Assert.True(refused > 0);
    }
}
