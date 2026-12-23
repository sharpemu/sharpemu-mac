// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

public sealed partial class BindlessHeapSceneTests
{
    // image_sample_l dim:2D instead of dim:2D_ARRAY: the same records through another array of set 1.
    private static readonly uint[] PlainTwoDimensionalProgram = Patch(Program, (29, 0xF0900F08));

    // A table is rewritten while commands that read it are pending, so its view takes another run. Another table of the same
    // shape, which its shader reads as plain 2D images, may be used in the same submission: the new run still holds the
    // array layers this table's shader reads.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AForkedViewIsReadThroughItsOwnArrayBesideAnotherTable(bool otherInSubmission)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const int textures = 4;
        var plain = Build(rig, textures, records: 8, tableRecords: 8);
        var layers = Build(rig, textures, records: 8, tableRecords: 8);
        var keys = EightKeys.Select(key => (uint)key << 4).ToArray();
        rig.Memory.Write<uint>(plain.Output + KeyOffset, keys);
        rig.Memory.Write<uint>(layers.Output + KeyOffset, keys);

        float[] Submit(bool withPlain)
        {
            rig.Memory.Write<uint>(layers.Output, new uint[Lanes * 4]);
            var pm4 = new ScenePm4();
            if (withPlain) rig.Dispatch(pm4, PlainTwoDimensionalProgram, [Descriptors.Lo(plain.Block), Descriptors.Hi(plain.Block)], 1, threadsX: Lanes);
            rig.Dispatch(pm4, Program, [Descriptors.Lo(layers.Block), Descriptors.Hi(layers.Block)], 1, threadsX: Lanes);
            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            return rig.Read<float>(layers.Output, Lanes * 4);
        }

        _ = Submit(true);
        var before = Submit(true);
        for (var lane = 0; lane < Lanes; lane++) AssertTexel(before[(lane * 4)..((lane * 4) + 4)], Expected(EightKeys[lane] % textures), $"before, lane {lane}");
        Assert.Equal(2, rig.Host.HeapImageViews.Regions.Count);
        Assert.NotEqual(rig.Host.HeapImageViews.Regions[0].Slots, rig.Host.HeapImageViews.Regions[1].Slots);

        // No submission counts as completed, as when the GPU is a frame behind.
        rig.Host.HeapCompletedSerialForTest = 0;
        WriteRecord(rig, layers, 1, 3);
        var after = Submit(otherInSubmission);

        Assert.Equal(1, rig.Host.HeapForks);
        var nulls = Enumerable.Range(0, Lanes).Count(lane => after.AsSpan(lane * 4, 4).IndexOfAnyExcept(0f) < 0);
        Assert.True(nulls == 0, $"{nulls} of {Lanes} lanes read a null texture after the fork");
        for (var lane = 0; lane < Lanes; lane++)
            AssertTexel(after[(lane * 4)..((lane * 4) + 4)], Expected(EightKeys[lane] == 1 ? 3 : EightKeys[lane] % textures), $"after, lane {lane}");
    }
}
