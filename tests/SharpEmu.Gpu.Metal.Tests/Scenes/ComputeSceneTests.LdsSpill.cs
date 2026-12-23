// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// Programs that declare more LDS than Metal's 32 KB of threadgroup memory: their LDS is a slot of a device buffer
// (LocalDataShareSpill), and a dispatch of more groups than slots runs in chunks.
public sealed partial class ComputeSceneTests
{
    private const uint SpilledLdsBytes = 0xF400;
    private const uint Wave32Initiator = 0x8001;

    private static void AssertGroupSums(uint[] values, uint[] sums)
    {
        for (var group = 0; group < sums.Length; group++)
        {
            var expected = 0u;
            for (var index = 0; index < 256; index++) expected += values[(group * 256) + index];
            Assert.True(expected == sums[group], $"group {group}: {sums[group]} instead of {expected}");
        }
    }

    private static uint[] RandomWords(uint count)
    {
        var random = new Random(11);
        return Enumerable.Range(0, (int)count).Select(_ => (uint)random.Next(0, 1 << 20)).ToArray();
    }

    /// <summary>More groups than slots, over the low and the high end of a slot, on a serial and on a concurrent encoder.</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void SpilledLdsHoldsEachGroupsOwnDataAcrossChunks(bool high, bool concurrentEncoder)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint groups = (LocalDataShareSpill.MaxSlots * 2) + 77;
        var values = RandomWords(groups * 256);
        var input = rig.Memory.Upload<uint>(values);
        var output = Fill(rig, groups, 0xFFFFFFFF);
        // A marked dispatch makes the host open concurrent compute encoders from then on.
        rig.Host.NextDispatchMayOverlap = concurrentEncoder;
        var pm4 = Setup(rig, new ScenePm4(), high ? ComputeScenePrograms.LdsReduceHigh : ComputeScenePrograms.LdsReduce,
                [.. Vsharp(input, 4, groups * 256), .. Vsharp(output, 4, groups)], 256, ldsBytes: SpilledLdsBytes)
            .DispatchDirect(groups, 1, 1);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        AssertGroupSums(values, rig.Read<uint>(output, (int)groups));
    }

    /// <summary>Two dispatches of one submission use the same slots, one after the other.</summary>
    [Fact]
    public void ConsecutiveSpilledDispatchesDoNotShareASlotAtOnce()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint groups = 300;
        var pm4 = new ScenePm4();
        var expected = new List<(uint[] Values, ulong Output)>();
        rig.Host.NextDispatchMayOverlap = true;
        for (var dispatch = 0; dispatch < 4; dispatch++)
        {
            var values = RandomWords(groups * 256).Select(value => value + (uint)dispatch).ToArray();
            var output = Fill(rig, groups, 0xFFFFFFFF);
            Setup(rig, pm4, ComputeScenePrograms.LdsReduceHigh,
                    [.. Vsharp(rig.Memory.Upload<uint>(values), 4, groups * 256), .. Vsharp(output, 4, groups)], 256, ldsBytes: SpilledLdsBytes)
                .DispatchDirect(groups, 1, 1);
            expected.Add((values, output));
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        foreach (var (values, output) in expected) AssertGroupSums(values, rig.Read<uint>(output, (int)groups));
    }

    [Theory]
    [InlineData(2u)]
    [InlineData(LocalDataShareSpill.MaxSlots + 88)]
    public void SpilledLdsAtomicsAreSharedInAGroupAndPrivateBetweenGroups(uint groups)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var results = Fill(rig, groups * 8, 0xFFFFFFFF);
        var returned = Fill(rig, groups * 256, 0xFFFFFFFF);
        var pm4 = Setup(rig, new ScenePm4(), ComputeScenePrograms.LdsAtomics,
                [.. Vsharp(results, 4, groups * 8), .. Vsharp(returned, 4, groups * 256)], 256, ldsBytes: SpilledLdsBytes)
            .DispatchDirect(groups, 1, 1);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var words = rig.Read<uint>(results, (int)(groups * 8));
        var rtn = rig.Read<uint>(returned, (int)(groups * 256));
        for (var group = 0; group < groups; group++)
        {
            Assert.Equal(new[] { 256u, 255u, 7u, 256u, 0u, 0xFFFFFFFFu, IncExpected(0, 256) }, words.Skip(group * 8).Take(7));
            Assert.Equal(Enumerable.Range(0, 256).Select(i => (uint)i), rtn.Skip(group * 256).Take(256).OrderBy(v => v));
        }
    }

    /// <summary>A wave's LDS accesses keep their order without S_BARRIER, for one wave64 (two simdgroups) and a wave32.</summary>
    [Theory]
    [InlineData(64u, 33u, 1u)]
    [InlineData(32u, 17u, Wave32Initiator)]
    [InlineData(128u, 33u, 1u)]
    public void AWaveReadsWhatItsOtherLanesWroteToSpilledLds(uint threads, uint partner, uint initiator)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint groups = LocalDataShareSpill.MaxSlots + 60;
        var output = Fill(rig, groups * threads * 2, 0xFFFFFFFF);
        var pm4 = Setup(rig, new ScenePm4(), ComputeScenePrograms.LdsWaveExchangeHigh,
                [.. Vsharp(output, 8, groups * threads), threads, partner], threads, ldsBytes: SpilledLdsBytes)
            .DispatchDirect(groups, 1, 1, initiator);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var records = rig.Read<uint>(output, (int)(groups * threads * 2));
        for (var id = 0u; id < groups * threads; id++)
        {
            Assert.True(records[id * 2] == (id ^ partner) && records[(id * 2) + 1] == id,
                $"thread {id}: {records[id * 2]} and {records[(id * 2) + 1]} instead of {id ^ partner} and {id}");
        }
    }

    /// <summary>The IDs a chunked dispatch's threads see are the guest's: whole planes, whole rows and runs of a row.</summary>
    [Theory]
    [InlineData(nameof(ComputeScenePrograms.MultiDimXYZ), 4u, 4u, 4u, 2u, 9u, 8u, 9u, true, true)]
    [InlineData(nameof(ComputeScenePrograms.MultiDimXYZ), 4u, 4u, 4u, 2u, 60u, 10u, 2u, true, true)]
    [InlineData(nameof(ComputeScenePrograms.MultiDimX), 64u, 1u, 1u, 0u, 1100u, 1u, 1u, false, false)]
    public void ASpilledProgramSeesTheGuestsGroupIdsInEveryChunk(string program, uint tx, uint ty, uint tz, uint comps, uint gx,
        uint gy, uint gz, bool enableY, bool enableZ)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        Assert.True(LocalDataShareSpill.ChunkCount(gx, gy, gz, LocalDataShareSpill.MaxSlots) > 1);
        uint totalX = gx * tx, totalY = gy * ty, totalZ = gz * tz;
        var total = totalX * totalY * totalZ;
        var output = Fill(rig, total * 2, 0xFFFFFFFF);
        var pm4 = Setup(rig, new ScenePm4(), Program(program),
                [.. Vsharp(output, 8, total), totalX, totalY, tx, ty, tz], tx, ty, tz, enableY, enableZ, comps, SpilledLdsBytes)
            .DispatchDirect(gx, gy, gz);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var records = rig.Read<uint>(output, (int)(total * 2));
        for (uint z = 0; z < totalZ; z++)
        for (uint y = 0; y < totalY; y++)
        for (uint x = 0; x < totalX; x++)
        {
            var index = ((z * totalY) + y) * totalX + x;
            var expected = MultiDimExpected(x, y, z, tx, ty, tz, enableY, enableZ);
            Assert.True(expected == (records[index * 2], records[(index * 2) + 1]),
                $"thread ({x},{y},{z}): 0x{records[index * 2]:X8} 0x{records[(index * 2) + 1]:X8} instead of {expected}");
        }
    }

    /// <summary>The counts of an indirect dispatch, written by the CPU or by a dispatch of the same submission.</summary>
    [Theory]
    [InlineData(3u, false)]
    [InlineData(3u, true)]
    [InlineData(LocalDataShareSpill.MaxSlots + 9, true)]
    [InlineData(0u, true)]
    public void AnIndirectDispatchOfASpilledProgramRunsItsGroups(uint groups, bool gpuWritten)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint maxGroups = LocalDataShareSpill.MaxSlots + 16;
        var arguments = rig.Memory.Upload<uint>(gpuWritten ? [1u, 1u, 1u, 0u] : [groups, 1u, 1u, 0u], 256);
        var values = RandomWords(maxGroups * 256);
        var input = rig.Memory.Upload<uint>(values);
        var output = Fill(rig, maxGroups, 0xFFFFFFFF);
        var pm4 = new ScenePm4();
        if (gpuWritten) IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, arguments, groups, 1, 1);
        Setup(rig, CsFlush(pm4), ComputeScenePrograms.LdsReduceHigh,
                [.. Vsharp(input, 4, maxGroups * 256), .. Vsharp(output, 4, maxGroups)], 256, ldsBytes: SpilledLdsBytes)
            .DispatchIndirect(arguments);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var sums = rig.Read<uint>(output, (int)maxGroups);
        AssertGroupSums(values, sums[..(int)groups]);
        Assert.All(sums[(int)groups..], sum => Assert.Equal(0xFFFFFFFFu, sum));
    }
}
