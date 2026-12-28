// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The groups of a program that polls what an earlier group stores run at most as many at a time as the GPU has cores
/// (MetalRenderHost.WaitingGroups.cs): two on a core, and the one that is polled for can stand still. That such dispatches do
/// not run beside each other either is in DispatchOrderSceneTests.
/// </summary>
public sealed class WaitingGroupsSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint ThreadDimensions = 0x21;

    [Theory]
    [InlineData(53u, 1u, 1u)]
    [InlineData(1u, 53u, 1u)]
    [InlineData(3u, 2u, 23u)]
    [InlineData(5u, 7u, 3u)]
    [InlineData(4u, 1u, 1u)]
    [InlineData(1000u, 1u, 1u)]
    public void NoMoreGroupsThatWaitRunAtATimeThanTheGpuHasCores(uint x, uint y, uint z)
    {
        foreach (var (counted, threads) in new[] { (false, false), (false, true), (true, false), (true, true) })
        {
            using var rig = CreateRig();
            if (rig is null) return;
            var cores = rig.Host.WaitingGroupsAtOnce;
            Assert.NotEqual(0u, cores);
            var scene = new WaitingGroupsScene(rig, x, y, z);
            var (countX, initiator) = threads ? (x * 64, ThreadDimensions) : (x, 1u);
            var pm4 = new ScenePm4();
            if (counted)
            {
                var record = rig.Memory.Upload<uint>([1u, 1u, 1u, 0u], 256);
                IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, record, countX, y, z);
                scene.Setup(pm4.Event(ScenePm4.EventCsPartialFlush)).DispatchIndirect(record, initiator);
            }
            else
            {
                scene.Setup(pm4).DispatchDirect(countX, y, z, initiator);
            }

            rig.Submit(pm4);
            scene.AssertEachGroupRan(1);

            // The GPU has 64 batches for counts only it knows: a dispatch that needs more gets larger ones, and is reported.
            var plan = MetalRenderHost.PlanWaitingBatches(x, y, z, cores,
                counted ? MetalRenderHost.CountedWaitingBatches : MetalRenderHost.MaxWaitingBatches);
            var most = Math.Max(cores, plan.Size);
            Output.WriteLine($"counted={counted} threads={threads}: {scene.MostAtOnce} at a time, allowed {most}, {plan.Count} batches");
            Assert.InRange(scene.MostAtOnce, 1u, most);
            Assert.Equal(plan.Size > cores ? 1 : 0, rig.Host.CrowdedDispatches);
        }
    }

    /// <summary>What the batches are for: left alone, more groups run at a time than the GPU has cores. A GPU that does not do
    /// so needs none.</summary>
    [Fact]
    public void WithoutBatchesMoreGroupsRunAtATime()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var cores = rig.Host.WaitingGroupsAtOnce;
        rig.Host.WaitingGroupsAtOnce = 0;
        var scene = new WaitingGroupsScene(rig, 200, 1, 1);
        rig.Submit(scene.Setup(new ScenePm4()).DispatchDirect(200, 1, 1));
        Output.WriteLine($"{scene.MostAtOnce} at a time on {cores} cores");
        Assert.True(scene.MostAtOnce > cores, $"{scene.MostAtOnce} groups at a time on {cores} cores");
    }

    /// <summary>The batches hold every group once, none of them more than is allowed, however the dispatch is shaped.</summary>
    [Theory]
    [InlineData(10u, 64u)]
    [InlineData(7u, 1024u)]
    [InlineData(1u, 64u)]
    [InlineData(0u, 64u)]
    public void TheBatchesCoverTheDispatch(uint atOnce, uint most)
    {
        uint[] sizes = [1, 2, 7, 10, 11, 20, 63, 64, 65, 641];
        foreach (var x in sizes)
        foreach (var y in sizes)
        foreach (var z in new uint[] { 1, 3, 12, 90 })
        {
            var plan = MetalRenderHost.PlanWaitingBatches(x, y, z, atOnce, most);
            Assert.InRange(plan.Count, 1u, most);
            var groups = 0ul;
            (uint X, uint Y, uint Z) end = default;
            var starts = new HashSet<(uint, uint, uint)>();
            for (var index = 0u; index < plan.Count; index++)
            {
                var (from, part) = (plan.Base(index, x, y, z), plan.Groups(index, x, y, z));
                Assert.True(starts.Add(from));
                Assert.True(part.X != 0 && part.Y != 0 && part.Z != 0);
                Assert.True(from.X + part.X <= x && from.Y + part.Y <= y && from.Z + part.Z <= z);
                Assert.True(plan.Count == 1 || part.X * part.Y * part.Z <= plan.Size);
                groups += (ulong)part.X * part.Y * part.Z;
                end = (Math.Max(end.X, from.X + part.X), Math.Max(end.Y, from.Y + part.Y), Math.Max(end.Z, from.Z + part.Z));
            }

            Assert.Equal(((ulong)x * y * z, (x, y, z)), (groups, end));
            var longest = Math.Max(x, Math.Max(y, z));
            var lines = (ulong)x * y * z / longest;
            if (atOnce != 0 && ((longest - 1) / atOnce + 1) * lines <= most)
            {
                Assert.True((plan.Count == 1 ? groups : plan.Size) <= atOnce, $"{x}x{y}x{z}: {plan}");
            }
        }
    }
}
