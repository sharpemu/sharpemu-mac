// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Which dispatches of one queue get a barrier between them (DispatchChain.KeepsOverlap, OrderGuestDispatch). Without a
/// guest wait, two dispatches that share a buffer through their descriptors run beside each other
/// (SHARPEMU_DISPATCH_OVERLAP_BUFFERS_APART), unless they are two programs that meet as writer and reader
/// (SHARPEMU_DISPATCH_OVERLAP_PROGRAM_ORDER). A pointer read of what the one before wrote, and everything behind a wait,
/// is ordered: there the words are checked, elsewhere only the barriers, for the guest left the words open.
/// </summary>
public sealed class DispatchOrderSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint Words = 64;
    private readonly int _buffersApart = LiveSwitches.OverlapBuffersApart.Value;
    private readonly int _programOrder = LiveSwitches.OverlapProgramOrder.Value;
    private readonly int _sameProgram = LiveSwitches.OverlapSameProgram.Value;

    // buffer[group * 64 + thread] = s4.
    private static readonly uint[] StoreUserWord =
        [0x8F068605, 0x4A020006, 0x7E040204, 0xE0702000, 0x80000201, 0xBF810000];

    public void Dispose()
    {
        LiveSwitches.OverlapBuffersApart.SetNow(_buffersApart);
        LiveSwitches.OverlapProgramOrder.SetNow(_programOrder);
        LiveSwitches.OverlapSameProgram.SetNow(_sameProgram);
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    public void ADescriptorReadOfWhatTheDispatchBeforeWroteTakesNoBarrierUnlessSwitchedOff(bool apart, bool programOrder)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        LiveSwitches.OverlapBuffersApart.SetNow(apart ? 1 : 0);
        LiveSwitches.OverlapProgramOrder.SetNow(programOrder ? 1 : 0);
        var shared = rig.Memory.Allocate(Words * 4, 256);
        var target = rig.Memory.Allocate(Words * 4, 256);
        var (overlapped, barriers) = Run(rig, word => AddLoad(rig, Store(rig, new ScenePm4(), shared, word), shared, target));

        var ordered = !apart || programOrder;
        Assert.Equal(ordered ? (0, 1) : (1, 0), (overlapped, barriers));
        if (ordered)
        {
            Assert.All(rig.Read<uint>(target, 1), word => Assert.Equal(SecondWord, word));
        }
    }

    [Fact]
    public void AGuestWaitBetweenThemOrdersThem()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        LiveSwitches.OverlapBuffersApart.SetNow(1);
        var shared = rig.Memory.Allocate(Words * 4, 256);
        var target = rig.Memory.Allocate(Words * 4, 256);
        var (overlapped, barriers) = Run(rig,
            word => AddLoad(rig, Store(rig, new ScenePm4(), shared, word).Event(ScenePm4.EventCsPartialFlush), shared, target));

        Assert.Equal(0, overlapped);
        Assert.True(barriers >= 1, $"barriers={barriers}");
        Assert.Equal(SecondWord, rig.Read<uint>(target, 1)[0]);
    }

    // 565323eee: such a reader ran beside the dispatch that writes what its pointer names, and stored the bytes from before it.
    [Fact]
    public void APointerReadOfWhatTheDispatchBeforeWroteIsAlwaysOrdered()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        LiveSwitches.OverlapBuffersApart.SetNow(1);
        var shared = rig.Memory.Allocate(Words * 4, 256);
        var target = rig.Memory.Allocate(16, 256);
        var (overlapped, barriers) = Run(rig, word => rig.Dispatch(Store(rig, new ScenePm4(), shared, word),
            ComputeScenePrograms.ScalarLoadImmediateOffset,
            [Descriptors.Lo(shared), Descriptors.Hi(shared), 0, 0, .. Descriptors.Buffer(target, 4, 4)], 1));

        Assert.Equal((0, 1), (overlapped, barriers));
        Assert.All(rig.Read<uint>(target, 4), word => Assert.Equal(SecondWord, word));
    }

    // The barrier a wait asks for still comes when the dispatches before it ran without one and the next touches none of
    // their bytes: a later reader of them may rely on it.
    [Fact]
    public void ADispatchBehindAWaitIsOrderedAfterOnesThatWereNot()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        LiveSwitches.OverlapBuffersApart.SetNow(1);
        LiveSwitches.OverlapProgramOrder.SetNow(0);
        var shared = rig.Memory.Allocate(Words * 4, 256);
        var target = rig.Memory.Allocate(Words * 4, 256);
        var other = rig.Memory.Allocate(Words * 4, 256);
        var (overlapped, barriers) = Run(rig, word =>
            Store(rig, AddLoad(rig, Store(rig, new ScenePm4(), shared, word), shared, target).Event(ScenePm4.EventCsPartialFlush), other, word));

        Assert.Equal(1, overlapped);
        Assert.True(barriers >= 1, $"barriers={barriers}");
        Assert.All(rig.Read<uint>(other, (int)Words), word => Assert.Equal(SecondWord, word));
    }

    // One title runs one step of many acceleration structure builds between two waits: one program, each dispatch on
    // its own part of an arena every descriptor spans to the end. Their footprints meet and their words do not.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void RepeatsOfAProgramOverPartsOfAnArenaRunBesideEachOther(bool sameProgram)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        LiveSwitches.OverlapBuffersApart.SetNow(0);
        LiveSwitches.OverlapSameProgram.SetNow(sameProgram ? 1 : 0);
        const int parts = 8;
        const uint partWords = Words * 2;
        var arena = rig.Memory.Allocate(partWords * parts * 4, 256);
        uint Value(int part, uint word) => 0x1000u + ((uint)part * partWords) + word;
        rig.Memory.Write(arena, Enumerable.Range(0, (int)(partWords * parts)).Select(at => at % partWords < Words ? Value((int)(at / partWords), (uint)at % partWords) : 0u).ToArray());
        var (overlapped, barriers) = Run(rig, _ =>
        {
            var pm4 = new ScenePm4();
            for (var part = 0; part < parts; part++)
            {
                var source = arena + ((ulong)part * partWords * 4);
                var records = (uint)(parts - part) * partWords;
                rig.Dispatch(pm4, LoadAndStore,
                    [.. Descriptors.Buffer(source, 4, records), .. Descriptors.Buffer(source + (Words * 4), 4, records - Words)], 1);
            }

            return pm4;
        });

        Assert.Equal(sameProgram ? (parts - 1, 0) : (0, parts - 1), (overlapped, barriers));
        for (var part = 0; part < parts; part++)
        {
            var written = rig.Read<uint>(arena + ((ulong)part * partWords * 4) + (Words * 4), (int)Words);
            Assert.Equal(Enumerable.Range(0, (int)Words).Select(word => Value(part, (uint)word)), written);
        }
    }

    // Repeats of a program run beside each other, but not where its groups wait for each other: the last batch of one and the
    // first of the next would be more groups at a time than the GPU has cores (MetalRenderHost.WaitingGroups.cs).
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RepeatsOfAProgramWhoseGroupsWaitDoNotRunBesideEachOther(bool counted)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        LiveSwitches.OverlapBuffersApart.SetNow(1);
        LiveSwitches.OverlapSameProgram.SetNow(1);
        var cores = rig.Host.WaitingGroupsAtOnce;
        var groups = 2 * cores;
        var scene = new WaitingGroupsScene(rig, groups, 1, 1);
        var record = rig.Memory.Upload<uint>([groups, 1u, 1u, 0u], 256);
        var (overlapped, _) = Run(rig, _ =>
        {
            var pm4 = new ScenePm4();
            for (var repeat = 0; repeat < 4; repeat++)
            {
                scene.Setup(pm4);
                if (counted) pm4.DispatchIndirect(record);
                else pm4.DispatchDirect(groups, 1, 1);
            }

            return pm4;
        });

        Assert.Equal(0, overlapped);
        Assert.InRange(scene.MostAtOnce, 1u, cores);
        Assert.Equal(0, rig.Host.CrowdedDispatches);
    }

    private const uint FirstWord = 0x11;
    private const uint SecondWord = 0x22;

    // Compute encoders become concurrent once the host has seen a dispatch that runs beside another: two disjoint ones
    // do. The stream goes once through first, so that its programs are compiled.
    private static (long Overlapped, long Barriers) Run(SceneRig rig, Func<uint, ScenePm4> stream)
    {
        var apart = rig.Memory.Allocate(Words * 4 * 2, 256);
        rig.Submit(Store(rig, Store(rig, new ScenePm4(), apart, 0), apart + (Words * 4), 0));
        rig.Submit(stream(FirstWord));
        rig.Drain();
        var before = rig.Host.GuestDispatchOrder;
        rig.Submit(stream(SecondWord));
        rig.Drain();
        var after = rig.Host.GuestDispatchOrder;
        Assert.Empty(rig.Fatals);
        return (after.Overlapped - before.Overlapped, after.Barriers - before.Barriers);
    }

    private static ScenePm4 Store(SceneRig rig, ScenePm4 pm4, ulong address, uint word) =>
        rig.Dispatch(pm4, StoreUserWord, [.. Descriptors.Buffer(address, 4, Words), word], 1);

    // target[thread] = source[thread], both through descriptors: not a kernel the host makes itself.
    private static ScenePm4 AddLoad(SceneRig rig, ScenePm4 pm4, ulong source, ulong target) =>
        rig.Dispatch(pm4, LoadAndStore, [.. Descriptors.Buffer(source, 4, Words), .. Descriptors.Buffer(target, 4, Words)], 1);

    private static readonly uint[] LoadAndStore =
    [
        0xE0302000, 0x80000100,    // buffer_load_dword v1, v0, s[0:3], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xE0702000, 0x80010100,    // buffer_store_dword v1, v0, s[4:7], 0 idxen
        0xBF810000,                // s_endpgm
    ];
}
