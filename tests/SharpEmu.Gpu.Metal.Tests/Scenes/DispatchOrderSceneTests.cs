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
/// (SHARPEMU_DISPATCH_OVERLAP_BUFFERS_APART). A pointer read of what the one before wrote, and everything behind a wait,
/// is ordered: there the words are checked, elsewhere only the barriers, for the guest left the words open.
/// </summary>
public sealed class DispatchOrderSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint Words = 64;
    private readonly int _buffersApart = LiveSwitches.OverlapBuffersApart.Value;

    // buffer[group * 64 + thread] = s4.
    private static readonly uint[] StoreUserWord =
        [0x8F068605, 0x4A020006, 0x7E040204, 0xE0702000, 0x80000201, 0xBF810000];

    public void Dispose() => LiveSwitches.OverlapBuffersApart.SetNow(_buffersApart);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADescriptorReadOfWhatTheDispatchBeforeWroteTakesNoBarrierUnlessSwitchedOff(bool apart)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        LiveSwitches.OverlapBuffersApart.SetNow(apart ? 1 : 0);
        var shared = rig.Memory.Allocate(Words * 4, 256);
        var target = rig.Memory.Allocate(Words * 4, 256);
        var (overlapped, barriers) = Run(rig, word => AddLoad(rig, Store(rig, new ScenePm4(), shared, word), shared, target));

        Assert.Equal(apart ? (1, 0) : (0, 1), (overlapped, barriers));
        if (!apart)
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
        var shared = rig.Memory.Allocate(Words * 4, 256);
        var target = rig.Memory.Allocate(Words * 4, 256);
        var other = rig.Memory.Allocate(Words * 4, 256);
        var (overlapped, barriers) = Run(rig, word =>
            Store(rig, AddLoad(rig, Store(rig, new ScenePm4(), shared, word), shared, target).Event(ScenePm4.EventCsPartialFlush), other, word));

        Assert.Equal(1, overlapped);
        Assert.True(barriers >= 1, $"barriers={barriers}");
        Assert.All(rig.Read<uint>(other, (int)Words), word => Assert.Equal(SecondWord, word));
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
