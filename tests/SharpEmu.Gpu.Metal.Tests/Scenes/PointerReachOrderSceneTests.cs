// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// DispatchOrderSceneTests for a pointer that reads past the 16 MiB the planner gives a run-time offset: a dispatch is
/// ordered after the one that writes the word it reads, wherever in the pointer's 4 GiB window that is, and stays beside
/// one that writes where its offset is proven not to reach (DeviceAddressBands, SHARPEMU_DISPATCH_OVERLAP_POINTER_WINDOW).
/// </summary>
public sealed class PointerReachOrderSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const ulong Mebibyte = 0x10_0000;
    private const int Rounds = 8;
    private readonly int _buffersApart = LiveSwitches.OverlapBuffersApart.Value;
    private readonly int _pointerWindow = LiveSwitches.OverlapPointerWindow.Value;
    private readonly bool _bands = MetalRenderHost.DeviceAddressBandsEnabled;

    // buffer[group * 64 + thread] = the last of 20000 steps of v = v * 0x19660D + s4. A reader that runs beside it reads
    // the word from before it, every time.
    private static readonly uint[] StoreAfterALoop =
    [
        0x8F068605, 0x4A020006,    // s_lshl_b32 s6, s5, 6 ; v_add_nc_u32_e32 v1, s6, v0
        0x7E040204,                // v_mov_b32_e32 v2, s4
        0x7E0602FF, 0x0019660D,    // v_mov_b32_e32 v3, 0x19660D
        0xB0074E20,                // s_movk_i32 s7, 20000
        0xD5690002, 0x00020702,    // v_mul_lo_u32 v2, v2, v3
        0x4A040404,                // v_add_nc_u32_e32 v2, s4, v2
        0x80878107,                // s_sub_u32 s7, s7, 1
        0xBF078007,                // s_cmp_lg_u32 s7, 0
        0xBF85FFFA,                // s_cbranch_scc1 -6
        0xE0702000, 0x80000201,    // buffer_store_dword v2, v1, s[0:3], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    // buffer[thread] = *(uint*)(s[0:1] + (s2 << 4)), as DeviceAddressBandSceneTests.
    private static readonly uint[] LoadAtUserOffset =
    [
        0x8F0A8402, 0xF4000300, 0x14000000, 0xBF8CC07F, 0x7E02020C, 0xE0702000, 0x80010100, 0xBF810000,
    ];

    public void Dispose()
    {
        LiveSwitches.OverlapBuffersApart.SetNow(_buffersApart);
        LiveSwitches.OverlapPointerWindow.SetNow(_pointerWindow);
        MetalRenderHost.DeviceAddressBandsEnabled = _bands;
    }

    // Without bands the pointer is one whose offset nothing bounds.
    [Theory]
    [InlineData(8, true, true)]
    [InlineData(72, true, true)]
    [InlineData(72, false, true)]
    [InlineData(8, true, false)]
    [InlineData(72, true, false)]
    public void APointerReadSeesWhatTheDispatchBeforeItWrote(int mebibytes, bool apart, bool bands)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        LiveSwitches.OverlapBuffersApart.SetNow(apart ? 1 : 0);
        LiveSwitches.OverlapPointerWindow.SetNow(1);
        MetalRenderHost.DeviceAddressBandsEnabled = bands;

        var (overlapped, barriers, stale) = Run(rig, mebibytes, mebibytes);

        Assert.Equal((0L, (long)Rounds, 0), (overlapped, barriers, stale));
    }

    // The dispatch before writes a buffer in the pointer's window, 32 MiB in front of the word the pointer reads. Only a
    // pointer nothing bounds is ordered after it, and only while its window counts.
    [Theory]
    [InlineData(true, true, true)]
    [InlineData(true, false, true)]
    [InlineData(false, true, false)]
    [InlineData(false, false, true)]
    public void AWriteWhereThePointerIsProvenNotToReadStaysBesideIt(bool bands, bool window, bool beside)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        LiveSwitches.OverlapBuffersApart.SetNow(1);
        LiveSwitches.OverlapPointerWindow.SetNow(window ? 1 : 0);
        MetalRenderHost.DeviceAddressBandsEnabled = bands;

        var (overlapped, barriers, _) = Run(rig, written: 40, read: 72);

        Assert.Equal(beside ? (Rounds, 0L) : (0L, Rounds), (overlapped, barriers));
    }

    // Rounds of a slow dispatch that writes a buffer `written` MiB behind a pointer and a dispatch that reads the word
    // `read` MiB behind it. Stale counts the rounds whose reader saw another word than the round left there.
    private (long Overlapped, long Barriers, int Stale) Run(SceneRig rig, int written, int read)
    {
        var target = rig.Memory.Allocate(256, 256);
        var disjoint = rig.Memory.Allocate(512, 256);
        var pointer = rig.Memory.Allocate(64, 256);
        var source = pointer + ((ulong)read * Mebibyte);
        rig.Memory.Write32(source, 0x99);

        ScenePm4 Store(ScenePm4 pm4, ulong address, uint word) =>
            rig.Dispatch(pm4, StoreAfterALoop, [.. Descriptors.Buffer(address, 4, 64), word], 1);
        ScenePm4 Stream(uint word) => rig.Dispatch(Store(new ScenePm4(), pointer + ((ulong)written * Mebibyte), word), LoadAtUserOffset,
            [Descriptors.Lo(pointer), Descriptors.Hi(pointer), (uint)((source - pointer) >> 4), 0, .. Descriptors.Buffer(target, 4, 64, 20)], 1);

        // As in DispatchOrderSceneTests: two disjoint dispatches make the encoders concurrent, one stream the programs.
        rig.Submit(Store(Store(new ScenePm4(), disjoint, 0), disjoint + 256, 0));
        rig.Submit(Stream(1));
        rig.Drain();
        var before = rig.Host.GuestDispatchOrder;
        var stale = 0;
        for (var round = 0; round < Rounds; round++)
        {
            rig.Submit(Stream(0x100u + (uint)round));
            rig.Drain();
            stale += rig.Read<uint>(target, 1)[0] == rig.Read<uint>(source, 1)[0] ? 0 : 1;
        }

        var after = rig.Host.GuestDispatchOrder;
        Output.WriteLine($"overlapped={after.Overlapped - before.Overlapped} barriers={after.Barriers - before.Barriers} stale={stale}/{Rounds}" +
            rig.Host.DescribeDeviceAddressReachCounters());
        Assert.Empty(rig.Fatals);
        return (after.Overlapped - before.Overlapped, after.Barriers - before.Barriers, stale);
    }
}
