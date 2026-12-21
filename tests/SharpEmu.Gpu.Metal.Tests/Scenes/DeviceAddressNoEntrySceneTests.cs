// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A device-address lookup that finds no table entry reads zero and drops its store. That is counted (da_no_entry, from
/// the reach feedback's word 5) rather than passing without a trace.
/// </summary>
public sealed class DeviceAddressNoEntrySceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Threads = 128;

    [Fact]
    public void ALookupThatFindsNoEntryIsCounted()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        var returned = rig.Memory.Allocate(Threads * 4, 256);
        rig.Memory.Write<uint>(returned, Enumerable.Repeat(0xFFFFFFFFu, (int)Threads).ToArray());
        _ = rig.Host.DescribeDeviceAddressReachCounters();

        // Far below the rig's block: no span, so no entry.
        Run(rig, 0x10_0000, returned);
        Assert.Empty(rig.Fatals);
        Assert.All(rig.Read<uint>(returned, (int)Threads), value => Assert.Equal(1000u, value));
        var counters = rig.Host.DescribeDeviceAddressReachCounters();
        Output.WriteLine(counters);
        Assert.Matches(@" da_no_entry=[1-9]\d* ", counters);

        // A pointer into the block finds its entry and counts nothing.
        var data = rig.Memory.Allocate(4096, 256);
        Run(rig, data, returned);
        Assert.Contains(" da_no_entry=0 ", rig.Host.DescribeDeviceAddressReachCounters());
    }

    // global_load_dword / global_store_dword through the guest pointer in user data s[0:1]; results to the V# in s[4:7].
    private static void Run(SceneRig rig, ulong data, ulong returned)
    {
        var pm4 = new ScenePm4();
        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(ComputeScenePrograms.GlobalLoadStore), 64, 1, 1,
            [Descriptors.Lo(data), Descriptors.Hi(data), 0, 0, .. Descriptors.Buffer(returned, 4, Threads, 20)],
            true, false, false, 0, 0);
        state.Emit(pm4);
        pm4.DispatchDirect(Threads / 64, 1, 1);
        rig.Submit(pm4);
    }
}
