// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The device-address table is uploaded once per command buffer. A new mapping does not drain the GPU, so it can be added
/// while a command buffer that already holds the table is open: a dispatch recorded after it into the same buffer must
/// still find the new range (loads read its bytes, stores land), and the dispatch recorded before it keeps its own table.
/// </summary>
public sealed class DeviceAddressOpenBufferSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const ulong Mebibyte = 0x10_0000;
    private const uint Threads = 128;

    private static readonly System.Reflection.FieldInfo TableSerial = typeof(SharpEmu.Gpu.Metal.V2.MetalRenderHost)
        .GetField("_deviceAddressTableSerial", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;

    private static readonly System.Reflection.FieldInfo TableSpanVersion = typeof(SharpEmu.Gpu.Metal.V2.MetalRenderHost)
        .GetField("_deviceAddressSpanVersion", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;

    private static readonly System.Reflection.FieldInfo OpenSerial = typeof(SharpEmu.Gpu.Metal.V2.MetalRenderHost)
        .GetField("_submissionSerial", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;

    [Fact]
    public void AMappingAddedWhileTheCommandBufferIsOpenReachesTheNextDispatchInIt()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        var host = rig.Host;
        // Both dispatches go into one command buffer, whatever the machine's load.
        host.CoalesceMaxTicks = long.MaxValue / 4;
        host.CommitWhenGpuDry = false;
        host.CommitWantedWhenGpuDry = 0;
        var region = rig.Memory.Origin + (8 * Mebibyte);
        var data = region + 0x10000;
        rig.Memory.Write<uint>(data, Enumerable.Range(0, 512).Select(i => (uint)i * 3 + 7).ToArray());
        rig.UnmapRange(region, Mebibyte);

        // The first dispatch reads through a pointer into memory that stays mapped: it builds this buffer's table.
        var mapped = rig.Memory.Allocate(4096, 256);
        rig.Memory.Write<uint>(mapped, Enumerable.Range(0, 256).Select(i => (uint)i + 1).ToArray());
        var firstReturned = rig.Memory.Allocate(Threads * 4, 256);
        var secondReturned = rig.Memory.Allocate(Threads * 4, 256);
        rig.Memory.Write<uint>(firstReturned, Enumerable.Repeat(0xFFFFFFFFu, (int)Threads).ToArray());
        rig.Memory.Write<uint>(secondReturned, Enumerable.Repeat(0xFFFFFFFFu, (int)Threads).ToArray());
        var first = GlobalLoadStore(rig, mapped, firstReturned);
        var second = GlobalLoadStore(rig, data, secondReturned);
        // Compiled once beforehand, so neither dispatch below waits on a pipeline.
        rig.Submit(first);
        rig.Submit(second);
        rig.Memory.Write<uint>(mapped, Enumerable.Range(0, 256).Select(i => (uint)i + 1).ToArray());
        rig.Memory.Write<uint>(firstReturned, Enumerable.Repeat(0xFFFFFFFFu, (int)Threads).ToArray());
        rig.Memory.Write<uint>(secondReturned, Enumerable.Repeat(0xFFFFFFFFu, (int)Threads).ToArray());

        // The mapping is added from the second dispatch's preparation: after the first was recorded into the open
        // command buffer, before the second binds its table.
        var preparations = 0;
        ulong committedAtFirst = 0, committedAtSecond = 0, tableAtSecond = 0, openAtSecond = 0;
        host.PreparationProbe = () =>
        {
            switch (++preparations)
            {
                case 1:
                    committedAtFirst = host.CommittedSerial;
                    break;
                case 2:
                    committedAtSecond = host.CommittedSerial;
                    tableAtSecond = (ulong)TableSerial.GetValue(host)!;
                    openAtSecond = (ulong)OpenSerial.GetValue(host)!;
                    rig.MapRange(region, Mebibyte);
                    break;
            }
        };
        try
        {
            // One submission: between two, the command thread can find nothing to do and commit the first one's buffer.
            rig.Enqueue([.. first, .. second]);
            rig.RecordPending();
        }
        finally
        {
            host.PreparationProbe = null;
        }

        Assert.Equal(2, preparations);
        Assert.Equal(committedAtFirst, committedAtSecond);
        // The first dispatch built the open buffer's table, and the second bound one built from the spans as they
        // stand after the mapping. (In this rig the old table's entries already span the re-mapped hole, so the bytes
        // alone cannot show a stale table; a mapping outside every entry would read zero through it.)
        Assert.Equal(openAtSecond, tableAtSecond);
        Assert.Equal(SharpEmu.HLE.GpuMemory.GuestGpuMemoryHook.Current!.SpanVersion, (long)TableSpanVersion.GetValue(host)!);
        // At most the one commit of the buffer that holds both (the idle commit): no split between them.
        Assert.True(host.CommittedSerial <= committedAtFirst + 1, $"committed {committedAtFirst} -> {host.CommittedSerial}");
        rig.Drain();
        Assert.Empty(rig.Fatals);

        var firstLoaded = rig.Read<uint>(firstReturned, (int)Threads);
        for (var index = 0; index < Threads; index++)
        {
            Assert.Equal((uint)index + 1 + 1000, firstLoaded[index]);
        }

        var loaded = rig.Read<uint>(secondReturned, (int)Threads);
        var stored = rig.Read<uint>(data + 1024, (int)Threads);
        for (var index = 0; index < Threads; index++)
        {
            Assert.Equal((uint)(index * 3 + 7) + 1000, loaded[index]);
            Assert.Equal((uint)(index * 3 + 7) + 1000, stored[index]);
        }
    }

    // global_load_dword / global_store_dword through the guest pointer in user data s[0:1]; results to the V# in s[4:7].
    private static uint[] GlobalLoadStore(SceneRig rig, ulong data, ulong returned)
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
        return pm4.ToArray();
    }
}
