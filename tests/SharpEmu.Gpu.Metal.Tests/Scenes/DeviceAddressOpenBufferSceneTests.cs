// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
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

    private static readonly System.Reflection.FieldInfo Versions = typeof(SharpEmu.Gpu.Metal.V2.MetalRenderHost)
        .GetField("_deviceAddressTableVersions", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;

    private static readonly System.Reflection.FieldInfo FlatTable = typeof(SharpEmu.Gpu.Metal.V2.MetalRenderHost)
        .GetField("_flatAddressTable", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;

    // The shaders and the host read SHARPEMU_MSL_FLAT_ADDRESSES once a process: with it (the default) the scenes below are
    // about the flat table, which takes the place of the fine index, and with 0 about the latter.
    private static bool Flat => SharpEmu.Gpu.Metal.V2.MetalFlatAddressTable.Enabled;

    // SHARPEMU_METAL_V2_DA_FINE_INDEX off, on and verify: a table every submission copies, and one that is kept, which the
    // first dispatch reads in the buffer it was recorded with while the second reads the new version.
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void AMappingAddedWhileTheCommandBufferIsOpenReachesTheNextDispatchInIt(int fineIndex)
    {
        var saved = LiveSwitches.DeviceAddressFineIndex.Value;
        LiveSwitches.DeviceAddressFineIndex.SetNow(fineIndex);
        try
        {
            AddAMappingWhileTheCommandBufferIsOpen(fineIndex);
        }
        finally
        {
            LiveSwitches.DeviceAddressFineIndex.SetNow(saved);
        }
    }

    private static readonly System.Reflection.FieldInfo TableAddress = typeof(SharpEmu.Gpu.Metal.V2.MetalRenderHost)
        .GetField("_deviceAddressTable", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;

    // A wait commits the submission a dispatch was prepared in, and a mapping moves the table before the dispatch is encoded:
    // the submission it goes into reads the kept table the dispatch was given, so that one stays until this one completed.
    [Fact]
    public void AKeptTableIsHeldForADispatchEncodedAfterACommit()
    {
        var saved = LiveSwitches.DeviceAddressFineIndex.Value;
        LiveSwitches.DeviceAddressFineIndex.SetNow(2);
        try
        {
            using var rig = CreateRig(ownMemory: true);
            if (rig is null) return;
            var host = rig.Host;
            host.ErrorLines = new StringWriter();
            var region = rig.Memory.Origin + (8 * Mebibyte);
            rig.UnmapRange(region, Mebibyte);
            var data = rig.Memory.Allocate(4096, 256);
            var returned = rig.Memory.Allocate(Threads * 4, 256);
            rig.Memory.Write<uint>(data, Enumerable.Range(0, 256).Select(i => (uint)i).ToArray());
            var dispatch = GlobalLoadStore(rig, data, returned);
            rig.Submit(dispatch);
            rig.Memory.Write<uint>(data, Enumerable.Range(0, 256).Select(i => (uint)i + 5).ToArray());

            ulong given = 0, preparedIn = 0;
            host.ResourcesPreparedForTest = () =>
            {
                host.ResourcesPreparedForTest = null;
                given = (ulong)TableAddress.GetValue(host)!;
                preparedIn = (ulong)OpenSerial.GetValue(host)!;
                host.FlushCommandBuffer(SharpEmu.Gpu.Metal.V2.MetalRenderHost.MetalFlushCause.Budget);
                rig.MapRange(region, Mebibyte);
            };
            rig.Submit(dispatch);

            Assert.Equal(1, host.EncodedAfterCommit);
            Assert.NotEqual(0UL, given);
            var lastUsed = Flat
                ? ((SharpEmu.Gpu.Metal.V2.MetalFlatAddressTable)FlatTable.GetValue(host)!).LastUsed(given)
                : ((SharpEmu.Gpu.Metal.V2.MetalDeviceAddressTableVersions)Versions.GetValue(host)!).LastUsed(given);
            Assert.True(lastUsed > preparedIn, $"held until {lastUsed}, prepared in {preparedIn} and read in a later one");
            Assert.Equal(Enumerable.Range(0, (int)Threads).Select(i => (uint)i + 5 + 1000), rig.Read<uint>(returned, (int)Threads));
            Assert.Empty(rig.Fatals);
        }
        finally
        {
            LiveSwitches.DeviceAddressFineIndex.SetNow(saved);
        }
    }

    // The switch is read when a command buffer's table is settled: either table serves the dispatches after it.
    [Fact]
    public void TheFineIndexIsSwitchedBetweenCommandBuffers()
    {
        var saved = LiveSwitches.DeviceAddressFineIndex.Value;
        try
        {
            using var rig = CreateRig();
            if (rig is null) return;
            var data = rig.Memory.Allocate(4096, 256);
            var returned = rig.Memory.Allocate(Threads * 4, 256);
            var dispatch = GlobalLoadStore(rig, data, returned);
            long writes = 0;
            foreach (var (fine, round) in new[] { 1, 1, 1, 1, 0, 0, 1, 2, 0, 1 }.Select((fine, round) => (fine, round)))
            {
                LiveSwitches.DeviceAddressFineIndex.SetNow(fine);
                rig.Memory.Write<uint>(data, Enumerable.Range(0, 256).Select(i => (uint)(i + round)).ToArray());
                rig.Submit(dispatch);
                Assert.Equal(Enumerable.Range(0, (int)Threads).Select(i => (uint)(i + round) + 1000), rig.Read<uint>(returned, (int)Threads));
                var versions = (SharpEmu.Gpu.Metal.V2.MetalDeviceAddressTableVersions?)Versions.GetValue(rig.Host);
                var now = versions?.Counts.Writes ?? 0;
                Assert.True(fine != 0 || now == writes, $"round {round}: {writes} -> {now}");
                writes = now;
            }

            Assert.Equal(Flat, writes == 0);
            Assert.Empty(rig.Fatals);
        }
        finally
        {
            LiveSwitches.DeviceAddressFineIndex.SetNow(saved);
        }
    }

    private void AddAMappingWhileTheCommandBufferIsOpen(int fineIndex)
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
        if (Flat)
        {
            // The first dispatch's table stays as it was, and the second reads another.
            var flat = (SharpEmu.Gpu.Metal.V2.MetalFlatAddressTable)FlatTable.GetValue(host)!;
            Assert.InRange(flat.VersionCount, 2, 4);
            Assert.Null(Versions.GetValue(host));
        }
        else if (fineIndex != 0)
        {
            // With verify each table is kept at once, the second in a buffer of its own; else the new one is copied first.
            Assert.InRange(((SharpEmu.Gpu.Metal.V2.MetalDeviceAddressTableVersions)Versions.GetValue(host)!).BufferCount, fineIndex == 2 ? 2 : 0, 4);
        }
        else
        {
            Assert.Null(Versions.GetValue(host));
        }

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
