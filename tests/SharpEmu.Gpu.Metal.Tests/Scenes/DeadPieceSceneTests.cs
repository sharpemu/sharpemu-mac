// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Memory the title gave back is cut out of the windows held for programs that read through pointers
/// (MetalGuestMemory.DeadPieces.cs): it is no longer named, and a program reads and writes the guest's own bytes there as soon
/// as it is mapped again, whatever command buffers are open or in flight.
/// </summary>
public sealed class DeadPieceSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const ulong Mebibyte = 0x10_0000;
    private const uint Threads = 128;
    // The second window of 32 MB: nothing else a scene uses lies there.
    private const ulong Live = 34 * Mebibyte;
    private const ulong Region = 40 * Mebibyte;
    private const ulong Second = 50 * Mebibyte;

    private static readonly FieldInfo NamedWindows = Field("_deviceAddressNamedWindows");

    private static FieldInfo Field(string name) =>
        typeof(MetalRenderHost).GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)!;

    private static ulong NamedBytes(MetalRenderHost host) =>
        host.GuestMemory.WindowSetBytes((MetalWindowSet)NamedWindows.GetValue(host)!);

    // Every command buffer looks at the mappings and may cut windows again.
    private static void HurryClock(MetalRenderHost host)
    {
        var now = 0L;
        host.GuestMemory.DeadPiecesClock = () => now += MetalGuestMemory.DeadScanMilliseconds;
        host.ChecksDeadPieces = static () => true;
    }

    private static uint[] Pattern(uint from) => Enumerable.Range(0, (int)Threads).Select(i => (uint)i * 3 + from).ToArray();

    [Fact]
    public void AStretchGivenBackIsNoLongerNamedAndIsReadRightWhenItIsMappedAgain()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        var host = rig.Host;
        HurryClock(host);
        host.GuestMemory.CutsDeadPieces = static () => true;
        host.CoalesceMaxTicks = long.MaxValue / 4;
        host.CommitWhenGpuDry = false;
        host.CommitWantedWhenGpuDry = 0;
        var live = rig.Memory.Origin + Live;
        var region = rig.Memory.Origin + Region;
        var returned = rig.Memory.Allocate(Threads * 4, 256);
        var first = GlobalLoadStore(rig, live, returned);
        var second = GlobalLoadStore(rig, region + 0x10000, returned);
        rig.Submit(first);
        var whole = NamedBytes(host);
        rig.Memory.Write<uint>(region + 0x10000, Pattern(7));
        rig.UnmapRange(region, 8 * Mebibyte);
        for (var frame = 0; frame < MetalDeadPieces.ScansUntilDead + 4; frame++)
        {
            rig.Submit(first);
        }

        Assert.Equal((8L * (long)Mebibyte, 1L), host.GuestMemory.DeadPieceCounts);
        Assert.Equal(whole - (8 * Mebibyte), NamedBytes(host));

        // Mapped again while a command buffer that holds the old table is open.
        var preparations = 0;
        ulong committed = 0, committedAtSecond = 0;
        host.PreparationProbe = () =>
        {
            if (++preparations == 1)
            {
                committed = host.CommittedSerial;
            }
            else if (preparations == 2)
            {
                committedAtSecond = host.CommittedSerial;
                rig.MapRange(region, 2 * Mebibyte);
            }
        };
        try
        {
            rig.Enqueue(first);
            rig.Enqueue(second);
            rig.RecordPending();
        }
        finally
        {
            host.PreparationProbe = null;
        }

        rig.Drain();
        Assert.Empty(rig.Fatals);
        Assert.Equal(committed, committedAtSecond);
        var expected = Pattern(1007);
        Assert.Equal(expected, rig.Read<uint>(returned, (int)Threads));
        Assert.Equal(expected, rig.Read<uint>(region + 0x10000 + 1024, (int)Threads));

        // What was mapped again is held again, and what was not is not, at its new edge.
        for (var frame = 0; frame < 4; frame++)
        {
            rig.Submit(second);
        }

        Assert.Empty(rig.Fatals);
        Assert.Equal(6L * (long)Mebibyte, host.GuestMemory.DeadPieceCounts.Bytes);
        Assert.Equal(whole - (6 * Mebibyte), NamedBytes(host));

        // Switched off, the windows are whole again.
        host.GuestMemory.CutsDeadPieces = static () => false;
        for (var frame = 0; frame < 3; frame++)
        {
            rig.Submit(first);
        }

        Assert.Empty(rig.Fatals);
        Assert.Equal((0L, 0L), host.GuestMemory.DeadPieceCounts);
        Assert.Equal(whole, NamedBytes(host));
    }

    [Fact]
    public void NothingIsCutWhileCommandBuffersDoNotWaitForReplacedWindows()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        HurryClock(rig.Host);
        rig.Host.GuestMemory.CutsDeadPieces = static () => true;
        rig.Host.AliasOrder = false;
        var settle = GlobalLoadStore(rig, rig.Memory.Origin + Live, rig.Memory.Allocate(Threads * 4, 256));
        rig.Submit(settle);
        rig.UnmapRange(rig.Memory.Origin + Region, 8 * Mebibyte);
        for (var frame = 0; frame < MetalDeadPieces.ScansUntilDead + 4; frame++)
        {
            rig.Submit(settle);
        }

        Assert.Empty(rig.Fatals);
        Assert.Equal((0L, 0L), rig.Host.GuestMemory.DeadPieceCounts);
    }

    /// <summary>
    /// A chain of dispatches, each in a command buffer of its own and none waited for: every one reads what the one before it
    /// stored and stores it on. The windows are cut again at nearly every command buffer, and the memory the chain runs into is
    /// mapped again only as it gets there, so its loads and stores cross from a window in use to one just cut out and back.
    /// </summary>
    [Fact]
    public void AChainInFlightRunsThroughMemoryMappedAgainWhileTheWindowsAreCut()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        var host = rig.Host;
        HurryClock(host);
        var begun = 0;
        // Off for two command buffers of every five: the windows are joined and cut in turn.
        host.GuestMemory.CutsDeadPieces = () => begun <= 40 || begun % 5 < 3;
        host.CommitWhenGpuDry = false;
        host.CommitWantedWhenGpuDry = 0;
        var region = rig.Memory.Origin + Region;
        const ulong step = 1024;
        const int links = 24;
        var bytes = MetalDeadPieces.LeastBytes;
        // One chain across the start of the stretch, one across its end.
        ulong[] starts = [region - (links / 2 * step), region + bytes - (links / 2 * step)];
        var returned = rig.Memory.Allocate(Threads * 4, 256);
        var settle = GlobalLoadStore(rig, rig.Memory.Origin + Live, returned);
        var chains = starts.Select(start => Enumerable.Range(0, links)
            .Select(link => GlobalLoadStore(rig, start + ((ulong)link * step), returned)).ToArray()).ToArray();
        rig.Submit(settle);
        host.PreparationProbe = () =>
        {
            begun++;
            host.FlushCommandBuffer(MetalRenderHost.MetalFlushCause.Other);
        };
        try
        {
            for (var chain = 0; chain < chains.Length; chain++)
            {
                rig.UnmapRange(region, bytes);
                rig.UnmapRange(rig.Memory.Origin + Second, 4 * Mebibyte);
                begun = 0;
                for (var frame = 0; frame < MetalDeadPieces.ScansUntilDead + 4; frame++)
                {
                    rig.Submit(settle);
                }

                Assert.Equal((long)(bytes + (4 * Mebibyte)), host.GuestMemory.DeadPieceCounts.Bytes);
                begun = 41;
                var inFlight = host.GuestMemory.WindowsReplacedInFlight;
                if (chain == 1)
                {
                    rig.MapRange(region, bytes);
                }

                rig.Memory.Write<uint>(starts[chain], Pattern((uint)(5 + chain)));
                for (var link = 0; link < links; link++)
                {
                    if (chain == 0 && link == (links / 2) - 1)
                    {
                        // This one stores past the start of the stretch: mapped now, with those before it still running.
                        rig.RecordPending();
                        rig.MapRange(region, bytes);
                    }

                    rig.Enqueue(chains[chain][link]);
                }

                rig.RecordPending();
                rig.Drain();
                Assert.Empty(rig.Fatals);
                Assert.Equal(Pattern((uint)(5 + chain + (links * 1000))),
                    rig.Read<uint>(starts[chain] + (links * step), (int)Threads));
                Output.WriteLine($"chain {chain}: windows replaced in flight {host.GuestMemory.WindowsReplacedInFlight - inFlight}");
                Assert.True(host.GuestMemory.WindowsReplacedInFlight > inFlight);
            }
        }
        finally
        {
            host.PreparationProbe = null;
        }
    }

    /// <summary>
    /// A window that a binding stretched over two granules is named for the one a program is known to reach, and holds the
    /// other's bytes too, so no lookup there was ever a miss. Were a dead stretch cut out of it, what is behind the stretch
    /// would be in no named window, and the first program to get there would read zeros.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AWindowOverAGranuleNoProgramIsKnownToReachStaysWhole(bool cut)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        var host = rig.Host;
        HurryClock(host);
        host.GuestMemory.CutsDeadPieces = () => cut;
        var origin = rig.Memory.Origin;
        var returned = rig.Memory.Allocate(Threads * 4, 256);
        var table = rig.Memory.Allocate(Threads * 8, 256);
        var data = origin + (71 * Mebibyte);
        rig.Memory.Write<uint>(table, Enumerable.Range(0, (int)Threads)
            .SelectMany(i => new[] { Descriptors.Lo(data + ((ulong)i * 4)), Descriptors.Hi(data + ((ulong)i * 4)) }).ToArray());
        // Each thread loads its pointer from a table and reads through it: nothing can evaluate where. (A store through such a
        // pointer is dropped whatever the windows are: the translator lets one through only inside an evaluated range.)
        uint[] program =
        [
            0x8F098608,                // s_lshl_b32 s9, s8, 6
            0x4A020009,                // v_add_nc_u32_e32 v1, s9, v0
            0xE0342000, 0x80000401,    // buffer_load_dwordx2 v[4:5], v1, s[0:3], 0 idxen
            0xBF8C3F70,                // s_waitcnt vmcnt(0)
            0xDC308000, 0x027D0004,    // global_load_dword v2, v[4:5]
            0xBF8C3F70,                // s_waitcnt vmcnt(0)
            0x4A0404FF, 0x000003E8,    // v_add_nc_u32_e32 v2, 0x3e8, v2
            0xE0702000, 0x80010201,    // buffer_store_dword v2, v1, s[4:7], 0 idxen
            0xBF810000,                // s_endpgm
        ];
        var pointers = Descriptors.Buffer(table, 8, Threads, 20);
        var behind = Dispatch(rig, program, [.. pointers, .. Descriptors.Buffer(returned, 4, Threads, 20)]);
        // Binds [63 MB, 72 MB) in place: one window over the granule edge at 64 MB.
        var across = Dispatch(rig, program, [.. pointers, .. Descriptors.Buffer(origin + (63 * Mebibyte), 4, 9 * 0x40000, 20)]);
        var settle = GlobalLoadStore(rig, origin + Live, returned);
        rig.Submit(settle);
        rig.Submit(across);
        rig.Submit(settle);
        rig.UnmapRange(origin + (65 * Mebibyte), 5 * Mebibyte);
        for (var frame = 0; frame < MetalDeadPieces.ScansUntilDead + 6; frame++)
        {
            rig.Submit(settle);
        }

        rig.Memory.Write<uint>(data, Pattern(7));
        rig.Submit(behind);

        Assert.Empty(rig.Fatals);
        Assert.Equal(Pattern(1007), rig.Read<uint>(returned, (int)Threads));
    }

    // global_load_dword / global_store_dword (+1000, 1024 bytes on) through the guest pointer in user data s[0:1]; results to
    // the V# in s[4:7].
    private static uint[] GlobalLoadStore(SceneRig rig, ulong data, ulong returned) =>
        Dispatch(rig, ComputeScenePrograms.GlobalLoadStore,
            [Descriptors.Lo(data), Descriptors.Hi(data), 0, 0, .. Descriptors.Buffer(returned, 4, Threads, 20)]);

    private static uint[] Dispatch(SceneRig rig, uint[] program, uint[] userData)
    {
        var pm4 = new ScenePm4();
        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(program), 64, 1, 1, userData, true, false, false, 0, 0);
        state.Emit(pm4);
        pm4.DispatchDirect(Threads / 64, 1, 1);
        return pm4.ToArray();
    }
}
