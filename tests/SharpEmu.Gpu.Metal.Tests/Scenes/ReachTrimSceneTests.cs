// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Of what programs reach through pointers only the part they use stays resident (SHARPEMU_METAL_V2_DA_REACH_TRIM). The rig's
/// block lies in three 32 MiB granules. A first dispatch reads a word in the first one through a pointer whose evaluated range
/// runs on into the second, so the second is reached and never read; long after that it is left out.
/// </summary>
public sealed class ReachTrimSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const ulong Mebibyte = 0x10_0000;
    private const uint Near = 0x1111, Behind = 0x2222;
    private readonly bool _bands = MetalRenderHost.DeviceAddressBandsEnabled;
    private long _now = 1000;
    private ulong _target;

    // buffer[thread] = *(uint*)(s[0:1] + (s2 << 4)), as DeviceAddressBandSceneTests.
    private static readonly uint[] LoadAtUserOffset =
    [
        0x8F0A8402, 0xF4000300, 0x14000000, 0xBF8CC07F, 0x7E02020C, 0xE0702000, 0x80010100, 0xBF810000,
    ];

    public void Dispose() => MetalRenderHost.DeviceAddressBandsEnabled = _bands;

    private uint Load(SceneRig rig, ulong pointer, ulong offset = 0)
    {
        rig.Memory.Write32(_target, 0xFFFFFFFF);
        rig.Submit(rig.Dispatch(new ScenePm4(), LoadAtUserOffset,
            [Descriptors.Lo(pointer), Descriptors.Hi(pointer), (uint)(offset >> 4), 0, .. Descriptors.Buffer(_target, 4, 64, 20)], 1));
        rig.Drain();
        return rig.Read<uint>(_target, 1)[0];
    }

    // Everything reached, the second granule never read, and 30 seconds gone.
    private void LeaveTheSecondGranuleAlone(SceneRig rig, int mode)
    {
        // The planner gives a run-time offset 16 MiB, whatever is proven of it: past them nothing evaluated the pointer.
        MetalRenderHost.DeviceAddressBandsEnabled = false;
        rig.Host.ReachTrimMode = mode;
        rig.Host.ReachTrimFloor = 0;
        rig.Host.ReachTrimClock = () => _now;
        _target = rig.Memory.Allocate(256, 256);
        rig.Memory.Write32(rig.Memory.Origin + (24 * Mebibyte), Near);
        rig.Memory.Write32(rig.Memory.Origin + (40 * Mebibyte), Behind);
        for (var round = 0; round < 3; round++)
        {
            Assert.Equal(Near, Load(rig, rig.Memory.Origin + (24 * Mebibyte)));
        }

        var trim = rig.Host.ReachTrim!;
        Assert.NotNull(trim);
        Assert.Equal((2, 1), (trim.Wanted.Count, trim.Touched.Count));
        _now += 2 * MetalReachTrim.FreshMilliseconds;
        Assert.Equal(0u, Load(rig, rig.Memory.Origin + (4 * Mebibyte)));
        Assert.Equal((1, 1), (trim.Wanted.Count, trim.Touched.Count));
        Assert.Equal(0, trim.Missed);
        Assert.Contains(mode == MetalRenderHost.ReachTrimOn ? " da_named=1 " : " da_named=2 ", rig.Host.DescribeDeviceAddressReachCounters());
    }

    /// <summary>
    /// A pointer nothing evaluated may read zero in the granule left out, once (or what is there, as long as the driver has not let
    /// go of it), and then what is there; verify never leaves it out.
    /// </summary>
    [Theory]
    [InlineData(MetalRenderHost.ReachTrimOn)]
    [InlineData(MetalRenderHost.ReachTrimVerify)]
    public void ALookupInAGranuleLeftOutIsCountedAndNamesIt(int mode)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        LeaveTheSecondGranuleAlone(rig, mode);

        Assert.Contains(Load(rig, rig.Memory.Origin + (8 * Mebibyte), 32 * Mebibyte), mode == MetalRenderHost.ReachTrimOn ? [0u, Behind] : new[] { Behind });
        Assert.Equal(Behind, Load(rig, rig.Memory.Origin + (8 * Mebibyte), 32 * Mebibyte));
        Assert.Equal((2, 2, 1L), (rig.Host.ReachTrim!.Wanted.Count, rig.Host.ReachTrim.Touched.Count, rig.Host.ReachTrim.Missed));
        // For good, however long nothing comes back to it.
        _now += 9 * MetalReachTrim.FreshMilliseconds;
        Assert.Equal(Behind, Load(rig, rig.Memory.Origin + (8 * Mebibyte), 32 * Mebibyte));
        Assert.Equal(1, rig.Host.ReachTrim.Missed);
        Output.WriteLine(rig.Host.DescribeDeviceAddressReachCounters());
        Assert.Empty(rig.Fatals);
    }

    /// <summary>An evaluated range names the granule left out before its first access.</summary>
    [Theory]
    [InlineData(MetalRenderHost.ReachTrimOn)]
    [InlineData(MetalRenderHost.ReachTrimVerify)]
    public void AnEvaluatedRangeReadsTheGranuleLeftOutAtOnce(int mode)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        LeaveTheSecondGranuleAlone(rig, mode);

        Assert.Equal(Behind, Load(rig, rig.Memory.Origin + (40 * Mebibyte)));
        Assert.Equal(Near, Load(rig, rig.Memory.Origin + (24 * Mebibyte)));
        Assert.Equal((2, 0L), (rig.Host.ReachTrim!.Wanted.Count, rig.Host.ReachTrim.Missed));
        Assert.Empty(rig.Fatals);
    }

    /// <summary>A reach below the floor is named whole, as without the trim, and so it is once the switch goes off.</summary>
    [Fact]
    public void ASmallReachAndTheSwitchLeaveEverythingNamed()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        LeaveTheSecondGranuleAlone(rig, MetalRenderHost.ReachTrimOn);
        rig.Host.ReachTrimMode = MetalRenderHost.ReachTrimOff;
        Assert.Equal(0u, Load(rig, rig.Memory.Origin + (4 * Mebibyte)));
        Assert.Null(rig.Host.ReachTrim);
        Assert.Equal(Behind, Load(rig, rig.Memory.Origin + (8 * Mebibyte), 32 * Mebibyte));

        rig.Host.ReachTrimMode = MetalRenderHost.ReachTrimOn;
        rig.Host.ReachTrimFloor = 1024 * Mebibyte;
        Assert.Equal(Behind, Load(rig, rig.Memory.Origin + (8 * Mebibyte), 32 * Mebibyte));
        Assert.Null(rig.Host.ReachTrim);
        Assert.Empty(rig.Fatals);
    }
}
