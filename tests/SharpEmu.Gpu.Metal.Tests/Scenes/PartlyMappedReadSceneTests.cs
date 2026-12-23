// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Raw reads over a range that is mapped only in part (upstream B5-18, 8b5ac76eb "Bind buffer reads over partly mapped
/// reservations"): the binding is clamped to the mapped prefix (IRenderHost.ClampMappedSize, MetalRenderHost.cs) and the
/// GPU is never pointed past it. A storage V# that starts unmapped binds as null (upstream b9fefb9b8); a vertex or
/// indirect range that does is refused loudly.
/// </summary>
public sealed class PartlyMappedReadSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{

    // BUFFER_LOAD_FORMAT_XYZW of record s0 from the V# in s[8:11], stored as read to the V# in s[12:15].
    private static readonly uint[] LoadIndexedFormat =
    [
        0x7E020200,
        0xE00C2000, 0x80020401,
        0xE0700000, 0x80030400,
        0xE0700004, 0x80030500,
        0xE0700008, 0x80030600,
        0xE070000C, 0x80030700,
        0xBF810000,
    ];

    private static ulong MappedEnd => SceneMemory.Base + SceneMemory.Size;

    [Theory]
    [InlineData(0x40UL, 0x10000UL, 0x40UL)]
    [InlineData(0x1000UL, 0x1001UL, 0x1000UL)]
    [InlineData(0x1000UL, 0x1000UL, 0x1000UL)]
    [InlineData(0x10UL, 0x7FFF_FFFF_0000UL, 0x10UL)]
    public void ARangeRunningPastTheMappedPrefixIsClampedToIt(ulong mappedBytes, ulong requested, ulong expected)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        Assert.Equal(expected, rig.Host.ClampMappedSize(MappedEnd - mappedBytes, requested));
        Assert.Empty(rig.Fatals);
    }

    [Fact]
    public void ARangeMappedWholeIsReturnedUnchanged()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var address = rig.Memory.Allocate(0x2000, 0x1000);
        Assert.Equal(0x2000UL, rig.Host.ClampMappedSize(address, 0x2000));
    }

    [Theory]
    [InlineData(0UL, 0x100UL)]
    [InlineData(0x10000UL, 0x100UL)]
    public void ARangeThatStartsUnmappedIsRefusedLoudly(ulong beyondEnd, ulong size)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var address = beyondEnd == 0 ? 0 : MappedEnd + beyondEnd;
        var fatal = Assert.Throws<SceneFatalException>(() => rig.Host.ClampMappedSize(address, size));
        Assert.Contains("starts in unmapped memory", fatal.Message);
        Assert.Single(rig.Fatals);
    }

    [Fact]
    public void ARawBufferReadWhoseRangeRunsPastTheMappedPrefixStillReadsTheMappedRecords()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        // Four 16-byte records are mapped; the V# claims 4096.
        const uint stride = 16;
        var input = MappedEnd - (4 * stride);
        var bytes = new byte[4 * stride];
        for (var at = 0; at < bytes.Length; at++)
        {
            bytes[at] = (byte)((at * 37) + 11);
        }

        rig.Memory.Write<byte>(input, bytes);
        var result = rig.Memory.Allocate(16, 256);
        rig.Memory.Write<uint>(result, [0, 0, 0, 0]);
        var userData = new uint[16];
        userData[0] = 2;
        Descriptors.Buffer(input, stride, 4096, 77).CopyTo(userData, 8);
        Descriptors.Buffer(result, 4, 4, format: 20).CopyTo(userData, 12);
        rig.Submit(rig.Dispatch(new ScenePm4(), LoadIndexedFormat, userData, 1));
        Assert.Empty(rig.Fatals);
        Assert.Equal(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(bytes.AsSpan(2 * (int)stride, 16)).ToArray(),
            rig.Read<uint>(result, 4));
    }

    private static uint[] LoadUserData(ulong input, ulong result, uint record)
    {
        var userData = new uint[16];
        userData[0] = record;
        Descriptors.Buffer(input, 16, 16, 77).CopyTo(userData, 8);
        Descriptors.Buffer(result, 4, 4, format: 20).CopyTo(userData, 12);
        return userData;
    }

    // The console reads a V# only when an instruction uses it, so a slot the shader skips can hold any address. The same
    // descriptor has to see the memory once the game maps it.
    [Fact]
    public void AStorageReadThatStartsUnmappedReadsZeroUntilTheRangeIsMapped()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        var input = rig.Memory.Allocate(0x4000, 0x4000);
        rig.Memory.Write<uint>(input + 32, [11, 22, 33, 44]);
        var result = rig.Memory.Allocate(16, 256);
        rig.Memory.Write<uint>(result, [9, 9, 9, 9]);
        rig.UnmapRange(input, 0x4000);
        var program = new ScenePm4();
        for (var pass = 0; pass < 3; pass++) rig.Dispatch(program, LoadIndexedFormat, LoadUserData(input, result, 2), 1);
        rig.Submit(program);

        Assert.Empty(rig.Fatals);
        Assert.Equal([0u, 0u, 0u, 0u], rig.Read<uint>(result, 4));
        Assert.NotEqual(0, rig.Host.UnmappedBufferNullBindings);

        rig.MapRange(input, 0x4000);
        rig.Submit(rig.Dispatch(new ScenePm4(), LoadIndexedFormat, LoadUserData(input, result, 2), 1));

        Assert.Empty(rig.Fatals);
        Assert.Equal([11u, 22u, 33u, 44u], rig.Read<uint>(result, 4));
    }

    [Fact]
    public void AStorageWriteThatStartsUnmappedIsDropped()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var input = rig.Memory.Allocate(256, 256);
        rig.Memory.Write<uint>(input, [1, 2, 3, 4]);
        var result = rig.Memory.Allocate(16, 256);
        rig.Memory.Write<uint>(result, [9, 9, 9, 9]);
        rig.Submit(rig.Dispatch(new ScenePm4(), LoadIndexedFormat, LoadUserData(input, MappedEnd + 0x10000, 0), 1));
        rig.Submit(rig.Dispatch(new ScenePm4(), LoadIndexedFormat, LoadUserData(input, result, 0), 1));

        Assert.Empty(rig.Fatals);
        Assert.Equal([1u, 2u, 3u, 4u], rig.Read<uint>(result, 4));
    }
}
