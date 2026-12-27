// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Dispatches that take turns the way an acceleration structure build does: each reads the record count of the buffer it
/// stores to from a header, and stores the count of the next through a V# only its lanes know (DeviceBindingPlan).
/// </summary>
public sealed class DeviceBindingSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Lanes = 64;
    private const uint FirstCount = 5;
    private const uint Grows = 3;
    private const uint Untouched = 0xCCCC_CCCC;

    // s[0:1] the header, s[2:3] the target, s4 the marker.
    // target[i] = marker + i for i < count; header.count = count + grows[i], where the header holds the address of grows. The V#
    // of that last store comes from the lanes, which nothing on the host evaluates.
    private static readonly uint[] Step =
    [
        0xF4000500, 0xFA00007C,     // s_load_dword s20, s[0:1], 0x7c
        0xF4040300, 0xFA000058,     // s_load_dwordx2 s[12:13], s[0:1], 0x58
        0xBF8CC07F,                 // s_waitcnt lgkmcnt(0)
        0xBE880302,                 // s_mov_b32 s8, s2
        0x8809FF03, 0x00040000,     // s_or_b32 s9, s3, 0x40000
        0xBE8A0314,                 // s_mov_b32 s10, s20
        0xBE8B03FF, 0x00016204,     // s_mov_b32 s11, 0x16204
        0x4A020004,                 // v_add_nc_u32_e32 v1, s4, v0
        0xE0702000, 0x80020100,     // buffer_store_dword v1, v0, s[8:11], 0 idxen
        0x880DFF0D, 0x00040000,     // s_or_b32 s13, s13, 0x40000
        0xBE8E03C0,                 // s_mov_b32 s14, 64
        0xBE8F030B,                 // s_mov_b32 s15, s11
        0xE0302000, 0x80030200,     // buffer_load_dword v2, v0, s[12:15], 0 idxen
        0xBF8C3F70,                 // s_waitcnt vmcnt(0)
        0x8015FF00, 0x0000007C,     // s_add_u32 s21, s0, 0x7c
        0x2C0A009F,                 // v_lshrrev_b32_e32 v5, 31, v0
        0x4A0A0A15,                 // v_add_nc_u32_e32 v5, s21, v5
        0x7E200505,                 // v_readfirstlane_b32 s16, v5
        0x7E0C0201,                 // v_mov_b32_e32 v6, s1
        0x380C0CFF, 0x00040000,     // v_or_b32_e32 v6, 0x40000, v6
        0x7E220506,                 // v_readfirstlane_b32 s17, v6
        0xBE920381,                 // s_mov_b32 s18, 1
        0xBE93030B,                 // s_mov_b32 s19, s11
        0x4A060414,                 // v_add_nc_u32_e32 v3, s20, v2
        0x7E080280,                 // v_mov_b32_e32 v4, 0
        0xE0702000, 0x80040304,     // buffer_store_dword v3, v4, s[16:19], 0 idxen
        0xBF810000,                 // s_endpgm
    ];

    private sealed record Scene(ulong Header, ulong[] Targets);

    private static Scene Make(SceneRig rig, int steps)
    {
        var header = rig.Memory.Allocate(256, 256);
        var grows = rig.Memory.Allocate(Lanes * 4, 256);
        rig.Memory.Write<uint>(grows, Enumerable.Repeat(Grows, (int)Lanes).ToArray());
        rig.Memory.Write<uint>(header + 0x58, [Descriptors.Lo(grows), Descriptors.Hi(grows)]);
        rig.Memory.Write<uint>(header + 0x7C, [FirstCount]);
        return new(header, Enumerable.Range(0, steps).Select(_ => rig.Memory.Allocate(Lanes * 4, 256)).ToArray());
    }

    // Every step in one submission, over cleared targets; what each stored, and the count they left. packetsFirst: the packets
    // are read before a step is recorded, so that no wait is one of theirs.
    private void Run(SceneRig rig, Scene scene, uint marker, uint count, bool packetsFirst = false)
    {
        var pm4 = new ScenePm4();
        for (var step = 0; step < scene.Targets.Length; step++)
        {
            var target = scene.Targets[step];
            rig.Memory.Write<uint>(target, Enumerable.Repeat(Untouched, (int)Lanes).ToArray());
            rig.Dispatch(pm4, Step, [Descriptors.Lo(scene.Header), Descriptors.Hi(scene.Header), Descriptors.Lo(target), Descriptors.Hi(target), marker + ((uint)step << 8)], 1);
            pm4.Event(ScenePm4.EventCsPartialFlush);
        }

        rig.Enqueue(pm4.ToArray());
        if (packetsFirst) rig.ReadPackets();
        rig.Drain();
        Assert.Empty(rig.Fatals);
        for (var step = 0; step < scene.Targets.Length; step++, count += Grows)
        {
            var expected = Enumerable.Range(0, (int)Lanes).Select(lane => lane < count ? marker + ((uint)step << 8) + (uint)lane : Untouched).ToArray();
            var stored = rig.Read<uint>(scene.Targets[step], (int)Lanes);
            Assert.True(expected.SequenceEqual(stored), $"step {step}, count {count}: {string.Join(" ", stored.Select(static word => word.ToString("X8")))}");
        }

        Assert.Equal(count, rig.Read<uint>(scene.Header + 0x7C, 1)[0]);
    }

    [Fact]
    public void AChainOfStepsWaitsOnceForACountAndThenNeverAgain()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const int steps = 4;
        var scene = Make(rig, steps);
        var waits = rig.Host.ReadRangeWaits;
        Run(rig, scene, 0x1000_0000, FirstCount);
        Output.WriteLine($"waits: first {rig.Host.ReadRangeWaits - waits}");

        // Every step now stores through words only the GPU has seen.
        for (var pass = 1u; pass <= 3; pass++)
        {
            waits = rig.Host.ReadRangeWaits;
            Run(rig, scene, 0x1000_0000 + (pass << 20), FirstCount + (pass * steps * Grows), packetsFirst: true);
            Assert.Equal(waits, rig.Host.ReadRangeWaits);
        }
    }
}
