// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Host;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The render host with its encoder calls in a ring (SHARPEMU_METAL_V2_ENCODE_THREAD, MetalRenderHost.EncodeRing.cs):
/// the guest sees the same bytes whoever encodes, the switch is taken between command buffers, a wait for the GPU never
/// needs the ring's thread, and a disposed host leaves none behind. The whole scene suite runs with the switch set too.
/// </summary>
public sealed class EncodeRingSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint Size = 32;
    private const uint Words = 64;
    private readonly bool _passProfile = MetalRenderHost.PassProfileEnabled;

    // buffer[group * 64 + thread] = s4.
    private static readonly uint[] StoreUserWord =
        [0x8F068605, 0x4A020006, 0x7E040204, 0xE0702000, 0x80000201, 0xBF810000];

    // target[thread] = source[thread].
    private static readonly uint[] LoadAndStore =
        [0xE0302000, 0x80000100, 0xBF8C3F70, 0xE0702000, 0x80010100, 0xBF810000];

    public void Dispose() => MetalRenderHost.PassProfileEnabled = _passProfile;

    private static ScenePm4 Frame(SceneRig rig, ulong target, ulong first, ulong second, uint turn)
    {
        var pm4 = new ScenePm4();
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        for (var draw = 0u; draw < 6; draw++)
        {
            var part = ((turn * 6) + draw + 1) / 32f;
            rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, part, 1 - part, draw / 6f));
            rig.Dispatch(pm4, StoreUserWord, [.. Descriptors.Buffer(first, 4, Words), (turn * 100) + draw], 1);
            rig.Dispatch(pm4, LoadAndStore, [.. Descriptors.Buffer(first, 4, Words), .. Descriptors.Buffer(second + (draw * Words * 4), 4, Words)], 1);
        }

        return pm4;
    }

    private static byte[] Frames(SceneRig rig, Func<uint, int> mode)
    {
        var target = rig.ColorTarget(Size, Size);
        var first = rig.Memory.Allocate(Words * 4, 256);
        var second = rig.Memory.Allocate(Words * 4 * 6, 256);
        var seen = new List<byte>();
        for (var turn = 0u; turn < 4; turn++)
        {
            rig.Host.EncodeMode = mode(turn);
            rig.Submit(Frame(rig, target, first, second, turn));
            seen.AddRange(rig.Read(first, (int)Words * 4));
            seen.AddRange(rig.Read(second, (int)Words * 4 * 6));
            seen.AddRange(rig.ReadImage(target, Size, Size));
        }

        Assert.Empty(rig.Fatals);
        return [.. seen];
    }

    [Fact]
    public void TheGuestSeesTheSameBytesWhoeverEncodes()
    {
        byte[] direct;
        using (var rig = CreateRig())
        {
            if (rig is null) return;
            direct = Frames(rig, _ => 0);
            Assert.True(direct.AsSpan().IndexOfAnyExcept((byte)0) >= 0);
        }

        // The last one changes hands with every frame, and all of them with a buffer open and with none.
        foreach (var mode in new Func<uint, int>[] { _ => 1, _ => 2, turn => (int)(turn + 1) % 3 })
        {
            using var rig = CreateRig()!;
            Assert.Equal(direct, Frames(rig, mode));
            Assert.True(rig.Host.EncodeRing!.Counters.Records > 50);
        }
    }

    [Fact]
    public void AWaitForTheGpuDoesNotNeedTheRingsThread()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var target = rig.ColorTarget(Size, Size);
        var first = rig.Memory.Allocate(Words * 4, 256);
        var second = rig.Memory.Allocate(Words * 4 * 6, 256);
        rig.Host.EncodeMode = 2;
        rig.Submit(Frame(rig, target, first, second, 0));
        var ring = rig.Host.EncodeRing!;
        Assert.True(SpinWait.SpinUntil(() => ring.IsParked, 5000));
        ring.HoldsWakes = true;
        rig.Submit(Frame(rig, target, first, second, 1));
        Assert.All(rig.Read<uint>(first, (int)Words), word => Assert.Equal(105u, word));
        Assert.True(ring.IsParked);
        Assert.True(ring.Drains(MetalDrainCause.Wait) > 0);
        Assert.Empty(rig.Fatals);
    }

    // The profile looks at Metal's encoders as they open and close, so its buffers are not recorded.
    [Fact]
    public void ThePassProfileSwitchesTheRingOff()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var target = rig.ColorTarget(Size, Size);
        var first = rig.Memory.Allocate(Words * 4, 256);
        var second = rig.Memory.Allocate(Words * 4 * 6, 256);
        rig.Host.EncodeMode = 2;
        rig.Submit(Frame(rig, target, first, second, 0));
        var before = rig.Host.EncodeRing!.Counters.Records;
        Assert.True(before > 0);
        MetalRenderHost.PassProfileEnabled = true;
        rig.Submit(Frame(rig, target, first, second, 1));
        Assert.Equal(before, rig.Host.EncodeRing!.Counters.Records);
        MetalRenderHost.PassProfileEnabled = false;
        rig.Submit(Frame(rig, target, first, second, 2));
        Assert.True(rig.Host.EncodeRing!.Counters.Records > before);
        Assert.All(rig.Read<uint>(first, (int)Words), word => Assert.Equal(205u, word));
        Assert.Empty(rig.Fatals);
    }

    [Fact]
    public void ADisposedHostEndsTheRingsThreadWithWorkStillInIt()
    {
        var baseline = HostThreadLifetime.Live(MetalEncodeRing.ThreadName);
        for (var turn = 0; turn < 4; turn++)
        {
            var rig = CreateRig();
            if (rig is null) return;
            var target = rig.ColorTarget(Size, Size);
            var first = rig.Memory.Allocate(Words * 4, 256);
            var second = rig.Memory.Allocate(Words * 4 * 6, 256);
            rig.Host.EncodeMode = 2;
            rig.Submit(Frame(rig, target, first, second, 0));
            Assert.Equal(baseline + 1, HostThreadLifetime.Live(MetalEncodeRing.ThreadName));
            var ring = rig.Host.EncodeRing!;
            Assert.True(SpinWait.SpinUntil(() => ring.IsParked, 5000));
            ring.HoldsWakes = true;
            rig.Enqueue(Frame(rig, target, first, second, 1).ToArray());
            rig.RecordPending();
            Assert.True(ring.HasUnplayed);
            rig.Dispose();
            Assert.False(ring.HasUnplayed);
            Assert.Empty(rig.Fatals);
            Assert.Empty(rig.Host.KeptOnDispose);
            Assert.True(SpinWait.SpinUntil(() => HostThreadLifetime.Live(MetalEncodeRing.ThreadName) == baseline, 5000));
        }
    }
}
