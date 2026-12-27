// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A 256-byte header a program binds whole and stores one word of, with the V# of the next program in other words of it: only
/// the stored word is waited for (MetalRenderHost.FixedStores.cs, SHARPEMU_METAL_V2_FIXED_STORE_RECORDS).
/// </summary>
public sealed class FixedStoreSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint HeaderBytes = 0x100;
    private const uint DescriptorAt = 0x40;
    private const uint Words = 64;
    private const uint Mark = 0xA000_0000;

    // v0 = s4, stored `offset` bytes into the buffer at s[0:3].
    private static uint[] StoreAt(uint offset) => [0x7E040204, 0xE0700000 | offset, 0x80000200, 0xBF810000];

    // The same, and again at the record v0 names (idxen).
    private static uint[] StoreAtAndByIndex(uint offset) => [0x7E040204, 0xE0700000 | offset, 0x80000200, 0xE0702000 | offset, 0x80000200, 0xBF810000];

    // The V# at s[0:1]; buffer[thread] = s2 + thread.
    private static readonly uint[] StoreThroughHeader =
        [0xF4080200, 0xFA000000, 0xBF8CC07F, 0x4A020002, 0xE0702000, 0x80020100, 0xBF810000];

    private readonly int _fixedStores = LiveSwitches.FixedStoreRecords.Value;
    private readonly int _constantReads = LiveSwitches.ConstantReads.Value;

    public void Dispose()
    {
        LiveSwitches.FixedStoreRecords.SetNow(_fixedStores);
        LiveSwitches.ConstantReads.SetNow(_constantReads);
    }

    private sealed record Scene(ulong Header, ulong[] Targets);

    private (SceneRig, Scene)? Begin(bool on)
    {
        LiveSwitches.FixedStoreRecords.SetNow(on ? 1 : 0);
        LiveSwitches.ConstantReads.SetNow(0);
        if (CreateRig() is not { } rig) return null;
        rig.Host.AssumeGpuBusy = true;
        var scene = new Scene(rig.Memory.Allocate(HeaderBytes, 256), [rig.Memory.Allocate(Words * 4, 256), rig.Memory.Allocate(Words * 4, 256)]);
        rig.Memory.Write<uint>(scene.Header + DescriptorAt, Descriptors.Buffer(scene.Targets[0], 4, Words));
        return (rig, scene);
    }

    private static uint[] Header(Scene scene, uint word) => [.. Descriptors.Buffer(scene.Header, (int)HeaderBytes, 1), word];

    // `before` and then the program that stores through the header's V#. The target it used, and the waits.
    private (int Target, long Waits) Run(SceneRig rig, Scene scene, ScenePm4 before)
    {
        var waits = rig.Host.ReadRangeWaits;
        rig.Dispatch(before, StoreThroughHeader,
            [Descriptors.Lo(scene.Header + DescriptorAt), Descriptors.Hi(scene.Header + DescriptorAt), Mark], 1);
        rig.Enqueue(before.ToArray());
        rig.Drain();
        Assert.Empty(rig.Fatals);
        Output.WriteLine($"waits={rig.Host.ReadRangeWaits - waits} fixed={rig.Host.FixedStoreCounters}");
        return (Array.FindIndex(scene.Targets, at => rig.Read<uint>(at, 1)[0] == Mark), rig.Host.ReadRangeWaits - waits);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AWordBesideTheStoredOneIsReadWithoutAWait(bool on)
    {
        if (Begin(on) is not var (rig, scene)) return;
        using (rig)
        {
            var (target, waits) = Run(rig, scene, rig.Dispatch(new ScenePm4(), StoreAt(0x80), Header(scene, 77), 1));
            Assert.Equal((0, on), (target, waits == 0));
            Assert.Equal(77u, rig.Read<uint>(scene.Header + 0x80, 1)[0]);
            Assert.Equal((on ? 1L : 0L, 0L), (rig.Host.FixedStoreCounters.Buffers, rig.Host.FixedStoreCounters.Refused));
        }
    }

    // The stored word is the low half of the V#'s address: the reader has to use the address the program made.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheStoredWordIsWaitedFor(bool on)
    {
        if (Begin(on) is not var (rig, scene)) return;
        using (rig)
        {
            Assert.Equal(scene.Targets[0] >> 32, scene.Targets[1] >> 32);
            var (target, waits) = Run(rig, scene, rig.Dispatch(new ScenePm4(), StoreAt(DescriptorAt), Header(scene, (uint)scene.Targets[1]), 1));
            Assert.Equal((1, true), (target, waits != 0));
        }
    }

    // Two programs, each with a word of its own: the newer one's record does not stand for the older one's.
    [Fact]
    public void AnEarlierProgramsWordIsWaitedForBehindALaterOne()
    {
        if (Begin(true) is not var (rig, scene)) return;
        using (rig)
        {
            var pm4 = rig.Dispatch(new ScenePm4(), StoreAt(DescriptorAt), Header(scene, (uint)scene.Targets[1]), 1);
            rig.Dispatch(pm4, StoreAt(DescriptorAt + 0x10), Header(scene, 5), 1);
            var (target, waits) = Run(rig, scene, pm4);
            Assert.Equal((1, true), (target, waits != 0));
        }
    }

    // One store with an index: the record of the header is the header.
    [Fact]
    public void AProgramThatAlsoStoresByIndexIsWaitedFor()
    {
        if (Begin(true) is not var (rig, scene)) return;
        using (rig)
        {
            var (target, waits) = Run(rig, scene, rig.Dispatch(new ScenePm4(), StoreAtAndByIndex(0x80), Header(scene, 77), 1));
            Assert.Equal((0, true, 0L), (target, waits != 0, rig.Host.FixedStoreCounters.Buffers));
        }
    }

    // What the command processor wrote is known until something else writes there. The program behind it binds the whole header.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void WhatTheCommandProcessorWroteStaysKnownBesideTheStore(bool on)
    {
        if (Begin(on) is not var (rig, scene)) return;
        using (rig)
        {
            var pm4 = rig.Dispatch(new ScenePm4(), StoreAt(0x80), Header(scene, 1), 1);
            var at = scene.Header + DescriptorAt;
            pm4.Packet(ScenePm4.OpWriteData, [1u << 8, (uint)at, (uint)(at >> 32), .. Descriptors.Buffer(scene.Targets[1], 4, Words)]);
            rig.Dispatch(pm4, StoreAt(0x80), Header(scene, 78), 1);
            var (target, waits) = Run(rig, scene, pm4);
            Assert.Equal((1, on), (target, waits == 0));
            Assert.Equal(78u, rig.Read<uint>(scene.Header + 0x80, 1)[0]);
        }
    }

    [Fact]
    public void OnlyAPlainBufferTheGpuWritesInPlaceIsNarrowed()
    {
        FixedBufferStores.Run[] runs = [new(0x10, 8), new(0x78, 8)];
        var plain = new BufferDescriptorWords(0x1000, HeaderBytes << 16, 1, 0x16204);
        Assert.True(MetalRenderHost.StoresOnly(runs, in plain, HeaderBytes, inPlace: true));
        // A staged copy goes back whole, stale words and all.
        Assert.False(MetalRenderHost.StoresOnly(runs, in plain, HeaderBytes, inPlace: false));
        Assert.False(MetalRenderHost.StoresOnly(runs, in plain, 0x7C, inPlace: true));
        // A store lands in the dword its address is in, which begins below the run here.
        Assert.False(MetalRenderHost.StoresOnly(runs, plain with { Word0 = plain.Word0 + 2 }, HeaderBytes, inPlace: true));
        Assert.False(MetalRenderHost.StoresOnly(runs, plain with { Word1 = plain.Word1 | 1u << 31 }, HeaderBytes, inPlace: true));
        Assert.False(MetalRenderHost.StoresOnly(runs, plain with { Word3 = plain.Word3 | 1u << 23 }, HeaderBytes, inPlace: true));
    }
}
