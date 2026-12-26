// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Two dispatches of one queue without a wait between them, one of which samples textures through the bindless heap
/// (DispatchChain.HeapCause, MetalRenderHost.HeapOverlap.cs): they run beside each other unless the other one writes what
/// lies under a texture of the heap, and a texture written right before the read is read with its new texels however it was
/// written.
/// </summary>
public sealed class HeapOverlapSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const int Lanes = BindlessHeapSceneTests.Lanes;
    private const uint Rgba8 = 56;
    private const uint Extent = 8;
    private const int Textures = 4;
    private const int TextureBytes = 0x10000;
    // The linear rows of 8 texels are 256 bytes apart.
    private const uint WordsPerRow = 64;
    private readonly (LiveSwitch Switch, int Value)[] _saved =
        [.. new[] { LiveSwitches.OverlapBuffersApart, LiveSwitches.OverlapSameProgram, LiveSwitches.OverlapHeap, LiveSwitches.OverlapSameOutputs }
            .Select(static live => (live, live.Value))];
    private readonly bool _linearViews = MetalLinearWindowView.Enabled;

    // One group of 8x8 threads: image[x, y] = (s8, 0, 1, 1).
    private static readonly uint[] StoreTexels =
    [
        0x7E080208,                // v_mov_b32_e32 v4, s8
        0x7E0A0280,                // v_mov_b32_e32 v5, 0
        0x7E0C02F2,                // v_mov_b32_e32 v6, 1.0
        0x7E0E02F2,                // v_mov_b32_e32 v7, 1.0
        0xF0201F08, 0x00000400,    // image_store v[4:7], v[0:1], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
        0xBF810000,                // s_endpgm
    ];

    // buffer[group * 64 + thread] = s4.
    private static readonly uint[] StoreWords =
        [0x8F068605, 0x4A020006, 0x7E040204, 0xE0702000, 0x80000201, 0xBF810000];

    public void Dispose()
    {
        foreach (var (live, value) in _saved)
        {
            live.SetNow(value);
        }

        MetalLinearWindowView.Enabled = _linearViews;
    }

    // A table of records, each naming the texture of its number, and what a wave that samples it stores.
    private sealed record View(ulong Block, ulong Output);

    private static ulong[] MakeTextures(SceneRig rig) =>
        [.. Enumerable.Range(0, Textures).Select(texture =>
        {
            var address = rig.Memory.Allocate(TextureBytes, TextureBytes);
            rig.Memory.Write<uint>(address, Enumerable.Repeat(Old(texture), TextureBytes / 4).ToArray());
            return address;
        })];

    private static uint Old(int texture) => 0xFF000000u | (uint)(0x20 + (0x10 * texture));

    private static View MakeView(SceneRig rig, ulong[] textures)
    {
        var view = new View(rig.Memory.Allocate(0x100), rig.Memory.Allocate(BindlessHeapSceneTests.KeyOffset + (Lanes * 4)));
        var table = rig.Memory.Allocate((ulong)textures.Length * BindlessHeapSceneTests.RecordBytes);
        for (var record = 0; record < textures.Length; record++)
        {
            rig.Memory.Write<uint>(table + ((ulong)record * BindlessHeapSceneTests.RecordBytes),
                [.. Descriptors.Texture(textures[record], Rgba8, Extent, Extent)[..4], 0, 0, 0, 0]);
        }

        rig.Memory.Write<uint>(view.Block + 0x10,
            [Descriptors.Lo(table), Descriptors.Hi(table) & 0xFFFF, (uint)textures.Length * BindlessHeapSceneTests.RecordBytes, 0x00038FAC]);
        rig.Memory.Write<uint>(view.Block + 0x20,
            [Descriptors.Lo(view.Output), Descriptors.Hi(view.Output) & 0xFFFF, BindlessHeapSceneTests.KeyOffset + (Lanes * 4), 0x00038FAC]);
        rig.Memory.Write<uint>(view.Block + 0x30, Descriptors.Sampler());
        rig.Memory.Write<uint>(view.Output + BindlessHeapSceneTests.KeyOffset, Enumerable.Range(0, Lanes).Select(lane => (uint)(lane % 2) << 4).ToArray());
        return view;
    }

    // Lane l samples record l % 2.
    private static ScenePm4 Sample(SceneRig rig, ScenePm4 pm4, View view) =>
        rig.Dispatch(pm4, BindlessHeapSceneTests.R128Program, [Descriptors.Lo(view.Block), Descriptors.Hi(view.Block)], 1, threadsX: Lanes);

    private static ScenePm4 StoreImage(SceneRig rig, ScenePm4 pm4, ulong texture, float red) =>
        rig.Dispatch(pm4, StoreTexels, [.. Descriptors.Texture(texture, Rgba8, Extent, Extent), BitConverter.SingleToUInt32Bits(red)],
            1, threadsX: Extent, threadsY: Extent, threadIdComponents: 1);

    private static ScenePm4 StoreBuffer(SceneRig rig, ScenePm4 pm4, ulong address, uint word) =>
        rig.Dispatch(pm4, StoreWords, [.. Descriptors.Buffer(address, 4, Extent * WordsPerRow), word], Extent);

    // The red channel lanes of record 0 and of record 1 read, each the same in all of its lanes.
    private static (float First, float Second) Reds(SceneRig rig, View view)
    {
        var words = rig.Read<float>(view.Output, Lanes * 4);
        Assert.Single(Enumerable.Range(0, Lanes / 2).Select(lane => words[lane * 8]).Distinct());
        Assert.Single(Enumerable.Range(0, Lanes / 2).Select(lane => words[(lane * 8) + 4]).Distinct());
        return (words[0], words[4]);
    }

    private static float Red(uint word) => (word & 0xFF) / 255f;

    private (long Overlapped, long Barriers) Run(SceneRig rig, params Func<int, ScenePm4>[] streams)
    {
        // Compute encoders become concurrent once the host has seen a dispatch that runs beside another.
        var apart = rig.Memory.Allocate(Extent * WordsPerRow * 8, 256);
        rig.Submit(StoreBuffer(rig, StoreBuffer(rig, new ScenePm4(), apart, 0), apart + (Extent * WordsPerRow * 4), 0));
        rig.Submit(streams[0](0));
        rig.Drain();
        rig.Submit(streams[0](0));
        rig.Drain();
        var before = rig.Host.GuestDispatchOrder;
        rig.Submit(streams[^1](1));
        rig.Drain();
        var after = rig.Host.GuestDispatchOrder;
        Assert.Empty(rig.Fatals);
        Output.WriteLine($"overlapped={after.Overlapped - before.Overlapped} barriers={after.Barriers - before.Barriers} " +
            DispatchChainTally.TakeOverlapReport());
        return (after.Overlapped - before.Overlapped, after.Barriers - before.Barriers);
    }

    private SceneRig? Begin(bool enabled)
    {
        var rig = CreateRig();
        LiveSwitches.OverlapBuffersApart.SetNow(0);
        LiveSwitches.OverlapSameProgram.SetNow(0);
        LiveSwitches.OverlapSameOutputs.SetNow(0);
        LiveSwitches.OverlapHeap.SetNow(enabled ? 1 : 0);
        return rig;
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATextureOfTheHeapWrittenByTheDispatchBeforeIsReadAfterIt(bool enabled)
    {
        using var rig = Begin(enabled);
        if (rig is null) return;
        var textures = MakeTextures(rig);
        var view = MakeView(rig, textures);
        var order = Run(rig, pass => Sample(rig, StoreImage(rig, new ScenePm4(), textures[1], pass == 0 ? 0.25f : 0.75f), view));

        Assert.Equal((0, 1), order);
        var (first, second) = Reds(rig, view);
        Assert.Equal(Red(Old(0)), first, 0.01);
        Assert.Equal(0.75, second, 0.01);
    }

    // The gain: nothing under the heap's textures is written.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnImageOutsideTheHeapIsWrittenBesideTheRead(bool enabled)
    {
        using var rig = Begin(enabled);
        if (rig is null) return;
        var textures = MakeTextures(rig);
        var view = MakeView(rig, textures);
        var other = rig.Memory.Allocate(TextureBytes, TextureBytes);
        var order = Run(rig, pass => Sample(rig, StoreImage(rig, new ScenePm4(), other, pass == 0 ? 0.25f : 0.75f), view));

        Assert.Equal(enabled ? (1, 0) : (0, 1), order);
        var (first, second) = Reds(rig, view);
        Assert.Equal(Red(Old(0)), first, 0.01);
        Assert.Equal(Red(Old(1)), second, 0.01);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATextureOfTheHeapIsWrittenAfterTheDispatchThatReadsIt(bool enabled)
    {
        using var rig = Begin(enabled);
        if (rig is null) return;
        var textures = MakeTextures(rig);
        var view = MakeView(rig, textures);
        // Each stream leaves its colour for the next one to read.
        var order = Run(rig, pass => StoreImage(rig, Sample(rig, new ScenePm4(), view), textures[1], pass == 0 ? 0.25f : 0.75f));

        Assert.Equal((0, 1), order);
        Assert.Equal(0.25, Reds(rig, view).Second, 0.01);
        rig.Submit(Sample(rig, new ScenePm4(), view));
        Assert.Equal(0.75, Reds(rig, view).Second, 0.01);
    }

    // The heap takes the texture while the reader is prepared, behind the dispatch that writes it.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATextureThatJoinsTheHeapBetweenTheDispatchesIsReadAfterItsWrite(bool enabled)
    {
        using var rig = Begin(enabled);
        if (rig is null) return;
        var textures = MakeTextures(rig);
        var target = rig.Memory.Allocate(TextureBytes, TextureBytes);
        var view = MakeView(rig, textures);
        var late = MakeView(rig, [textures[0], target, textures[2]]);
        var order = Run(rig, _ => Sample(rig, StoreImage(rig, new ScenePm4(), target, 0.25f), view),
            _ => Sample(rig, StoreImage(rig, new ScenePm4(), target, 0.75f), late));

        Assert.Equal((0, 1), order);
        var (first, second) = Reds(rig, late);
        Assert.Equal(Red(Old(0)), first, 0.01);
        Assert.Equal(0.75, second, 0.01);
    }

    // The bytes of a heap texture written as a buffer: by a texture that reads them in place, the two are ordered here; one
    // with storage of its own takes them in a copy between the two, which orders itself.
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void ABufferWrittenOverATextureOfTheHeapIsReadThroughTheTexture(bool inPlace, bool enabled)
    {
        MetalLinearWindowView.Enabled = inPlace;
        using var rig = Begin(enabled);
        if (rig is null) return;
        var textures = MakeTextures(rig);
        var view = MakeView(rig, textures);
        const uint before = 0xFF000011;
        const uint after = 0xFF0000EE;
        var order = Run(rig, pass => Sample(rig, StoreBuffer(rig, new ScenePm4(), textures[1], pass == 0 ? before : after), view));

        var heap = ((IRenderHost)rig.Host).HeapTextures!;
        Assert.Equal(inPlace, heap.HoldsInPlace(heap.Removals));
        if (inPlace)
        {
            Assert.Equal((0, 1), order);
        }
        else
        {
            // The copy ends the encoder both dispatches would have shared.
            Assert.Equal(0, order.Overlapped);
        }

        var (first, second) = Reds(rig, view);
        Assert.Equal(Red(Old(0)), first, 0.01);
        Assert.Equal(Red(after), second, 0.01);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ABufferWrittenOverATextureTheDispatchBeforeReadsLeavesItItsTexels(bool inPlace)
    {
        MetalLinearWindowView.Enabled = inPlace;
        using var rig = Begin(enabled: true);
        if (rig is null) return;
        var textures = MakeTextures(rig);
        var view = MakeView(rig, textures);
        const uint before = 0xFF000011;
        const uint after = 0xFF0000EE;
        var order = Run(rig, pass => StoreBuffer(rig, Sample(rig, new ScenePm4(), view), textures[1], pass == 0 ? before : after));

        Assert.Equal(inPlace ? 0 : 1, order.Overlapped);
        Assert.Equal(Red(before), Reds(rig, view).Second, 0.01);
        rig.Submit(Sample(rig, new ScenePm4(), view));
        Assert.Equal(Red(after), Reds(rig, view).Second, 0.01);
    }
}
