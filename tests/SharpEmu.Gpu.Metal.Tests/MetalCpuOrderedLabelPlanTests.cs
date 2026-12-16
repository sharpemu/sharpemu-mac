// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Copy = SharpEmu.Gpu.Metal.V2.MetalRenderHost.DeferredLabelCopy;
using Kind = SharpEmu.Gpu.Metal.V2.MetalRenderHost.LabelCopyKind;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// How a batch of held copies lands when a label in it follows a store the CPU cannot see yet
/// (<see cref="MetalRenderHost.PlanCpuOrderedLabels"/>): which copies go behind the CPU-visible barrier, and in what order.
/// No device: the plan is pure.
/// </summary>
public sealed class MetalCpuOrderedLabelPlanTests
{
    private const nint Staging = 0x100;
    private const nint Window = 0x200;

    private static Copy Store(ulong address, int bytes = 16, Kind kind = Kind.CpWrite, nint source = Staging, ulong sourceOffset = 0) =>
        new(source, sourceOffset, Window, address, bytes, address, CpuVisible: false, Kind: kind);

    private static Copy Label(ulong address) =>
        new(Staging, 0x800 + address, Window, address, sizeof(ulong), address, CpuVisible: false, Kind: Kind.EndOfPipe);

    private static (Copy[] Ordered, int[] Barriers) Plan(bool unpublished, params Copy[] copies)
    {
        var ordered = new List<Copy>();
        var barriers = new List<int>();
        MetalRenderHost.PlanCpuOrderedLabels(copies, unpublished, ordered, barriers);
        return (ordered.ToArray(), barriers.ToArray());
    }

    [Fact]
    public void LabelsWithNoStoreBeforeThemNeedNoPlan()
    {
        Assert.False(MetalRenderHost.NeedsCpuOrderedLabels([Label(0x10), Label(0x20)], storesUnpublished: false));
        Assert.False(MetalRenderHost.NeedsCpuOrderedLabels([Label(0x10), Store(0x40)], storesUnpublished: false));
        Assert.True(MetalRenderHost.NeedsCpuOrderedLabels([Store(0x40), Label(0x10)], storesUnpublished: false));
        Assert.True(MetalRenderHost.NeedsCpuOrderedLabels([Label(0x10)], storesUnpublished: true));
        Assert.True(MetalRenderHost.NeedsCpuOrderedLabels([Store(0x40, kind: Kind.Other), Label(0x10)], storesUnpublished: false));
    }

    // gpuflip's frame: the write, then the label behind the barrier.
    [Fact]
    public void ALabelAfterAWriteGoesBehindTheBarrier()
    {
        var store = Store(0x40);
        var label = Label(0x10);
        var (ordered, barriers) = Plan(false, store, label);
        Assert.Equal([store, label], ordered);
        Assert.Equal([1], barriers);
    }

    // Labels after a store move behind one barrier at the end, in their own order; a label before every store stays put,
    // and so does every store.
    [Fact]
    public void LabelsAfterAStoreMoveBehindOneBarrierInOrder()
    {
        var first = Label(0x10);
        var store = Store(0x40);
        var second = Label(0x20);
        var other = Store(0x80, kind: Kind.Other);
        var third = Label(0x20);
        var (ordered, barriers) = Plan(false, first, store, second, other, third);
        Assert.Equal([first, store, other, second, third], ordered);
        Assert.Equal([3], barriers);
    }

    // A store still unpublished from an earlier landing puts every label of the batch behind the barrier, first thing.
    [Fact]
    public void AnUnpublishedStoreBeforeTheBatchPutsTheBarrierFirst()
    {
        var label = Label(0x10);
        var (ordered, barriers) = Plan(true, label);
        Assert.Equal([label], ordered);
        Assert.Equal([0], barriers);
    }

    // A store over a label's bytes after it must win, and a copy reading them must see it: the batch is cut in stream
    // order, a barrier ahead of each label that follows a store.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ALabelALaterStoreMeetsIsCutInStreamOrder(bool overwrite)
    {
        var store = Store(0x40);
        var label = Label(0x10);
        var later = overwrite ? Store(0x10, bytes: 8) : Store(0x100, bytes: 8, kind: Kind.Other, source: Window, sourceOffset: 0x10);
        var store2 = Store(0x60);
        var label2 = Label(0x20);
        var (ordered, barriers) = Plan(false, store, label, later, store2, label2);
        Assert.Equal([store, label, later, store2, label2], ordered);
        Assert.Equal([1, 4], barriers);
    }
}
