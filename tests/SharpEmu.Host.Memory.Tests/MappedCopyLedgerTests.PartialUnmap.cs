// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Host.Memory.Tests;

public sealed unsafe partial class MappedCopyLedgerTests
{
    // Unmapping a part of a view ends every copy made through the whole view, and leaves the other part to copy from at
    // its own place in the backing.
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void APartialUnmapKeepsTheRestCopyable(int gone)
    {
        using var state = new State();
        state.Map(size: 2 * State.Page);
        var kept = State.Address + (ulong)(1 - gone) * State.Page;
        var removed = State.Address + (ulong)gone * State.Page;
        var before = state.Copy(kept);
        Unmap(state, removed, State.Page, succeeds: true);

        Assert.False(state.Ledger.IsCurrent(state.Backing, before));
        var after = state.Copy(kept, State.Page);
        Assert.Equal((ulong)(1 - gone) * State.Page, after.Segments[0].MappingBackingOffset);
        Assert.NotEqual(before.Segments[0].MappingIncarnation, after.Segments[0].MappingIncarnation);
        Assert.True(state.Ledger.IsCurrent(state.Backing, after));
        Refused(state, removed, 16);
        Refused(state, State.Address, 2 * State.Page);

        // The place is free for another view, and the rest goes like any view.
        state.Map(removed, State.Page, 0);
        state.Copy(removed);
        Unmap(state, kept, State.Page, succeeds: true);
        Refused(state, kept, 16);
        state.Copy(removed);
    }

    // The rights of the rest are the ones it had, not those of a new view.
    [Fact]
    public void ThePartKeptKeepsItsRights()
    {
        using var state = new State();
        state.Map(size: 2 * State.Page, protection: HostPageProtection.ReadOnly);
        Unmap(state, State.Address, State.Page, succeeds: true);
        Assert.Equal(GuestPageProtection.Read, state.Copy(State.Address + State.Page).Segments[0].GuestAccess);
    }

    // A failed host call may have changed anything: no part of the view is offered again.
    [Fact]
    public void AFailedPartialUnmapPublishesNothing()
    {
        using var state = new State();
        state.Map(size: 2 * State.Page);
        Unmap(state, State.Address, State.Page, succeeds: false);
        Refused(state, State.Address, 16);
        Refused(state, State.Address + State.Page, 16);
    }

    // An unmap smaller than the kernel's page takes that page with it.
    [Fact]
    public void ThePartKeptStartsAtAKernelPage()
    {
        using var state = new State();
        state.Map(size: 2 * State.Page);
        Unmap(state, State.Address + 4096, 4096, succeeds: true);
        Refused(state, State.Address, 16);
        state.Copy(State.Address + State.Page);
    }

    // As MacHostViews.UnmapView does it, without the system call.
    private static void Unmap(State state, ulong address, ulong size, bool succeeds)
    {
        lock (state.Gate)
        {
            var kept = state.Ledger.PreparePartsKept(address, size);
            Assert.True(state.Ledger.BeforeNativeEffect(address, size));
            if (succeeds) state.Ledger.PublishPartsKept(kept);
        }
    }

    private static void Refused(State state, ulong address, ulong size)
    {
        var result = state.Ledger.TryReadMappedCopy(state.Backing, address, size, address, new byte[checked((int)size)], out var observation);
        Assert.NotEqual(CpuMappedCopyResult.Copied, result);
        Assert.Null(observation);
    }
}
