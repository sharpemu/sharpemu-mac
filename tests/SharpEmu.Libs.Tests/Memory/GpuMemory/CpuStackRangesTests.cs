// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using Xunit;

namespace SharpEmu.Libs.Tests.Memory.GpuMemory;

[Collection(GpuMemoryStateCollection.Name)]
public sealed class CpuStackRangesTests : IDisposable
{
    private const GuestPageProtection ReadWrite = GuestPageProtection.Read | GuestPageProtection.Write;
    private const ulong Base = 0x10000, Page = TrackerLayout.PageBytes;

    private readonly Action<string> _previousFatal = PageGuard.OnFatal;
    private readonly List<string> _fatals = new();
    private readonly RecordingAddressSpace _space = new();

    public CpuStackRangesTests()
    {
        PageGuard.OnFatal = _fatals.Add;
    }

    public void Dispose()
    {
        PageGuard.OnFatal = _previousFatal;
    }

    [Fact]
    public void Ranges_MergeAcrossOwnersAndLeaveWithTheirOwner()
    {
        var stacks = new CpuStackRanges();
        Assert.True(stacks.Set(1, 0x11000, 0x13000, out var previous));
        Assert.Null(previous);
        Assert.True(stacks.Set(2, 0x12000, 0x14000, out _));
        Assert.True(stacks.Set(3, 0x20000, 0x21000, out _));
        Assert.Equal(new[] { (0x11000UL, 0x14000UL), (0x20000UL, 0x21000UL) }, stacks.Snapshot);
        Assert.Equal(1, CpuStackRanges.FirstEndingAfter(stacks.Snapshot, 0x14000));

        Assert.False(stacks.Set(3, 0x20000, 0x21000, out _));
        Assert.True(stacks.Set(3, 0x30000, 0x31000, out previous));
        Assert.Equal((0x20000UL, 0x21000UL), previous);

        Assert.True(stacks.Remove(1, out var removed));
        Assert.Equal((0x11000UL, 0x13000UL), removed);
        Assert.False(stacks.Remove(1, out _));
        Assert.Equal(new[] { (0x12000UL, 0x14000UL), (0x30000UL, 0x31000UL) }, stacks.Snapshot);
    }

    // Windows writes an exception's record below the stack pointer before any handler runs: watches leave a stack's
    // pages the guest's own access, and the pages around it the watched access.
    [Fact]
    public void Watches_LeaveStackPagesTheGuestAccess()
    {
        using var guard = new PageGuard(_space);
        guard.Permissions.Set(Base + 2 * Page, Page, GuestPageProtection.Read);
        guard.Stacks.Set(1, Base + Page, Base + 3 * Page, out _);

        // The read-only stack page keeps the access it has, so it is not protected again.
        guard.AddWatch(Base, 4 * Page, blockReads: false);
        Assert.Equal(new[]
        {
            (Base, Page, GuestPageProtection.Read),
            (Base + Page, Page, ReadWrite),
            (Base + 3 * Page, Page, GuestPageProtection.Read),
        }, _space.Protects);

        guard.AddWatch(Base + Page, Page, blockReads: true);
        Assert.Equal((Base + Page, Page, ReadWrite), _space.Protects[^1]);

        guard.Stacks.Remove(1, out _);
        guard.Reapply(Base, 4 * Page);
        // A run of pages ends where the guest's own access changes, as each run is applied with it.
        Assert.Equal(new[]
        {
            (Base, Page, GuestPageProtection.Read),
            (Base + Page, Page, GuestPageProtection.None),
            (Base + 2 * Page, Page, GuestPageProtection.Read),
            (Base + 3 * Page, Page, GuestPageProtection.Read),
        }, _space.Protects.GetRange(_space.Protects.Count - 4, 4));

        guard.RemoveWatch(Base + Page, Page, blockReads: true);
        guard.RemoveWatch(Base, 4 * Page, blockReads: false);
        Assert.Empty(_fatals);
    }

    // A stack noted over watched pages gets its access back at once; once released, its range is marked written and
    // watched again.
    [Fact]
    public void NotedStacks_TakeTheirPagesOutOfWatchesUntilReleased()
    {
        var store = new RecordingStore();
        using var memory = new GuestGpuMemory(_space);
        memory.Register(Base, 4 * Page, ReadWrite);
        memory.AttachStores(store, null);
        memory.Pages.AddWatch(Base, 4 * Page, blockReads: false);
        _space.Protects.Clear();

        memory.NoteStack(1, Base + Page + 0x10, 2 * Page - 0x10);
        Assert.Equal(new[] { (Base + Page, 2 * Page, ReadWrite) }, _space.Protects);
        memory.NoteStack(1, Base + Page, 2 * Page);
        Assert.Single(_space.Protects);
        Assert.Empty(store.Writes);

        memory.NoteStackReleased(1);
        Assert.Equal(new[] { (Base + Page, 2 * Page) }, store.Writes);
        Assert.Equal((Base + Page, 2 * Page, GuestPageProtection.Read), _space.Protects[^1]);
        memory.NoteStackReleased(1);
        Assert.Single(store.Writes);

        memory.Pages.RemoveWatch(Base, 4 * Page, blockReads: false);
        Assert.Empty(_fatals);
    }

    // A thread's stack is not registered, but a watch over it would still take its write access: the thread could not
    // even be told of the fault. The first stacks are mapped before a manager is attached.
    [Fact]
    public void ThreadStacks_KeepTheirAccessWithoutBeingRegistered()
    {
        ulong before = GuestMemoryLayout.GuestThreadStackSlot, after = before - 0x100_0000;
        using var memory = new GuestGpuMemory(_space);
        var previous = GuestGpuMemoryHook.Current;
        GuestGpuMemoryHook.Attach(null);
        try
        {
            GuestGpuMemoryHook.NoteThreadStack(before, 0x4000);
            GuestGpuMemoryHook.Attach(memory);
            GuestGpuMemoryHook.NoteThreadStack(after, 0x4000);
            foreach (var stack in new[] { before, after })
            {
                _space.Protects.Clear();
                memory.Pages.AddWatch(stack, 0x4000, blockReads: false);
                Assert.All(_space.Protects, static protect => Assert.Equal(ReadWrite, protect.Item3));
                memory.Pages.RemoveWatch(stack, 0x4000, blockReads: false);
                GuestGpuMemoryHook.NoteThreadStackReleased(stack);
            }

            Assert.Empty(memory.Pages.Stacks.Snapshot);
            Assert.Empty(_fatals);
        }
        finally
        {
            GuestGpuMemoryHook.NoteThreadStackReleased(before);
            GuestGpuMemoryHook.NoteThreadStackReleased(after);
            GuestGpuMemoryHook.Attach(null);
            GuestGpuMemoryHook.Attach(previous);
        }
    }

    // Writes to a stack leave the stores alone, until the title maps memory of its own in the area.
    [Fact]
    public void ManagedWritesInTheStackArea_AreMarkedOnlyWhereTheTitleMappedMemory()
    {
        if (!OperatingSystem.IsMacOS())
            return;
        ulong stack = GuestMemoryLayout.GuestThreadStackSlot, mapped = GuestMemoryLayout.StackAreaStart + 0xA000_0000;
        var store = new RecordingStore();
        using var memory = new GuestGpuMemory(_space);
        memory.AttachStores(store, null);
        memory.Register(0x10000, 0x4000, ReadWrite);
        Assert.All(store.Writes, static write => Assert.Equal(0x10000UL, write.Address));
        store.Writes.Clear();
        using (memory.BeginManagedWrite(stack, 8)) { }
        Assert.Empty(store.Writes);

        memory.Register(mapped, 0x4000, ReadWrite);
        store.Writes.Clear();
        using (memory.BeginManagedWrite(mapped, 8)) { }
        Assert.NotEmpty(store.Writes);
        Assert.All(store.Writes, write => Assert.Equal(mapped, write.Address));
    }

    private sealed class RecordingStore : IGuestBufferStore
    {
        public List<(ulong Address, ulong Size)> Writes { get; } = new();

        public bool MarkCpuWrite(ulong address, ulong size)
        {
            Writes.Add((address, size));
            return true;
        }

        public bool DownloadToCpu(ulong address, ulong size) => false;
    }
}
