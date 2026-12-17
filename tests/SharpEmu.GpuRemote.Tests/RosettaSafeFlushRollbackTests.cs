// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.GpuRemote.Tests;

// RosettaSafeFlush's slot patching and its rollback, on slots this test owns: an install that fails after
// patching must put the runtime's target back (and say so), or name the slots that still call the stub.
public sealed unsafe class RosettaSafeFlushRollbackTests
{
    private const int PROT_READ = 0x1;
    private const int PROT_WRITE = 0x2;
    private const int MAP_PRIVATE = 0x2;
    private const int MAP_ANON = 0x1000;
    private static readonly nint Target = unchecked((nint)0x1111_2222_3333L);
    private static readonly nint Stub = unchecked((nint)0x4444_5555_6666L);

    [Fact]
    public void PatchedSlotsAreRolledBackAndTheLineSaysSo()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var slots = (nint*)NativeMemory.AlignedAlloc(16, 16);
        try
        {
            slots[0] = Target;
            slots[1] = Target;
            var warnings = new List<string>();
            Assert.True(RosettaSafeFlush.TryPatchSlot((nint)slots, Target, Stub, warnings, out _));
            Assert.True(RosettaSafeFlush.TryPatchSlot((nint)(slots + 1), Target, Stub, warnings, out _));
            Assert.Equal(Stub, slots[0]);

            var line = RosettaSafeFlush.RollBack([(nint)slots, (nint)(slots + 1)], Stub, Target, warnings);

            Assert.Equal(Target, slots[0]);
            Assert.Equal(Target, slots[1]);
            Assert.Equal("2 patched slot(s) rolled back; the exit hook and fork guard stay installed", line);
        }
        finally
        {
            NativeMemory.AlignedFree(slots);
        }
    }

    [Fact]
    public void ASlotThatCannotBeRolledBackIsNamedAsStillCallingTheStub()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var slots = (nint*)NativeMemory.AlignedAlloc(16, 16);
        try
        {
            slots[0] = Stub;
            slots[1] = 0x7777; // changed by someone else since it was patched: not ours to restore
            var line = RosettaSafeFlush.RollBack([(nint)slots, (nint)(slots + 1)], Stub, Target, []);

            Assert.Equal(Target, slots[0]);
            Assert.Equal((nint)0x7777, slots[1]);
            Assert.StartsWith("PARTIAL: 1/2 patched slot(s) could not be rolled back", line, StringComparison.Ordinal);
            Assert.Contains($"0x{(nint)(slots + 1):X}", line, StringComparison.Ordinal);
        }
        finally
        {
            NativeMemory.AlignedFree(slots);
        }
    }

    // A read-only import page (libcoreclr's __DATA_CONST) is made writable for the store and read-only again.
    [Fact]
    public void AReadOnlySlotPageIsPatchedAndLeftReadOnly()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var pageSize = (nuint)Environment.SystemPageSize;
        var page = mmap(0, pageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        Assert.NotEqual(-1, page);
        try
        {
            *(nint*)page = Target;
            Assert.Equal(0, mprotect(page, pageSize, PROT_READ));
            var warnings = new List<string>();

            Assert.True(RosettaSafeFlush.TryPatchSlot(page, Target, Stub, warnings, out var error), error);

            Assert.Equal(Stub, *(nint*)page);
            Assert.Empty(warnings);
            Assert.Equal(PROT_READ, Protection(page));
        }
        finally
        {
            _ = munmap(page, pageSize);
        }
    }

    private static int Protection(nint address)
    {
        ulong regionAddress = (ulong)address;
        ulong regionSize = 0;
        var info = stackalloc int[16];
        uint infoCount = 9;
        uint objectName = 0;
        Assert.Equal(0, mach_vm_region(mach_task_self(), &regionAddress, &regionSize, 9, info, &infoCount, &objectName));
        return info[0];
    }

    [DllImport("libc")]
    private static extern nint mmap(nint addr, nuint length, int prot, int flags, int fd, long offset);

    [DllImport("libc")]
    private static extern int mprotect(nint addr, nuint length, int prot);

    [DllImport("libc")]
    private static extern int munmap(nint addr, nuint length);

    [DllImport("libc")]
    private static extern uint mach_task_self();

    [DllImport("libc")]
    private static extern int mach_vm_region(uint task, ulong* address, ulong* size, int flavor, int* info,
        uint* infoCount, uint* objectName);
}
