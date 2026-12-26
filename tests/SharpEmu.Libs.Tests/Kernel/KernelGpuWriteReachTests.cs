// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

// KernelMemoryCompatExports.MayGpuWrite: a byte is out of every shader's reach only when its mapping lacks GPU write and
// no other mapping of the same direct memory grants it; a byte no mapping covers is answered conservatively (true).
[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed class KernelGpuWriteReachTests
{
    private const int CpuReadWrite = 0x03;
    private const int GpuRead = 0x10;
    private const int GpuWrite = 0x20;

    private static ulong MapDirect(BackedKernelMemory test, ulong offset, ulong size, int protection)
    {
        Assert.True(test.Context.TryWriteUInt64(test.Output, 0));
        test.Context[CpuRegister.Rdi] = test.Output;
        test.Context[CpuRegister.Rsi] = size;
        test.Context[CpuRegister.Rdx] = (ulong)protection;
        test.Context[CpuRegister.Rcx] = 0;
        test.Context[CpuRegister.R8] = offset;
        test.Context[CpuRegister.R9] = 0;
        Assert.Equal(0, KernelMemoryCompatExports.KernelMapDirectMemory(test.Context));
        Assert.True(test.Context.TryReadUInt64(test.Output, out var address));
        return address;
    }

    private static void Protect(BackedKernelMemory test, ulong address, ulong size, int protection)
    {
        test.Context[CpuRegister.Rdi] = address;
        test.Context[CpuRegister.Rsi] = size;
        test.Context[CpuRegister.Rdx] = (ulong)protection;
        Assert.Equal(0, KernelMemoryCompatExports.KernelMprotect(test.Context));
    }

    [Fact]
    public void AMappingWithoutGpuWriteIsOutOfReach()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var address = MapDirect(test, 0, 0x8000, CpuReadWrite | GpuRead);
        Assert.False(KernelMemoryCompatExports.MayGpuWrite(address, 0x8000));
        Assert.False(KernelMemoryCompatExports.MayGpuWrite(address + 0x100, 4));
    }

    [Fact]
    public void GpuWriteOnTheMappingOrAfterAnMprotectIsInReach()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var address = MapDirect(test, 0, 0x8000, CpuReadWrite | GpuRead);
        Protect(test, address + 0x4000, 0x4000, CpuReadWrite | GpuRead | GpuWrite);
        Assert.False(KernelMemoryCompatExports.MayGpuWrite(address, 0x4000));
        Assert.True(KernelMemoryCompatExports.MayGpuWrite(address + 0x4000, 4));
        Assert.True(KernelMemoryCompatExports.MayGpuWrite(address + 0x3FFC, 8));
    }

    [Fact]
    public void AnotherMappingOfTheSameDirectMemoryWithGpuWriteBringsItInReach()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var readOnly = MapDirect(test, 0, 0x8000, CpuReadWrite | GpuRead);
        Assert.False(KernelMemoryCompatExports.MayGpuWrite(readOnly, 0x8000));
        _ = MapDirect(test, 0x4000, 0x4000, GpuRead | GpuWrite);
        Assert.False(KernelMemoryCompatExports.MayGpuWrite(readOnly, 0x4000));
        Assert.True(KernelMemoryCompatExports.MayGpuWrite(readOnly + 0x4000, 4));
    }

    // MayGpuWriteSince: out of reach since a version only when the protections that keep shader stores out held all along.
    [Fact]
    public void AnUnchangedReadOnlyMappingStaysOutOfReachSinceAVersion()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var address = MapDirect(test, 0, 0x8000, CpuReadWrite | GpuRead);
        var version = KernelMemoryCompatExports.RegionVersion;
        Assert.False(KernelMemoryCompatExports.MayGpuWriteSince(address, 0x8000, version));
        // A change elsewhere does not matter.
        test.Allocate(0x8000, 0x4000);
        _ = MapDirect(test, 0x8000, 0x4000, CpuReadWrite | GpuRead | GpuWrite);
        Assert.False(KernelMemoryCompatExports.MayGpuWriteSince(address, 0x8000, version));
    }

    // An unmap holds the mapping table while it waits for the GPU worker, and the worker may ask here before it is done:
    // it gets "may have" at once instead of waiting for the thread that waits for it.
    [Fact]
    public void ATableHeldByAnotherThreadAnswersMayHaveInsteadOfWaiting()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var address = MapDirect(test, 0, 0x8000, CpuReadWrite | GpuRead);
        var version = KernelMemoryCompatExports.RegionVersion;
        var gate = typeof(KernelMemoryCompatExports)
            .GetField("_memoryGate", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!.GetValue(null)!;
        using var answered = new ManualResetEventSlim();
        var answer = false;
        lock (gate)
        {
            var worker = new Thread(() =>
            {
                answer = KernelMemoryCompatExports.MayGpuWriteSince(address, 0x8000, version);
                answered.Set();
            }) { IsBackground = true };
            worker.Start();
            Assert.True(answered.Wait(TimeSpan.FromSeconds(10)));
        }

        Assert.True(answer);
        Assert.False(KernelMemoryCompatExports.MayGpuWriteSince(address, 0x8000, version));
    }

    // A store submitted while the bytes were writable may have landed, though the mapping is read-only again now.
    [Fact]
    public void AGpuWriteWindowSinceTheVersionBringsItInReach()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var address = MapDirect(test, 0, 0x8000, CpuReadWrite | GpuRead);
        var version = KernelMemoryCompatExports.RegionVersion;
        Protect(test, address, 0x8000, CpuReadWrite | GpuRead | GpuWrite);
        Protect(test, address, 0x8000, CpuReadWrite | GpuRead);
        Assert.False(KernelMemoryCompatExports.MayGpuWrite(address, 0x8000));
        Assert.True(KernelMemoryCompatExports.MayGpuWriteSince(address, 0x8000, version));
        Assert.False(KernelMemoryCompatExports.MayGpuWriteSince(address, 0x8000, KernelMemoryCompatExports.RegionVersion));
    }

    // A writable alias of the same direct memory that is gone now could still have been written through.
    [Fact]
    public void AGoneWritableAliasSinceTheVersionBringsItInReach()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var readOnly = MapDirect(test, 0, 0x8000, CpuReadWrite | GpuRead);
        var version = KernelMemoryCompatExports.RegionVersion;
        var alias = MapDirect(test, 0x4000, 0x4000, GpuRead | GpuWrite);
        Assert.Equal(0, test.Unmap(alias, 0x4000));
        Assert.False(KernelMemoryCompatExports.MayGpuWrite(readOnly, 0x8000));
        Assert.True(KernelMemoryCompatExports.MayGpuWriteSince(readOnly + 0x4000, 4, version));
        Assert.False(KernelMemoryCompatExports.MayGpuWriteSince(readOnly, 0x4000, version));
    }

    [Fact]
    public void BytesNoMappingCoversAreAnsweredInReach()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x4000);
        var address = MapDirect(test, 0, 0x4000, CpuReadWrite | GpuRead);
        Assert.Equal(0, test.Unmap(address, 0x4000));
        Assert.True(KernelMemoryCompatExports.MayGpuWrite(address, 4));
    }
}
