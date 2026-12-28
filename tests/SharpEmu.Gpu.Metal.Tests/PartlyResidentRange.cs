// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Makes a test's guest memory the title's and a range of it partly resident, as sceKernelSetPrtAperture does: what the
/// backing does not map there reads as zero, in steps of the kernel's 16 KiB probe. One at a time (device gate).
/// </summary>
internal sealed class PartlyResidentRange : IDisposable
{
    private const ulong ApertureId = 2;

    private readonly IGuestBackedSpace _backing;
    private readonly ulong _address;
    private readonly ulong _size;

    public PartlyResidentRange(IGuestBackedSpace backing, ulong address, ulong size)
    {
        (_backing, _address, _size) = (backing, address, size);
        KernelMemoryCompatExports.ConfigureTitleMemory(backing, new TitleMemoryBudget(1UL << 30, 64UL << 20));
        KernelMemoryCompatExports.RegisterHostMapping(address, size, protection: 3, KernelMemoryCompatExports.HostMappingKind.Runtime);
        SetAperture(address, size);
    }

    public void Dispose()
    {
        SetAperture(_address, 0);
        KernelMemoryCompatExports.UnregisterHostMapping(_address, _size);
        KernelMemoryCompatExports.ResetBackingMappings(_backing);
    }

    private static void SetAperture(ulong address, ulong size)
    {
        var context = new CpuContext(new NoMemory(), Generation.Gen5);
        context[CpuRegister.Rdi] = ApertureId;
        context[CpuRegister.Rsi] = address;
        context[CpuRegister.Rdx] = size;
        Assert.Equal(0, KernelRuntimeCompatExports.KernelSetPrtAperture(context));
    }

    private sealed class NoMemory : ICpuMemory
    {
        public bool TryRead(ulong virtualAddress, Span<byte> destination) => false;

        public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source) => false;
    }
}
