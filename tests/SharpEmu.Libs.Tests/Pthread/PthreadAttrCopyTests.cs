// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Pthread;

/// <summary>A ScePthreadAttr is a pointer to the attribute object: a copy of the variable names the same object.</summary>
[Collection(PthreadStackBoundsCollection.Name)]
public sealed class PthreadAttrCopyTests
{
    private const ulong MemoryBase = 0x6_3000_0000;
    private const ulong Attr = MemoryBase + 0x100;
    private const ulong Copy = MemoryBase + 0x200;
    private const ulong Out = MemoryBase + 0x300;
    private readonly CpuContext _context = new(new FakeCpuMemory(MemoryBase, 0x4000), Generation.Gen5);

    [Fact]
    public void AThreadCreatedFromACopyGetsEverythingTheAttributeWasGiven()
    {
        Call(KernelPthreadExtendedCompatExports.PthreadAttrInit, Attr);
        Call(KernelPthreadExtendedCompatExports.PthreadAttrSetstacksize, Attr, 0x40_0000);
        Call(KernelPthreadExtendedCompatExports.PthreadAttrSetaffinity, Attr, 0x3);
        Call(KernelPthreadExtendedCompatExports.PthreadAttrSetdetachstate, Attr, 1);
        Assert.True(_context.TryWriteUInt64(Out, 300));
        Call(KernelPthreadExtendedCompatExports.PthreadAttrSetschedparam, Attr, Out);

        CopyVariable(Attr, Copy);

        KernelPthreadExtendedCompatExports.GetThreadStartScheduling(_context, Copy, out var priority, out var affinity, out var stackSize);
        Assert.Equal((300, 0x3UL, 0x40_0000UL), (priority, affinity, stackSize));
        Assert.Equal(1, KernelPthreadExtendedCompatExports.GetThreadStartDetachState(_context, Copy));
        Assert.Equal(0x3UL, Read(KernelPthreadExtendedCompatExports.PthreadAttrGetaffinity, Copy));
    }

    [Fact]
    public void WhatIsSetThroughACopyIsSeenThroughTheFirstVariable()
    {
        Call(KernelPthreadExtendedCompatExports.PthreadAttrInit, Attr);
        CopyVariable(Attr, Copy);
        Call(KernelPthreadExtendedCompatExports.PthreadAttrSetstacksize, Copy, 0x80_0000);
        Call(KernelPthreadExtendedCompatExports.PthreadAttrSetguardsize, Copy, 0x8000);

        KernelPthreadExtendedCompatExports.GetThreadStartScheduling(_context, Attr, out _, out _, out var stackSize);
        Assert.Equal(0x80_0000UL, stackSize);
        Assert.Equal(0x8000UL, Read(KernelPthreadExtendedCompatExports.PthreadAttrGetguardsize, Attr));
    }

    [Fact]
    public void AnInitializedVariableStartsFromTheDefaults()
    {
        // What a variable at this address was given without an init, or before it was destroyed through a copy.
        Call(KernelPthreadExtendedCompatExports.PthreadAttrSetaffinity, Attr, 0x5);
        Call(KernelPthreadExtendedCompatExports.PthreadAttrInit, Attr);
        var initial = Read(KernelPthreadExtendedCompatExports.PthreadAttrGetaffinity, Attr);
        Assert.NotEqual(0x5UL, initial);

        CopyVariable(Attr, Copy);
        Call(KernelPthreadExtendedCompatExports.PthreadAttrSetaffinity, Attr, 0x5);
        Call(KernelPthreadExtendedCompatExports.PthreadAttrDestroy, Copy);
        Assert.Equal(initial, Read(KernelPthreadExtendedCompatExports.PthreadAttrGetaffinity, Attr));
    }

    private void CopyVariable(ulong from, ulong to)
    {
        Assert.True(_context.TryReadUInt64(from, out var value));
        Assert.True(_context.TryWriteUInt64(to, value));
    }

    private void Call(Func<CpuContext, int> export, ulong rdi, ulong rsi = 0)
    {
        _context[CpuRegister.Rdi] = rdi;
        _context[CpuRegister.Rsi] = rsi;
        Assert.Equal(0, export(_context));
    }

    private ulong Read(Func<CpuContext, int> getter, ulong attr)
    {
        Call(getter, attr, Out);
        Assert.True(_context.TryReadUInt64(Out, out var value));
        return value;
    }
}
