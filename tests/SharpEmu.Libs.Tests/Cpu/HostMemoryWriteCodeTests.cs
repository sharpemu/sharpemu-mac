// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// HostMemory.WriteCode: the bytes are there, and the pages are as closed as they were. The arm64 build never makes
/// guest memory executable for the host, so these run there too.
/// </summary>
public sealed unsafe class HostMemoryWriteCodeTests
{
    private const int PageBytes = (int)HostPage.Bytes;

    [GuestExecutionFact]
    public void CodeAcrossPagesOfDifferentProtectionIsWrittenAndBothKeepTheirs()
    {
        var memory = Allocate(3);
        try
        {
            Protect(memory, HostMemory.PAGE_EXECUTE_READ);
            Protect(memory + PageBytes, HostMemory.PAGE_EXECUTE);
            byte[] code = [0x11, 0x22, 0x33, 0x44, 0x55];
            Assert.True(HostMemory.WriteCode(memory + PageBytes - 2, code));
            Assert.Equal(code, new ReadOnlySpan<byte>(memory + PageBytes - 2, code.Length).ToArray());
            Assert.Equal(HostMemory.PAGE_EXECUTE_READ, ProtectionOf(memory));
            Assert.Equal(HostMemory.PAGE_EXECUTE, ProtectionOf(memory + PageBytes));

            // From a closed page into an open one.
            Assert.True(HostMemory.WriteCode(memory + 2 * PageBytes - 1, code));
            Assert.Equal(code, new ReadOnlySpan<byte>(memory + 2 * PageBytes - 1, code.Length).ToArray());
            Assert.Equal(HostMemory.PAGE_EXECUTE, ProtectionOf(memory + PageBytes));
            Assert.Equal(HostMemory.PAGE_READWRITE, ProtectionOf(memory + 2 * PageBytes));
        }
        finally
        {
            HostMemory.Free(memory, 0, HostMemory.MEM_RELEASE);
        }
    }

    [GuestExecutionFact]
    public void WhatIsNoMemoryOfOursIsRefusedAndNothingIsWritten()
    {
        var memory = Allocate(1);
        try
        {
            new Span<byte>(memory, PageBytes).Fill(0x90);
            Protect(memory, HostMemory.PAGE_EXECUTE_READ);
            var foreign = (byte*)NativeMemory.AllocZeroed(64);
            Assert.False(HostMemory.WriteCode(foreign, [1]));
            Assert.Equal(0, *foreign);
            NativeMemory.Free(foreign);
            Assert.False(HostMemory.WriteCode(memory, default));
            Assert.False(HostMemory.WriteCode(memory, new byte[PageBytes + 1]));
            Assert.Equal(-1, new ReadOnlySpan<byte>(memory, PageBytes).IndexOfAnyExcept((byte)0x90));
            Assert.Equal(HostMemory.PAGE_EXECUTE_READ, ProtectionOf(memory));
        }
        finally
        {
            HostMemory.Free(memory, 0, HostMemory.MEM_RELEASE);
        }
    }

    /// <summary>
    /// Memory given back and taken again at the same address, as a guest that unloads a module and loads another does. Rosetta
    /// must run the new code there and not what it has made of the old.
    /// </summary>
    [NativeX64Fact]
    public void NewCodeRunsWhereFreedCodeWas()
    {
        // Away from where the runtime allocates, or another thread can take the address in between.
        var memory = (byte*)HostMemory.Alloc((void*)(GuestMemoryLayout.HostBlockedWindowEnd + 0x20_5000_0000), PageBytes, HostMemory.MEM_RESERVE | HostMemory.MEM_COMMIT, HostMemory.PAGE_READWRITE);
        Assert.True(memory != null, "the address is taken");
        for (var n = 1; n <= 20; n++)
        {
            // mov eax, n; ret
            byte[] code = [0xB8, (byte)n, 0, 0, 0, 0xC3];
            code.CopyTo(new Span<byte>(memory, code.Length));
            Protect(memory, HostMemory.PAGE_EXECUTE_READ);
            Assert.Equal(n, ((delegate* unmanaged<int>)memory)());
            Assert.True(HostMemory.Free(memory, 0, HostMemory.MEM_RELEASE));
            var again = HostMemory.Alloc(memory, PageBytes, HostMemory.MEM_RESERVE | HostMemory.MEM_COMMIT, HostMemory.PAGE_READWRITE);
            Assert.True(again == memory);
        }

        HostMemory.Free(memory, 0, HostMemory.MEM_RELEASE);
    }

    private static byte* Allocate(int pages)
    {
        var memory = (byte*)HostMemory.Alloc(null, (nuint)(pages * PageBytes), HostMemory.MEM_RESERVE | HostMemory.MEM_COMMIT, HostMemory.PAGE_READWRITE);
        Assert.True(memory != null);
        return memory;
    }

    private static void Protect(byte* page, uint protection) => Assert.True(HostMemory.Protect(page, PageBytes, protection, out _));

    private static uint ProtectionOf(byte* page)
    {
        Assert.NotEqual((nuint)0, HostMemory.Query(page, out var information));
        return information.Protect;
    }
}
