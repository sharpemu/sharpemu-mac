// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Libs.Tests.Memory;

/// <summary>HostMemory.WriteCode: the bytes are there, and the pages are as closed as they were.</summary>
public sealed unsafe class HostMemoryWriteCodeTests
{
    private const int PageBytes = 0x1000;

    // An arm64 process may not open a page for writing and running at once.
    private static bool IsSupportedHost => RuntimeInformation.ProcessArchitecture == Architecture.X64;

    [Fact]
    public void CodeAcrossPagesOfDifferentProtectionIsWrittenAndBothKeepTheirs()
    {
        if (!IsSupportedHost)
        {
            return;
        }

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

    [Fact]
    public void WhatIsNoMemoryOfOursIsRefusedAndNothingIsWritten()
    {
        if (!IsSupportedHost)
        {
            return;
        }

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
