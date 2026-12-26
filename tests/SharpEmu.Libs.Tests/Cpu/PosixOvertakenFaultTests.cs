// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// A fault that another signal of the thread overtook names that signal's entry as its place. It is left to happen again; a
/// fault of the entry's own push, and one anywhere else, are not.
/// </summary>
public sealed unsafe class PosixOvertakenFaultTests
{
#if SHARPEMU_CPU_MACOS_X64
    private const ulong Entry = 0x7FF8_1ECD_5400;
    private const ulong Stack = 0x3_0000_8000;
    private const ulong Page = 0x10_0928_28A0;

    [Theory]
    [InlineData(10, Entry, Page, true)]
    [InlineData(11, Entry, Page, true)]
    [InlineData(10, Entry + 1, Page, false)]
    [InlineData(10, 0x8_0019_43D8UL, Page, false)]
    [InlineData(10, Entry, Stack - 8, false)] // the push itself: the thread's stack is gone
    [InlineData(4, Entry, Page, false)]
    public void OnlyAFaultAtTheSignalEntryWithAnAddressElsewhereWasOvertaken(int signal, ulong rip, ulong address, bool overtaken)
    {
        Assert.Equal(overtaken, IsOvertaken(signal, rip, address, Entry));
        Assert.False(IsOvertaken(signal, rip, address, signalEntry: 0));
    }

    // The game's process is x86-64 (Rosetta); the arm64 library does not name it.
    [NativeX64Fact]
    public void TheSystemNamesItsSignalEntry() =>
        Assert.NotEqual(0ul, (ulong)Layout.GetMethod("FindSignalEntry", BindingFlags.Static | BindingFlags.NonPublic)!.Invoke(null, null)!);

    private static bool IsOvertaken(int signal, ulong rip, ulong address, ulong signalEntry)
    {
        byte* user = stackalloc byte[512];
        byte* machine = stackalloc byte[1024];
        byte* info = stackalloc byte[128];
        new Span<byte>(user, 512).Clear();
        new Span<byte>(machine, 1024).Clear();
        new Span<byte>(info, 128).Clear();
        *(byte**)(user + 48) = machine;
        *(ulong*)(machine + 72) = Stack;
        *(ulong*)(machine + 144) = rip;
        *(ulong*)(info + 24) = address;
        return (bool)Bridge.GetMethod("IsOvertakenFault", BindingFlags.Static | BindingFlags.NonPublic)!
            .Invoke(null, [signal, (nint)info, (nint)user, signalEntry])!;
    }

    private static Type Bridge => Execution.GetType("SharpEmu.Cpu.DirectExecution.MacOS.X64.PosixFaultBridge", throwOnError: true)!;

    private static Type Layout => Execution.GetType("SharpEmu.Cpu.DirectExecution.MacOS.X64.PosixSignalLayout", throwOnError: true)!;

    private static Assembly Execution => Assembly.Load("SharpEmu.Cpu.DirectExecution.MacOS.X64");
#endif
}
