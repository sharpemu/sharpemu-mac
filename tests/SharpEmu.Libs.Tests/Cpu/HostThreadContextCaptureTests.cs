// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using System.Threading;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Cpu.Native.Platform;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// The stall watchdog reads the live registers of the thread executing guest code. The managed CpuContext still holds
/// whatever execution was entered with — reporting its RIP names the entry point rather than where the guest is stuck.
/// </summary>
public sealed class HostThreadContextCaptureTests
{
    private static readonly MethodInfo Capture = typeof(DirectExecutionBackend).GetMethod(
        "TryCaptureHostThreadContext",
        BindingFlags.Static | BindingFlags.NonPublic)!;

    /// <summary>
    /// The watchdog's own thread runs no guest code, and where a capture suspends a thread it would never return. It has to
    /// decline.
    /// </summary>
    [Fact]
    public void DeclinesToCaptureTheCallingThread()
    {
        Assert.False(TryCapture(GetCurrentThreadId(), out _, out _));
    }

    /// <summary>
    /// Thread id 0 is what the watchdog reads when no guest execution is in progress. It must
    /// fall back to the managed context rather than reporting invented registers.
    /// </summary>
    [Fact]
    public void DeclinesWhenNoThreadIsExecuting()
    {
        Assert.False(TryCapture(0, out _, out _));
    }

    private static bool TryCapture(int hostThreadId, out ulong rip, out ulong rsp)
    {
        object?[] args = [hostThreadId, null];
        var captured = (bool)Capture.Invoke(null, args)!;
        var snapshot = args[1]!;
        var type = snapshot.GetType();
        rip = (ulong)type.GetProperty("Rip")!.GetValue(snapshot)!;
        rsp = (ulong)type.GetProperty("Rsp")!.GetValue(snapshot)!;
        return captured;
    }

    private static int GetCurrentThreadId() => unchecked((int)DirectExecutionPlatform.Current.CurrentThreadId);
}
