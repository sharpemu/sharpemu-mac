// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.Libs.Tests;

public sealed class NativeX64FactAttribute : FactAttribute
{
    public NativeX64FactAttribute()
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
            Skip = "The native execution backend requires an x64 process.";
    }
}

public sealed class NativeX64TheoryAttribute : TheoryAttribute
{
    public NativeX64TheoryAttribute()
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
            Skip = "The native execution backend requires an x64 process.";
    }
}

/// <summary>Whether guest code can run in this process, directly or translated.</summary>
internal static class GuestExecution
{
    public const string SkipReason = "Guest code needs an x64 process, or the native arm64 build that translates it.";

#if SHARPEMU_CPU_MACOS_ARM64
    public static bool IsTranslated => RuntimeInformation.ProcessArchitecture == Architecture.Arm64;
#else
    public static bool IsTranslated => false;
#endif

    public static bool IsAvailable => IsTranslated || RuntimeInformation.ProcessArchitecture == Architecture.X64;

    /// <summary>
    /// What this process has right above the range the host blocks, or null if guest memory can go there. It is free in
    /// an x64 process. In an arm64 one the kernel sometimes puts the runtime's own heap there, before the first line of
    /// this code runs.
    /// </summary>
    public static string? WindowEndOwner
    {
        get
        {
#if SHARPEMU_HOST_MACOS
            const string free = "native[none]";
            if (IsTranslated &&
                SharpEmu.Host.MacOS.MacHostViews.DescribeNativeRegion(SharpEmu.HLE.GuestMemoryLayout.HostBlockedWindowEnd, 1UL << 30) is var region &&
                region != free)
            {
                return region;
            }
#endif
            return null;
        }
    }
}

/// <summary>A test of what guest code does, whichever way it runs.</summary>
public sealed class GuestExecutionFactAttribute : FactAttribute
{
    public GuestExecutionFactAttribute()
    {
        if (!GuestExecution.IsAvailable)
            Skip = GuestExecution.SkipReason;
    }
}

/// <inheritdoc cref="GuestExecutionFactAttribute"/>
public sealed class GuestExecutionTheoryAttribute : TheoryAttribute
{
    public GuestExecutionTheoryAttribute()
    {
        if (!GuestExecution.IsAvailable)
            Skip = GuestExecution.SkipReason;
    }
}

/// <summary>A test that places guest memory right above the range the host blocks (<see cref="GuestExecution.WindowEndOwner"/>).</summary>
public sealed class FreeWindowEndFactAttribute : FactAttribute
{
    public FreeWindowEndFactAttribute()
    {
        if (!GuestExecution.IsAvailable)
            Skip = GuestExecution.SkipReason;
        else if (GuestExecution.WindowEndOwner is { } owner)
            Skip = $"The host has memory right above the range it blocks: {owner}";
    }
}
