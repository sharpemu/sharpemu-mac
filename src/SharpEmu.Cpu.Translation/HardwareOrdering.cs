// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// Switches a host thread to x86 memory ordering, which <see cref="MemoryOrdering.Hardware"/> needs. macOS
/// allows it only in a process with the com.apple.developer.cross-architecture-support entitlement.
/// </summary>
public static unsafe class HardwareOrdering
{
    private static readonly delegate* unmanaged<uint, int> Set = Find();

    /// <summary>
    /// Switches the calling thread. False means macOS refused and the thread must run
    /// <see cref="MemoryOrdering.Barriers"/>. Threads it starts later do not inherit the setting.
    /// </summary>
    public static bool TryEnable() => Set != null && Set(1) == 0;

    private static delegate* unmanaged<uint, int> Find() =>
        OperatingSystem.IsMacOS() && RuntimeInformation.ProcessArchitecture == Architecture.Arm64 &&
        NativeLibrary.TryLoad("/usr/lib/libSystem.B.dylib", out var system) &&
        NativeLibrary.TryGetExport(system, "thread_set_x86_64_compat", out var function)
            ? (delegate* unmanaged<uint, int>)function
            : null;
}
