// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Kernel;

/// <summary>
/// Whether a guest mlock is forwarded to the host, pinning the range's physical pages. Apple silicon shares one
/// memory pool between the CPU and the GPU, wired pages are never compressed or swapped, and memory pressure on that
/// host has ended in GPU driver panics, so there mlock only validates the range and answers; every other host forwards
/// it as upstream does.
/// </summary>
internal static class HostPageLocking
{
    // Tests pin the host behaviour; null follows the running OS.
    internal static bool? WiresOverride { get; set; }

    internal static bool Wires => WiresOverride ?? !OperatingSystem.IsMacOS();
}
