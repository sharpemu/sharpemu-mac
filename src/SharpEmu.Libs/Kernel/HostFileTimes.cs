// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Kernel;

/// <summary>
/// The span of file times the host file system stores exactly. A time outside it is clamped by the host (APFS keeps
/// int64 nanoseconds since the epoch, 1677-09-21 to 2262-04-11; measured: year 1 and year 9999 both read back as
/// +-9223372036.85 s), so utimes refuses it with EINVAL instead of letting the guest read back a different time than
/// it set. Null where the host declares no limit beyond what a <see cref="DateTime"/> holds.
/// </summary>
internal static class HostFileTimes
{
    internal readonly record struct Range(long MinimumUnixMicroseconds, long MaximumUnixMicroseconds)
    {
        public bool Contains(long unixMicroseconds) =>
            unixMicroseconds >= MinimumUnixMicroseconds && unixMicroseconds <= MaximumUnixMicroseconds;
    }

    // Tests pin the host behaviour; null follows the running OS.
    internal static Range? RangeOverride { get; set; }

    internal static bool NoLimitOverride { get; set; }

    internal static Range? Current =>
        NoLimitOverride ? null :
        RangeOverride ?? (OperatingSystem.IsMacOS() ? new Range(long.MinValue / 1000, long.MaxValue / 1000) : null);
}
