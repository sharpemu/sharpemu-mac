// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.Host;

/// <summary>
/// The smallest piece of memory whose access the host can change on its own. Guest memory is allocated, protected and
/// watched in these pages.
/// </summary>
/// <remarks>
/// A constant, because page masks are sized by it. The macOS build is an arm64 process with pages of 16 KiB, the
/// Windows and Linux builds are x86-64 processes with pages of 4 KiB. The console's own pages are 16 KiB, so neither splits a guest mapping.
/// </remarks>
public static class HostPage
{
#if SHARPEMU_TARGET_MACOS
    public const int Shift = 14;
#else
    public const int Shift = 12;
#endif

    public const ulong Bytes = 1UL << Shift;
}
