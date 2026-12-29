// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.CLI;

/// <summary>
/// The oldest macOS this build runs on. The app bundle says the same in its Info.plist
/// (<c>SHARPEMU_MIN_MACOS</c> in scripts/macos/build-app.sh), but only Finder and open(1) look there.
/// </summary>
internal static class MacOSRequirement
{
    public static readonly Version Minimum = new(26, 5);

    /// <summary>Null when this system is new enough, otherwise the message for the user.</summary>
    public static string? Refusal() => Refusal(Environment.OSVersion.Version);

    internal static string? Refusal(Version system)
    {
        // macOS 26 calls itself 16 to a program linked with an older SDK, and .NET's apphost is one. The minor
        // version is the real one.
        var real = system.Major == 16 ? new Version(26, system.Minor) : system;
        return real >= Minimum
            ? null
            : $"SharpEmu needs macOS {Minimum} or later; this Mac has macOS {real.Major}.{real.Minor}.";
    }
}
