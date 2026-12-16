// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;

namespace SharpEmu.Libs.Kernel;

/// <summary>
/// The permission bits a guest gave a file with fchmod. The host file keeps its own mode (the emulator must stay
/// able to read and write what the guest locked down), so stat reports the guest's bits from here instead; without
/// it a guest that did fchmod(fd, 0) would read back 0644 from fstat.
/// </summary>
/// <remarks>
/// An entry belongs to one file, not to a name: it carries the file's creation time and is ignored once the path
/// names a different file. A rename drops the guest mode (stat then reports the default).
/// </remarks>
internal static class GuestFileModes
{
    private const int PermissionMask = 0xFFF;
    private const int TypeMask = 0xF000;

    private static readonly ConcurrentDictionary<string, (ushort Permissions, long CreatedTicks)> _modes =
        new(StringComparer.Ordinal);

    internal static void Record(string hostPath, int permissions, DateTime createdUtc) =>
        _modes[Path.GetFullPath(hostPath)] = ((ushort)(permissions & PermissionMask), createdUtc.Ticks);

    /// <summary>Replaces the permission bits of <paramref name="defaultMode"/> with the guest's, when it set any.</summary>
    internal static ushort Apply(string hostPath, ushort defaultMode, DateTime createdUtc)
    {
        if (_modes.IsEmpty)
        {
            return defaultMode;
        }

        return _modes.TryGetValue(Path.GetFullPath(hostPath), out var entry) && entry.CreatedTicks == createdUtc.Ticks
            ? (ushort)((defaultMode & TypeMask) | entry.Permissions)
            : defaultMode;
    }
}
