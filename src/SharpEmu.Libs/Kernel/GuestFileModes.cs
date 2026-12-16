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
/// A mode belongs to a file, not to a name, so entries are keyed by the host file's identity (volume and file number,
/// <see cref="HostFileIdentity"/>), as the guest's own kernel keeps the mode in the inode: it follows the file through
/// renames (its own or a folder's on the way) and is found under any spelling the volume takes for the same file
/// (another letter case where names fold). A new file at an old name is another file and starts with the default.
/// An entry dies with its file: the guest's unlink, rmdir and rename-over call <see cref="Dying"/> and
/// <see cref="Forget"/> when the last name goes. The creation time is kept as well, so a file number the host reused
/// for a file deleted behind the emulator's back does not inherit the old bits.
/// </remarks>
internal static class GuestFileModes
{
    private const int PermissionMask = 0xFFF;
    private const int TypeMask = 0xF000;

    private static int _unidentifiedReported;

    private static readonly ConcurrentDictionary<(ulong Device, ulong Inode), (ushort Permissions, long CreatedTicks)> _modes =
        new();

    /// <summary>Files that carry a guest mode.</summary>
    internal static int Count => _modes.Count;

    internal static void Record(string hostPath, int permissions, DateTime createdUtc)
    {
        if (HostFileIdentity.TryGet(hostPath, out var identity))
        {
            _modes[(identity.Device, identity.Inode)] = ((ushort)(permissions & PermissionMask), createdUtc.Ticks);
        }
        else if (Interlocked.Exchange(ref _unidentifiedReported, 1) == 0)
        {
            Console.Error.WriteLine($"[LOADER][WARN] fchmod: cannot identify host file '{hostPath}'; stat keeps reporting its default mode.");
        }
    }

    /// <summary>Replaces the permission bits of <paramref name="defaultMode"/> with the guest's, when it set any.</summary>
    internal static ushort Apply(string hostPath, ushort defaultMode, DateTime createdUtc)
    {
        if (_modes.IsEmpty || !HostFileIdentity.TryGet(hostPath, out var identity))
        {
            return defaultMode;
        }

        return _modes.TryGetValue((identity.Device, identity.Inode), out var entry) && entry.CreatedTicks == createdUtc.Ticks
            ? (ushort)((defaultMode & TypeMask) | entry.Permissions)
            : defaultMode;
    }

    /// <summary>
    /// Called before a name of <paramref name="hostPath"/> is removed (unlink, rmdir, the target of a rename). When
    /// that name is the file's last and the file has a guest mode, returns the entry for <see cref="Forget"/> to drop
    /// once the removal succeeded; a file that keeps another hard link keeps its mode. <paramref name="survivor"/> is
    /// the source of a rename: when the target is another name of that same file (a case-only rename where names
    /// fold) nothing dies.
    /// </summary>
    internal static (ulong Device, ulong Inode)? Dying(string hostPath, string? survivor = null)
    {
        // A symbolic link's removal ends the link, not the file it names (whose identity stat would read).
        if (_modes.IsEmpty || new FileInfo(hostPath).LinkTarget is not null ||
            !HostFileIdentity.TryGet(hostPath, out var identity))
        {
            return null;
        }

        if (survivor is not null && HostFileIdentity.TryGet(survivor, out var source) &&
            source.Device == identity.Device && source.Inode == identity.Inode)
        {
            return null;
        }

        // A directory has no hard links (its count is its own entries and its subfolders' ".."), so removing its one
        // name always ends it.
        var key = (identity.Device, identity.Inode);
        return (identity.Links <= 1 || Directory.Exists(hostPath)) && _modes.ContainsKey(key) ? key : null;
    }

    /// <summary>Drops the entry <see cref="Dying"/> returned, after the file's last name is gone.</summary>
    internal static void Forget((ulong Device, ulong Inode)? key)
    {
        if (key is { } value)
        {
            _modes.TryRemove(value, out _);
        }
    }
}
