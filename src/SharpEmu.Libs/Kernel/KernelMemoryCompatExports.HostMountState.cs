// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.FileSystem;

namespace SharpEmu.Libs.Kernel;

public static partial class KernelMemoryCompatExports
{
    /// <summary>
    /// Whether a host path lies on a read-only guest mount: an archive mount, the game image (/app0, unless
    /// SHARPEMU_WRITABLE_APP0=1) or a registered mount declared read-only. The path-based exports ask the guest path
    /// (<see cref="IsReadOnlyGuestMutationPath"/>); a descriptor only knows its host path.
    /// Mounts nest: a writable mount whose host folder lies inside a read-only mount's folder is its own mount, so
    /// the deepest root holding the path decides. Two mounts on the same folder count as read-only when either is.
    /// </summary>
    internal static bool IsHostPathOnReadOnlyMount(string hostPath)
    {
        var full = Path.GetFullPath(hostPath);
        if (IsOnArchiveMount(full))
        {
            return true;
        }

        var deepest = -1;
        var readOnly = false;
        var app0Root = ResolveApp0Root();
        if (!string.IsNullOrWhiteSpace(app0Root))
        {
            var root = Path.TrimEndingDirectorySeparator(Path.GetFullPath(app0Root));
            if (IsAtOrUnderHostRoot(full, root))
            {
                deepest = root.Length;
                readOnly = !_writableApp0;
            }
        }

        lock (_guestMountGate)
        {
            foreach (var (mountPoint, hostRoot) in _guestMounts)
            {
                var root = Path.TrimEndingDirectorySeparator(Path.GetFullPath(hostRoot));
                if (root.Length < deepest || !IsAtOrUnderHostRoot(full, root))
                {
                    continue;
                }

                var mountReadOnly = _readOnlyGuestMounts.Contains(mountPoint);
                readOnly = root.Length == deepest ? readOnly || mountReadOnly : mountReadOnly;
                deepest = root.Length;
            }
        }

        return readOnly;
    }

    // Name case follows the volume the root is on, not the OS: the default APFS folds it.
    private static bool IsAtOrUnderHostRoot(string fullPath, string root)
    {
        var comparison = HostVolumeCase.FoldsAt(root) ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        return fullPath.Equals(root, comparison) ||
            fullPath.StartsWith(root + Path.DirectorySeparatorChar, comparison);
    }
}
