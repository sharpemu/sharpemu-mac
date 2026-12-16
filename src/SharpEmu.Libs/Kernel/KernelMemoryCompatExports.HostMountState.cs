// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Kernel;

public static partial class KernelMemoryCompatExports
{
    /// <summary>
    /// Whether a host path lies on a read-only guest mount: an archive mount, the game image (/app0, unless
    /// SHARPEMU_WRITABLE_APP0=1) or a registered mount declared read-only. The path-based exports ask the guest path
    /// (<see cref="IsReadOnlyGuestMutationPath"/>); a descriptor only knows its host path.
    /// </summary>
    internal static bool IsHostPathOnReadOnlyMount(string hostPath)
    {
        var full = Path.GetFullPath(hostPath);
        if (IsOnArchiveMount(full) || (!_writableApp0 && IsUnderApp0Root(full)))
        {
            return true;
        }

        lock (_guestMountGate)
        {
            foreach (var (mountPoint, hostRoot) in _guestMounts)
            {
                if (!_readOnlyGuestMounts.Contains(mountPoint))
                {
                    continue;
                }

                var root = Path.TrimEndingDirectorySeparator(hostRoot);
                if (full.Equals(root, HostPathComparison) ||
                    full.StartsWith(root + Path.DirectorySeparatorChar, HostPathComparison))
                {
                    return true;
                }
            }
        }

        return false;
    }
}
