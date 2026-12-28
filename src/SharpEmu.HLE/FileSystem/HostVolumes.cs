// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;

namespace SharpEmu.HLE.FileSystem;

// Which volume a path is on, and how much room is left there.
internal static unsafe class HostVolumes
{
    // A name two paths share exactly when they are on the same volume; that of the nearest existing parent when the path does
    // not exist. Null when the host cannot tell.
    public static string? Of(string path)
    {
        var existing = Existing(path);
        if (existing is null)
        {
            return null;
        }

        if (OperatingSystem.IsMacOS())
        {
            // struct stat begins with st_dev (int); 256 bytes hold all of it. The plain name is the old layout on x86-64.
            var status = stackalloc byte[256];
            var result = RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? stat(existing, status) : stat_inode64(existing, status);
            return result == 0 ? (*(int*)status).ToString(CultureInfo.InvariantCulture) : null;
        }

        try
        {
            // The mount whose folder is the longest prefix of the path.
            string? best = null;
            foreach (var drive in DriveInfo.GetDrives())
            {
                var root = Path.TrimEndingDirectorySeparator(drive.Name);
                var comparison = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
                if (existing.StartsWith(root, comparison) &&
                    (existing.Length == root.Length || Path.EndsInDirectorySeparator(root) || existing[root.Length] == Path.DirectorySeparatorChar) &&
                    (best is null || root.Length > best.Length))
                {
                    best = root;
                }
            }

            return best;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    public static long FreeBytes(string directory) => new DriveInfo(directory).AvailableFreeSpace;

    private static string? Existing(string path)
    {
        var candidate = Path.GetFullPath(path);
        while (!Path.Exists(candidate))
        {
            if (Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(candidate)) is not { Length: > 0 } parent)
            {
                return null;
            }

            candidate = parent;
        }

        return candidate;
    }

    [DllImport("libc", SetLastError = true)]
    private static extern int stat([MarshalAs(UnmanagedType.LPUTF8Str)] string path, byte* status);

    [DllImport("libc", EntryPoint = "stat$INODE64", SetLastError = true)]
    private static extern int stat_inode64([MarshalAs(UnmanagedType.LPUTF8Str)] string path, byte* status);
}
