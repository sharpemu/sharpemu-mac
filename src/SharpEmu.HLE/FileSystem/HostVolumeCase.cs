// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Runtime.InteropServices;

namespace SharpEmu.HLE.FileSystem;

/// <summary>
/// Whether a host volume folds name case. The OS does not decide it: APFS and NTFS fold by default and can be
/// formatted not to, ext4 does not and can be asked to, so two names that differ only by case are one file on some
/// volumes of every OS. The answer comes from the volume the path lives on.
/// </summary>
public static partial class HostVolumeCase
{
    // POSIX _PC_CASE_SENSITIVE as macOS numbers it. Linux does not define the name at all, which pathconf reports as
    // EINVAL (-1).
    private const int PcCaseSensitive = 11;

    // Directory -> whether names fold case.
    private static readonly ConcurrentDictionary<string, bool> _folding = new(StringComparer.Ordinal);

    [LibraryImport("libc", EntryPoint = "pathconf", StringMarshalling = StringMarshalling.Utf8)]
    private static partial long PathConf(string path, int name);

    /// <summary>Forgets every probe (tests that change what a directory is).</summary>
    public static void Reset() => _folding.Clear();

    /// <summary>
    /// Whether the volume holding <paramref name="directory"/> folds name case. Probed once per directory and
    /// memoized; an unanswerable probe reports false, which only costs a caller an extra stat on a case mismatch.
    /// </summary>
    public static bool Folds(string directory)
    {
        if (OperatingSystem.IsWindows())
        {
            return true;
        }

        if (_folding.TryGetValue(directory, out var folds))
        {
            return folds;
        }

        folds = false;
        if (OperatingSystem.IsMacOS())
        {
            try
            {
                // 0 = names are folded, 1 = distinct by case, -1 = no answer.
                folds = PathConf(directory, PcCaseSensitive) == 0;
            }
            catch (Exception exception) when (exception is DllNotFoundException or EntryPointNotFoundException)
            {
                folds = false;
            }
        }

        _folding[directory] = folds;
        return folds;
    }

    /// <summary>
    /// Whether the volume a file or folder is (or would be) on folds name case: that of its nearest existing parent
    /// when the path does not exist yet.
    /// </summary>
    public static bool FoldsAt(string path)
    {
        var candidate = Path.GetFullPath(path);
        while (!string.IsNullOrEmpty(candidate) && !Directory.Exists(candidate))
        {
            candidate = Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(candidate)) ?? string.Empty;
        }

        return candidate.Length != 0 && Folds(candidate);
    }
}
