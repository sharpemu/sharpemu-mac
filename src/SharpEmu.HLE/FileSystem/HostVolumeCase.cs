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

    // Replaces pathconf in tests (a volume that gives no answer cannot be made on demand).
    internal static Func<string, long>? PathConfOverride;

    /// <summary>Forgets every probe (tests that change what a directory is).</summary>
    public static void Reset() => _folding.Clear();

    /// <summary>
    /// Whether the volume holding <paramref name="directory"/> folds name case. Probed once per directory and
    /// memoized. macOS answers through pathconf; where that gives no answer (a network or foreign file system, and
    /// every Linux volume) the directory's own name decides, see <see cref="FoldsByName"/>. A wrong guess either way
    /// loses data for a caller that merges names (a file dropped, or two writers on one file), so there is no default.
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

        // 0 = names are folded, 1 = distinct by case, anything else = no answer.
        var answer = -1L;
        if (PathConfOverride is { } pathConf)
        {
            answer = pathConf(directory);
        }
        else if (OperatingSystem.IsMacOS())
        {
            try
            {
                answer = PathConf(directory, PcCaseSensitive);
            }
            catch (Exception exception) when (exception is DllNotFoundException or EntryPointNotFoundException)
            {
                answer = -1;
            }
        }

        folds = answer switch
        {
            0 => true,
            1 => false,
            _ => FoldsByName(directory, Directory.Exists, HasEntryNamed),
        };
        _folding[directory] = folds;
        return folds;
    }

    /// <summary>
    /// Decides the rule from names that already exist, writing nothing: the nearest folder on the way up whose name
    /// has a letter is asked for under the other case. Not found: case matters. Found without the parent listing an
    /// entry spelled that way: the volume folded the name. Found and listed: a distinct sibling, so case matters.
    /// A path with no letter in any name (the root) reports false.
    /// </summary>
    internal static bool FoldsByName(string directory, Func<string, bool> exists, Func<string, string, bool> hasEntryNamed)
    {
        var current = Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory));
        while (true)
        {
            var parent = Path.GetDirectoryName(current);
            if (string.IsNullOrEmpty(parent))
            {
                return false;
            }

            var name = Path.GetFileName(current);
            var other = OtherCase(name);
            if (!string.Equals(other, name, StringComparison.Ordinal))
            {
                return exists(Path.Combine(parent, other)) && !hasEntryNamed(parent, other);
            }

            current = parent;
        }
    }

    private static string OtherCase(string name) => string.Create(name.Length, name, static (span, source) =>
    {
        for (var i = 0; i < source.Length; i++)
        {
            var c = source[i];
            span[i] = char.IsUpper(c) ? char.ToLowerInvariant(c) : char.ToUpperInvariant(c);
        }
    });

    private static bool HasEntryNamed(string parent, string name)
    {
        try
        {
            foreach (var entry in Directory.EnumerateFileSystemEntries(parent))
            {
                if (string.Equals(Path.GetFileName(entry), name, StringComparison.Ordinal))
                {
                    return true;
                }
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // The parent cannot be listed, so a found name cannot be told from a sibling: report the sibling, which
            // keeps both names apart.
            return true;
        }

        return false;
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
