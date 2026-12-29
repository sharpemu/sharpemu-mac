// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;

namespace SharpEmu.Core.Runtime;

/// <summary>
/// Finds the emulator executable and its folder from a process's own base directory. Everything that ships beside the
/// emulator (the demo package, the data-root layout) is looked up from the folder this finds, not from
/// <see cref="AppContext.BaseDirectory"/>.
/// </summary>
public static class EmulatorLocator
{
    public static string ExecutableName => OperatingSystem.IsWindows() ? "SharpEmu.exe" : "SharpEmu";

    /// <summary>
    /// The first existing emulator executable: any <paramref name="preferred"/> path, this process if it is the
    /// emulator, then the folders the layouts above put it in. Null when none exists.
    /// </summary>
    public static string? FindExecutable(string baseDirectory, params string?[] preferred)
    {
        var candidates = new List<string>();
        foreach (var path in preferred)
        {
            if (!string.IsNullOrWhiteSpace(path))
            {
                candidates.Add(path);
            }
        }

        // The GUI and CLI share one executable.
        if (Environment.ProcessPath is { } selfPath &&
            Path.GetFileNameWithoutExtension(selfPath).Equals("SharpEmu", StringComparison.OrdinalIgnoreCase))
        {
            candidates.Add(selfPath);
        }

        candidates.Add(Path.Combine(baseDirectory, ExecutableName));
        candidates.Add(Path.Combine(baseDirectory, "win-x64", ExecutableName));

        return candidates.FirstOrDefault(File.Exists) is { } found ? Path.GetFullPath(found) : null;
    }

    // Base directory (full, no trailing separator) -> the emulator's folder found from it.
    private static readonly ConcurrentDictionary<string, string> _found = new(StringComparer.Ordinal);

    /// <summary>The emulator's folder, or <paramref name="baseDirectory"/> itself when no executable is found.</summary>
    /// <remarks>
    /// The GUI asks once per game (module and demo checks, on its own thread, possibly on an external volume), so the
    /// first folder found is kept and later calls touch no file. It is kept even if the executable later goes away: a
    /// running process's installation layout does not move, the files read from the folder are checked by their
    /// readers, and launching goes through <see cref="FindExecutable"/>, which always looks. Until one is found every
    /// call searches again, so an emulator built or installed after this process started is found.
    /// </remarks>
    public static string DirectoryFor(string baseDirectory)
    {
        if (string.IsNullOrEmpty(baseDirectory))
        {
            return FindExecutable(baseDirectory) is { } relative ? Path.GetDirectoryName(relative) ?? baseDirectory : baseDirectory;
        }

        var key = Path.TrimEndingDirectorySeparator(Path.GetFullPath(baseDirectory));
        if (_found.TryGetValue(key, out var directory))
        {
            return directory;
        }

        if (FindExecutable(baseDirectory) is { } executable && Path.GetDirectoryName(executable) is { } found)
        {
            return _found.GetOrAdd(key, found);
        }

        return baseDirectory;
    }
}
