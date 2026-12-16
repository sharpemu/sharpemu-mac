// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Core.Runtime;

/// <summary>
/// Finds the x64 emulator executable and its folder from a process's own base directory. The x64 process is its own
/// emulator; the macOS GUI host is a separate arm64 process that runs from Contents/MacOS/arm64 inside the bundle (or
/// from the osx-arm64 folder of a build tree), so everything that ships beside the emulator (the demo package, the
/// data-root layout) is looked up from the folder this finds, not from <see cref="AppContext.BaseDirectory"/>.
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
        candidates.Add(Path.Combine(baseDirectory, "..", ExecutableName));
        // The native arm64 GUI host (SharpEmu.GuiHost): in a build tree the x64 emulator sits in the sibling RID
        // folder; in the bundle it is "..", above.
        candidates.Add(Path.Combine(baseDirectory, "..", "osx-x64", ExecutableName));

        return candidates.FirstOrDefault(File.Exists) is { } found ? Path.GetFullPath(found) : null;
    }

    /// <summary>The emulator's folder, or <paramref name="baseDirectory"/> itself when no executable is found.</summary>
    public static string DirectoryFor(string baseDirectory) =>
        FindExecutable(baseDirectory) is { } executable
            ? Path.GetDirectoryName(executable) ?? baseDirectory
            : baseDirectory;
}
