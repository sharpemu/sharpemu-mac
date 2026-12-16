// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.IO;
using SharpEmu.Core.Runtime;
using SharpEmu.HLE.FileSystem.Pkg;

namespace SharpEmu.GUI;

internal static class BundledDemo
{
    internal const string FolderName = HomebrewSupport.DemoFolderName;

    internal const string PackageName = HomebrewSupport.DemoPackageName;

    internal const string LegacyPackageName = "sharpemu-demo.pkg";

    /// <summary>
    /// The demo package shipped with the emulator. It is published next to the x64 SharpEmu executable; the macOS
    /// GUI host runs from Contents/MacOS/arm64 inside the bundle (or from the sibling osx-arm64 folder of a build
    /// tree), so the emulator's directory is looked up the same way MainWindow.LocateEmulator finds the executable.
    /// </summary>
    internal static string? FindPackage(string baseDirectory)
    {
        foreach (var directory in EmulatorDirectories(baseDirectory))
        {
            var package = Path.GetFullPath(HomebrewSupport.DemoPackagePath(directory));
            if (Ps5PackageSource.IsPackagePath(package))
            {
                return package;
            }
        }

        return null;
    }

    /// <summary>True for the shipped demo, which runs without the homebrew module wherever the GUI host lives.</summary>
    internal static bool IsBundledDemo(string path, string baseDirectory) =>
        EmulatorDirectories(baseDirectory).Any(directory => string.Equals(
            Path.GetFullPath(HomebrewSupport.DemoPackagePath(directory)),
            Path.GetFullPath(path),
            OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal));

    private static IEnumerable<string> EmulatorDirectories(string baseDirectory)
    {
        yield return baseDirectory;
        if (OperatingSystem.IsMacOS())
        {
            yield return Path.Combine(baseDirectory, "..");
            yield return Path.Combine(baseDirectory, "..", "osx-x64");
        }
    }

    internal static void RemoveLegacyPackage(string baseDirectory)
    {
        // Only the GUI's own folder: inside a macOS bundle the emulator's folder is sealed by the signature.
        var package = Path.Combine(baseDirectory, FolderName, LegacyPackageName);
        if (!File.Exists(package))
        {
            return;
        }

        try
        {
            File.Delete(package);
            Console.Error.WriteLine($"[GUI][INFO] Removed the old bundled demo package '{package}'.");
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[GUI][WARN] Could not remove the old bundled demo package '{package}': {exception.Message}");
        }
    }
}
