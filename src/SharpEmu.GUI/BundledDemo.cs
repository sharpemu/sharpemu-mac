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
    /// The demo package shipped with the emulator, in the emulator's folder (<see cref="EmulatorLocator"/>): the macOS
    /// GUI host runs from another one.
    /// </summary>
    internal static string? FindPackage(string baseDirectory)
    {
        var package = Path.GetFullPath(HomebrewSupport.DemoPackagePath(EmulatorLocator.DirectoryFor(baseDirectory)));
        return Ps5PackageSource.IsPackagePath(package) ? package : null;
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
