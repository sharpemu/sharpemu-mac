// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs;
using SharpEmu.HLE.FileSystem;
using SharpEmu.Logging;

namespace SharpEmu.Core.Runtime;

public static class HomebrewSupport
{
    public const string DemoFolderName = "demo";
    public const string DemoPackageName = "IV0000-SEMU00001_00-SHARPEMUDEMO0000.pkg";
    public const string LibcModuleName = "libSceLibcInternal";
    public const string LibcFileName = LibcModuleName + ".prx";
    public const int DisabledExitCode = 8;
    public const int MissingModuleExitCode = 9;

    /// <summary>
    /// The folder of the x64 emulator, which is where the demo package ships and what the data-root layout is
    /// relative to. Not <see cref="AppContext.BaseDirectory"/>: the macOS GUI host is an arm64 process in another folder.
    /// </summary>
    public static string EmulatorDirectory => EmulatorLocator.DirectoryFor(AppContext.BaseDirectory);

    public static string ModulesDirectory => ModulesDirectoryFor(SharpEmuPaths.DataRoot, EmulatorDirectory);
    public static string LibcPath => Path.Combine(ModulesDirectory, LibcFileName);

    internal static string ModulesDirectoryFor(string dataRoot, string emulatorDirectory) =>
        SamePath(dataRoot, emulatorDirectory)
            ? Path.Combine(dataRoot, "user", "modules")
            : Path.Combine(dataRoot, "modules");

    public static string DemoPackagePath(string emulatorDirectory) =>
        Path.Combine(emulatorDirectory, DemoFolderName, DemoPackageName);

    public static bool IsBundledDemo(string path) => IsBundledDemo(path, EmulatorDirectory);

    public static bool IsBundledDemo(string path, string emulatorDirectory) =>
        SamePath(path, DemoPackagePath(emulatorDirectory));

    public static bool IsExecutionAllowed(bool isHomebrew, bool enabled, string path, string? emulatorDirectory = null) =>
        enabled || !RequiresSharedLibc(isHomebrew, path, emulatorDirectory);

    internal static bool RequiresSharedLibc(bool isHomebrew, string path, string? emulatorDirectory = null) =>
        isHomebrew && !IsBundledDemo(path, emulatorDirectory ?? EmulatorDirectory);

    // Two names are one path where the volume folds case (APFS and NTFS by default, not their case-sensitive
    // variants): the rule is the volume's, probed, not the OS's.
    private static bool SamePath(string left, string right)
    {
        var fullLeft = Path.TrimEndingDirectorySeparator(Path.GetFullPath(left));
        return string.Equals(fullLeft,
            Path.TrimEndingDirectorySeparator(Path.GetFullPath(right)),
            HostVolumeCase.FoldsAt(fullLeft) ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);
    }
}

public sealed class HomebrewDisabledException() : InvalidOperationException("Homebrew execution is disabled.");

public sealed class HomebrewModuleMissingException(string path)
    : FileNotFoundException($"The required homebrew module was not found at '{path}'.", path);
