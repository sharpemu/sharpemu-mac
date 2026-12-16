// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Runtime;
using Xunit;

namespace SharpEmu.Libs.Tests.Runtime;

// The GUI asks for the emulator's folder once per game (module and demo checks), so the folder is searched for until
// it is found and then kept: no file probes after the first success.
public sealed class EmulatorLocatorTests : IDisposable
{
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory("emulator-locator-test-");

    public void Dispose() => _root.Delete(recursive: true);

    [Fact]
    public void TheFolderFoundOnceIsKeptWithoutLookingAgain()
    {
        var guiDirectory = Directory.CreateDirectory(Path.Combine(_root.FullName, "bin", "osx-arm64")).FullName;
        var emulatorDirectory = Directory.CreateDirectory(Path.Combine(_root.FullName, "bin", "osx-x64")).FullName;
        var executable = Path.Combine(emulatorDirectory, EmulatorLocator.ExecutableName);
        File.WriteAllBytes(executable, [0]);

        Assert.Equal(emulatorDirectory, EmulatorLocator.DirectoryFor(guiDirectory));

        // The installation's layout does not change under a running process: the answer stays the emulator's
        // folder even once the executable is gone (what lives in it is checked by whoever reads it).
        File.Delete(executable);
        Assert.Equal(emulatorDirectory, EmulatorLocator.DirectoryFor(guiDirectory));
        Assert.Equal(emulatorDirectory, EmulatorLocator.DirectoryFor(guiDirectory + Path.DirectorySeparatorChar));
        // Finding the executable itself always looks at the disk.
        Assert.Null(EmulatorLocator.FindExecutable(guiDirectory));
    }

    [Fact]
    public void AnEmptyBaseDirectoryIsTheCurrentFolderAsBefore()
    {
        var expected = EmulatorLocator.FindExecutable(string.Empty) is { } found ? Path.GetDirectoryName(found) : string.Empty;

        Assert.Equal(expected, EmulatorLocator.DirectoryFor(string.Empty));
    }

    [Fact]
    public void AFolderWithoutTheEmulatorIsAskedAgainUntilItAppears()
    {
        var guiDirectory = Directory.CreateDirectory(Path.Combine(_root.FullName, "bin", "osx-arm64")).FullName;
        var emulatorDirectory = Directory.CreateDirectory(Path.Combine(_root.FullName, "bin", "osx-x64")).FullName;

        Assert.Equal(guiDirectory, EmulatorLocator.DirectoryFor(guiDirectory));

        File.WriteAllBytes(Path.Combine(emulatorDirectory, EmulatorLocator.ExecutableName), [0]);
        Assert.Equal(emulatorDirectory, EmulatorLocator.DirectoryFor(guiDirectory));
    }
}
