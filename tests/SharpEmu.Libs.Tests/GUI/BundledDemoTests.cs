// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.GUI;
using Xunit;

namespace SharpEmu.Libs.Tests.GUI;

public sealed class BundledDemoTests
{
    [Fact]
    public void FindPackageRequiresAPs5Package()
    {
        var directory = Directory.CreateTempSubdirectory("bundled-demo-test-");
        try
        {
            var root = Directory.CreateDirectory(Path.Combine(directory.FullName, BundledDemo.FolderName)).FullName;
            var package = Path.Combine(root, BundledDemo.PackageName);
            Assert.Null(BundledDemo.FindPackage(directory.FullName));

            File.WriteAllBytes(package, [0x7F, 0x43, 0x4E, 0x54]);
            Assert.Null(BundledDemo.FindPackage(directory.FullName));

            File.WriteAllBytes(package, [0x7F, 0x46, 0x49, 0x48]);
            Assert.Equal(package, BundledDemo.FindPackage(directory.FullName));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    // SharpEmu.app: the GUI host runs from Contents/MacOS/arm64, the demo ships in Contents/MacOS/demo next to the
    // x64 emulator; a build tree has osx-arm64 next to osx-x64.
    [Theory]
    [InlineData("SharpEmu.app/Contents/MacOS/arm64", "SharpEmu.app/Contents/MacOS")]
    [InlineData("bin/osx-arm64", "bin/osx-x64")]
    public void FindPackageLooksInTheEmulatorFolderOfTheMacGuiHost(string guiHost, string emulator)
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var directory = Directory.CreateTempSubdirectory("bundled-demo-test-");
        try
        {
            var guiDirectory = Directory.CreateDirectory(Path.Combine(directory.FullName, guiHost)).FullName;
            var demo = Directory.CreateDirectory(Path.Combine(directory.FullName, emulator, BundledDemo.FolderName)).FullName;
            var package = Path.Combine(demo, BundledDemo.PackageName);
            File.WriteAllBytes(package, [0x7F, 0x46, 0x49, 0x48]);

            Assert.Equal(package, BundledDemo.FindPackage(guiDirectory));
            Assert.True(BundledDemo.IsBundledDemo(package, guiDirectory));
            Assert.False(BundledDemo.IsBundledDemo(Path.Combine(directory.FullName, "other.pkg"), guiDirectory));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public void RemoveLegacyPackageDeletesOnlyTheOldDemoPackage()
    {
        var directory = Directory.CreateTempSubdirectory("bundled-demo-test-");
        try
        {
            var root = Directory.CreateDirectory(Path.Combine(directory.FullName, BundledDemo.FolderName)).FullName;
            var current = Path.Combine(root, BundledDemo.PackageName);
            var legacy = Path.Combine(root, BundledDemo.LegacyPackageName);
            var other = Path.Combine(root, "other.pkg");
            foreach (var package in new[] { current, legacy, other })
            {
                File.WriteAllBytes(package, [0x7F, 0x46, 0x49, 0x48]);
            }

            BundledDemo.RemoveLegacyPackage(directory.FullName);

            Assert.True(File.Exists(current));
            Assert.False(File.Exists(legacy));
            Assert.True(File.Exists(other));
            Assert.Equal(current, BundledDemo.FindPackage(directory.FullName));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public void RemoveLegacyPackageIgnoresAMissingPackage()
    {
        var directory = Directory.CreateTempSubdirectory("bundled-demo-test-");
        try
        {
            BundledDemo.RemoveLegacyPackage(directory.FullName);

            Assert.False(Directory.Exists(Path.Combine(directory.FullName, BundledDemo.FolderName)));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }
}
