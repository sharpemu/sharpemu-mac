// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Runtime;
using SharpEmu.GUI;
using SharpEmu.HLE.FileSystem;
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

    // Two spellings of one path are one path where the volume folds case (APFS and NTFS by default) and two where it
    // does not; the volume decides, not the OS.
    [Fact]
    public void PathsCompareByTheVolumesCaseRule()
    {
        var directory = Directory.CreateTempSubdirectory("bundled-demo-case-");
        try
        {
            var demo = Directory.CreateDirectory(Path.Combine(directory.FullName, BundledDemo.FolderName)).FullName;
            var package = Path.Combine(demo, BundledDemo.PackageName);
            File.WriteAllBytes(package, [0x7F, 0x46, 0x49, 0x48]);
            var respelled = Path.Combine(directory.FullName.ToUpperInvariant(), BundledDemo.FolderName.ToUpperInvariant(), BundledDemo.PackageName);

            var folds = HostVolumeCase.FoldsAt(package);
            Assert.Equal(folds, File.Exists(respelled));
            Assert.Equal(folds, HomebrewSupport.IsBundledDemo(respelled, directory.FullName));
            Assert.True(HomebrewSupport.IsBundledDemo(package, directory.FullName));
            Assert.Equal(
                folds ? Path.Combine(directory.FullName, "user", "modules") : Path.Combine(directory.FullName, "modules"),
                HomebrewSupport.ModulesDirectoryFor(directory.FullName, directory.FullName.ToUpperInvariant()));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Theory]
    [InlineData("SharpEmu.app/Contents/MacOS", "SharpEmu.app/Contents/MacOS")]
    [InlineData("bin", "bin/win-x64")]
    public void FindPackageLooksInTheEmulatorFolder(string baseFolder, string emulator)
    {
        var directory = Directory.CreateTempSubdirectory("bundled-demo-test-");
        try
        {
            var baseDirectory = Directory.CreateDirectory(Path.Combine(directory.FullName, baseFolder)).FullName;
            var demo = Directory.CreateDirectory(Path.Combine(directory.FullName, emulator, BundledDemo.FolderName)).FullName;
            var package = Path.Combine(demo, BundledDemo.PackageName);
            File.WriteAllBytes(package, [0x7F, 0x46, 0x49, 0x48]);

            File.WriteAllBytes(Path.Combine(directory.FullName, emulator, EmulatorLocator.ExecutableName), [0]);

            var emulatorDirectory = EmulatorLocator.DirectoryFor(baseDirectory);
            Assert.Equal(Path.GetFullPath(Path.Combine(directory.FullName, emulator)), emulatorDirectory);
            Assert.Equal(package, BundledDemo.FindPackage(baseDirectory));
            Assert.True(HomebrewSupport.IsBundledDemo(package, emulatorDirectory));
            Assert.Equal(baseFolder == emulator, HomebrewSupport.IsBundledDemo(package, baseDirectory));
            Assert.False(HomebrewSupport.IsBundledDemo(Path.Combine(directory.FullName, "other.pkg"), emulatorDirectory));
            Assert.False(HomebrewSupport.RequiresSharedLibc(true, package, emulatorDirectory));
            Assert.Equal(baseFolder != emulator, HomebrewSupport.RequiresSharedLibc(true, package, baseDirectory));
            // The data root of a portable install is the emulator's folder.
            Assert.Equal(
                Path.Combine(emulatorDirectory, "user", "modules"),
                HomebrewSupport.ModulesDirectoryFor(emulatorDirectory, emulatorDirectory));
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
