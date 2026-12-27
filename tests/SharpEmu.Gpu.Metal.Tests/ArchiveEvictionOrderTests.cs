// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// Which files the shader archive gives up first, told from their times alone (no device): its writes, its touches and its
// backdated guesses are made here as the archive makes them.
public sealed class ArchiveEvictionOrderTests : IDisposable
{
    private readonly DirectoryInfo _directory = Directory.CreateTempSubdirectory("sharpemu-eviction");
    private static readonly DateTime Now = DateTime.UtcNow;
    // This translator build first opened the archive ten days ago.
    private static readonly DateTime BuildSince = Now.AddDays(-10);

    private static readonly HashSet<string> None = [];

    public void Dispose() => _directory.Delete(recursive: true);

    // written: days ago; used: days ago, or none when nothing loaded it since.
    private FileInfo File(string name, double written, double? used = null, bool guess = false)
    {
        var path = Path.Combine(_directory.FullName, name);
        System.IO.File.WriteAllBytes(path, [1]);
        System.IO.File.SetCreationTimeUtc(path, Now.AddDays(-written));
        System.IO.File.SetLastWriteTimeUtc(path, Now.AddDays(-(used ?? (guess ? written + 23 : written))));
        return new FileInfo(path);
    }

    [Fact]
    public void WhatThisBuildHasNoUseForGoesFirst()
    {
        FileInfo[] files =
        [
            File("used here", written: 20, used: 1),
            File("compiled here", written: 2),
            File("another build's, used then", written: 40, used: 12),
            File("another build's", written: 15),
            File("used here long ago", written: 20, used: 9),
            File("guess", written: 1, guess: true),
            File("older guess", written: 3, guess: true),
            File("guess that was used", written: 3, used: 0),
        ];

        Assert.Equal(
            ["another build's", "another build's, used then", "older guess", "guess", "compiled here", "used here long ago", "used here", "guess that was used"],
            MetalBinaryArchive.EvictionOrder(files, BuildSince).Select(static file => file.Name));
    }

    // The room left for new guesses counts what stays: neither another build's files nor guesses nothing has loaded.
    [Fact]
    public void AnUnusedGuessIsToldFromAFileTheGameNeeded()
    {
        Assert.True(MetalBinaryArchive.IsUnusedGuess(File("guess", written: 1, guess: true)));
        Assert.False(MetalBinaryArchive.IsUnusedGuess(File("used", written: 1, used: 0)));
        Assert.False(MetalBinaryArchive.IsUnusedGuess(File("compiled", written: 1)));
        Assert.False(MetalBinaryArchive.OfBuild(File("another build's", written: 15), BuildSince));
        Assert.True(MetalBinaryArchive.OfBuild(File("old, used here", written: 15, used: 2), BuildSince));
    }

    [Fact]
    public void TheRoomForGuessesCountsWhatStaysAndSurvivesAFileThatIsGone()
    {
        FileInfo[] files =
        [
            File("compiled here", written: 2),
            File("used here", written: 20, used: 1),
            File("another build's", written: 15),
            File("guess", written: 1, guess: true),
            File("removed meanwhile", written: 2),
        ];
        // Its times are read, as by an enumeration, before it goes.
        files[^1].Refresh();
        files[^1].Delete();
        files[^1].Refresh();

        Assert.Equal(2, MetalBinaryArchive.KeptBytes([.. files, new FileInfo(Path.Combine(_directory.FullName, "never there"))], BuildSince, None));
        Assert.Equal(2, MetalBinaryArchive.KeptBytes(files, DateTime.MinValue, None) - 1);
    }

    // The precompile adds what it stored this session to what stays; a library of those the game has loaded stays as well.
    [Fact]
    public void AGuessOfThisSessionTheGameLoadedIsLeftToWhoeverCountsIt()
    {
        FileInfo[] files =
        [
            File("compiled here", written: 2),
            File("stored and loaded", written: 0, used: 0),
            File("stored", written: 0, guess: true),
        ];
        Assert.Equal(2, MetalBinaryArchive.KeptBytes(files, BuildSince, None));
        Assert.Equal(1, MetalBinaryArchive.KeptBytes(files, BuildSince, new HashSet<string> { "stored and loaded", "stored" }));
    }

    // Setting a write time before the creation moves the creation on this file system; the order rests on it staying.
    [Fact]
    public void ABackdatedFileKeepsItsCreationTime()
    {
        var path = Path.Combine(_directory.FullName, "file");
        System.IO.File.WriteAllBytes(path, [1]);
        var created = System.IO.File.GetCreationTimeUtc(path);
        System.IO.File.SetLastWriteTimeUtc(path, Now.AddDays(-23));
        Assert.Equal(created, System.IO.File.GetCreationTimeUtc(path), TimeSpan.FromSeconds(1));
    }
}
