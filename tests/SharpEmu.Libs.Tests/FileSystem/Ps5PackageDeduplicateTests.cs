// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.FileSystem;
using SharpEmu.HLE.FileSystem.Pkg;
using Xunit;

namespace SharpEmu.Libs.Tests.FileSystem;

public sealed class Ps5PackageDeduplicateTests
{
    // Two inner files whose names differ only by case are one host file where the destination volume folds case
    // (default APFS and NTFS), and extracting both would have two workers writing it at once. The later one wins, the
    // earlier is not extracted; on a case-sensitive volume they stay two files.
    [Fact]
    public void CaseCollidingNamesAreOneTargetOnAVolumeThatFoldsCase()
    {
        var destination = Directory.CreateTempSubdirectory("ps5pkg-dedupe-").FullName;
        try
        {
            File.WriteAllText(Path.Combine(destination, "probe.txt"), "x");
            var folds = File.Exists(Path.Combine(destination, "PROBE.TXT"));
            Assert.Equal(folds, HostVolumeCase.FoldsAt(destination));

            var first = new Ps5InnerFile(["data", "A.txt"], 0, 16);
            var second = new Ps5InnerFile(["data", "a.txt"], 0x1000, 32);
            var other = new Ps5InnerFile(["data", "b.txt"], 0x2000, 8);
            var targets = new List<(string Path, Ps5InnerFile File)>
            {
                (Path.Combine(destination, "data", "A.txt"), first),
                (Path.Combine(destination, "data", "b.txt"), other),
                (Path.Combine(destination, "data", "a.txt"), second),
            };

            var kept = Ps5Package.DeduplicateTargets(targets, destination);

            if (folds)
            {
                Assert.Equal([other, second], kept.Select(target => target.File));
            }
            else
            {
                Assert.Equal([first, other, second], kept.Select(target => target.File));
            }

            var again = Ps5Package.DeduplicateTargets(targets, destination);
            Assert.Equal(kept, again);
        }
        finally
        {
            Directory.Delete(destination, recursive: true);
        }
    }

    [Fact]
    public void ADestinationNotCreatedYetTakesTheRuleOfItsNearestExistingParent()
    {
        var root = Directory.CreateTempSubdirectory("ps5pkg-dedupe-").FullName;
        try
        {
            Assert.Equal(HostVolumeCase.FoldsAt(root), HostVolumeCase.FoldsAt(Path.Combine(root, "not", "made", "yet")));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // A volume pathconf cannot answer for (a network or foreign file system, any Linux volume) must not be guessed:
    // guessing "case matters" on a folding volume has two workers write one file, guessing "folds" on a
    // case-sensitive one drops a file. The folder's own name under the other case decides, with nothing written.
    [Fact]
    public void AVolumeThatGivesNoAnswerIsDecidedByAnExistingName()
    {
        var destination = Directory.CreateTempSubdirectory("ps5pkg-NoAnswer-").FullName;
        try
        {
            File.WriteAllText(Path.Combine(destination, "probe.txt"), "x");
            var folds = File.Exists(Path.Combine(destination, "PROBE.TXT"));

            Assert.Equal(folds, HostVolumeCase.FoldsByName(destination, Directory.Exists, ListsEntry));
            Assert.Equal(1, Directory.GetFileSystemEntries(destination).Length);

            HostVolumeCase.PathConfOverride = static _ => -1;
            HostVolumeCase.Reset();
            Assert.Equal(folds, HostVolumeCase.Folds(destination));
            Assert.Equal(folds, HostVolumeCase.FoldsAt(Path.Combine(destination, "not", "made", "yet")));
        }
        finally
        {
            HostVolumeCase.PathConfOverride = null;
            HostVolumeCase.Reset();
            Directory.Delete(destination, recursive: true);
        }
    }

    [Fact]
    public void TheNameProbeTellsAFoldedNameFromADistinctSiblingAndFromNoSuchName()
    {
        var root = Path.GetPathRoot(Path.GetTempPath())!;
        var folder = Path.Combine(root, "vol", "Games");
        var otherCase = Path.Combine(root, "vol", "gAMES");

        // The other spelling does not exist: case matters.
        Assert.False(HostVolumeCase.FoldsByName(folder, static _ => false, static (_, _) => false));
        // It resolves, and the parent lists no entry spelled that way: the volume folded it.
        Assert.True(HostVolumeCase.FoldsByName(folder, path => path == otherCase, static (_, _) => false));
        // It resolves because a sibling is really spelled that way: case matters.
        Assert.False(HostVolumeCase.FoldsByName(folder, path => path == otherCase, (parent, name) => name == "gAMES"));
        // A name without letters says nothing; the next folder up is asked.
        var digits = Path.Combine(folder, "0001");
        Assert.True(HostVolumeCase.FoldsByName(digits, path => path == otherCase, static (_, _) => false));
        Assert.False(HostVolumeCase.FoldsByName(Path.Combine(root, "0001"), static _ => true, static (_, _) => false));
    }

    private static bool ListsEntry(string parent, string name) =>
        Directory.EnumerateFileSystemEntries(parent).Any(entry => Path.GetFileName(entry) == name);
}
