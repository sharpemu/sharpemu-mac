// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
using SharpEmu.Application;
using SharpEmu.Logging;
using Xunit;
namespace SharpEmu.Application.Tests;

// The catalog scan after upstream #1218/#1242: packages run in place, .exfat volumes are listed, homebrew is
// marked, a loose eboot.bin without game parameters is skipped, and the backdrop prefers pic1.png.
public sealed class GameCatalogScanTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"sharpemu-catalog-scan-{Guid.NewGuid():N}");

    public GameCatalogScanTests() => Directory.CreateDirectory(_root);

    public void Dispose() => Directory.Delete(_root, true);

    private static readonly HashSet<string> NoExclusions = new(GameLibraryPath.Comparer);

    private string GameFolder(string name, string? paramJson, params string[] art)
    {
        var folder = Path.Combine(_root, name);
        Directory.CreateDirectory(Path.Combine(folder, "sce_sys"));
        File.WriteAllBytes(Path.Combine(folder, "eboot.bin"), [1]);
        if (paramJson is not null)
        {
            File.WriteAllText(Path.Combine(folder, "sce_sys", "param.json"), paramJson);
        }

        foreach (var file in art)
        {
            File.WriteAllBytes(Path.Combine(folder, "sce_sys", file), [0]);
        }

        return folder;
    }

    [Fact]
    public void LooseEbootWithoutGameParametersIsNotListed()
    {
        GameFolder("bare", paramJson: null);
        var sfo = GameFolder("sfo", paramJson: null);
        File.WriteAllBytes(Path.Combine(sfo, "sce_sys", "param.sfo"), [0]);

        var game = Assert.Single(GameCatalog.ScanFolders([_root], NoExclusions));
        Assert.Equal(Path.GetFullPath(Path.Combine(sfo, "eboot.bin")), game.Path);
    }

    [Theory]
    [InlineData("{\"titleId\":\"IV0001\",\"contentId\":\"IV0000-SEMU00001_00-SHARPEMUDEMO0000\"}", true)]
    [InlineData("{\"titleId\":\"HB0001\",\"sdkVersion\":\"0x00000000\",\"requiredSystemSoftwareVersion\":0}", true)]
    [InlineData("{\"titleId\":\"PPSA1\",\"contentId\":\"UP0000-PPSA00001_00-GAME000000000000\",\"sdkVersion\":\"0x05000000\",\"requiredSystemSoftwareVersion\":\"0x0\"}", false)]
    public void HomebrewFollowsTheLoadersParamJsonRule(string paramJson, bool homebrew)
    {
        GameFolder("game", paramJson);
        Assert.Equal(homebrew, Assert.Single(GameCatalog.ScanFolders([_root], NoExclusions)).IsHomebrew);
    }

    [Fact]
    public void BackdropPrefersPic1ThenPic0()
    {
        var both = GameFolder("both", "{\"titleId\":\"PPSA1\"}", "pic0.png", "pic1.png");
        Assert.Equal(Path.Combine(both, "sce_sys", "pic1.png"), GameCatalog.FindBackgroundFor(Path.Combine(both, "eboot.bin")));
        var only = GameFolder("only", "{\"titleId\":\"PPSA2\"}", "pic0.png");
        Assert.Equal(Path.Combine(only, "sce_sys", "pic0.png"), GameCatalog.FindBackgroundFor(Path.Combine(only, "eboot.bin")));
    }

    [Fact]
    public void ExfatVolumesAndPackagesAreListedThroughTheirMetadataFolder()
    {
        var metadata = GameFolder("metadata", "{\"titleId\":\"PPSA9\",\"contentId\":\"IV0000-PPSA00009_00-HOMEBREW00000000\"}");
        var volumes = Path.Combine(_root, "volumes");
        Directory.CreateDirectory(volumes);
        var exfat = Path.Combine(volumes, "game.exfat");
        var package = Path.Combine(volumes, "game.pkg");
        var patch = Path.Combine(volumes, "patch.pkg");
        File.WriteAllBytes(exfat, [1, 2]);
        File.WriteAllBytes(package, [1, 2, 3]);
        File.WriteAllBytes(patch, [1]);
        var metadataEboot = Path.Combine(metadata, "eboot.bin");

        var games = GameCatalog.ScanFolders([volumes], NoExclusions,
            archiveMetadataPath: _ => metadataEboot,
            isListedPackage: path => !path.EndsWith("patch.pkg", StringComparison.Ordinal));

        Assert.Equal([Path.GetFullPath(exfat), Path.GetFullPath(package)], games.Select(game => game.Path).Order());
        Assert.All(games, game =>
        {
            Assert.Equal("PPSA9", game.TitleId);
            Assert.True(game.IsHomebrew);
        });
        Assert.Equal(2, games.Single(game => game.Path == Path.GetFullPath(exfat)).SizeBytes);
    }

    [Fact]
    public void ArchivesAndPackagesAreNotScannedWithoutTheirReaders()
    {
        File.WriteAllBytes(Path.Combine(_root, "game.exfat"), [1]);
        File.WriteAllBytes(Path.Combine(_root, "game.zar"), [1]);
        File.WriteAllBytes(Path.Combine(_root, "game.pkg"), [1]);
        Assert.Empty(GameCatalog.ScanFolders([_root], NoExclusions));
    }

    [Fact]
    public void CreateGameDescribesOneEntryLikeTheScan()
    {
        var folder = GameFolder("single", "{\"titleId\":\"PPSA3\",\"contentVersion\":\"01.000.000\"}", "icon0.png");
        var game = GameCatalog.CreateGame(Path.Combine(folder, "eboot.bin"));
        Assert.Equal("PPSA3", game.TitleId);
        Assert.Equal("01.000.000", game.Version);
        Assert.Equal("single", game.Name);
        Assert.EndsWith("icon0.png", game.CoverPath);
        Assert.False(game.IsHomebrew);
    }

    [Fact]
    public void ManualDownloadPagesNameTheReleaseOrNightlyTag()
    {
        var release = new Updater.UpdateEntry(BuildChannel.Release, "v1.0", new string('a', 40), DateTimeOffset.UnixEpoch,
            new Updater.UpdateInfo(new string('a', 40), "sharpemu-1.0-osx-arm64.tar.gz", "https://example.invalid/a", 1, "", "v1.0"));
        var nightly = release with
        {
            Channel = BuildChannel.Nightly,
            Asset = release.Asset with { TagName = "osx-arm64-aaaaaaa" },
        };

        Assert.Equal($"{ProjectLinks.RepositoryUrl}/releases/tag/v1.0", Updater.DownloadPageUrl(release));
        Assert.Equal("https://github.com/sharpemu/sharpemu-nightly/releases/tag/osx-arm64-aaaaaaa", Updater.DownloadPageUrl(nightly));
    }
}
