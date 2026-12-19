// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Application;
using SharpEmu.Logging;
using Xunit;

namespace SharpEmu.Libs.Tests.GUI;

/// <summary>The update catalog and the "is there something newer" decision against a copy of the real nightly feed.</summary>
public sealed class UpdaterLiveFeedTests
{
    private const string Fork = "sharpemu/sharpemu-mac";
    private const string Upstream = "sharpemu/sharpemu";
    private const string Nightly = "sharpemu/sharpemu-nightly";
    private const string Sha5af2e46 = "5af2e468943b98d38019c552a5be6e6d9945d82a";
    private const string Sha34b3f3e = "34b3f3e6c5a2d9266b8e3b954e53394d015686c2";
    private static readonly DateTimeOffset Now = new(2026, 12, 16, 12, 0, 0, TimeSpan.Zero);
    private static readonly DateTimeOffset Date34b3f3e = DateTimeOffset.Parse("2026-12-06T00:59:38Z");
    private static readonly DateTimeOffset Date5af2e46 = DateTimeOffset.Parse("2026-12-06T02:12:42Z");

    [Fact]
    public void AppBundleStreamListsTheForksBuildsNewestFirst()
    {
        var entries = Updater.NewestNightlies(
            Updater.ParseNightlyEntries(LiveNightlyFeed.Json, "osx-x64-app", ".zip", Now, Fork, Nightly));

        Assert.Equal(["5af2e46", "34b3f3e"], entries.Select(entry => entry.Title));
        Assert.Equal([Sha5af2e46, Sha34b3f3e], entries.Select(entry => entry.Sha));
        Assert.Equal([Date5af2e46, Date34b3f3e], entries.Select(entry => entry.Date));
        Assert.Equal(
            [
                "https://github.com/sharpemu/sharpemu-nightly/releases/download/osx-x64-app-5af2e46/sharpemu-osx-x64-app-5af2e46.zip",
                "https://github.com/sharpemu/sharpemu-nightly/releases/download/osx-x64-app-34b3f3e/sharpemu-osx-x64-app-34b3f3e.zip",
            ],
            entries.Select(entry => entry.Asset.DownloadUrl));
        Assert.Equal(
            ["94633c608a0903f38eb9d31f1efaa1394c68f68532c22c4d2865a539b7bf738c", "03e35b58f05941274208294c4500edfcfee61c2d4771504562ebdc3bf600467d"],
            entries.Select(entry => entry.Asset.Sha256));
        Assert.Equal([158020726L, 158020854L], entries.Select(entry => entry.Asset.Size));
        Assert.All(entries, entry => Assert.True(Updater.IsTrustedDownloadUri(new Uri(entry.Asset.DownloadUrl))));
    }

    [Fact]
    public void LooseStreamListsTheForksArchivesNewestFirst()
    {
        var entries = Updater.NewestNightlies(
            Updater.ParseNightlyEntries(LiveNightlyFeed.Json, "osx-x64", ".tar.gz", Now, Fork, Nightly));

        Assert.Equal(["5af2e46", "34b3f3e"], entries.Select(entry => entry.Title));
        Assert.Equal(
            ["4d78a83f3fcc2d8c67a4e5851d0931b3bfcfd5a6598fff8027c475e21fc02c4f", "ce21897c7ec702d4a1a7a2ff00c17f46f0756b2a2b596acbb0dc2d24f0b18149"],
            entries.Select(entry => entry.Asset.Sha256));
        Assert.All(entries, entry => Assert.EndsWith(".tar.gz", entry.Asset.Name, StringComparison.Ordinal));
    }

    [Fact]
    public void NoUpstreamBuildIsOfferedToAMacInstall()
    {
        Assert.Empty(Updater.ParseNightlyEntries(LiveNightlyFeed.Json, "win-x64", ".zip", Now, Fork, Nightly));

        // Upstream publishing an osx stream of its own later must not reach a macOS fork install.
        var crafted = """
            {
              "tag_name": "osx-x64-app-ae26198",
              "draft": false,
              "published_at": "2027-01-01T00:00:00Z",
              "body": "Source: sharpemu/sharpemu\nCommit: ae261989d3d8a1ac4439623dc5f2bf2087ad3b63\nCommitted: 2027-01-01T00:00:00Z\nExpires: 2027-04-01T00:00:00Z\nVersion: 0.0.9-violet\n",
              "assets": [ { "name": "sharpemu-osx-x64-app-ae26198.zip", "size": 1, "digest": "sha256:edc42b9086d552886db0e5dd553aeeb53079d0cb48bf2b3d8b53251857167971",
                            "browser_download_url": "https://github.com/sharpemu/sharpemu-nightly/releases/download/osx-x64-app-ae26198/sharpemu-osx-x64-app-ae26198.zip" } ]
            }
            """;
        var merged = LiveNightlyFeed.Json.TrimEnd().TrimEnd(']') + "," + crafted + "]";
        Assert.Equal(
            ["5af2e46", "34b3f3e"],
            Updater.ParseNightlyEntries(merged, "osx-x64-app", ".zip", Now, Fork, Nightly).Select(entry => entry.Title));
        Assert.Single(Updater.ParseNightlyEntries(merged, "osx-x64-app", ".zip", Now, Upstream, Nightly));
    }

    [Fact]
    public void BuildFrom34b3f3eIsOfferedTheNewerNightly()
    {
        var offered = Updater.SelectNewestEntry([], Feed("osx-x64-app", ".zip"), "34b3f3e", Date34b3f3e);

        Assert.Equal("5af2e46", offered?.Title);
    }

    [Fact]
    public void BuildFrom5af2e46IsOfferedNothing() =>
        Assert.Null(Updater.SelectNewestEntry([], Feed("osx-x64-app", ".zip"), "5af2e46", Date5af2e46));

    [Fact]
    public void ADowngradeIsNotOffered()
    {
        var onlyOlder = Feed("osx-x64-app", ".zip").Where(entry => entry.Title == "34b3f3e").ToList();

        Assert.Null(Updater.SelectNewestEntry([], onlyOlder, "5af2e46", Date5af2e46));
    }

    [Fact]
    public void ALocalBuildIsNotSupportedSoNoUpdateIsEverChecked()
    {
        // A local build carries no workflow metadata (no event, no ref), whatever its configuration and repository.
        Assert.Equal(
            BuildChannel.Unofficial,
            BuildInfo.ResolveChannel("Release", Fork, Fork, eventName: null, gitRef: null, Sha5af2e46[..7]));

        // The test host is such a build everywhere except this repository's own pushes to main and to a version
        // tag, where the workflow stamps the host itself as a nightly or a release.
        if (BuildInfo.Channel == BuildChannel.Unofficial)
        {
            Assert.False(Updater.IsSupported);
        }
    }

    private static IReadOnlyList<Updater.UpdateEntry> Feed(string stream, string extension) =>
        Updater.ParseNightlyEntries(LiveNightlyFeed.Json, stream, extension, Now, Fork, Nightly);
}
