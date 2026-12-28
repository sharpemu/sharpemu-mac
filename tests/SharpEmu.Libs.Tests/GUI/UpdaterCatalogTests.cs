// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Net;
using SharpEmu.Application;
using SharpEmu.GUI;
using SharpEmu.Logging;
using Xunit;

namespace SharpEmu.Libs.Tests.GUI;

public sealed class UpdaterCatalogTests
{
    private const string WinDigest = "cf60349df6df11497f533ed53fdc40580af93a8b4ff6ffa073f6940797e02923";
    private const string ReleaseSha = "d191aad7a3b2263869b6344c7ec67f20fb68d9d8";
    private const string NightlySha = "2f889a0849a02666502813627fe4cc5d094119e1";
    private const string Upstream = "sharpemu/sharpemu";
    private const string Fork = "sharpemu/sharpemu-mac";
    private const string Nightly = "sharpemu/sharpemu-nightly";
    private static readonly DateTimeOffset Now = new(2026, 12, 6, 12, 0, 0, TimeSpan.Zero);

    [Fact]
    public void ParseReleaseEntries_ReadsCommitFromReleaseNotesLink()
    {
        var json = $$"""
            [
              {
                "tag_name": "v0.0.9-violet",
                "draft": false,
                "published_at": "2026-12-04T21:24:17Z",
                "body": "Automated SharpEmu v0.0.9-violet build for commit [`d191aad`](https://github.com/sharpemu/sharpemu/commit/{{ReleaseSha}}).\n\n## Changes",
                "assets": [
                  {
                    "name": "sharpemu-0.0.9-violet-linux-x64.tar.gz",
                    "size": 89283300,
                    "digest": "sha256:b2dfa425e4f3b6c84655ec85dd4363127eb27881f3650442df82d33e7f870195",
                    "browser_download_url": "https://github.com/sharpemu/sharpemu/releases/download/v0.0.9-violet/sharpemu-0.0.9-violet-linux-x64.tar.gz"
                  },
                  {
                    "name": "sharpemu-0.0.9-violet-win-x64.zip",
                    "size": 86590283,
                    "digest": "sha256:{{WinDigest}}",
                    "browser_download_url": "https://github.com/sharpemu/sharpemu/releases/download/v0.0.9-violet/sharpemu-0.0.9-violet-win-x64.zip"
                  }
                ]
              }
            ]
            """;

        var entries = Updater.ParseReleaseEntries(json, "win-x64", ".zip", Upstream);

        var entry = Assert.Single(entries);
        Assert.Equal(BuildChannel.Release, entry.Channel);
        Assert.Equal("v0.0.9-violet", entry.Title);
        Assert.Equal(ReleaseSha, entry.Sha);
        Assert.Equal(DateTimeOffset.Parse("2026-12-04T21:24:17Z"), entry.Date);
        Assert.Equal("sharpemu-0.0.9-violet-win-x64.zip", entry.Asset.Name);
        Assert.Equal(WinDigest, entry.Asset.Sha256);
        Assert.Equal(86590283, entry.Asset.Size);
        Assert.Equal("https://github.com/sharpemu/sharpemu/releases/download/v0.0.9-violet/sharpemu-0.0.9-violet-win-x64.zip", entry.Asset.DownloadUrl);
    }

    [Fact]
    public void ParseReleaseEntries_SkipsDraftsForeignAssetsAndUnlinkedCommitsButKeepsDigestlessForARefusal()
    {
        static string Release(string tag, bool draft, string body, string asset, string? digest, string? url = null) => $$"""
              {
                "tag_name": "{{tag}}",
                "draft": {{(draft ? "true" : "false")}},
                "published_at": {{(draft ? "null" : "\"2026-11-01T00:00:00Z\"")}},
                "body": "{{body}}",
                "assets": [
                  { "name": "{{asset}}", "size": 1, "digest": {{(digest is null ? "null" : $"\"sha256:{digest}\"")}},
                    "browser_download_url": "{{url ?? $"https://github.com/sharpemu/sharpemu/releases/download/{tag}/{asset}"}}" }
                ]
              }
            """;
        var link = $"Automated SharpEmu build from commit d191aad (https://github.com/sharpemu/sharpemu/commit/{ReleaseSha}).";
        var json = "[" + string.Join(",",
            Release("v0.1.0", true, link, "sharpemu-0.1.0-win-x64.zip", WinDigest),
            Release("v0.0.9", false, link, "sharpemu-0.0.9-linux-x64.tar.gz", WinDigest),
            Release("v0.0.8", false, link, "sharpemu-0.0.8-win-x64.zip", null),
            Release("v0.0.7", false, "No commit link here.", "sharpemu-0.0.7-win-x64.zip", WinDigest),
            Release("v0.0.6", false, $"Fixed in https://github.com/sharpemu/sharpemu/commit/{ReleaseSha}", "sharpemu-0.0.6-win-x64.zip", WinDigest),
            Release("v0.0.5", false, link, "sharpemu-0.0.5-win-x64.zip", WinDigest, "https://example.invalid/sharpemu-0.0.5-win-x64.zip"),
            Release("v0.0.4", false, $"Automated build from commit x (https://github.com/someone/fork/commit/{ReleaseSha}).", "sharpemu-0.0.4-win-x64.zip", WinDigest)) + "]";

        var entry = Assert.Single(Updater.ParseReleaseEntries(json, "win-x64", ".zip", Upstream));

        Assert.Equal("v0.0.8", entry.Title);
        Assert.Null(entry.Asset.Sha256); // listed, but DownloadVerifiedAsync refuses it (UpdateRefusal.MissingDigest)
    }

    // Real JSON of sharpemu/sharpemu-mac v0.0.7-pulse (gh api repos/sharpemu/sharpemu-mac/releases, 2026-12-16), body
    // shortened, plus the commit line the release workflow now appends ("Built from commit …").
    private const string MacReleaseJson = """
        [
          {
            "tag_name": "v0.0.7-pulse",
            "draft": false,
            "prerelease": false,
            "published_at": "2026-11-01T11:06:07Z",
            "body": "# SharpEmu for macOS v0.0.7-pulse\n\nFixed by [`0123abc`](https://github.com/sharpemu/sharpemu-mac/commit/0123abc0123abc0123abc0123abc0123abc0123a)\n\n---\n\nBuilt from commit 791a053 (https://github.com/sharpemu/sharpemu-mac/commit/791a053549b1364994377992a555092a3e76a283).\n",
            "assets": [
              {
                "browser_download_url": "https://github.com/sharpemu/sharpemu-mac/releases/download/v0.0.7-pulse/sharpemu-0.0.7-pulse-osx-x64-app.zip",
                "digest": "sha256:a52091eb9edd9a78413270d4f4920676bc8ab2b20e45b3a0dfa8ebb4b5282bf6",
                "name": "sharpemu-0.0.7-pulse-osx-x64-app.zip",
                "size": 148937984
              },
              {
                "browser_download_url": "https://github.com/sharpemu/sharpemu-mac/releases/download/v0.0.7-pulse/sharpemu-0.0.7-pulse-osx-x64.tar.gz",
                "digest": "sha256:63295f5bb16b620ce4d807107ae6b3fda6a7a744db24aa48292312d3c96e86e5",
                "name": "sharpemu-0.0.7-pulse-osx-x64.tar.gz",
                "size": 68697248
              }
            ]
          }
        ]
        """;

    [Theory]
    [InlineData("osx-x64-app", ".zip", "sharpemu-0.0.7-pulse-osx-x64-app.zip", "a52091eb9edd9a78413270d4f4920676bc8ab2b20e45b3a0dfa8ebb4b5282bf6", 148937984L)]
    [InlineData("osx-x64", ".tar.gz", "sharpemu-0.0.7-pulse-osx-x64.tar.gz", "63295f5bb16b620ce4d807107ae6b3fda6a7a744db24aa48292312d3c96e86e5", 68697248L)]
    public void ParseReleaseEntries_PicksTheMacStreamAndTheBuildCommitLine(string rid, string extension, string asset, string digest, long size)
    {
        var entry = Assert.Single(Updater.ParseReleaseEntries(MacReleaseJson, rid, extension, Fork));

        Assert.Equal("791a053549b1364994377992a555092a3e76a283", entry.Sha); // not the commit linked earlier in the notes
        Assert.Equal(asset, entry.Asset.Name);
        Assert.Equal(digest, entry.Asset.Sha256);
        Assert.Equal(size, entry.Asset.Size);
        Assert.Equal("https://github.com/sharpemu/sharpemu-mac/releases/tag/v0.0.7-pulse", Updater.DownloadPageUrl(entry));
    }

    // Installed osx-x64 builds accept any macOS and swap in whatever their stream offers. A release or nightly that has
    // only osx-arm64 assets offers them nothing, and the native build is not offered the last osx-x64 one.
    [Theory]
    [InlineData("osx-x64-app", "osx-arm64-app", ".zip")]
    [InlineData("osx-x64", "osx-arm64", ".tar.gz")]
    public void TheRetiredX64StreamsAndTheNativeOnesNeverMatchEachOther(string retired, string native, string extension)
    {
        var nativeRelease = MacReleaseJson.Replace("osx-x64", "osx-arm64", StringComparison.Ordinal);
        Assert.Single(Updater.ParseReleaseEntries(nativeRelease, native, extension, Fork));
        Assert.Empty(Updater.ParseReleaseEntries(nativeRelease, retired, extension, Fork));
        Assert.Empty(Updater.ParseReleaseEntries(MacReleaseJson, native, extension, Fork));

        var nativeNightlies = NightlyFeedJson.Replace("osx-x64", "osx-arm64", StringComparison.Ordinal);
        Assert.Single(Updater.ParseNightlyEntries(nativeNightlies, native, extension, Now, Fork, Nightly));
        Assert.Empty(Updater.ParseNightlyEntries(nativeNightlies, retired, extension, Now, Fork, Nightly));
        Assert.Empty(Updater.ParseNightlyEntries(NightlyFeedJson, native, extension, Now, Fork, Nightly));
    }

    [Fact]
    public void ParseReleaseEntries_IgnoresAnotherRepositorysAssetsAndCommitLinks()
    {
        Assert.Empty(Updater.ParseReleaseEntries(MacReleaseJson, "osx-x64-app", ".zip", Upstream));
    }

    // Real JSON of sharpemu/sharpemu-nightly (gh api repos/sharpemu/sharpemu-nightly/releases, 2026-12-16): the
    // fork's app and tarball nightlies of 5af2e46 and upstream's win-x64 nightly of ae26198, bodies shortened.
    private const string NightlyFeedJson = """
        [
          {
            "tag_name": "osx-x64-app-5af2e46", "draft": false, "prerelease": true, "published_at": "2026-12-06T02:35:39Z",
            "body": "Source: sharpemu/sharpemu-mac\nCommit: 5af2e468943b98d38019c552a5be6e6d9945d82a\nCommitted: 2026-12-06T02:12:42Z\nExpires: 2027-03-06T02:21:08Z\nVersion: 0.0.8-release.2\nRun: https://github.com/sharpemu/sharpemu-mac/actions/runs/47597772020\n\n## Changes\n",
            "assets": [ { "browser_download_url": "https://github.com/sharpemu/sharpemu-nightly/releases/download/osx-x64-app-5af2e46/sharpemu-osx-x64-app-5af2e46.zip",
                         "digest": "sha256:94633c608a0903f38eb9d31f1efaa1394c68f68532c22c4d2865a539b7bf738c", "name": "sharpemu-osx-x64-app-5af2e46.zip", "size": 158020726 } ]
          },
          {
            "tag_name": "osx-x64-5af2e46", "draft": false, "prerelease": true, "published_at": "2026-12-06T02:35:32Z",
            "body": "Source: sharpemu/sharpemu-mac\nCommit: 5af2e468943b98d38019c552a5be6e6d9945d82a\nCommitted: 2026-12-06T02:12:42Z\nExpires: 2027-03-06T02:21:08Z\nVersion: 0.0.8-release.2\n",
            "assets": [ { "browser_download_url": "https://github.com/sharpemu/sharpemu-nightly/releases/download/osx-x64-5af2e46/sharpemu-osx-x64-5af2e46.tar.gz",
                         "digest": "sha256:4d78a83f3fcc2d8c67a4e5851d0931b3bfcfd5a6598fff8027c475e21fc02c4f", "name": "sharpemu-osx-x64-5af2e46.tar.gz", "size": 87488192 } ]
          },
          {
            "tag_name": "win-x64-ae26198", "draft": false, "prerelease": true, "published_at": "2026-12-14T18:30:00Z",
            "body": "Source: sharpemu/sharpemu\nCommit: ae261989d3d8a1ac4439623dc5f2bf2087ad3b63\nCommitted: 2026-12-14T18:18:03Z\nExpires: 2027-03-14T18:18:08Z\nVersion: 0.0.9-violet\n",
            "assets": [ { "browser_download_url": "https://github.com/sharpemu/sharpemu-nightly/releases/download/win-x64-ae26198/sharpemu-win-x64-ae26198.zip",
                         "digest": "sha256:edc42b9086d552886db0e5dd553aeeb53079d0cb48bf2b3d8b53251857167971", "name": "sharpemu-win-x64-ae26198.zip", "size": 1 } ]
          }
        ]
        """;

    [Theory]
    [InlineData("osx-x64-app", ".zip", "sharpemu-osx-x64-app-5af2e46.zip", "94633c608a0903f38eb9d31f1efaa1394c68f68532c22c4d2865a539b7bf738c")]
    [InlineData("osx-x64", ".tar.gz", "sharpemu-osx-x64-5af2e46.tar.gz", "4d78a83f3fcc2d8c67a4e5851d0931b3bfcfd5a6598fff8027c475e21fc02c4f")]
    public void ParseNightlyEntries_ReadsTheForksMacStreams(string stream, string extension, string asset, string digest)
    {
        var entry = Assert.Single(Updater.ParseNightlyEntries(NightlyFeedJson, stream, extension, Now, Fork, Nightly));

        Assert.Equal("5af2e46", entry.Title);
        Assert.Equal("5af2e468943b98d38019c552a5be6e6d9945d82a", entry.Sha);
        Assert.Equal(asset, entry.Asset.Name);
        Assert.Equal(digest, entry.Asset.Sha256);
        Assert.Equal($"https://github.com/sharpemu/sharpemu-nightly/releases/tag/{entry.Asset.TagName}", Updater.DownloadPageUrl(entry));
    }

    [Fact]
    public void ParseNightlyEntries_KeepsOnlyBuildsOfTheGivenSourceRepository()
    {
        Assert.Empty(Updater.ParseNightlyEntries(NightlyFeedJson, "win-x64", ".zip", Now, Fork, Nightly));
        Assert.Single(Updater.ParseNightlyEntries(NightlyFeedJson, "win-x64", ".zip", Now, Upstream, Nightly));
        Assert.Empty(Updater.ParseNightlyEntries(NightlyFeedJson, "osx-x64-app", ".zip", Now, Upstream, Nightly));
    }

    [Fact]
    public void ForkLinksUseTheForkSlug()
    {
        Assert.Equal(Fork, ProjectLinks.RepositorySlug);
        Assert.Equal($"https://api.github.com/repos/{Fork}/compare/aaa...bbb", ProjectLinks.CompareApiUrl("aaa", "bbb"));
        Assert.Equal($"https://github.com/{Fork}/commit/abc", ProjectLinks.CommitUrl("abc"));
        Assert.StartsWith($"https://api.github.com/repos/{Fork}/releases", ProjectLinks.ReleasesApiUrl, StringComparison.Ordinal);
    }

    [Fact]
    public void ParseNightlyEntries_ReadsStreamRelease()
    {
        var json = NightlyJson("win-x64-2f889a0", "sharpemu-win-x64-2f889a0.zip", NightlyBody("2027-03-05T23:49:58Z"));

        var entries = Updater.ParseNightlyEntries(json, "win-x64", ".zip", Now, Upstream, Nightly);

        var entry = Assert.Single(entries);
        Assert.Equal(BuildChannel.Nightly, entry.Channel);
        Assert.Equal("2f889a0", entry.Title);
        Assert.Equal(NightlySha, entry.Sha);
        Assert.Equal(DateTimeOffset.Parse("2026-12-05T23:40:00Z"), entry.Date);
        Assert.Equal("win-x64-2f889a0", entry.Asset.TagName);
        Assert.Equal(WinDigest, entry.Asset.Sha256);
    }

    [Fact]
    public void ParseNightlyEntries_DoesNotMatchLongerStreamPrefix()
    {
        var json = NightlyJson("osx-x64-app-2f889a0", "sharpemu-osx-x64-app-2f889a0.zip", NightlyBody("2027-03-05T23:49:58Z"));

        Assert.Empty(Updater.ParseNightlyEntries(json, "osx-x64", ".tar.gz", Now, Upstream, Nightly));
    }

    [Fact]
    public void ParseNightlyEntries_HidesExpiredBuilds()
    {
        var json = NightlyJson("win-x64-2f889a0", "sharpemu-win-x64-2f889a0.zip", NightlyBody("2026-12-06T11:59:59Z"));

        Assert.Empty(Updater.ParseNightlyEntries(json, "win-x64", ".zip", Now, Upstream, Nightly));
    }

    [Fact]
    public void ParseNightlyEntries_SkipsBodiesWithoutCommit()
    {
        var json = NightlyJson(
            "win-x64-2f889a0",
            "sharpemu-win-x64-2f889a0.zip",
            "Source: sharpemu/sharpemu\nCommitted: 2026-12-05T23:40:00Z\nExpires: 2027-03-05T23:49:58Z");

        Assert.Empty(Updater.ParseNightlyEntries(json, "win-x64", ".zip", Now, Upstream, Nightly));
    }

    [Fact]
    public void NewestNightlies_OrdersByCommitDateAndKeepsTheNewest()
    {
        var listed = Enumerable.Range(0, 40).Select(day => new Updater.UpdateEntry(
            BuildChannel.Nightly,
            $"build{day}",
            NightlySha,
            Now.AddDays(day),
            new Updater.UpdateInfo(NightlySha, "a.zip", "https://example.invalid/a.zip", 1, WinDigest, "tag")));

        var newest = Updater.NewestNightlies(listed);

        Assert.Equal(30, newest.Count);
        Assert.Equal("build39", newest[0].Title);
        Assert.Equal("build10", newest[^1].Title);
    }

    [Fact]
    public void ParseComparison_ReadsAheadCommits()
    {
        var json = """
            {
              "status": "ahead",
              "ahead_by": 2,
              "behind_by": 0,
              "total_commits": 2,
              "html_url": "https://github.com/sharpemu/sharpemu/compare/d191aad...2f889a0",
              "commits": [
                {
                  "sha": "aa3e93c78aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                  "html_url": "https://github.com/sharpemu/sharpemu/commit/aa3e93c78aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                  "commit": {
                    "message": "[HLE/FileSystem] Run PS4 fake packages in place\n\nBody text",
                    "author": { "name": "Someone", "date": "2026-12-05T20:00:00Z" },
                    "committer": { "name": "GitHub", "date": "2026-12-05T21:00:00Z" }
                  }
                },
                {
                  "sha": "2f889a0849a02666502813627fe4cc5d094119e1",
                  "html_url": "https://github.com/sharpemu/sharpemu/commit/2f889a0849a02666502813627fe4cc5d094119e1",
                  "commit": {
                    "message": "[Tests] Fix the cache format refresh test",
                    "author": { "name": "Another", "date": "2026-12-05T22:00:00Z" },
                    "committer": { "name": "Another", "date": "2026-12-05T23:40:00Z" }
                  }
                }
              ]
            }
            """;

        var comparison = Updater.ParseComparison(json);

        Assert.Equal("ahead", comparison.Status);
        Assert.Equal(2, comparison.AheadBy);
        Assert.Equal(2, comparison.TotalCommits);
        Assert.Equal("https://github.com/sharpemu/sharpemu/compare/d191aad...2f889a0", comparison.HtmlUrl);
        Assert.Equal(2, comparison.Commits.Count);
        Assert.Equal("[HLE/FileSystem] Run PS4 fake packages in place", comparison.Commits[0].Subject);
        Assert.Equal("Someone", comparison.Commits[0].Author);
        Assert.Equal(DateTimeOffset.Parse("2026-12-05T21:00:00Z"), comparison.Commits[0].Date);
        Assert.Equal(
            "https://github.com/sharpemu/sharpemu/commit/aa3e93c78aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            comparison.Commits[0].Url);
    }

    [Fact]
    public void ParseComparison_ReadsBehindStatus()
    {
        var json = """
            {
              "status": "behind",
              "ahead_by": 0,
              "behind_by": 3,
              "total_commits": 0,
              "html_url": "https://github.com/sharpemu/sharpemu/compare/a...b",
              "commits": []
            }
            """;

        var comparison = Updater.ParseComparison(json);

        Assert.Equal("behind", comparison.Status);
        Assert.Equal(3, comparison.BehindBy);
        Assert.Empty(comparison.Commits);
    }

    [Theory]
    [InlineData(HttpStatusCode.Forbidden, "0", true)]
    [InlineData(HttpStatusCode.TooManyRequests, null, true)]
    [InlineData(HttpStatusCode.Forbidden, null, false)]
    [InlineData(HttpStatusCode.NotFound, "0", false)]
    [InlineData(HttpStatusCode.OK, "0", false)]
    public void ThrowIfRateLimited_ThrowsForExhaustedLimit(HttpStatusCode status, string? remaining, bool throws)
    {
        using var response = new HttpResponseMessage(status);
        if (remaining is not null)
        {
            response.Headers.Add("X-RateLimit-Remaining", remaining);
        }

        var exception = Record.Exception(() => Updater.ThrowIfRateLimited(response));

        if (throws)
        {
            Assert.IsType<Updater.RateLimitedException>(exception);
        }
        else
        {
            Assert.Null(exception);
        }
    }

    private static string NightlyBody(string expires) =>
        $"Source: sharpemu/sharpemu\nCommit: {NightlySha}\nCommitted: 2026-12-05T23:40:00Z\nExpires: {expires}\nVersion: 0.0.9-violet\nRun: https://github.com/sharpemu/sharpemu/actions/runs/1";

    private static string NightlyJson(string tag, string assetName, string body) =>
        $$"""
        [
          {
            "tag_name": "{{tag}}",
            "draft": false,
            "published_at": "2026-12-06T00:10:00Z",
            "body": {{System.Text.Json.JsonSerializer.Serialize(body)}},
            "assets": [
              {
                "name": "{{assetName}}",
                "size": 86590283,
                "digest": "sha256:{{WinDigest}}",
                "browser_download_url": "https://github.com/sharpemu/sharpemu-nightly/releases/download/{{tag}}/{{assetName}}"
              }
            ]
          }
        ]
        """;
}
