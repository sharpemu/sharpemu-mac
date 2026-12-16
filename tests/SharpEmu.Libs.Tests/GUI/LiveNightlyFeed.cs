// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Tests.GUI;

/// <summary>
/// A trimmed copy of what <c>gh api repos/sharpemu/sharpemu-nightly/releases?per_page=100</c> returned on 2026-12-16:
/// the four sharpemu-mac macOS builds (two commits, app bundle and loose archive) and three sharpemu win-x64 builds.
/// Bodies are cut after the Version/Run lines; digests, sizes and download URLs are the real ones.
/// </summary>
internal static class LiveNightlyFeed
{
    public const string Json = """
[
  {
    "tag_name": "osx-x64-app-5af2e46",
    "draft": false,
    "prerelease": true,
    "published_at": "2026-12-06T02:35:39Z",
    "body": "Source: sharpemu/sharpemu-mac\nCommit: 5af2e468943b98d38019c552a5be6e6d9945d82a\nCommitted: 2026-12-06T02:12:42Z\nExpires: 2027-03-06T02:21:08Z\nVersion: 0.0.8-release.2\nRun: https://github.com/sharpemu/sharpemu-mac/actions/runs/47597772020",
    "assets": [
      {
        "name": "sharpemu-osx-x64-app-5af2e46.zip",
        "size": 158020726,
        "digest": "sha256:94633c608a0903f38eb9d31f1efaa1394c68f68532c22c4d2865a539b7bf738c",
        "browser_download_url": "https://github.com/sharpemu/sharpemu-nightly/releases/download/osx-x64-app-5af2e46/sharpemu-osx-x64-app-5af2e46.zip"
      }
    ]
  },
  {
    "tag_name": "osx-x64-app-34b3f3e",
    "draft": false,
    "prerelease": true,
    "published_at": "2026-12-06T01:40:21Z",
    "body": "Source: sharpemu/sharpemu-mac\nCommit: 34b3f3e6c5a2d9266b8e3b954e53394d015686c2\nCommitted: 2026-12-06T00:59:38Z\nExpires: 2027-03-06T01:31:41Z\nVersion: 0.0.8-release.2\nRun: https://github.com/sharpemu/sharpemu-mac/actions/runs/47593532550",
    "assets": [
      {
        "name": "sharpemu-osx-x64-app-34b3f3e.zip",
        "size": 158020854,
        "digest": "sha256:03e35b58f05941274208294c4500edfcfee61c2d4771504562ebdc3bf600467d",
        "browser_download_url": "https://github.com/sharpemu/sharpemu-nightly/releases/download/osx-x64-app-34b3f3e/sharpemu-osx-x64-app-34b3f3e.zip"
      }
    ]
  },
  {
    "tag_name": "osx-x64-5af2e46",
    "draft": false,
    "prerelease": true,
    "published_at": "2026-12-06T02:35:32Z",
    "body": "Source: sharpemu/sharpemu-mac\nCommit: 5af2e468943b98d38019c552a5be6e6d9945d82a\nCommitted: 2026-12-06T02:12:42Z\nExpires: 2027-03-06T02:21:08Z\nVersion: 0.0.8-release.2\nRun: https://github.com/sharpemu/sharpemu-mac/actions/runs/47597772020",
    "assets": [
      {
        "name": "sharpemu-osx-x64-5af2e46.tar.gz",
        "size": 87488192,
        "digest": "sha256:4d78a83f3fcc2d8c67a4e5851d0931b3bfcfd5a6598fff8027c475e21fc02c4f",
        "browser_download_url": "https://github.com/sharpemu/sharpemu-nightly/releases/download/osx-x64-5af2e46/sharpemu-osx-x64-5af2e46.tar.gz"
      }
    ]
  },
  {
    "tag_name": "osx-x64-34b3f3e",
    "draft": false,
    "prerelease": true,
    "published_at": "2026-12-06T01:40:13Z",
    "body": "Source: sharpemu/sharpemu-mac\nCommit: 34b3f3e6c5a2d9266b8e3b954e53394d015686c2\nCommitted: 2026-12-06T00:59:38Z\nExpires: 2027-03-06T01:31:41Z\nVersion: 0.0.8-release.2\nRun: https://github.com/sharpemu/sharpemu-mac/actions/runs/47593532550",
    "assets": [
      {
        "name": "sharpemu-osx-x64-34b3f3e.tar.gz",
        "size": 87488078,
        "digest": "sha256:ce21897c7ec702d4a1a7a2ff00c17f46f0756b2a2b596acbb0dc2d24f0b18149",
        "browser_download_url": "https://github.com/sharpemu/sharpemu-nightly/releases/download/osx-x64-34b3f3e/sharpemu-osx-x64-34b3f3e.tar.gz"
      }
    ]
  },
  {
    "tag_name": "win-x64-ae26198",
    "draft": false,
    "prerelease": true,
    "published_at": "2026-12-14T18:24:56Z",
    "body": "Source: sharpemu/sharpemu\nCommit: ae261989d3d8a1ac4439623dc5f2bf2087ad3b63\nCommitted: 2026-12-14T18:18:03Z\nExpires: 2027-03-14T18:18:08Z\nVersion: 0.0.9-violet\nRun: https://github.com/sharpemu/sharpemu/actions/runs/49358462568",
    "assets": [
      {
        "name": "sharpemu-win-x64-ae26198.zip",
        "size": 87352066,
        "digest": "sha256:edc42b9086d552886db0e5dd553aeeb53079d0cb48bf2b3d8b53251857167971",
        "browser_download_url": "https://github.com/sharpemu/sharpemu-nightly/releases/download/win-x64-ae26198/sharpemu-win-x64-ae26198.zip"
      }
    ]
  },
  {
    "tag_name": "win-x64-bea02b7",
    "draft": false,
    "prerelease": true,
    "published_at": "2026-12-13T01:22:21Z",
    "body": "Source: sharpemu/sharpemu\nCommit: bea02b75d04cc9e75f39c67d6ee0f503fe8117bf\nCommitted: 2026-12-13T01:15:49Z\nExpires: 2027-03-13T01:15:53Z\nVersion: 0.0.9-violet\nRun: https://github.com/sharpemu/sharpemu/actions/runs/49050141013",
    "assets": [
      {
        "name": "sharpemu-win-x64-bea02b7.zip",
        "size": 87155446,
        "digest": "sha256:5328b98841a5f383b35491ea6dfc9126be203d513cca037f75fcd496963e2aeb",
        "browser_download_url": "https://github.com/sharpemu/sharpemu-nightly/releases/download/win-x64-bea02b7/sharpemu-win-x64-bea02b7.zip"
      }
    ]
  },
  {
    "tag_name": "win-x64-9c28192",
    "draft": false,
    "prerelease": true,
    "published_at": "2026-12-13T17:20:53Z",
    "body": "Source: sharpemu/sharpemu\nCommit: 9c2819292fec3bc154f0c5e1191efc709936b2ca\nCommitted: 2026-12-13T17:13:35Z\nExpires: 2027-03-13T17:13:39Z\nVersion: 0.0.9-violet\nRun: https://github.com/sharpemu/sharpemu/actions/runs/49139050738",
    "assets": [
      {
        "name": "sharpemu-win-x64-9c28192.zip",
        "size": 87352981,
        "digest": "sha256:8a461d535cd40a5639d10b0d9d14c6b727b9e2739edefc0156c5958c44039aae",
        "browser_download_url": "https://github.com/sharpemu/sharpemu-nightly/releases/download/win-x64-9c28192/sharpemu-win-x64-9c28192.zip"
      }
    ]
  }
]
""";
}
