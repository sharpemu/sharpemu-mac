// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;

namespace SharpEmu.Application;

/// <summary>
/// Every GitHub URL the GUI uses, derived from one build-time repository
/// identity.
/// </summary>
/// <remarks>
/// The slug comes from the <c>SharpEmuRepositorySlug</c> MSBuild property,
/// baked in as <c>[AssemblyMetadata("SharpEmu.RepositorySlug")]</c>. It is not
/// a compile-time constant on purpose: a fork must never point its "check for
/// updates", "latest commit" or "view source" links at upstream. Doing so
/// would offer upstream release archives as an in-place update for a build
/// that is not upstream, replacing this fork's binaries with ones that lack
/// its changes.
/// </remarks>
public static class ProjectLinks
{
    private const string MetadataKey = "SharpEmu.RepositorySlug";

    /// <summary>
    /// Used only if the metadata attribute is missing, which means the build
    /// did not go through Directory.Build.props. Defaulting to the fork rather
    /// than upstream keeps the failure mode safe.
    /// </summary>
    private const string FallbackRepositorySlug = "sharpemu/sharpemu-mac";

    /// <summary>Where CI publishes main-branch builds (shared with upstream's streams, told apart by the
    /// <c>Source:</c> line and the stream prefix).</summary>
    public const string NightlyRepositorySlug = "sharpemu/sharpemu-nightly";

    /// <summary>This build's repository: releases, commit and compare links all use it.</summary>
    public static readonly string RepositorySlug = ResolveRepositorySlug();

    public static string RepositoryUrl => $"https://github.com/{RepositorySlug}";

    public static string ReleasesUrl => $"{RepositoryUrl}/releases/latest";

    /// <summary>The page of one release of this repository, by tag.</summary>
    public static string ReleaseTagUrl(string tag) => $"{RepositoryUrl}/releases/tag/{Uri.EscapeDataString(tag)}";

    /// <summary>The page of one nightly build in the nightly repository, by tag.</summary>
    public static string NightlyReleaseTagUrl(string tag) =>
        $"https://github.com/{NightlyRepositorySlug}/releases/tag/{Uri.EscapeDataString(tag)}";

    public static string LatestCommitApiUrl =>
        $"https://api.github.com/repos/{RepositorySlug}/commits/main";

    public static string ReleasesApiUrl =>
        $"https://api.github.com/repos/{RepositorySlug}/releases?per_page=30";

    /// <summary>
    /// Main-branch builds; the fork's CI publishes its macOS streams to the same nightly repository
    /// as upstream (.github/workflows/workflow.yml, NIGHTLY_REPO).
    /// </summary>
    public static string NightlyReleasesApiUrl(int page, int pageSize) =>
        $"https://api.github.com/repos/{NightlyRepositorySlug}/releases?per_page={pageSize}&page={page}";

    public static string CommitApiUrl(string sha) =>
        $"https://api.github.com/repos/{RepositorySlug}/commits/{sha}";

    public static string CompareApiUrl(string baseSha, string headSha) =>
        $"https://api.github.com/repos/{RepositorySlug}/compare/{baseSha}...{headSha}";

    public static string CommitUrl(string sha) => $"{RepositoryUrl}/commit/{sha}";

    public static string DocumentUrl(string path) =>
        $"{RepositoryUrl}/blob/main/{path.TrimStart('/')}";

    private static string ResolveRepositorySlug()
    {
        foreach (var attribute in typeof(ProjectLinks).Assembly
            .GetCustomAttributes<AssemblyMetadataAttribute>())
        {
            if (attribute.Key == MetadataKey && !string.IsNullOrWhiteSpace(attribute.Value))
            {
                return attribute.Value.Trim();
            }
        }

        return FallbackRepositorySlug;
    }
}
