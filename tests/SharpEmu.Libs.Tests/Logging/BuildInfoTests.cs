// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Logging;
using Xunit;

namespace SharpEmu.Libs.Tests.Logging;

/// <summary>
/// A build is official when CI built it in Release from the repository it belongs to, for a push to main, a
/// version tag (what a release is built from) or a manual run. Anything else is labelled UNOFFICIAL.
/// </summary>
public sealed class BuildInfoTests
{
    private const string Repository = "sharpemu/sharpemu-mac";

    [Theory]
    [InlineData("push", "refs/tags/v0.0.8-release.2")]
    [InlineData("push", "refs/heads/main")]
    [InlineData("workflow_dispatch", "refs/heads/some-branch")]
    public void AReleaseBuildOfThisRepositoryIsOfficial(string eventName, string gitRef) =>
        Assert.True(BuildInfo.IsOfficial("Release", Repository, Repository, eventName, gitRef, "123f855"));

    [Theory]
    [InlineData("Release", "sharpemu/sharpemu", "push", "refs/tags/v0.0.8-release.2", "123f855")]
    [InlineData("Release", "someone/sharpemu-mac", "push", "refs/heads/main", "123f855")]
    [InlineData("Release", Repository, "pull_request", "refs/pull/58/merge", "123f855")]
    [InlineData("Release", Repository, "push", "refs/heads/sync/upstream-e0a109650", "123f855")]
    [InlineData("Release", Repository, "push", "refs/tags/win64-main-e1cf5b1", "123f855")]
    [InlineData("Debug", Repository, "push", "refs/tags/v0.0.8-release.2", "123f855")]
    [InlineData("Release", Repository, "push", "refs/tags/v0.0.8-release.2", null)]
    [InlineData("Release", null, null, null, null)]
    public void AnyOtherBuildIsUnofficial(string? configuration, string? repository, string? eventName, string? gitRef,
        string? commitSha) =>
        Assert.False(BuildInfo.IsOfficial(configuration, repository, Repository, eventName, gitRef, commitSha));

    // The banner links to the repository the binary was built for, which the build bakes into every assembly.
    [Fact]
    public void TheBannerLinksToThisRepository()
    {
        var slug = typeof(BuildInfo).Assembly.GetCustomAttributes(typeof(System.Reflection.AssemblyMetadataAttribute), false)
            .Cast<System.Reflection.AssemblyMetadataAttribute>()
            .Single(attribute => attribute.Key == "SharpEmu.RepositorySlug").Value;
        Assert.Contains($"https://github.com/{slug}", BuildInfo.Banner);
    }
}
