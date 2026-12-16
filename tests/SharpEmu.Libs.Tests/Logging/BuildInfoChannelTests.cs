// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Logging;
using Xunit;

namespace SharpEmu.Libs.Tests.Logging;

public sealed class BuildInfoChannelTests
{
    // Upstream's rows are written for its canonical repository; the fork passes it explicitly because
    // BuildInfo takes the canonical repository from build metadata (sharpemu/sharpemu-mac in this fork).
    private const string CanonicalRepository = "sharpemu/sharpemu";

    [Theory]
    [InlineData("Release", "sharpemu/sharpemu", "push", "refs/tags/v0.0.9-violet", "d191aad", BuildChannel.Release)]
    [InlineData("Release", "SharpEmu/SharpEmu", "push", "refs/heads/main", "d191aad", BuildChannel.Nightly)]
    [InlineData("Release", "someone/sharpemu", "push", "refs/heads/main", "d191aad", BuildChannel.Unofficial)]
    [InlineData("Release", "sharpemu/sharpemu", "pull_request", "refs/pull/1/merge", "d191aad", BuildChannel.Unofficial)]
    [InlineData("Release", "sharpemu/sharpemu", "push", "refs/heads/feature", "d191aad", BuildChannel.Unofficial)]
    [InlineData("Release", "sharpemu/sharpemu", "workflow_dispatch", "refs/heads/main", "d191aad", BuildChannel.Unofficial)]
    [InlineData("Debug", "sharpemu/sharpemu", "push", "refs/heads/main", "d191aad", BuildChannel.Unofficial)]
    [InlineData("Release", "sharpemu/sharpemu", "push", "refs/heads/main", null, BuildChannel.Unofficial)]
    [InlineData(null, null, null, null, null, BuildChannel.Unofficial)]
    public void ResolveChannel_AcceptsOnlyCanonicalTagAndMainPushes(
        string? configuration,
        string? repository,
        string? eventName,
        string? gitRef,
        string? sha,
        BuildChannel expected)
    {
        Assert.Equal(expected, BuildInfo.ResolveChannel(configuration, repository, CanonicalRepository, eventName, gitRef, sha));
    }

    [Theory]
    [InlineData("push", "refs/tags/v0.0.9-violet", true)]
    [InlineData("push", "refs/heads/main", true)]
    [InlineData("workflow_dispatch", "refs/heads/feature", true)]
    [InlineData("push", "refs/heads/feature", false)]
    [InlineData("pull_request", "refs/pull/1/merge", false)]
    public void IsOfficial_TreatsReleaseTagPushesAsOfficial(string eventName, string gitRef, bool expected)
    {
        Assert.Equal(expected, BuildInfo.IsOfficial("Release", "sharpemu/sharpemu", CanonicalRepository, eventName, gitRef, "d191aad"));
    }

    // The fork's CI (.github/workflows/workflow.yml) passes GITHUB_REPOSITORY=sharpemu/sharpemu-mac, GITHUB_EVENT_NAME and
    // GITHUB_REF into every assembly (Directory.Build.props); the canonical slug is SharpEmuRepositorySlug, the fork's.
    private const string ForkRepository = "sharpemu/sharpemu-mac";

    [Theory]
    [InlineData("sharpemu/sharpemu-mac", "push", "refs/tags/v0.0.8-release.2", "5af2e46", BuildChannel.Release)]   // release job
    [InlineData("sharpemu/sharpemu-mac", "push", "refs/heads/main", "5af2e46", BuildChannel.Nightly)]              // nightly publish
    [InlineData("sharpemu/sharpemu-mac", "pull_request", "refs/pull/80/merge", "5af2e46", BuildChannel.Unofficial)]
    [InlineData("sharpemu/sharpemu-mac", "workflow_dispatch", "refs/heads/main", "5af2e46", BuildChannel.Unofficial)]
    [InlineData("sharpemu/sharpemu", "push", "refs/heads/main", "ae26198", BuildChannel.Unofficial)]               // upstream's CI
    [InlineData("someone/sharpemu-mac", "push", "refs/tags/v0.0.8", "5af2e46", BuildChannel.Unofficial)]          // a fork of the fork
    [InlineData(null, null, null, "5af2e46", BuildChannel.Unofficial)]                                            // local build: sha from git only
    public void ResolveChannel_ForTheForksCi(string? repository, string? eventName, string? gitRef, string? sha, BuildChannel expected)
    {
        Assert.Equal(expected, BuildInfo.ResolveChannel("Release", repository, ForkRepository, eventName, gitRef, sha));
    }

    [Fact]
    public void ThisTestBuildIsUnofficialAndTheUpdaterStaysOff()
    {
        // A local or PR build has no GITHUB_* push metadata for main or a tag, so the dialog reports "unofficial".
        if (Environment.GetEnvironmentVariable("GITHUB_ACTIONS") == "true")
        {
            return;
        }

        Assert.Equal(BuildChannel.Unofficial, BuildInfo.Channel);
        Assert.False(SharpEmu.Application.Updater.IsSupported);
    }
}
