// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using Xunit;

namespace SharpEmu.Libs.Tests.Diagnostics;

/// <summary>Every live switch has its row in the table of docs/macos/configuration.md.</summary>
public sealed class LiveSwitchDocumentationTests
{
    [Fact]
    public void EveryLiveSwitchIsInTheTable()
    {
        var root = new DirectoryInfo(AppContext.BaseDirectory);
        while (root is not null && !File.Exists(Path.Combine(root.FullName, "SharpEmu.slnx")))
        {
            root = root.Parent;
        }

        Assert.NotNull(root);
        var lines = File.ReadAllLines(Path.Combine(root.FullName, "docs", "macos", "configuration.md"));
        // The table that starts behind the paragraph on how a live switch is committed, up to its first line that is no row.
        var rows = lines.SkipWhile(static line => !line.StartsWith("Live switches.", StringComparison.Ordinal))
            .SkipWhile(static line => !line.StartsWith('|')).TakeWhile(static line => line.StartsWith('|'))
            .Select(static line => line.Split('|')[1]).ToArray();
        Assert.NotEmpty(rows);

        Assert.Empty(LiveSwitches.All.Select(static live => live.Name)
            .Where(name => !name.StartsWith("delay.", StringComparison.Ordinal) &&
                !rows.Any(row => row.Contains($"`{name}`", StringComparison.Ordinal))));
    }
}
