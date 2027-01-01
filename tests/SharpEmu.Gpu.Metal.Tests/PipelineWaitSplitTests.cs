// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

public sealed class PipelineWaitSplitTests
{
    private static long Ticks(double milliseconds) => (long)(milliseconds * Stopwatch.Frequency / 1000);

    [Fact]
    public void WaitsAreSplitByCauseAndTheLongestNamesItsPrograms()
    {
        var split = new PipelineWaitSplit();
        split.Add("compute", Ticks(1500), askedBefore: 0, 0xA1, 0);
        split.Add("depth-only", Ticks(20), askedBefore: Ticks(5), 0xB1, 0);
        split.Add("depth-only", Ticks(30), askedBefore: Ticks(0.5), 0xB2, 0xC2);

        Assert.Equal("compute:1/1500.0ms/0 depth-only:2/50.0ms/1 longest:compute/1500.0ms/0x00000000000000A1", split.Take());
    }

    [Fact]
    public void ATakeBeginsTheSplitAnew()
    {
        var split = new PipelineWaitSplit();
        split.Add("compute", Ticks(1500), askedBefore: 0, 0xA1, 0);
        _ = split.Take();
        Assert.Equal(string.Empty, split.Take());

        split.Add("depth-only", Ticks(2), askedBefore: 0, 0xB2, 0xC2);
        Assert.Equal("depth-only:1/2.0ms/0 longest:depth-only/2.0ms/0x00000000000000B2+0x00000000000000C2", split.Take());
    }
}
