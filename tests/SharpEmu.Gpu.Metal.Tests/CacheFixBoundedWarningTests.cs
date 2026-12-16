// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The warnings for direct T#s that describe no texture are one per distinct shader, slot and words, up to a total cap:
// garbage descriptors that vary per frame must not grow the set for the whole session.
public sealed class CacheFixBoundedWarningTests
{
    [Fact]
    public void DistinctWarningsStopAtTheCapAndRepeatsNeverWarn()
    {
        var seen = new ConcurrentDictionary<(ulong Hash, int Image, string Words), byte>();
        var taken = 0;
        for (var index = 0; index < 10; index++)
        {
            taken += MetalRenderHost.TakeBoundedWarning(seen, (1ul, index, "words"), cap: 4) ? 1 : 0;
        }

        Assert.Equal(4, taken);
        Assert.Equal(4, seen.Count);
        Assert.False(MetalRenderHost.TakeBoundedWarning(seen, (1ul, 0, "words"), cap: 4));
        Assert.True(MetalRenderHost.SkippedTextureWarningCap is > 0 and <= 65536);
    }
}
