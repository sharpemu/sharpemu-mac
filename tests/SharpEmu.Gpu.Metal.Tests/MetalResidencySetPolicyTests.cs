// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

public sealed class MetalResidencySetPolicyTests
{
    // One rule for every title: no title id takes part in the choice.
    [Fact]
    public void TheResidencyModeIsTheSplitUnlessSwitchedAndNeverDependsOnTheTitle()
    {
        Assert.Equal(MetalGuestMemory.ResidencyMode.Split, MetalGuestMemory.ResolveResidencyMode(null));
        Assert.Equal(MetalGuestMemory.ResidencyMode.Split, MetalGuestMemory.ResolveResidencyMode(string.Empty));
        Assert.Equal(MetalGuestMemory.ResidencyMode.Split, MetalGuestMemory.ResolveResidencyMode("PPSA01342"));
        Assert.Equal(MetalGuestMemory.ResidencyMode.PerEncoder, MetalGuestMemory.ResolveResidencyMode("0"));
        Assert.Equal(MetalGuestMemory.ResidencyMode.WholeSet, MetalGuestMemory.ResolveResidencyMode("1"));
        Assert.True(MetalGuestMemory.ResolveWindowSetsPerCommandBuffer(null));
        Assert.True(MetalGuestMemory.ResolveWindowSetsPerCommandBuffer("1"));
        Assert.False(MetalGuestMemory.ResolveWindowSetsPerCommandBuffer("0"));
    }
}
