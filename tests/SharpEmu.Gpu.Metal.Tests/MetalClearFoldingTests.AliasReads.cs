// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

public sealed unsafe partial class MetalClearFoldingTests
{
    /// <summary>The reach census reads up to 10 GB on the reporting thread, so the title can close under it.</summary>
    [Fact]
    public void ABackingThatIsClosingIsNotRead()
    {
        if (!RequireDevice()) return;
        using var backing = new Backing();
        using var memory = new MetalGuestMemory(Device.Value, backing, backing);
        var reads = 0;
        string Read(ulong start, ulong bytes)
        {
            reads++;
            return $"{start == memory.AliasBase} {bytes == memory.AliasBytes}";
        }

        Assert.False(memory.TryReadAlias(Read, out _));
        Assert.Equal(0, reads);

        backing.AliasAccess = true;
        Assert.True(memory.TryReadAlias(Read, out var text));
        Assert.Equal("True True", text);
        Assert.Equal(1, reads);
    }
}
