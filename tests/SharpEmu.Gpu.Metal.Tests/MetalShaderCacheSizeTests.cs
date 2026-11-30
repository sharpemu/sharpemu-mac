// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// Metal changes each MTL_SHADER_CACHE_SIZE above 1 GiB to 1 GiB, and 1 GiB is its default.
// SharpEmu reads the variable only to warn about it.
public sealed partial class MetalShaderCacheSizeTests
{
    [Fact]
    public void LoadingTheFrameworksDoesNotChangeTheShaderCacheSize()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var before = Read();
        MetalNative.EnsureFrameworksLoaded();

        Assert.Equal(before, Read());
    }

    // Metal keeps the low 32 bits of the value and changes a result above 1 GiB to 1 GiB.
    [Theory]
    [InlineData(1048576UL, 1048576L)]
    [InlineData(1073741824UL, 1073741824L)]
    [InlineData(1073741825UL, 1073741824L)]
    [InlineData(3221225472UL, 1073741824L)]
    [InlineData(4294967295UL, 1073741824L)]
    [InlineData(4294967296UL, 0L)]
    [InlineData(4296015872UL, 1048576L)]
    [InlineData(8589934592UL, 0L)]
    [InlineData(0UL, 0L)]
    public void MetalUsesTheLowThirtyTwoBitsCappedAtOneGibibyte(ulong requested, long effective) =>
        Assert.Equal(effective, MetalNative.EffectiveShaderCacheBytes(requested));

    private static string? Read() => Marshal.PtrToStringUTF8(getenv("MTL_SHADER_CACHE_SIZE"));

    [LibraryImport("/usr/lib/libSystem.dylib", StringMarshalling = StringMarshalling.Utf8)]
    private static partial nint getenv(string name);
}
