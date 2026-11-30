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

    [Theory]
    [InlineData("4294967295", false)]
    [InlineData("3221225472", false)]
    [InlineData("4294967296", true)]
    [InlineData("8589934592", true)]
    [InlineData("not a size", false)]
    [InlineData(null, false)]
    public void SizesOfFourGibibytesOrMoreDisableTheShaderCache(string? value, bool disables) =>
        Assert.Equal(disables, MetalNative.DisablesShaderCache(value));

    private static string? Read() => Marshal.PtrToStringUTF8(getenv("MTL_SHADER_CACHE_SIZE"));

    [LibraryImport("/usr/lib/libSystem.dylib", StringMarshalling = StringMarshalling.Utf8)]
    private static partial nint getenv(string name);
}
