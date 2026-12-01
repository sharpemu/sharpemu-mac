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

    // Metal parses the value with strtol(value, NULL, 0): sizes it uses as written give no warning.
    [Theory]
    [InlineData("1073741824")]
    [InlineData("52428800")]
    [InlineData("0x20000000")]
    [InlineData(" 1048576")]
    [InlineData("+1048576")]
    public void ASizeMetalUsesAsWrittenGivesNoWarning(string value)
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        Assert.Null(MetalNative.ShaderCacheSizeWarning("MTL_SHADER_CACHE_SIZE", value));
    }

    [Theory]
    [InlineData("0", "turns macOS's Metal shader cache off")]
    [InlineData("4294967296", "turns macOS's Metal shader cache off")]
    [InlineData("0x100000000", "turns macOS's Metal shader cache off")]
    [InlineData("", "turns macOS's Metal shader cache off")]
    [InlineData("one gigabyte", "turns macOS's Metal shader cache off")]
    [InlineData("3221225472", "Metal uses 1073741824 bytes instead")]
    [InlineData("4296015872", "Metal uses 1048576 bytes instead")]
    // A unit is not read: 512 bytes.
    [InlineData("512M", "Metal uses 512 bytes instead")]
    // Leading zero: octal.
    [InlineData("010", "Metal uses 8 bytes instead")]
    [InlineData(" 010", "Metal uses 8 bytes instead")]
    [InlineData("+010", "Metal uses 8 bytes instead")]
    // Past the range of a long, strtol gives the largest long: low 32 bits above 1 GiB, so the cache stays on.
    [InlineData("9223372036854775808", "Metal uses 1073741824 bytes instead")]
    [InlineData("-1", "Metal uses 1073741824 bytes instead")]
    public void ASizeMetalChangesIsNamedInTheWarning(string value, string expected)
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var warning = MetalNative.ShaderCacheSizeWarning("FS_CACHE_SIZE", value);
        Assert.NotNull(warning);
        Assert.Contains(expected, warning);
        Assert.Contains($"FS_CACHE_SIZE={value}", warning);
    }

    private static string? Read() => Marshal.PtrToStringUTF8(getenv("MTL_SHADER_CACHE_SIZE"));

    [LibraryImport("/usr/lib/libSystem.dylib", StringMarshalling = StringMarshalling.Utf8)]
    private static partial nint getenv(string name);
}
