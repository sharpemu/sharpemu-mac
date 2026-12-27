// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

// Portable buffers (ported from upstream PR #1074's tests, on this build's layout): the
// run-time words of a V#, where they sit in the shader data, and what the specialization
// keeps once the program reads them.
public sealed class PortableBufferWordTests
{
    [Theory]
    [InlineData(0x3FFFu, 4012u)]
    [InlineData(0x2000u, 940u)]
    [InlineData(0x1000u, 556u)]
    public void PackingKeepsTheFullStrideAndDescriptorWord3(uint stride, uint swizzle)
    {
        uint[] descriptor = [0x1000, 0xC0000000 | (stride << 16), 1, (22u << 12) | swizzle | (1u << 23)];
        var packed = PortableBufferWord.Pack(descriptor);
        Assert.Equal(2, PortableBufferWord.DwordCount);
        Assert.Equal(stride, packed.PackedStride & PortableBufferWord.StrideMask);
        Assert.Equal(descriptor[3], packed.DescriptorWord3);
    }

    // SWIZZLE_ENABLE counts only for a nonzero stride, and INDEX_STRIDE only for a swizzled buffer.
    [Theory]
    [InlineData(false, 16u, 2u, false, 16u)]
    [InlineData(false, 16u, 2u, true, 16u | (1u << 20))]
    [InlineData(true, 16u, 2u, false, 16u | (1u << 14) | (2u << 16))]
    [InlineData(true, 16u, 0u, true, 16u | (1u << 14) | (1u << 20))]
    [InlineData(true, 0u, 3u, true, 1u << 20)]
    [InlineData(true, 0u, 3u, false, 0u)]
    public void ThePackedStrideHoldsWhatPlacesTheRecords(bool swizzle, uint stride, uint indexStride, bool addThreadId, uint packed)
    {
        uint[] descriptor = [0x1000, (swizzle ? 1u << 31 : 0) | (stride << 16), 1, (indexStride << 21) | (addThreadId ? 1u << 23 : 0)];
        Assert.Equal(packed, PortableBufferWord.Pack(descriptor).PackedStride);
        Assert.NotEqual(PortableBufferWord.RuntimeFlags, packed);
    }

    // With the flags read at run time nothing of the V#'s placement is left in the specialization.
    [Fact]
    public void ABufferWhoseFlagsAreReadAtRunTimeKeepsNoneOfThem()
    {
        var raw = new BufferResource { Read = true };
        var plain = PortableBufferWord.Normalize(new BufferSpecialization(48, 0, 0xFAC), raw, runtimeFlags: true);
        Assert.Equal(PortableBufferWord.RuntimeFlags, plain.PackedStride);
        Assert.Equal(plain, PortableBufferWord.Normalize(new BufferSpecialization(0x11C000 | 48, 0, 0xFAC), raw, runtimeFlags: true));
        // A recorded specialization is normalized again when it is applied.
        Assert.Equal(plain, PortableBufferWord.Normalize(plain, raw));
    }

    [Fact]
    public void AShortDescriptorPacksAsZero()
    {
        Assert.Equal((0u, 0u), PortableBufferWord.Pack([]));
        Assert.Equal((0u, 0u), PortableBufferWord.Pack([1, 2, 3]));
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(20u)]
    public void TwoDwordsPerBufferSitBeforeTheDispatchLimits(uint cursor)
    {
        var info = new ShaderResourceInfo { Buffers = Enumerable.Range(0, 5).Select(_ => new BufferResource { Read = true }).ToList() };
        var plain = BindingLayout.Allocate(info, [0u], false, false, true, cursor, usesDispatchThreadLimits: true, portableBuffers: false);
        var portable = BindingLayout.Allocate(info, [0u], false, false, true, cursor, usesDispatchThreadLimits: true, portableBuffers: true);
        Assert.Equal(0u, plain.BufferWordCount);
        Assert.Equal(10u, portable.BufferWordCount);
        Assert.Equal(plain.DispatchThreadLimitsDword, portable.FirstBufferWordDword());
        Assert.Equal(portable.FirstBufferWordDword() + 10, portable.DispatchThreadLimitsDword);
        Assert.Equal(plain.ShaderDataDwordCount + 10, portable.ShaderDataDwordCount);
        Assert.NotEqual(plain, portable);
    }

    [Fact]
    public void AReadOnlyFormattedBufferKeepsNeitherStrideNorFormat()
    {
        var specialization = new BufferSpecialization(0xC000 | 48, 22, 0xFAC);
        var normalized = PortableBufferWord.Normalize(specialization, new BufferResource { Read = true, Formatted = true });
        Assert.Equal(0xC000u, normalized.PackedStride);
        Assert.Equal(DescriptorConstants.InvalidFormat, normalized.DescriptorFormat);
        Assert.Equal(DescriptorConstants.IdentityDestinationSelect, normalized.DescriptorSwizzle);
    }

    [Fact]
    public void AWrittenFormattedBufferKeepsItsFormatForTheStoresConversion()
    {
        var specialization = new BufferSpecialization(0xC000 | 48, 22, 0xFAC);
        var normalized = PortableBufferWord.Normalize(specialization, new BufferResource { Written = true, Formatted = true });
        Assert.Equal(0xC000u, normalized.PackedStride);
        Assert.Equal(22u, normalized.DescriptorFormat);
        Assert.Equal(0xFACu, normalized.DescriptorSwizzle);
        Assert.Equal(normalized, PortableBufferWord.Normalize(specialization with { PackedStride = 0xC000 | 16 }, new BufferResource { Written = true, Formatted = true }));
    }
}
