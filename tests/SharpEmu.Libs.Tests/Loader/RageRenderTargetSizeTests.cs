// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Core.Loader;
using Xunit;

namespace SharpEmu.Libs.Tests.Loader;

public sealed class RageRenderTargetSizeTests
{
    private const ulong CodeBase = 0x800000000UL;

    // The renderer configuration builder's two getter calls.
    private static readonly byte[] Builder =
    [
        0x48, 0x8B, 0x87, 0xE8, 0x01, 0x00, 0x00, 0x48, 0x89, 0x86, 0x70, 0x01, 0x00, 0x00,
        0xE8, 0xE8, 0x8E, 0x95, 0xFF, 0x4C, 0x89, 0xF7, 0x89, 0x83, 0x34, 0x01, 0x00, 0x00,
        0xE8, 0x3A, 0x8F, 0x95, 0xFF, 0x89, 0x83, 0x38, 0x01, 0x00, 0x00,
    ];

    private static EngineResolution.Segment Code(byte[] bytes) => new(CodeBase, bytes, Executable: true);

    [Fact]
    public void TheBuilderTakesTheDisplaySizeInsteadOfTheSettingsGetters()
    {
        var code = new byte[] { 0xCC, 0xCC }.Concat(Builder).ToArray();
        Assert.Equal(CodeBase + 2, RageRenderTargetSize.Find([Code(code)]));

        var patched = RageRenderTargetSize.BuildReplacement(Builder, 1920, 1080);

        Assert.Equal(Builder[..14], patched[..14]);
        Assert.Equal(0xB8, patched[14]);
        Assert.Equal(1920u, BinaryPrimitives.ReadUInt32LittleEndian(patched.AsSpan(15)));
        Assert.Equal(Builder[19..28], patched[19..28]);
        Assert.Equal(0xB8, patched[28]);
        Assert.Equal(1080u, BinaryPrimitives.ReadUInt32LittleEndian(patched.AsSpan(29)));
        Assert.Equal(Builder[33..], patched[33..]);
    }

    [Fact]
    public void AnotherFieldOrASecondSiteLeavesTheCodeAlone()
    {
        var changed = (byte[])Builder.Clone();
        changed[24] = 0x30; // stores to another config field
        Assert.Null(RageRenderTargetSize.Find([Code(changed)]));
        Assert.Null(RageRenderTargetSize.Find([Code(Builder.Concat(Builder).ToArray())]));
    }
}
