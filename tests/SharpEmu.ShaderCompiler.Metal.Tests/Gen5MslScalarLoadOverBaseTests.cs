// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// s_load_dwordx2 s[4:5], s[4:5] takes both address dwords from the old pair: the first destination is written only
/// once the second dword's address is formed. The Metal twin of upstream's
/// GlobalMemoryShaderTests.ScalarLoadOverItsBase_ReadsBothDwordsFromTheOldAddress (d06586e7f, Rayman Legends
/// Retold's per-tile compute): the base is a run-time device address, so the load walks the page table.
/// </summary>
public sealed class Gen5MslScalarLoadOverBaseTests
{
    private const int BoundBytes = 2048;
    private const ulong GuestBase = 0x4000_0000;
    private const int GuestBytes = 1 << 14;
    private const uint LoadOffset = 0x30;

    [Fact]
    public void AScalarLoadOverItsBaseReadsBothDwordsFromTheOldAddress()
    {
        uint[] words =
        [
            0xE03003FC, 0x80020300,                 // buffer_load_dword v3, off, s[8:11], 0 offset:1020
            0xBF8C3F70,                             // s_waitcnt vmcnt(0)
            0x7E080503,                             // v_readfirstlane_b32 s4, v3
            0xBE850380,                             // s_mov_b32 s5, 0
            0xF4040102, 0xFA000000 | LoadOffset,    // s_load_dwordx2 s[4:5], s[4:5], 0x30
            0xBF8CC07F,                             // s_waitcnt lgkmcnt(0)
            0x7E180204,                             // v_mov_b32 v12, s4
            0x7E1A0205,                             // v_mov_b32 v13, s5
            0xE0740200, 0x80020C00,                 // buffer_store_dwordx2 v[12:13], off, s[8:11], 0 offset:512
            0xBF810000,                             // s_endpgm
        ];
        var userData = new uint[16];
        userData[8] = 0x200000;
        userData[10] = BoundBytes;
        userData[11] = 4 | (5 << 3) | (6 << 6) | (7 << 9) | (20u << 12);
        var request = Gen5ComputeFixtures.RequestOrThrow(
            Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("scalar-load-over-base", words, 8, BoundBytes)),
            ShaderStage.Compute, localSizeX: 1, runtimeInputs: new ResourceRuntimeInputs { UserData = userData });
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return;
        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");

        // The pair at base + 0x30 is (0x00000100, 0x33334444); a second address formed from the new s4 would be the
        // unmapped 0x134 instead of base + 0x34.
        var guest = new byte[GuestBytes];
        BinaryPrimitives.WriteUInt32LittleEndian(guest.AsSpan((int)LoadOffset), 0x00000100);
        BinaryPrimitives.WriteUInt32LittleEndian(guest.AsSpan((int)LoadOffset + 4), 0x33334444);
        var bound = new byte[BoundBytes];
        BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(1020), (uint)GuestBase);
        var (tables, _) = MetalNative.CreateGuestMapping(GuestBase, guest, 0x1000);
        Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out var library, out error), error);
        try
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bound,
                new byte[PushData.ByteSize], shader.ArgumentLayout!, 1, out var result, out _, out error, tables: tables), error);
            Assert.Equal(0x00000100u, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(512)));
            Assert.Equal(0x33334444u, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(516)));
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }
}
