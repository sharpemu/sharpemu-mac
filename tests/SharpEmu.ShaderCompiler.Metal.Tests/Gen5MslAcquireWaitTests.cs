// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Ir;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// S_WAITCNT VMCNT(0) after a GLC load or a returning atomic whose value hands data over between thread groups is an
/// acquire (Gen5ReadOrderAnalysis): the MSL fences at those waits and at no other, the Metal twin of upstream's
/// Gen5SpirvMemoryOrderTests and LookBackDeviceTests.
/// </summary>
public sealed partial class Gen5MslAcquireWaitTests
{
    private const int Groups = 64;
    private const int Results = 16 + (4 * Groups);

    // A look-back over packed words: a returning GLC atomic gives the group a ticket, the group stores its word (100 +
    // ticket, flag 1 in bits 30-31) GLC, adds up the words before it, polling each GLC until its flag is set (at most
    // 65536 polls, then 0xDEAD0000), stores its inclusive word (flag 2) and its result.
    private static readonly Gen5ComputeFixture LookBack = new("acquire-look-back",
    [
        0xBEFE0381, 0x7E020280, 0x7E040281, 0xE0C85000, 0x80020201, 0xBF8C3F70, 0x7E280502, 0x8015FF14,
        0x00000064, 0x8F168214, 0x80169016, 0x8817F415, 0x7E060216, 0x7E080217, 0xE0705000, 0x80020403,
        0xBE980380, 0xBF068014, 0xBF850016, 0x80998416, 0xBE9A03FF, 0x00010000, 0x7E0A0219, 0xE0305000,
        0x80020605, 0xBF8C3F70, 0x7E360506, 0x901C9E1B, 0x809A811A, 0xBF06801A, 0xBF850012, 0xBF06801C,
        0xBF85FFF5, 0x871DFF1B, 0x3FFFFFFF, 0x80181D18, 0xBF06821C, 0xBF850003, 0x80998419, 0xBF0A9019,
        0xBF84FFED, 0x801E1518, 0x881FFF1E, 0x80000000, 0x7E0E021F, 0xE0705000, 0x80020703, 0x7E10021E,
        0xBF820002, 0x7E1002FF, 0xDEAD0000, 0x8F208214, 0x7E120220, 0xE0701110, 0x80020809, 0xBF810000,
    ],
        8, Results + (4 * Groups));

    // buffer_load_dword v8, v0, s[8:11], 0 offen glc; s_waitcnt vmcnt(0); buffer_store_dword v8, v0, s[8:11], 0 offen offset:64
    private static readonly Gen5ComputeFixture Copy = new("glc-copy",
        [0xE0305000, 0x80020800, 0xBF8C3F70, 0xE0701040, 0x80020800, 0xBF810000], 8, 128);

    [GeneratedRegex(@"atomic_thread_fence\(mem_flags::mem_device \| mem_flags::mem_texture,")]
    private static partial Regex Fences();

    [Fact]
    public void OnlyTheWaitsThatHandDataOverFence()
    {
        var waits = Gen5ReadOrderAnalysis.AcquireWaits(Gen5ComputeFixtures.DecodeOrThrow(LookBack).Instructions);
        Assert.NotEmpty(waits);
        Assert.Equal(waits.Count, Fences().Count(Gen5ComputeFixtures.CompileRequestOrThrow(LookBack).Source));
        Assert.Equal(0, Fences().Count(Gen5ComputeFixtures.CompileRequestOrThrow(Copy).Source));
    }

    [Fact]
    public void EachGroupSeesThePreviousGroupsWords()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return;
        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(LookBack);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error + shader.Source);
        for (var round = 0; round < 32; round++)
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[Results + (4 * Groups)],
                new byte[PushData.ByteSize], shader.ArgumentLayout!, 32, out var result, out _, out error, threadgroupCount: Groups), error);
            for (var group = 0; group < Groups; group++)
            {
                var expected = (uint)((100 * (group + 1)) + (group * (group + 1) / 2));
                Assert.Equal((round, group, expected), (round, group, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(Results + (4 * group)))));
            }
        }
    }
}
