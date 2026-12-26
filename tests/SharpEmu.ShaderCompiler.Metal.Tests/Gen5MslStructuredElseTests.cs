// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>The else part of "if (a and b)": both conditions branch to it, the second one past the first's own
/// fall-through. Upstream's SPIR-V blocks once left it out when only the second condition failed.</summary>
public sealed class Gen5MslStructuredElseTests
{
    private const int InputOffset = 32;

    // s1 = 5 when bits 0 and 1 of the input are both set, else 9.
    private static readonly Gen5ComputeFixture BothBits = new("else-of-two-conditions",
    [
        0xE0300000u | InputOffset, 0x80020100, // buffer_load_dword v1, off, s[8:11], 0 offset:32
        0xBF8C3F70,                            // s_waitcnt vmcnt(0)
        0x7E280501,                            // v_readfirstlane_b32 s20, v1
        0xBF0C8014,                            // s_bitcmp0_b32 s20, 0
        0xBF850004,                            // s_cbranch_scc1 else
        0xBF0C8114,                            // s_bitcmp0_b32 s20, 1
        0xBF850002,                            // s_cbranch_scc1 else
        0xBE810385,                            // s_mov_b32 s1, 5
        0xBF820001,                            // s_branch end
        0xBE810389,                            // else: s_mov_b32 s1, 9
        0x7E040201,                            // end: v_mov_b32 v2, s1
        0xE0700000, 0x80020200,                // buffer_store_dword v2, off, s[8:11], 0
        0xBF810000,                            // s_endpgm
    ], 8, 64);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheElsePartRunsWhenOnlyTheSecondConditionFails(bool structured)
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(BothBits, localSizeX: 1,
            options: new Gen5MslCodegenOptions(StructuredControlFlow: structured));
        Assert.Equal(!structured, shader.Source.Contains("switch (pc)", StringComparison.Ordinal));
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return;

        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        try
        {
            uint[] expected = [9, 9, 9, 5];
            for (var input = 0u; input < expected.Length; input++)
            {
                var memory = new byte[64];
                BinaryPrimitives.WriteUInt32LittleEndian(memory.AsSpan(InputOffset), input);
                Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, memory, new byte[PushData.ByteSize],
                    shader.ArgumentLayout!, 1, out var result, out var runError), runError);
                Assert.Equal(expected[input], BinaryPrimitives.ReadUInt32LittleEndian(result));
            }
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }
}
