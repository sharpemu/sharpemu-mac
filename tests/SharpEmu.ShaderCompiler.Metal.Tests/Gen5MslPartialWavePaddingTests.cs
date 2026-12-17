// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Which wave64 groups of fewer than 64 threads run as one padded 64-lane wave (Gen5MslTranslator.PadsPartialWave):
/// those whose program could tell two wave32s from one wave, and those whose EXEC writes can turn on a lane the launch
/// left off. An EXEC write that only narrows the launch mask keeps the 32-wide simdgroup layout and its elisions.
/// </summary>
public sealed class Gen5MslPartialWavePaddingTests(ITestOutputHelper output)
{
    private const uint RestoreExec = 0x88FE047E;    // s_or_b64 exec, exec, s[4:5]       the saved EXEC comes back
    private const uint AllLanes = 0xBEFE04C1;       // s_mov_b64 exec, -1                 a constant mask
    private const uint LoadedMask = 0xBEFE0400;     // s_mov_b64 exec, s[0:1]             a mask from user data
    private const uint WholeQuads = 0xBEFE0A7E;     // s_wqm_b64 exec, exec               quads of the launch lanes

    // v7 = v0 + v1*X + v2*X*Y: the thread's linear id in the group.
    private static uint[] LinearId(uint x, uint y) =>
    [
        0x160E02FF, x,          // v_mul_u32_u24 v7, X, v1
        0x4A0E0F00,             // v_add_nc_u32 v7, v0, v7
        0x161004FF, x * y,      // v_mul_u32_u24 v8, X*Y, v2
        0x4A0E0F08,             // v_add_nc_u32 v7, v8, v7
        0x340C0E82,             // v_lshlrev_b32 v6, 2, v7
    ];

    // An if/else over v0 > 3 as the guest compiler emits it, then `end` at the join, then a store of v3.
    private static Gen5ComputeFixture Branchy(uint end, uint x, uint y) => new(
        "partial-wave-branchy",
        [
            .. LinearId(x, y),
            0xD4C40002, 0x00010700, // v_cmp_gt_u32 s[2:3], v0, 3
            0xBE842402,             // s_and_saveexec_b64 s[4:5], s[2:3]
            0x8984047E,             // s_xor_b64 s[4:5], exec, s[4:5]       lanes that skip the then-arm
            0xBF880001,             // s_cbranch_execz +1
            0x7E060281,             // v_mov_b32 v3, 1
            0xBE842504,             // s_or_saveexec_b64 s[4:5], s[4:5]     else
            0x89FE047E,             // s_xor_b64 exec, exec, s[4:5]
            0xBF880001,             // s_cbranch_execz +1
            0x7E060282,             // v_mov_b32 v3, 2
            end,
            0xE0701000, 0x80020306, // buffer_store_dword v3, v6, s[8:11], 0 offen
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: 256);

    // EXEC set to every lane, then each lane stores its packed id (x | y << 8 | z << 16 | 1 << 24) at its linear id.
    // Nothing reads another lane: only the widening write calls for the padded wave.
    private static Gen5ComputeFixture Widened(uint x, uint y) => new(
        "partial-wave-widened",
        [
            AllLanes,
            .. LinearId(x, y),
            0x34120288,             // v_lshlrev_b32 v9, 8, v1
            0x34140490,             // v_lshlrev_b32 v10, 16, v2
            0x38121300,             // v_or_b32 v9, v0, v9
            0x3812130A,             // v_or_b32 v9, v10, v9
            0x381212FF, 0x01000000, // v_or_b32 v9, 1 << 24, v9
            0xE0701000, 0x80020906, // buffer_store_dword v9, v6, s[8:11], 0 offen
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: 256);

    private static Gen5MslShader Compile(Gen5ComputeFixture fixture, uint x, uint y, Gen5MslCodegenOptions? options = null)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, waveLaneCount: 64, localSizeX: x, localSizeY: y);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader;
    }

    private static uint Threadgroup(Gen5MslShader shader) =>
        shader.ThreadgroupSizeX * shader.ThreadgroupSizeY * shader.ThreadgroupSizeZ;

    [Fact]
    public void ABranchyGroupWhoseExecOnlyNarrowsKeepsItsSimdgroupsAndElisions()
    {
        var shader = Compile(Branchy(RestoreExec, 8, 4), 8, 4, new Gen5MslCodegenOptions());
        Assert.Equal((8u, 4u, 1u), (shader.ThreadgroupSizeX, shader.ThreadgroupSizeY, shader.ThreadgroupSizeZ));
        Assert.DoesNotContain("sharpemu_launch_lo", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("max_total_threads_per_threadgroup(64)", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("threadgroup_barrier", shader.Source, StringComparison.Ordinal);

        // The guard and unobserved-write elisions apply: without them the program compiles to something else.
        var unelided = Compile(Branchy(RestoreExec, 8, 4), 8, 4, new Gen5MslCodegenOptions(ExecGuardElision: false));
        Assert.NotEqual(unelided.Source, shader.Source);
    }

    [Theory]
    [InlineData(AllLanes)]
    [InlineData(LoadedMask)]
    [InlineData(WholeQuads)]
    public void ABranchyGroupWhoseExecCanWidenRunsAsAPaddedWave(uint end)
    {
        var shader = Compile(Branchy(end, 8, 4), 8, 4);
        Assert.Equal(64u, Threadgroup(shader));
        Assert.Equal(1u, shader.ThreadgroupSizeY);
        Assert.Contains("= sharpemu_launch_lo;", shader.Source, StringComparison.Ordinal);
        Assert.Contains("max_total_threads_per_threadgroup(64)", shader.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(48u, 1u)]
    [InlineData(8u, 6u)]
    public void AWideningWriteWithoutCrossLaneOpsPadsTheGroup(uint x, uint y)
    {
        var shader = Compile(Widened(x, y), x, y);
        Assert.Equal(64u, Threadgroup(shader));
        Assert.Contains("= sharpemu_launch_lo;", shader.Source, StringComparison.Ordinal);
    }

    // Upstream behaviour (Gen5SpirvTranslator.cs:1518-1584, EmulatedWave64Lowering.StartWithRunningLanes): a padded lane
    // is a lane of the wave with no thread. It starts with EXEC clear and its local id decoded from its row index (z past
    // the group); once EXEC turns it on it runs and its memory writes land like any lane's: nothing keeps a record of
    // which lanes have a thread, so its store is not suppressed. Slots 48..63 hold those lanes' ids.
    [Theory]
    [InlineData(48u, 1u)]
    [InlineData(8u, 6u)]
    public void PaddedLanesTurnedOnByAWideningWriteRunAndStoreTheirDecodedIds(uint x, uint y)
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var shader = Compile(Widened(x, y), x, y);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), $"{compileError}\n{shader.Source}");
        var backing = new byte[256];
        Array.Fill(backing, (byte)0xAA);
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(
                library,
                shader.EntryPoint,
                backing,
                new byte[Resources.PushData.ByteSize],
                shader.ArgumentLayout ?? throw new InvalidOperationException("no argument layout"),
                Threadgroup(shader),
                out var result,
                out var runError),
            runError);

        for (var p = 0u; p < 64; p++)
        {
            var expected = (p % x) | (((p / x) % y) << 8) | ((p / (x * y)) << 16) | (1u << 24);
            Assert.Equal(expected, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan((int)p * 4)));
        }
    }

    private bool SkipWithoutMetalDevice(string activity)
    {
        if (MetalNative.IsAvailable) return false;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            $"The required gate cannot run {activity} without a Metal device.");
        output.WriteLine($"No Metal device on this host; {activity} skipped.");
        return true;
    }
}
