// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A wave64 group of several waves that a dispatch by thread count can end inside (Gen5MslTranslator's
/// BridgesPartialGroup): its launched waves run whole, with EXEC holding the launched lanes. Run as simdgroup waves, a
/// value read from lane 31 for the lanes 32 to 63 came from lane 63, so a prefix sum started over in every upper half.
/// </summary>
public sealed class Gen5MslPartialGroupWavesTests(ITestOutputHelper output)
{
    private const uint Threads = 256;

    // The step that carries the lower half of a wave into the upper one: v4 = thread + 1, and lanes 32 to 63 add what lane 31
    // holds. EXEC names those lanes whether they launched or not, as a scan over a whole wave does.
    private static readonly Gen5ComputeFixture CarryLane31 = new(
        "partial-group-wave-carry",
        [
            0x4A080081,             // v_add_nc_u32 v4, 1, v0
            0xBE80047E,             // s_mov_b64 s[0:1], exec
            0xD7600002, 0x00013F04, // v_readlane_b32 s2, v4, 31
            0x92FEA0A0,             // s_bfm_b64 exec, 32, 32
            0x4A080802,             // v_add_nc_u32 v4, s2, v4
            0xBEFE0400,             // s_mov_b64 exec, s[0:1]
            0x34020082,             // v_lshlrev_b32 v1, 2, v0
            0xE0701000, 0x80020401, // buffer_store_dword v4, v1, s[8:11], 0 offen
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: (int)Threads * 4);

    // Every launched lane stores the population count of its wave's entry EXEC at its thread's slot.
    private static readonly Gen5ComputeFixture CountExec = new(
        "partial-group-wave-exec",
        [
            0xBE80107E,             // s_bcnt1_i32_b64 s0, exec
            0x7E060200,             // v_mov_b32 v3, s0
            0x160E0290,             // v_mul_u32_u24 v7, 16, v1
            0x4A0E0F00,             // v_add_nc_u32 v7, v0, v7
            0x340C0E82,             // v_lshlrev_b32 v6, 2, v7
            0xE0701000, 0x80020306, // buffer_store_dword v3, v6, s[8:11], 0 offen
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: (int)Threads * 4);

    // Each lane stores its own id: nothing sees more than its own lane.
    private static readonly Gen5ComputeFixture OwnLane = new(
        "partial-group-wave-own-lane",
        [
            0x340C0082,             // v_lshlrev_b32 v6, 2, v0
            0xE0701000, 0x80020006, // buffer_store_dword v0, v6, s[8:11], 0 offen
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: (int)Threads * 4);

    private static Gen5MslShader Compile(Gen5ComputeFixture fixture, uint limit, uint localSizeX = Threads, uint localSizeY = 1,
        uint localDataShareDwords = 0, Gen5MslCodegenOptions? options = null)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(
            fixture, waveLaneCount: 64, localSizeX: localSizeX, localDataShareDwords: localDataShareDwords,
            localSizeY: localSizeY, threadCountX: limit);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader;
    }

    [Theory]
    [InlineData(256u)]
    [InlineData(255u)]
    [InlineData(200u)]
    [InlineData(161u)]
    [InlineData(129u)]
    [InlineData(128u)]
    [InlineData(100u)]
    [InlineData(66u)]
    [InlineData(64u)]
    [InlineData(40u)]
    [InlineData(33u)]
    [InlineData(32u)]
    [InlineData(1u)]
    public void Lane31ReachesTheUpperHalfOfEveryLaunchedWave(uint limit)
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = Run(Compile(CarryLane31, limit));
        for (var thread = 0u; thread < Threads; thread++)
        {
            // A wave whose lane 31 did not launch has no launched lane above it either.
            var carried = (thread & 32) != 0 ? (thread & ~63u) + 32 : 0u;
            AssertSlot(result, thread, thread < limit ? thread + 1 + carried : 0xAAAAAAAAu);
        }
    }

    [Theory]
    [InlineData(200u)]
    [InlineData(70u)]
    [InlineData(20u)]
    public void EachWaveStartsWithItsLaunchedLanes(uint limit)
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = Run(Compile(CountExec, limit));
        for (var thread = 0u; thread < Threads; thread++)
        {
            var first = thread & ~63u;
            AssertSlot(result, thread, thread < limit ? Math.Min(limit - first, 64u) : 0xAAAAAAAAu);
        }
    }

    // A group of rows: the lanes outside the dispatch are the end of every row, not the end of the group.
    [Fact]
    public void AGroupOfRowsLaunchesTheLanesInsideTheDispatchOfEachRow()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = Run(Compile(CountExec, limit: 10, localSizeX: 16, localSizeY: 16));
        for (var thread = 0u; thread < Threads; thread++)
        {
            AssertSlot(result, thread, thread % 16 < 10 ? 40u : 0xAAAAAAAAu);
        }
    }

    [Fact]
    public void OnlyAProgramThatNeedsItsWholeWavesIsBridged()
    {
        Assert.Contains("sharpemu_wave_pair", Compile(CarryLane31, 100).Source, StringComparison.Ordinal);
        Assert.Contains("= sharpemu_launch_lo;", Compile(CarryLane31, 100).Source, StringComparison.Ordinal);
        // The switch: simdgroup waves, as before.
        var apart = Gen5MslCodegenOptions.FromEnvironment with { BridgePartialComputeGroups = false };
        Assert.DoesNotContain("sharpemu_wave_pair", Compile(CarryLane31, 100, options: apart).Source,
            StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_wave_pair", Compile(OwnLane, 100).Source, StringComparison.Ordinal);
        // A dispatch of whole groups keeps the constant entry mask.
        Assert.DoesNotContain("sharpemu_launch_lo", Compile(CarryLane31, 256).Source, StringComparison.Ordinal);
    }

    private static byte[] Run(Gen5MslShader shader)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), $"{compileError}\n{shader.Source}");
        var backing = new byte[Threads * 4];
        Array.Fill(backing, (byte)0xAA);
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(
                library,
                shader.EntryPoint,
                backing,
                new byte[Resources.PushData.ByteSize],
                shader.ArgumentLayout ?? throw new InvalidOperationException("no argument layout"),
                shader.ThreadgroupSizeX * shader.ThreadgroupSizeY * shader.ThreadgroupSizeZ,
                out var result,
                out var runError),
            runError);
        return result;
    }

    private static void AssertSlot(byte[] result, uint thread, uint expected)
    {
        var value = BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan((int)thread * 4));
        Assert.True(expected == value, $"thread {thread}: want 0x{expected:X8}, got 0x{value:X8}");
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
