// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Twin of upstream Gen5ScalarLaneTransferTests.ALaneEnabledAfterLaunchKeepsARelativeReadDynamic. v4 = 1 runs with the
/// launch EXEC, then EXEC is set to lanes 48-63 alone and M0 = readfirstlane(v4) feeds a relative read of v[0 + M0]
/// that lanes 0-47 execute. A wave64 group of 48 threads launches lanes 48-63 off: they never ran v4 = 1, so M0 is
/// not 1 and the read must not be bounded to v1. In a full group the same lanes ran the write and M0 = 1.
/// </summary>
public sealed class Gen5MslLaunchWidenedExecTests(ITestOutputHelper output)
{
    private static readonly Gen5ComputeFixture Fixture = new(
        "launch-widened-exec-movrel",
        [
            0xD7650000, 0x000100C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
            0xD7660000, 0x000200C1, // v_mbcnt_hi_u32_b32 v0, -1, v0     lane 0..63
            0xD5430001, 0x021D0700, // v_mad_u32_u24 v1, v0, 3, 7
            0x7E080281,             // v_mov_b32 v4, 1                   runs with the launch EXEC
            0x7E0A0287,             // v_mov_b32 v5, 7
            0xBEFE0380,             // s_mov_b32 exec_lo, 0
            0xBEFF03FF, 0xFFFF0000, // s_mov_b32 exec_hi, 0xffff0000     lanes 48-63 alone
            0x7EF80504,             // v_readfirstlane_b32 m0, v4
            0xBEFE04C1,             // s_mov_b64 exec, -1
            0x7E0A8700,             // v_movrels_b32 v5, v0              v5 = v[0 + m0]
            0x340C0082,             // v_lshlrev_b32 v6, 2, v0
            0xE0701000, 0x80020506, // buffer_store_dword v5, v6, s[8:11], 0 offen
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: 256);

    [Theory]
    [InlineData(48u, true)]
    [InlineData(64u, false)]
    public void ALaneEnabledAfterLaunchKeepsARelativeReadDynamic(uint threads, bool dynamic)
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Fixture, waveLaneCount: 64, localSizeX: threads);
        // A bounded read names its register (v1) and has no run-time register number wrapped into the file.
        Assert.Equal(dynamic, shader.Source.Contains(") & 255u", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(48u)]
    [InlineData(64u)]
    public void TheRelativeReadSeesTheLaunchStateOfTheWidenedLanes(uint threads)
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Fixture, waveLaneCount: 64, localSizeX: threads);
        Assert.True(
            MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError),
            $"{compileError}\n{shader.Source}");
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(
                library,
                shader.EntryPoint,
                new byte[Fixture.StoreBackingBytes],
                new byte[Resources.PushData.ByteSize],
                shader.ArgumentLayout ?? throw new InvalidOperationException("no argument layout"),
                // A group of 48 runs as a whole 64-lane wave (the shader's threadgroup size), its last 16 lanes off.
                shader.ThreadgroupSizeX * shader.ThreadgroupSizeY * shader.ThreadgroupSizeZ,
                out var result,
                out var runError),
            runError);

        for (var lane = 0u; lane < 64; lane++)
        {
            // Full group: lane 48 ran v4 = 1, M0 = 1, v5 = v1. 48 threads: lane 48 does not exist, v4 reads 0 there,
            // M0 = 0, v5 = v0. Lanes that do not exist store nothing.
            var expected = lane >= threads ? 0u : threads == 64 ? (3 * lane) + 7 : lane;
            Assert.Equal(expected, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan((int)lane * 4)));
        }
    }

    // Upstream's PadPartialWave: the 48-thread group is dispatched as one 64-thread wave whose padding lanes start with
    // EXEC clear (the launch mask in exec_lo/exec_hi), and the elisions that take EXEC as full at entry are off. A full
    // group keeps its own size and the constant all-lanes mask.
    [Theory]
    [InlineData(48u, 64u, true)]
    [InlineData(64u, 64u, false)]
    public void APartialWave64GroupThatWritesExecRunsAsAWholeWave(uint threads, uint dispatched, bool launchMask)
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Fixture, waveLaneCount: 64, localSizeX: threads);
        Assert.Equal(dispatched, shader.ThreadgroupSizeX * shader.ThreadgroupSizeY * shader.ThreadgroupSizeZ);
        Assert.Equal(launchMask, shader.Source.Contains("= sharpemu_launch_lo;", StringComparison.Ordinal));
        Assert.Contains($"max_total_threads_per_threadgroup({dispatched})", shader.Source, StringComparison.Ordinal);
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
