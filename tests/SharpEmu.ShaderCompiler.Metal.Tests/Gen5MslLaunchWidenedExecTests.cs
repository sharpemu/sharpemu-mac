// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Twin of upstream Gen5ScalarLaneTransferTests.ALaneEnabledAfterLaunchKeepsARelativeReadDynamic. v17 = 1 runs with the
/// launch EXEC, then EXEC is set to lanes 48-63 alone and M0 = readfirstlane(v18) feeds a relative read of v[16 + M0]
/// that every lane executes. A wave64 group of 48 threads launches lanes 48-63 off: they never ran v18 = 1, so M0 is
/// not 1 and the read must not be bounded to v17. In a full group the same lanes ran the write and M0 = 1.
/// Upstream's lane, read and mask registers are moved up by 16 so v0..v2 keep the local id: after EXEC = -1 every lane,
/// padded ones included, stores at its linear id v0 + v1*X + v2*X*Y.
/// </summary>
public sealed class Gen5MslLaunchWidenedExecTests(ITestOutputHelper output)
{
    private static Gen5ComputeFixture Fixture(uint threads) => new(
        "launch-widened-exec-movrel",
        [
            0xD7650010, 0x000100C1, // v_mbcnt_lo_u32_b32 v16, -1, 0
            0xD7660010, 0x000220C1, // v_mbcnt_hi_u32_b32 v16, -1, v16   lane 0..63
            0xD5430011, 0x021D0710, // v_mad_u32_u24 v17, v16, 3, 7
            0x7E240281,             // v_mov_b32 v18, 1                  runs with the launch EXEC
            0x7E0A0287,             // v_mov_b32 v5, 7
            0xBEFE0380,             // s_mov_b32 exec_lo, 0
            0xBEFF03FF, 0xFFFF0000, // s_mov_b32 exec_hi, 0xffff0000     lanes 48-63 alone
            0x7EF80512,             // v_readfirstlane_b32 m0, v18
            0xBEFE04C1,             // s_mov_b64 exec, -1
            0x7E0A8710,             // v_movrels_b32 v5, v16             v5 = v[16 + m0]
            0x160E02FF, threads,    // v_mul_u32_u24 v7, X, v1
            0x4A0E0F00,             // v_add_nc_u32 v7, v0, v7
            0x161004FF, threads,    // v_mul_u32_u24 v8, X*Y, v2         (Y = 1)
            0x4A0E0F08,             // v_add_nc_u32 v7, v8, v7           linear id
            0x340C0E82,             // v_lshlrev_b32 v6, 2, v7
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
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Fixture(threads), waveLaneCount: 64, localSizeX: threads);
        // A bounded read names its register (v17) and has no run-time register number wrapped into the file.
        Assert.Equal(dynamic, shader.Source.Contains(") & 255u", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(48u)]
    [InlineData(64u)]
    public void TheRelativeReadSeesTheLaunchStateOfTheWidenedLanes(uint threads)
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Fixture(threads), waveLaneCount: 64, localSizeX: threads);
        Assert.True(
            MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError),
            $"{compileError}\n{shader.Source}");
        // Nothing a lane did not store reads as a value a lane could have stored.
        var backing = new byte[256];
        Array.Fill(backing, (byte)0xAA);
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(
                library,
                shader.EntryPoint,
                backing,
                new byte[Resources.PushData.ByteSize],
                shader.ArgumentLayout ?? throw new InvalidOperationException("no argument layout"),
                // A group of 48 runs as a whole 64-lane wave (the shader's threadgroup size), its last 16 lanes off.
                shader.ThreadgroupSizeX * shader.ThreadgroupSizeY * shader.ThreadgroupSizeZ,
                out var result,
                out var runError),
            runError);

        for (var slot = 0u; slot < 64; slot++)
        {
            // Full group: lane 48 ran v18 = 1, M0 = 1, v5 = v17 = 3 * lane + 7. 48 threads: lane 48 has no thread and
            // never ran v18 = 1, M0 = 0, v5 = v16 = the lane. Lanes 48-63 of the 48-thread group are padding: EXEC = -1
            // turns them on and they store, as upstream's padded lanes do (no record of which lanes have a thread
            // suppresses them), at their linear id (z = 1: slot 48 + x). They never ran the mbcnt, so v16 and v5 read 0.
            var expected = threads == 64 ? (3 * slot) + 7 : slot < threads ? slot : 0u;
            Assert.Equal(expected, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan((int)slot * 4)));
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
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Fixture(threads), waveLaneCount: 64, localSizeX: threads);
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
