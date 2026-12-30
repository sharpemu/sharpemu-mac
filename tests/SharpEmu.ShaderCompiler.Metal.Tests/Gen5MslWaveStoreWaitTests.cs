// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// S_WAITCNT_VSCNT null, n below 63: the vector stores of the whole wave have completed (upstream
/// Gen5WaveLaneLocalAnalysis.WaitsForTheWavesStores). A wave64 that runs as two simdgroups meets there when something
/// after the wait can see such a store, so it is bridged and neither half runs past the wait alone.
/// </summary>
public sealed partial class Gen5MslWaveStoreWaitTests
{
    private const uint WaitForAll = 0xBBFD0000;     // s_waitcnt_vscnt null, 0
    private const uint WaitForAllButOne = 0xBBFD0001;
    private const uint WaitForNone = 0xBBFD003F;    // the counter's maximum
    private const uint Barrier = 0xBF8A0000;
    private const uint End = 0xBF810000;
    private const string HalfLocalTest = "sharpemu_ballot(exec) == 0u";

    // buffer_store_dword v2, v0, s[8:11], 0 offen; buffer_load_dword v4, v2, s[8:11], 0 offen; v_lshlrev_b32 v5, 2, v2;
    // buffer_store_dword v4, v5, s[8:11], 0 offen
    private static readonly uint[] Store = [0xE0701000, 0x80020200];
    private static readonly uint[] Load = [0xE0301000, 0x80020402];
    private static readonly uint[] StoreLoaded = [0x340A0482, 0xE0701000, 0x80020405];

    // The fence of the half's own stores, then the pair, group or wave barrier; S_BARRIER's names device memory too.
    [GeneratedRegex(@"thread_scope_device\);\s*(\{ )?(threadgroup|simdgroup)_barrier\(mem_flags::mem_threadgroup\)")]
    private static partial Regex Meetings();

    private static string Source(uint threads, params uint[][] parts) =>
        Gen5ComputeFixtures.CompileRequestOrThrow(
            new Gen5ComputeFixture("wave-store-wait", [.. parts.SelectMany(static part => part), End], 8, 256),
            waveLaneCount: 64, localSizeX: threads).Source;

    [Theory]
    [InlineData(WaitForAll, 1)]
    [InlineData(WaitForAllButOne, 1)]
    [InlineData(WaitForNone, 0)]
    public void TheHalvesMeetAtAWaitForTheWavesStores(uint wait, int meetings)
    {
        foreach (var threads in new uint[] { 64, 128 })
        {
            var source = Source(threads, Store, [wait], Load, StoreLoaded);
            Assert.Equal((threads, meetings), (threads, Meetings().Count(source)));
            Assert.Equal(threads == 128 && meetings != 0, source.Contains("sharpemu_wave_pair[2]", StringComparison.Ordinal));
        }
    }

    // A later store or atomic may tell another group that the wave's data is there.
    [Fact]
    public void AStoreAfterTheWaitGivesTheWavesStoresAway() =>
        Assert.Equal(1, Meetings().Count(Source(128, Store, [WaitForAll], StoreLoaded)));

    // Nothing outstanding, nothing after it, or an S_BARRIER the whole group meets at.
    [Fact]
    public void AWaitWhoseStoresNothingSeesKeepsTheHalvesApart()
    {
        foreach (var source in new[]
        {
            Source(128, [WaitForAll], Load, StoreLoaded),
            Source(128, Load, StoreLoaded, [WaitForAll]),
        })
        {
            Assert.Equal(0, Meetings().Count(source));
        }

        var barrier = Source(128, Store, [WaitForAll, Barrier], Load, StoreLoaded);
        Assert.Equal(0, Meetings().Count(barrier));
        Assert.DoesNotContain("sharpemu_wave_pair", barrier, StringComparison.Ordinal);
    }

    // Lanes of odd threads alone run: v1 = v0 & 1; v2 = v0 * 4; v_cmp_eq_u32 vcc, 1, v1; s_and_saveexec_b64 s[24:25], vcc;
    // s_cbranch_execz end; store v0 at v2; wait; load v3 at v2 + 4; s_waitcnt vmcnt(0); store v3 at v2 + 1024;
    // end: s_mov_b64 exec, s[24:25]
    [Theory]
    [InlineData(WaitForAll, false)]
    [InlineData(WaitForNone, true)]
    public void AHalfDoesNotSkipABodyThatWaitsForTheWavesStores(uint wait, bool halfLocal)
    {
        var source = Source(64,
        [
            0x36020081, 0x34040082, 0x7D840281, 0xBE98246A, 0xBF880008, 0xE0701000, 0x80020002, wait,
            0xE0301004, 0x80020302, 0xBF8C3F70, 0xE0701400, 0x80020302, 0xBEFE0418,
        ]);
        // By the half's lanes, or by each lane on its own.
        Assert.Equal(halfLocal, source.Contains(HalfLocalTest, StringComparison.Ordinal) || source.Contains("(!exec)", StringComparison.Ordinal));
    }

    // An all-reduce over the wave in six passes: each lane stores its value to its place in the pass's 0x400 bytes, waits
    // for the wave's stores, and adds the value lane ^ (1 << pass) stored. The upper half of the wave first runs a loop of
    // 2048 steps on EXEC, which the lower half does not wait for, so without the meeting it reads what the pass has not
    // stored yet. Result: the sum of (thread + 1) over the wave at 0x1800 + thread * 4.
    private static readonly uint[] AllReduce =
    [
        0xBE940380, 0xBE950381, 0xBE960380, 0x4A020081, 0x34040082, 0xE0701000, 0x80020102, 0xBBFD0000,
        0x7E140283, 0x3A060015, 0x34060682, 0xE0301000, 0x16020402, 0xE0301000, 0x16020503, 0xBF8C3F70,
        0x4A0C0B04, 0x7E0E0280, 0xBE98047E, 0x361000A0, 0x34101086, 0xD569000A, 0x0202150A, 0x4A140F0A,
        0x4A0E0E81, 0x7DA21107, 0xBF89FFFA, 0xBEFE0418, 0xB7960400, 0xE0701000, 0x16020602, 0xBBFD0000,
        0x8F158115, 0x80148114, 0xBF0A8614, 0xBF85FFE5, 0xB0161C00, 0xE0701000, 0x16020A02, 0xBF810000,
    ];

    [Theory]
    [InlineData(64)]
    [InlineData(128)]
    [InlineData(256)]
    public void EveryPassReadsWhatTheOtherHalfStoredInTheLast(int threads)
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(new Gen5ComputeFixture("wave-all-reduce", AllReduce, 8, 0x2000),
            waveLaneCount: 64, localSizeX: (uint)threads);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return;
        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error + shader.Source);
        for (var round = 0; round < 16; round++)
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[0x2000],
                new byte[PushData.ByteSize], shader.ArgumentLayout!, (uint)threads, out var result, out _, out error), error);
            for (var thread = 0; thread < threads; thread++)
            {
                var first = thread & ~63;
                var expected = (uint)((64 * (first + 1)) + (63 * 64 / 2));
                Assert.Equal((round, thread, expected),
                    (round, thread, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(0x1800 + (4 * thread)))));
            }
        }
    }
}
