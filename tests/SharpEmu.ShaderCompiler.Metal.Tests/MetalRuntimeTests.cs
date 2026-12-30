// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Tier 2 and 3: the emitted MSL must compile with the OS runtime Metal compiler, and
/// the executable fixtures must produce bit-exact results on the GPU, including EXEC
/// masking and dispatcher control flow. These tests no-op (with a note) on hosts
/// without a Metal device so the suite stays green on Windows/Linux CI; the golden
/// and structural tiers still run everywhere.
/// </summary>
public sealed class MetalRuntimeTests(ITestOutputHelper output)
{
    [Fact]
    public void AllFixturesCompileWithTheRuntimeMetalCompiler()
    {
        if (SkipWithoutMetalDevice("compile validation")) return;

        foreach (var fixture in Gen5ComputeFixtures.All)
        {
            var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture);
            Assert.True(
                MetalNative.CompilesOnDevice(shader.Source, out var error),
                $"[{fixture.Name}] Metal rejected the emitted MSL: {error}\n{shader.Source}");
        }
    }

    [Fact]
    public void ExecStoreProgramExecutesWithExecMasking()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        // Sentinel-filled buffer: any dword the program does not store must survive.
        const uint Sentinel = 0xDEADBEEFu;
        var buffer = new byte[64];
        for (var offset = 0; offset < buffer.Length; offset += sizeof(uint))
        {
            BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(offset), Sentinel);
        }

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.ExecStore, buffer);

        // Reference results computed with the same semantics the program encodes.
        var fmac = BitConverter.SingleToUInt32Bits(MathF.FusedMultiplyAdd(1.5f, 2.25f, 10.0f));
        var mulHiSigned = (uint)(((long)0x7FFFFFFF * 0x00010003) >> 32);
        var mulLoSigned = unchecked(0x7FFFFFFFu * 0x00010003u);
        var movBits = BitConverter.SingleToUInt32Bits(1.5f);

        Assert.Equal(fmac, ReadDword(result, 0));
        Assert.Equal(mulHiSigned, ReadDword(result, 4));
        Assert.Equal(mulLoSigned, ReadDword(result, 8));
        Assert.Equal(Sentinel, ReadDword(result, 12)); // EXEC=0: the store must not land.
        Assert.Equal(movBits, ReadDword(result, 16));
        for (var offset = 20; offset < result.Length; offset += sizeof(uint))
        {
            Assert.Equal(Sentinel, ReadDword(result, offset));
        }
    }

    [Fact]
    public void LoopProgramIteratesThroughTheDispatcher()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Loop, new byte[16]);

        // 5 + 4 + 3 + 2 + 1, accumulated across five dispatcher round trips.
        Assert.Equal(15u, ReadDword(result, 0));
    }

    [Fact]
    public void JumpsPastTheReachOfABranchRunLikeBranches()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        Assert.Equal(15u, ReadDword(ExecuteRequestOrThrow(Gen5ComputeFixtures.FarJumpLoop, new byte[16]), 0));
    }

    [Fact]
    public void ALoopContinuingThroughASharedLatchIsStructuredAndRunsCorrectly()
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Gen5ComputeFixtures.SharedLatchLoop);
        Assert.DoesNotContain("switch (pc)", shader.Source, StringComparison.Ordinal);

        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.SharedLatchLoop, new byte[16]);
        Assert.Equal(0x00080167u, ReadDword(result, 0));
    }

    [Fact]
    public void ATailSharedByBothArmsOfABranchInALoopIsStructuredAndRunsCorrectly()
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Gen5ComputeFixtures.SharedTailLoop);
        Assert.DoesNotContain("switch (pc)", shader.Source, StringComparison.Ordinal);

        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.SharedTailLoop, new byte[16]);
        Assert.Equal(0x00060804u, ReadDword(result, 0));
    }

    // Rung i adds i + 1 to s1 and goes on to rung i + 1, or past it when i is a multiple of 3. The rungs only meet at the
    // end, so each is a tail its two neighbours above share, and a copy of it holds the copies of all below.
    private static Gen5ComputeFixture Ladder(int rungs)
    {
        var words = new List<uint> { 0xBE800380, 0xBE810380 };   // s_mov_b32 s0, 0; s_mov_b32 s1, 0
        for (var rung = 0; rung < rungs; rung++)
        {
            words.Add(0x80010001u | ((0x81u + (uint)rung) << 8));                // s_add_u32 s1, s1, rung + 1
            if (rung == rungs - 1) break;
            words.Add(0xBF060000u | (rung % 3 == 0 ? 0x8000u : 0x8100u));        // s_cmp_eq_u32 s0, 0 or 1
            words.Add(0xBF850000u | (rung == rungs - 2 ? 1u : 3u));              // s_cbranch_scc1 past the next rung
        }

        words.AddRange([0x7E020201, 0xE0700000, 0x80020100, 0xBF810000]);        // v1 = s1, stored to s[8:11]
        return new Gen5ComputeFixture($"ladder-{rungs}", [.. words], StoreScalarResourceBase: 8, StoreBackingBytes: 16);
    }

    [Theory]
    [InlineData(5)]
    [InlineData(60)]
    public async Task ALadderOfSharedTailsIsCopiedOnlySoFarAndRunsCorrectly(int rungs)
    {
        var fixture = Ladder(rungs);
        // Without a limit on what the copies add up to, the 60 rungs would be written some 10^12 times.
        var shader = await Task.Run(() => Gen5ComputeFixtures.CompileRequestOrThrow(fixture)).WaitAsync(TimeSpan.FromMinutes(1));
        Assert.True(shader.Source.Length < 4 * 1024 * 1024, $"{shader.Source.Length} characters");
        if (rungs == 5) Assert.DoesNotContain("switch (pc)", shader.Source, StringComparison.Ordinal);

        if (SkipWithoutMetalDevice("the execution test")) return;

        var expected = 0u;
        for (var rung = 0; rung < rungs; rung += rung % 3 == 0 ? 2 : 1) expected += (uint)rung + 1;
        Assert.Equal(expected, ReadDword(ExecuteRequestOrThrow(fixture, new byte[16]), 0));
    }

    // A loop with two exits used to send the whole shader to the dispatcher. Each exit now
    // records its number and breaks, and the code after the loop runs that exit's region.
    [Theory]
    [InlineData(true, 0x00000A02u)]
    [InlineData(false, 0x00000B04u)]
    public void ALoopWithTwoExitsIsStructuredAndRunsTheExitItLeftThrough(bool first, uint expected)
    {
        var fixture = first ? Gen5ComputeFixtures.MultiExitLoopFirst : Gen5ComputeFixtures.MultiExitLoopSecond;
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture);
        Assert.DoesNotContain("switch (pc)", shader.Source, StringComparison.Ordinal);
        Assert.Contains("sharpemu_loop_exit_", shader.Source, StringComparison.Ordinal);

        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(fixture, new byte[16]);
        Assert.Equal(expected, ReadDword(result, 0));
    }

    // Early outs into a shared exit tail - one from inside a branch's arm, one from inside a loop - cross the nesting the
    // structured form needs; the tail is copied, with the exit, to each place that jumps to it.
    [Theory]
    [InlineData(3u, 4u)]
    [InlineData(5u, 64u)]
    [InlineData(7u, 67u)]
    [InlineData(9u, 6u)]
    public void EarlyOutsIntoASharedExitTailAreStructuredAndRunEachPath(uint selector, uint expected)
    {
        var fixture = Gen5ComputeFixtures.EarlyOutTail(selector);
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture);
        Assert.DoesNotContain("switch (pc)", shader.Source, StringComparison.Ordinal);

        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(fixture, new byte[16]);
        Assert.Equal(expected, ReadDword(result, 0));
    }

    // A conditional tail both arms of a branch reach (one jumps into it, one falls in) is copied into the second arm as a
    // region of its own instead of sending the shader to the dispatcher.
    [Theory]
    [InlineData(1u, 64u)]
    [InlineData(2u, 97u)]
    [InlineData(3u, 81u)]
    [InlineData(4u, 64u)]
    [InlineData(5u, 82u)]
    [InlineData(6u, 98u)]
    public void AConditionalTailSharedByBothArmsIsStructuredAndRunsEachPath(uint selector, uint expected)
    {
        var fixture = Gen5ComputeFixtures.SharedConditionalTail(selector);
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture);
        Assert.DoesNotContain("switch (pc)", shader.Source, StringComparison.Ordinal);

        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(fixture, new byte[16]);
        Assert.Equal(expected, ReadDword(result, 0));
    }

    // A branch whose arm can end the program has no post-dominator; the arms that go on
    // now rejoin where they meet instead of sending the shader to the dispatcher.
    [Theory]
    [InlineData(3u, 1u)]
    [InlineData(5u, 9u)]
    [InlineData(7u, 3u)]
    public void ABranchWithAnExitingArmIsStructuredAndRunsEachPath(uint selector, uint expected)
    {
        var fixture = Gen5ComputeFixtures.ExitArmJoin(selector);
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture);
        Assert.DoesNotContain("switch (pc)", shader.Source, StringComparison.Ordinal);

        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(fixture, new byte[16]);
        Assert.Equal(expected, ReadDword(result, 0));
    }

    [Fact]
    public void PixelShaderCompilesWithTheRuntimeMetalCompiler()
    {
        if (SkipWithoutMetalDevice("compile validation")) return;

        var shader = Gen5ComputeFixtures.CompilePixelOrThrow();
        Assert.True(
            MetalNative.CompilesOnDevice(shader.Source, out var error),
            $"[pixel] Metal rejected the emitted MSL: {error}\n{shader.Source}");
    }

    [Fact]
    public void VertexShaderCompilesWithTheRuntimeMetalCompiler()
    {
        if (SkipWithoutMetalDevice("compile validation")) return;

        var shader = Gen5ComputeFixtures.CompileVertexOrThrow(requiredVertexOutputCount: 2);
        Assert.True(
            MetalNative.CompilesOnDevice(shader.Source, out var error),
            $"[vertex] Metal rejected the emitted MSL: {error}\n{shader.Source}");
    }

    [Fact]
    public void FixedShadersCompileWithTheRuntimeMetalCompiler()
    {
        if (SkipWithoutMetalDevice("compile validation")) return;

        var sources = new (string Name, string Source)[]
        {
            ("fullscreen", MslFixedShaders.CreateFullscreenVertex(3)),
            ("copy", MslFixedShaders.CreateCopyFragment()),
            ("present", MslFixedShaders.CreatePresentFragment()),
            ("depth-only", MslFixedShaders.CreateDepthOnlyFragment()),
        };
        foreach (var (name, source) in sources)
        {
            Assert.True(
                MetalNative.CompilesOnDevice(source, out var error),
                $"[{name}] Metal rejected the fixed shader: {error}\n{source}");
        }
    }

    [Fact]
    public void LdsRoundTripExecutesThroughThreadgroupMemory()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Lds, new byte[16]);

        // Written to LDS, barriered, read back, stored to the buffer.
        Assert.Equal(0x1234u, ReadDword(result, 0));
    }

    // Wave64Broadcast's value is the same in every lane, which by default needs no bridge (Gen5MslTranslator.WaveUniform.cs).
    private static readonly Gen5MslCodegenOptions BroadcastThroughTheBridge = new() { WaveUniformValues = false };

    [Fact]
    public void Wave64CrossLaneEmitsValidMsl()
    {
        if (SkipWithoutMetalDevice("compile validation")) return;

        // A wave64 program with a cross-lane op emits the threadgroup-scratch
        // bridge and its barriers; the runtime Metal compiler must accept it.
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(
            Gen5ComputeFixtures.Wave64Broadcast, waveLaneCount: 64, localSizeX: 64, options: BroadcastThroughTheBridge);
        Assert.Contains("sharpemu_wave_scratch", shader.Source);
        Assert.Contains("threadgroup_barrier", shader.Source);
        Assert.True(
            MetalNative.CompilesOnDevice(shader.Source, out var error),
            $"Metal rejected the wave64 MSL: {error}\n{shader.Source}");
    }

    [Fact]
    public void Wave64BroadcastExecutesAcrossBothHalvesWithoutDeadlock()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        // 64 threads = one guest wave (two 32-wide simdgroups). The read-first-
        // lane bridge takes a threadgroup_barrier reached by all 64 lanes; if
        // the two halves did not rendezvous this would deadlock (the command
        // buffer would never complete). Every lane holds 42, so the broadcast
        // result is 42 — proving the bridge runs to completion and returns the
        // published value.
        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64Broadcast, new byte[16],
            waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64, options: BroadcastThroughTheBridge);

        Assert.Equal(42u, ReadDword(result, 0));
    }

    [Fact]
    public void Wave64LdsExchangeIsOrderedAcrossHalvesWithoutABarrier()
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(
            Gen5ComputeFixtures.Wave64LdsExchange, waveLaneCount: 64, localSizeX: 64);
        var write = shader.Source.IndexOf("sharpemu_lds[", StringComparison.Ordinal);
        Assert.True(write >= 0, shader.Source);
        var barrier = shader.Source.IndexOf("threadgroup_barrier", write, StringComparison.Ordinal);
        Assert.True(barrier > write, $"no threadgroup_barrier after the LDS write\n{shader.Source}");
        var read = shader.Source.IndexOf("sharpemu_lds[", barrier, StringComparison.Ordinal);
        Assert.True(read > barrier, $"no LDS read after the barrier\n{shader.Source}");
    }

    [Fact]
    public void Wave64LdsExchangeSeesTheOtherHalfsWrites()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        for (var round = 0; round < 20; round++)
        {
            var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64LdsExchange, new byte[256],
                waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64);
            for (var lane = 0; lane < 64; lane++)
            {
                Assert.Equal((uint)(((lane + 32) & 63) + 1), ReadDword(result, lane * 4));
            }
        }
    }

    [Fact]
    public void Wave64ReadLaneReadsTheFullWaveInBothHalves()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64ReadLane, new byte[512],
            waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64);

        // Lane l holds 3 * l + 7: every lane, in either half, sees lane 63's and lane 5's.
        for (var lane = 0; lane < 64; lane++)
        {
            Assert.Equal(3u * 63u + 7u, ReadDword(result, lane * 8));
            Assert.Equal(3u * 5u + 7u, ReadDword(result, lane * 8 + 4));
        }
    }

    [Fact]
    public void Wave64ReadLaneReadsItsOwnWaveInAGroupOfSeveralWaves()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        // A 256-thread group is four guest waves of 64 lanes, not eight simdgroups of 32:
        // lane 63 is the wave's last thread. Each wave also leaves its loop after its own
        // number of exchanges (wave + 1), which only a per-wave rendezvous survives.
        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64GroupReadLane, new byte[2048],
            waveLaneCount: 64, localSizeX: 256, threadsPerThreadgroup: 256);

        for (var thread = 0; thread < 256; thread++)
        {
            var wave = (uint)thread >> 6;
            Assert.Equal((wave + 1u) * (3u * (64u * wave + 63u) + 7u), ReadDword(result, thread * 8));
            Assert.Equal(3u * (64u * wave + 5u) + 7u, ReadDword(result, thread * 8 + 4));
        }
    }

    [Theory]
    [InlineData(64u)]
    [InlineData(256u)]
    public void Wave64LdsAtomicReturnsCountInLaneOrderAcrossBothHalves(uint threads)
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        // The wave's upper simdgroup used to race its lower one to the shared word, so lane 32
        // could read a count below lane 31's (a few rounds in fifty). Within each wave the counts
        // go up lane by lane; another wave of the group may add between the two halves.
        for (var round = 0; round < 50; round++)
        {
            var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64LdsAddRank, new byte[1024],
                waveLaneCount: 64, localSizeX: threads, threadsPerThreadgroup: threads, localDataShareDwords: 64);
            for (var wave = 0; wave < threads / 64; wave++)
            {
                var first = ReadDword(result, wave * 256);
                for (var lane = 1; lane < 64; lane++)
                {
                    var count = ReadDword(result, (wave * 64 + lane) * 4);
                    var previous = ReadDword(result, (wave * 64 + lane - 1) * 4);
                    Assert.True(count > previous, $"round {round} wave {wave} lane {lane}: {count} after {previous}");
                    if (threads == 64)
                    {
                        Assert.Equal((uint)lane, count - first);
                    }
                }
            }
        }
    }

    [Fact]
    public void Wave64UpperLaneReadSeesItsOwnWaveWhenTheLdsTakesAllThreadgroupMemory()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        // Two wave64 waves with 32 KB of LDS: the bridge's slots and pair counters live in a slot of the device pool,
        // so V_READLANE 63 reads each wave's last lane rather than its simdgroup's lane 31.
        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64UpperLaneReadWithFullLds, new byte[512],
            waveLaneCount: 64, localSizeX: 128, threadsPerThreadgroup: 128, localDataShareDwords: 8192);
        for (var thread = 0; thread < 128; thread++)
        {
            Assert.Equal(thread < 64 ? 3u * 63u + 7u : 3u * 127u + 7u, ReadDword(result, thread * 4));
        }
    }

    // The bridge of two waves whose LDS takes all threadgroup memory is in device memory: a wave that stores over the
    // top of the LDS after its loop leaves the other wave's exchanges alone. Aliased into the LDS, wave 0's stores
    // overwrote wave 1's slots and pair counter, and wave 1 looped on stale ballots until the step cap.
    [Fact]
    public void Wave64LoopExchangesSurviveAnotherWavesStoresOverTheTopOfTheLds()
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Gen5ComputeFixtures.Wave64LoopBesideTopOfLdsStores,
            waveLaneCount: 64, localSizeX: 128, localDataShareDwords: 8192);
        Assert.Contains("device atomic_uint* sharpemu_wave_pair", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("(threadgroup atomic_uint*)&sharpemu_lds[", shader.Source, StringComparison.Ordinal);
        Assert.Contains(Gen5MslArgumentLayout.PairLocksName, shader.Source, StringComparison.Ordinal);

        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64LoopBesideTopOfLdsStores, new byte[512],
            waveLaneCount: 64, localSizeX: 128, threadsPerThreadgroup: 128, localDataShareDwords: 8192);
        for (var lane = 0; lane < 128; lane++)
        {
            Assert.Equal((uint)lane, ReadDword(result, lane * 4));
        }
    }

    [Fact]
    public void Wave64ExecLoopEndsWhenEveryRealLaneRetiresAfterAFullExecWrite()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        // Two wave64 waves whose 32 KB of LDS leaves the bridge no room: each runs as 32-lane simdgroups,
        // whose EXEC_HI names no lane. S_MOV_B64 EXEC, -1 still sets it, and the loop has to end on EXEC_LO.
        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64ExecLoopAfterFullExecWrite, new byte[512],
            waveLaneCount: 64, localSizeX: 128, threadsPerThreadgroup: 128, localDataShareDwords: 8192);
        for (var lane = 0; lane < 128; lane++)
        {
            Assert.Equal((uint)lane, ReadDword(result, lane * 4));
        }
    }

    [Fact]
    public void Wave64FusedConstantLaneReadsReturnEachLanesValue()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64ReadLaneTriple, new byte[1024],
            waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64);

        // Lane l holds 3 * l + 7: every lane sees lanes 63 and 5 from the fused exchange and
        // lane 40 from its own.
        for (var lane = 0; lane < 64; lane++)
        {
            Assert.Equal(3u * 63u + 7u, ReadDword(result, lane * 16));
            Assert.Equal(3u * 5u + 7u, ReadDword(result, lane * 16 + 4));
            Assert.Equal(3u * 40u + 7u, ReadDword(result, lane * 16 + 8));
        }
    }

    [Fact]
    public void Wave64SpillReloadsReadACopyInsteadOfTheExchange()
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(
            Gen5ComputeFixtures.Wave64LaneSpill, waveLaneCount: 64, localSizeX: 64);
        Assert.Contains("sharpemu_spill1", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("threadgroup_barrier", shader.Source, StringComparison.Ordinal);

        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64LaneSpill, new byte[512],
            waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64);
        for (var lane = 0; lane < 64; lane++)
        {
            Assert.Equal(0x1234u, ReadDword(result, lane * 8));
            Assert.Equal(77u, ReadDword(result, lane * 8 + 4));
        }
    }

    [Fact]
    public void Wave64SpillParkedOnOneArmIsStillReloadedFromTheCopy()
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(
            Gen5ComputeFixtures.Wave64LaneSpillOneArm, waveLaneCount: 64, localSizeX: 64);
        Assert.Contains("sharpemu_spill0", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("threadgroup_barrier", shader.Source, StringComparison.Ordinal);

        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64LaneSpillOneArm, new byte[512],
            waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64);
        for (var lane = 0; lane < 64; lane++)
        {
            Assert.Equal(0x1234u, ReadDword(result, lane * 8));
            Assert.Equal(0x1234u, ReadDword(result, lane * 8 + 4));
        }
    }

    [Fact]
    public void Wave64SpillReloadAfterTheVgprChangedReadsTheLane()
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(
            Gen5ComputeFixtures.Wave64LaneSpillOverwritten, waveLaneCount: 64, localSizeX: 64);
        Assert.DoesNotContain("sharpemu_spill", shader.Source, StringComparison.Ordinal);
        Assert.Contains("threadgroup_barrier", shader.Source, StringComparison.Ordinal);

        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64LaneSpillOverwritten, new byte[512],
            waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64);
        for (var lane = 0; lane < 64; lane++)
        {
            Assert.Equal(0x1235u, ReadDword(result, lane * 8));
            Assert.Equal(78u, ReadDword(result, lane * 8 + 4));
        }
    }

    [Fact]
    public void Wave64ReadFirstLaneTakesTheFirstActiveLaneOfEitherHalf()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64ReadFirstLane, new byte[512],
            waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64);

        // Lane 44 when only the upper half has EXEC, lane 8 when only the lower half does.
        for (var lane = 0; lane < 64; lane++)
        {
            Assert.Equal(3u * 44u + 7u, ReadDword(result, lane * 8));
            Assert.Equal(3u * 8u + 7u, ReadDword(result, lane * 8 + 4));
        }
    }

    [Fact]
    public void Wave64ReadFirstLaneWithEmptyExecReadsLaneZero()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64ReadFirstLaneEmptyExec, new byte[512],
            waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64);

        for (var lane = 0; lane < 64; lane++)
        {
            Assert.Equal(7u, ReadDword(result, lane * 8));
        }
    }

    [Fact]
    public void Wave64ExchangesInALoopNeverReadAnOverwrittenSlot()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        // 128 exchanges back to back at one barrier each: a trip that read a slot the next
        // exchange had already rewritten would add another trip's value into the sum.
        for (var round = 0; round < 20; round++)
        {
            var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64ExchangeLoop, new byte[256],
                waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64);
            for (var lane = 0; lane < 64; lane++)
            {
                Assert.Equal(8512u, ReadDword(result, lane * 4));
            }
        }
    }

    [Fact]
    public void Wave64WriteLaneChangesOnlyTheAddressedLane()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64WriteLane, new byte[256],
            waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64);

        // Lane 40 is in the upper half; lane 8 (its twin in the lower half) must not change.
        for (var lane = 0; lane < 64; lane++)
        {
            Assert.Equal(lane == 40 ? 55u : (uint)lane, ReadDword(result, lane * 4));
        }
    }

    [Fact]
    public void Wave64MaskBitsAreReadAtTheFullLaneIndex()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Wave64MaskBits, new byte[512],
            waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64);

        const ulong Mask = 0xF0F0F0F0_0000FFFFul;
        for (var lane = 0; lane < 64; lane++)
        {
            var expected = (uint)((Mask >> lane) & 1ul);
            Assert.Equal(expected, ReadDword(result, lane * 8));      // SGPR mask bit
            Assert.Equal(expected, ReadDword(result, lane * 8 + 4));  // saveexec EXEC bit
        }
    }

    [Fact]
    public void Vop3CompareDecodesItsScalarDestination()
    {
        var compare = Gen5ComputeFixtures.DecodeOrThrow(Gen5ComputeFixtures.Wave64Vop3CompareSgpr)
            .Instructions.Single(static instruction => instruction.Opcode == "VCmpEqU32");
        Assert.Equal(Gen5ShaderEncoding.Vop3, compare.Encoding);
        Assert.Equal([Gen5Operand.Scalar(4)], compare.Destinations);
    }

    [Fact]
    public void Vop3ClassCompareWritesTheScalarRegisterItNames()
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(new Gen5ComputeFixture(
            "vop3-cmp-class-sgpr",
            [
                0xD4880004, 0x00020300, // v_cmp_class_f32_e64 s4, v0, v1
                0xBF810000,             // s_endpgm
            ],
            0,
            0));

        // Registers may be emitted as s[4] or promoted to a local s4.
        // The mask is the wave's ballot, or the lane's own bit.
        Assert.Matches(@"s\[?4\]? = (sharpemu_ballot\(|\(\w+\) \? 1u : 0u)", shader.Source);
        Assert.DoesNotMatch(@"s\[?106\]? = (sharpemu_ballot\(|\(\w+\) \? 1u : 0u)", shader.Source);
    }

    [Theory]
    [InlineData(64u)]
    [InlineData(32u)]
    public void Vop3CompareWritesTheScalarRegisterItNamesAndLeavesVccAlone(uint waveLanes)
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var wave64 = waveLanes == 64;
        var fixture = wave64
            ? Gen5ComputeFixtures.Wave64Vop3CompareSgpr
            : Gen5ComputeFixtures.Wave32Vop3CompareSgpr;
        var result = ExecuteRequestOrThrow(fixture, new byte[fixture.StoreBackingBytes],
            waveLaneCount: waveLanes, localSizeX: waveLanes, threadsPerThreadgroup: waveLanes);

        for (var lane = 0; lane < (int)waveLanes; lane++)
        {
            var hit = (lane & 3) == 0 ? 1u : 0u;
            var offset = lane * 32;
            Assert.Equal(hit, ReadDword(result, offset));                         // s[4:5] bit
            Assert.Equal((0x0F0F0F0Fu >> (lane & 31)) & 1u, ReadDword(result, offset + 4)); // VCC bit
            Assert.Equal(0x11111111u, ReadDword(result, offset + 8));            // s4
            Assert.Equal(wave64 ? 0x11111111u : 0xA5A5A5A5u, ReadDword(result, offset + 12)); // s5
            Assert.Equal(0x0F0F0F0Fu, ReadDword(result, offset + 16));           // vcc_lo
            Assert.Equal(hit, ReadDword(result, offset + 20));                    // saveexec
        }
    }

    // A queue-draining loop over the whole program is a persistent-threads kernel; a loop that
    // does not poll, and a program with no loop, are not.
    [Fact]
    public void OnlyAQueueDrainingLoopIsMarkedPersistentThreads()
    {
        Assert.True(Gen5ComputeFixtures.CompileRequestOrThrow(Gen5ComputeFixtures.PersistentQueueLoop).PersistentThreads);
        Assert.False(Gen5ComputeFixtures.CompileRequestOrThrow(Gen5ComputeFixtures.PollingLoop).PersistentThreads);
        Assert.False(Gen5ComputeFixtures.CompileRequestOrThrow(Gen5ComputeFixtures.CoherentBufferCopy).PersistentThreads);
        Assert.False(Gen5ComputeFixtures.CompileRequestOrThrow(Gen5ComputeFixtures.Loop).PersistentThreads);
    }

    // A depth prepass and the pass that tests its depth for equality compute one position in two programs; a compiler that
    // fuses a multiply with an add in only one of them moves a vertex by an ulp and the second pass drops the triangle. A
    // program before rasterization keeps each operation's rounding even when pixel and compute programs may fuse
    // (SHARPEMU_MSL_CONTRACT=1); the twin of upstream's Gen5FloatContractionTests (cb790c35e).
    [Fact]
    public void ProgramsBeforeRasterizationKeepEachFloatRounding()
    {
        const string KeepRounding = "#pragma clang fp contract(off)";
        foreach (var contract in new[] { false, true })
        {
            var options = Gen5MslCodegenOptions.FromEnvironment with { ContractPixelCompute = contract };
            Assert.Contains(KeepRounding, Gen5ComputeFixtures.CompileVertexOrThrow(options: options).Source, StringComparison.Ordinal);
            var pixel = Gen5ComputeFixtures.CompilePixelOrThrow(options: options).Source;
            var compute = Gen5ComputeFixtures.CompileRequestOrThrow(Gen5ComputeFixtures.MadVersusFma, options: options).Source;
            Assert.Equal(!contract, pixel.Contains(KeepRounding, StringComparison.Ordinal));
            Assert.Equal(!contract, compute.Contains(KeepRounding, StringComparison.Ordinal));
        }
    }

    // V_MAD_F32 rounds its product like a separate multiply and add; V_FMA_F32 does not.
    [Fact]
    public void LegacyMadRoundsTheProductAndFmaDoesNot()
    {
        var exact = Gen5MslCodegenOptions.FromEnvironment with { FuseLegacyMultiplyAdd = false };
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Gen5ComputeFixtures.MadVersusFma, options: exact);
        Assert.Contains("#pragma clang fp contract(off)", shader.Source, StringComparison.Ordinal);

        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.MadVersusFma, new byte[256],
            waveLaneCount: 32, localSizeX: 32, threadsPerThreadgroup: 32, options: exact);
        for (var lane = 0; lane < 32; lane++)
        {
            Assert.Equal(0u, ReadDword(result, lane * 8));
            Assert.Equal(0x33800000u, ReadDword(result, lane * 8 + 4));
        }
    }

    [Fact]
    public void Vop3CompareIntoNullWritesNothingAndIntoExecMasksTheWave()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var fixture = Gen5ComputeFixtures.Wave64Vop3CompareNullAndExec;
        var result = ExecuteRequestOrThrow(fixture, new byte[fixture.StoreBackingBytes],
            waveLaneCount: 64, localSizeX: 64, threadsPerThreadgroup: 64);

        for (var lane = 0; lane < 64; lane++)
        {
            Assert.Equal(1u, ReadDword(result, lane * 16));                           // EXEC intact
            Assert.Equal((0x0F0F0F0Fu >> (lane & 31)) & 1u, ReadDword(result, lane * 16 + 4)); // VCC
            Assert.Equal((lane & 3) == 0 ? 1u : 0u, ReadDword(result, lane * 16 + 8)); // EXEC = mask
        }
    }

    [Fact]
    public void Vop3CarryOutWritesOnlyTheWave32ScalarAndNothingForNull()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var fixture = Gen5ComputeFixtures.Wave32Vop3CarryOutSgpr;
        var result = ExecuteRequestOrThrow(fixture, new byte[fixture.StoreBackingBytes],
            waveLaneCount: 32, localSizeX: 32, threadsPerThreadgroup: 32);

        for (var lane = 0; lane < 32; lane++)
        {
            var offset = lane * 32;
            Assert.Equal(lane >= 16 ? 1u : 0u, ReadDword(result, offset));  // s4 carry bit
            Assert.Equal(0xFFFF0000u, ReadDword(result, offset + 4));       // s4
            Assert.Equal(0xA5A5A5A5u, ReadDword(result, offset + 8));       // s5
            Assert.Equal(0x0F0F0F0Fu, ReadDword(result, offset + 12));      // vcc_lo
            Assert.Equal(0xFFFFFFFFu, ReadDword(result, offset + 16));      // exec_lo
            Assert.Equal(unchecked((uint)lane - 16u), ReadDword(result, offset + 20)); // sum
        }
    }

    [Fact]
    public void Wave64InALargerWorkgroupBridgesEachWaveAtItsOwnPairBarrier()
    {
        // A 64-thread (one-wave) group meets at threadgroup barriers; a 256-thread group's four
        // waves each get their own scratch sets and pair-barrier counter.
        var bridged = Gen5ComputeFixtures.CompileRequestOrThrow(
            Gen5ComputeFixtures.Wave64Broadcast, waveLaneCount: 64, localSizeX: 64);
        Assert.Contains("sharpemu_wave_scratch[8]", bridged.Source);
        Assert.DoesNotContain("sharpemu_wave_pair", bridged.Source);

        var everyGroup = Gen5MslCodegenOptions.FromEnvironment with { MultiWaveComputeByNeed = false };
        foreach (var fixture in new[] { Gen5ComputeFixtures.Wave64Broadcast, Gen5ComputeFixtures.Wave64ReadLane })
        {
            var source = Source(fixture, everyGroup);
            Assert.Contains("sharpemu_wave_scratch[32]", source);
            Assert.Contains("sharpemu_wave_pair[4]", source);
            Assert.Contains("sharpemu_wave_set = (sharpemu_tg_index >> 6u) * 8u", source);
        }

        // By need (the default), a group whose lanes only broadcast the first lane runs as wave32s;
        // one that reads lane 63 by number keeps its bridge.
        var byNeed = Gen5MslCodegenOptions.FromEnvironment with { MultiWaveComputeByNeed = true };
        Assert.DoesNotContain("sharpemu_wave_pair", Source(Gen5ComputeFixtures.Wave64Broadcast, byNeed));
        Assert.Contains("sharpemu_wave_pair[4]", Source(Gen5ComputeFixtures.Wave64ReadLane, byNeed));

        // SHARPEMU_MSL_MULTIWAVE64=0 bridges only a program that combines the halves itself
        // (V_READLANE of lane 63); SHARPEMU_BRIDGE_COMPUTE_WAVES=0 bridges none.
        static string Source(Gen5ComputeFixture fixture, Gen5MslCodegenOptions options)
        {
            var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, waveLaneCount: 64, localSizeX: 256);
            Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
            return shader.Source;
        }

        var upperLaneOnly = Gen5MslCodegenOptions.FromEnvironment with { MultiWaveCompute64 = false };
        var broadcast = Source(Gen5ComputeFixtures.Wave64Broadcast, upperLaneOnly);
        Assert.DoesNotContain("sharpemu_wave_scratch", broadcast);
        Assert.DoesNotContain("threadgroup_barrier", broadcast);
        var readLane = Source(Gen5ComputeFixtures.Wave64ReadLane, upperLaneOnly);
        Assert.Contains("sharpemu_wave_scratch[32]", readLane);
        Assert.Contains("sharpemu_wave_pair[4]", readLane);
        Assert.DoesNotContain("sharpemu_wave_pair",
            Source(Gen5ComputeFixtures.Wave64ReadLane, Gen5MslCodegenOptions.FromEnvironment with { BridgeComputeWaves = false }));
    }

    [Fact]
    public void TypedLoadFixtureReturnsInstructionFormatComponents()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        const uint Sentinel = 0xDEADBEEFu;
        var buffer = new byte[32];
        for (var offset = 0; offset < buffer.Length; offset += sizeof(uint))
        {
            BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(offset), Sentinel);
        }

        var first = BitConverter.SingleToUInt32Bits(1.5f);
        var second = BitConverter.SingleToUInt32Bits(-2.25f);
        BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(0), first);
        BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(4), second);

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.TypedLoad, buffer);

        // The descriptor says unorm bytes; the instruction's 32_32 float format wins.
        Assert.Equal(first, ReadDword(result, 16));
        Assert.Equal(second, ReadDword(result, 20));
        Assert.Equal(Sentinel, ReadDword(result, 8));
        Assert.Equal(Sentinel, ReadDword(result, 12));
        Assert.Equal(Sentinel, ReadDword(result, 24));
        Assert.Equal(Sentinel, ReadDword(result, 28));
    }

    [Fact]
    public void TypedStoreFixtureEncodesComponentsAtTheirFormatOffsets()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        const uint Sentinel = 0xDEADBEEFu;
        var buffer = new byte[32];
        for (var offset = 0; offset < buffer.Length; offset += sizeof(uint))
        {
            BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(offset), Sentinel);
        }

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.TypedStore, buffer);

        // Format 8_8 unorm: 1.0 and 0.5 encode to 0xFF and 0x80 in their own bytes; the rest is untouched.
        Assert.Equal(0xDEAD80FFu, ReadDword(result, 16));
        for (var offset = 0; offset < result.Length; offset += sizeof(uint))
        {
            if (offset != 16) Assert.Equal(Sentinel, ReadDword(result, offset));
        }
    }

    [Theory]
    [InlineData(true, false, 1u, 28u, 0xFACu, true)]
    [InlineData(true, false, 2u, 24u, 0xFACu, true)]
    [InlineData(true, false, 2u, 28u, 0xFACu, false)]
    [InlineData(false, false, 1u, 28u, 0xFACu, true)]
    [InlineData(false, false, 2u, 28u, 4u | (4u << 3), true)]
    [InlineData(false, false, 2u, 28u, 0xFACu, false)]
    [InlineData(true, true, 1u, 28u, 0xFACu, true)]
    [InlineData(true, true, 2u, 24u, 0xFACu, true)]
    [InlineData(true, true, 2u, 28u, 0xFACu, false)]
    public void FormattedAccessBoundsUseOnlyRequiredComponents(
        bool typed, bool store, uint componentCount, uint offset, uint selectors, bool inBounds)
    {
        if (SkipWithoutMetalDevice("the component bounds test")) return;

        var buffer = new byte[32];
        for (var position = 0; position < buffer.Length; position += 4)
            BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(position), 0xDEADBEEF);
        var expected = (byte[])buffer.Clone();
        var words = new List<uint> { 0xBE8B03FF, (77u << 12) | selectors };
        if (store)
        {
            words.AddRange([0x7E0402FF, 0x3F800000, 0x7E0602FF, 0x40000000]);
        }
        var opcode = componentCount - 1 + (store ? 4u : 0u);
        words.Add(typed ? 0xE8000000 | (77u << 19) | (opcode << 16) | offset
            : 0xE0000000 | (opcode << 18) | offset);
        words.Add(0x80020200);
        for (uint component = 0; component < componentCount; component++)
        {
            if (store)
            {
                if (inBounds)
                    BinaryPrimitives.WriteUInt32LittleEndian(expected.AsSpan((int)(offset + component * 4)),
                        component == 0 ? 0x3F800000u : 0x40000000u);
            }
            else
            {
                words.Add(0xE0700000 | (component * 4));
                words.Add(0x80020000 | ((2 + component) << 8));
                BinaryPrimitives.WriteUInt32LittleEndian(expected.AsSpan((int)component * 4), inBounds ? 0xDEADBEEFu : 0u);
            }
        }
        words.Add(0xBF810000);
        var fixture = new Gen5ComputeFixture("component-bounds", words.ToArray(), StoreScalarResourceBase: 8, StoreBackingBytes: 32);
        Assert.Equal(expected, ExecuteRequestOrThrow(fixture, buffer));
    }

    // ---- the request path: the argument buffer replaces the uniforms and per-slot buffers ----

    [Fact]
    public void AllFixturesCompileThroughTheArgumentBuffer()
    {
        if (SkipWithoutMetalDevice("compile validation")) return;

        foreach (var fixture in Gen5ComputeFixtures.All)
        {
            var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture);
            Assert.True(
                MetalNative.CompilesOnDevice(shader.Source, out var error),
                $"[{fixture.Name}] Metal rejected the request-path MSL: {error}\n{shader.Source}");
        }

        var pixel = Gen5ComputeFixtures.CompileStageRequestOrThrow(Gen5ComputeFixtures.PixelWords, Resources.ShaderStage.Pixel);
        Assert.True(MetalNative.CompilesOnDevice(pixel.Source, out var pixelError), $"[pixel] {pixelError}\n{pixel.Source}");
        var vertex = Gen5ComputeFixtures.CompileStageRequestOrThrow(Gen5ComputeFixtures.VertexWords, Resources.ShaderStage.Vertex, requiredVertexOutputCount: 2);
        Assert.True(MetalNative.CompilesOnDevice(vertex.Source, out var vertexError), $"[vertex] {vertexError}\n{vertex.Source}");
    }

    [Fact]
    public void ExecStoreProgramExecutesThroughTheArgumentBuffer()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        const uint Sentinel = 0xDEADBEEFu;
        var buffer = new byte[64];
        for (var offset = 0; offset < buffer.Length; offset += sizeof(uint))
        {
            BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(offset), Sentinel);
        }

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.ExecStore, buffer);

        var fmac = BitConverter.SingleToUInt32Bits(MathF.FusedMultiplyAdd(1.5f, 2.25f, 10.0f));
        var mulHiSigned = (uint)(((long)0x7FFFFFFF * 0x00010003) >> 32);
        var mulLoSigned = unchecked(0x7FFFFFFFu * 0x00010003u);
        var movBits = BitConverter.SingleToUInt32Bits(1.5f);

        Assert.Equal(fmac, ReadDword(result, 0));
        Assert.Equal(mulHiSigned, ReadDword(result, 4));
        Assert.Equal(mulLoSigned, ReadDword(result, 8));
        Assert.Equal(Sentinel, ReadDword(result, 12));
        Assert.Equal(movBits, ReadDword(result, 16));
    }

    [Fact]
    public void LoopProgramIteratesThroughTheArgumentBuffer()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.Loop, new byte[16]);
        Assert.Equal(15u, ReadDword(result, 0));
    }

    [Fact]
    public void TypedLoadFixtureReturnsInstructionFormatComponentsThroughTheArgumentBuffer()
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        const uint Sentinel = 0xDEADBEEFu;
        var buffer = new byte[32];
        for (var offset = 0; offset < buffer.Length; offset += sizeof(uint))
        {
            BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(offset), Sentinel);
        }

        var first = BitConverter.SingleToUInt32Bits(1.5f);
        var second = BitConverter.SingleToUInt32Bits(-2.25f);
        BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(0), first);
        BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(4), second);

        var result = ExecuteRequestOrThrow(Gen5ComputeFixtures.TypedLoad, buffer);

        Assert.Equal(first, ReadDword(result, 16));
        Assert.Equal(second, ReadDword(result, 20));
        Assert.Equal(Sentinel, ReadDword(result, 8));
    }

    private static byte[] ExecuteRequestOrThrow(Gen5ComputeFixture fixture, byte[] buffer,
        uint waveLaneCount = 32, uint localSizeX = 32, uint threadsPerThreadgroup = 1, uint localDataShareDwords = 0,
        Gen5MslCodegenOptions? options = null)
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture, waveLaneCount, localSizeX, localDataShareDwords, options: options);
        if (!MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError))
        {
            throw new InvalidOperationException($"[{fixture.Name}] {compileError}\n{shader.Source}");
        }

        // The user data registers hold zero; bounds come from the argument buffer lengths.
        var pushData = new byte[Resources.PushData.ByteSize];
        if (!MetalNative.TryExecuteWithArgumentBuffer(
                library,
                shader.EntryPoint,
                buffer,
                pushData,
                shader.ArgumentLayout ?? throw new InvalidOperationException($"[{fixture.Name}] no argument layout"),
                threadsPerThreadgroup,
                out var result,
                out var runError))
        {
            throw new InvalidOperationException($"[{fixture.Name}] {runError}");
        }

        return result;
    }

    // Without a Metal device the test skips, unless the required gate runs on a Mac.
    private bool SkipWithoutMetalDevice(string activity)
    {
        if (MetalNative.IsAvailable) return false;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            $"The required gate cannot run {activity} without a Metal device.");
        output.WriteLine($"No Metal device on this host; {activity} skipped.");
        return true;
    }

    private static uint ReadDword(byte[] buffer, int offset) =>
        BinaryPrimitives.ReadUInt32LittleEndian(buffer.AsSpan(offset));
}
