// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A compute program whose groups wait for each other (Gen5ReadOrderAnalysis.WaitsForAnotherGroup) gets a core to itself:
/// an Apple GPU does not promise that a group it has started keeps running beside new ones, and the group that is waited
/// for may be the one that does not. The program takes the threadgroup memory a core has, and the host runs it in batches
/// of one group a core (WaitingGroupsSceneTests).
/// </summary>
public sealed partial class Gen5MslGroupWaitTests
{
    private const uint Threads = 256;
    private const uint Groups = 60;
    private const uint Trips = 24;
    private const int Flags = 16;

    // Four wave64 waves a group. Lane 0 takes the group's ticket and hands it out over the LDS; the waves then meet over and
    // over at barriers and upper-lane reads, as a radix sort does while it ranks its keys; lane 0 publishes the ticket's
    // flag; and the group polls the flag of the ticket before its own. Each lane counts itself done and adds up what it read
    // across the lanes. Assembled with llvm-mc for gfx1030, wave64.
    private static readonly Gen5ComputeFixture Chain = new("group-wait-chain",
    [
        0x7D840080,             // v_cmp_eq_u32 vcc, 0, v0
        0x7E060280,             // v_mov_b32 v3, 0
        0xBE94246A,             // s_and_saveexec_b64 s[20:21], vcc
        0xBF880006,             // s_cbranch_execz taken
        0x7E040281,             // v_mov_b32 v2, 1
        0xE0C85000, 0x80020203, // buffer_atomic_add v2, v3, s[8:11], 0 offen glc
        0xBF8C3F70,             // s_waitcnt vmcnt(0)
        0xD8340000, 0x00000203, // ds_write_b32 v3, v2
        0xBEFE0414,             // taken: s_mov_b64 exec, s[20:21]
        0xBF8CC07F,             // s_waitcnt lgkmcnt(0)
        0xBF8A0000,             // s_barrier
        0xD8D80000, 0x04000003, // ds_read_b32 v4, v3
        0xBF8CC07F,             // s_waitcnt lgkmcnt(0)
        0xD7600016, 0x02017F04, // v_readlane_b32 s22, v4, 63
        0xBE980398,             // s_mov_b32 s24, 24
        0xBE9A0380,             // s_mov_b32 s26, 0
        0x4A0A0018,             // count: v_add_nc_u32 v5, s24, v0
        0xBF8A0000,             // s_barrier
        0xD7600019, 0x02017F05, // v_readlane_b32 s25, v5, 63
        0x811A191A,             // s_add_i32 s26, s26, s25
        0xBF8A0000,             // s_barrier
        0x81988118,             // s_sub_i32 s24, s24, 1
        0xBF078018,             // s_cmp_lg_u32 s24, 0
        0xBF85FFF7,             // s_cbranch_scc1 count
        0x8F178216,             // s_lshl_b32 s23, s22, 2
        0x7E0C0217,             // v_mov_b32 v6, s23
        0x7E0E0281,             // v_mov_b32 v7, 1
        0xBE94246A,             // s_and_saveexec_b64 s[20:21], vcc
        0xBF880002,             // s_cbranch_execz published
        0xE0705010, 0x80020706, // buffer_store_dword v7, v6, s[8:11], 0 offen offset:16 glc
        0xBEFE0414,             // published: s_mov_b64 exec, s[20:21]
        0xBBFD0000,             // s_waitcnt_vscnt null, 0
        0xBF8A0000,             // s_barrier
        0xBF068016,             // s_cmp_eq_u32 s22, 0
        0xBF850005,             // s_cbranch_scc1 done
        0xE030500C, 0x80020806, // poll: buffer_load_dword v8, v6, s[8:11], 0 offen offset:12 glc
        0xBF8C3F70,             // s_waitcnt vmcnt(0)
        0x7D841080,             // v_cmp_eq_u32 vcc, 0, v8
        0xBF87FFFB,             // s_cbranch_vccnz poll
        0x7E120284,             // done: v_mov_b32 v9, 4
        0x7E140281,             // v_mov_b32 v10, 1
        0xE0C81000, 0x80020A09, // buffer_atomic_add v10, v9, s[8:11], 0 offen
        0x7E120288,             // v_mov_b32 v9, 8
        0x7E14021A,             // v_mov_b32 v10, s26
        0xE0C81000, 0x80020A09, // buffer_atomic_add v10, v9, s[8:11], 0 offen
        0xBF810000,             // s_endpgm
    ],
        StoreScalarResourceBase: 8, StoreBackingBytes: Flags + (4 * (int)Groups));

    // The same with a poll that is not GLC: it may read its own cache for ever, so no program waits that way.
    private static readonly Gen5ComputeFixture PlainPoll = Chain with
    {
        Name = "group-wait-not-coherent",
        Words = [.. Chain.Words.Select(static word => word == 0xE030500C ? 0xE030100C : word)],
    };

    [GeneratedRegex(@"^\s*threadgroup \w+ (\w+)\[(\d+)\];", RegexOptions.Multiline)]
    private static partial Regex ThreadgroupArrays();

    private static Gen5MslShader Compile(Gen5ComputeFixture fixture, bool reserve = true) =>
        Gen5ComputeFixtures.CompileRequestOrThrow(fixture, waveLaneCount: 64, localSizeX: Threads, localDataShareDwords: 128,
            options: Gen5MslCodegenOptions.FromEnvironment with { LimitWaitingGroups = reserve });

    [Fact]
    public void OnlyAProgramThatWaitsForAnotherGroupTakesTheCore()
    {
        const string Reservation = "sharpemu_core_reservation";
        var source = Compile(Chain).Source;
        Assert.Contains(Reservation, source, StringComparison.Ordinal);
        Assert.DoesNotContain(Reservation, Compile(PlainPoll).Source, StringComparison.Ordinal);
        Assert.DoesNotContain(Reservation, Compile(Chain, reserve: false).Source, StringComparison.Ordinal);

        // More than half of the core's 32 KB, or a second group fits; and no more than all of it, or no pipeline is made.
        var dwords = ThreadgroupArrays().Matches(source).Sum(static match => int.Parse(match.Groups[2].Value));
        Assert.InRange(dwords * sizeof(uint), 28 * 1024, 32 * 1024);
    }

    // The host runs no more groups of such a program at a time than the GPU has cores, and says where each batch starts. A
    // program that is not held to one group a core is dispatched whole.
    [Fact]
    public void OnlyAProgramThatWaitsForAnotherGroupIsRunInBatches()
    {
        const string GroupBase = "sharpemu_group_id = sharpemu_chunk_group + uint3(sharpemu_group_base)";
        foreach (var (shader, batches) in new[]
        {
            (Compile(Chain), true),
            (Compile(PlainPoll), false),
            (Compile(Chain, reserve: false), false),
            (Compile(Chain with { Name = "group-wait-gws", Words = [0xD8760000, 0x00000004, .. Chain.Words] }), false), // ds_gws_barrier v4 gds
        })
        {
            Assert.Equal(batches, shader.GroupsWaitForEachOther);
            Assert.Equal(batches, shader.Source.Contains(GroupBase, StringComparison.Ordinal));
        }
    }

    // A store of a pair waits for the pair's lock: four groups fit on a core, five do not. A group that waits for nobody is not
    // held back, and neither is one that meets others at a global wave sync resource, which all have to be running.
    [Theory]
    [InlineData(0xE0745000, 0xBF800000, true)]  // buffer_store_dwordx2 v[4:5], v1, s[8:11], 0 offen glc; s_nop
    [InlineData(0xE0741000, 0xBF800000, false)] // the same without glc
    [InlineData(0xE0745000, 0xD8760000, false)] // with glc; ds_gws_barrier v4 gds
    public void AProgramThatTakesPairLocksSharesTheCoreWithThreeMore(uint store, uint other, bool limited)
    {
        uint[] second = other == 0xD8760000 ? [other, 0x00000004] : [other];
        var source = Compile(Chain with
        {
            Name = $"pair-lock-{store:X}-{other:X}",
            Words = [0x7E020280, 0x7E080281, 0x7E0A0282, store, 0x80020401, .. second, 0xBF810000],
        }).Source;
        var reservation = ThreadgroupArrays().Matches(source).Any(static match => match.Groups[1].Value == "sharpemu_core_reservation");
        Assert.Equal(limited, reservation);
        if (limited)
        {
            var bytes = sizeof(uint) * ThreadgroupArrays().Matches(source).Sum(static match => int.Parse(match.Groups[2].Value));
            Assert.InRange(bytes, 32768 / 5 + 1, 32768 / 4);
        }
    }

    // A chain this small finishes without the reservation as well (only a title's own radix scatter was seen to starve), so
    // this does not guard the wait itself: it checks that a program that takes the core makes a pipeline and computes right.
    [Fact]
    public void AChainThatTakesTheCoreRunsToItsEnd()
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(
                OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the group wait test without a Metal device.");
            return;
        }

        var shader = Compile(Chain);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var libraryError), libraryError + shader.Source);

        // Lane 63 of wave w reads 64w + 63 + trip in trips 24 down to 1, and each of the wave's lanes adds the sum.
        var sum = Groups * 64 * (uint)Enumerable.Range(0, (int)Threads / 64).Sum(static wave =>
            Enumerable.Range(1, (int)Trips).Sum(trip => (64 * wave) + 63 + trip));
        for (var dispatch = 0; dispatch < 60; dispatch++)
        {
            Assert.True(
                MetalNative.TryExecuteWithArgumentBuffer(
                    library, shader.EntryPoint, new byte[Chain.StoreBackingBytes], new byte[PushData.ByteSize],
                    shader.ArgumentLayout!, Threads, out var result, out var stepCaps, out var runError, threadgroupCount: Groups),
                runError);
            Assert.Equal((dispatch, 0u), (dispatch, stepCaps));
            Assert.Equal((Groups, Groups * Threads, sum),
                (Word(result, 0), Word(result, 4), Word(result, 8)));
            Assert.All(Enumerable.Range(0, (int)Groups), group => Assert.Equal(1u, Word(result, Flags + (4 * group))));
        }
    }

    private static uint Word(byte[] bytes, int offset) => BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(offset));
}
