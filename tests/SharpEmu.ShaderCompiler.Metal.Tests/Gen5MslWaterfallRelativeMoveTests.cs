// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A relative move indexed through a waterfall loop (M0 = V_READFIRSTLANE of a per-lane index, V_CMPX narrowing EXEC
/// to the lanes with that value) has M0 bounded by the index's values when the index's write reached every lane the
/// read sees (upstream e8f959ec4f, Gen5MoveRelativeOffsets with Gen5ExecSubsetAnalysis). The bounded form keeps the
/// register file out of a run-time indexed array (docs/macos/metal-backend.md: fixed-size MOVREL arrays made games
/// GPU-bound). The device test runs the loop over 32 lanes and compares every lane with the CPU reference.
/// </summary>
public sealed class Gen5MslWaterfallRelativeMoveTests(ITestOutputHelper output)
{
    private const uint Sentinel = 0xDEADBEEF;

    // v40 = v[20 + 3 * (lane & 3)] through a waterfall loop, stored at lane * 4. v20, v23, v26, v29 hold 100, 103,
    // 106, 109. With partialEntry, V_CMPX first keeps lanes 0..28 only, so the index is written with a partial EXEC
    // and only the subset analysis (EXEC at the read is a subset of EXEC at the write) bounds M0. With selected, the
    // index is 3 * lowest set bit of 8 | (lane & 7), the mask put together with V_CNDMASK and V_OR as compilers
    // write the choice of a shadow cascade.
    private static Gen5ComputeFixture Waterfall(bool partialEntry, bool selected = false)
    {
        var words = new List<uint>
        {
            0xD7650000, 0x000100C1, // v_mbcnt_lo_u32_b32 v0, -1, 0       lane
            0x7E2802FF, 100,        // v_mov_b32 v20, 100
            0x7E2E02FF, 103,        // v_mov_b32 v23, 103
            0x7E3402FF, 106,        // v_mov_b32 v26, 106
            0x7E3A02FF, 109,        // v_mov_b32 v29, 109
            0x34020082,             // v_lshlrev_b32 v1, 2, v0         store address
        };
        if (partialEntry)
        {
            words.Add(0x7DA8009D);  // v_cmpx_gt_u32 29, v0             lanes 0..28
        }

        words.AddRange(selected
            ?
            [
                0x36040081,             // v_and_b32 v2, 1, v0
                0x7D8A0480,             // v_cmp_ne_u32 vcc, 0, v2
                0x020712F9, 0x86860688, // v_cndmask_b32_sdwa v3, 8, 9, vcc
                0x020916F9, 0x8686068A, // v_cndmask_b32_sdwa v4, 10, 11, vcc
                0x36040082,             // v_and_b32 v2, 2, v0
                0x7D8A0480,             // v_cmp_ne_u32 vcc, 0, v2
                0x02060903,             // v_cndmask_b32 v3, v3, v4, vcc
                0x380A0684,             // v_or_b32 v5, 4, v3
                0x36040084,             // v_and_b32 v2, 4, v0
                0x7D8A0480,             // v_cmp_ne_u32 vcc, 0, v2
                0x02060B03,             // v_cndmask_b32 v3, v3, v5, vcc
                0x7E147503,             // v_ffbl_b32 v10, v3
                0xD746000B, 0x0429030A, // v_lshl_add_u32 v11, v10, 1, v10  index in {0, 3, 6, 9}
            ]
            :
            [
                0x36140083,             // v_and_b32 v10, 3, v0
                0x16161483,             // v_mul_u32_u24 v11, 3, v10       index in {0, 3, 6, 9}
            ]);
        words.AddRange(
        [
            0xBE86037E,             // s_mov_b32 s6, exec_lo
            0xBE82037E,             // s_mov_b32 s2, exec_lo
            0x7E08050B,             // loop: v_readfirstlane_b32 s4, v11
            0x7DA41604,             // v_cmpx_eq_u32 s4, v11
            0xBEFC0304,             // s_mov_b32 m0, s4
            0x7E508714,             // v_movrels_b32 v40, v20
            0x8A027E02,             // s_andn2_b32 s2, s2, exec_lo
            0xBEFE0302,             // s_mov_b32 exec_lo, s2
            0xBF85FFF9,             // s_cbranch_scc1 loop
            0xBEFE0306,             // s_mov_b32 exec_lo, s6
            0xE0701000, 0x80022801, // buffer_store_dword v40, v1, s[8:11], 0 offen
            0xBF810000,             // s_endpgm
        ]);
        return new Gen5ComputeFixture(
            (partialEntry ? "waterfall-movrel-partial" : "waterfall-movrel") + (selected ? "-selected" : string.Empty),
            [.. words],
            StoreScalarResourceBase: 8,
            StoreBackingBytes: 128);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void AWaterfallIndexBoundsTheRelativeMove(bool partialEntry, bool selected)
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Waterfall(partialEntry, selected));

        // Bounded: the source is a choice among v20, v23, v26 and v29 on M0, with no run-time register number
        // wrapped into the file (the unbounded form's "(20u + m0) & 255u") and no indexed file.
        Assert.DoesNotContain("(20u + ", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(") & 255u", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("uint v[256]", shader.Source, StringComparison.Ordinal);
        Assert.Contains("v29", shader.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ASelectedIndexStaysUnboundedWithTheSwitchOff()
    {
        var off = new Gen5MslCodegenOptions { SelectedRelativeMoves = false };
        Assert.Contains("(20u + ", Gen5ComputeFixtures.CompileRequestOrThrow(Waterfall(false, selected: true), options: off).Source, StringComparison.Ordinal);

        // The switch is only about selected indices: a masked one gives the same text either way.
        Assert.Equal(
            Gen5ComputeFixtures.CompileRequestOrThrow(Waterfall(false), options: new Gen5MslCodegenOptions()).Source,
            Gen5ComputeFixtures.CompileRequestOrThrow(Waterfall(false), options: off).Source);
    }

    [Fact]
    public void AnIndexRewrittenInsideTheLoopStaysUnbounded()
    {
        // v_add_nc_u32 v11, 3, v11 after the move: the loop's own write reaches the next read, so the index's
        // values are not the ones written before the loop (upstream ALoopThatRewritesTheIndex_StaysUnbounded).
        var fixture = Waterfall(partialEntry: false);
        var words = fixture.Words.ToList();
        var move = words.IndexOf(0x7E508714);
        words.Insert(move + 1, 0x4A161683); // v_add_nc_u32 v11, 3, v11
        var branch = words.IndexOf(0xBF85FFF9);
        words[branch] = 0xBF85FFF8;
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture with { Words = [.. words] });

        Assert.Contains("(20u + ", shader.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(false, false, true)]
    [InlineData(true, false, true)]
    [InlineData(false, true, true)]
    [InlineData(true, true, true)]
    [InlineData(false, true, false)]
    [InlineData(true, true, false)]
    public void TheBoundedWaterfallMatchesTheReference(bool partialEntry, bool selected, bool bounded)
    {
        if (SkipWithoutMetalDevice("the waterfall relative-move execution test")) return;

        var fixture = Waterfall(partialEntry, selected);
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture, options: new Gen5MslCodegenOptions { SelectedRelativeMoves = bounded });
        Assert.True(
            MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError),
            $"{compileError}\n{shader.Source}");
        var buffer = new byte[fixture.StoreBackingBytes];
        for (var offset = 0; offset < buffer.Length; offset += sizeof(uint))
        {
            BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(offset), Sentinel);
        }

        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(
                library,
                shader.EntryPoint,
                buffer,
                new byte[Resources.PushData.ByteSize],
                shader.ArgumentLayout ?? throw new InvalidOperationException("no argument layout"),
                32,
                out var result,
                out var runError),
            runError);

        for (var lane = 0u; lane < 32; lane++)
        {
            var index = selected ? (uint)System.Numerics.BitOperations.TrailingZeroCount(8u | (lane & 7u)) : lane & 3u;
            var expected = partialEntry && lane >= 29 ? Sentinel : 100u + (3u * index);
            Assert.Equal(expected, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan((int)lane * 4)));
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
