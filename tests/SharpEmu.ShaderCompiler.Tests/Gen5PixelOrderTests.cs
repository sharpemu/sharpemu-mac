// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests;

/// <summary>What Gen5PixelOrder finds of a primitive-ordered pixel section: the compares that wait, and the SCC that ends the wait.</summary>
public sealed class Gen5PixelOrderTests
{
    private const uint AddExitingWave = 0x810C0AEF; // s_add_i32 s12, src_pops_exiting_wave_id, s10
    private const uint CompareSum = 0xBF090C0B;     // s_cmp_ge_u32 s11, s12
    private const uint CompareExitingWave = 0xBF09EF0B; // s_cmp_ge_u32 s11, src_pops_exiting_wave_id
    private const uint Sleep = 0xBF8E0000;
    private const uint End = 0xBF810000;

    private static Gen5PixelOrder? Find(params uint[] words) => Gen5PixelOrder.Find(DecodeHarness.Decode(words).Instructions);

    [Fact]
    public void AProgramWithoutASectionHasNone() => Assert.Null(Find(0xBF090C0B, 0xBF840001, Sleep, End));

    // s_cbranch_scc1 back to the sleep repeats the wait, s_cbranch_scc0 back repeats it on the other answer.
    [Theory]
    [InlineData(0xBF85FFFCu, false)]
    [InlineData(0xBF84FFFCu, true)]
    public void ATestAtTheEndOfTheLoopLeavesItByFallingThrough(uint branch, bool leaves)
    {
        var order = Find(AddExitingWave, CompareSum, 0xBF840004, Sleep, AddExitingWave, CompareSum, branch, End);
        Assert.NotNull(order);
        Assert.Null(order.Unresolved);
        Assert.Equal(leaves, Assert.Single(order.ExitTests).Value);
        Assert.Equal(0x14u, order.ExitTests.Keys.Single());
    }

    [Theory]
    [InlineData(0xBF840002u, false)] // s_cbranch_scc0 behind the loop
    [InlineData(0xBF850002u, true)]  // s_cbranch_scc1 behind the loop
    public void ATestInsideTheLoopLeavesItByItsBranch(uint branch, bool leaves)
    {
        var order = Find(CompareExitingWave, branch, Sleep, 0xBF82FFFC, 0xBF900007, End);
        Assert.NotNull(order);
        Assert.Null(order.Unresolved);
        Assert.Equal((0u, leaves), (order.ExitTests.Single().Key, order.ExitTests.Single().Value));
    }

    [Fact]
    public void AReadThatEndsNoWaitIsReported()
    {
        // s_mov_b32 s12, src_pops_exiting_wave_id; s_nop 0
        var order = Find(0xBF800000, 0xBE8C03EF, 0xBF800000, End);
        Assert.NotNull(order);
        Assert.Empty(order.ExitTests);
        Assert.Equal(4u, order.Unresolved);
    }

    [Theory]
    [InlineData(0xB98A1019u, End)] // s_setreg_b32 hwreg(HW_REG_POPS_PACKER, 0, 3), s10
    [InlineData(0xBF900007u, End)] // s_sendmsg sendmsg(MSG_ORDERED_PS_DONE)
    [InlineData(Sleep, 0xBF9E0000u)] // s_endpgm_ordered_ps_done
    public void ASectionWithoutAWaitIsStillOrdered(uint first, uint end)
    {
        var order = Find(first, end);
        Assert.NotNull(order);
        Assert.Empty(order.ExitTests);
        Assert.Null(order.Unresolved);
    }
}
