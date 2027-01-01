// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// V_MOVRELD through an M0 nothing bounds, as in a light mask kept in registers. The registers the program names stay
/// variables of their own and the write picks one of them; a register it reaches without naming it lands in an array beside
/// them and reads back from there. The whole file as an array would put every register in thread memory (a culling loop
/// ran 2-3 times slower) and give the same results, which is what these tests compare with.
/// </summary>
public sealed class Gen5MslRelativeWriteTests(ITestOutputHelper output)
{
    private const int Lanes = 32, PartialLanes = 13, ResultOffset = 256, BufferBytes = 2048;

    // v20..v23 = 100..103. Step k writes v[20 + index k] = 1000 * (k + 1) + lane, every second step only in lanes 0..12;
    // then v[20 + index] of every read goes to the buffer. The indices come from the buffer, through V_READFIRSTLANE.
    private static Gen5ComputeFixture Program(int writes, int reads)
    {
        List<uint> words =
        [
            0xBE86037E,                             // s_mov_b32 s6, exec_lo
            0x7E2802FF, 100, 0x7E2A02FF, 101,       // v_mov_b32 v20, 100; v_mov_b32 v21, 101
            0x7E2C02FF, 102, 0x7E2E02FF, 103,       // v_mov_b32 v22, 102; v_mov_b32 v23, 103
            0x340A0082,                             // v_lshlrev_b32 v5, 2, v0
        ];
        for (var step = 0; step < writes + reads; step++)
        {
            words.AddRange(
            [
                0xE0300000u | (uint)(step * 4), 0x80020100, // buffer_load_dword v1, off, s[8:11], 0 offset:step * 4
                0xBF8C3F70,                         // s_waitcnt vmcnt(0)
                0x7E080501, 0xBEFC0304,             // v_readfirstlane_b32 s4, v1; s_mov_b32 m0, s4
            ]);
            if (step < writes)
            {
                if (step % 2 != 0) words.Add(0x7DA8008D); // v_cmpx_gt_u32 13, v0
                words.AddRange(
                [
                    0x4A0400FF, (uint)(1000 * (step + 1)), // v_add_nc_u32 v2, 1000 * (step + 1), v0
                    0x7E288502,                     // v_movreld_b32 v20, v2
                    0xBEFE0306,                     // s_mov_b32 exec_lo, s6
                ]);
            }
            else
            {
                words.AddRange(
                [
                    0x7E068714,                     // v_movrels_b32 v3, v20
                    0xE0701000u | (uint)(ResultOffset + (step - writes) * Lanes * 4), 0x80020305, // buffer_store_dword v3, v5, s[8:11], 0 offen
                ]);
            }
        }

        words.Add(0xBF810000);                      // s_endpgm
        return new Gen5ComputeFixture("relative-writes", [.. words], StoreScalarResourceBase: 8, StoreBackingBytes: BufferBytes);
    }

    [Theory]
    // Only named registers, then registers the program names nowhere: written twice, written in some lanes, never written.
    [InlineData(new[] { 1, 3, 1, 0 }, new[] { 0, 1, 2, 3, 41 })]
    [InlineData(new[] { 40, 3, 90, 40, 1, 200 }, new[] { 0, 1, 2, 3, 40, 41, 90, 200 })]
    [InlineData(new[] { 2, 77 }, new[] { 2, 77, 78, 3 })]
    public void AWriteThroughM0ReachesNamedAndUnnamedRegisters(int[] writes, int[] reads)
    {
        var fixture = Program(writes.Length, reads.Length);
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture);
        Assert.DoesNotContain("uint v[256]", shader.Source, StringComparison.Ordinal);
        Assert.Contains("uint sharpemu_far_registers[256];", shader.Source, StringComparison.Ordinal);
        var array = Gen5ComputeFixtures.CompileRequestOrThrow(fixture, options: new Gen5MslCodegenOptions(BoundedRelativeMoves: false));
        Assert.Contains("uint v[256] = {};", array.Source, StringComparison.Ordinal);
        if (!MetalNative.IsAvailable)
        {
            Assert.False(OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the relative write test without a Metal device.");
            output.WriteLine("No Metal device on this host; the relative write test skipped.");
            return;
        }

        var buffer = Enumerable.Repeat((byte)0xCC, BufferBytes).ToArray();
        var indices = writes.Concat(reads).ToArray();
        for (var step = 0; step < indices.Length; step++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(buffer.AsSpan(step * 4), indices[step]);
        }

        var expected = buffer.ToArray();
        for (var lane = 0; lane < Lanes; lane++)
        {
            var registers = new Dictionary<int, int> { [0] = 100, [1] = 101, [2] = 102, [3] = 103 };
            for (var step = 0; step < writes.Length; step++)
            {
                if (step % 2 == 0 || lane < PartialLanes) registers[writes[step]] = 1000 * (step + 1) + lane;
            }

            for (var read = 0; read < reads.Length; read++)
            {
                BinaryPrimitives.WriteInt32LittleEndian(expected.AsSpan(ResultOffset + (read * Lanes + lane) * 4), registers.GetValueOrDefault(reads[read]));
            }
        }

        Assert.Equal(expected, Execute(array, buffer));
        Assert.Equal(expected, Execute(shader, buffer));
    }

    // Every relative access writes out an arm per register the program names, so a program that is mostly relative moves
    // over most of the file (a transform) keeps the file as an array: 128 registers and 40 or 80 writes and reads.
    [Theory]
    [InlineData(20, false)]
    [InlineData(40, true)]
    public void AProgramOfRelativeMovesOverMostOfTheFileKeepsTheArray(int moves, bool array)
    {
        List<uint> words = [];
        for (var register = 20u; register < 148; register++)
        {
            words.AddRange([0x7E0002FFu | (register << 17), 1000 + register]); // v_mov_b32 v[register], 1000 + register
        }

        words.AddRange(
        [
            0x340A0082,                             // v_lshlrev_b32 v5, 2, v0
            0xE0300000, 0x80020100,                 // buffer_load_dword v1, off, s[8:11], 0
            0xBF8C3F70,                             // s_waitcnt vmcnt(0)
            0x7E080501, 0xBEFC0304,                 // v_readfirstlane_b32 s4, v1; s_mov_b32 m0, s4
        ]);
        for (var move = 0; move < moves; move++)
        {
            words.AddRange(
            [
                0x7E068714,                         // v_movrels_b32 v3, v20
                0x4A040681,                         // v_add_nc_u32 v2, 1, v3
                0x7E2A8502,                         // v_movreld_b32 v21, v2
            ]);
        }

        words.AddRange([0xE0701000u | ResultOffset, 0x80020305, 0xBF810000]); // buffer_store_dword v3, v5, s[8:11], 0 offen; s_endpgm
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(
            new Gen5ComputeFixture("relative-moves", [.. words], StoreScalarResourceBase: 8, StoreBackingBytes: BufferBytes));

        Assert.Equal(array, shader.Source.Contains("uint v[256] = {};", StringComparison.Ordinal));
        Assert.Equal(!array, shader.Source.Contains("uint sharpemu_far_registers[256];", StringComparison.Ordinal));
        output.WriteLine($"{moves} moves: {shader.Source.Length} characters");
        if (MetalNative.IsAvailable)
        {
            // Each step reads v[20 + 3] and writes one more than it to v[21 + 3], so every read gives the first value.
            var buffer = new byte[BufferBytes];
            BinaryPrimitives.WriteInt32LittleEndian(buffer, 3);
            var expected = buffer.ToArray();
            for (var lane = 0; lane < Lanes; lane++)
            {
                BinaryPrimitives.WriteInt32LittleEndian(expected.AsSpan(ResultOffset + lane * 4), 1023);
            }

            Assert.Equal(expected, Execute(shader, buffer));
        }
    }

    private static byte[] Execute(Gen5MslShader shader, byte[] buffer)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        try
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, buffer, new byte[Resources.PushData.ByteSize],
                shader.ArgumentLayout!, Lanes, out var result, out var runError), runError);
            return result;
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }
}
