// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The entry of a compute program (Gen5MslCodegenOptions.LeanComputeEntry): no test against a thread count the dispatch does not
/// have, and the launch mask of a group the dispatch can end inside from three counts.
/// </summary>
public sealed class MslLeanEntryTests(ITestOutputHelper output)
{
    // Every launched lane stores EXEC's two halves at its lane number, exec_lo first.
    private static readonly Gen5ComputeFixture StoreExec = new(
        "lean-entry",
        [
            0xD7650005, 0x000100C1, // v_mbcnt_lo_u32_b32 v5, -1, 0
            0xD7660005, 0x00020AC1, // v_mbcnt_hi_u32_b32 v5, -1, v5
            0x340C0A83,             // v_lshlrev_b32 v6, 3, v5
            0x7E06027E,             // v_mov_b32 v3, exec_lo
            0x7E08027F,             // v_mov_b32 v4, exec_hi
            0xE0701000, 0x80020306, // buffer_store_dword v3, v6, s[8:11], 0 offen
            0xE0701004, 0x80020406, // buffer_store_dword v4, v6, s[8:11], 0 offen offset:4
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: 512);

    [Fact]
    public void AnUnboundedDispatchTestsNothing()
    {
        var lean = Compile(64, 1, ShaderCompileRequest.UnboundedThreadCount, true).Source;
        var before = Compile(64, 1, ShaderCompileRequest.UnboundedThreadCount, false).Source;
        Assert.DoesNotContain("< 0xFFFFFFFFu", lean, StringComparison.Ordinal);
        Assert.Equal(3, before.Split("< 0xFFFFFFFFu").Length - 1);
        // The declaration stays: every thread is active.
        Assert.Contains("bool active = true;", lean, StringComparison.Ordinal);
    }

    // Without the test Metal would do the whole program once for the dispatch, which takes longer than the one thread.
    [Fact]
    public void AGroupOfOneThreadKeepsItsTest() =>
        Assert.Equal(
            Compile(1, 1, ShaderCompileRequest.UnboundedThreadCount, false, waveLanes: 32).Source,
            Compile(1, 1, ShaderCompileRequest.UnboundedThreadCount, true, waveLanes: 32).Source);

    [Theory]
    [InlineData(64u, 1u)]
    [InlineData(8u, 8u)]
    [InlineData(4u, 16u)]
    [InlineData(1u, 64u)]
    public void TheLaunchMaskIsThatOfTheLoop(uint sizeX, uint sizeY)
    {
        for (var limit = 1u; limit < sizeX || limit == 1; limit += sizeX > 16 ? 13u : 1u)
        {
            var lean = Compile(sizeX, sizeY, limit, true);
            var loop = Compile(sizeX, sizeY, limit, false);
            Assert.Equal(sizeX > 1, loop.Source.Contains("lane < 64u; lane++", StringComparison.Ordinal));
            Assert.DoesNotContain("lane < 64u; lane++", lean.Source, StringComparison.Ordinal);
            if (!MetalNative.IsAvailable)
            {
                Assert.False(
                    OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                    "The required gate needs a Metal device.");
                output.WriteLine("No Metal device on this host; the execution is skipped.");
                continue;
            }

            var expected = 0ul;
            for (var lane = 0; lane < 64; lane++)
            {
                expected |= (uint)lane % sizeX < limit ? 1ul << lane : 0;
            }

            var masks = Execute(lean);
            Assert.Equal(Execute(loop), masks);
            // The host launches 64 threads along x: the first row of each group, and the limit ends the first group.
            Assert.Equal((int)limit, masks.Count(static mask => mask != 0));
            Assert.All(masks.Where(static mask => mask != 0), mask => Assert.Equal(expected, mask));
        }
    }

    private static Gen5MslShader Compile(uint sizeX, uint sizeY, uint limit, bool lean, uint waveLanes = 64)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(StoreExec, waveLaneCount: waveLanes, localSizeX: sizeX, localSizeY: sizeY, threadCountX: limit);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error,
            new Gen5MslCodegenOptions { LeanComputeEntry = lean }), error);
        return shader;
    }

    private static ulong[] Execute(Gen5MslShader shader)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), $"{error}\n{shader.Source}");
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[512],
            new byte[Resources.PushData.ByteSize], shader.ArgumentLayout!,
            shader.ThreadgroupSizeX * shader.ThreadgroupSizeY * shader.ThreadgroupSizeZ, out var bytes, out error), error);
        return [.. Enumerable.Range(0, 64).Select(lane => BitConverter.ToUInt64(bytes, lane * 8))];
    }
}
