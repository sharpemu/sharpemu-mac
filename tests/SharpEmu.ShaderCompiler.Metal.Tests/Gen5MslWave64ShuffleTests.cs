// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>A wave64 compute program runs each half of a wave on a 32-lane simdgroup of its own, and every guest shuffle
/// stays inside 32 lanes, so a lane of the upper half reads a lane of its own simdgroup. Upstream's SPIR-V once named that
/// lane by its number in the wave, which its subgroup does not have.</summary>
public sealed class Gen5MslWave64ShuffleTests
{
    // One shuffle of the lane number each, by the lane it reads.
    private static readonly (string Name, uint[] Words, Func<int, int> Source)[] Shuffles =
    [
        ("row_ror:1", [0x7E0602FA, 0xFF012100], static lane => (lane & ~15) | ((lane + 15) & 15)),
        ("quad_perm:[3,2,1,0]", [0x7E0602FA, 0xFF001B00], static lane => lane ^ 3),
        ("dpp8:[7,6,5,4,3,2,1,0]", [0x7E0602E9, 0x05397700], static lane => lane ^ 7),
        ("ds_swizzle(SWAP,16)", [0xD8D44000 | 0x1F, 0x03000000], static lane => lane ^ 16),
        ("ds_bpermute(3)", [0x7E04028C, 0xD8000000u | 0xB3u << 18, 0x03000002], static lane => (lane & ~31) | 3),
    ];

    [Theory]
    [InlineData(64u)]
    [InlineData(128u)]
    public void EveryLaneReadsItsOwnHalf(uint threads)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return;
        foreach (var (name, words, source) in Shuffles)
        {
            // v0 is the thread's number in the group, 64 to a wave.
            var fixture = new Gen5ComputeFixture($"wave64-{name}-{threads}",
                [.. words, 0xBF8C0000, 0x34080082, 0xE0701000, 0x80020304, 0xBF810000], 8, (int)threads * 4);
            var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture, waveLaneCount: 64, localSizeX: threads);
            Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), $"{name}: {compileError}");
            try
            {
                Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[threads * 4],
                    new byte[PushData.ByteSize], shader.ArgumentLayout!, threads, out var result, out var runError), runError);
                for (var thread = 0; thread < threads; thread++)
                {
                    var expected = (thread & ~63) | source(thread & 63);
                    var actual = BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(thread * 4));
                    Assert.True(expected == actual, $"{name}, thread {thread}: expected {expected}, got {actual}");
                }
            }
            finally
            {
                MetalNative.ReleaseCollisionLibrary(library);
            }
        }
    }
}
