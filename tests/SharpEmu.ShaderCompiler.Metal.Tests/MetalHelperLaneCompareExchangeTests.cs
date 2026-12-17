// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Device check behind the masked-word store loop in <c>resource_prelude.msl</c> (sub-dword buffer stores): that loop
/// retries <c>atomic_compare_exchange_weak_explicit</c> until it succeeds, with no bound, and runs on fragment helper
/// threads of programs that have no memory atomics. A helper's memory atomic has no effect and returns an undefined
/// value, so the loop would spin forever if a helper's exchange can keep failing (upstream bounds or skips such loops,
/// 8b5ac76eb and 3b5896ee4). The draw covers one pixel of a 2x2 quad, each lane runs the same loop with a retry cap
/// and counts its tries, and the covered lane reports its helpers' counts through quad_shuffle.
/// </summary>
public sealed class MetalHelperLaneCompareExchangeTests(ITestOutputHelper output)
{
    private const uint TargetSize = 4;
    private const uint RetryCap = 1u << 16;

    private const string Source = """
        #include <metal_stdlib>
        using namespace metal;

        struct SharpEmuHelperCasVertex
        {
            float4 position [[position]];
        };

        vertex SharpEmuHelperCasVertex sharpemu_helper_cas_vs(
            uint id [[vertex_id]],
            constant float2* positions [[buffer(0)]])
        {
            SharpEmuHelperCasVertex vertex_out;
            vertex_out.position = float4(positions[id], 0.0f, 1.0f);
            return vertex_out;
        }

        fragment uint4 sharpemu_helper_cas_fs(
            SharpEmuHelperCasVertex in [[stage_in]],
            device atomic_uint* word [[buffer(1)]])
        {
            // The loop of sharpemu_store_device_masked_word, with a cap so a failing helper cannot hang the device.
            uint mask = 0xFFu;
            uint value = 0x5Au;
            uint observed = atomic_load_explicit(word, memory_order_relaxed);
            uint tries = 0u;
            bool stored = false;
            while (tries < RETRY_CAP)
            {
                tries++;
                if (atomic_compare_exchange_weak_explicit(word, &observed, (observed & ~mask) | value,
                        memory_order_relaxed, memory_order_relaxed))
                {
                    stored = true;
                    break;
                }
            }
            uint helper = simd_is_helper_thread() ? 1u : 0u;
            uint helpers = helper | (quad_shuffle(helper, 1u) << 1) | (quad_shuffle(helper, 2u) << 2) | (quad_shuffle(helper, 3u) << 3);
            uint storedMask = (stored ? 1u : 0u) | (quad_shuffle(stored ? 1u : 0u, 1u) << 1) |
                (quad_shuffle(stored ? 1u : 0u, 2u) << 2) | (quad_shuffle(stored ? 1u : 0u, 3u) << 3);
            uint helperTries = max(quad_shuffle(tries, 1u), max(quad_shuffle(tries, 2u), quad_shuffle(tries, 3u)));
            return uint4(tries, helperTries, helpers, storedMask);
        }
        """;

    [Fact]
    public void AHelperLanesCompareExchangeLoopEnds()
    {
        if (SkipWithoutMetalDevice("the helper lane compare-exchange draw")) return;

        Assert.True(
            MetalNative.TryCompileLibrary(Source.Replace("RETRY_CAP", $"{RetryCap}u", StringComparison.Ordinal), out var library, out var error),
            error);

        // One small triangle around pixel (0, 0)'s center only: pixels (1, 0), (0, 1) and (1, 1) are helpers.
        float[] triangle = [-1f, 1f, -0.4f, 1f, -1f, 0.4f];
        var positions = new byte[triangle.Length * sizeof(float)];
        Buffer.BlockCopy(triangle, 0, positions, 0, positions.Length);
        var word = new byte[256];
        Assert.True(
            MetalNative.TryRenderTriangles(
                library, "sharpemu_helper_cas_vs", "sharpemu_helper_cas_fs",
                [(positions, 0)], [(word, 1)],
                3, TargetSize, TargetSize, MetalNative.Rgba32UintPixelFormat, out var texels, out error),
            error);

        var tries = BitConverter.ToUInt32(texels, 0);
        var helperTries = BitConverter.ToUInt32(texels, 4);
        var helpers = BitConverter.ToUInt32(texels, 8);
        var stored = BitConverter.ToUInt32(texels, 12);
        output.WriteLine($"covered tries {tries}, most helper tries {helperTries}, helper lanes 0x{helpers:X}, stored lanes 0x{stored:X}");
        Assert.NotEqual(0u, helpers); // the quad really had helper lanes
        Assert.True(tries < RetryCap, $"the covered lane's exchange never succeeded ({tries} tries)");
        Assert.True(helperTries < RetryCap,
            $"a helper lane's compare-exchange failed {helperTries} times in a row: the unbounded masked-word loop would hang");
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
