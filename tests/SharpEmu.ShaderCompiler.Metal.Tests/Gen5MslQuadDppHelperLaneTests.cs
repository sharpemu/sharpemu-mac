// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A quad_perm DPP read in a pixel program whose source is a helper lane (upstream e8f959ec4f,
/// ReadsQuadPermThroughQuadOperations): the guest runs helpers with EXEC set, so the read must see the helper's value.
/// Vulkan leaves it to the implementation whether helpers take part in a shuffle and AMD's do not, which is why the
/// SPIR-V translator moved to quad operations. The draw covers one pixel of a 2x2 quad, so its three neighbours are
/// helpers, and the covered lane reads quad lane 1 (a helper) through quad_perm:[1,1,1,1].
/// </summary>
public sealed class Gen5MslQuadDppHelperLaneTests(ITestOutputHelper output)
{
    private const uint TargetSize = 4;

    private static readonly uint[] Words =
    [
        0xBEFE097E,             // s_wqm_b32 exec_lo, exec_lo
        0xD7650000, 0x000100C1, // v_mbcnt_lo_u32_b32 v0, -1, 0      lane
        0x7E0202FF, 0x0000ABCD, // v_mov_b32 v1, 0xABCD
        0x7E0602FA, 0xFF005500, // v_mov_b32_dpp v3, v0 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
        0xF800180F, 0x01010300, // exp mrt0 v0, v3, v1, v1 done vm
        0xBF810000,             // s_endpgm
    ];

    // One small triangle around pixel (0, 0)'s center only: pixels (1, 0), (0, 1) and (1, 1) stay uncovered.
    private const string VertexSource = """

        struct SharpEmuQuadTestVertex
        {
            float4 position [[position]];
        };

        vertex SharpEmuQuadTestVertex sharpemu_quad_test_vs(
            uint id [[vertex_id]],
            constant float2* positions [[buffer(0)]])
        {
            SharpEmuQuadTestVertex vertex_out;
            vertex_out.position = float4(positions[id], 0.0f, 1.0f);
            return vertex_out;
        }
        """;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AQuadPermReadOfAHelperLaneSeesItsValue(bool partialSubgroupLanes)
    {
        if (SkipWithoutMetalDevice("the quad DPP helper lane draw")) return;

        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("quad-dpp-helper", Words, 0, 0));
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Pixel,
            pixelOutputs: [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Uint)],
            enableGraphicsSubgroupOperations: true, graphicsPartialSubgroupLanes: partialSubgroupLanes);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        Assert.True(
            MetalNative.TryCompileLibrary(shader.Source + VertexSource, out var library, out error),
            $"{error}\n{shader.Source}");

        float[] triangle = [-1f, 1f, -0.4f, 1f, -1f, 0.4f];
        var positions = new byte[triangle.Length * sizeof(float)];
        Buffer.BlockCopy(triangle, 0, positions, 0, positions.Length);
        var resources = new byte[Math.Max(shader.ArgumentLayout?.ByteSize ?? 0, 256)];
        Assert.True(
            MetalNative.TryRenderTriangles(
                library, "sharpemu_quad_test_vs", shader.EntryPoint,
                [(positions, 0)], [(resources, (uint)Gen5MslArgumentLayout.ResourcesBufferIndex)],
                3, TargetSize, TargetSize, MetalNative.Rgba32UintPixelFormat, out var texels, out error),
            error);

        var lane = BitConverter.ToUInt32(texels, 0);
        var read = BitConverter.ToUInt32(texels, 4);
        var marker = BitConverter.ToUInt32(texels, 8);
        output.WriteLine($"covered lane {lane}, quad_perm read {read}");
        Assert.Equal(0xABCDu, marker);
        Assert.Equal((lane & ~3u) + 1u, read);
        Assert.NotEqual(lane, read); // the read came from another (helper) lane of the quad
        // Only the one pixel was covered.
        Assert.Equal(0u, BitConverter.ToUInt32(texels, 16 + 8));
        Assert.Equal(0u, BitConverter.ToUInt32(texels, (int)(TargetSize * 16) + 8));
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
