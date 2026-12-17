// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// Measures the device's allocated size across many draws, so nothing else may allocate meanwhile.
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class MetalNativeOwnershipCollection
{
    public const string Name = "MetalNativeOwnership";
}

/// <summary>
/// A draw through the harness releases what it made: the render target, the multisample target,
/// the pipeline, its functions and descriptors, the buffers it uploaded and the command queue.
/// Each draw used to leak all of them (and a whole command queue), which kept 1-2 GB of GPU memory
/// alive in the test host by the end of the run.
/// </summary>
[Collection(MetalNativeOwnershipCollection.Name)]
public sealed class MetalNativeOwnershipTests(ITestOutputHelper output)
{
    private const uint Side = 512;
    private const int Draws = 24;

    // One RGBA32Float target (4 MiB at 512x512); a leaking draw adds at least that each time.
    private const ulong TargetBytes = Side * Side * 16;

    private const string TriangleSource = """
        #include <metal_stdlib>
        using namespace metal;
        struct VsOut { float4 position [[position]]; };
        vertex VsOut own_vs(uint id [[vertex_id]])
        {
            const float2 corners[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };
            VsOut out;
            out.position = float4(corners[id], 0.5, 1.0);
            return out;
        }
        fragment float4 own_fs() { return float4(0.25, 0.5, 0.75, 1.0); }
        """;

    private const string MeshSource = """
        #include <metal_stdlib>
        using namespace metal;
        struct MeshVertex { float4 position [[position]]; };
        using OwnMesh = mesh<MeshVertex, void, 3, 1, topology::triangle>;
        [[mesh]] void own_mesh(OwnMesh output, uint lane [[thread_index_in_threadgroup]])
        {
            if (lane != 0) return;
            const float2 corners[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };
            for (uint index = 0; index < 3; index++)
            {
                MeshVertex vertex_out;
                vertex_out.position = float4(corners[index], 0.5, 1.0);
                output.set_vertex(index, vertex_out);
                output.set_index(index, index);
            }
            output.set_primitive_count(1);
        }
        fragment float4 own_fs() { return float4(0.25, 0.5, 0.75, 1.0); }
        """;

    [Fact]
    public void RepeatedTriangleDrawsDoNotKeepTheirTargets()
    {
        if (!DeviceOrSkip()) return;
        Assert.True(MetalNative.TryCompileLibrary(TriangleSource, out var library, out var error), error);
        AssertDrawsDoNotAccumulate("4x multisampled triangle draw", () =>
        {
            Assert.True(MetalNative.TryRenderTriangles(library, "own_vs", library, "own_fs", 3, Side, Side,
                MetalNative.Rgba32FloatPixelFormat, out var texels, out var drawError, sampleCount: 4), drawError);
            Assert.Equal(BitConverter.SingleToUInt32Bits(0.5f), texels[(Side * Side * 4) / 2 + 1]);
        });
    }

    [Fact]
    public void RepeatedMeshDrawsDoNotKeepTheirTargets()
    {
        if (!DeviceOrSkip()) return;
        Assert.True(MetalNative.TryCompileLibrary(MeshSource, out var library, out var error), error);
        AssertDrawsDoNotAccumulate("mesh draw", () =>
        {
            Assert.True(MetalNative.TryRenderMesh(library, "own_mesh", "own_fs", [(new byte[64], 0u)], 1, 32, Side, Side,
                out var pixels, out var drawError), drawError);
            Assert.Equal(0.75f, pixels[(Side * Side * 4) / 2 + 2]);
        });
    }

    private void AssertDrawsDoNotAccumulate(string what, Action draw)
    {
        draw(); // first-use allocations (pipeline caches, the shared queue) are not per draw
        var before = MetalNative.CurrentAllocatedSize;
        for (var index = 0; index < Draws; index++)
        {
            draw();
        }

        var growth = (long)MetalNative.CurrentAllocatedSize - (long)before;
        output.WriteLine($"{what}: device allocation grew {growth} bytes over {Draws} draws (one target is {TargetBytes}).");
        // A draw that kept its target would grow it by Draws * TargetBytes (96 MiB); allow a few targets of noise.
        Assert.True(growth < (long)(4 * TargetBytes), $"{what}: {growth} bytes still allocated after {Draws} draws");
    }

    private bool DeviceOrSkip()
    {
        if (MetalNative.IsAvailable) return true;
        Assert.False(OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "The required gate cannot run the harness ownership tests without a Metal device.");
        output.WriteLine("No Metal device on this host; skipped.");
        return false;
    }
}
