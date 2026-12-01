// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.ShaderCompiler.Metal;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Layered rendering: a vertex function that writes [[render_target_array_index]] needs the
/// pipeline's inputPrimitiveTopology (Apple: "Your app needs to specify this value when
/// layered rendering is enabled") and a pass whose renderTargetArrayLength covers the layers.
/// The draw lands in the layer it names and nowhere else, and the binary archive accepts the
/// descriptor the precompile stores such a function's library with (Astro Bot's log: "Vertex
/// shader writes render_target_array_index but inputPrimitiveTopology is not specified").
/// </summary>
public sealed class MetalLayeredDrawTests(ITestOutputHelper output) : IDisposable
{
    private const uint Width = 64; // a linear pitch the guest layout needs no padding for
    private const uint Height = 8;
    private const ulong Address = MetalPassRig.GuestBase + 0x10000;

    private const string LayeredVertexSource = """
        #include <metal_stdlib>
        using namespace metal;
        struct Gen5VsOut
        {
            float4 sharpemu_position [[position]];
            uint sharpemu_layer [[render_target_array_index]];
        };
        vertex Gen5VsOut gen5_vs(uint id [[vertex_id]])
        {
            const float2 corners[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
            Gen5VsOut out;
            out.sharpemu_position = float4(corners[id], 0.5f, 1.0f);
            out.sharpemu_layer = 2u;
            return out;
        }
        """;

    private readonly string _root = Path.Combine(Path.GetTempPath(), $"sharpemu-layered-{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    [Theory]
    [InlineData(4u, 2u)]
    [InlineData(6u, 5u)] // a cube's six faces, bound as the 2D array a cube target is drawn through
    [InlineData(4u, 0u)]
    public void AVertexProgramWritingTheLayerDrawsIntoThatLayerOnly(uint layers, uint layer)
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        var formats = new[] { GpuFormat.R8G8B8A8Unorm };
        var target = rig.MakeTarget(Address, GpuFormat.R8G8B8A8Unorm, Width, Height, layers);
        var pipeline = rig.Pipeline(formats, ["1.0f, 0.0f, 0.0f, 1.0f"], layer: layer);
        using (host.BeginPreparation())
        {
            rig.Draw(pipeline, [target], layers: layers);
            host.EndRendering();
        }

        host.FlushCommandBuffer();
        var pixels = rig.Read(Address, target.Bytes);
        var layerBytes = (int)(Width * Height * 4);
        for (var index = 0u; index < layers; index++)
        {
            var slice = pixels.AsSpan((int)index * layerBytes, layerBytes);
            var red = 0;
            for (var pixel = 0; pixel < slice.Length; pixel += 4)
            {
                if (slice[pixel] == 0xFF && slice[pixel + 1] == 0 && slice[pixel + 2] == 0 && slice[pixel + 3] == 0xFF)
                {
                    red++;
                }
            }

            output.WriteLine($"layers={layers} drawn={layer} layer={index} red_pixels={red}");
            Assert.Equal(index == layer ? (int)(Width * Height) : 0, red);
        }
    }

    [Fact]
    public void TheArchiveTakesTheLibraryOfAVertexProgramWritingTheLayer()
    {
        if (!RequireDevice()) return;
        var refusedBefore = MetalBinaryArchive.AddsRefused;
        var key = MetalBinaryArchive.LibraryKey(LayeredVertexSource, usesPerVertexInputs: false);
        using var archive = MetalBinaryArchive.Open(_root, Device.Value, "translator-layered", 64L << 20);
        var bytes = MetalStaticPrecompile.Store(
            archive, Device.Value, new Gen5MslShader(LayeredVertexSource, "gen5_vs", Gen5MslStage.Vertex, 0, WritesLayer: true),
            key, out var error);
        Assert.True(error is null, error);
        Assert.True(bytes > 0, "the vertex-only descriptor was not stored");
        Assert.True(archive.HasLibrary(key));
        Assert.Equal(refusedBefore, MetalBinaryArchive.AddsRefused);
    }

    [Theory]
    [InlineData("struct O { uint l [[render_target_array_index]]; };", true)]
    [InlineData("struct O { uint v [[viewport_array_index]]; };", true)]
    [InlineData("struct O { float4 p [[position]]; };", false)]
    public void TheLayerOrViewportOutputIsReadOffTheSource(string source, bool expected)
    {
        Assert.Equal(expected, MetalStaticPrecompile.WritesLayerOrViewport(source));
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Layered draws run on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
}
