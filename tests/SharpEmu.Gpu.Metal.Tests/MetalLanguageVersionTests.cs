// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.ShaderCompiler.Metal;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The MSL version a translated program compiles under (Gen5MslShader.LanguageVersionOf): the older one, whose texture types
/// cost the front end a third, unless the program needs more, which is found in its source or by its compile failing.
/// </summary>
public sealed class MetalLanguageVersionTests
{
    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    private const string Head = "#include <metal_stdlib>\nusing namespace metal;\n";

    private const string Textured = Head +
        "struct Resources { array<texture2d<float>, 2> t [[id(0)]]; sampler s [[id(2)]]; };\n" +
        "fragment float4 f(constant Resources& r [[buffer(0)]]) { return r.t[1].sample(r.s, float2(0.5f)); }\n";

    private const string Fenced = Head +
        "kernel void f(device uint* a [[buffer(0)]]) { a[0] = 1u; atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); a[1] = a[0]; }\n";

    // 3.2 as well, and nothing the translator writes: only its compile tells.
    private const string Coherent = Head + "kernel void f(coherent(device) device uint* a [[buffer(0)]]) { a[0] = a[1]; }\n";

    [Fact]
    public void AProgramCompilesUnderTheOldestVersionItsSourceAllows()
    {
        Assert.Equal((nuint)((3 << 16) | 1), Gen5MslShader.LanguageVersionOf(Textured, usesPerVertexInputs: false));
        Assert.Equal((nuint)((3 << 16) | 2), Gen5MslShader.LanguageVersionOf(Fenced, usesPerVertexInputs: false));
        Assert.Equal((nuint)(4 << 16), Gen5MslShader.LanguageVersionOf(Textured, usesPerVertexInputs: true));
    }

    [Theory]
    [InlineData(Textured)]
    [InlineData(Fenced)]
    [InlineData(Coherent)]
    public void ALibraryIsMadeWhateverVersionTheProgramNeeds(string source)
    {
        if (Device.Value == 0)
        {
            return;
        }

        var library = MetalRenderHost.TryCompileLibrary(Device.Value, source, usesPerVertexInputs: false, out var error);
        Assert.True(library != 0, error);
        MetalNative.SendVoid(library, MetalNative.Selector("release"));
    }

    [Fact]
    public void AProgramThatCompilesUnderNoVersionSaysWhy()
    {
        if (Device.Value == 0)
        {
            return;
        }

        Assert.Equal(0, MetalRenderHost.TryCompileLibrary(Device.Value, Head + "kernel void f() { missing(); }", usesPerVertexInputs: false, out var error));
        Assert.Contains("missing", error);
    }
}
