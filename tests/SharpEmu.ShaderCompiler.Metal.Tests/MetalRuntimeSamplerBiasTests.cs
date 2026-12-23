// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The S# LOD_BIAS is shader data (RuntimeSamplerBias), not program text: a title that scales its render size biases its
/// samplers by it, and a program per bias compiled every material shader again at each size (seconds of standstill).
/// </summary>
public sealed class MetalRuntimeSamplerBiasTests
{
    // LOD_BIAS of 1/256, the biases a dynamic resolution stepped through (-187/256, -211/256), and both ends of the field.
    private static readonly int[] Biases = [1, -187, -211, 0x1FFF, -0x2000];

    public static TheoryData<string, ShaderStage> Biased => new()
    {
        { "ImageSample", ShaderStage.Pixel },
        { "ImageSampleB", ShaderStage.Pixel },
        { "ImageSampleL", ShaderStage.Pixel },
        { "ImageSampleL", ShaderStage.Compute },
        { "ImageSampleD", ShaderStage.Pixel },
        { "ImageGather4L", ShaderStage.Pixel },
        { "ImageGather4L", ShaderStage.Compute },
    };

    [Theory]
    [MemberData(nameof(Biased))]
    public void EveryBiasTranslatesToOneProgram(string opcode, ShaderStage stage)
    {
        var sources = Biases.Select(bias => Compile(opcode, stage, bias)).Distinct().ToArray();
        var source = Assert.Single(sources);
        Assert.Contains("as_type<float>(", source);
        // An unbiased sampler still costs nothing: its program neither reads nor adds a bias.
        var plain = Compile(opcode, stage, 0);
        Assert.NotEqual(source, plain);
        Assert.Equal(source.Split("as_type<float>(").Length - 1, plain.Split("as_type<float>(").Length);
    }

    [Theory]
    [InlineData("ImageSampleLz", ShaderStage.Pixel)]
    [InlineData("ImageGather4Lz", ShaderStage.Pixel)]
    [InlineData("ImageGather4Lz", ShaderStage.Compute)]
    public void ALevelZeroAccessReadsNoBias(string opcode, ShaderStage stage)
    {
        var plain = Compile(opcode, stage, 0);
        Assert.Equal(plain.Split("as_type<float>(").Length, Compile(opcode, stage, -187).Split("as_type<float>(").Length);
    }

    private static string Compile(string opcode, ShaderStage stage, int bias)
    {
        Assert.True(Gen5ImageFixtures.TryCompile(opcode, Gen5ImageFixtures.ImageType2D, out var shader, out var error, stage: stage,
            dmask: opcode.StartsWith("ImageGather4", StringComparison.Ordinal) ? 1u : 0xF,
            samplerWords: [0, 0, (uint)bias & 0x3FFF, 0],
            inspect: (request, snapshot) =>
            {
                Assert.Equal(bias != 0, Assert.Single(request.Resources.Info.Samplers).LodBiased);
                Assert.Equal(bias != 0 ? 1u : 0u, request.Bindings.SamplerBiasCount);
                var data = new uint[request.Bindings.ShaderDataDwordCount];
                Assert.True(RuntimeSamplerBias.TryWrite(data, request.Bindings, snapshot.Samplers));
                if (bias != 0)
                {
                    Assert.Equal(bias / 256.0f, BitConverter.UInt32BitsToSingle(data[request.Bindings.SamplerBiasesDword]));
                }
            }), error);
        return shader!.Source;
    }
}
