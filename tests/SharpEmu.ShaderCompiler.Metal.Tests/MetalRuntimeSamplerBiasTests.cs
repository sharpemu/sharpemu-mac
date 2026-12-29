// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The S# LOD_BIAS is shader data (RuntimeSamplerBias), not program text: a title that scales its render size biases its
/// samplers by it, and a program per bias compiled every material shader again at each size (seconds of standstill).
/// </summary>
public sealed class MetalRuntimeSamplerBiasTests(ITestOutputHelper output)
{
    private const string Read = "(as_type<int>(";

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
        var source = Assert.Single(Biases.Select(bias => Compile(opcode, stage, bias).Shader.Source).Distinct());
        Assert.Equal(1, Reads(source));
        // An unbiased sampler still costs nothing: its program neither reads nor adds a bias.
        Assert.Equal(0, Reads(Compile(opcode, stage, 0).Shader.Source));
    }

    [Theory]
    [InlineData("ImageSampleLz", ShaderStage.Pixel)]
    [InlineData("ImageGather4Lz", ShaderStage.Pixel)]
    [InlineData("ImageGather4Lz", ShaderStage.Compute)]
    public void ALevelZeroAccessReadsNoBias(string opcode, ShaderStage stage) =>
        Assert.Equal(0, Reads(Compile(opcode, stage, -187).Shader.Source));

    /// <summary>One compute program reads another level of the chain for each bias the host writes: level 1 is asked for, and
    /// every texel of a level holds its number.</summary>
    [Theory]
    [InlineData("ImageSampleL")]
    [InlineData("ImageGather4L")]
    public void OneComputeProgramReadsTheLevelOfTheBoundBias(string opcode)
    {
        var (shader, request) = Compile(opcode, ShaderStage.Compute, 256, [F(.4f), F(.4f), F(1)]);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Texture execution requires the exclusive Metal device gate.");
            return;
        }

        Assert.True(MetalNative.IsAvailable, "The required gate needs a Metal device.");
        var levels = Enumerable.Range(0, 4).Select(level =>
            MemoryMarshal.AsBytes(Enumerable.Repeat((float)level, (8 >> level) * (8 >> level) * 4).ToArray().AsSpan()).ToArray()).ToArray();
        var texture = MetalNative.CreateFloatTexture(2, 8, 8, 1, 1, levels);
        var sampler = MetalNative.CreatePointSampler();
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error + shader.Source);
        foreach (var (bias, level) in new[] { (256, 2f), (-256, 0f), (512, 3f), (-0x2000, 0f), (0, 1f) })
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16], Push(request, bias),
                shader.ArgumentLayout!, 1, out var result, out error, texture, sampler), error);
            Assert.Equal(level, BitConverter.ToSingle(result));
        }
    }

    /// <summary>LOD_BIAS_SEC (word 2 bits 19:14, signed 2.4) is added to LOD_BIAS (upstream 5f2787d6b).</summary>
    [Theory]
    [InlineData(0x1FFFu, 0x1FFF)]
    [InlineData(0x2000u, -0x2000)]
    [InlineData(0x28u << 14, -384)] // -1.5
    [InlineData((0x1Fu << 14) | 0x3F00u, 240)] // 1.9375 - 1
    [InlineData(0xFFF0_0000u, 0)] // the filters above it
    public void TheBiasIsTheSumOfBothFields(uint word, int expected) =>
        Assert.Equal(expected, RuntimeSamplerBias.FixedPoint([0, 0, word, 0]));

    private static int Reads(string source) => source.Split(Read).Length - 1;

    private static uint F(float value) => BitConverter.SingleToUInt32Bits(value);

    private static uint[] Sampler(int bias) => [0, 0, (uint)bias & 0x3FFF, 0];

    // The push data the fixture's kernel reads its shader data from, with the bias of the bound S# as the host writes it.
    private static byte[] Push(ShaderCompileRequest request, int bias)
    {
        var layout = request.Bindings;
        Assert.True(layout.UsesPushData);
        var data = new uint[layout.ShaderDataDwordCount];
        Assert.True(RuntimeSamplerBias.TryWrite(data, layout, [Sampler(bias)]));
        var push = new byte[PushData.ByteSize];
        Buffer.BlockCopy(data, 0, push, (int)layout.PushDataStartDword * 4, data.Length * 4);
        return push;
    }

    private static (Gen5MslShader Shader, ShaderCompileRequest Request) Compile(string opcode, ShaderStage stage, int bias, uint[]? address = null)
    {
        ShaderCompileRequest? compiled = null;
        Assert.True(Gen5ImageFixtures.TryCompile(opcode, Gen5ImageFixtures.ImageType2D, out var shader, out var error, stage: stage,
            dmask: opcode.StartsWith("ImageGather4", StringComparison.Ordinal) ? 1u : 0xF, addressValues: address,
            storeResults: address is not null, samplerWords: Sampler(bias),
            inspect: (request, _) =>
            {
                Assert.Equal(bias != 0 ? 1 : 0, Assert.Single(request.Resources.Info.Samplers).LodBias);
                Assert.Equal(bias != 0 ? 1u : 0u, request.Bindings.SamplerBiasCount);
                compiled = request;
            }), error);
        return (shader!, compiled!);
    }
}
