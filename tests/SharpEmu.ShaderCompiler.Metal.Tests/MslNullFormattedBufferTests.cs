// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// ResourceMaterializer.PredictNullBufferFormats is process state; nothing else may materialize while it is switched.
[CollectionDefinition("MslNullFormattedBuffer", DisableParallelization = true)]
public sealed class MslNullFormattedBufferCollection;

/// <summary>
/// A null formatted V# (all zero) takes the format of its formatted sibling when the Metal backend predicts null buffer
/// formats (upstream 8c32abf9dd, MetalGpuBackend.ConfigureSharedGpuCode), and runs on the device bound as the Metal
/// host binds it: no address and a length of 0 (MetalRenderHost.BindStageStorageBuffer). Its formatted load reads zero
/// in the predicted format and its formatted store lands nowhere; the sibling is untouched.
/// </summary>
[Collection("MslNullFormattedBuffer")]
public sealed class MslNullFormattedBufferTests(ITestOutputHelper output)
{
    private const int Lanes = 4;
    private const int BoundBytes = 2048;
    private const int ResultOffset = 512;
    private const uint Identity = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    private const uint Float32 = 22;

    // v1 = lane * 4; v4 = format load of the bound V# s[8:11]; v5 = format load of the null V# s[12:15]; the format store
    // of v4 through the null V#; v5 stored to the bound buffer at 512 + lane * 4.
    private static readonly uint[] Words =
    [
        0x34020082,             // v_lshlrev_b32 v1, 2, v0
        0xE0001000, 0x80020401, // buffer_load_format_x v4, v1, s[8:11], 0 offen
        0xE0001000, 0x80030501, // buffer_load_format_x v5, v1, s[12:15], 0 offen
        0xBF8C3F70,             // s_waitcnt vmcnt(0)
        0xE0101000, 0x80030401, // buffer_store_format_x v4, v1, s[12:15], 0 offen
        0xE0701200, 0x80020501, // buffer_store_dword v5, v1, s[8:11], 0 offen offset:512
        0xBF810000,             // s_endpgm
    ];

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ANullFormattedBufferReadsZeroAndDropsItsStoresInEitherFormat(bool predict)
    {
        var shader = Compile(predict, out var nullIndex);
        if (!RequireDevice()) return;

        var bound = Enumerable.Repeat((byte)0xCC, BoundBytes).ToArray();
        for (var lane = 0; lane < Lanes; lane++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(lane * 4), BitConverter.SingleToUInt32Bits(lane + 0.5f));
        }

        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), $"{compileError}\n{shader.Source}");
        try
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bound,
                new byte[PushData.ByteSize], shader.ArgumentLayout!, Lanes, out var result, out _, out var runError,
                nullBuffer: element => element == nullIndex), runError);

            var expected = bound.ToArray();
            Array.Clear(expected, ResultOffset, Lanes * 4);
            Assert.Equal(expected, result);
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }

    private static Gen5MslShader Compile(bool predict, out int nullIndex)
    {
        var userData = new uint[16];
        userData[8] = 0x200000;
        userData[10] = BoundBytes;
        userData[11] = Identity | (Float32 << 12);
        var previous = ResourceMaterializer.PredictNullBufferFormats;
        ResourceMaterializer.PredictNullBufferFormats = predict;
        ShaderCompileRequest request;
        try
        {
            request = Gen5ComputeFixtures.RequestOrThrow(
                Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("null-formatted-buffer", Words, 8, BoundBytes)),
                ShaderStage.Compute, localSizeX: Lanes, runtimeInputs: new ResourceRuntimeInputs { UserData = userData });
        }
        finally
        {
            ResourceMaterializer.PredictNullBufferFormats = previous;
        }

        var buffers = request.Resources.Info.Buffers;
        Assert.Equal(2, buffers.Count);
        // The bound V# keeps its own format; the null one takes it (and its select) only with the prediction.
        // The bound V# is the one the program loads first.
        var bound = buffers[0].FirstUsePc < buffers[1].FirstUsePc ? 0 : 1;
        Assert.Equal(Identity, buffers[bound].DescriptorSwizzle);
        Assert.Equal(Float32, buffers[bound].DescriptorFormat);
        nullIndex = 1 - bound;
        Assert.Equal(predict ? Float32 : DescriptorConstants.InvalidFormat, buffers[nullIndex].DescriptorFormat);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        return shader!;
    }

    private bool RequireDevice()
    {
        if (MetalNative.IsAvailable) return true;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "The required gate cannot run the null formatted buffer test without a Metal device.");
        output.WriteLine("No Metal device on this host; the null formatted buffer test skipped.");
        return false;
    }
}
