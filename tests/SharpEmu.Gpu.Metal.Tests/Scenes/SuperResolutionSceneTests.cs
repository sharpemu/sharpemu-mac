// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Upscaling;
using SharpEmu.Libs.VideoOut.Upscaling;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A PSSR request as the guest submits it: a SuperResolutionPacket in its command buffer, naming its
/// colour, depth, motion-vector and output images by T#. The interpreter hands it to the Metal render
/// host, which upscales the colour into the output image in stream order; the guest's read of the
/// output afterwards sees the upscaled image, which it can only when the cache took the output as
/// GPU-written (otherwise the read returns the bytes the scene left in guest memory).
/// </summary>
public sealed class SuperResolutionSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    // GFX10 IMG_FORMAT codes.
    private const uint Float32 = 22;
    private const uint Float16x2 = 29;
    private const uint Float16x4 = 71;
    private const uint Render = 64;
    private const uint Out = 128;
    private const ushort SentinelHalf = 0xBC00; // -1.0

    [Theory]
    [InlineData("MetalFxTemporal", "Temporal")]
    [InlineData("Basic", "JitterCompensated")]
    public void APssrPacketInTheStreamUpscalesTheColourIntoTheOutputImage(string backendName, string expectedName)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.SuperResolutionBackendChoice = Enum.Parse<SuperResolutionBackend>(backendName);

        // Colour: red = u, green = v of the render image; depth 0.5; zero motion.
        var color = new byte[Render * Render * 8];
        for (var y = 0; y < Render; y++)
        {
            for (var x = 0; x < Render; x++)
            {
                var at = (int)((y * Render + x) * 8);
                BinaryPrimitives.WriteHalfLittleEndian(color.AsSpan(at), (Half)((x + 0.5f) / Render));
                BinaryPrimitives.WriteHalfLittleEndian(color.AsSpan(at + 2), (Half)((y + 0.5f) / Render));
                BinaryPrimitives.WriteHalfLittleEndian(color.AsSpan(at + 4), (Half)0.25f);
                BinaryPrimitives.WriteHalfLittleEndian(color.AsSpan(at + 6), (Half)1f);
            }
        }

        var depth = new byte[Render * Render * 4];
        for (var at = 0; at < depth.Length; at += 4)
        {
            BinaryPrimitives.WriteSingleLittleEndian(depth.AsSpan(at), 0.5f);
        }

        var stale = new byte[Out * Out * 8];
        for (var at = 0; at < stale.Length; at += 2)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(stale.AsSpan(at), SentinelHalf);
        }

        var colorAddress = rig.LinearImage(Render, Render, 8, color);
        var depthAddress = rig.LinearImage(Render, Render, 4, depth);
        var motionAddress = rig.LinearImage(Render, Render, 4, new byte[Render * Render * 4]);
        var outputAddress = rig.LinearImage(Out, Out, 8, stale);

        var textures = new uint[SuperResolutionPacket.TextureCount * SuperResolutionPacket.TextureDwords];
        void Slot(SuperResolutionInput input, uint[] words) => words.CopyTo(textures, (int)input * SuperResolutionPacket.TextureDwords);
        Slot(SuperResolutionInput.OutputColor, Descriptors.Texture(outputAddress, Float16x4, Out, Out));
        Slot(SuperResolutionInput.Color, Descriptors.Texture(colorAddress, Float16x4, Render, Render));
        Slot(SuperResolutionInput.MotionVectors, Descriptors.Texture(motionAddress, Float16x2, Render, Render));
        Slot(SuperResolutionInput.Depth, Descriptors.Texture(depthAddress, Float32, Render, Render));
        var mask = (1u << (int)SuperResolutionInput.OutputColor) | (1u << (int)SuperResolutionInput.Color) |
            (1u << (int)SuperResolutionInput.MotionVectors) | (1u << (int)SuperResolutionInput.Depth);
        var parameters = new byte[SuperResolutionPacket.ParameterBytes];
        void Put(int offset, uint value) =>
            BinaryPrimitives.WriteUInt32LittleEndian(parameters.AsSpan(offset - SuperResolutionPacket.ParameterOffset), value);
        Put(0xF0, Render);
        Put(0xF4, Render);
        Put(0x100, BitConverter.SingleToUInt32Bits(0.25f));
        Put(0x104, BitConverter.SingleToUInt32Bits(-0.25f));
        var packet = new uint[SuperResolutionPacket.Dwords];
        SuperResolutionPacket.Write(packet, 3, Out, Out, mask, false, textures, parameters);
        rig.Submit(packet);

        var upscaler = rig.Host.SuperResolution;
        Assert.NotNull(upscaler);
        var expected = Enum.Parse<MetalSuperResolutionPath>(expectedName);
        Assert.Equal(1, upscaler!.PathCount(expected));
        Assert.Equal(0, rig.Host.SuperResolutionRefusals);
        var result = rig.ReadImage(outputAddress, Out, Out, 8);
        double worst = 0;
        for (var y = 0; y < Out; y++)
        {
            for (var x = 0; x < Out; x++)
            {
                var at = (int)((y * Out + x) * 8);
                Assert.NotEqual(SentinelHalf, BinaryPrimitives.ReadUInt16LittleEndian(result.AsSpan(at)));
                if (x < 4 || y < 4 || x >= Out - 4 || y >= Out - 4)
                {
                    continue;
                }

                // The upscaled gradient: output pixel centre (x + 0.5) / 128 of the image, in both axes.
                var red = (float)BinaryPrimitives.ReadHalfLittleEndian(result.AsSpan(at));
                var green = (float)BinaryPrimitives.ReadHalfLittleEndian(result.AsSpan(at + 2));
                worst = Math.Max(worst, Math.Max(Math.Abs(red - (x + 0.5) / Out), Math.Abs(green - (y + 0.5) / Out)));
            }
        }

        Output.WriteLine($"{backendName}: worst gradient error {worst:F4}; {upscaler.Report()}");
        Assert.True(worst < 0.03, $"the output is not the upscaled colour (worst error {worst:F4})");
    }
}
