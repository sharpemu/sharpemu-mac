// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Upscaling;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Psml;
using SharpEmu.Logging;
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
    // A PS5-mode plan: the scaler outputs 96x96, which is expanded to the guest's 128x128.
    [InlineData("MetalFxTemporal", "Temporal", 96u)]
    [InlineData("MetalFxSpatial", "Spatial", 96u)]
    public void APssrPacketInTheStreamUpscalesTheColourIntoTheOutputImage(string backendName, string expectedName, uint planned = 0)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.SuperResolutionBackendChoice = Enum.Parse<SuperResolutionBackend>(backendName);
        rig.Host.SuperResolutionPlanSource = () => planned == 0 ? null : new SuperResolutionPlan(Render, Render, planned, planned);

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

    // The MFSR2 form of a request has neither the flag nor a projection to say which way its depth runs. The game's own
    // draws say it, those that fill a depth buffer of that size: not its shadow maps, and not what only tests.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARequestWithoutADepthDirectionTakesTheOneTheGameDrawsWith(bool nearerIsGreater)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.SuperResolutionBackendChoice = SuperResolutionBackend.MetalFxTemporal;
        var scene = new DepthRig(rig, Render, Render, zFormat: 3);
        var shadow = new DepthRig(rig, Out, Out, zFormat: 3);
        var (scenes, others) = nearerIsGreater ? (CompareFunc.GreaterEqual, CompareFunc.Less) : (CompareFunc.LessEqual, CompareFunc.Greater);
        void Draw()
        {
            var pm4 = new ScenePm4();
            for (var again = 0; again < 3; again++)
            {
                rig.DrawMesh(pm4, shadow.State().DepthControl(true, true, others), shadow.Full(0.5f, 1, 1, 1));
                rig.DrawMesh(pm4, scene.State().DepthControl(true, false, others), scene.Full(0.5f, 1, 1, 1));
            }

            rig.DrawMesh(pm4, scene.State().DepthControl(true, true, scenes), scene.Full(0.5f, 1, 1, 1));
            rig.Submit(pm4);
        }

        bool Reversed() => rig.Host.SuperResolution!.LastTemporal!.Value.DepthReversed;
        Draw();
        SubmitPssr(rig, 3);
        Assert.False(Reversed()); // the size to look for is not known before the first request
        Draw();
        SubmitPssr(rig, 3);
        Assert.Equal(nearerIsGreater, Reversed());
        SubmitPssr(rig, 3);
        Assert.Equal(nearerIsGreater, Reversed()); // nothing drawn since: what was known stays
    }

    // The two ways a capture reaches the Metal dump (MetalSuperResolutionCapture) in the process that runs the
    // dispatches: F10 in the game window (RequestCaptureFromWindow: any context, four dispatches) and the guest's
    // scePsmlMfsrRequestCapture, which the split's guest process relays (RequestCaptureForContext). Each captured
    // dispatch writes <frame>-<input>.bin + .json for every input and the output; the capture then reads as finished
    // and a second request is accepted.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ACaptureRequestReachesTheMetalDumpAndFinishes(bool fromWindow)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.SuperResolutionBackendChoice = SuperResolutionBackend.Basic;
        const uint contextId = 3;
        var wasPro = ConsoleHardware.IsPro;
        var previousCapture = Environment.GetEnvironmentVariable("SHARPEMU_PSSR_CAPTURE");
        var captures = SharpEmuPaths.LogsPath("pssr-captures");
        var before = Directory.Exists(captures) ? Directory.GetDirectories(captures).ToHashSet() : [];
        var created = new List<string>();
        try
        {
            ConsoleHardware.Configure(true);
            Environment.SetEnvironmentVariable("SHARPEMU_PSSR_CAPTURE", "1");
            Assert.True(PsmlExports.CaptureEnabled);
            var dispatches = 1;
            if (fromWindow)
            {
                PsmlExports.RequestCaptureFromWindow();
                dispatches = 4;
            }
            else
            {
                Assert.Equal(0, PsmlExports.RequestCaptureForContext(contextId, 1));
            }

            Assert.Equal(!fromWindow, PsmlExports.IsCaptureInProgressForContext(contextId));
            for (var dispatch = 0; dispatch < dispatches; dispatch++)
            {
                SubmitPssr(rig, contextId);
            }

            created.AddRange(Directory.GetDirectories(captures).Where(directory => !before.Contains(directory)));
            var directory = Assert.Single(created);
            foreach (var input in new[] { "Color", "Depth", "MotionVectors", "OutputColor" })
            {
                var frames = Directory.GetFiles(directory, $"frame-*-{input}.bin");
                Assert.Equal(dispatches, frames.Length);
                foreach (var frame in frames)
                {
                    var manifest = File.ReadAllText(Path.ChangeExtension(frame, ".json"));
                    Assert.Contains("\"Width\":", manifest);
                    Assert.Contains("\"BytesPerPixel\":", manifest);
                    Assert.True(new FileInfo(frame).Length > 0, $"{frame} is empty");
                }
            }

            var output = File.ReadAllText(Directory.GetFiles(directory, "frame-*-OutputColor.json")[0]);
            Assert.Contains($"\"Width\":{Out},\"Height\":{Out}", output);
            Output.WriteLine($"{(fromWindow ? "F10" : "relayed export")}: {Directory.GetFiles(directory).Length} files in {directory}");

            // Finished: nothing pending, and the next request is taken (and used up, so no capture is left behind).
            Assert.False(PsmlExports.IsCaptureInProgressForContext(contextId));
            Assert.Equal(0, PsmlExports.RequestCaptureForContext(contextId, 1));
            SubmitPssr(rig, contextId);
            created.AddRange(Directory.GetDirectories(captures).Where(other => !before.Contains(other) && !created.Contains(other)));
            Assert.False(PsmlExports.IsCaptureInProgressForContext(contextId));
        }
        finally
        {
            ConsoleHardware.Configure(wasPro);
            Environment.SetEnvironmentVariable("SHARPEMU_PSSR_CAPTURE", previousCapture);
            foreach (var directory in created)
            {
                Directory.Delete(directory, recursive: true);
            }
        }
    }

    // One PSSR packet: a 64x64 colour, depth and motion upscaled into a 128x128 output.
    private static void SubmitPssr(SceneRig rig, uint contextId)
    {
        var colorAddress = rig.LinearImage(Render, Render, 8, new byte[Render * Render * 8]);
        var depthAddress = rig.LinearImage(Render, Render, 4, new byte[Render * Render * 4]);
        var motionAddress = rig.LinearImage(Render, Render, 4, new byte[Render * Render * 4]);
        var outputAddress = rig.LinearImage(Out, Out, 8, new byte[Out * Out * 8]);
        var textures = new uint[SuperResolutionPacket.TextureCount * SuperResolutionPacket.TextureDwords];
        void Slot(SuperResolutionInput input, uint[] words) => words.CopyTo(textures, (int)input * SuperResolutionPacket.TextureDwords);
        Slot(SuperResolutionInput.OutputColor, Descriptors.Texture(outputAddress, Float16x4, Out, Out));
        Slot(SuperResolutionInput.Color, Descriptors.Texture(colorAddress, Float16x4, Render, Render));
        Slot(SuperResolutionInput.MotionVectors, Descriptors.Texture(motionAddress, Float16x2, Render, Render));
        Slot(SuperResolutionInput.Depth, Descriptors.Texture(depthAddress, Float32, Render, Render));
        var mask = (1u << (int)SuperResolutionInput.OutputColor) | (1u << (int)SuperResolutionInput.Color) |
            (1u << (int)SuperResolutionInput.MotionVectors) | (1u << (int)SuperResolutionInput.Depth);
        var parameters = new byte[SuperResolutionPacket.ParameterBytes];
        BinaryPrimitives.WriteUInt32LittleEndian(parameters.AsSpan(0xF0 - SuperResolutionPacket.ParameterOffset), Render);
        BinaryPrimitives.WriteUInt32LittleEndian(parameters.AsSpan(0xF4 - SuperResolutionPacket.ParameterOffset), Render);
        var packet = new uint[SuperResolutionPacket.Dwords];
        SuperResolutionPacket.Write(packet, contextId, Out, Out, mask, false, textures, parameters);
        rig.Submit(packet);
    }
}
