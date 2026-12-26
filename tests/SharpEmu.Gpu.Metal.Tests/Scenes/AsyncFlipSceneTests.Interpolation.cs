// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Diagnostics;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Upscaling;
using SharpEmu.Libs.VideoOut.Upscaling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// SHARPEMU_FRAME_INTERPOLATION through the whole stack: PSSR requests and flips in the guest's stream, and what the
// presenter is handed for each flip.
public sealed partial class AsyncFlipSceneTests
{
    private const uint PssrRender = 64;

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void AnUpscaledFrameIsPublishedWithTheOneBeforeIt(bool asyncFlip, bool intoDisplayBuffer)
    {
        using var session = OpenInterpolating(asyncFlip, refreshRate: 60);
        if (session is null) return;
        const int frames = 5;
        var pssr = PssrPacket(session, intoDisplayBuffer, withCamera: true);
        for (var frame = 0; frame < frames; frame++)
        {
            SubmitFrame(session, pssr, frame, hudOnly: intoDisplayBuffer);
        }

        var published = session.Target.Frames;
        var generated = session.Target.Generated;
        Assert.Equal(frames, published.Count);
        // The first flip has no frame rate yet and the second no frame before it.
        Assert.Equal([false, false, true, true, true], generated.Select(bytes => bytes is not null));
        Assert.Equal(frames - 2, session.Rig.Host.InterpolatedFrames);
        Assert.Equal(1, session.Rig.Host.InterpolationRefusals(MetalInterpolationRefusal.FrameRate));
        Assert.Equal(1, session.Rig.Host.InterpolationRefusals(MetalInterpolationRefusal.FirstFrame));
        for (var frame = 2; frame < frames; frame++)
        {
            // Nothing moves, so every texel lies between its two neighbours, in the flip's own channel order.
            for (var at = 0; at < DisplayBytes; at++)
            {
                var (before, after) = (published[frame - 1].Bytes[at], published[frame].Bytes[at]);
                var value = generated[frame]![at];
                Assert.True(value >= Math.Min(before, after) - 6 && value <= Math.Max(before, after) + 6,
                    $"flip {frame} byte {at}: {value}, between {before} and {after}");
            }
        }

        AssertEveryFlipCompletedOnceInOrder(session, frames);
    }

    [Fact]
    public void AFlipWithoutItsInputsIsPublishedAloneAndTheReasonIsCounted()
    {
        using var session = OpenInterpolating(asyncFlip: true, refreshRate: 60);
        if (session is null) return;
        var host = session.Rig.Host;
        for (var frame = 0; frame < 3; frame++) SubmitFrame(session, null, frame, hudOnly: false);
        Assert.Equal(3, host.InterpolationRefusals(MetalInterpolationRefusal.NoUpscale));

        var noCamera = PssrPacket(session, intoDisplayBuffer: false, withCamera: false);
        SubmitFrame(session, noCamera, 3, hudOnly: false);
        Assert.Equal(1, host.InterpolationRefusals(MetalInterpolationRefusal.NoCamera));

        var pssr = PssrPacket(session, intoDisplayBuffer: false, withCamera: true);
        session.Rig.Submit(pssr);
        SubmitFrame(session, pssr, 4, hudOnly: false);
        Assert.Equal(1, host.InterpolationRefusals(MetalInterpolationRefusal.SeveralUpscales));

        host.InterpolationRefreshRate = () => 30;
        for (var frame = 5; frame < 8; frame++) SubmitFrame(session, pssr, frame, hudOnly: false);
        Assert.Equal(3, host.InterpolationRefusals(MetalInterpolationRefusal.FrameRate));

        Assert.Equal(0, host.InterpolatedFrames);
        Assert.Equal(8, session.Target.Generated.Count);
        Assert.All(session.Target.Generated, Assert.Null);
    }

    // The upscaler lets its textures go after a while without an upscale; the inputs waiting for a flip that shows a
    // buffer name those textures.
    [Fact]
    public void AnUpscaleLeftWaitingByFlipsWithoutABufferIsForgottenWithTheUpscaler()
    {
        using var session = OpenInterpolating(asyncFlip: true, refreshRate: 60);
        if (session is null) return;
        var pssr = PssrPacket(session, intoDisplayBuffer: false, withCamera: true);
        for (var frame = 0; frame < 3; frame++) SubmitFrame(session, pssr, frame, hudOnly: false);
        Assert.Equal(1, session.Rig.Host.InterpolatedFrames);
        session.Rig.Submit(pssr);
        var pm4 = new ScenePm4();
        for (var flip = 0; flip <= MetalSuperResolution.IdleFramesBeforeRelease; flip++) Flip(pm4, -1, 100 + flip);
        session.Rig.Submit(pm4);
        Assert.False(session.Rig.Host.SuperResolution!.HoldsResources);
        SubmitFrame(session, null, 3, hudOnly: false);
        Assert.Null(session.Target.Generated[^1]);
        Assert.Equal(1, session.Rig.Host.InterpolationRefusals(MetalInterpolationRefusal.NoUpscale));
        for (var frame = 4; frame < 6; frame++) SubmitFrame(session, pssr, frame, hudOnly: false);
        Assert.Equal(2, session.Rig.Host.InterpolatedFrames);
    }

    [Fact]
    public void WithoutTheSwitchNothingIsGenerated()
    {
        using var session = OpenInterpolating(asyncFlip: true, refreshRate: 60);
        if (session is null) return;
        session.Rig.Host.FrameInterpolation = false;
        var pssr = PssrPacket(session, intoDisplayBuffer: false, withCamera: true);
        for (var frame = 0; frame < 4; frame++) SubmitFrame(session, pssr, frame, hudOnly: false);
        Assert.All(session.Target.Generated, Assert.Null);
        Assert.All(Enum.GetValues<MetalInterpolationRefusal>(), refusal => Assert.Equal(0, session.Rig.Host.InterpolationRefusals(refusal)));
    }

    // A game at 30 frames per second.
    private Session? OpenInterpolating(bool asyncFlip, int refreshRate)
    {
        var session = Open(asyncFlip);
        if (session is null) return null;
        var host = session.Rig.Host;
        host.SuperResolutionBackendChoice = SuperResolutionBackend.MetalFxTemporal;
        host.FrameInterpolation = true;
        host.InterpolationRefreshRate = () => refreshRate;
        long now = Stopwatch.Frequency;
        host.InterpolationClock = () => now += Stopwatch.Frequency / 30;
        return session;
    }

    // The upscale, then a quad (over the whole buffer, or only a part of it as a HUD would be), then the flip.
    private static void SubmitFrame(Session session, uint[]? pssr, int frame, bool hudOnly)
    {
        if (pssr is not null) session.Rig.Submit(pssr);
        var state = new SceneState(Side, Side).ColorTarget(0, session.Display, Side, Side, format: 10, tileMode: 27);
        var pm4 = new ScenePm4();
        var (r, g, b) = Shade(frame);
        if (!hudOnly || frame == 0)
        {
            session.Rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, r / 255f, g / 255f, b / 255f));
        }

        Flip(pm4, 0, frame + 1);
        session.Rig.Submit(pm4);
    }

    // A grey 64x64 image with depth and no motion, upscaled to the display's size.
    private static uint[] PssrPacket(Session session, bool intoDisplayBuffer, bool withCamera)
    {
        const uint float32 = 22, float16x2 = 29, unorm8x4 = 56;
        var rig = session.Rig;
        var color = new byte[PssrRender * PssrRender * 4];
        Array.Fill(color, (byte)0x80);
        var depth = new byte[PssrRender * PssrRender * 4];
        for (var at = 0; at < depth.Length; at += 4) BinaryPrimitives.WriteSingleLittleEndian(depth.AsSpan(at), 0.5f);
        var textures = new uint[SuperResolutionPacket.TextureCount * SuperResolutionPacket.TextureDwords];
        void Slot(SuperResolutionInput input, uint[] words) => words.CopyTo(textures, (int)input * SuperResolutionPacket.TextureDwords);
        Slot(SuperResolutionInput.OutputColor, intoDisplayBuffer
            ? Descriptors.Texture(session.Display, unorm8x4, Side, Side, tileMode: 27)
            : Descriptors.Texture(rig.LinearImage(Side, Side, 4, new byte[DisplayBytes]), unorm8x4, Side, Side));
        Slot(SuperResolutionInput.Color, Descriptors.Texture(rig.LinearImage(PssrRender, PssrRender, 4, color), unorm8x4, PssrRender, PssrRender));
        Slot(SuperResolutionInput.MotionVectors, Descriptors.Texture(
            rig.LinearImage(PssrRender, PssrRender, 4, new byte[PssrRender * PssrRender * 4]), float16x2, PssrRender, PssrRender));
        Slot(SuperResolutionInput.Depth, Descriptors.Texture(rig.LinearImage(PssrRender, PssrRender, 4, depth), float32, PssrRender, PssrRender));
        var mask = (1u << (int)SuperResolutionInput.OutputColor) | (1u << (int)SuperResolutionInput.Color) |
            (1u << (int)SuperResolutionInput.MotionVectors) | (1u << (int)SuperResolutionInput.Depth);
        var parameters = new byte[SuperResolutionPacket.ParameterBytes];
        void Put(int offset, uint value) =>
            BinaryPrimitives.WriteUInt32LittleEndian(parameters.AsSpan(offset - SuperResolutionPacket.ParameterOffset), value);
        void PutSingle(int offset, float value) => Put(offset, BitConverter.SingleToUInt32Bits(value));
        Put(0xF0, PssrRender);
        Put(0xF4, PssrRender);
        if (withCamera)
        {
            PutSingle(0x6C, 1.5f);              // projection (0,0) and (1,1): cotangents of the half angles
            PutSingle(0x6C + 5 * 4, 1.5f);
            PutSingle(0x6C + 11 * 4, 1f);
            PutSingle(0x6C + 14 * 4, 0.1f);
            PutSingle(0xE8, 0.1f);
            PutSingle(0xEC, 1000f);
        }

        var packet = new uint[SuperResolutionPacket.Dwords];
        SuperResolutionPacket.Write(packet, 3, Side, Side, mask, false, textures, parameters);
        return packet;
    }
}
