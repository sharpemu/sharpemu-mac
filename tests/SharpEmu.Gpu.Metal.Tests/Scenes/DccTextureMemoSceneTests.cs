// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A texture whose T# names DCC metadata, sampled again and again (SHARPEMU_METAL_V2_DCC_TEXTURE_MEMO): it is answered from the
/// texture memo, and a clear the guest writes into the metadata shows in the first draw after it all the same.
/// </summary>
public sealed class DccTextureMemoSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Rgba8 = 56;
    private const uint Size = 128;
    private const uint Width = 16;
    private const uint RenderTargetTiles = 27; // 64KB_R_X
    private const int TextureBytes = 0x10000;
    private const int MetadataBytes = 0x1000;
    private const uint Red = 0xFF0000FF;

    private readonly struct Switch : IDisposable
    {
        private readonly int _saved = LiveSwitches.DccTextureMemo.Value;

        public Switch(int value) => LiveSwitches.DccTextureMemo.SetNow(value);

        public void Dispose() => LiveSwitches.DccTextureMemo.SetNow(_saved);
    }

    private static readonly SceneVertex[] Quad =
    [
        SceneVertex.At(-1, -1, 0.5f, 0, 1, 0, 1), SceneVertex.At(1, -1, 0.5f, 1, 1, 0, 1),
        SceneVertex.At(-1, 1, 0.5f, 0, 0, 0, 1), SceneVertex.At(-1, 1, 0.5f, 0, 0, 0, 1),
        SceneVertex.At(1, -1, 0.5f, 1, 1, 0, 1), SceneVertex.At(1, 1, 0.5f, 1, 0, 0, 1),
    ];

    // The red of each of eight stripes, in two submissions, the metadata cleared by the guest between them; how many draws
    // were replayed and how often the metadata of a memoised binding was scanned.
    private (float[] Red, long Replays, long Scans)? Render(bool memo, bool replay, bool compressed)
    {
        using var switched = new Switch(memo ? 1 : 0);
        using var rig = CreateRig();
        if (rig is null) return null;
        rig.Host.DrawReplayEnabled = replay;
        var texture = rig.Memory.Allocate(TextureBytes, 0x10000);
        rig.Memory.Write<uint>(texture, Enumerable.Repeat(Red, TextureBytes / 4).ToArray());
        var metadata = rig.Memory.Allocate(MetadataBytes, 0x10000);
        rig.Memory.Write(metadata, Enumerable.Repeat((byte)0xFF, MetadataBytes).ToArray());
        var words = Descriptors.Texture(texture, Rgba8, Size, Size, tileMode: RenderTargetTiles);
        if (compressed)
        {
            var shifted = metadata >> 8;
            words[6] = (1u << 21) | ((uint)(shifted & 0xFF) << 24);
            words[7] = (uint)(shifted >> 8);
        }

        var target = rig.ColorTarget(Width, Width, 16, 0xFF);
        var state = new SceneState(Width, Width).ColorTarget(0, target, Width, Width, format: 14, numberType: 7);
        for (var submission = 0; submission < 2; submission++)
        {
            var pm4 = new ScenePm4();
            for (var stripe = submission * 4; stripe < (submission * 4) + 4; stripe++)
            {
                state.ScreenScissor(stripe * 2, 0, (stripe * 2) + 2, (int)Width);
                rig.DrawMesh(pm4, state, Quad, ScenePrograms.SampledTexture, [.. words, .. Descriptors.Sampler()]);
            }

            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            if (submission == 0) rig.WriteGuest(metadata, new byte[MetadataBytes]);
        }

        var pixels = MemoryMarshal.Cast<byte, float>(rig.ReadImage(target, Width, Width, 16)).ToArray();
        float[] red = [.. Enumerable.Range(0, 8).Select(stripe => pixels[((8 * (int)Width) + (stripe * 2)) * 4])];
        Output.WriteLine($"memo={memo} replay={replay} compressed={compressed}: {string.Join(" ", red)} " +
            $"replays={rig.Host.ReplayCounts.Draws} scans={rig.Host.TextureMemoDccScans}");
        return (red, rig.Host.ReplayCounts.Draws, rig.Host.TextureMemoDccScans);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void AClearWrittenIntoTheMetadataShowsInTheNextDraw(bool memo, bool replay)
    {
        if (Render(memo, replay, compressed: true) is not { } seen) return;
        Assert.Equal([1f, 1f, 1f, 1f, 0f, 0f, 0f, 0f], seen.Red);
        Assert.Equal(memo, seen.Scans >= 4);
        // A replay would bind the texture without the scan.
        Assert.Equal(0, seen.Replays);
    }

    // The same draws without metadata: replayed, so it is the metadata that keeps those above from it.
    [Fact]
    public void ATextureWithoutMetadataIsReplayed()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_DRAW_REPLAY") == "0") return;
        if (Render(memo: true, replay: true, compressed: false) is not { } seen) return;
        Assert.Equal([1f, 1f, 1f, 1f, 1f, 1f, 1f, 1f], seen.Red);
        Assert.Equal(0, seen.Scans);
        Assert.True(seen.Replays > 0);
    }
}
