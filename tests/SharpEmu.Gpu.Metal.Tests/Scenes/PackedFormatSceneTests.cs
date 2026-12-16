// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Where each channel of the packed 16-bit formats lands (upstream ae261989d: 5_6_5 is R5G6B5UnormPack16, 5_5_5_1
/// A1R5G5B5UnormPack16, 1_5_5_5 R5G5B5A1UnormPack16, 4_4_4_4 R4G4B4A4UnormPack16, each with GuestPixelFormats.HostComponentOrder;
/// upstream's PackedTargetsBlendGuestRedIntoTheLowFiveBits): X in the low field, then Y, Z and W towards the top bit. Each
/// format is rendered one channel at a time and its guest bytes read, and uploaded one field at a time and sampled, so a
/// swizzle Metal applies twice or not at all shows. The alternate order of 8_8_8_8 SNORM (an exchange in the export
/// mapping on R8G8B8A8Snorm) is checked the same way.
/// </summary>
public sealed class PackedFormatSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Width = 4;

    // CB_COLOR_INFO FORMAT (ChannelLayout), IMG_FORMAT (GuestPixelFormat), and the field widths from the low bit: X, Y, Z, W.
    public static IEnumerable<object[]> Formats() =>
    [
        [16u, 133u, new[] { 5, 6, 5, 0 }],
        [17u, 134u, new[] { 5, 5, 5, 1 }],
        [18u, 135u, new[] { 1, 5, 5, 5 }],
        [19u, 136u, new[] { 4, 4, 4, 4 }],
    ];

    private static ushort FieldMask(int[] widths, int channel)
    {
        var shift = 0;
        for (var index = 0; index < channel; index++)
        {
            shift += widths[index];
        }

        return (ushort)(((1 << widths[channel]) - 1) << shift);
    }

    [Theory]
    [MemberData(nameof(Formats))]
    public void RenderingOneChannelSetsItsGuestField(uint layout, uint imageFormat, int[] widths)
    {
        _ = imageFormat;
        using var rig = CreateRig();
        if (rig is null) return;
        var targets = new ulong[4];
        var pm4 = new ScenePm4();
        for (var channel = 0; channel < 4; channel++)
        {
            targets[channel] = rig.ColorTarget(Width, 1, bytesPerPixel: 2);
            var colour = new float[4];
            colour[channel] = 1f;
            var state = new SceneState(Width, 1).ColorTarget(0, targets[channel], Width, 1, format: layout);
            rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, colour[0], colour[1], colour[2], colour[3]));
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var errors = new List<string>();
        for (var channel = 0; channel < 4; channel++)
        {
            var bytes = rig.ReadImage(targets[channel], Width, 1, 2);
            var got = BitConverter.ToUInt16(bytes, 0);
            var want = widths[channel] == 0 ? (ushort)0 : FieldMask(widths, channel);
            if (got != want)
            {
                errors.Add($"layout {layout} channel {"RGBA"[channel]}: got 0x{got:X4} want 0x{want:X4}");
            }
        }

        Assert.True(errors.Count == 0, string.Join('\n', errors));
    }

    [Theory]
    [MemberData(nameof(Formats))]
    public void SamplingOneFieldReadsItsChannel(uint layout, uint imageFormat, int[] widths)
    {
        _ = layout;
        using var rig = CreateRig();
        if (rig is null) return;
        // Texel c holds only field c at its maximum.
        var texture = rig.ColorTarget(Width, 1, bytesPerPixel: 2);
        var texels = new ushort[Width];
        for (var channel = 0; channel < 4; channel++)
        {
            texels[channel] = widths[channel] == 0 ? (ushort)0 : FieldMask(widths, channel);
        }

        rig.Memory.Write<ushort>(texture, texels);
        var target = rig.ColorTarget(Width, 1, bytesPerPixel: 16);
        var state = new SceneState(Width, 1).ColorTarget(0, target, Width, 1, format: 14, numberType: 7);
        uint[] userData = [.. Descriptors.Texture(texture, imageFormat, Width, 1), .. Descriptors.Sampler()];
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, state, SceneDraws.TexturedQuad(), ScenePrograms.SampledTexture, userData);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var pixels = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(rig.ReadImage(target, Width, 1, 16)).ToArray();
        var errors = new List<string>();
        for (var channel = 0; channel < 4; channel++)
        {
            for (var component = 0; component < 4; component++)
            {
                // A format without W reads alpha one.
                var want = component == channel ? 1f : component == 3 && widths[3] == 0 ? 1f : 0f;
                if (widths[channel] == 0 && component == channel)
                {
                    want = component == 3 ? 1f : 0f;
                }

                var got = pixels[(channel * 4) + component];
                if (got != want)
                {
                    errors.Add($"format {imageFormat} texel {channel} component {"RGBA"[component]}: got {got} want {want}");
                }
            }
        }

        Assert.True(errors.Count == 0, string.Join('\n', errors));
    }

    // 8_8_8_8 SNORM in the alternate order (COMP_SWAP 1): guest blue in byte 0, red in byte 2.
    [Fact]
    public void AlternateOrderSnormStoresBlueInTheLowByte()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var target = rig.ColorTarget(Width, 1);
        var state = new SceneState(Width, 1).ColorTarget(0, target, Width, 1, format: 10, numberType: 1, compSwap: 1);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, 1f, 0f, -1f, 0.5f));
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var bytes = rig.ReadImage(target, Width, 1);
        // SNORM 8: 1.0 = 0x7F, -1.0 = 0x81, 0 = 0x00; 0.5 is 63.5, either neighbour.
        Assert.Equal(new byte[] { 0x81, 0x00, 0x7F }, bytes[..3]);
        Assert.Contains(bytes[3], new byte[] { 0x3F, 0x40 });
    }
}
