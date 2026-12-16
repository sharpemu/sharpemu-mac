// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The bits a packed 16-bit colour target holds for one exported value. Upstream draws a packed target through an RGBA8
/// proxy and packs it afterwards (PackedColorShaders.Pack): the export is first quantised to unorm8 by the proxy's render,
/// then every field is floor(code8 / 255 * max + 0.5) in float32. The fork renders into the native packed Metal format, which
/// quantises the export once. The two disagree where the 8-bit code crosses a field boundary the exact value did not (0.017 is
/// 4.3 of 255 and 0.53 of a 5-bit step: the proxy path stores 0, direct rounding stores 1). The test asserts upstream's bits.
/// </summary>
public sealed class PackedFormatQuantizationSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Width = 4;

    // CB_COLOR_INFO FORMAT (ChannelLayout) and the field widths from the low bit: X, Y, Z, W.
    public static IEnumerable<object[]> Formats() =>
    [
        [16u, new[] { 5, 6, 5, 0 }],
        [17u, new[] { 5, 5, 5, 1 }],
        [18u, new[] { 1, 5, 5, 5 }],
        [19u, new[] { 4, 4, 4, 4 }],
    ];

    private static readonly float[] Values =
    [
        0f, 0.017f, 0.0161f, 0.03f, 0.047f, 0.05f, 0.1f, 0.2f, 0.25f, 0.33f, 0.4f, 0.4999f, 0.5f, 0.5001f, 0.6f, 0.66f,
        0.75f, 0.8f, 0.9f, 0.95f, 0.98f, 0.99f, 0.999f, 1f,
    ];

    // Upstream's chain in float32: the proxy's unorm8 code (round to nearest even), then the pack of each field.
    private static ushort UpstreamBits(float value, int[] widths)
    {
        var code = (uint)MathF.Round(value * 255f, MidpointRounding.ToEven);
        var normalized = code / 255f;
        uint word = 0;
        var offset = 0;
        foreach (var width in widths)
        {
            if (width == 0) continue;
            var max = (float)((1 << width) - 1);
            word |= (uint)(normalized * max + 0.5f) << offset;
            offset += width;
        }

        return (ushort)word;
    }

    [Theory]
    [MemberData(nameof(Formats))]
    public void ExportedValuesLandInTheBitsUpstreamsProxyPackStores(uint layout, int[] widths)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var targets = new ulong[Values.Length];
        var pm4 = new ScenePm4();
        for (var index = 0; index < Values.Length; index++)
        {
            targets[index] = rig.ColorTarget(Width, 1, bytesPerPixel: 2);
            var state = new SceneState(Width, 1).ColorTarget(0, targets[index], Width, 1, format: layout);
            rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, Values[index], Values[index], Values[index], Values[index]));
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var errors = new List<string>();
        for (var index = 0; index < Values.Length; index++)
        {
            var got = BitConverter.ToUInt16(rig.ReadImage(targets[index], Width, 1, 2), 0);
            var want = UpstreamBits(Values[index], widths);
            if (got != want)
            {
                errors.Add($"layout {layout} value {Values[index]:R}: got 0x{got:X4} want 0x{want:X4}");
            }
        }

        Assert.True(errors.Count == 0, string.Join('\n', errors));
    }
}
