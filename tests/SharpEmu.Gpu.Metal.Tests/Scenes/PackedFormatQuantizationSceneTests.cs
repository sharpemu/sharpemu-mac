// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The bits a packed 16-bit colour target holds for one exported value: every field is the export rounded once to the
/// nearest code, round(value * max) with ties to even, after the half-precision step Apple's colour pipeline takes for
/// these targets. The fork renders into the native packed Metal format (MetalRenderHost.FormatSupport.cs), so there is no
/// intermediate code quantisation.
/// Deliberate difference from upstream: upstream's Vulkan backend has no such render targets and draws a packed target
/// through an RGBA8 proxy, then packs it (PackedColorShaders.Pack, PackedColorShaders.cs:34,122): the export is quantised to
/// unorm8 first and every field is floor(code8 / 255 * max + 0.5), so it is rounded twice. The two disagree where the 8-bit
/// code crosses a field boundary the exact value did not (0.017 is 4.3 of 255 and 0.53 of a 5-bit step: the proxy path
/// stores 0, one rounding stores 1). The value list holds such cases for the 5- and 6-bit layouts, so a second quantisation
/// through 8 bits fails here.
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

    // The code of a field: the export as the colour pipeline carries it into a packed target (half precision, measured
    // on the device: 0.4999 lands on the 0.5 tie, 0.5001 on 0.5 too), then one rounding to the nearest code, ties to even
    // (0.5 of a 1-bit field stores 0, 15.5 of a 5-bit field 16).
    private static uint SingleRoundCode(float value, int width)
    {
        var carried = (double)(float)(Half)Math.Clamp(value, 0f, 1f);
        return (uint)Math.Round(carried * ((1 << width) - 1), MidpointRounding.ToEven);
    }

    // Upstream's proxy chain in float32 (unorm8 code, round to nearest even, then the pack of the field), only to show the
    // value list tells the two apart.
    private static uint ProxyCode(float value, int width)
    {
        var code = (uint)MathF.Round(value * 255f, MidpointRounding.ToEven);
        return (uint)(code / 255f * ((1 << width) - 1) + 0.5f);
    }

    [Theory]
    [MemberData(nameof(Formats))]
    public void ExportedValuesAreRoundedOnceToTheNearestCode(uint layout, int[] widths)
    {
        // The list has a value whose one rounding differs from the proxy's 8-bit double rounding in this layout. A field
        // whose maximum divides 255 (4 bits: 17 codes of 8 bits per step, 1 bit) comes out the same both ways except at
        // ties, so 4_4_4_4 is pinned to the model alone.
        if (widths.Any(width => width != 0 && 255 % ((1 << width) - 1) != 0))
        {
            Assert.Contains(Values, value => widths.Any(width =>
                width != 0 && ProxyCode(value, width) != SingleRoundCode(value, width)));
        }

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
            var offset = 0;
            foreach (var width in widths)
            {
                if (width == 0) continue;
                var field = ((uint)got >> offset) & ((1u << width) - 1);
                var want = SingleRoundCode(Values[index], width);
                if (field != want)
                {
                    errors.Add($"layout {layout} value {Values[index]:R} field at bit {offset}: got {field} want {want} " +
                        $"(word 0x{got:X4})");
                }

                offset += width;
            }
        }

        Assert.True(errors.Count == 0, string.Join('\n', errors));
    }
}
