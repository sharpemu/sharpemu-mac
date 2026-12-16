// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The bits a packed 16-bit colour target holds for one exported value: every field is the export rounded once to the
/// nearest code, round(value * max), as the hardware's colour block quantises an export into its target format. The fork
/// renders into the native packed Metal format (MetalRenderHost.FormatSupport.cs), so Metal's render quantises once.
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

    // Within this of a half step the interpolated export may sit on either side of the tie, so either code is right.
    private const double TieTolerance = 1e-4;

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

    // The codes one rounding to nearest gives a field: one, or both neighbours of a tie.
    private static (uint Low, uint High) SingleRoundCodes(float value, int width)
    {
        var scaled = Math.Clamp((double)value, 0, 1) * ((1 << width) - 1);
        var floor = Math.Floor(scaled);
        var fraction = scaled - floor;
        if (Math.Abs(fraction - 0.5) < TieTolerance)
        {
            return ((uint)floor, (uint)floor + 1);
        }

        var code = (uint)Math.Round(scaled, MidpointRounding.AwayFromZero);
        return (code, code);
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
        // The list has a value whose single rounding differs from the proxy's double rounding in this layout. A field
        // whose maximum divides 255 (4 bits: 17 codes of 8 bits per step, 1 bit) is the same both ways away from a tie,
        // where Metal's choice is accepted either way; 4_4_4_4 is pinned to the nearest code only.
        if (widths.Any(width => width != 0 && 255 % ((1 << width) - 1) != 0))
        {
            Assert.Contains(Values, value => widths.Any(width =>
                width != 0 && SingleRoundCodes(value, width) is var (low, high) && low == high && ProxyCode(value, width) != low));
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
                var (low, high) = SingleRoundCodes(Values[index], width);
                if (field != low && field != high)
                {
                    errors.Add($"layout {layout} value {Values[index]:R} field at bit {offset}: got {field} want " +
                        (low == high ? $"{low}" : $"{low} or {high}") + $" (word 0x{got:X4})");
                }

                offset += width;
            }
        }

        Assert.True(errors.Count == 0, string.Join('\n', errors));
    }
}
