// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// DPP reads whose source lane has a thread (Gen5MslCodegenOptions.RunningLaneSwizzles): one shuffle that brings the value or the
/// zero of an EXEC-clear lane. Every DPP16 control in compute, with each of plain, BOUND_CTRL and FI and with masks that gate
/// lanes, has to leave the registers the general form leaves; the pixel programs are in <see cref="MslPixelSingleLaneTests"/>.
/// </summary>
public sealed partial class MslRunningLaneSwizzleTests(ITestOutputHelper output)
{
    private const uint Old = 0xDEAD;

    private static readonly uint[] Controls =
    [
        0x00, 0x55, 0xAA, 0xFF, 0xE4, 0xB1, 0x4E, 0x1B, 0xF5, 0xA0, 0xEE, 0x44, 0x39, 0x93,
        0x101, 0x10F, 0x111, 0x11F, 0x121, 0x12F, 0x140, 0x141, 0x150, 0x15F, 0x160, 0x16F,
    ];

    [GeneratedRegex(@"^(?:(\d)u|\(sharpemu_lane & (\d)u\)|\(\(sharpemu_lane & (\d)u\) \^ (\d)u\)|\(\((\d+)u >> \(\(sharpemu_lane & 3u\) \* 2u\)\) & 3u\))$")]
    private static partial Regex Source();

    [Fact]
    public void EveryQuadControlReadsTheLaneItNames()
    {
        for (var control = 0u; control < 256; control++)
        {
            var (text, constant) = Gen5MslTranslator.QuadSource(control);
            var match = Source().Match(text);
            Assert.True(match.Success, text);
            uint Group(int index) => uint.Parse(match.Groups[index].Value, System.Globalization.CultureInfo.InvariantCulture);
            for (var lane = 0u; lane < 4; lane++)
            {
                var read = match.Groups[1].Success ? Group(1)
                    : match.Groups[2].Success ? lane & Group(2)
                    : match.Groups[3].Success ? (lane & Group(3)) ^ Group(4)
                    : (Group(5) >> (int)(lane * 2)) & 3;
                Assert.Equal((control >> (int)(lane * 2)) & 3, read);
            }

            Assert.Equal(match.Groups[1].Success, constant);
        }
    }

    [Theory]
    [InlineData(32u, 0xFFu)]
    [InlineData(64u, 0xFFu)]
    [InlineData(32u, 0x5Du)]
    [InlineData(64u, 0x5Du)]
    public void ComputeReadsLeaveTheSameRegisters(uint wave, uint masks)
    {
        foreach (var flags in new[] { 0u, 0x80000u, 0x40000u })
        {
            var words = Program(flags | (masks << 24));
            var swizzles = Compile(words, wave, true);
            var asked = Compile(words, wave, false);
            Assert.NotEqual(asked.Source, swizzles.Source);
            if (!MetalNative.IsAvailable)
            {
                Assert.False(
                    OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                    "The required gate needs a Metal device.");
                output.WriteLine("No Metal device on this host; the execution is skipped.");
                continue;
            }

            var expected = Execute(asked, wave);
            var actual = Execute(swizzles, wave);
            Assert.Contains(expected, static value => value != Old);
            for (var index = 0; index < expected.Length; index++)
            {
                Assert.True(expected[index] == actual[index],
                    $"control 0x{Controls[index / wave]:X} flags 0x{flags:X} masks 0x{masks:X} lane {index % wave}: 0x{expected[index]:X} != 0x{actual[index]:X}");
            }
        }
    }

    // A dispatch can end inside the group: a lane outside it has left, and a shuffle from it is undefined.
    [Fact]
    public void ALaneThatMayHaveLeftIsAskedFor()
    {
        // Masks that gate lanes, so that nothing else of the switch applies.
        var words = Program(0x5D000000);
        Assert.Equal(Compile(words, 32, false, 20).Source, Compile(words, 32, true, 20).Source);
    }

    // v1 = 3 * lane + 7. For each control: v2 = 0xdead, two of three lanes read v1 through DPP, all lanes store v2.
    private static uint[] Program(uint flags)
    {
        List<uint> words = [0x7E020300, 0x4A020300, 0x4A020300, 0x4A020287]; // v1 = v0; v1 += v0 twice; v1 += 7
        for (var index = 0; index < Controls.Length; index++)
        {
            words.AddRange(
            [
                0x7E0402FF, Old,                            // v_mov_b32 v2, 0xdead
                0xBEFE03FF, 0xB6DB6DB6,                     // s_mov_b32 exec_lo, 0xb6db6db6
                0xBEFF03FF, 0x6DB6DB6D,                     // s_mov_b32 exec_hi, 0x6db6db6d
                0x7E0402FA, flags | (Controls[index] << 8) | 1, // v_mov_b32_dpp v2, v1
                0xBEFE04C1,                                 // s_mov_b64 exec, -1
                0xD5690003, (uint)(0x80 + 4) | (0x100u << 9), // v_mul_lo_u32 v3, 4, v0
                0x4A0606FF, (uint)index * 256,              // v_add_nc_u32 v3, index * 256, v3
                0xE0701000, 0x80010203,                     // buffer_store_dword v2, v3, s[4:7], 0 offen
            ]);
        }

        return [.. words, 0xBF810000];
    }

    private static Gen5MslShader Compile(uint[] words, uint wave, bool running, uint limit = ShaderCompileRequest.UnboundedThreadCount)
    {
        var fixture = new Gen5ComputeFixture("running-lane-swizzles", words, StoreScalarResourceBase: 4, StoreBackingBytes: Controls.Length * 256);
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, waveLaneCount: wave, localSizeX: wave, threadCountX: limit);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error,
            new Gen5MslCodegenOptions { RunningLaneSwizzles = running }), error);
        return shader;
    }

    private static uint[] Execute(Gen5MslShader shader, uint wave)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), $"{error}\n{shader.Source}");
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[Controls.Length * 256],
            new byte[Resources.PushData.ByteSize], shader.ArgumentLayout!, wave, out var bytes, out error), error);
        var values = new uint[Controls.Length * wave];
        for (var index = 0; index < values.Length; index++)
        {
            values[index] = BitConverter.ToUInt32(bytes, (int)(((index / wave) * 256) + ((index % wave) * 4)));
        }

        return values;
    }
}
