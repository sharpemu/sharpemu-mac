// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A compute sample or gather that names no level takes it from its neighbours: the hardware reads four consecutive lanes
/// of a wave as a 2x2 quad (upstream 9b7058754). Lane n samples n steps to the right, so lane 4n+1 is one step from
/// lane 4n and lane 4n+2 is two: the level is that of twice the step. Each level of the texture holds its own number.
/// </summary>
public sealed class ComputeSampleLevelSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const uint Levels = 4;
    private const uint Format32Float = 22;
    private const uint BufferFormat = 20;

    private const uint Sample = 0xF0800108; // image_sample dmask:0x1 dim:2D
    private const uint SampleBias = 0xF0940108; // image_sample_b
    private const uint SampleLevelZero = 0xF09C0108; // image_sample_lz
    private const uint Gather = 0xF1000108; // image_gather4 of the first component

    // v1 = lane * texels / 64 (x), v2 = 0.5 (y); v4 = the texel, stored at the lane's dword of s[12:15]. With a bias the address is
    // v[0:2] with 1.0 in v0. firstOfQuad leaves only the first lane of each quad in EXEC for the sample and the store.
    private static uint[] Program(uint opcode, float texels, bool firstOfQuad) =>
    [
        0x34100082,                // v_lshlrev_b32_e32 v8, 2, v0
        0x7E020D00,                // v_cvt_f32_u32_e32 v1, v0
        0x7E0402F0,                // v_mov_b32_e32 v2, 0.5
        0x100202FF, BitConverter.SingleToUInt32Bits(texels / Size), // v_mul_f32_e32 v1, texels / 64, v1
        0x36120083,                // v_and_b32_e32 v9, 3, v0
        0x7E0002F2,                // v_mov_b32_e32 v0, 1.0
        firstOfQuad ? 0x7DA41280 : 0xBF800000, // v_cmpx_eq_u32_e32 0, v9 (or s_nop 0)
        opcode, opcode == SampleBias ? 0x00400400u : 0x00400401u, // v4, v[1:2] (v[0:2]), s[0:7], s[8:11]
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xE0701000, 0x80030408,    // buffer_store_dword v4, v8, s[12:15], 0 offen
        0xBF810000,                // s_endpgm
    ];

    [Theory]
    [InlineData(Sample, 0.5f, 32u, true, false, 0f)]
    [InlineData(Sample, 1f, 32u, true, false, 1f)]
    [InlineData(Sample, 2f, 32u, true, false, 2f)]
    [InlineData(Sample, 2f, 64u, false, false, 2f)]
    [InlineData(SampleBias, 2f, 32u, true, false, 3f)]
    [InlineData(SampleLevelZero, 2f, 32u, true, false, 0f)]
    [InlineData(Gather, 2f, 32u, true, false, 2f)]
    // The other lanes of the quad are off in EXEC, but their registers still hold their coordinates.
    [InlineData(Sample, 2f, 32u, true, true, 2f)]
    // A lane that was never launched has no coordinates to take a difference from: with one thread there is no level to
    // derive, and with two only the step along x (one step, half the footprint).
    [InlineData(Sample, 4f, 1u, true, false, 0f)]
    [InlineData(Sample, 4f, 2u, true, false, 2f)]
    public void TheLevelComesFromTheFourNeighbouringLanes(uint opcode, float texels, uint threads, bool wave32, bool firstOfQuad,
        float expected)
    {
        using var rig = CreateRig();
        if (rig is null) return;

        // A linear chain holds its smallest level first.
        var sizes = Enumerable.Range(0, (int)Levels)
            .Select(level => (ulong)SceneDraws.LinearPitchBytes(Size >> level, 4) * (Size >> level)).ToArray();
        var image = rig.Memory.Allocate(sizes.Aggregate(0ul, static (sum, size) => sum + size), 0x10000);
        var at = image;
        for (var level = (int)Levels - 1; level >= 0; at += sizes[level--])
        {
            rig.Memory.Write<float>(at, Enumerable.Repeat((float)level, (int)sizes[level] / 4).ToArray());
        }

        const float Untouched = -1;
        var result = rig.Memory.Allocate(64 * 4, 256);
        rig.Memory.Write<float>(result, Enumerable.Repeat(Untouched, 64).ToArray());
        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        uint[] userData = [.. Descriptors.Texture(image, Format32Float, Size, Size, lastLevel: Levels - 1),
            .. Descriptors.Sampler(clampX: 0, clampY: 0, mipFilter: 1), .. Descriptors.Buffer(result, 4, 64, BufferFormat)];
        state.ComputeShader(rig.Program(Program(opcode, texels, firstOfQuad)), threads, 1, 1, userData);
        var pm4 = new ScenePm4();
        state.Emit(pm4).DispatchDirect(1, 1, 1, wave32 ? 0x8001u : 1u); // CS_W32_EN
        pm4.Event(ScenePm4.EventCsPartialFlush);
        rig.Submit(pm4);

        var levels = rig.Read<float>(result, 64);
        Assert.Equal(
            Enumerable.Range(0, 64).Select(lane => lane < threads && (!firstOfQuad || lane % 4 == 0) ? expected : Untouched), levels);
    }
}
