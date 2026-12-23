// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Tests.Agc;
using SharpEmu.ShaderCompiler;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

public sealed class ImageFillDetectorTests
{
    private const ulong ShaderAddress = 0x1_0000_0000;
    private const uint ImageStoreArray = 0xF0200F28;
    private const uint ImageStore2D = 0xF0200F08;

    // Unreal's clear of a texture array: T# s0-7, V# s8-11, group ids s12-14, eight by eight threads.
    private static readonly uint[] ArrayFromConstantBuffer =
    [
        0xD7460004, 0x0401060C,    // v_lshl_add_u32 v4, s12, 3, v0
        0xF4280404, 0xFA000000,    // s_buffer_load_dwordx4 s[16:19], s[8:11], 0
        0xD7460005, 0x0405060D,    // v_lshl_add_u32 v5, s13, 3, v1
        0x7E0C020E,                // v_mov_b32 v6, s14
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x7E000210, 0x7E020211, 0x7E040212, 0x7E060213, // v_mov_b32 v0..v3, s16..s19
        ImageStoreArray, 0x00000004, // image_store v[0:3], v[4:6], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY
    ];

    // A clear to zero of a plain texture: T# s0-7, group ids s8 and s9.
    private static readonly uint[] ZeroOfATexture =
    [
        0xD7460004, 0x04010608,    // v_lshl_add_u32 v4, s8, 3, v0
        0xD7460005, 0x04050609,    // v_lshl_add_u32 v5, s9, 3, v1
        0x7E000280, 0x7E020280, 0x7E040280, 0x7E060280, // v_mov_b32 v0..v3, 0
        ImageStore2D, 0x00000004,
    ];

    [Fact]
    public void AnArrayClearFromAConstantBufferIsRecognized()
    {
        var fill = ImageFillDetector.Detect(Decode(ArrayFromConstantBuffer));

        Assert.NotNull(fill);
        Assert.Equal([new ImageFillAxis(12, 3, 0), new ImageFillAxis(13, 3, 1), new ImageFillAxis(14, 0, null)], fill.Axes);
        Assert.Equal(
            [.. Enumerable.Range(0, 4).Select(static dword =>
                new ImageFillComponent(0, new FillWord(FillWordSource.BufferResource, 8, 0, dword * 4)))],
            fill.Components);
    }

    [Fact]
    public void AClearToAConstantIsRecognized()
    {
        var fill = ImageFillDetector.Detect(Decode(ZeroOfATexture));

        Assert.NotNull(fill);
        Assert.Equal([new ImageFillAxis(8, 3, 0), new ImageFillAxis(9, 3, 1)], fill.Axes);
        Assert.Equal([.. Enumerable.Repeat(new ImageFillComponent(0, null), 4)], fill.Components);
    }

    public static TheoryData<string, uint[]> Others()
    {
        var data = new TheoryData<string, uint[]>
        {
            // Of the clear above, with one thing about it changed.
            { "three channels", Replaced(ImageStoreArray, 0xF0200728) },
            { "a volume", Replaced(ImageStoreArray, 0xF0200F10) },
            { "a cube", Replaced(ImageStoreArray, 0xF0200F18) },
            { "a component of the thread id", Replaced(0x7E060213, 0x7E060301) },           // v_mov_b32 v3, v1
            { "a coordinate that is a constant", Replaced(0x7E0C020E, 0x7E0C0280) },        // v_mov_b32 v6, 0
            { "a coordinate that is a loaded word", Replaced(0x7E0C020E, 0x7E0C0211) },     // v_mov_b32 v6, s17, before its load ends
            { "a second store", [.. ArrayFromConstantBuffer, ImageStoreArray, 0x00000004] },
            { "a branch over the store", [.. ArrayFromConstantBuffer[..^2], 0xBF880002, .. ArrayFromConstantBuffer[^2..]] }, // s_cbranch_execz
            { "an exec write", [0xBEFE0380, .. ArrayFromConstantBuffer] },                   // s_mov_b32 exec_lo, 0
            { "a group id rewritten", [0xBE8C0380, .. ArrayFromConstantBuffer] },            // s_mov_b32 s12, 0
            { "a thread id rewritten", [0x7E000280, .. ArrayFromConstantBuffer] },           // v_mov_b32 v0, 0
            { "a component never written", [.. ArrayFromConstantBuffer[..11], .. ArrayFromConstantBuffer[12..]] },
            { "no store", ArrayFromConstantBuffer[..^2] },
        };
        return data;

        static uint[] Replaced(uint word, uint by)
        {
            var words = ArrayFromConstantBuffer.ToArray();
            words[Array.IndexOf(words, word)] = by;
            return words;
        }
    }

    [Theory]
    [MemberData(nameof(Others))]
    public void AnythingElseAProgramDoesMakesItNoFill(string change, uint[] words)
    {
        Assert.True(ImageFillDetector.Detect(Decode(words)) is null, change);
    }

    // A component moved from a register nothing loaded is that register's word: user data, or a group id, which the
    // dispatch tells apart (RenderExecutor.DecodeImageFill).
    [Fact]
    public void AComponentFromAnUnloadedRegisterIsItsUserDataWord()
    {
        var words = ZeroOfATexture.ToArray();
        words[4] = 0x7E00020A; // v_mov_b32 v0, s10
        var fill = ImageFillDetector.Detect(Decode(words));

        Assert.NotNull(fill);
        Assert.Equal(new ImageFillComponent(0, new FillWord(FillWordSource.UserData, 10, 0, 0)), fill.Components[0]);
    }

    private static Gen5ShaderProgram Decode(uint[] words)
    {
        var memory = new FakeCpuMemory(ShaderAddress, 0x2000);
        Gen5ShaderAtomicDecodeTests.WriteProgram(memory, ShaderAddress, words);
        Assert.True(Gen5ShaderTranslator.TryDecodeProgram(new CpuContext(memory, Generation.Gen5), ShaderAddress, out var program, out var error), error);
        return program;
    }
}
