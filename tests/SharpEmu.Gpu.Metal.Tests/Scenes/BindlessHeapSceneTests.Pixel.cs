// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

public sealed partial class BindlessHeapSceneTests
{
    // A pixel program marks the elements it reads by a byte each, without atomics (Gen5MslCodegenOptions.PerPixelHeapReads).
    // Every pixel reads a record of its own whose texture is one colour, and neighbours on the screen read neighbouring
    // elements, so lanes and groups that run together mark next to each other and no other pixel makes a lost mark again. One
    // draw marks them all, and the next one shows every colour. The marks are taken and cleared after each submission of the later draws, and
    // every record stays resolved. With one-sample colour over two-sample depth the pass goes through temporaries and shades
    // once per pixel.
    [Theory]
    [InlineData(0u)]
    [InlineData(1u)]
    public void OneDrawMarksEveryRecordItsPixelsRead(uint depthSamplesLog2)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint Size = 64;
        const int Records = (int)(Size * Size);
        var records = new uint[Records * 8];
        var texels = new uint[Records];
        var random = new Random(3);
        // Linear textures of four by four texels, each row 256 bytes.
        const uint TextureBytes = 0x400;
        var memory = rig.Memory.Allocate(TextureBytes * Records, 0x10000);
        for (var index = 0; index < Records; index++)
        {
            texels[index] = 0xFF000000u | (uint)random.Next(1, 0x1000000);
            var texture = memory + (ulong)(index * TextureBytes);
            rig.Memory.Write<uint>(texture, Enumerable.Repeat(texels[index], (int)TextureBytes / 4).ToArray());
            Descriptors.Texture(texture, 56, 4, 4).CopyTo(records, index * 8);
        }

        var vertices = new List<SceneVertex>();
        for (var cell = 0; cell < Records; cell++)
        {
            float left = -1f + (2f * (cell % Size) / Size), top = 1f - (2f * (cell / Size) / Size), step = 2f / Size;
            var record = BitConverter.UInt32BitsToSingle((uint)cell);
            SceneVertex At(float x, float y) => SceneVertex.At(x, y, 0.5f, record, 0.5f, 0.5f);
            vertices.AddRange([At(left, top - step), At(left + step, top - step), At(left, top),
                At(left, top), At(left + step, top - step), At(left + step, top)]);
        }

        // The waterfall of MultisampledWaterfallSceneTests, which exports what it sampled.
        var program = Patch(MultisampledWaterfallSceneTests.Waterfall(walk: false));
        Assert.Equal(0x03020607u, program[^2]);
        program[^2] = 0x11100F0E;
        uint[] userData = [.. Descriptors.Buffer(rig.Memory.Upload<uint>(records, 256), 32, Records), .. Descriptors.Sampler()];
        var color = rig.ColorTarget(Size, Size);
        var depth = rig.Memory.Allocate(0x400000, 0x10000);
        for (var draw = 0; draw < 4; draw++)
        {
            var state = new SceneState(Size, Size).ColorTarget(0, color, Size, Size)
                .DepthTarget(depth, Size, Size, zFormat: 3).DepthControl(true, true, CompareFunc.Always);
            state.Context[Cx.DbZInfo] |= depthSamplesLog2 << 2;
            state.Context[Cx.PaScAaConfig] = depthSamplesLog2 | (depthSamplesLog2 << 4);
            rig.Submit(rig.DrawMesh(new ScenePm4(), state, vertices, program, userData));
            Assert.Empty(rig.Fatals);
            if (draw == 0)
            {
                rig.Host.HeapReadPeriodEndsForTest = true;
                continue;
            }

            var pixels = rig.ReadImage<uint>(color, Size, Size);
            var wrong = Enumerable.Range(0, pixels.Length).Where(pixel => pixels[pixel] != texels[pixel]).ToArray();
            Assert.True(wrong.Length == 0, $"draw {draw}: {wrong.Length} of {pixels.Length} pixels do not show their record's texture, " +
                $"the first ({wrong.FirstOrDefault() % Size}, {wrong.FirstOrDefault() / Size})");
        }

        Assert.Equal(depthSamplesLog2 != 0, rig.Host.TakeMixedColorPasses() != 0);
    }
}
