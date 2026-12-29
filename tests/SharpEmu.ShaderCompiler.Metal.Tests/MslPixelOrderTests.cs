// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>The gate of a primitive-ordered pixel program (Gen5MslTranslator.PixelOrder.cs); OrderedPixelSceneTests runs it.</summary>
public sealed class MslPixelOrderTests
{
    private static bool TryCompile(uint[] words, ShaderStage stage, out string source, out string error)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("pixel-order", words, 0, 0));
        var plan = ShaderResourcePlan.Extract(program, stage, 0x504F_5053, 0, 0);
        var resources = ResourceMaterializer.ApplyTo(plan, ResourceSpecialization.Default(plan.Info));
        var layout = BindingLayout.Allocate(resources.Info, [], false, ShaderCompileRequest.RequiresFlattenedTable(plan, resources), false);
        var compiled = Gen5MslTranslator.TryCompileProgram(new ShaderCompileRequest(plan, resources, layout), out var shader, out error);
        source = shader?.Source ?? string.Empty;
        return compiled;
    }

    [Theory]
    [InlineData(0xBF900007u, true)] // s_sendmsg sendmsg(MSG_ORDERED_PS_DONE)
    [InlineData(0xBF800000u, false)] // s_nop 0
    public void OnlyAnOrderedProgramHasTheGate(uint first, bool gated)
    {
        Assert.True(TryCompile([first, 0xBF810000], ShaderStage.Pixel, out var source, out var error), error);
        Assert.Equal(gated, source.Contains($"[[buffer({Gen5MslArgumentLayout.PixelOrderGateBufferIndex}), raster_order_group(0)]]", StringComparison.Ordinal));
    }

    [Fact]
    public void AReadOfTheExitingWaveOutsideAWaitIsRefused()
    {
        // s_mov_b32 s12, src_pops_exiting_wave_id
        Assert.False(TryCompile([0xBE8C03EF, 0xBF810000], ShaderStage.Pixel, out _, out var error));
        Assert.Contains("POPS_EXITING_WAVE_ID", error, StringComparison.Ordinal);
    }
}
