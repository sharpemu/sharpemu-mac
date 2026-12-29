// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>What a pixel program takes for the draw's quad mask (Gen5MslTranslator.QuadCoverage.cs); QuadMaskSceneTests runs it.</summary>
public sealed class MslQuadCoverageTests
{
    // buffer_atomic_add v0, s[0:3]: a helper's atomic returns nothing defined, so helpers start outside EXEC.
    private static readonly uint[] Atomic = [0xE0C80000, 0x80000000, 0xBF810000];

    // exp mrt0 1.0 (v0 = 1.0), done vm
    private static readonly uint[] ExportsColor = [0x7E0002F2, 0xF800180F, 0x00000000, 0xBF810000];

    private static Gen5MslShader Compile(uint[] words, bool dropsPixels, bool dropsSamples, out BindingLayout layout)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("quad-coverage", words, 0, 0));
        var plan = ShaderResourcePlan.Extract(program, ShaderStage.Pixel, 0x5155_4144, 0, 4);
        var resources = ResourceMaterializer.ApplyTo(plan, ResourceSpecialization.Default(plan.Info));
        layout = BindingLayout.Allocate(resources.Info, BindingLayout.CollectUserDataRegisters(program, 0, 4, 0), false,
            ShaderCompileRequest.RequiresFlattenedTable(plan, resources), false, usesQuadCoverage: dropsPixels);
        var request = new ShaderCompileRequest(plan, resources, layout)
        {
            PixelQuadSamples = dropsSamples,
            PixelOutputs = [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Float)],
        };
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        return shader!;
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void OnlyAMaskedDrawsProgramDropsPixels(bool dropsPixels, bool dropsSamples)
    {
        var shader = Compile(ExportsColor, dropsPixels, dropsSamples, out var layout);
        var source = shader.Source;

        Assert.Equal(dropsPixels, source.Contains("if (sharpemu_quad_dropped) discard_fragment();", StringComparison.Ordinal));
        Assert.Equal(dropsSamples, source.Contains("[[sample_mask]]", StringComparison.Ordinal));
        // A pass that this draw covers must still load what the dropped pixels keep.
        Assert.Equal(!dropsPixels, shader.CannotDiscard);
        Assert.Equal(layout.QuadCoverageDword() + (dropsPixels ? 1u : 0u), layout.ShaderDataDwordCount);
    }

    // Metal does not count a discarded thread as a helper, and its atomics return nothing defined either.
    [Fact]
    public void ADroppedPixelIsAHelperOfItsQuad()
    {
        Assert.Contains("!(simd_is_helper_thread() || sharpemu_quad_dropped)", Compile(Atomic, true, false, out _).Source, StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_quad_dropped", Compile(Atomic, false, false, out _).Source, StringComparison.Ordinal);
    }
}
