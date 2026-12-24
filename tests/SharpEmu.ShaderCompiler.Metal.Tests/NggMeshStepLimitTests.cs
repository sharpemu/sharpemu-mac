// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;
using static SharpEmu.ShaderCompiler.Metal.Tests.NggMeshRuntimeTests;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>Mesh loops which leave normally and which run into the translator's step limit.</summary>
public sealed class NggMeshStepLimitTests(ITestOutputHelper output)
{
    // Far below the usual 100000: a mesh shader that spins that long has hung the busy GPU of a developer's Mac, and the
    // reset also drops what other tests and other apps have in flight.
    private const uint StepLimit = 1000;

    [Theory]
    [InlineData(3u, false)]
    [InlineData(3u, true)]
    [InlineData(StepLimit + 1, false)]
    [InlineData(StepLimit + 1, true)]
    public void OneWaveLoopExitPublishesOnceIncludingAtTheStepLimit(uint iterations, bool deviceLds)
    {
        if (SkipWithoutMetalDevice(output, "mesh loop exit")) return;
        var stage = Gen5NggFixtures.StageInfo with
        {
            VerticesPerSubgroup = 32, MaxOutputPerSubgroup = 32,
            LocalDataShareBytes = deviceLds ? 15u * 1024 : 1024u,
        };
        var request = Gen5NggFixtures.Request(Gen5NggFixtures.MeshExitLoop(iterations), stage);
        float[]? reference = null;
        foreach (var structured in new[] { false, true })
        {
            Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error,
                new Gen5MslCodegenOptions(StructuredControlFlow: structured) { MeshExitJoin = true, StepLimit = (int)StepLimit }), error);
            Assert.Contains($">= {StepLimit}u)", shader.Source, StringComparison.Ordinal);
            Assert.Equal(1u, shader.MeshInfo!.WavesPerThreadgroup);
            if (structured) Assert.DoesNotContain("pc ==", shader.Source, StringComparison.Ordinal);
            var pixels = RenderOrThrow(shader);
            Assert.Equal(1.0f, Green(pixels, TargetSize / 2, TargetSize / 2), 3);
            Assert.Equal(iterations > StepLimit ? 1.0f : 0.25f, Red(pixels, TargetSize / 2, TargetSize / 2), 1);
            if (reference is not null) Assert.Equal(reference, pixels);
            reference = pixels;
        }
    }
}
