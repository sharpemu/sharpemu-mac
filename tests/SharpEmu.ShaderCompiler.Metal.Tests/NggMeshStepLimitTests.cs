// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;
using static SharpEmu.ShaderCompiler.Metal.Tests.NggMeshRuntimeTests;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// A mesh shader that spins to its step limit can make a busy GPU reset. The reset also drops the work other tests
// have in flight, and Metal has reported such work as finished without an error, so those tests read memory nobody
// wrote. Nothing else may use the GPU meanwhile.
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class NggMeshStepLimitCollection
{
    public const string Name = "NggMeshStepLimit";
}

/// <summary>Mesh loops which leave normally and which run into the translator's step limit.</summary>
[Collection(NggMeshStepLimitCollection.Name)]
public sealed class NggMeshStepLimitTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData(3u, false)]
    [InlineData(3u, true)]
    [InlineData(100001u, false)]
    [InlineData(100001u, true)]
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
                new Gen5MslCodegenOptions(StructuredControlFlow: structured) { MeshExitJoin = true }), error);
            Assert.Equal(1u, shader.MeshInfo!.WavesPerThreadgroup);
            if (structured) Assert.DoesNotContain("pc ==", shader.Source, StringComparison.Ordinal);
            var pixels = RenderOrThrow(shader);
            Assert.Equal(1.0f, Green(pixels, TargetSize / 2, TargetSize / 2), 3);
            Assert.Equal(iterations > 100000 ? 1.0f : 0.25f, Red(pixels, TargetSize / 2, TargetSize / 2), 1);
            if (reference is not null) Assert.Equal(reference, pixels);
            reference = pixels;
        }
    }
}
