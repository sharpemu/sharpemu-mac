// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Upstream 8b5ac76eb ("Keep pixel helper lanes out of entry EXEC around memory atomics"): a helper thread's memory
/// atomic has no effect and returns an undefined value, so a helper in the entry EXEC can spin for ever in a lock its
/// atomic never takes. A pixel program with a memory atomic ballots only its covered threads into the entry EXEC; any
/// other program, and every non-pixel stage, keeps all running threads.
/// </summary>
public sealed class MslPixelHelperExecTests
{
    private const string WithoutHelpers = "s126 = sharpemu_ballot(!simd_is_helper_thread());";
    private const string AllThreads = "s126 = sharpemu_ballot(true);";

    [Theory]
    [InlineData("ImageAtomicAdd", 0xFu, 13u)]
    [InlineData("ImageAtomicUmax", 3u, 62u)]
    [InlineData("ImageAtomicCmpswap", 3u, 20u)]
    public void APixelProgramWithAnImageAtomicLeavesHelpersOutOfTheEntryExec(string opcode, uint dmask, uint format)
    {
        var source = Compile(opcode, ShaderStage.Pixel, dmask, format);

        Assert.Contains(WithoutHelpers, source, StringComparison.Ordinal);
        Assert.DoesNotContain(AllThreads, source, StringComparison.Ordinal);
    }

    [Fact]
    public void APixelProgramWithoutAMemoryAtomicKeepsItsHelpers()
    {
        var source = Compile("ImageStore", ShaderStage.Pixel, 0xFu, 71u);

        Assert.Contains(AllThreads, source, StringComparison.Ordinal);
        Assert.DoesNotContain("simd_is_helper_thread", source, StringComparison.Ordinal);
    }

    [Fact]
    public void AComputeProgramWithAnImageAtomicKeepsEveryLane()
    {
        var source = Compile("ImageAtomicAdd", ShaderStage.Compute, 0xFu, 20u);

        Assert.DoesNotContain(WithoutHelpers, source, StringComparison.Ordinal);
    }

    private static string Compile(string opcode, ShaderStage stage, uint dmask, uint format)
    {
        Assert.True(
            Gen5ImageFixtures.TryCompile(
                opcode,
                Gen5ImageFixtures.ImageType2D,
                out var shader,
                out var error,
                dmask: dmask,
                unifiedFormat: format,
                stage: stage,
                addressValues: [1, 0],
                storeValues: [1u, 2u, 3u, 4u],
                glc: false),
            error);
        Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out _, out var compileError) || !MetalNative.IsAvailable,
            $"{compileError}\n{shader.Source}");
        return shader.Source;
    }
}
