// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Upstream 8b5ac76eb ("Keep pixel helper lanes out of entry EXEC around memory atomics"): a helper thread's memory
/// atomic has no effect and returns an undefined value, so a helper in the entry EXEC can spin for ever in a lock its
/// atomic never takes. A pixel program with a memory atomic ballots only its covered threads into the entry EXEC; any
/// other program, and every non-pixel stage, keeps all running threads.
/// </summary>
public sealed partial class MslPixelHelperExecTests
{
    private const string WithoutHelpers = "s126 = sharpemu_ballot(!simd_is_helper_thread());";
    private const string AllThreads = "s126 = sharpemu_ballot(true);";

    // The programs here ask for no other lane, so they would keep each lane's own bit and ballot nothing.
    private static Gen5MslCodegenOptions WaveMasks(bool quads = false) =>
        new() { SinglePixelLanes = false, PixelLaneBits = false, QuadWaves = quads };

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
        Assert.DoesNotContain(WithoutHelpers, source, StringComparison.Ordinal);
    }

    // A pixel program that writes memory is shaded once per sample in a multisampled pass, and simd_ballot(true) then counts
    // lanes that never execute: its ballots ask the helper lanes and the others apart, which such a lane answers neither of.
    // With the depth test after the shader those lanes drop out at the first device access, made ahead of the entry EXEC.
    [Theory]
    [InlineData("ImageStore", true)]
    [InlineData("ImageLoad", false)]
    public void OnlyAPixelProgramThatWritesMemoryBallotsTheLanesThatExecute(string opcode, bool writes)
    {
        var source = Compile(opcode, ShaderStage.Pixel, 0xFu, 71u, WaveMasks());

        Assert.Contains(AllThreads, source, StringComparison.Ordinal);
        Assert.Equal(writes, source.Contains("simd_ballot(value && !simd_is_helper_thread())", StringComparison.Ordinal));
        var access = source.IndexOf("(void)atomic_load_explicit(sharpemu_resources.step_report", StringComparison.Ordinal);
        Assert.Equal(writes, access >= 0 && access < source.IndexOf(AllThreads, StringComparison.Ordinal));
    }

    // The same for what a helper brings: the device-address walk of a multi-word load falls back to out-of-line functions, a
    // GLC load is an atomic load.
    [Theory]
    [InlineData("nothing", false, new uint[0])]
    [InlineData("global_load_dword v10, v1, s[4:5]", false, new[] { 0xDC308000u, 0x0A040001u })]
    [InlineData("global_load_dwordx4 v[10:13], v1, s[4:5]", true, new[] { 0xDC388000u, 0x0A040001u })]
    [InlineData("buffer_load_dword v10, v1, s[4:7], 0 idxen", false, new[] { 0xE0302000u, 0x80010A01u })]
    [InlineData("buffer_load_dword v10, v1, s[4:7], 0 idxen glc", true, new[] { 0xE0306000u, 0x80010A01u })]
    public void APixelProgramWhoseHelpersMakeMetalShadeSamplesBallotsTheLanesThatExecute(string name, bool samples, uint[] access)
    {
        // v_mov_b32 v1, 0; v_mov_b32 v10, 0; the access; exp mrt0 v10, v10, v10, v10 done vm; s_endpgm.
        uint[] words = [0x7E020280, 0x7E140280, .. access, 0xF800180F, 0x0A0A0A0A, 0xBF810000];
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture(name, words, 0, 0));
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Pixel,
            pixelOutputs: [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Float, default)]);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, WaveMasks()), error);

        Assert.Equal(samples, ShadesSamples(shader!.Source));
        AssertLiveLanes(shader.Source, samples);
    }

    // A pass with more depth samples than colour samples shades once per pixel, and a program translated for one keeps it
    // that way: its lookups have no atomics and no calls (PerPixelDeviceWalks). The switch brings both back.
    [Theory]
    [InlineData(true, true, false)]
    [InlineData(true, false, true)]
    [InlineData(false, true, true)]
    public void AWalkInAMixedSamplePassShadesNoSamples(bool mixed, bool perPixelWalks, bool samples)
    {
        // v_mov_b32 v1, 0; global_load_dwordx4 v[10:13], v1, s[4:5]; exp mrt0 v10, v11, v12, v13 done vm; s_endpgm.
        uint[] words = [0x7E020280, 0xDC388000, 0x0A040001, 0xF800180F, 0x0D0C0B0A, 0xBF810000];
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("walk", words, 0, 0));
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Pixel, pixelPerPixelSampleInputs: mixed,
            pixelOutputs: [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Float, default)]);
        Assert.True(Gen5MslTranslator.TryCompileProgram(
            request, out var shader, out var error, WaveMasks() with { PerPixelDeviceWalks = perPixelWalks }), error);

        Assert.Equal(samples, ShadesSamples(shader!.Source));
        AssertLiveLanes(shader.Source, samples);
        Assert.True(MetalNative.CompilesOnDevice(shader.Source, out var compileError) || !MetalNative.IsAvailable, compileError);
    }

    // The same for a program that reads the bindless heap: it marks the elements by bytes, and in such a pass it has no
    // functions, however many accesses it makes (PerPixelHeapReads).
    [Theory]
    [InlineData(true, true, 1, false)]
    [InlineData(true, true, 0, false)]
    [InlineData(true, false, 0, true)]
    [InlineData(false, true, 0, false)]
    [InlineData(false, true, 1, true)]
    public void AHeapReadInAMixedSamplePassShadesNoSamples(bool mixed, bool perPixelReads, int functionsFrom, bool samples)
    {
        Assert.True(Gen5MslTranslator.TryCompileProgram(MetalBindlessHeapTests.PixelRequest(mixed), out var shader, out var error,
            new Gen5MslCodegenOptions { PerPixelHeapReads = perPixelReads, HeapHelperThreshold = functionsFrom }), error);

        Assert.Equal(samples, ShadesSamples(shader!.Source));
        AssertLiveLanes(shader.Source, samples);
        Assert.True(MetalNative.CompilesOnDevice(shader.Source, out var compileError) || !MetalNative.IsAvailable, compileError);
    }

    [Theory]
    [InlineData("ImageStore")]
    [InlineData("ImageLoad")]
    [InlineData("ImageAtomicAdd")]
    [InlineData("ImageSample")]
    public void TheBallotsFollowWhatTheProgramCanReach(string opcode)
    {
        var source = Compile(opcode, ShaderStage.Pixel, 0xFu, opcode == "ImageAtomicAdd" ? 20u : 71u, WaveMasks());

        AssertLiveLanes(source, ShadesSamples(source));
    }

    // The waterfall of MultisampledWaterfallSceneTests, shortened: v_readfirstlane picks a lane by the mask. A wave that is one
    // quad asks the quad's threads the same two questions, and a program that keeps each lane's own bit ballots nothing and
    // makes no access for its entry EXEC.
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    public void AQuadThatIsAWaveBallotsTheLanesThatExecute(bool quads, bool ownBits)
    {
        // v_mov_b32 v1, 0; global_load_dwordx4 v[10:13], v1, s[4:5]; v_readfirstlane_b32 s6, v10; v_mov_b32 v10, s6;
        // exp mrt0 v10, v11, v12, v13 done vm; s_endpgm.
        uint[] words = ownBits
            ? [0x7E020280, 0xDC388000, 0x0A040001, 0xF800180F, 0x0D0C0B0A, 0xBF810000]
            : [0x7E020280, 0xDC388000, 0x0A040001, 0x7E0C050A, 0x7E140206, 0xF800180F, 0x0D0C0B0A, 0xBF810000];
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("lanes", words, 0, 0));
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Pixel,
            pixelOutputs: [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Float, default)]);
        Assert.True(Gen5MslTranslator.TryCompileProgram(
            request, out var shader, out var error, ownBits ? new Gen5MslCodegenOptions() : WaveMasks(quads)), error);

        var source = shader!.Source;
        Assert.True(ShadesSamples(source));
        Assert.Equal(quads, source.Contains("quad_ballot(value && !simd_is_helper_thread())", StringComparison.Ordinal));
        Assert.Equal(!ownBits, source.Contains("simd_ballot(value && !simd_is_helper_thread())", StringComparison.Ordinal));
        Assert.Equal(!ownBits && !source.Contains("[[early_fragment_tests]]", StringComparison.Ordinal),
            source.Contains("(void)atomic_load_explicit(sharpemu_resources.step_report", StringComparison.Ordinal));
        Assert.True(MetalNative.CompilesOnDevice(source, out var compileError) || !MetalNative.IsAvailable, compileError);
    }

    private static void AssertLiveLanes(string source, bool samples)
    {
        Assert.Equal(samples, source.Contains("simd_ballot(value && !simd_is_helper_thread())", StringComparison.Ordinal));
        Assert.Equal(samples && !source.Contains("[[early_fragment_tests]]", StringComparison.Ordinal),
            source.Contains("(void)atomic_load_explicit(sharpemu_resources.step_report", StringComparison.Ordinal));
    }

    [GeneratedRegex(@"^(?<head>[^\s#/][^;{}=]*?\b(?<name>\w+)\([^;{}]*\))\s*\{(?<body>.*?)^\}", RegexOptions.Multiline | RegexOptions.Singleline)]
    private static partial Regex Function();

    [GeneratedRegex(@"\b(\w+)\(")]
    private static partial Regex Call();

    // Whether the fragment function can reach an atomic, a texture write or a function that is not inlined, by the calls in the text.
    private static bool ShadesSamples(string source)
    {
        var functions = Function().Matches(source).ToLookup(static match => match.Groups["name"].Value);
        var entry = Function().Matches(source).Single(static match => match.Groups["head"].Value.Contains("fragment ", StringComparison.Ordinal));
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var open = new Stack<string>([entry.Groups["name"].Value]);
        while (open.TryPop(out var name))
        {
            foreach (var function in functions[name])
            {
                var body = function.Groups["body"].Value;
                if (body.Contains("atomic_", StringComparison.Ordinal) || body.Contains(".write(", StringComparison.Ordinal) ||
                    function.Groups["head"].Value.Contains("noinline", StringComparison.Ordinal))
                {
                    return true;
                }

                foreach (Match call in Call().Matches(body))
                {
                    if (functions.Contains(call.Groups[1].Value) && seen.Add(call.Groups[1].Value))
                    {
                        open.Push(call.Groups[1].Value);
                    }
                }
            }
        }

        return false;
    }

    [Fact]
    public void AComputeProgramWithAnImageAtomicKeepsEveryLane()
    {
        var source = Compile("ImageAtomicAdd", ShaderStage.Compute, 0xFu, 20u);

        Assert.DoesNotContain(WithoutHelpers, source, StringComparison.Ordinal);
    }

    private static string Compile(string opcode, ShaderStage stage, uint dmask, uint format, Gen5MslCodegenOptions? options = null)
    {
        ShaderCompileRequest? request = null;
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
                glc: false,
                inspect: (made, _) => request = made),
            error);
        if (options is not null)
        {
            Assert.True(Gen5MslTranslator.TryCompileProgram(request!, out shader, out error, options), error);
        }

        Assert.True(MetalNative.CompilesOnDevice(shader!.Source, out var compileError) || !MetalNative.IsAvailable,
            $"{compileError}\n{shader.Source}");
        return shader.Source;
    }
}
