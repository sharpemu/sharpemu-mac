// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A pixel sample of an eligible image carries the recording into the GET_LOD_STATS counter
/// bank (Templates/mip_stats_prelude.msl), guarded at run time by the image's shader-data
/// field, so the bound T#'s MIP_STATS_ENABLE does not change the program; with lod
/// statistics off a program carries neither the binding nor the atomics.
/// </summary>
// These tests set the process-wide ResourceMaterializer.RecordMipStatistics; nothing else
// may apply a specialization while they do.
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class MipStatisticsSwitchCollection
{
    public const string Name = "MipStatisticsSwitch";
}

[Collection(MipStatisticsSwitchCollection.Name)]
public sealed class Gen5MslMipStatisticsTests(ITestOutputHelper output)
{
    private const ulong ShaderAddress = 0x1_0000_C000;
    private const uint UserDataCount = 20;

    private static Gen5ShaderProgram SampleProgram(string opcode)
    {
        var control = new Gen5ImageControl(0xF, 0, Enumerable.Range(0, 12).Select(static value => (uint)value).ToArray(),
            16, 8, 16, Gen5ImageFixtures.Dim2D, false, false, false, false, false);
        return new Gen5ShaderProgram(ShaderAddress,
        [
            new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Mimg, opcode, [], [], [], control),
            new Gen5ShaderInstruction(8, Gen5ShaderEncoding.Sopp, "SEndpgm", [0xBF810000], [], [], null),
        ]);
    }

    private static uint[] SampleUserData(bool mipStatsEnabled)
    {
        var userData = new uint[UserDataCount];
        userData[8] = 0x20;
        userData[9] = 71u << 20;
        userData[11] = (Gen5ImageFixtures.ImageType2D << 28) | Gen5ShaderTranslator.IdentityImageDstSelect;
        userData[13] = mipStatsEnabled ? 1u << 25 : 0u;
        userData[14] = 7;
        return userData;
    }

    // recordStatistics is the host's switch (ResourceMaterializer.RecordMipStatistics);
    // mipStatsEnabled is the bound T#'s MIP_STATS_ENABLE.
    private static Gen5MslShader PixelSample(
        string opcode, bool recordStatistics, bool mipStatsEnabled = true, Gen5MslCodegenOptions? options = null)
    {
        var program = SampleProgram(opcode);
        var plan = ShaderResourcePlan.Extract(program, ShaderStage.Pixel, 0x4D49505354415453UL, 0, UserDataCount);
        var userData = SampleUserData(mipStatsEnabled);
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(plan, new ResourceRuntimeInputs { UserData = userData },
            ref snapshot, ref specialization, out var failure), $"{failure}");
        var previous = ResourceMaterializer.RecordMipStatistics;
        ResourceMaterializer.RecordMipStatistics = recordStatistics;
        SpecializedResourceInfo resources;
        try
        {
            resources = ResourceMaterializer.ApplyTo(plan, specialization);
        }
        finally
        {
            ResourceMaterializer.RecordMipStatistics = previous;
        }

        var layout = BindingLayout.Allocate(resources.Info, BindingLayout.CollectUserDataRegisters(program, 0, UserDataCount),
            false, ShaderCompileRequest.RequiresFlattenedTable(plan, resources), false);
        Assert.Equal(recordStatistics ? 1u : 0u, layout.MipStatisticsCount);
        var request = new ShaderCompileRequest(plan, resources, layout)
        {
            PixelOutputs = [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Float)],
        };
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader!;
    }

    // Tested for depth after the shader, a program takes its lanes behind an access to device memory (RunsQuadsNoThreadExecutes),
    // and that access makes Metal shade every sample of a pixel: without the counters it is not in the pipeline either.
    [Fact]
    public void TheAccessAheadOfTheEntryExecComesAndGoesWithTheCounters()
    {
        const string access = "{ (void)atomic_load_explicit(sharpemu_resources.step_report";
        // A program that keeps each lane's own bit takes no lanes, and makes no access.
        Assert.DoesNotContain(access, PixelSample("ImageSample", recordStatistics: true).Source);
        var options = new Gen5MslCodegenOptions { SinglePixelLanes = false, PixelLaneBits = false };
        var counted = PixelSample("ImageSample", recordStatistics: true, options: options).Source;
        Assert.DoesNotContain("[[early_fragment_tests]]", counted);
        var at = counted.IndexOf(access, StringComparison.Ordinal);
        Assert.True(at >= 0, counted);
        Assert.Contains($"if ({Gen5MslShader.MipStatisticsFunctionConstantName}) {{ if (", counted[counted.LastIndexOf('\n', at)..at]);

        Assert.DoesNotContain(access, PixelSample("ImageSample", recordStatistics: false, options: options).Source);
        CompileWhenRequired(counted);
    }

    [Theory]
    [InlineData("ImageSample", "calculate_unclamped_lod(")]
    [InlineData("ImageSampleB", "calculate_unclamped_lod(")]
    [InlineData("ImageSampleL", null)]
    [InlineData("ImageSampleLz", null)]
    [InlineData("ImageSampleD", "log2(max(dot(")]
    public void ASampleOfACountedImageRecordsItsRequestedLod(string opcode, string? lodSource)
    {
        var shader = PixelSample(opcode, recordStatistics: true);

        var field = shader.ArgumentLayout!.Find(DescriptorBindingKind.MipStatistics, MslArgumentFieldKind.Pointer);
        Assert.NotNull(field);
        Assert.Equal(Gen5MslArgumentLayout.MipStatisticsName, field.Name);
        Assert.Contains($"device atomic_uint* {Gen5MslArgumentLayout.MipStatisticsName} [[id({field.FirstId})]]", shader.Source);
        Assert.Contains("static inline void sharpemu_mip_stats(", shader.Source);
        Assert.Contains($"sharpemu_mip_stats(sharpemu_resources.{Gen5MslArgumentLayout.MipStatisticsName}, ", shader.Source);
        Assert.Contains("!simd_is_helper_thread()", shader.Source);
        Assert.Contains("atomic_fetch_min_explicit(", shader.Source);
        // The slot's field is tested first; the LOD work and the call sit behind it.
        var guard = shader.Source.IndexOf(" & 0x8000u) == 0u)", StringComparison.Ordinal);
        Assert.True(guard >= 0, shader.Source);
        Assert.True(shader.Source.IndexOf($"sharpemu_mip_stats(sharpemu_resources.", StringComparison.Ordinal) > guard);
        if (lodSource is null)
        {
            Assert.DoesNotContain("calculate_unclamped_lod(", shader.Source);
        }
        else
        {
            Assert.True(shader.Source.IndexOf(lodSource, StringComparison.Ordinal) > guard, shader.Source);
        }

        CompileWhenRequired(shader.Source);
    }

    [Fact]
    public void MipStatsEnableDoesNotSplitTheProgram()
    {
        var plan = ShaderResourcePlan.Extract(SampleProgram("ImageSample"), ShaderStage.Pixel, 0x4D49505354415453UL, 0, UserDataCount);
        ResourceSpecialization Materialize(bool enabled)
        {
            var snapshot = new ResourceSnapshot();
            var specialization = new ResourceSpecialization();
            Assert.True(ResourceMaterializer.Materialize(plan, new ResourceRuntimeInputs { UserData = SampleUserData(enabled) },
                ref snapshot, ref specialization, out var failure), $"{failure}");
            return specialization;
        }

        var counted = Materialize(enabled: true);
        var uncounted = Materialize(enabled: false);
        Assert.Equal(counted, uncounted);
        Assert.Equal(counted.GetHashCode(), uncounted.GetHashCode());

        var countedSource = PixelSample("ImageSample", recordStatistics: true, mipStatsEnabled: true).Source;
        Assert.Equal(countedSource, PixelSample("ImageSample", recordStatistics: true, mipStatsEnabled: false).Source);
        Assert.Contains("sharpemu_mip_stats(sharpemu_resources.", countedSource);
    }

    [Fact]
    public void ASampleOfAnUncountedImageCarriesNoCounters()
    {
        var shader = PixelSample("ImageSample", recordStatistics: false);

        Assert.Null(shader.ArgumentLayout!.Find(DescriptorBindingKind.MipStatistics, MslArgumentFieldKind.Pointer));
        Assert.DoesNotContain(Gen5MslArgumentLayout.MipStatisticsName, shader.Source);
        Assert.DoesNotContain("sharpemu_mip_stats", shader.Source);
        Assert.DoesNotContain("atomic_fetch_min_explicit(", shader.Source);
        Assert.DoesNotContain(Gen5MslShader.MipStatisticsFunctionConstantName, shader.Source);
        Assert.False(shader.UsesMipStatisticsConstant);
    }

    // The counters compile out until the title asks for LOD statistics: the sites sit behind a
    // function constant the host sets false until then, so the pipeline has no counter code.
    [Theory]
    [InlineData("ImageSample")]
    [InlineData("ImageSampleL")]
    [InlineData("ImageSampleD")]
    public void TheSitesAreCompiledOutByDefaultBehindAFunctionConstant(string opcode)
    {
        var shader = PixelSample(opcode, recordStatistics: true);

        Assert.True(shader.UsesMipStatisticsConstant);
        var name = Gen5MslShader.MipStatisticsFunctionConstantName;
        Assert.Contains(
            $"constant bool {name} [[function_constant({Gen5MslShader.MipStatisticsFunctionConstantIndex})]];", shader.Source);
        var fieldGuard = shader.Source.IndexOf(" & 0x8000u) == 0u)", StringComparison.Ordinal);
        var constantGuard = shader.Source.LastIndexOf($"if ({name})", fieldGuard, StringComparison.Ordinal);
        var call = shader.Source.IndexOf("sharpemu_mip_stats(sharpemu_resources.", StringComparison.Ordinal);
        Assert.True(constantGuard >= 0 && constantGuard < fieldGuard && fieldGuard < call, shader.Source);
        // The shader-data load is behind the constant too, so a pipeline without the counters
        // reads nothing for them.
        var load = shader.Source.IndexOf("uint t", constantGuard, StringComparison.Ordinal);
        Assert.True(load > constantGuard && load < fieldGuard, shader.Source);
        Assert.Equal(CountOf(shader.Source, "sharpemu_mip_stats(sharpemu_resources."), CountOf(shader.Source, $"if ({name})"));
        // The text does not depend on what the title asks for: the host picks the value.
        Assert.Equal(shader.Source, PixelSample(opcode, recordStatistics: true).Source);
        CompileWhenRequired(shader.Source);
    }

    // SHARPEMU_LOD_STATS=always: the counters are in the pipeline from the first draw.
    [Fact]
    public void WithoutTheFunctionConstantTheSitesAreAlwaysThere()
    {
        var shader = PixelSample(
            "ImageSample", recordStatistics: true, options: new Gen5MslCodegenOptions(MipStatisticsFunctionConstant: false));

        Assert.False(shader.UsesMipStatisticsConstant);
        Assert.DoesNotContain(Gen5MslShader.MipStatisticsFunctionConstantName, shader.Source);
        Assert.DoesNotContain("function_constant", shader.Source);
        Assert.Contains("sharpemu_mip_stats(sharpemu_resources.", shader.Source);
        // The text differs from the default's, so the library and archive keys (hashes of the text) do too.
        Assert.NotEqual(PixelSample("ImageSample", recordStatistics: true).Source, shader.Source);
        CompileWhenRequired(shader.Source);
    }

    private static int CountOf(string text, string value)
    {
        var count = 0;
        for (var index = text.IndexOf(value, StringComparison.Ordinal); index >= 0;
             index = text.IndexOf(value, index + value.Length, StringComparison.Ordinal))
        {
            count++;
        }

        return count;
    }

    private void CompileWhenRequired(string source)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Source-only mip statistics fixture; no runtime compiler.");
            return;
        }

        Assert.True(MetalNative.IsAvailable, "Required native compilation needs a Metal device.");
        nint library = 0;
        try
        {
            Assert.True(MetalNative.TryCompileLibrary(source, out library, out var error), error + "\n" + source);
        }
        finally
        {
            if (library != 0)
            {
                MetalNative.ReleaseCollisionLibrary(library);
            }
        }
    }
}
