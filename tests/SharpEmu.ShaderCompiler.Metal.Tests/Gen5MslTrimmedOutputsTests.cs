// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Vertex outputs no linked pixel program reads (SHARPEMU_MSL_TRIM_UNREAD_OUTPUTS): the pixel translation reports the
/// param channels it reads (Gen5MslPixelReads), and a vertex program translated with that mask declares only those
/// params and computes only those channels. The device tests link a translated pair both ways and compare the pixels;
/// a mask that drops a read channel changes them, and one that drops a read param does not link at all.
/// </summary>
[Collection(nameof(Gen5MslTrimmedOutputsTests))]
public sealed class Gen5MslTrimmedOutputsTests(ITestOutputHelper output)
{
    private const uint Size = 16;
    private const uint PerspCenter = 1u << 1;

    // Params 0..3 from the corner of a full-screen triangle (vertex index in v5): x = v11, y = v13, then products and
    // sums of them, so every channel varies across the triangle and each param has code of its own.
    private static uint[] VertexWords(uint[]? extra = null) =>
    [
        0x36140A81,             // v_and_b32 v10, 1, v5
        0x7E160D0A,             // v_cvt_f32_u32 v11, v10
        0x101616F6,             // v_mul_f32 v11, 4.0, v11
        0x061616F3,             // v_add_f32 v11, -1.0, v11
        0x2C180A81,             // v_lshrrev_b32 v12, 1, v5
        0x7E1A0D0C,             // v_cvt_f32_u32 v13, v12
        0x101A1AF6,             // v_mul_f32 v13, 4.0, v13
        0x061A1AF3,             // v_add_f32 v13, -1.0, v13
        0x7E280280,             // v_mov_b32 v20, 0
        0x7E2A02F2,             // v_mov_b32 v21, 1.0
        0xF80008CF, 0x15140D0B, // exp pos0 v11, v13, v20, v21 done
        0x101C1B0B,             // v_mul_f32 v14, v11, v13
        0x061E1B0B,             // v_add_f32 v15, v11, v13
        0x10201F0E,             // v_mul_f32 v16, v14, v15
        0x06221710,             // v_add_f32 v17, v16, v11
        .. extra ?? [],
        0xF800020F, 0x0E150D0B, // exp param0 v11, v13, v21, v14
        0xF800021F, 0x0E11100F, // exp param1 v15, v16, v17, v14
        0xF800022F, 0x0D100B11, // exp param2 v17, v11, v16, v13
        0xF800023F, 0x0E0F1010, // exp param3 v16, v16, v15, v14
        0xBF810000,             // s_endpgm
    ];

    // A long dependent chain into v16 (param1, param2 and param3 read it): the vertex work a pixel program that
    // reads only param0 leaves dead.
    private static uint[] HeavyChain(int pairs) =>
        Enumerable.Range(0, pairs).SelectMany(_ => new uint[]
        {
            0x10201F10, // v_mul_f32 v16, v16, v15
            0x06201710, // v_add_f32 v16, v16, v11
        }).ToArray();

    // Slot 0 reads param 0 .x, slot 1 reads param 2 .y and .z (SPI_PS_INPUT_CNTL offsets 0 and 2), and the program
    // returns (param0.x, param2.y, param2.z, 1).
    private static readonly uint[] PixelWords =
    [
        Gen5MslPixelInputTests.Interp(2, 0, 0, 0, 0), Gen5MslPixelInputTests.Interp(2, 1, 0, 0, 1),
        Gen5MslPixelInputTests.Interp(3, 0, 1, 1, 0), Gen5MslPixelInputTests.Interp(3, 1, 1, 1, 1),
        Gen5MslPixelInputTests.Interp(4, 0, 1, 2, 0), Gen5MslPixelInputTests.Interp(4, 1, 1, 2, 1),
        0x7E0A02F2,             // v_mov_b32 v5, 1.0
        .. Gen5MslPixelInputTests.ExportAndEnd(2, 3, 4, 5),
    ];

    private static readonly uint[] PixelControls = [0, 2];

    // param0 .x and param2 .yz.
    private static readonly UInt128 ExpectedReads = 0x601u;

    private static Gen5MslShader CompilePixel(uint[]? words = null, uint[]? controls = null) =>
        Gen5MslPixelInputTests.Compile(words ?? PixelWords, PerspCenter, cntl: controls ?? PixelControls, supportsPerVertex: false);

    private static Gen5MslShader CompileVertex(UInt128? reads, uint[]? extra = null, int requiredOutputs = 2)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("trim-vs", VertexWords(extra), 0, 0));
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Vertex, requiredVertexOutputCount: requiredOutputs,
            pixelReadComponents: reads);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        return shader;
    }

    [Fact]
    public void ThePixelProgramReportsEachChannelItReads()
    {
        var pixel = CompilePixel();
        Assert.Equal(ExpectedReads, pixel.ParameterReadComponents);
        Assert.Equal("0:x 2:yz", Gen5ParameterReads.Describe(pixel.ParameterReadComponents!.Value));
    }

    [Fact]
    public void WithTheSwitchOffThePixelProgramReportsNoMask()
    {
        var previous = Gen5ParameterReads.Enabled;
        try
        {
            Gen5ParameterReads.Enabled = false;
            Assert.Null(CompilePixel().ParameterReadComponents);
        }
        finally
        {
            Gen5ParameterReads.Enabled = previous;
        }
    }

    [Fact]
    public void AVertexProgramDeclaresAndComputesOnlyTheReadParamsAndChannels()
    {
        var full = CompileVertex(null).Source;
        var trimmed = CompileVertex(ExpectedReads).Source;
        for (var location = 0; location < 4; location++)
        {
            Assert.Contains($"float4 param{location} [[user(locn{location})]];", full, StringComparison.Ordinal);
        }

        Assert.Contains("float4 param0 [[user(locn0)]];", trimmed, StringComparison.Ordinal);
        Assert.Contains("float4 param2 [[user(locn2)]];", trimmed, StringComparison.Ordinal);
        Assert.DoesNotContain("param1", trimmed, StringComparison.Ordinal);
        Assert.DoesNotContain("param3", trimmed, StringComparison.Ordinal);
        // param0 keeps .x (v11); param2 keeps .y (v11) and .z (v16); every other channel is a constant.
        Assert.Matches(@"sharpemu_out\.param0 = (exec \? )?float4\(as_type<float>\(v\[?11\]?\), 0\.0f, 0\.0f, 1\.0f\)", trimmed);
        Assert.Matches(@"sharpemu_out\.param2 = (exec \? )?float4\(0\.0f, as_type<float>\(v\[?11\]?\), as_type<float>\(v\[?16\]?\), 1\.0f\)", trimmed);
        // The position is never trimmed.
        Assert.Contains("sharpemu_position [[position, invariant]]", trimmed, StringComparison.Ordinal);
    }

    [Fact]
    public void APixelProgramThatReadsAParamKeepsIt()
    {
        // The same reads plus param 3 .w through a third slot.
        uint[] words =
        [
            .. PixelWords[..6],
            Gen5MslPixelInputTests.Interp(5, 0, 2, 3, 0), Gen5MslPixelInputTests.Interp(5, 1, 2, 3, 1),
            .. Gen5MslPixelInputTests.ExportAndEnd(2, 3, 4, 5),
        ];
        var pixel = CompilePixel(words, [0, 2, 3]);
        Assert.Equal("0:x 2:yz 3:w", Gen5ParameterReads.Describe(pixel.ParameterReadComponents!.Value));
        var vertex = CompileVertex(pixel.ParameterReadComponents, requiredOutputs: 3).Source;
        Assert.Contains("float4 param3 [[user(locn3)]];", vertex, StringComparison.Ordinal);
        Assert.DoesNotContain("param1", vertex, StringComparison.Ordinal);
    }

    [Fact]
    public void WithoutPixelReadsNoParamIsDeclared()
    {
        var vertex = CompileVertex(UInt128.Zero).Source;
        Assert.DoesNotContain("[[user(locn", vertex, StringComparison.Ordinal);
        Assert.Contains("sharpemu_position [[position, invariant]]", vertex, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("    float4 attr0 [[user(locn3)]];", "x = sharpemu_in.attr0[2];", "3:z")]
    [InlineData("    float4 attr0 [[user(locn3)]];", "x = sharpemu_in.attr0.yw;", "3:yw")]
    [InlineData("    float4 attr0 [[user(locn3)]];", "x = f(sharpemu_in.attr0);", "3:xyzw")]
    [InlineData("    float4 attr0 [[user(locn3)]];", "Gen5PsIn copy = sharpemu_in;", "3:xyzw")]
    [InlineData("    float4 attr0 [[user(locn3)]];", "x = 1;", "3:x")]
    [InlineData("    float4 attr0 [[user(locn3)]];", "} fragment void f(Gen5PsIn sharpemu_in [[stage_in]]) { x = sharpemu_in.attr0.z;", "3:z")]
    [InlineData("    float4 attr1_v2 [[user(locn5_v2)]];", "x = sharpemu_in.attr1_v2[0];", "5:x")]
    [InlineData("    float4 interp4_2 [[user(locn4_i2), center_perspective]];", "x = sharpemu_in.interp4_2[1];", "4:y")]
    [InlineData("    vertex_value<float4> attr0 [[user(locn1)]];", "x = sharpemu_in.attr0.get(vertex_value_index::first)[0];", "1:xyzw")]
    [InlineData("    float3 sharpemu_vertex_w [[user(sharpemu_vertex_w), flat]];", "x = sharpemu_in.sharpemu_vertex_w[0];", "none")]
    public void TheReadMaskOfASourceIsOverApproximate(string member, string body, string expected)
    {
        var source = $"struct Gen5PsIn\n{{\n    float4 sharpemu_frag_coord [[position]];\n{member}\n}};\n\nvoid main() {{ {body} }}\n";
        var reads = Gen5MslPixelReads.Components(source, out var refusal);
        Assert.True(reads.HasValue, refusal);
        Assert.Equal(expected, Gen5ParameterReads.Describe(reads.Value));
    }

    [Fact]
    public void AnInputThatNamesNoParamRefusesTheMask()
    {
        var source = "struct Gen5PsIn\n{\n    float4 attr0 [[user(mystery)]];\n};\n";
        Assert.Null(Gen5MslPixelReads.Components(source, out var refusal));
        Assert.Contains("mystery", refusal, StringComparison.Ordinal);
    }

    [Fact]
    public void TheTrimmedPairDrawsTheSamePixelsAsTheFullOne()
    {
        if (SkipWithoutMetalDevice("the trimmed vertex output draw")) return;

        var pixel = CompilePixel();
        var full = Render(CompileVertex(null), pixel, 3, 0, out _);
        var trimmed = Render(CompileVertex(pixel.ParameterReadComponents), pixel, 3, 0, out _);
        Assert.Equal(full, trimmed);
        // The picture is not trivially flat: param0.x, param2.y and param2.z vary across it.
        Assert.True(full.Chunk(16).Select(texel => Convert.ToHexString(texel)).Distinct().Count() > Size, "the draw is flat");

        // Negative controls: a mask without param2 .z changes the picture, and one without param2 does not link.
        var missingChannel = Render(CompileVertex(0x201u), pixel, 3, 0, out _);
        Assert.NotEqual(full, missingChannel);
        Assert.False(TryRender(CompileVertex(0x1u), pixel, 3, 0, out _, out _, out var linkError));
        output.WriteLine($"a mask without a read param: {linkError}");
    }

    // SHARPEMU_TRIM_CORPUS_MSL_DIR=<dir>: every *.metal file there (the trimmed vertex variants the corpus replay with
    // SHARPEMU_CORPUS_PIXEL_READS=1 wrote) compiles with the device's own compiler.
    [Fact]
    public void EveryTrimmedCorpusVariantCompilesOnTheDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TRIM_CORPUS_MSL_DIR") is not { Length: > 0 } directory)
        {
            output.WriteLine("SHARPEMU_TRIM_CORPUS_MSL_DIR unset; skipped.");
            return;
        }

        if (SkipWithoutMetalDevice("the corpus variant compile")) return;
        var failures = new List<string>();
        var files = Directory.GetFiles(directory, "*.metal");
        foreach (var file in files)
        {
            var source = File.ReadAllText(file);
            var compiled = source.Contains("vertex_value<", StringComparison.Ordinal)
                ? MetalNative.CompilesOnDevice(source, (nuint)(4 << 16), out var error)
                : MetalNative.TryCompileLibrary(source, out _, out error);
            if (!compiled) failures.Add($"{Path.GetFileName(file)}: {error.Split('\n')[0]}");
        }

        output.WriteLine($"{files.Length - failures.Count} of {files.Length} compile on the device");
        Assert.True(files.Length > 0, "the directory has no .metal files");
        Assert.True(failures.Count == 0, string.Join("\n", failures.Take(20)));
    }

    // SHARPEMU_GPU_BENCH=1: GPU time of a vertex-heavy draw (most of the vertex work feeds params the pixel program
    // never reads) with every output and with the trimmed ones.
    [Fact]
    public void TrimmedOutputsBench()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_GPU_BENCH") != "1" || SkipWithoutMetalDevice("the bench")) return;

        // Reads param0 .x only.
        uint[] words =
        [
            Gen5MslPixelInputTests.Interp(2, 0, 0, 0, 0), Gen5MslPixelInputTests.Interp(2, 1, 0, 0, 1),
            0x7E0A02F2,
            .. Gen5MslPixelInputTests.ExportAndEnd(2, 2, 2, 5),
        ];
        var pixel = CompilePixel(words, [0, 1, 2, 3]);
        // Control: a pixel program that reads param1 .y (the chain), so the chain is live in every arm.
        uint[] chainWords =
        [
            Gen5MslPixelInputTests.Interp(2, 0, 0, 1, 0), Gen5MslPixelInputTests.Interp(2, 1, 0, 1, 1),
            0x7E0A02F2,
            .. Gen5MslPixelInputTests.ExportAndEnd(2, 2, 2, 5),
        ];
        var chainPixel = CompilePixel(chainWords, [1, 1, 2, 3]);
        var extra = HeavyChain(512);
        const uint vertices = 3u << 20;
        var full = CompileVertex(null, extra, requiredOutputs: 4);
        var trimmed = CompileVertex(pixel.ParameterReadComponents, extra, requiredOutputs: 4);
        for (var round = 0; round < 5; round++)
        {
            Render(full, pixel, vertices, 7, out var fullMs);
            Render(trimmed, pixel, vertices, 7, out var trimmedMs);
            Render(full, chainPixel, vertices, 7, out var liveMs);
            Render(trimmed, pixel, vertices, 7, out var trimmedAgainMs);
            Render(full, pixel, vertices, 7, out var fullAgainMs);
            output.WriteLine($"round {round}: full {fullMs:F3}/{fullAgainMs:F3} ms, trimmed {trimmedMs:F3}/{trimmedAgainMs:F3} ms, " +
                $"chain read (control) {liveMs:F3} ms ({vertices} vertices, reads {Gen5ParameterReads.Describe(pixel.ParameterReadComponents!.Value)})");
        }
    }

    private byte[] Render(Gen5MslShader vertex, Gen5MslShader pixel, uint vertices, uint passes, out double gpuMs)
    {
        Assert.True(TryRender(vertex, pixel, vertices, passes, out var texels, out gpuMs, out var error), error);
        return texels;
    }

    private static bool TryRender(Gen5MslShader vertex, Gen5MslShader pixel, uint vertices, uint passes,
        out byte[] texels, out double gpuMs, out string error)
    {
        texels = [];
        gpuMs = 0;
        if (!MetalNative.TryCompileLibrary(vertex.Source, out var vertexLibrary, out error) ||
            !MetalNative.TryCompileLibrary(pixel.Source, out var pixelLibrary, out error))
        {
            return false;
        }

        var vertexResources = new byte[Math.Max(vertex.ArgumentLayout?.ByteSize ?? 0, 256)];
        var pixelResources = new byte[Math.Max(pixel.ArgumentLayout?.ByteSize ?? 0, 256)];
        return MetalNative.TryRenderLinkedPair(
            vertexLibrary, vertex.EntryPoint, [(vertexResources, (uint)Gen5MslArgumentLayout.ResourcesBufferIndex)],
            pixelLibrary, pixel.EntryPoint, [(pixelResources, (uint)Gen5MslArgumentLayout.ResourcesBufferIndex)],
            vertices, Size, Size, MetalNative.Rgba32FloatPixelFormat, passes, out texels, out gpuMs, out error);
    }

    private bool SkipWithoutMetalDevice(string activity)
    {
        if (MetalNative.IsAvailable) return false;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            $"The required gate cannot run {activity} without a Metal device.");
        output.WriteLine($"No Metal device on this host; {activity} skipped.");
        return true;
    }
}
