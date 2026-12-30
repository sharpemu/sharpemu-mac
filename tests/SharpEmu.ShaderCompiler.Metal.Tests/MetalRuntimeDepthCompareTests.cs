// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Run-time depth compare (RuntimeDepthCompare, upstream #1210) on Metal: one translated program compares with the
/// function of whatever S# is bound, read from the CompareSamplers shader data, and a compare pair reads the native
/// depth view or the colour twin by the CompareImages bit. The shader data is written here as the host writes it
/// (RuntimeDepthCompare.Write into the stage's shader data, which this fixture's kernel reads from push data).
/// </summary>
public sealed class MetalRuntimeDepthCompareTests(ITestOutputHelper output)
{
    private const ulong ShaderAddress = 0x1_0000_C000;
    private const ulong RequestHash = 0x5348_4152_5044_4350;
    private const uint UserDataCount = 20;
    private const uint SEndpgm = 0xBF810000;
    private const uint ImageRegister = 8;
    private const uint SamplerRegister = 16;
    private const uint Format8Unorm = 1;
    private const uint Format32Float = 22;
    private const uint ImageType2D = 9;
    private static readonly StableImageDescriptorLimits ImageLimits = new(64, 32, 32, 64, 256);

    /// <summary>The push data a fixture kernel reads its shader data from, holding the run-time compare words
    /// RuntimeDepthCompare.Write packs from the bound descriptors.</summary>
    internal static byte[] ShaderData(ShaderCompileRequest request, ResourceSnapshot snapshot)
    {
        var layout = request.Bindings;
        var push = new byte[PushData.ByteSize];
        if (layout.CompareSamplerCount == 0 && layout.CompareImageCount == 0)
        {
            return push;
        }

        Assert.True(layout.UsesPushData);
        var data = new uint[layout.ShaderDataDwordCount];
        RuntimeDepthCompare.Write(data, layout, request.Resources.Info.Images, snapshot.Images, snapshot.Samplers);
        Buffer.BlockCopy(data, 0, push, (int)layout.PushDataStartDword * 4, data.Length * 4);
        return push;
    }

    /// <summary>Twin of Gen5ImageTests.ImageSampleCompareOnAColorFormatUsesOneModuleForAllSamplerFunctions: a colour
    /// format compares in the shader with the function it reads at run time, so every S# function translates to one
    /// program.</summary>
    [Theory]
    [InlineData("ImageSampleCLz")]
    [InlineData("ImageSampleC")]
    [InlineData("ImageGather4CLz")]
    public void ACompareOnAColorFormatTranslatesToOneProgramForEverySamplerFunction(string opcode)
    {
        string? first = null;
        for (var function = 0u; function < 8; function++)
        {
            Assert.True(Gen5ImageFixtures.TryCompile(opcode, Gen5ImageFixtures.ImageType2D, out var shader, out var error,
                unifiedFormat: Format8Unorm, dmask: 1, samplerWords: [function << 12, 0, 0, 0],
                inspect: (request, _) =>
                {
                    Assert.Equal(RuntimeDepthCompare.SamplerFunction, Assert.Single(request.Resources.Info.Images).EmulatedCompareFunction);
                    Assert.NotEqual(0u, request.Bindings.CompareSamplerCount);
                }), error);
            first ??= shader!.Source;
            Assert.Equal(first, shader!.Source);
        }

        Assert.Contains("0xAAu", first);
        Assert.DoesNotContain("sample_compare", first);
    }

    /// <summary>
    /// Twin of LayoutImageShaderTests.OneComparePipelineSamplesDepthThenColorWithTheBoundSamplerFunction: one program
    /// samples a 32_FLOAT T# through its native depth view and an 8_UNORM T# through the colour twin, with the S#'s
    /// function. At (3/8, 5/8) the bilinear weight of the upper-right texel of a 2x2 image is 3/16, and of the right
    /// texel of a 2x1 image 1/4; a point S# reads the nearest texel.
    /// </summary>
    [Theory]
    [InlineData(0u, true)]
    [InlineData(1u, true)]
    [InlineData(2u, true)]
    [InlineData(0u, false)]
    public void OneProgramSamplesDepthThenColorWithTheBoundSamplerFunction(uint filterMode, bool bilinear)
    {
        var registers = Registers(Format32Float, filterMode, 1, bilinear);
        var (plan, request, shader) = CompilePaired(registers);
        var info = request.Resources.Info;
        var native = Assert.Single(info.Images, static image => image.ColorCompareView >= 0);
        var nativeIndex = info.Images.IndexOf(native);
        Assert.True(native.DepthCompare);
        Assert.Equal(nativeIndex, info.Images[native.ColorCompareView].NativeCompareView);
        Assert.Equal(RuntimeDepthCompare.SamplerFunction, info.Images[native.ColorCompareView].EmulatedCompareFunction);
        Assert.Equal((uint)info.Images.Count, request.Bindings.CompareImageCount);
        Assert.NotEqual(0u, request.Bindings.CompareSamplerCount);
        if (!DeviceGate())
        {
            return;
        }

        var depth = MetalNative.CreateDepth32Texture(2, 1, [0.25f, 0.75f]);
        var color = MetalNative.CreateRawTexture(10, 2, 2, 1, [64, 64, 64, 192]); // MTLPixelFormatR8Unorm
        var samplerBinding = request.Bindings.Find(DescriptorBindingKind.Samplers)!.Resources.ToList();
        var compareElements = Enumerable.Range(0, info.Samplers.Count)
            .Where(index => info.Samplers[index].DepthCompare)
            .Select(index => samplerBinding.IndexOf(info.SamplerBinding((uint)index)))
            .ToHashSet();
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error + shader.Source);

        // The same program with the compare words as function constants: made for the bound words, and without values.
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var stated, out error,
            new Gen5MslCodegenOptions { BufferWordConstants = true }), error);
        Assert.Equal([request.Bindings.CompareSamplersDword, request.Bindings.CompareImagesDword],
            stated.BufferWordConstants.Select(static constant => constant.Dword).Order());
        Assert.True(MetalNative.TryCompileLibrary(stated.Source, out var statedLibrary, out error), error + stated.Source);
        ResourceSpecialization? first = null;
        var visibility = bilinear ? 3f / 16 : 0f;
        foreach (var (format, function, expected) in new (uint, uint, float)[]
            { (Format32Float, 1, bilinear ? 0.25f : 0), (Format32Float, 0, 0), (Format8Unorm, 0, 0), (Format8Unorm, 1, visibility),
              (Format8Unorm, 2, 0), (Format8Unorm, 3, visibility), (Format8Unorm, 4, 1 - visibility), (Format8Unorm, 5, 1),
              (Format8Unorm, 6, 1 - visibility), (Format8Unorm, 7, 1) })
        {
            registers = Registers(format, filterMode, function, bilinear);
            var snapshot = new ResourceSnapshot();
            var specialization = new ResourceSpecialization();
            Assert.True(ResourceMaterializer.Materialize(plan, new ResourceRuntimeInputs { UserData = registers },
                ref snapshot, ref specialization, out var failure), $"{failure}");
            first ??= specialization;
            Assert.Equal(first, specialization);
            // The host binds the view the CompareImages bit does not select as null (BoundImageWords).
            var usesColor = RuntimeDepthCompare.UsesColor(snapshot.Images[nativeIndex]);
            Assert.Equal(format == Format8Unorm, usesColor);
            var filter = bilinear ? 1u : 0u;
            var compareSampler = MetalNative.CreateCompareSampler(filter, function);
            var plainSampler = MetalNative.CreateFilterSampler(filter);
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
                ShaderData(request, snapshot), shader.ArgumentLayout!, 1, out var result, out _, out error,
                textureOfClass: kind => ImageDescriptorBinding.IsDepthCompare(kind) ? (usesColor ? 0 : depth) : (usesColor ? color : 0),
                samplerOfElement: element => compareElements.Contains(element) ? compareSampler : plainSampler), error);
            var value = BitConverter.UInt32BitsToSingle(BinaryPrimitives.ReadUInt32LittleEndian(result));
            output.WriteLine($"format={format} function={function} filterMode={filterMode} bilinear={bilinear} -> {value} (expected {expected})");
            Assert.Equal(expected, value);

            var push = ShaderData(request, snapshot);
            uint Word(uint dword) => BinaryPrimitives.ReadUInt32LittleEndian(
                push.AsSpan((int)(request.Bindings.PushDataStartDword + dword) * 4));
            foreach (var constants in new (uint, uint)[][]
                { [], [.. stated.BufferWordConstants.Select(constant => (constant.Index, Word(constant.Dword)))] })
            {
                // Made for the words, the function no longer reads them.
                var data = constants.Length == 0 ? push : new byte[push.Length];
                Assert.True(MetalNative.TryExecuteWithArgumentBuffer(statedLibrary, stated.EntryPoint, new byte[16],
                    data, stated.ArgumentLayout!, 1, out result, out _, out error,
                    textureOfClass: kind => ImageDescriptorBinding.IsDepthCompare(kind) ? (usesColor ? 0 : depth) : (usesColor ? color : 0),
                    samplerOfElement: element => compareElements.Contains(element) ? compareSampler : plainSampler,
                    constants: constants), error);
                Assert.Equal(expected, BitConverter.UInt32BitsToSingle(BinaryPrimitives.ReadUInt32LittleEndian(result)));
            }
        }
    }

    /// <summary>
    /// SAMPLE_C_LZ of a single-level colour image with no compare pair (no host image limits): a bilinear S# tests the
    /// four footprint texels and blends the verdicts with the bilinear weights (3/16 steps at (3/8, 5/8) over a 2x2
    /// image), a point S# tests the nearest texel; the function is read from the CompareSamplers shader data.
    /// </summary>
    [Theory]
    [InlineData(0u, true)] [InlineData(1u, true)] [InlineData(2u, true)] [InlineData(3u, true)]
    [InlineData(4u, true)] [InlineData(5u, true)] [InlineData(6u, true)] [InlineData(7u, true)]
    [InlineData(1u, false)] [InlineData(4u, false)] [InlineData(6u, false)]
    public void ABilinearSamplerFiltersTheVerdictsOfASingleLevelColorImage(uint function, bool bilinear)
    {
        var registers = Registers(Format8Unorm, 0, function, bilinear);
        var (plan, request, shader) = Compile("ImageSampleCLz", [0.5f, 0.375f, 0.625f], registers);
        var image = Assert.Single(request.Resources.Info.Images);
        Assert.Equal(RuntimeDepthCompare.SamplerFunction, image.EmulatedCompareFunction);
        Assert.False(image.DepthCompare);
        if (!DeviceGate())
        {
            return;
        }

        var color = MetalNative.CreateRawTexture(10, 2, 2, 1, [64, 64, 64, 192]); // MTLPixelFormatR8Unorm
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error + shader.Source);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
            ShaderData(request, Snapshot(plan, registers)), shader.ArgumentLayout!, 1, out var result, out _, out error,
            color, MetalNative.CreateFilterSampler(bilinear ? 1u : 0u)), error);
        float[] texels = [64 / 255f, 64 / 255f, 64 / 255f, 192 / 255f];
        // Footprint weights at (3/8, 5/8): x1 1/4, y1 3/4; a point sample reads texel (0, 1).
        float[] weights = [3f / 16, 1f / 16, 9f / 16, 3f / 16]; // (0,0) (1,0) (0,1) (1,1)
        var expected = bilinear
            ? Enumerable.Range(0, 4).Sum(texel => Compare(function, 0.5f, texels[texel]) ? weights[texel] : 0f)
            : Compare(function, 0.5f, texels[2]) ? 1f : 0f;
        output.WriteLine($"function={function} bilinear={bilinear} -> {Word(result, 0)} (expected {expected})");
        Assert.Equal(expected, Word(result, 0));
    }

    /// <summary>
    /// The fork's Ghost of Tsushima case on the run-time marker: a mipmapped 32_FLOAT T# (a depth pyramid written as
    /// colour, ResourceMaterializer.MipmappedCompare) compares in the shader, GATHER4_C_L testing each footprint texel
    /// of the given level with the S# function read at run time.
    /// </summary>
    [Theory]
    [InlineData(1u)]
    [InlineData(3u)]
    [InlineData(4u)]
    [InlineData(6u)]
    public void AMipmappedDepthFormatComparesEachGatheredTexelOfItsLevel(uint function)
    {
        const uint size = 8, levels = 4, level = 1;
        const float u = 0.40f, v = 0.65f;
        var registers = Registers(Format32Float, 0, function, false);
        // A 4-level image: LAST_LEVEL in word 3, MAX_MIP in word 5.
        registers[ImageRegister + 3] |= (levels - 1) << 16;
        registers[ImageRegister + 5] = (levels - 1) << 4;
        var extent = size >> (int)level;
        var x0 = (uint)MathF.Floor(u * extent - 0.5f);
        var y0 = (uint)MathF.Floor(v * extent - 0.5f);
        static float Value(uint mip, uint x, uint y) => mip * 1000 + y * 10 + x;
        var reference = Value(level, x0, y0 + 1) + 0.5f;
        var (plan, request, shader) = Compile("ImageGather4CL", [reference, u, v, level], registers, results: 4);
        Assert.Equal(RuntimeDepthCompare.SamplerFunction, Assert.Single(request.Resources.Info.Images).EmulatedCompareFunction);
        if (!DeviceGate())
        {
            return;
        }

        var mips = Enumerable.Range(0, (int)levels).Select(mip =>
        {
            var width = size >> mip;
            var texels = new float[width * width * 4];
            for (uint y = 0; y < width; y++)
            for (uint x = 0; x < width; x++)
                texels[(y * width + x) * 4] = Value((uint)mip, x, y);
            var bytes = new byte[texels.Length * 4];
            Buffer.BlockCopy(texels, 0, bytes, 0, bytes.Length);
            return bytes;
        }).ToArray();
        var texture = MetalNative.CreateFloatTexture(2, size, size, 1, 1, mips);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error + shader.Source);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
            ShaderData(request, Snapshot(plan, registers)), shader.ArgumentLayout!, 1, out var result, out _, out error,
            texture, MetalNative.CreatePointSampler()), error);
        (uint X, uint Y)[] footprint = [(x0, y0 + 1), (x0 + 1, y0 + 1), (x0 + 1, y0), (x0, y0)];
        for (var texel = 0; texel < 4; texel++)
        {
            var passes = Compare(function, reference, Value(level, footprint[texel].X, footprint[texel].Y));
            Assert.Equal(passes ? 1f : 0f, Word(result, texel));
        }
    }

    // s[0:3] the result buffer, s[8:15] the T#, s[16:19] the S#: the depth-compare function in word 0 bits 14:12,
    // FILTER_MODE in bits 30:29, and bilinear XY magnification and minification in word 2.
    private static uint[] Registers(uint format, uint filterMode, uint function, bool bilinear)
    {
        var registers = new uint[UserDataCount];
        registers[0] = 0x80;
        registers[2] = 16;
        registers[3] = 0x00038FAC;
        registers[ImageRegister] = 0x20;
        registers[ImageRegister + 1] = format << 20;
        registers[ImageRegister + 3] = Gen5ShaderTranslator.IdentityImageDstSelect | ImageType2D << 28;
        registers[SamplerRegister] = filterMode << 29 | function << 12;
        registers[SamplerRegister + 2] = bilinear ? 1u << 20 | 1u << 22 : 0;
        return registers;
    }

    // SAMPLE_C_LZ at (3/8, 5/8) with reference 0.5, its x stored to the result buffer, translated through a plan
    // whose host image limits admit a compare pair.
    private static (ShaderResourcePlan Plan, ShaderCompileRequest Request, Gen5MslShader Shader) CompilePaired(uint[] registers) =>
        Compile("ImageSampleCLz", [0.5f, 0.375f, 0.625f], registers, ImageLimits);

    // One MIMG instruction over the address VGPRs v0.. (given as floats), its first `results` result registers stored to
    // the result buffer, materialized from `registers` and translated.
    private static (ShaderResourcePlan Plan, ShaderCompileRequest Request, Gen5MslShader Shader) Compile(
        string opcode, float[] address, uint[] registers, StableImageDescriptorLimits limits = default, uint dmask = 1, uint results = 1)
    {
        var control = new Gen5ImageControl(dmask, 0, Enumerable.Range(0, 12).Select(static value => (uint)value).ToArray(),
            16, ImageRegister, SamplerRegister, Gen5ImageFixtures.Dim2D, false, false, false, false, false);
        var instructions = new List<Gen5ShaderInstruction>();
        uint pc = 0;
        for (uint register = 0; register < address.Length; register++)
        {
            instructions.Add(new Gen5ShaderInstruction(pc, Gen5ShaderEncoding.Vop1, "VMovB32", [],
                [Gen5Operand.Source(255, BitConverter.SingleToUInt32Bits(address[register]))], [Gen5Operand.Vector(register)], null));
            pc += 8;
        }

        instructions.Add(new Gen5ShaderInstruction(pc, Gen5ShaderEncoding.Mimg, opcode, [], [], [], control));
        pc += 8;
        for (uint component = 0; component < results; component++)
        {
            var store = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("compare-result-store",
                [0xE0700000u | component * 4, 0x80000000u | ((16u + component) << 8), SEndpgm], 0, 16));
            instructions.Add(store.Instructions[0] with { Pc = pc });
            pc += 8;
        }

        instructions.Add(new Gen5ShaderInstruction(pc, Gen5ShaderEncoding.Sopp, "SEndpgm", [SEndpgm], [], [], null));
        var program = new Gen5ShaderProgram(ShaderAddress, instructions);
        var plan = ShaderResourcePlan.Extract(program, ShaderStage.Compute, RequestHash, 0, UserDataCount, stableImageLimits: limits);
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(plan, new ResourceRuntimeInputs { UserData = registers },
            ref snapshot, ref specialization, out var failure), $"{failure}");
        var resources = ResourceMaterializer.ApplyTo(plan, specialization);
        var layout = BindingLayout.Allocate(resources.Info, BindingLayout.CollectUserDataRegisters(program, 0, UserDataCount),
            false, ShaderCompileRequest.RequiresFlattenedTable(plan, resources), false);
        var request = new ShaderCompileRequest(plan, resources, layout);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        return (plan, request, shader!);
    }

    private static ResourceSnapshot Snapshot(ShaderResourcePlan plan, uint[] registers)
    {
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(plan, new ResourceRuntimeInputs { UserData = registers },
            ref snapshot, ref specialization, out var failure), $"{failure}");
        return snapshot;
    }

    private static float Word(byte[] result, int index) =>
        BitConverter.UInt32BitsToSingle(BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(index * 4)));

    private static bool Compare(uint function, float reference, float texel) => function switch
    {
        0 => false,
        1 => reference < texel,
        2 => reference == texel,
        3 => reference <= texel,
        4 => reference > texel,
        5 => reference != texel,
        6 => reference >= texel,
        _ => true,
    };

    private bool DeviceGate()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Texture execution requires the exclusive Metal device gate.");
            return false;
        }

        Assert.True(MetalNative.IsAvailable, "The required gate needs a Metal device.");
        return true;
    }
}
