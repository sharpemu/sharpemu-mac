// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The bindless heap on the GPU (BindlessHeap, Gen5MslTranslator.BindlessHeap.cs): an image or sampler read from a heap
/// V# at a lane-chosen record takes the element of that record in the draw's heap view, marks it in the feedback
/// bitsets, reads a null element as zero, reads an integer element through the declaration of its numeric class, and a
/// 3D read of a record that holds a 2D texture takes the record's layers. The MSL twins of the SPIR-V heap tests
/// (tests/SharpEmu.ShaderCompiler.Tests/Resources/BindlessHeapTests.cs).
/// </summary>
public sealed class MetalBindlessHeapTests(ITestOutputHelper output)
{
    // MetalBindlessImageTests' waterfall: per lane, s_buffer_load_dwordx8 of the T# at key * 32 through the table V#
    // (user data block + 0x10), image_sample_l at (0.5, 0.5, layer 1.0, lod 0) dim:2D_ARRAY with the S# at +0x30,
    // the texel stored at lane * 16.
    private static readonly uint[] Sample =
    [
        0xF4080200, 0xFA000010, 0xF4080600, 0xFA000020, 0xF4080700, 0xFA000030, 0xBF8CC07F, 0x34020082,
        0x4A0202FF, 0x00014000, 0x34060084, 0xE0301000, 0x80060201, 0xBF8C3F70, 0x2C160484, 0x7E0802F0,
        0x7E0A02F0, 0x7E0C02F2, 0x7E0E0280, 0xBE86047E, 0x7E260281, 0x7EC8050B, 0xBE94047E, 0x7DA41664,
        0x8F648564, 0x7E260280, 0xF42C0304, 0xC8000000, 0xBF8CC07F, 0xF0900F28, 0x00E31404, 0xBEFE0414,
        0x7DAA2680, 0xBF89FFF3, 0xBEFE0406, 0xBF8C3F70, 0xE0781000, 0x80061403, 0xBF810000,
    ];

    // Variants, assembled with llvm-mc for gfx1030 and patched over the instructions they replace (same sizes):
    // image_load v[20:23], v[4:6], s[12:19] dmask:0xf dim:2D_ARRAY unorm at (0, 0, layer 1).
    private static uint[] Load() => Patch(Sample, (15, 0x7E080280), (16, 0x7E0A0280), (17, 0x7E0C0281), (29, 0xF0001F28), (30, 0x00031404));

    // image_get_resinfo v[20:23], v4 (lod 0), s[12:19] dmask:0xf dim:2D_ARRAY.
    private static uint[] SizeQuery() => Patch(Sample, (15, 0x7E080280), (29, 0xF0381F28), (30, 0x00031404));

    // image_sample_l at (0.5, 0.5, 1.0, lod 0) dim:3D.
    private static uint[] VolumeSample() => Patch(Sample, (29, 0xF0900F10));

    // The T# from user data (s_load_dwordx8 s[12:19] at +0x40), the S# from the table at key * 16
    // (s_lshl_b32 s100, s100, 4; s_buffer_load_dwordx4 s[28:31], s[8:11], s100).
    private static uint[] HeapSampler() => Patch(Sample, (4, 0xF40C0300), (5, 0xFA000040), (24, 0x8F648464), (26, 0xF4280704), (27, 0xC8000000));

    // The sample twice in the waterfall's block (the image_sample_l at 29-30 repeated after it, the loop's
    // s_cbranch_execnz moved back two words: -15), reading the same record under the same EXEC.
    private static uint[] DoubleSample() =>
        [.. Sample[..31], Sample[29], Sample[30], .. Patch(Sample, (33, 0xBF89FFF1))[31..]];

    // The sample of a table whose T#s lie 16 bytes into their 32-byte steps, the 16 added to the key: s_addk_i32 s100, 0x10
    // after the waterfall's shift, the loop's s_cbranch_execnz moved back a word (-14).
    private static uint[] AddedOffsetSample() => [.. Sample[..25], 0xB7E40010, .. Patch(Sample, (33, 0xBF89FFF2))[25..]];

    private static uint[] Patch(uint[] words, params (int Index, uint Word)[] patches)
    {
        var patched = words.ToArray();
        foreach (var (index, word) in patches)
            patched[index] = word;
        return patched;
    }

    private const ulong ResourceBlock = 0x1000;
    private const ulong TableAddress = 0x10000;
    private const int Entries = 4096;
    private const int Lanes = 1024;
    private const int KeyOffset = 0x14000;
    private const uint UserDataCount = 16;
    // The view's first element: the record e of the heap is element First + e.
    private const uint First = 100;

    private const uint FloatFormat = 71;
    private const uint Type2DArray = 13;
    private const uint Type3D = 10;

    private static uint[] ImageWords(uint type) =>
        [0x100u, FloatFormat << 20, 0, (type << 28) | DescriptorConstants.IdentityImageSwizzle, 1, 0, 0, 0];

    private static byte[] Guest(uint tableBytes, uint imageType)
    {
        var memory = new byte[0x40000];
        void Write(ulong address, uint[] words)
        {
            for (var index = 0; index < words.Length; index++)
                BinaryPrimitives.WriteUInt32LittleEndian(memory.AsSpan((int)address + index * 4), words[index]);
        }

        Write(ResourceBlock + 0x10, [(uint)TableAddress, 0, tableBytes, DescriptorConstants.IdentityDestinationSelect]);
        Write(ResourceBlock + 0x20, [0x30000, 0, KeyOffset + Lanes * 4, 0x00038FAC]);
        Write(ResourceBlock + 0x30, [0, 0, 0, 0]);
        Write(ResourceBlock + 0x40, ImageWords(imageType));
        return memory;
    }

    private static ShaderCompileRequest Request(uint[] words, bool bindlessHeap, out ResourceSnapshot snapshot, uint tableBytes = Entries * 32,
        uint imageType = Type2DArray, ShaderStage stage = ShaderStage.Compute, bool perPixel = false)
    {
        var guest = Guest(tableBytes, imageType);
        bool Read(ulong address, out uint word)
        {
            word = 0;
            if (address + 4 > (ulong)guest.Length) return false;
            word = BinaryPrimitives.ReadUInt32LittleEndian(guest.AsSpan((int)address));
            return true;
        }

        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("bindless-heap", words, 0, 0));
        var plan = ShaderResourcePlan.Extract(program, stage, 0x4845_4150, 0, UserDataCount, bindlessHeap: bindlessHeap);
        var userData = new uint[UserDataCount];
        userData[0] = (uint)ResourceBlock;
        snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        var inputs = new ResourceRuntimeInputs { UserData = userData, ReadMemory = Read, ReadCleanMemory = Read };
        Assert.True(ResourceMaterializer.Materialize(plan, inputs, ref snapshot, ref specialization, out var failure), $"materialize: {failure}");
        var resources = ResourceMaterializer.ApplyTo(plan, specialization);
        var layout = BindingLayout.Allocate(resources.Info, BindingLayout.CollectUserDataRegisters(program, 0, UserDataCount),
            false, ShaderCompileRequest.RequiresFlattenedTable(plan, resources), false);
        return new ShaderCompileRequest(plan, resources, layout)
        {
            WaveSize = 32,
            LocalSizeX = stage == ShaderStage.Compute ? (uint)Lanes : 1u,
            PixelGuestWave32 = stage == ShaderStage.Pixel,
            PixelPerPixelSampleInputs = perPixel,
            PixelOutputs = stage == ShaderStage.Pixel ? [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Float)] : [],
        };
    }

    // The waterfall in a pixel shader, the texel exported to mrt0 (PixelProgram of BindlessHeapSceneTests).
    private static readonly uint[] PixelSample =
    [
        0xF4080200, 0xFA000010, 0xF4080600, 0xFA000020, 0xF4080700, 0xFA000030, 0xBF8CC07F, 0x7E0202FF,
        0x00014000, 0xE0301000, 0x80060201, 0xBF8C3F70, 0x2C160484, 0x7E0802F0, 0x7E0A02F0, 0x7E0C02F2,
        0x7E0E0280, 0xBE86047E, 0x7E260281, 0x7EC8050B, 0xBE94047E, 0x7DA41664, 0x8F648564, 0x7E260280,
        0xF42C0304, 0xC8000000, 0xBF8CC07F, 0xF0900F28, 0x00E31404, 0xBEFE0414, 0x7DAA2680, 0xBF89FFF3,
        0xBEFE0406, 0xBF8C3F70, 0xF800180F, 0x17161514, 0xBF810000,
    ];

    internal static ShaderCompileRequest PixelRequest(bool perPixel) => Request(PixelSample, bindlessHeap: true, out _, stage: ShaderStage.Pixel, perPixel: perPixel);

    // A compute program keeps the atomics: it has no samples to shade.
    [Fact]
    public void AComputeProgramMarksTheHeapWithAtomics()
    {
        Assert.True(Gen5MslTranslator.TryCompileProgram(Request(Sample, bindlessHeap: true, out _), out var shader, out var error), error);

        Assert.Contains("atomic_fetch_or_explicit(&sharpemu_resources.heap_feedback", shader!.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void AHeapRecordReadsItsElementThroughTheHeapAndMarksIt()
    {
        var request = Request(Sample, bindlessHeap: true, out var snapshot);
        Assert.True(request.UsesBindlessHeap);
        Assert.Single(request.HeapImageByMemoryIndex);
        // Demand names the program's view (upstream 3b5896ee4, #1210): never 0 for a planned view, compared apart as
        // upstream's BindlessHeapTests do.
        Assert.Equal([new BindlessHeapDescriptor(false, TableAddress, Entries * 32, 0)],
            snapshot.Heaps.Select(static heap => heap with { Demand = 0 }));
        Assert.NotEqual(0ul, snapshot.Heaps[0].Demand);

        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        var layout = shader.ArgumentLayout!;
        Assert.Contains(layout.Fields, field => field.FieldKind == MslArgumentFieldKind.BindlessHeapElements);
        Assert.Contains(layout.Fields, field => field.FieldKind == MslArgumentFieldKind.BindlessHeapFeedback);
        Assert.Contains("device const ulong* heap_elements", shader.Source);
        Assert.Contains("atomic_fetch_or_explicit(&sharpemu_resources.heap_feedback[", shader.Source);
        Assert.Contains($"{BindlessHeap.CallRecordNullIndex}u", shader.Source);
        Assert.Contains("struct sharpemu_heap_texture2d_array_float_ { texture2d_array<float> texture; };", shader.Source);
        // A sample of a class with integer forms reads only a float element.
        Assert.Contains($"& {BindlessHeap.ClassMask}u", shader.Source);
    }

    // Without the heap the same table is a V#-described bindless table, and the source has no heap at all.
    [Fact]
    public void WithoutTheHeapTheTableIsABindlessTable()
    {
        var request = Request(Sample, bindlessHeap: false, out var snapshot);
        Assert.False(request.UsesBindlessHeap);
        Assert.Single(snapshot.BindlessImages);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        Assert.DoesNotContain("heap_", shader.Source);
        Assert.DoesNotContain(shader.ArgumentLayout!.Fields, field => field.FieldKind is MslArgumentFieldKind.BindlessHeapElements or
            MslArgumentFieldKind.BindlessHeapFeedback);
    }

    // Every index a shader may form stays in its own array: a heap record, a call record after those, the null element.
    [Fact]
    public void AnArrayOfTheElementTableHoldsEveryIndex()
    {
        Assert.True(Gen5MslArgumentLayout.HeapElementsPerArray > BindlessHeap.CallRecordNullIndex);
        Assert.True(BindlessHeap.CallRecordNullIndex > BindlessHeap.CallRecordFirstIndex);
        Assert.True(BindlessHeap.CallRecordFirstIndex >= BindlessHeap.Capacity);
    }

    [Fact]
    public void AHeapSamplerReadsItsElementFromTheSamplerArray()
    {
        var request = Request(HeapSampler(), bindlessHeap: true, out _, tableBytes: Entries * 16);
        Assert.Single(request.HeapSamplerByMemoryIndex);
        Assert.Empty(request.HeapImageByMemoryIndex);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        Assert.Contains("struct sharpemu_heap_sampler { sampler state; };", shader.Source);
        Assert.Contains($"{(uint)BindlessHeap.SamplerSlot * Gen5MslArgumentLayout.HeapElementsPerArray}u", shader.Source);
    }

    // ---------------------------------------------------------------- on the GPU

    private bool DeviceGate()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1")
        {
            Assert.True(MetalNative.IsAvailable);
            return true;
        }

        output.WriteLine("Bindless heap execution requires the exclusive Metal device gate.");
        return false;
    }

    // Lane l reads record Key(l): every record of the heap over four passes, keys past the view in the fifth.
    private static int Key(int pass, int lane) => pass < 4 ? (pass * Lanes + lane) * 1237 % Entries : Entries + lane * 13;

    private static uint Texel(int texture, int component) => BitConverter.SingleToUInt32Bits(texture * 4 + component + 0.25f);

    private static nint LayeredTexture(nuint format, uint[] texel) =>
        MetalNative.CreateTexelTexture(format, MetalNative.TextureType2DArray, 2, [.. Enumerable.Repeat(0xDEADu, 4), .. texel]);

    // Runs the program over five passes of keys with the given element table and class words; returns per pass the
    // lanes' four result words and the feedback words after the pass. The code in place and the code in functions
    // (HeapHelperThreshold) have to give the same words.
    private List<(int[] Keys, uint[] Result, uint[] Feedback)> Run(ShaderCompileRequest request, ResourceSnapshot snapshot, byte[] elements,
        IReadOnlyList<nint> residents, uint[] classes, nint texture = 0, Func<DescriptorBindingKind, nint>? textureOfClass = null)
    {
        var inPlace = Run(request, snapshot, elements, residents, classes, new Gen5MslCodegenOptions { HeapHelperThreshold = 0 }, texture, textureOfClass);
        var called = Run(request, snapshot, elements, residents, classes, new Gen5MslCodegenOptions { HeapHelperThreshold = 1 }, texture, textureOfClass);
        for (var pass = 0; pass < inPlace.Count; pass++)
        {
            Assert.Equal(inPlace[pass].Result, called[pass].Result);
            Assert.Equal(inPlace[pass].Feedback, called[pass].Feedback);
        }

        return called;
    }

    private static List<(int[] Keys, uint[] Result, uint[] Feedback)> Run(ShaderCompileRequest request, ResourceSnapshot snapshot, byte[] elements,
        IReadOnlyList<nint> residents, uint[] classes, Gen5MslCodegenOptions options, nint texture, Func<DescriptorBindingKind, nint>? textureOfClass)
    {
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        Assert.Equal(options.HeapHelperThreshold != 0, shader!.Source.Contains(" sharpemu_heap_record(", StringComparison.Ordinal));
        Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out var library, out error), error);
        var layout = request.Bindings;
        var shaderData = new uint[Math.Max(layout.ShaderDataDwordCount, 1)];
        for (var index = 0; index < layout.UserDataRegisters.Count; index++)
            shaderData[index] = snapshot.UserData[(int)layout.UserDataRegisters[index]];
        var view = HeapView.Of(snapshot.Heaps[0], First, snapshot.Heaps[0].ViewRecords);
        shaderData[layout.HeapViewsDword] = view.Word0;
        shaderData[layout.HeapViewsDword + 1] = view.Word1;
        var pushData = new byte[PushData.ByteSize];
        for (var index = 0; layout.UsesPushData && index < layout.ShaderDataDwordCount; index++)
            BinaryPrimitives.WriteUInt32LittleEndian(pushData.AsSpan((int)(layout.PushDataStartDword + index) * 4), shaderData[index]);

        var heapElements = MetalNative.CreateHeapElements(elements, residents);
        var runs = new List<(int[], uint[], uint[])>();
        for (var pass = 0; pass < 5; pass++)
        {
            var feedbackWords = new uint[BindlessHeap.FeedbackWords];
            classes.CopyTo(feedbackWords, (int)BindlessHeap.ClassWordBase);
            var feedback = MetalNative.CreateHeapFeedback(feedbackWords);
            var keys = Enumerable.Range(0, Lanes).Select(lane => Key(pass, lane)).ToArray();
            var data = new byte[KeyOffset + Lanes * 4];
            for (var lane = 0; lane < Lanes; lane++)
                BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(KeyOffset + lane * 4), (uint)keys[lane] << 4);
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, data, pushData, shader.ArgumentLayout!, Lanes,
                out var result, out _, out error, texture: texture, sampler: MetalNative.CreatePointSampler(),
                tables: [MetalNative.CreateWordTable(DescriptorBindingKind.ShaderData, shaderData)], textureOfClass: textureOfClass,
                heap: (heapElements, feedback)), error);
            var words = new uint[Lanes * 4];
            Buffer.BlockCopy(result, 0, words, 0, words.Length * 4);
            runs.Add((keys, words, MetalNative.ReadWords(feedback)));
        }

        return runs;
    }

    private static void SetElement(byte[] elements, int slot, uint element, nint texture) =>
        BinaryPrimitives.WriteUInt64LittleEndian(elements.AsSpan((int)(((uint)slot * Gen5MslArgumentLayout.HeapElementsPerArray + element) * 8)),
            texture == 0 ? 0 : MetalNative.ResourceId(texture));

    // The elements a pass marks in one array: each in-view record's element, and the null element for keys past it.
    private static void AssertMarks(uint[] feedback, int slot, IEnumerable<uint> elements, int pass)
    {
        var expected = new uint[BindlessHeap.FeedbackWordsPerArray];
        foreach (var element in elements)
            expected[element >> 5] |= 1u << (int)(element & 31);
        for (var word = 0; word < expected.Length; word++)
        {
            var actual = feedback[slot * (int)BindlessHeap.FeedbackWordsPerArray + word];
            Assert.True(expected[word] == actual, $"pass {pass} slot {slot} mark word {word}: expected 0x{expected[word]:X8}, marked 0x{actual:X8}");
        }
    }

    private static uint ElementOf(int key) => key < Entries ? First + (uint)key : BindlessHeap.CallRecordNullIndex;

    private static void AssertLane(uint[] result, int pass, int lane, int key, uint[] expected)
    {
        for (var component = 0; component < 4; component++)
        {
            var actual = result[lane * 4 + component];
            Assert.True(expected[component] == actual,
                $"pass {pass} lane {lane} key {key} component {component}: expected 0x{expected[component]:X8}, read 0x{actual:X8}");
        }
    }

    // A record read twice in one block under the same EXEC is marked once, as the SPIR-V translator's MarkHeapRecord
    // leaves out a repeated mark within a block (HeapMarks): the second read reuses the first one's record index.
    [Fact]
    public void ARecordReadTwiceInABlockIsMarkedOnce()
    {
        static int Count(string source, string text) => (source.Length - source.Replace(text, string.Empty, StringComparison.Ordinal).Length) / text.Length;
        const string Mark = "atomic_fetch_or_explicit(&sharpemu_resources.heap_feedback[";
        Assert.True(Gen5MslTranslator.TryCompileProgram(Request(Sample, bindlessHeap: true, out _), out var single, out var error), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(Request(DoubleSample(), bindlessHeap: true, out _), out var twice, out error), error);
        // A read past the view also ORs the request flag (ReportHeapRecordRequest), once per record index as the mark.
        const string RequestMax = "atomic_fetch_max_explicit(&sharpemu_resources.heap_feedback[";
        var requests = Gen5MslTranslator.HeapRequestsEnabled ? 1 : 0;
        Assert.Equal(requests, Count(single!.Source, RequestMax));
        Assert.Equal(requests, Count(twice!.Source, RequestMax));
        Assert.Equal(1 + requests, Count(single.Source, Mark));
        Assert.Equal(1 + requests, Count(twice.Source, Mark));
        Assert.Equal(2 * Count(single.Source, ".sample("), Count(twice.Source, ".sample("));
    }

    // Record e holds texture (e * 37) % 64, except every seventh, whose element is null; keys past the view read the null
    // element. Every read element is marked, and nothing else; also when the block reads each record twice and marks it
    // once (ARecordReadTwiceInABlockIsMarkedOnce).
    // So it is when the program adds the descriptor's offset in a record to its key (AddedOffsetSample).
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void EveryLaneReadsTheElementOfItsRecordAndMarksIt(bool twice, bool addedOffset)
    {
        if (!DeviceGate()) return;

        var request = Request(twice ? DoubleSample() : addedOffset ? AddedOffsetSample() : Sample, bindlessHeap: true, out var snapshot);
        var slot = BindlessHeap.ImageSlot(ImageDescriptorBinding.ForImage(request.Resources.Info.Images[0])!.Value);
        Assert.Equal(BindlessHeap.VolumeLayerSlot, slot);
        var textures = Enumerable.Range(0, 64)
            .Select(texture => LayeredTexture(MetalNative.PixelFormatRgba32Float, [.. Enumerable.Range(0, 4).Select(component => Texel(texture, component))]))
            .ToArray();
        int TextureOf(int record) => record % 7 == 3 ? -1 : record * 37 % 64;
        var elements = new byte[BindlessHeap.ArrayCount * Gen5MslArgumentLayout.HeapElementsPerArray * 8];
        for (var record = 0; record < Entries; record++)
            SetElement(elements, slot, First + (uint)record, TextureOf(record) < 0 ? 0 : textures[TextureOf(record)]);
        // The next array is full: the null element lies after the call records of its own array, not in this one.
        for (var element = 0u; element < BindlessHeap.LogicalElements; element++)
            SetElement(elements, slot + 1, element, textures[1]);

        var nullArray = LayeredTexture(MetalNative.PixelFormatRgba32Float, new uint[4]);
        foreach (var (pass, (keys, result, feedback)) in Run(request, snapshot, elements, textures, [], nullArray).Index())
        {
            for (var lane = 0; lane < Lanes; lane++)
            {
                var texture = keys[lane] < Entries ? TextureOf(keys[lane]) : -1;
                AssertLane(result, pass, lane, keys[lane], texture < 0 ? new uint[4] : [.. Enumerable.Range(0, 4).Select(component => Texel(texture, component))]);
            }

            AssertMarks(feedback, slot, keys.Select(ElementOf), pass);
            // A key past the view raises the view's request word (indexed by its first element) to the records it needs,
            // and sets the request flag; reads inside the view leave both zero (upstream 458c18e18).
            var past = keys.Where(key => key >= Entries).ToArray();
            var requested = Gen5MslTranslator.HeapRequestsEnabled && past.Length != 0;
            Assert.Equal(requested ? (uint)past.Max() + 1 : 0u, feedback[BindlessHeap.ImageRequestWordBase + First]);
            Assert.Equal(requested ? 1u : 0u, feedback[BindlessHeap.RequestFlagWord]);
            Assert.Equal(0u, feedback[BindlessHeap.SamplerRequestWordBase + First]);
        }
    }

    // A load of a class with integer forms reads each element through the declaration of the numeric class the host
    // recorded for it (float, uint or sint texels, bit for bit); a null element of any class reads zero.
    [Fact]
    public void AnIntegerElementIsReadThroughItsNumericClass()
    {
        if (!DeviceGate()) return;

        var request = Request(Load(), bindlessHeap: true, out var snapshot);
        var slot = BindlessHeap.ImageSlot(ImageDescriptorBinding.ForImage(request.Resources.Info.Images[0])!.Value);
        Assert.True(BindlessHeap.HoldsIntegers(slot));
        var (elements, classes, textures) = MixedClassHeap(slot);
        var nullArray = LayeredTexture(MetalNative.PixelFormatRgba32Float, new uint[4]);
        foreach (var (pass, (keys, result, feedback)) in Run(request, snapshot, elements, textures, classes, nullArray).Index())
        {
            for (var lane = 0; lane < Lanes; lane++)
            {
                var key = keys[lane];
                var present = key < Entries && MixedClassOf(key) is not null;
                AssertLane(result, pass, lane, key, present ? [.. Enumerable.Range(0, 4).Select(component => MixedClassTexel(key, component))] : new uint[4]);
            }

            AssertMarks(feedback, slot, keys.Select(ElementOf), pass);
        }
    }

    // A heap of float, uint and sint textures by turns, every fifth record null.
    private static readonly (ImageNumericClass Class, nuint Format)[] MixedClasses =
    [
        (ImageNumericClass.Float, MetalNative.PixelFormatRgba32Float),
        (ImageNumericClass.Uint, MetalNative.PixelFormatRgba32Uint),
        (ImageNumericClass.Sint, 124 /* MTLPixelFormatRGBA32Sint */),
    ];

    private static uint MixedClassTexel(int record, int component) => 0x4000_0000u + (uint)(record * 4 + component);

    private static ImageNumericClass? MixedClassOf(int record) => record % 5 == 4 ? null : MixedClasses[record % 3].Class;

    private static (byte[] Elements, uint[] Classes, List<nint> Textures) MixedClassHeap(int slot)
    {
        var elements = new byte[BindlessHeap.ArrayCount * Gen5MslArgumentLayout.HeapElementsPerArray * 8];
        var classes = new uint[BindlessHeap.ClassWords];
        var textures = new List<nint>();
        for (var record = 0; record < Entries; record++)
        {
            var element = First + (uint)record;
            if (MixedClassOf(record) is not { } numericClass)
                continue;
            var texture = LayeredTexture(MixedClasses[record % 3].Format, [.. Enumerable.Range(0, 4).Select(component => MixedClassTexel(record, component))]);
            textures.Add(texture);
            SetElement(elements, slot, element, texture);
            classes[element >> (int)BindlessHeap.ClassWordShift] |=
                BindlessHeap.ClassCode(numericClass) << (int)((element & (BindlessHeap.ClassesPerWord - 1)) * BindlessHeap.ClassBits);
        }

        return (elements, classes, textures);
    }

    // The forms a load of a heap record takes: some components, half-sized components, a mip operand, half-sized
    // addresses and the size query. Run compares each one's code in place with the function it calls instead.
    [Theory]
    [InlineData("dmask 1101", 0xF0001D28u, 0x00031404u)]
    [InlineData("dmask 0100", 0xF0001428u, 0x00031404u)]
    [InlineData("d16", 0xF0001F28u, 0x80031404u)]
    [InlineData("d16 dmask 0111", 0xF0001728u, 0x80031404u)]
    [InlineData("mip", 0xF0041F28u, 0x00031404u)]
    [InlineData("a16", 0xF0001F28u, 0x40031404u)]
    [InlineData("size", 0xF0381F28u, 0x00031404u)]
    [InlineData("size dmask 1001", 0xF0380928u, 0x00031404u)]
    public void EveryLoadFormReadsTheSameInAFunction(string form, uint first, uint second)
    {
        if (!DeviceGate()) return;

        // The four result registers start as zero, since a form may leave some of them alone.
        var words = Load();
        words = [.. words[..13], 0x7E280280, 0x7E2A0280, 0x7E2C0280, 0x7E2E0280, .. Patch(words, (29, first), (30, second))[13..]];
        var request = Request(words, bindlessHeap: true, out var snapshot);
        var slot = BindlessHeap.ImageSlot(ImageDescriptorBinding.ForImage(request.Resources.Info.Images[0])!.Value);
        var (elements, classes, textures) = MixedClassHeap(slot);
        var nullArray = LayeredTexture(MetalNative.PixelFormatRgba32Float, new uint[4]);
        var runs = Run(request, snapshot, elements, textures, classes, nullArray);
        Assert.True(runs[0].Result.Any(static word => word != 0), form);
    }

    // The waterfall of a program (from the save of EXEC to its restore) over and over, each time with the last result
    // folded into v24, whose value the program stores in the end.
    private static uint[] Repeat(uint[] words, int times)
    {
        var first = Array.IndexOf(words, 0xBE86047Eu);
        var last = Array.IndexOf(words, 0xBEFE0406u);
        var repeated = new List<uint>(words[..first]) { 0x7E300280 };        // v_mov_b32 v24, 0
        for (var time = 0; time < times; time++)
        {
            repeated.AddRange(words[first..(last + 1)]);
            repeated.Add(0x3A303114);                                         // v_xor_b32 v24, v20, v24
        }

        repeated.Add(0x7E280318);                                             // v_mov_b32 v20, v24
        repeated.AddRange(words[(last + 1)..]);
        return [.. repeated];
    }

    // A program with many heap accesses holds their code once: Metal compiles every copy, and 200 loads in place took it
    // seconds. One with few keeps it in place, as before. The budgets include the guest's loop around the access, which is
    // most of what is left (measured: 2,653 a load and 3,868 a sample).
    [Fact]
    public void ManyHeapAccessesShareTheirCode()
    {
        static string Source(uint[] words, Gen5MslCodegenOptions? options = null)
        {
            Assert.True(Gen5MslTranslator.TryCompileProgram(Request(words, bindlessHeap: true, out _), out var shader, out var error, options), error);
            return shader!.Source;
        }

        var never = new Gen5MslCodegenOptions { HeapHelperThreshold = 0 };
        foreach (var (words, perAccess) in new[] { (Load(), 3200), (Sample, 4400) })
        {
            Assert.Equal(Source(words, never), Source(words));

            var few = Source(Repeat(words, 40));
            var many = Source(Repeat(words, 120));
            var added = (many.Length - few.Length) / 80;
            var addedInPlace = (Source(Repeat(words, 120), never).Length - Source(Repeat(words, 40), never).Length) / 80;
            output.WriteLine($"{added} characters an access with its loop, {addedInPlace} in place");
            Assert.InRange(added, 1, perAccess);
            Assert.True(added < addedInPlace);
            Assert.True(System.Text.RegularExpressions.Regex.Matches(many, @"static uint4 sharpemu_heap_load_\d+\(").Count <= 1);
        }
    }

    // Many accesses one after another give the same results and marks from the functions as in place.
    [Fact]
    public void ManyHeapLoadsReadTheSameInAFunction()
    {
        if (!DeviceGate()) return;

        var request = Request(Repeat(Load(), 33), bindlessHeap: true, out var snapshot);
        var slot = BindlessHeap.ImageSlot(ImageDescriptorBinding.ForImage(request.Resources.Info.Images[0])!.Value);
        var (elements, classes, textures) = MixedClassHeap(slot);
        var nullArray = LayeredTexture(MetalNative.PixelFormatRgba32Float, new uint[4]);
        foreach (var (pass, (keys, _, feedback)) in Run(request, snapshot, elements, textures, classes, nullArray).Index())
            AssertMarks(feedback, slot, keys.Select(ElementOf), pass);
    }

    // A heap record's format is only known when the shader runs (the materializer leaves the image's PackedFormat
    // unset even when the table holds typed records), so a PCK load has no texel layout: it is refused, not read as the
    // zero of a null T# as before; upstream refuses the float view of an unknown format (TryGetRawImageComponents).
    // image_load_pck / image_load_mip_pck v[20:23], v[4:7], s[12:19] dmask:0xf dim:2D_ARRAY.
    [Theory]
    [InlineData(0xF0081F28u)]
    [InlineData(0xF0101F28u)]
    public void APackedLoadOfAnUnknownRecordFormatIsRefused(uint load)
    {
        var request = Request(Patch(Load(), (29, load)), bindlessHeap: true, out _);
        Assert.True(request.UsesBindlessHeap);
        Assert.Equal(DescriptorConstants.InvalidFormat, request.Resources.Info.Images[0].PackedFormat);
        Assert.False(Gen5MslTranslator.TryCompileProgram(request, out _, out var error));
        Assert.Contains("bindless heap record whose format", error);
    }

    // IMAGE_GET_RESINFO reports the T#'s own size whatever dimension it names; compilers commonly encode it 1D. A 1D heap
    // query reads the record through the 2D-array class (upstream d06586e7f), whose element every one-row, 2D and
    // 2D-array texture has; the 1D array stays empty here. image_get_resinfo v[20:23], v4, s[12:19] dmask:0xf dim:1D.
    [Fact]
    public void AOneDimensionalSizeQueryReadsTheRecordsLayeredElement()
    {
        if (!DeviceGate()) return;

        var request = Request(Patch(SizeQuery(), (29, 0xF0381F00)), bindlessHeap: true, out var snapshot, imageType: 8);
        var slot = BindlessHeap.ImageSlot(ImageDescriptorBinding.ForImage(request.Resources.Info.Images[0])!.Value);
        Assert.Equal(BindlessHeap.OneDimensionalSlot, slot);
        var texture = LayeredTexture(MetalNative.PixelFormatRgba32Float, new uint[4]);
        var elements = new byte[BindlessHeap.ArrayCount * Gen5MslArgumentLayout.HeapElementsPerArray * 8];
        for (var record = 0; record < Entries; record += 2)
            SetElement(elements, BindlessHeap.VolumeLayerSlot, First + (uint)record, texture);

        foreach (var (pass, (keys, result, feedback)) in Run(request, snapshot, elements, [texture], [], texture).Index().Take(2))
        {
            for (var lane = 0; lane < Lanes; lane++)
            {
                var key = keys[lane];
                AssertLane(result, pass, lane, key, key < Entries && key % 2 == 0 ? [1u, 1u, 2u, 1u] : new uint[4]);
            }

            // The query marks the layered element it read, which is the one the host makes resident.
            AssertMarks(feedback, BindlessHeap.VolumeLayerSlot, keys.Select(ElementOf), pass);
        }
    }

    // The size query of an element reports its texture's extent, layers and levels; a null element reports zero.
    [Fact]
    public void ANullElementReportsNoSize()
    {
        if (!DeviceGate()) return;

        var request = Request(SizeQuery(), bindlessHeap: true, out var snapshot);
        var slot = BindlessHeap.ImageSlot(ImageDescriptorBinding.ForImage(request.Resources.Info.Images[0])!.Value);
        var texture = LayeredTexture(MetalNative.PixelFormatRgba32Float, new uint[4]);
        var elements = new byte[BindlessHeap.ArrayCount * Gen5MslArgumentLayout.HeapElementsPerArray * 8];
        for (var record = 0; record < Entries; record += 2)
            SetElement(elements, slot, First + (uint)record, texture);

        foreach (var (pass, (keys, result, _)) in Run(request, snapshot, elements, [texture], [], texture).Index())
        {
            for (var lane = 0; lane < Lanes; lane++)
            {
                var key = keys[lane];
                AssertLane(result, pass, lane, key, key < Entries && key % 2 == 0 ? [1u, 1u, 2u, 1u] : new uint[4]);
            }
        }
    }

    // A 3D read takes the record's 3D element; a record whose 3D element is null (it holds a 2D texture) is read through
    // its 2D-array element, the third coordinate as the layer; a record null in both reads zero. Only the reads that fall
    // back mark the 2D-array element.
    [Fact]
    public void AVolumeReadOfALayeredRecordReadsItsLayer()
    {
        if (!DeviceGate()) return;

        var request = Request(VolumeSample(), bindlessHeap: true, out var snapshot, imageType: Type3D);
        Assert.Equal(BindlessHeap.VolumeSlot, BindlessHeap.ImageSlot(ImageDescriptorBinding.ForImage(request.Resources.Info.Images[0])!.Value));
        var volume = MetalNative.CreateFloatTexture(7, 1, 1, 1, 1,
            [[.. Enumerable.Range(0, 4).SelectMany(component => BitConverter.GetBytes(Texel(1, component)))]]);
        var layered = LayeredTexture(MetalNative.PixelFormatRgba32Float, [.. Enumerable.Range(0, 4).Select(component => Texel(2, component))]);
        var elements = new byte[BindlessHeap.ArrayCount * Gen5MslArgumentLayout.HeapElementsPerArray * 8];
        for (var record = 0; record < Entries; record++)
        {
            if (record % 3 == 0) SetElement(elements, BindlessHeap.VolumeSlot, First + (uint)record, volume);
            if (record % 3 == 1) SetElement(elements, BindlessHeap.VolumeLayerSlot, First + (uint)record, layered);
        }

        foreach (var (pass, (keys, result, feedback)) in Run(request, snapshot, elements, [volume, layered], [], volume).Index())
        {
            for (var lane = 0; lane < Lanes; lane++)
            {
                var key = keys[lane];
                var texture = key >= Entries ? -1 : key % 3 == 0 ? 1 : key % 3 == 1 ? 2 : -1;
                AssertLane(result, pass, lane, key, texture < 0 ? new uint[4] : [.. Enumerable.Range(0, 4).Select(component => Texel(texture, component))]);
            }

            AssertMarks(feedback, BindlessHeap.VolumeSlot, keys.Select(ElementOf), pass);
            AssertMarks(feedback, BindlessHeap.VolumeLayerSlot, keys.Where(key => key >= Entries || key % 3 != 0).Select(ElementOf), pass);
        }
    }

    // The sampler a record names filters the read: records alternate a nearest and a linear sampler over a two-texel
    // row, sampled at its middle. Keys past the view read the null sampler the host fills the array with (nearest).
    [Fact]
    public void AHeapSamplerFiltersWithTheSamplerItsRecordNames()
    {
        if (!DeviceGate()) return;

        var request = Request(HeapSampler(), bindlessHeap: true, out var snapshot, tableBytes: Entries * 16);
        var left = Enumerable.Range(0, 4).Select(component => 2f + component).ToArray();
        var right = Enumerable.Range(0, 4).Select(component => 10f + component * 4).ToArray();
        var row = left.Concat(right).SelectMany(BitConverter.GetBytes).ToArray();
        var texture = MetalNative.CreateFloatTexture(3, 2, 1, 2, 1, [[.. new byte[row.Length], .. row]]);
        var nearest = MetalNative.CreateFilterSampler(0);
        var linear = MetalNative.CreateFilterSampler(1);
        var elements = new byte[BindlessHeap.ArrayCount * Gen5MslArgumentLayout.HeapElementsPerArray * 8];
        for (var element = 0u; element < Gen5MslArgumentLayout.HeapElementsPerArray; element++)
        {
            var record = (int)element - (int)First;
            var sampler = record >= 0 && record < Entries && record % 2 == 1 ? linear : nearest;
            BinaryPrimitives.WriteUInt64LittleEndian(elements.AsSpan((int)(((uint)BindlessHeap.SamplerSlot * Gen5MslArgumentLayout.HeapElementsPerArray + element) * 8)),
                MetalNative.ResourceId(sampler));
        }

        foreach (var (pass, (keys, result, feedback)) in Run(request, snapshot, elements, [], [], texture).Index())
        {
            for (var lane = 0; lane < Lanes; lane++)
            {
                var key = keys[lane];
                var filtered = key < Entries && key % 2 == 1;
                AssertLane(result, pass, lane, key,
                    [.. Enumerable.Range(0, 4).Select(component => BitConverter.SingleToUInt32Bits(filtered ? (left[component] + right[component]) / 2 : right[component]))]);
            }

            AssertMarks(feedback, BindlessHeap.SamplerSlot, keys.Select(ElementOf), pass);
        }
    }

    // The sample in a loop that can run once (Gen5OnePassWaterfallAnalysis), its level that of the quad: v4 = the lane's number,
    // s6 = s20 = exec, then a pass for each key: v_readfirstlane, v_cmpx_eq, the T# at key * 32, image_sample, s20 less the pass's
    // lanes, exec = s20, s_cbranch_scc1; exec = s6.
    private static uint[] QuadLevelSample() =>
    [
        .. Patch(Sample, (15, 0x7E080D00))[..19], 0xBE86037E, 0xBE94037E, 0x7EC8050B, 0x7DA41664, 0x8F648564, 0xF42C0304, 0xC8000000, 0xBF8CC07F,
        0xF0800F28, 0x00E31404, 0x8A147E14, 0xBEFE0314, 0xBF85FFF5, 0xBEFE0306, .. Sample[35..],
    ];

    // Lanes of a quad that find a null texture leave the others. The level is the quad's all the same: neighbours are four texels and
    // more apart, so it is the last one, where a derivative without the lanes that left would be zero and give the first.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AQuadsLevelDoesNotDependOnWhichLanesHaveATexture(bool onePass)
    {
        if (!DeviceGate()) return;

        var request = Request(QuadLevelSample(), bindlessHeap: true, out var snapshot);
        var slot = BindlessHeap.ImageSlot(ImageDescriptorBinding.ForImage(request.Resources.Info.Images[0])!.Value);
        byte[] Level(int texture, int level, int texels) =>
            [.. Enumerable.Range(0, texels * 2 * 4).SelectMany(index => BitConverter.GetBytes(BitConverter.UInt32BitsToSingle(Texel(texture + level * 100, index % 4))))];
        var textures = Enumerable.Range(0, 64)
            .Select(texture => MetalNative.CreateFloatTexture(3, 4, 4, 2, 1, [Level(texture, 0, 16), Level(texture, 1, 4), Level(texture, 2, 1)]))
            .ToArray();
        int TextureOf(int record) => record % 7 == 3 ? -1 : record * 37 % 64;
        var elements = new byte[BindlessHeap.ArrayCount * Gen5MslArgumentLayout.HeapElementsPerArray * 8];
        for (var record = 0; record < Entries; record++)
            SetElement(elements, slot, First + (uint)record, TextureOf(record) < 0 ? 0 : textures[TextureOf(record)]);

        var options = new Gen5MslCodegenOptions { HeapHelperThreshold = 0, OnePassWaterfalls = onePass };
        var nullArray = LayeredTexture(MetalNative.PixelFormatRgba32Float, new uint[4]);
        foreach (var (pass, (keys, result, _)) in Run(request, snapshot, elements, textures, [], options, nullArray, null).Index())
        {
            for (var lane = 0; lane < Lanes; lane++)
            {
                var texture = keys[lane] < Entries ? TextureOf(keys[lane]) : -1;
                AssertLane(result, pass, lane, keys[lane],
                    texture < 0 ? new uint[4] : [.. Enumerable.Range(0, 4).Select(component => Texel(texture + 200, component))]);
            }
        }
    }

    [Theory]
    [InlineData(ShaderStage.Compute, "simd_shuffle(")]
    [InlineData(ShaderStage.Pixel, "dfdx(")]
    public void AQuadsDerivativeIsTakenBeforeTheLanesPart(ShaderStage stage, string derivative)
    {
        var request = Request(QuadLevelSample(), bindlessHeap: true, out _, stage: stage);
        string Body(bool onePass)
        {
            Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error,
                new Gen5MslCodegenOptions { HeapHelperThreshold = 0, OnePassWaterfalls = onePass }), error);
            return shader!.Source[shader.Source.IndexOf($" {shader.EntryPoint}(", StringComparison.Ordinal)..];
        }

        var source = Body(onePass: true);
        var branch = source.IndexOf("].texture;", StringComparison.Ordinal);
        Assert.InRange(source.IndexOf(derivative, StringComparison.Ordinal), 0, branch);
        Assert.True(source.IndexOf("gradient2d(", StringComparison.Ordinal) > branch);
        Assert.Equal(stage == ShaderStage.Compute, Body(onePass: false).Contains("gradient2d(", StringComparison.Ordinal));
    }
}
