// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// The formatted stores of a large compute program read their buffer's word 3 when they run (BufferResource.FormatSlot,
// ShaderResourcePlan.RuntimeStoreFormatInstructions): one module writes, for every format, the bytes of the module with that
// format baked in.
public sealed class MslRuntimeFormatStoreTests(ITestOutputHelper output)
{
    private const int BufferBytes = 4096;
    private const int ValuesOffset = 384;
    // Bytes between the dwords of an element in the swizzled buffer: eight indices of four bytes.
    private const int Spread = 8;
    private const uint Identity = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    private const uint StoreFormatX = 0xE0101000, StoreFormatD16X = 0xE2101000;

    // Floats in and out of the normalized range, beyond a half and not a number, and integers of several widths.
    private static readonly uint[] Values =
    [
        0x3F000000, 0xBF800000, 0x3E99999A, 0x3F800000,
        0x477FF000, 0xFF800000, 0x7FC00000, 0x33800000,
        0x00000001, 0xFFFFFFFF, 0x0000FFFF, 0x80000000,
        0x12345678, 0x000000FF, 0x000003FF, 0x3C00BC00,
    ];

    private static readonly uint[] StoreFormats =
        [.. Enumerable.Range(1, 127).Select(format => (uint)format).Where(format => Gfx10UnifiedFormat.TryDecodeBuffer(format, out _, out _))];

    public static TheoryData<uint, bool, bool, bool> Stores()
    {
        var cases = new TheoryData<uint, bool, bool, bool>();
        for (uint components = 1; components <= 4; components++)
        {
            cases.Add(components, false, false, true);
            cases.Add(components, true, false, true);
        }

        // A swizzled buffer, whose dwords land apart, and the slot a layout without portable words has.
        cases.Add(4, false, true, true);
        cases.Add(3, true, true, true);
        cases.Add(4, false, false, false);
        return cases;
    }

    [Theory]
    [MemberData(nameof(Stores))]
    public void EveryFormatStoresWhatItsOwnModuleStores(uint components, bool d16, bool swizzled, bool portable)
    {
        var (runtime, runtimeLayout) = Compile(null);
        Assert.Contains("sharpemu_format_pack(", runtime.Source);
        if (!MetalNative.IsAvailable)
        {
            Assert.False(Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "A Metal device is required for run-time store formats.");
            output.WriteLine("No Metal device; run-time store formats not executed.");
            return;
        }

        var data = Enumerable.Repeat((byte)0xCC, BufferBytes).ToArray();
        for (var value = 0; value < Values.Length; value++)
            BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan((ValuesOffset + value * 4) * (swizzled ? Spread : 1)), Values[value]);
        // Aligned, on each byte of a dword, and over the end by some of its components.
        var end = (uint)(swizzled ? BufferBytes / Spread : BufferBytes);
        uint[] offsets = [32, 33, 34, 35, end - 16, end - 12, end - 6, end - 1, end];
        (uint Offset, uint Value)[] places = [.. from offset in offsets
                                                 from value in Enumerable.Range(0, Values.Length / 4)
                                                 select (offset, (uint)(ValuesOffset + value * 16))];
        Assert.True(MetalNative.TryCompileLibrary(runtime.Source, out var library, out var error), error);
        var written = 0;
        foreach (var format in StoreFormats)
        {
            var (baked, bakedLayout) = Compile(format);
            Assert.DoesNotContain("sharpemu_format_pack(", baked.Source);
            var expected = Execute(baked, bakedLayout, null, format);
            var actual = Execute(runtime, runtimeLayout, library, format);
            for (var place = 0; place < places.Length; place++)
            {
                Assert.True(expected[place].AsSpan().SequenceEqual(actual[place]),
                    $"format {format} at {places[place].Offset}, value {places[place].Value}: {Differences(expected[place], actual[place])}");
                written += expected[place].AsSpan().SequenceEqual(data) ? 0 : 1;
            }

            // An element at an odd address is the aligned one's bytes moved: nothing beside them changes, however the format's
            // components lie in their bytes. Components of a dword are dword aligned, so theirs do not move.
            Assert.True(Gfx10UnifiedFormat.TryDecodeBuffer(format, out var dataFormat, out _));
            for (var place = 0; !swizzled && place < places.Length; place++)
            {
                var distance = places[place].Offset - 32;
                if (distance is 0 or > 3) continue;
                var aligned = expected[Array.FindIndex(places, other => other == (32u, places[place].Value))];
                var moved = data.ToArray();
                aligned.AsSpan(32, 16).CopyTo(moved.AsSpan(Gfx10UnifiedFormat.HasWholeDwordComponents(dataFormat) ? 32 : 32 + (int)distance));
                Assert.True(moved.AsSpan().SequenceEqual(expected[place]),
                    $"format {format} at {places[place].Offset}, value {places[place].Value}: {Differences(moved, expected[place])}");
            }
        }

        // A descriptor without a format stores nothing.
        Assert.All(Execute(runtime, runtimeLayout, library, 0), result => Assert.True(result.AsSpan().SequenceEqual(data)));
        Assert.True(written > StoreFormats.Length * places.Length / 2, $"{written} stores");
        MetalNative.ReleaseCollisionLibrary(library);

        byte[][] Execute(Gen5MslShader shader, BindingLayout layout, nint? compiled, uint format)
        {
            var library = compiled ?? 0;
            if (compiled is null) Assert.True(MetalNative.TryCompileLibrary(shader.Source, out library, out var failure), failure);
            var pushes = places.Select(place => Push(layout, place.Offset, place.Value, (format << 12) | Identity)).ToArray();
            Assert.True(MetalNative.TryExecuteEachWithArgumentBuffer(library, shader.EntryPoint, data, pushes, shader.ArgumentLayout!, 1,
                out var results, out var runError), runError);
            if (compiled is null) MetalNative.ReleaseCollisionLibrary(library);
            return results;
        }

        // v1 = the store's offset, v2 = the values'; v4-v7 = the values; then the store.
        (Gen5MslShader Shader, BindingLayout Layout) Compile(uint? format)
        {
            var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("runtime-format-store",
            [
                0x7E020200, 0x7E040201,                                      // v_mov_b32 v1, s0; v_mov_b32 v2, s1
                0xE0301000, 0x80020402, 0xE0301004, 0x80020502,              // buffer_load_dword v4-v7, v2, s[8:11], 0 offen
                0xE0301008, 0x80020602, 0xE030100C, 0x80020702,
                0xBF8C3F70,                                                  // s_waitcnt vmcnt(0)
                (d16 ? StoreFormatD16X : StoreFormatX) + ((components - 1) << 18), 0x80020401, // the store of v4 at v1 through s[8:11]
                0xBF810000,                                                  // s_endpgm
            ], 8, BufferBytes));
            var plan = ShaderResourcePlan.Extract(program, ShaderStage.Compute, 0x1234, 0, 16);
            var stored = Assert.Single(plan.Info.Buffers);
            Assert.True(stored is { Written: true, Formatted: true, FormatSlot: -1 });
            if (format is null) stored.FormatSlot = 0;
            var specialization = ResourceSpecialization.Default(plan.Info);
            specialization.Buffers[0] = new BufferSpecialization(swizzled ? 16u | (1u << 14) : 0u,
                format ?? DescriptorConstants.InvalidFormat, Identity);
            var resources = ResourceMaterializer.ApplyTo(plan, specialization);
            var layout = BindingLayout.Allocate(resources.Info, BindingLayout.CollectUserDataRegisters(program, 0, 16),
                false, false, false, portableBuffers: portable);
            var request = new ShaderCompileRequest(plan, resources, layout)
            {
                LocalSizeX = 1,
                ComputeSystemRegisters = new Gen5ComputeSystemRegisters(16, null, null, null),
            };
            Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error,
                new Gen5MslCodegenOptions(ForceRegisterInitialization: true)), error);
            return (shader!, layout);
        }

        byte[] Push(BindingLayout layout, uint offset, uint valueOffset, uint word3)
        {
            var push = new byte[PushData.ByteSize];
            void Write(uint dword, uint value) => BinaryPrimitives.WriteUInt32LittleEndian(push.AsSpan((int)dword * 4), value);
            for (var index = 0; index < layout.UserDataRegisters.Count; index++)
                if (layout.UserDataRegisters[index] < 2)
                    Write((uint)index, layout.UserDataRegisters[index] == 0 ? offset : valueOffset);
            if (layout.BufferWordCount == 0 && layout.BufferFormatCount != 0) Write(layout.BufferFormatsDword, word3);
            for (uint buffer = 0; layout.BufferWordCount != 0 && buffer < layout.MemoryOffsetCount; buffer++)
            {
                Write(layout.FirstBufferWordDword() + buffer * 2, swizzled ? 16u : 0u);
                Write(layout.FirstBufferWordDword() + buffer * 2 + 1, word3);
            }

            return push;
        }
    }

    private static string Differences(byte[] expected, byte[] actual) => string.Join(", ",
        Enumerable.Range(0, expected.Length).Where(index => expected[index] != actual[index]).Take(8)
            .Select(index => $"[{index}] {expected[index]:X2} != {actual[index]:X2}"));
}
