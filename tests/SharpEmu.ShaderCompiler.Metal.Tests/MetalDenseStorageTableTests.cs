// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A store to an image picked from a dense T# table by a key the host cannot evaluate (Ghost of Yotei compute
/// 0xE8E383355F93AB53): the plan keeps one candidate per entry and no key map (ShaderResourcePlan.FixedDenseStorageTables),
/// and the program indexes the class array with (key - first entry) / 32.
/// </summary>
public sealed partial class MetalDenseStorageTableTests(ITestOutputHelper output)
{
    // llvm-mc for gfx1030 (the key buffer's V# is user data s[4:7], so nothing but a key map would need the flattened table):
    //   v2 = lane * 4; s12 = readfirstlane(v2); s_buffer_load_dword s12, s[4:7], s12
    //   v4 = lane + 1; v5 = lane & 31; v6 = 0
    //   s_bfe_u32 s16, s12, 0x50010; s_lshl_b32 vcc_lo, s16, 5; s_add_i32 s27, vcc_lo, 0x830; s_mov_b32 s23, 0
    //   loop: s_load_dwordx8 s[28:35], s[0:1], s27; image_store v4, v[5:6], s[28:35] dmask:0x1 dim:2D unorm
    //         s_add_i32 s23, s23, 1; s_cmp_lt_i32 s23, 2; s_cbranch_scc1 loop
    private static readonly uint[] Words =
    [
        0x34040082, 0x7E180502, 0xF4200302, 0x18000000, 0x4A080081, 0x360A009F, 0x7E0C0280, 0x9390FF0C,
        0x00050010, 0x8F6A8510, 0x811BFF6A, 0x00000830, 0xBE970380, 0xF40C0700, 0x36000000, 0xF0201108,
        0x00070405, 0x81178117, 0xBF048217, 0xBF85FFF9, 0xBF810000,
    ];

    // The same with a trip count the compiler cannot know, so it keeps the loop instead of unrolling its two trips:
    // s_bfe_u32 s13, s12, 0x100000 (the low half of the key's dword) after s_bfe_u32 s16, and s_cmp_lt_i32 s23, s13.
    private static readonly uint[] LoopedWords =
        [.. Words[..9], 0x938DFF0C, 0x00100000, .. Words[9..18], 0xBF040D17, .. Words[19..]];
    private const uint LoopedTrips = 3;

    private const uint TableOffset = 0x830;
    private const uint ResourceBlock = 0x1000;
    private const int Entries = 32;
    private const uint FirstAddress = 0x2000;
    private const int WaveLanes = 32;
    private const uint UserDataCount = 8;
    private const uint Format8Uint = 5;
    private const uint Format8Sint = 6;
    private const uint Format16Sint = 12;
    private const uint Format32Uint = 20;

    // Entries 5 and 21 are null descriptors, which keep their place in the table.
    private static bool IsNull(int entry) => entry is 5 or 21;

    private static bool ReadGuest(ulong address, Func<int, uint> formatOf, out uint word)
    {
        word = 0;
        const ulong table = ResourceBlock + TableOffset;
        if (address < table || address >= table + Entries * 32)
        {
            return false;
        }

        var entry = (int)(address - table) / 32;
        word = IsNull(entry) ? 0 : ((address - table) % 32 / 4) switch
        {
            0 => FirstAddress + (uint)entry,
            1 => formatOf(entry) << 20,
            3 => 0xFACu | (9u << 28),
            _ => 0,
        };
        return true;
    }

    private static (ResourceSnapshot Snapshot, ShaderCompileRequest Request) Materialize(bool nonUniformIndexing,
        Func<int, uint>? formatOf = null, Func<uint, uint>? firstKey = null, bool looped = false)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(
            new Gen5ComputeFixture(looped ? "dense-storage-table-looped" : "dense-storage-table", looped ? LoopedWords : Words, 0, 0));
        var plan = ShaderResourcePlan.Extract(program, ShaderStage.Compute, looped ? 0x4445_4E53_4C4F_4F50ul : 0x4445_4E53_4554_424Cul, 0, UserDataCount,
            bindlessNullDescriptors: true, bindlessHeap: true, scalarDataOnDevice: false, runtimeImageSwizzles: true,
            stableImageLimits: new(1_000_000, 1_000_000, 996, uint.MaxValue, 1_000_000)
            {
                FitsAlongsideBindlessHeap = true,
                DynamicStorageImageIndexing = nonUniformIndexing,
                NonUniformStorageImageIndexing = nonUniformIndexing,
            });
        bool Read(ulong address, out uint word) => ReadGuest(address, formatOf ?? (static _ => Format32Uint), out word);
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(plan,
            new ResourceRuntimeInputs { UserData = [ResourceBlock, 0, 0, 0, 0x8000, 0, 0x4000, 0x00038FAC], ReadMemory = Read, ReadCleanMemory = Read },
            ref snapshot, ref specialization, out var failure), $"materialize: {failure}");
        var resources = ResourceMaterializer.ApplyTo(plan, specialization);
        Assert.Equal(DescriptorConstants.DenseImageTable, resources.Info.Images[0].IndirectSearchIterations);
        Assert.Equal(Entries, resources.Info.Images[0].IndirectResources.Count);
        var layout = BindingLayout.Allocate(resources.Info, BindingLayout.CollectUserDataRegisters(program, 0, UserDataCount),
            false, ShaderCompileRequest.RequiresFlattenedTable(plan, resources), false);
        Assert.Null(layout.Find(DescriptorBindingKind.FlattenedResourceTable));
        if (firstKey is not null)
        {
            resources.Info.Images[0].IndirectMappingOffset = firstKey(resources.Info.Images[0].IndirectMappingOffset);
        }

        return (snapshot, new ShaderCompileRequest(plan, resources, layout) { WaveSize = 32, LocalSizeX = Entries * WaveLanes });
    }

    [GeneratedRegex(@"\.write\(")]
    private static partial Regex Writes();

    // One store over a runtime element where the device indexes storage images per lane, one case per entry otherwise.
    [Theory]
    [InlineData(true, 1)]
    [InlineData(false, Entries)]
    public void ADenseStorageTableIsIndexedWithoutAKeySearch(bool nonUniformIndexing, int writes)
    {
        var (_, request) = Materialize(nonUniformIndexing);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        Assert.Equal(writes, Writes().Count(shader!.Source));
        Assert.Contains($"- {TableOffset}u", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("flattened_table", shader.Source, StringComparison.Ordinal);
    }

    // Every wave stores to the image its own key names, whatever the other waves of the dispatch pick.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void EveryWaveStoresToTheImageItsKeyNames(bool nonUniformIndexing)
    {
        var stored = Dispatch(Materialize(nonUniformIndexing), static _ => (53, 4), out var ran);
        if (!ran)
        {
            return;
        }

        for (var wave = 0; wave < Entries; wave++)
        {
            var entry = KeyOf(wave);
            for (var lane = 0; lane < WaveLanes; lane++)
            {
                var expected = IsNull(entry) ? 0u : (uint)(wave * WaveLanes + lane + 1);
                Assert.True(expected == stored[entry][lane], $"entry {entry} (wave {wave}) lane {lane}: {expected} != {stored[entry][lane]}");
            }
        }
    }

    // Images of one class and different component widths share the store: each lane clamps to the range of its own
    // image's format, whether the compiler unrolls the loop around the store or keeps it.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnIndexedIntegerStoreClampsToTheRangeOfItsOwnImage(bool looped)
    {
        static uint FormatOf(int entry) => (entry % 3) switch { 0 => Format32Uint, 1 => Format8Sint, _ => Format16Sint };
        var materialized = Materialize(true, FormatOf, looped: looped);
        Assert.True(Gen5MslTranslator.TryCompileProgram(materialized.Request, out var shader, out var error), error);
        Assert.Equal(1, Writes().Count(shader!.Source));
        var stored = Dispatch(materialized, static entry => (entry % 3) switch { 0 => (53u, 4), 1 => (13u, 1), _ => (23u, 2) }, out var ran,
            looped ? LoopedTrips : 0xFFFFu);
        if (!ran)
        {
            return;
        }

        for (var wave = 0; wave < Entries; wave++)
        {
            var entry = KeyOf(wave);
            var limit = (entry % 3) switch { 0 => uint.MaxValue, 1 => 0x7Fu, _ => 0x7FFFu };
            for (var lane = 0; lane < WaveLanes; lane++)
            {
                var expected = IsNull(entry) ? 0u : Math.Min((uint)(wave * WaveLanes + lane + 1), limit);
                Assert.True(expected == stored[entry][lane], $"entry {entry} (wave {wave}) lane {lane}: {expected} != {stored[entry][lane]}");
            }
        }
    }

    // Entries of another form (here the flag of a compare the shader does itself, which a store ignores) keep the rest of
    // the table on one runtime element: every form with enough entries has one store, the others a case per entry. Every
    // wave still stores to the image its own key names, clamped to the range of that image's format.
    [Theory]
    [InlineData("the last", 2)]
    [InlineData("the first", 2)]
    [InlineData("a run in the middle", 2)]
    [InlineData("four apart", 5)]
    [InlineData("every third", 2)]
    public void EntriesOfAnotherFormLeaveTheRestIndexed(string which, int writes)
    {
        bool Odd(int entry) => which switch
        {
            "the last" => entry == Entries - 1,
            "the first" => entry == 0,
            "a run in the middle" => entry is >= 9 and < 19,
            "four apart" => entry is 4 or 9 or 14 or 19,
            _ => entry % 3 == 0,
        };
        static uint FormatOf(int entry) => entry % 2 == 0 ? Format32Uint : Format8Uint;
        var materialized = Materialize(true, FormatOf);
        var images = materialized.Request.Resources.Info.Images;
        var candidates = images[0].IndirectResources;
        for (var entry = 0; entry < Entries; entry++)
        {
            if (Odd(entry))
            {
                images[(int)candidates[entry]].EmulatedCompareFunction = RuntimeDepthCompare.SamplerFunction;
            }
        }

        Assert.True(Gen5MslTranslator.TryCompileProgram(materialized.Request, out var shader, out var error), error);
        Assert.Equal(writes, Writes().Count(shader!.Source));
        var stored = Dispatch(materialized, static entry => entry % 2 == 0 ? (53u, 4) : (13u, 1), out var ran);
        if (!ran)
        {
            return;
        }

        for (var wave = 0; wave < Entries; wave++)
        {
            var entry = KeyOf(wave);
            for (var lane = 0; lane < WaveLanes; lane++)
            {
                var expected = IsNull(entry) ? 0u : Math.Min((uint)(wave * WaveLanes + lane + 1), entry % 2 == 0 ? uint.MaxValue : 0xFFu);
                Assert.True(expected == stored[entry][lane], $"entry {entry} (wave {wave}) lane {lane}: {expected} != {stored[entry][lane]}");
            }
        }
    }

    // A key that lies between two entries, or outside the table on either side, names entry 0.
    [Theory]
    [InlineData(16u)]
    [InlineData(unchecked((uint)(-Entries * 32)))]
    [InlineData(Entries * 32u)]
    public void AKeyThatNamesNoEntryStoresToTheFirst(uint shift)
    {
        var stored = Dispatch(Materialize(true, firstKey: first => first + shift), static _ => (53, 4), out var ran);
        if (!ran)
        {
            return;
        }

        Assert.All(stored[0], static texel => Assert.NotEqual(0u, texel));
        for (var entry = 1; entry < Entries; entry++)
        {
            Assert.All(stored[entry], static texel => Assert.Equal(0u, texel));
        }
    }

    private static int KeyOf(int wave) => (wave * 7 + 3) % Entries;

    private uint[][] Dispatch((ResourceSnapshot Snapshot, ShaderCompileRequest Request) materialized,
        Func<int, (uint PixelFormat, int Bytes)> viewOf, out bool ran, uint keyLowHalf = 0xFFFF)
    {
        ran = false;
        var (snapshot, request) = materialized;
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Texture execution requires the exclusive Metal device gate; only the translation is checked.");
            return [];
        }

        Assert.True(MetalNative.IsAvailable, "The required gate needs a Metal device.");
        Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out var library, out error), error + shader.Source);
        var layout = request.Bindings;
        var shaderData = new uint[layout.ShaderDataDwordCount];
        for (var index = 0; index < layout.UserDataRegisters.Count; index++)
        {
            shaderData[index] = snapshot.UserData[(int)layout.UserDataRegisters[index]];
        }

        Gen5MslTranslator.WriteStoreWidths(shaderData, layout, request.Resources.Info.Images,
            request.Resources.Info.UsesRuntimeImageSwizzles, snapshot.Images);
        var push = new byte[PushData.ByteSize];
        if (layout.UsesPushData)
        {
            Buffer.BlockCopy(shaderData, 0, push, (int)layout.PushDataStartDword * 4, shaderData.Length * 4);
        }

        // Each wave reads its key at its first lane's dword; the shader takes bits 16-20 of it, and LoopedWords bits 0-15.
        var data = new byte[Entries * WaveLanes * 4];
        for (var wave = 0; wave < Entries; wave++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(wave * WaveLanes * 4), (uint)KeyOf(wave) << 16 | 0xFFE0_0000u | keyLowHalf);
        }

        var textures = Enumerable.Range(0, Entries)
            .Select(entry => MetalNative.CreateRawTexture(viewOf(entry).PixelFormat, WaveLanes, 1, (uint)viewOf(entry).Bytes,
                new byte[WaveLanes * viewOf(entry).Bytes]))
            .ToArray();
        // The texture of a class array element, as the host fills it: the one the T# of the element's image names, wherever
        // the materializer placed that candidate.
        var info = request.Resources.Info;
        var binding = layout.Find(ImageDescriptorBinding.ForImage(info.Images[0])!.Value)!;
        nint TextureAt(int element)
        {
            var descriptor = snapshot.Images[(int)binding.Resources[element]];
            return descriptor[0] == 0 ? 0 : textures[(int)(descriptor[0] - FirstAddress)];
        }

        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, data, push, shader.ArgumentLayout!,
            Entries * WaveLanes, out _, out _, out error,
            tables: [MetalNative.CreateWordTable(DescriptorBindingKind.ShaderData, shaderData)],
            textureOfElement: (_, element) => TextureAt(element)), error);
        ran = true;
        return Enumerable.Range(0, Entries).Select(entry =>
        {
            var bytes = MetalNative.ReadRawTexture(textures[entry], WaveLanes, 1, (uint)viewOf(entry).Bytes);
            return Enumerable.Range(0, WaveLanes).Select(lane => viewOf(entry).Bytes switch
            {
                1 => bytes[lane],
                2 => BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(lane * 2)),
                _ => BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(lane * 4)),
            }).ToArray();
        }).ToArray();
    }

    // The device fact NonUniformStorageImageIndexing rests on: lanes of one SIMD group that name different read_write
    // textures of an argument buffer each write their own.
    [Fact]
    public void ADivergentStorageElementWritesEachLanesOwnTexture()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Texture execution requires the exclusive Metal device gate.");
            return;
        }

        const string Source = """
            #include <metal_stdlib>
            using namespace metal;
            struct Candidates { array<texture2d<uint, access::read_write>, 8> textures; };
            kernel void indexed(constant Candidates& candidates [[buffer(0)]], device uint* out [[buffer(1)]],
                uint lane [[thread_position_in_grid]])
            {
                uint element = (lane * 5u + (lane >> 3)) % 8u;
                candidates.textures[element].write(uint4(lane + 1u, 0u, 0u, 0u), uint2(lane, 0u));
                out[lane] = element;
            }
            """;
        var textures = Enumerable.Range(0, 8).Select(_ => MetalNative.CreateRawTexture(53, 64, 1, 4, new byte[64 * 4])).ToArray();
        Assert.True(MetalNative.TryCompileLibrary(Source, out var library, out var error), error);
        Assert.True(MetalNative.TryRunOverTextureHandles(library, "indexed", textures, 64 * 4, 64, out _, out error), error);
        for (var texture = 0; texture < textures.Length; texture++)
        {
            var bytes = MetalNative.ReadRawTexture(textures[texture], 64, 1, 4);
            for (var lane = 0; lane < 64; lane++)
            {
                var named = (lane * 5 + (lane >> 3)) % 8 == texture;
                Assert.Equal(named ? (uint)lane + 1 : 0u, BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(lane * 4)));
            }
        }
    }
}
