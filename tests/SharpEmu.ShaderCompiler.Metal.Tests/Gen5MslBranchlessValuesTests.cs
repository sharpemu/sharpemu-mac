// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// Values that choose between two results compute both and select (Gen5MslCodegenOptions.BranchlessValues), and the
// helpers that load several dwords have no loop over their components: both only to make Metal's compiler do less.
// Every result has to stay what the branching form gives.
public sealed class Gen5MslBranchlessValuesTests
{
    private const int Lanes = 64;

    // Each lane loads v1 from its dword of the first 64 and v3 from its dword of the second, applies the opcode and
    // stores v2 over the first.
    private static uint[] Program(uint opcode) =>
    [
        0xD7650000, 0x000100C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD7660000, 0x000200C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x34080082,             // v_lshlrev_b32 v4, 2, v0
        0xE0301000, 0x80020104, // buffer_load_dword v1, v4, s[8:11], 0 offen
        0xE0301100, 0x80020304, // buffer_load_dword v3, v4, s[8:11], 0 offen offset:256
        0xBF8C3F70,             // s_waitcnt vmcnt(0)
        opcode,
        0xE0701000, 0x80020204, // buffer_store_dword v2, v4, s[8:11], 0 offen
        0xBF810000,             // s_endpgm
    ];

    // Zeros, ones, denormals, infinities, NaNs, the edges of the integer conversions, and masks.
    private static readonly uint[] Inputs =
    [
        0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x40800000, 0xC0800000, 0x00000001, 0x80000001,
        0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000,
        0x7FC00001, 0x7F800001, 0xFF812345, 0x7F7FFFFF, 0xFF7FFFFF, 0x3E800000, 0xBE800000, 0x4B800000,
        0x4F000000, 0xCF000000, 0x4EFFFFFF, 0x4F800000, 0x4F7FFFFF, 0xCF000001, 0x3EFFFFFF, 0xB3800000,
        0xFFFFFFFF, 0x40490FDB, 0x3F7FFFFF, 0xC2F6E979, 0x00010000, 0x00000100,
    ];

    public static readonly TheoryData<string, uint> Opcodes = new()
    {
        { "v_cvt_u32_f32", 0x7E040F01u },
        { "v_cvt_i32_f32", 0x7E041101u },
        { "v_cvt_rpi_i32_f32", 0x7E041901u },
        { "v_cvt_flr_i32_f32", 0x7E041B01u },
        { "v_fract_f32", 0x7E044101u },
        { "v_rsq_f32", 0x7E045D01u },
        { "v_sqrt_f32", 0x7E046701u },
        { "v_ffbh_u32", 0x7E047301u },
        { "v_ffbl_b32", 0x7E047501u },
        { "v_ffbh_i32", 0x7E047701u },
        { "v_fract_f16", 0x7E04BF01u },
        { "v_min_f32", 0x1E040701u },
        { "v_max_f32", 0x20040701u },
    };

    [Theory]
    [MemberData(nameof(Opcodes))]
    public void AChosenValueHasTheSameBitsWithoutABranch(string name, uint opcode)
    {
        var fixture = new Gen5ComputeFixture($"branchless-{name}", Program(opcode), 8, 2 * Lanes * 4);
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, Lanes, Lanes);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var branchless, out var error,
            new Gen5MslCodegenOptions { NativeFloatEdges = false }), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var branching, out error,
            new Gen5MslCodegenOptions { BranchlessValues = false, NativeFloatEdges = false }), error);
        var helper = name is "v_min_f32" or "v_max_f32" ? $"sharpemu_f{name[2..5]}_f32(" : "sharpemu_pick(";
        Assert.Contains(helper, Body(branchless.Source), StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_pick(", Body(branching.Source), StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_fm", Body(branching.Source), StringComparison.Ordinal);
        if (!RequireDevice())
        {
            return;
        }

        // Every pair of inputs, 64 of them a run.
        var pairs = (from left in Inputs from right in helper == "sharpemu_pick(" ? [0u] : Inputs select (left, right)).ToArray();
        for (var first = 0; first < pairs.Length; first += Lanes)
        {
            var input = new byte[fixture.StoreBackingBytes];
            for (var lane = 0; lane < Lanes; lane++)
            {
                var (left, right) = pairs[(first + lane) % pairs.Length];
                BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan(lane * 4), left);
                BinaryPrimitives.WriteUInt32LittleEndian(input.AsSpan((Lanes + lane) * 4), right);
            }

            var expected = Execute(branching, input);
            var actual = Execute(branchless, input);
            Assert.False(expected.AsSpan(0, Lanes * 4).SequenceEqual(input.AsSpan(0, Lanes * 4)), $"{name} stored nothing");
            for (var lane = 0; lane < Lanes; lane++)
            {
                var (left, right) = pairs[(first + lane) % pairs.Length];
                Assert.True(Word(expected, lane) == Word(actual, lane),
                    $"{name}(0x{left:X8}, 0x{right:X8}): 0x{Word(actual, lane):X8}, with a branch 0x{Word(expected, lane):X8}");
            }
        }
    }

    [Fact]
    public void TheEnvironmentSwitchDefaultsOn() =>
        Assert.Equal(
            Environment.GetEnvironmentVariable("SHARPEMU_MSL_BRANCHLESS_VALUES") != "0",
            Gen5MslCodegenOptions.FromEnvironment.BranchlessValues);

    private static readonly uint[] Words3 =
        [.. from mode in Enumerable.Range(0, 4) from format in new[] { 0u, 20u } select (uint)mode << 28 | format << 12 | 0xFAC];

    private static readonly uint[] Indices = [0, 1, 2, 3, 63, 0xFFFF_FFFE, 0xFFFF_FFFF];
    private static readonly uint[] Records = [0, 1, 3, 64, 0x8000_0000, 0xFFFF_FFFF];
    private static readonly uint[] ScalarOffsets = [0, 1, 3, 60, 65, 0xFFFF_FFFF];
    private static readonly uint[] Strides = [0, 1, 4, 16, 0x3FFF];
    private static readonly uint[] Offsets = [0, 1, 3, 12, 13, 60, 0x3FFE, 0xFFFF_FFF0, 0xFFFF_FFFF];
    private static readonly uint[] Sizes = [1, 2, 4, 12, 16];

    // sharpemu_element_in_range over the product of the values above, 32 answers to a dword, against Table 35 of the
    // RDNA2 ISA 8.1.5 in 64-bit arithmetic (the rules at DeviceBufferOutOfRangeCheck).
    [Fact]
    public void AnElementIsInRangeByTheIsaTable()
    {
        if (!RequireDevice())
        {
            return;
        }

        const int Threads = 256;
        const int CaseWords = 64;
        var cases = Words3.Length * Indices.Length * Records.Length * ScalarOffsets.Length * Strides.Length * Offsets.Length * Sizes.Length * 4;
        var words = new uint[CaseWords + (cases + 31) / 32];
        var axes = new[] { Words3, Indices, Records, ScalarOffsets, Strides, Offsets, Sizes };
        var starts = new int[axes.Length];
        for (int axis = 0, at = 0; axis < axes.Length; at += axes[axis++].Length)
        {
            starts[axis] = at;
            axes[axis].CopyTo(words, at);
        }

        Assert.True(axes.Sum(static axis => axis.Length) <= CaseWords);
        string Take(int axis) => $"b[{starts[axis]}u + take(rest, {axes[axis].Length}u)]";
        var source = Gen5MslTranslator.RenderModulePreludes(Gen5MslPreludes.None, new Gen5MslCodegenOptions()) + $$"""

            static inline uint take(thread uint& rest, uint count)
            {
                uint digit = rest % count;
                rest /= count;
                return digit;
            }

            kernel void element_in_range_test(device uint* b [[buffer(0)]], uint t [[thread_position_in_threadgroup]])
            {
                for (uint word = t; word < {{words.Length - CaseWords}}u; word += {{Threads}}u)
                {
                    uint answers = 0u;
                    for (uint bit = 0u; bit < 32u; bit++)
                    {
                        uint rest = word * 32u + bit;
                        uint word3 = {{Take(0)}};
                        uint index = {{Take(1)}};
                        uint records = {{Take(2)}};
                        uint soffset = {{Take(3)}};
                        uint stride = {{Take(4)}};
                        uint offset = {{Take(5)}};
                        uint bytes = {{Take(6)}};
                        bool swizzled = take(rest, 2u) != 0u;
                        bool formatted = take(rest, 2u) != 0u;
                        answers |= (uint)sharpemu_element_in_range(
                            word3, index, records, soffset, stride, swizzled, offset, bytes, formatted) << bit;
                    }
                    b[{{CaseWords}}u + word] = answers;
                }
            }
            """;
        var output = Run(source, "element_in_range_test", words, Threads);
        var inRange = 0;
        for (var number = 0; number < cases; number++)
        {
            var rest = number;
            int Digit(int count)
            {
                var digit = rest % count;
                rest /= count;
                return digit;
            }

            var word3 = Words3[Digit(Words3.Length)];
            ulong index = Indices[Digit(Indices.Length)];
            ulong records = Records[Digit(Records.Length)];
            ulong soffset = ScalarOffsets[Digit(ScalarOffsets.Length)];
            ulong stride = Strides[Digit(Strides.Length)];
            ulong offset = Offsets[Digit(Offsets.Length)];
            ulong bytes = Sizes[Digit(Sizes.Length)];
            var swizzled = Digit(2) != 0;
            var formatted = Digit(2) != 0;
            var expected = ((word3 >> 12) & 0x7F) != 0 && ((word3 >> 28) & 3) switch
            {
                0 => index < records && (formatted ? offset + bytes <= stride : offset < stride),
                1 => index < records,
                2 => records != 0,
                _ => soffset <= records && (swizzled
                    ? index < records - soffset && offset + bytes <= stride
                    : offset + bytes <= records - soffset),
            };
            inRange += expected ? 1 : 0;
            if (expected != ((output[CaseWords + number / 32] >> (number % 32) & 1) != 0))
            {
                Assert.Fail($"word3=0x{word3:X8} index={index} records={records} soffset={soffset} stride={stride} swizzled={swizzled} " +
                    $"offset={offset} bytes={bytes} formatted={formatted}: expected {expected}");
            }
        }

        Assert.InRange(inRange, cases / 20, cases / 2);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ALoadOfSeveralDwordsHasNoLoopOverThem(bool branchlessLoads)
    {
        var source = LoadPreludes(branchlessLoads);
        foreach (var name in new[] { "sharpemu_load_dwords", "sharpemu_load_words", "sharpemu_load_words_coherent" })
        {
            var start = source.IndexOf($"static inline uint4 {name}(device uint* b", StringComparison.Ordinal);
            Assert.True(start >= 0, name);
            Assert.DoesNotContain("for (", source[start..source.IndexOf("\n}", start, StringComparison.Ordinal)], StringComparison.Ordinal);
        }
    }

    // Each component is what the single-dword helper reads at its address, and zero past the dwords asked for: inside,
    // across and past the end, at odd addresses, in an empty binding and where the address wraps.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ALoadOfSeveralDwordsIsItsSingleLoads(bool branchlessLoads)
    {
        var source = LoadPreludes(branchlessLoads) + """

            template <int N>
            static uint wrong(device uint* b, uint bytes, uint addr)
            {
                uint4 dwords = sharpemu_load_dwords<N>(b, bytes, addr);
                uint4 words = sharpemu_load_words<N>(b, bytes, addr);
                uint4 ordered = sharpemu_load_words_coherent<N>(b, bytes, addr);
                uint result = 0u;
                for (uint i = 0u; i < 4u; i++)
                {
                    uint at = addr + 4u * i;
                    bool read = i < (uint)N;
                    result |= (uint)(dwords[i] != (read ? sharpemu_load_dword(b, bytes, at) : 0u)) << i;
                    result |= (uint)(words[i] != (read ? sharpemu_load_word(b, bytes, at) : 0u)) << (i + 4u);
                    result |= (uint)(ordered[i] != (read ? sharpemu_load_word_coherent(b, bytes, at) : 0u)) << (i + 8u);
                }
                return result;
            }

            kernel void load_components_test(device uint* b [[buffer(0)]], uint t [[thread_position_in_threadgroup]])
            {
                uint addr = b[32u + t * 6u];
                uint bytes = b[33u + t * 6u];
                b[34u + t * 6u] = wrong<1>(b, bytes, addr);
                b[35u + t * 6u] = wrong<2>(b, bytes, addr);
                b[36u + t * 6u] = wrong<3>(b, bytes, addr);
                b[37u + t * 6u] = wrong<4>(b, bytes, addr);
            }
            """;
        (uint Address, uint Bytes)[] cases =
        [
            .. from bytes in new uint[] { 0, 3, 4, 7, 16, 126, 128 }
               from address in new uint[] { 0, 1, 2, 4, 7, 8, 12, 16, 100, 112, 113, 116, 120, 124, 128, 0xFFFF_FFF4, 0xFFFF_FFFC, 0xFFFF_FFFF }
               select (address, bytes),
        ];
        if (!RequireDevice())
        {
            return;
        }

        var words = new uint[32 + cases.Length * 6];
        for (var index = 0; index < 32; index++)
        {
            words[index] = 0x01010101u * (uint)(index + 1) ^ 0xA5A5_0000u;
        }

        for (var index = 0; index < cases.Length; index++)
        {
            (words[32 + index * 6], words[33 + index * 6]) = cases[index];
            words.AsSpan(34 + index * 6, 4).Fill(0xFFFF_FFFF);
        }

        var output = Run(source, "load_components_test", words, cases.Length);
        for (var index = 0; index < cases.Length; index++)
        {
            for (var count = 1; count <= 4; count++)
            {
                Assert.True(output[33 + index * 6 + count] == 0,
                    $"{count} dwords at 0x{cases[index].Address:X} of {cases[index].Bytes} bytes: wrong components 0x{output[33 + index * 6 + count]:X}");
            }
        }
    }

    private static string LoadPreludes(bool branchlessLoads) =>
        Gen5MslTranslator.RenderModulePreludes(Gen5MslPreludes.CoherentLoads, new Gen5MslCodegenOptions { BranchlessDwordLoads = branchlessLoads });

    private static uint[] Run(string source, string kernel, uint[] words, int threads)
    {
        Assert.True(MetalNative.TryCompileLibrary(source, out var library, out var compileError), compileError);
        var contents = new byte[words.Length * sizeof(uint)];
        Buffer.BlockCopy(words, 0, contents, 0, contents.Length);
        Assert.True(MetalNative.TryExecuteOnBuffer(library, kernel, contents, (uint)threads, out var result, out var error), error);
        var output = new uint[words.Length];
        Buffer.BlockCopy(result, 0, output, 0, result.Length);
        return output;
    }

    private static byte[] Execute(Gen5MslShader shader, byte[] input)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, [.. input],
            new byte[Resources.PushData.ByteSize], shader.ArgumentLayout!, Lanes, out var result, out var runError), runError);
        return result;
    }

    private static uint Word(byte[] bytes, int index) => BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(index * 4));

    private static string Body(string source) => source[source.IndexOf(" gen5_cs(", StringComparison.Ordinal)..];

    private static bool RequireDevice()
    {
        if (MetalNative.IsAvailable)
        {
            return true;
        }

        Assert.False(OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "The required gate cannot run without a Metal device.");
        return false;
    }
}
