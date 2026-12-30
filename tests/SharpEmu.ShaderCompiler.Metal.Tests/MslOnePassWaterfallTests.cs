// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Text;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Waterfall loops run once (Ir/Gen5OnePassWaterfallAnalysis.cs, Gen5MslTranslator.OnePassWaterfalls.cs): the device test runs
/// random loops both ways over lanes that are idle, that hold the same value, a few, or each its own, and compares every byte
/// of memory. The others pin the loops that have to stay, for which the switch must not change a character.
/// </summary>
public sealed class MslOnePassWaterfallTests(ITestOutputHelper output)
{
    // The buffer in s[8:11], in dwords: keys A and B by lane, which lanes run, a table by key, data, and what comes out.
    private const int KeyB = 64;
    private const int Runs = 128;
    private const int Table = 192;
    private const int Data = 256;
    private const int Results = 1024;
    private const int Stores = 1536;
    private const int BufferDwords = 4096;
    private const int ResultCount = 6;

    private static readonly Gen5MslCodegenOptions On = new();
    private static readonly Gen5MslCodegenOptions Off = new() { OnePassWaterfalls = false };

    private enum Form
    {
        /// <summary>S_AND_SAVEEXEC of a V_CMP, EXEC = saved without the matches, S_CBRANCH_EXECNZ.</summary>
        SavedMask,

        /// <summary>V_CMPX, and a count of the lanes left that starts as EXEC above the loop, S_CBRANCH_SCC1.</summary>
        LanesLeft,

        /// <summary>Two keys, both compared with V_CMPX.</summary>
        TwoKeys,
    }

    private sealed class Words
    {
        public readonly List<uint> List = [];

        public Words Add(params uint[] words)
        {
            List.AddRange(words);
            return this;
        }

        // buffer_load_dword v[data], v[address], s[8:11], soffset offen offset:dword*4
        public Words Load(uint data, uint address, int dword, uint soffset = 0x80) =>
            Access(0xE0301000, data, address, dword, soffset);

        public Words Store(uint data, uint address, int dword, uint soffset = 0x80) =>
            Access(0xE0701000, data, address, dword, soffset);

        // The offset field has 12 bits: the rest goes through v63.
        private Words Access(uint word, uint data, uint address, int dword, uint soffset)
        {
            var bytes = (uint)dword * 4;
            if (bytes >= 4096)
            {
                Add(0x4A7E00FF | (address << 9), bytes);        // v_add_nc_u32 v63, bytes, v[address]
                (address, bytes) = (63, 0);
            }

            return Add(word | bytes, (soffset << 24) | 0x00020000 | (data << 8) | address);
        }

        public Words Move(uint vector, uint source) => Add(0x7E000200 | (vector << 17) | source);

        public Words Branch(uint opcode, int target) => Add(opcode | (ushort)(short)(target - List.Count - 1));
    }

    private static bool Wide(uint lanes) => lanes == 64;

    // What every program starts with: v0 lane, v1 byte address by lane, v11 and v12 keys, v20..v31 values, v40..v45 results.
    private static Words Prologue(uint lanes)
    {
        var words = new Words();
        words.Add(0xD7650000, 0x000100C1);                      // v_mbcnt_lo_u32_b32 v0, -1, 0
        if (Wide(lanes))
        {
            words.Add(0xD7660000, 0x000200C1);                  // v_mbcnt_hi_u32_b32 v0, -1, v0
        }

        words.Add(0x34020082);                                  // v_lshlrev_b32 v1, 2, v0
        words.Load(11, 1, 0).Load(12, 1, KeyB).Load(13, 1, Runs);
        for (var value = 0u; value < 12; value++)
        {
            words.Load(20 + value, 1, Data + 64 + (int)(value * 32));
        }

        for (var result = 0u; result < ResultCount; result++)
        {
            words.Move(40 + result, 0xC0 + result);
        }

        words.Add(0x7DAA1A80);                                  // v_cmpx_ne_u32 0, v13
        return words;
    }

    private static void Epilogue(Words words, uint lanes)
    {
        words.Add(Wide(lanes) ? 0xBEFE04C1 : 0xBEFE03C1);       // s_mov exec, -1
        for (var result = 0; result < ResultCount; result++)
        {
            words.Store(40 + (uint)result, 1, Results + (result * 64));
        }

        words.Add(0xBF810000);                                  // s_endpgm
    }

    // s4 holds v11 and, with two keys, s6 holds v12. s5 and s16..s19 are free, v40.. take results.
    private static void Loop(Words words, Form form, uint lanes, Action<Words> body, uint count = 0x7E)
    {
        var wide = Wide(lanes);
        var move = wide ? 0xBE800400u : 0xBE800300u;            // s_mov s0, s0
        var without = wide ? 0x8A800000u : 0x8A000000u;         // s_andn2 s0, s0, s0
        if (form == Form.LanesLeft)
        {
            words.Add(move | (2 << 16) | count);                // s_mov s2, exec
        }

        var head = words.List.Count;
        words.Add(0x7E08050B);                                  // v_readfirstlane_b32 s4, v11
        if (form == Form.TwoKeys)
        {
            words.Add(0x7E0C050C);                              // v_readfirstlane_b32 s6, v12
            words.Add(move | (14 << 16) | 0x7E);                // s_mov s14, exec
        }

        switch (form)
        {
            case Form.SavedMask:
                words.Add(0x7D841604);                          // v_cmp_eq_u32 vcc, s4, v11
                words.Add((wide ? 0xBE802400u : 0xBE803C00u) | (14 << 16) | 0x6A); // s_and_saveexec s14, vcc
                break;
            case Form.LanesLeft:
                words.Add(0x7DA41604);                          // v_cmpx_eq_u32 s4, v11
                break;
            default:
                words.Add(0x7DA41604);
                words.Add(0x7DA41806);                          // v_cmpx_eq_u32 s6, v12
                break;
        }

        body(words);
        switch (form)
        {
            case Form.SavedMask:
                words.Add(without | (0x7E << 16) | (0x6A << 8) | 14); // s_andn2 exec, s14, vcc
                words.Branch(0xBF890000, head);                 // s_cbranch_execnz
                break;
            case Form.LanesLeft:
                words.Add(without | (2 << 16) | (0x7E << 8) | 2); // s_andn2 s2, s2, exec
                words.Add(move | (0x7E << 16) | 2);             // s_mov exec, s2
                words.Branch(0xBF850000, head);                 // s_cbranch_scc1
                break;
            default:
                words.Add(without | (0x7E << 16) | (0x7E << 8) | 14); // s_andn2 exec, s14, exec
                words.Branch(0xBF890000, head);
                break;
        }
    }

    private static readonly Action<Words> IndexedMove = static words =>
        words.Add(0xBEFC0304, 0x7E508714);                      // s_mov_b32 m0, s4; v_movrels_b32 v40, v20

    private static void RandomBody(Words words, Random random, bool twoKeys)
    {
        // s5: a byte offset for each value of the keys, so far apart that no two lanes store to one place.
        words.Add(0x8F118204);                                  // s_lshl_b32 s17, s4, 2
        words.Add(0x8F058804);                                  // s_lshl_b32 s5, s4, 8
        if (twoKeys)
        {
            words.Add(0x8F058A04, 0x8F128806, 0x80051205);      // s5 = (s4 << 10) + (s6 << 8)
        }

        words.Add(0xF4200404, 0x22000000 | (Table * 4));        // s_buffer_load_dword s16, s[8:11], s17 + Table
        var store = random.Next(3) == 0;
        for (var step = random.Next(1, 6); step > 0; step--)
        {
            var result = 40 + (uint)random.Next(ResultCount);
            switch (random.Next(5))
            {
                case 0:                                         // m0 from the table: v[20 + 0..7]
                    words.Add(0xBEFC0310, 0x7E008714 | (result << 17));
                    break;
                case 1:                                         // m0 from the key: a register of any number up to 255
                    words.Add(0xBEFC0304, 0x7E008714 | (result << 17));
                    break;
                case 2:
                    words.Move(result, 16);                     // the scalar itself
                    break;
                case 3 when !store:                             // a load at an offset of the key, into the key's own register too
                    words.Load(random.Next(4) == 0 ? 11 : result, 1, Data, soffset: 5);
                    break;
                default:
                    words.Move(result, 0x100 + 40 + (uint)random.Next(ResultCount));
                    break;
            }
        }

        if (store)
        {
            words.Store(40 + (uint)random.Next(ResultCount), 1, Data, soffset: 5);
        }

        words.Add(0xBEFC0310, 0x7E508714);                      // one use of an index at least
    }

    private static uint[] Input(Random random, int distinct)
    {
        var input = new uint[BufferDwords];
        for (var index = 0; index < input.Length; index++)
        {
            input[index] = (uint)random.NextInt64(1L << 32);
        }

        var choices = new uint[Math.Max(distinct, 1)];
        for (var index = 0; index < choices.Length; index++)
        {
            // Unsigned keys up to 63, all different; the table reaches them.
            choices[index] = (uint)((index * 5) + random.Next(5)) % 64;
        }

        var idle = random.Next(4);
        for (var lane = 0; lane < 64; lane++)
        {
            input[lane] = choices[random.Next(choices.Length)] % 12;
            input[KeyB + lane] = choices[random.Next(choices.Length)] % 4;
            input[Runs + lane] = idle switch { 0 => 1u, 1 => 0u, 2 => (uint)random.Next(2), _ => random.Next(8) == 0 ? 1u : 0u };
            if (input[Runs + lane] == 0 && random.Next(2) == 0)
            {
                input[lane] = (uint)random.NextInt64(1L << 32);  // what an idle lane holds is anything
                input[KeyB + lane] = (uint)random.NextInt64(1L << 32);
            }
        }

        for (var key = 0; key < 64; key++)
        {
            input[Table + key] = (uint)random.Next(8);
        }

        return input;
    }

    private static Gen5ComputeFixture Fixture(Words words) =>
        new("one-pass-waterfall", [.. words.List], StoreScalarResourceBase: 8, StoreBackingBytes: BufferDwords * 4);

    private static string Compile(Words words, uint lanes, Gen5MslCodegenOptions options) =>
        Gen5ComputeFixtures.CompileRequestOrThrow(Fixture(words), lanes, lanes, options: options).Source;

    [Theory]
    [InlineData(32u)]
    [InlineData(64u)]
    public void EachFormRunsOnce(uint lanes)
    {
        foreach (var form in Enum.GetValues<Form>())
        {
            var words = Prologue(lanes);
            Loop(words, form, lanes, IndexedMove);
            Epilogue(words, lanes);
            Assert.Contains("simd_shuffle(v11", Compile(words, lanes, Off), StringComparison.Ordinal);
            var source = Compile(words, lanes, On);
            Assert.DoesNotContain("simd_shuffle(v11", source, StringComparison.Ordinal);
            Assert.DoesNotContain("simd_shuffle(v12", source, StringComparison.Ordinal);
        }
    }

    public static TheoryData<string> LoopsThatStay =>
    [
        "scalar read after", "vcc read after", "count not exec", "count changed", "carried scalar", "lane number", "second lane read",
        "other register compared", "key written before the compare", "two stores", "load beside a store", "atomic", "mask in the body",
        "branch into the loop", "branch out of the loop", "exec taken twice",
    ];

    [Theory]
    [MemberData(nameof(LoopsThatStay))]
    public void ALoopThatNeedsItsPassesStays(string why)
    {
        const uint Lanes = 32;
        var words = Prologue(Lanes);
        var form = Form.LanesLeft;
        Action<Words> body = IndexedMove;
        Action<Words> after = static _ => { };
        var count = 0x7Eu;
        switch (why)
        {
            case "scalar read after":
                after = static words => words.Move(41, 4);
                break;
            case "vcc read after":
                form = Form.SavedMask;
                after = static words => words.Add(0x02525481);  // v_cndmask_b32 v41, 1, v42, vcc
                break;
            case "count not exec":
                count = 0xC1;                                   // s_mov s2, -1
                break;
            case "count changed":
                body = IndexedMove + (static words => words.Add(0x87020882)); // s_and_b32 s2, 2, s8
                break;
            case "carried scalar":
                words.Add(0xBE900380);                          // s_mov_b32 s16, 0
                body = IndexedMove + (static words => words.Add(0x80108110).Move(41, 16)); // s_add_u32 s16, s16, 1
                break;
            case "lane number":
                body = IndexedMove + (static words => words.Add(0xD7650029, 0x0001007E)); // v_mbcnt_lo_u32_b32 v41, exec_lo, 0
                break;
            case "second lane read":
                body = IndexedMove + (static words => words.Add(0x7E20050C).Move(41, 16)); // v_readfirstlane_b32 s16, v12
                break;
            case "two stores":
                body = IndexedMove + (static words => words.Store(40, 1, Stores).Store(41, 1, Stores));
                break;
            case "load beside a store":
                body = IndexedMove + (static words => words.Store(40, 1, Stores).Load(41, 1, Stores));
                break;
            case "atomic":                                      // buffer_atomic_add v40, v1, s[8:11], 0 offen
                body = IndexedMove + (static words => words.Add(0xE0C81000, 0x80022801));
                break;
            case "mask in the body":
                body = IndexedMove + (static words => words.Move(41, 0x7E));
                break;
        }

        if (why is "other register compared" or "key written before the compare" or "branch into the loop" or "branch out of the loop" or
            "exec taken twice")
        {
            words.Add(0xBE82037E);                              // s_mov_b32 s2, exec_lo
            if (why == "branch into the loop")
            {
                words.Add(0xBF840001);                          // s_cbranch_scc0 past the lane read
            }

            var head = words.List.Count;
            words.Add(0x7E08050B);
            if (why == "key written before the compare")
            {
                words.Move(11, 0x100 + 12);
            }

            words.Add(why == "other register compared" ? 0x7DA41804u : 0x7DA41604u);
            if (why == "branch out of the loop")
            {
                words.Add(0xBF880005);                          // s_cbranch_execz past the loop
            }

            IndexedMove(words);
            if (why == "exec taken twice")
            {
                words.Add(0x7DA41804);                          // v_cmpx_eq_u32 s4, v12
            }

            words.Add(0x8A027E02, 0xBEFE0302);
            words.Branch(0xBF850000, head);
        }
        else
        {
            Loop(words, form, Lanes, body, count);
        }

        words.Add(0xBEFE03C1);                                  // s_mov_b32 exec_lo, -1
        after(words);
        Epilogue(words, Lanes);
        var off = Compile(words, Lanes, Off);
        Assert.Contains("simd_shuffle(v11", off, StringComparison.Ordinal);
        Assert.Equal(off, Compile(words, Lanes, On));
    }

    [Fact]
    public void AScalarWrittenAgainAfterTheLoopIsNotReadAfterIt()
    {
        var words = Prologue(32);
        Loop(words, Form.LanesLeft, 32, IndexedMove);
        words.Add(0xBE840385).Move(41, 4);                      // s_mov_b32 s4, 5
        Epilogue(words, 32);
        Assert.DoesNotContain("simd_shuffle(v11", Compile(words, 32, On), StringComparison.Ordinal);
    }

    // The register allocator saves M0 around a spill whether or not anything reads it again.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ASavedScalarIsReadWhereTheSaveIs(bool readAgain)
    {
        var words = Prologue(32);
        Loop(words, Form.LanesLeft, 32, IndexedMove);
        words.Add(0xBE80037C, 0xBEFC0385, 0xBEFC0300);          // s_mov_b32 s0, m0; m0, 5; m0, s0
        if (readAgain)
        {
            words.Move(41, 124);
        }

        Epilogue(words, 32);
        Assert.Equal(readAgain, Compile(words, 32, On).Contains("simd_shuffle(v11", StringComparison.Ordinal));
    }

    // A switch on a number that differs between lanes runs one arm after the other.
    [Fact]
    public void ARegisterOfEachLanesOwnIsSelected()
    {
        var words = Prologue(32);
        Loop(words, Form.LanesLeft, 32, IndexedMove);
        Epilogue(words, 32);
        Assert.Contains("switch (", Compile(words, 32, Off), StringComparison.Ordinal);
        var source = Compile(words, 32, On);
        Assert.DoesNotContain("SHARPEMU_VREAD", source, StringComparison.Ordinal);
        Assert.Contains("< 21u ? ", source, StringComparison.Ordinal);
        Assert.DoesNotContain("switch (", source[source.IndexOf("kernel void", StringComparison.Ordinal)..], StringComparison.Ordinal);
    }

    // A 32-lane wave has VCC in one register. Its compiler keeps the lanes left in the other one, and a later V_CNDMASK reads only
    // the first.
    [Fact]
    public void TheOtherHalfOfVccIsNotReadByAMask()
    {
        var words = Prologue(32);
        var head = words.List.Count;
        words.Add(0x7E08050B, 0x7D841604, 0xBEEB3C6A);          // s_and_saveexec_b32 s107, vcc_lo
        IndexedMove(words);
        words.Add(0x8A7E6A6B);                                  // s_andn2_b32 exec_lo, s107, vcc_lo
        words.Branch(0xBF890000, head);
        words.Add(0xBEFE03C1);
        words.Add(0x7D842880, 0x02525481);                      // v_cmp_eq_u32 vcc, 0, v20; v_cndmask_b32 v41, 1, v42, vcc
        Epilogue(words, 32);
        Assert.DoesNotContain("simd_shuffle(v11", Compile(words, 32, On), StringComparison.Ordinal);
    }

    // The count of the lanes left is a copy of a mask saved before a branch. With another EXEC on one of the ways it is not EXEC.
    [Theory]
    [InlineData(32u, true)]
    [InlineData(32u, false)]
    [InlineData(64u, true)]
    [InlineData(64u, false)]
    public void TheLanesLeftMayComeFromAnEarlierSave(uint lanes, bool same)
    {
        var move = Wide(lanes) ? 0xBE800400u : 0xBE800300u;
        var words = Prologue(lanes);
        words.Add(move | (18 << 16) | 0x7E);                    // s_mov s18, exec
        words.Add(0xBF840001);                                  // s_cbranch_scc0 over the next one
        words.Add(same ? 0xBF800000u : 0x7DAA1880u);            // s_nop, or v_cmpx_ne_u32 0, v12
        Loop(words, Form.LanesLeft, lanes, IndexedMove, count: 18);
        Epilogue(words, lanes);
        Assert.Equal(same, !Compile(words, lanes, On).Contains("simd_shuffle(v11", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(32u, 1)]
    [InlineData(32u, 2)]
    [InlineData(64u, 3)]
    [InlineData(64u, 4)]
    public void OnePassLeavesTheMemoryTheLoopLeaves(uint lanes, int seed)
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run without a Metal device.");
            output.WriteLine("No Metal device on this host; skipped.");
            return;
        }

        var random = new Random(seed);
        var ran = 0;
        for (var program = 0; program < 12; program++)
        {
            var form = (Form)(program % 3);
            var words = Prologue(lanes);
            Loop(words, form, lanes, body => RandomBody(body, random, form == Form.TwoKeys));
            Epilogue(words, lanes);
            var kernels = new[] { Off, On }.Select(options => Gen5ComputeFixtures.CompileRequestOrThrow(Fixture(words), lanes, lanes, options: options)).ToArray();
            Assert.Contains("simd_shuffle(v11", kernels[0].Source, StringComparison.Ordinal);
            Assert.DoesNotContain("simd_shuffle(v11", kernels[1].Source, StringComparison.Ordinal);
            var libraries = kernels.Select(kernel =>
            {
                Assert.True(MetalNative.TryCompileLibrary(kernel.Source, out var library, out var error), $"{error}\n{kernel.Source}");
                return library;
            }).ToArray();
            foreach (var distinct in (int[])[1, 2, 5, 64])
            {
                var input = Input(random, distinct);
                var bytes = new byte[BufferDwords * 4];
                Buffer.BlockCopy(input, 0, bytes, 0, bytes.Length);
                var results = new byte[2][];
                for (var kernel = 0; kernel < 2; kernel++)
                {
                    Assert.True(
                        MetalNative.TryExecuteWithArgumentBuffer(libraries[kernel], kernels[kernel].EntryPoint, (byte[])bytes.Clone(),
                            new byte[Resources.PushData.ByteSize], kernels[kernel].ArgumentLayout!, lanes, out results[kernel], out var error),
                        error);
                }

                for (var offset = 0; offset < bytes.Length; offset += 4)
                {
                    var loop = BinaryPrimitives.ReadUInt32LittleEndian(results[0].AsSpan(offset));
                    var once = BinaryPrimitives.ReadUInt32LittleEndian(results[1].AsSpan(offset));
                    Assert.True(loop == once,
                        $"{form} program {program} distinct {distinct} dword {offset / 4}: loop 0x{loop:X8}, one pass 0x{once:X8}\n{Dump(words)}");
                }

                Assert.NotEqual(bytes, results[1]);
                ran++;
            }
        }

        Assert.Equal(48, ran);
    }

    private static string Dump(Words words)
    {
        var text = new StringBuilder();
        foreach (var word in words.List)
        {
            text.Append($"{word:X8} ");
        }

        return text.ToString();
    }
}
