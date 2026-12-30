// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
using System.Buffers.Binary;
using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Ir;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Random programs around global loads through two bases: reloads and scratch writes of either base or one half, branches,
/// loops, partial EXEC, and bases and offsets on every side of the mapped range. Each runs with the address regions and
/// with the page-table walk at every load, and both have to store the same words and report the same faults.
/// SHARPEMU_TEST_REGION_FUZZ=first:count runs other seeds, or more of them.
/// Then one small program for each way a region could go wrong unseen (<see cref="Shape"/>), each with the wrong code
/// beside it, which has to show. As everywhere in this project, nothing executes without SHARPEMU_TEST_REQUIRE_DEVICE=1.
/// </summary>
public sealed class Gen5MslAddressRegionFuzzTests(ITestOutputHelper output)
{
    private const int BoundBytes = 16384, OffsetA = 0, OffsetB = 0x100, BaseTable = 0x200, Results = 0x400;
    private const uint FaultWords = 0x4000, BoundAddress = 0x200000;
    private const ulong PageBytes = 1ul << DeviceAddressPaging.PageBits, GuestBase = 0x4000_0000, GuestBytes = 4 * PageBytes;

    private static bool Executes
    {
        get
        {
            if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return false;
            Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
            return true;
        }
    }

    private static readonly ulong[] BaseChoices =
    [
        GuestBase + 0x40, GuestBase, GuestBase + 0x1234 & ~3ul, GuestBase + GuestBytes + 0x10_0000, GuestBase + 0x42, GuestBase + 0x101,
        GuestBase - 0x20, GuestBase - 4, GuestBase + GuestBytes - 0x30, GuestBase + GuestBytes - 4, GuestBase + GuestBytes + PageBytes + 8,
        GuestBase + GuestBytes + 3 * PageBytes - 0x10, 0xABCD_0000_4000_0040, 0x0001_0000_4000_0100, 0xFFFF_FFFF_FFC0, 0xFFFF_FFFF_FFFF_FFF0, 0,
        GuestBase + 2 * PageBytes - 8,
    ];

    private sealed class Asm(Random rng, bool wave64, bool movrel)
    {
        public readonly List<uint> W = [];
        private int _depth, _loops;

        private uint Sgpr() => rng.Next(2) == 0 ? 4u : 6u;

        private void GlobalLoad(uint pair)
        {
            var n = (uint)rng.Next(1, 5);
            var op = n switch { 1 => 12u, 2 => 13u, 3 => 15u, _ => 14u };
            var offset = rng.Next(4) switch { 0 => 0u, 1 => (uint)rng.Next(0, 64), 2 => 2047u - (uint)rng.Next(0, 16), _ => (uint)rng.Next(0, 2048) };
            var dst = 10u + (uint)rng.Next(0, 17 - (int)n);
            var addr = rng.Next(6) switch { 0 or 1 => 1u, 2 or 3 => 9u, 4 => dst + (uint)rng.Next(0, (int)n), _ => 10u + (uint)rng.Next(0, 16) };
            W.AddRange([0xDC008000u | (op << 18) | offset, (dst << 24) | (pair << 16) | addr]);
        }

        private void Reload(uint pair)
        {
            var k = (uint)rng.Next(16);
            W.AddRange([0xF4240000u | (pair << 6) | 4u, 0xFA000000u | (BaseTable + (k * 8))]);
        }

        private void Scratch(uint pair)
        {
            switch (rng.Next(movrel ? 11 : 10))
            {
                case 0: W.Add(0xBE800300u | ((pair + (uint)rng.Next(2)) << 16) | (128u + (uint)rng.Next(64))); break;      // s_mov_b32 half
                case 1: W.Add(0x87800000u | (pair << 16) | (126u << 8) | 106u); break;                                      // s_and_b64 pair, vcc, exec
                case 2: W.AddRange([0xD4C40000u | pair, 256u | (257u << 9)]); break;                                       // v_cmp_gt_u32 pair, v0, v1
                case 3: W.Add(0x7E000501u | ((pair + (uint)rng.Next(2)) << 17)); break;                                    // v_readfirstlane
                case 4: W.Add(0xBE800400u | (pair << 16) | 126u); break;                                                    // s_mov_b64 pair, exec
                case 5: W.Add(0xBE801000u | ((pair - 1) << 16) | 126u); break;                                              // s_bcnt1_i32_b64 s[pair-1] (kills pair in the IR, not in the code)
                case 6: W.Add(0x85800000u | (pair << 16) | (193u << 8) | 128u); break;                                      // s_cselect_b64 pair, 0, -1
                case 7: W.Add(0xBE800600u | (pair << 16) | 126u); break;                                                    // s_cmov_b64 pair, exec
                case 8: W.Add(0xBE802400u | (pair << 16) | 193u); break;                                                    // s_and_saveexec_b64 pair, -1
                case 9: W.AddRange([0xD70F6A00u & 0xFFFF0000u | (pair << 8) | 30u, 256u | (257u << 9)]); break;            // v_add_co_u32 v30, pair, v0, v1
                default: W.AddRange([0xBEFC0380u | 0u, 0xBE803000u | (pair << 16) | 130u]); break;                         // s_mov_b32 m0,0 ; s_movreld_b32 pair, 2
            }
        }

        private void Exec()
        {
            uint Mask() => rng.Next(3) switch { 0 => 0xFFFFFFFF, 1 => (uint)rng.NextInt64(1L << 32), _ => 0xFF00FF0F };
            W.AddRange([0xBEFE03FF, Mask()]);
            if (wave64) W.AddRange([0xBEFF03FF, Mask()]);
        }

        public void Block(int size)
        {
            for (var i = 0; i < size; i++)
            {
                switch (rng.Next(20))
                {
                    case < 10: GlobalLoad(Sgpr()); break;
                    case 10 or 11: Reload(Sgpr()); break;
                    case 12:
                    {
                        // one half, or both pairs at once
                        var k = (uint)rng.Next(15);
                        if (rng.Next(2) == 0) W.AddRange([0xF4280000u | (4u << 6) | 4u, 0xFA000000u | (BaseTable + (k * 8))]);
                        else { var half = (uint)rng.Next(2); W.AddRange([0xF4200000u | ((Sgpr() + half) << 6) | 4u, 0xFA000000u | (BaseTable + (k * 8) + (half * 4))]); }
                        break;
                    }
                    case 13 or 14:
                    {
                        var pair = Sgpr();
                        Scratch(pair);
                        if (rng.Next(12) != 0) { if (rng.Next(3) == 0) GlobalLoad(pair == 4 ? 6u : 4u); Reload(pair); }
                        break;
                    }
                    case 15: Exec(); break;
                    case 16 or 17 when _depth < 3:
                    {
                        // if (counter-dependent) { body } [else { body }]
                        W.Add(0xBF000000u | ((uint)rng.Next(6, 12) << 16) | ((128u + (uint)rng.Next(4)) << 8) | (20u + (uint)rng.Next(3)));
                        var at = W.Count; W.Add(0);
                        _depth++; Block(rng.Next(1, 5)); _depth--;
                        if (rng.Next(2) == 0)
                        {
                            var over = W.Count; W.Add(0);
                            W[at] = (rng.Next(2) == 0 ? 0xBF840000u : 0xBF850000u) | (uint)(W.Count - at - 1);
                            _depth++; Block(rng.Next(1, 4)); _depth--;
                            W[over] = 0xBF820000u | (uint)(W.Count - over - 1);
                        }
                        else W[at] = (rng.Next(3) switch { 0 => 0xBF840000u, 1 => 0xBF850000u, _ => 0xBF880000u }) | (uint)(W.Count - at - 1);
                        break;
                    }
                    case 18 when _depth < 3 && _loops < 3:
                    {
                        var counter = 20u + (uint)_loops++;
                        W.Add(0xBE800380u | (counter << 16));
                        var top = W.Count;
                        _depth++; Block(rng.Next(2, 7)); _depth--;
                        W.Add(0x80000000u | (counter << 16) | (129u << 8) | counter);
                        W.Add(0xBF0A0000u | ((128u + (uint)rng.Next(2, 5)) << 8) | counter);
                        W.Add(0xBF850000u | (ushort)(top - W.Count - 1));
                        break;
                    }
                    default: GlobalLoad(Sgpr()); break;
                }
            }
        }
    }

    private static uint[] Program(int seed, bool wave64, bool bvh)
    {
        var rng = new Random(seed);
        var asm = new Asm(rng, wave64, seed % 9 == 0);
        var w = asm.W;
        if (bvh)
        {
            w.AddRange([0xBEFE0380, 0xBEFF0380]);
            w.AddRange([0xF1948F01, 2u | (16u << 8) | (3u << 16)]);
        }

        w.AddRange([0xBEFE03C1]);
        if (wave64) w.Add(0xBEFF03C1);
        w.AddRange([0xBE940380, 0xBE950380, 0xBE960380]);
        w.Add(0x34040082);
        w.AddRange([0xE0301000 | OffsetA, 0x80020102, 0xE0301000 | OffsetB, 0x80020902]);
        w.Add(0xBF8C3F70);
        for (var i = 0u; i < 16; i++) w.AddRange([0x7E0002FFu | ((10 + i) << 17), i * 12]);
        asm.Block(rng.Next(14, 30));
        w.Add(0xBEFE03C1);
        if (wave64) w.Add(0xBEFF03C1);
        w.Add(0x34060086); // v3 = v0 << 6
        for (var first = 0u; first < 16; first += 4)
            w.AddRange([0xE0781000u | (Results + (first * 4)), 0x80020003u | ((10 + first) << 8)]);
        w.Add(0xBF810000);
        return [.. w];
    }

    private static uint Offset(Random rng) => rng.Next(9) switch
    {
        0 => (uint)rng.Next(0, 64), 1 => (uint)rng.Next(0, (int)GuestBytes), 2 => (uint)GuestBytes - (uint)rng.Next(0, 0x900),
        3 => (uint)(PageBytes * (ulong)rng.Next(1, 5)) - (uint)rng.Next(0, 0x60), 4 => uint.MaxValue - (uint)rng.Next(0, 0x900),
        5 => 0x7FFFFFFFu - (uint)rng.Next(0, 0x900), 6 => 0x80000000u + (uint)rng.Next(0, 64), 7 => (uint)GuestBytes + (uint)rng.Next(0, 5 * (int)PageBytes),
        _ => (uint)rng.Next(0, 256) * 4,
    };

    private static uint GuestWord(ulong offset) =>
        // Half the words are small offsets, so that loaded data is a useful address too.
        ((offset >> 2) & 1) == 0 ? (uint)((offset * 2654435761ul >> 7) & 0xFFFF) : 0x9E37_0000u ^ ((uint)(offset / 4) * 0x0101_0101u);

    private static (byte[] Result, uint[] Faults) Execute(string source, Gen5MslShader shader, Case it)
    {
        var (_, _, bindings, table, user, bound, flag, indexed, lanes) = it;
        var guest = new byte[GuestBytes];
        for (var offset = 0; offset < guest.Length; offset += 4) BinaryPrimitives.WriteUInt32LittleEndian(guest.AsSpan(offset), GuestWord((ulong)offset));
        var (tables, faults) = MetalNative.CreateGuestMapping(GuestBase, guest, FaultWords, trailingRanges: 3, indexed: indexed);
        if (flag != 0)
        {
            MetalNative.WriteWord(tables[0].Buffer, 3, ((uint)flag << 30) | 5u);
            MetalNative.WriteWord(faults, 2, 16);
            MetalNative.WriteWord(faults, 3, 8);
        }

        var push = new byte[PushData.ByteSize];
        for (var index = 0; index < bindings.UserDataRegisters.Count; index++)
        {
            var register = bindings.UserDataRegisters[index];
            var value = register is >= 4 and <= 7 ? (uint)(user[(register - 4) / 2] >> (int)((register & 1) * 32)) : 0u;
            BinaryPrimitives.WriteUInt32LittleEndian(push.AsSpan((int)(bindings.PushDataStartDword + index) * 4), value);
        }

        Assert.True(MetalNative.TryCompileLibrary(source, out var library, out var error), error + "\n" + source);
        try
        {
            List<DeviceTable> all = [.. tables];
            if (bindings.UsesFlattenedTable) all.Add(MetalNative.CreateWordTable(DescriptorBindingKind.FlattenedResourceTable, table));
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bound, push, shader.ArgumentLayout!, lanes, out var result, out var cap, out error, tables: all), error);
            Assert.Equal(0u, cap);
            return (result, MetalNative.ReadWords(faults, (int)FaultWords));
        }
        finally { MetalNative.ReleaseCollisionLibrary(library); }
    }

    private sealed record Case(Gen5MslShader Walk, Gen5MslShader Region, BindingLayout Bindings, uint[] Table, ulong[] User, byte[] Bound, int Flag, bool Indexed, uint Lanes)
    {
        public bool TakesRegions => Region.Source.Contains("Gen5AddressRegion sharpemu_region", StringComparison.Ordinal);
    }

    private static Case Build(int seed, int lanes, string mode, uint[]? program = null, ulong[]? fixedBases = null, Func<int, uint>? offsets = null)
    {
        var options = mode switch
        {
            "dispatcher" => new Gen5MslCodegenOptions { StructuredControlFlow = false },
            "plain" => new Gen5MslCodegenOptions { StructuredControlFlow = false, RegisterAllocation = false },
            _ => new Gen5MslCodegenOptions(),
        };
        var words = program ?? Program(seed, lanes == 64, mode == "bvh");
        var rng = new Random(seed * 7919);
        var bases = fixedBases ?? Enumerable.Range(0, 16).Select(_ => rng.Next(3) == 0 ? GuestBase + (ulong)rng.Next(0, 0x800) * 4 : BaseChoices[rng.Next(BaseChoices.Length)]).ToArray();
        ulong[] user = fixedBases is null ? [bases[rng.Next(16)], bases[rng.Next(16)]] : [bases[0], bases[1]];
        var bound = new byte[BoundBytes];
        for (var lane = 0; lane < 64; lane++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(OffsetA + (lane * 4)), offsets?.Invoke(lane) ?? Offset(rng));
            BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(OffsetB + (lane * 4)), Offset(rng));
        }

        for (var i = 0; i < bases.Length; i++) BinaryPrimitives.WriteUInt64LittleEndian(bound.AsSpan(BaseTable + (i * 8)), bases[i]);
        var userData = new uint[16];
        for (var i = 0; i < 4; i++) userData[4 + i] = (uint)(user[i / 2] >> ((i & 1) * 32));
        userData[8] = BoundAddress;
        userData[10] = BoundBytes;
        userData[11] = 4 | (5 << 3) | (6 << 6) | (7 << 9) | (20u << 12);
        bool Read(ulong address, out uint word)
        {
            word = 0;
            if (address is < BoundAddress or > BoundAddress + BoundBytes - 4) return false;
            word = BinaryPrimitives.ReadUInt32LittleEndian(bound.AsSpan((int)(address - BoundAddress)));
            return true;
        }

        var table = Array.Empty<uint>();
        var request = Gen5ComputeFixtures.RequestOrThrow(Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("region-fuzz", words, 8, BoundBytes)),
            ShaderStage.Compute, waveLaneCount: (uint)lanes, localSizeX: (uint)lanes,
            runtimeInputs: new ResourceRuntimeInputs { UserData = userData, ReadMemory = Read, ReadCleanMemory = Read },
            materializedSnapshot: snapshot => table = snapshot.FlattenedResourceTable);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var walk, out var error, options with { AddressRegions = false }), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var region, out error, options with { AddressRegions = true }), error);
        // Every fifth program reads a range that reports its lookups, by granule or by backing page.
        return new(walk!, region!, request.Bindings, table, user, bound, seed % 5 == 0 ? 1 + (seed / 5 % 2) : 0, seed % 2 == 0, (uint)lanes);
    }

    private static string? Difference(Case it, string source)
    {
        var (words, faults) = Execute(it.Walk.Source, it.Walk, it);
        var (actualWords, actualFaults) = Execute(source, it.Region, it);
        if (it.Flag != 0)
        {
            // How often a lookup is reported may differ, whether it is reported may not.
            var counter = 2 - it.Flag;
            if ((faults[counter] == 0) != (actualFaults[counter] == 0)) return "lookups reported";
            faults[counter] = actualFaults[counter] = 0;
        }

        return !words.AsSpan().SequenceEqual(actualWords) ? "words" : !faults.AsSpan().SequenceEqual(actualFaults) ? "faults" : null;
    }

    [Theory]
    [InlineData(32, "structured", 8)]
    [InlineData(64, "structured", 8)]
    [InlineData(32, "dispatcher", 4)]
    [InlineData(64, "plain", 1)]
    [InlineData(32, "bvh", 3)]
    public void RandomProgramsReadTheSameWordsAndReportTheSameFaults(int lanes, string mode, int count)
    {
        var first = 1;
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REGION_FUZZ")?.Split(':') is { Length: 2 } range)
            (first, count) = (int.Parse(range[0]), int.Parse(range[1]));
        var (taken, executes) = (0, Executes);
        var differences = new List<string>();
        for (var seed = first; seed < first + count; seed++)
        {
            var it = Build(seed, lanes, mode);
            if (!it.TakesRegions) continue;
            taken++;
            if (executes && Difference(it, it.Region.Source) is { } what) differences.Add($"seed {seed}: {what} differ, flag {it.Flag}");
        }

        output.WriteLine($"{mode} wave{lanes}: {taken} of {count} programs take the regions, {differences.Count} differ");
        Assert.Empty(differences);
        Assert.True(taken * 2 >= count, $"only {taken} of {count} programs take the regions");
    }

    // The control: the same programs without the region updates after a base's write have to show a difference.
    [Theory]
    [InlineData(32)]
    [InlineData(64)]
    public void AMissedUpdateShows(int lanes)
    {
        if (!Executes) return;
        var caught = 0;
        for (var seed = 1; seed <= 24 && caught == 0; seed++)
        {
            var it = Build(seed, lanes, "structured");
            var stale = Regex.Replace(it.Region.Source, @"\n\s+sharpemu_region\d = [^\n]*", string.Empty);
            if (stale != it.Region.Source && Difference(it, stale) is { } what) { caught++; output.WriteLine($"seed {seed}: {what}"); }
        }

        Assert.Equal(1, caught);
    }

    [Theory]
    [InlineData(ShaderStage.Vertex)]
    [InlineData(ShaderStage.Pixel)]
    public void VertexAndPixelProgramsTakeTheRegions(ShaderStage stage)
    {
        uint[] tail = stage == ShaderStage.Vertex ? Gen5ComputeFixtures.VertexWords : Gen5ComputeFixtures.PixelWords;
        var words = new List<uint> { 0x7E020280 };
        for (var i = 0u; i < 6; i++) words.AddRange([0xDC308000u | (i * 4), ((10 + i) << 24) | (4u << 16) | 1u]);
        words.AddRange([0xF4240104, 0xFA000010u]);
        for (var i = 0u; i < 6; i++) words.AddRange([0xDC348000u | (i * 4), ((16 + (i * 2)) << 24) | (4u << 16) | (10u + i)]);
        words.AddRange(tail.Take(tail.Length - 1));
        words.Add(0x7E000310);
        words.Add(0xBF810000);
        // A store through the guest pointer as well, so the loads have a use.
        words.InsertRange(words.Count - 1, [0xDC708000u, (4u << 16) | (16u << 8) | 1u]);
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("stage", [.. words], 0, 0));
        var request = stage == ShaderStage.Pixel
            ? Gen5ComputeFixtures.RequestOrThrow(program, stage, pixelOutputs: [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Float, default)])
            : Gen5ComputeFixtures.RequestOrThrow(program, stage);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, new Gen5MslCodegenOptions()), error);
        Assert.Contains("Gen5AddressRegion sharpemu_region4 = sharpemu_address_region", shader!.Source);
        if (!Executes) return;
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out error), error);
        MetalNative.ReleaseCollisionLibrary(library);
    }

    public enum Shape
    {
        HalfReload,             // a scalar load of the high half alone
        ReloadAtTheEndOfABlock, // the base's write is the last instruction before a branch target
        BothBasesAtOnce,        // one scalar load writes two bases
        EightDwords,            // a scalar load of s[0:7], both bases in its second half
        PageBehindTheRange,     // a base in the unmapped page right behind the range
        LastDwordOfTheRange,    // loads that take the walk and end at the last mapped dword
        NegativeOffset,         // loads below the base, which keep the walk
        MaskMove,               // wave64: s_mov_b64 of the base between its loads, code only after the program is emitted
        MaskMoveInALoop,        // the same at the end of a loop, read at its next trip
        ScratchMask,            // the same into a base that is loaded again before its next read
    }

    private static uint[] Program(Shape shape, int lanes)
    {
        List<uint> w = lanes == 64 ? [0xBEFE03C1, 0xBEFF03C1] : [0xBEFE03C1];
        w.AddRange([0xBE940380, 0x34040082, 0xE0301000 | OffsetA, 0x80020102, 0xBF8C3F70]); // s20 = 0, v2 = v0 << 2, v1 = offset
        for (var i = 0u; i < 16; i++) w.AddRange([0x7E0002FFu | ((10 + i) << 17), i * 12]);
        switch (shape)
        {
            case Shape.HalfReload: Loads(4, 10); Reload(8, 5, 2, half: 1); Loads(4, 14); break;
            case Shape.ReloadAtTheEndOfABlock:
                Loads(4, 10);
                w.AddRange([0xBF068080, 0xBF840002]); // s_cmp_eq_u32 0, 0; s_cbranch_scc0 past the reload
                Reload(9, 4, 1);
                Loads(4, 14);
                break;
            case Shape.BothBasesAtOnce: Loads(4, 10); Loads(6, 14); Reload(10, 4, 2); Loads(4, 18); Loads(6, 22); break;
            case Shape.EightDwords: Loads(4, 10); Loads(6, 14); Reload(11, 0, 1); Loads(4, 18); Loads(6, 22); break;
            case Shape.PageBehindTheRange: Reload(9, 4, 5); Loads(4, 10); break;
            case Shape.LastDwordOfTheRange: Loads(4, 10); break;
            case Shape.NegativeOffset: Loads(4, 10); Loads(4, 14, -16); break;
            case Shape.MaskMove: Reload(9, 12, 1); Loads(4, 10); w.Add(0xBE84040C); Loads(4, 14); break; // s_mov_b64 s[4:5], s[12:13]
            case Shape.ScratchMask: Reload(9, 12, 1); Loads(4, 10); w.Add(0xBE84040C); Reload(9, 4, 3); Loads(4, 14); break;
            case Shape.MaskMoveInALoop:
                Reload(9, 12, 1);
                var top = w.Count;
                Loads(4, 10);
                w.AddRange([0xBE84040C, 0x80148114, 0xBF0A8214]); // the move; s_add_u32 s20, s20, 1; s_cmp_lt_u32 s20, 2
                w.Add(0xBF850000u | (ushort)(top - w.Count - 1)); // s_cbranch_scc1 top
                break;
        }

        w.Add(0x34060086); // v3 = v0 << 6
        for (var first = 0u; first < 16; first += 4) w.AddRange([0xE0781000u | (Results + (first * 4)), 0x80020003u | ((10 + first) << 8)]);
        w.Add(0xBF810000);
        return [.. w];

        // Four global_load_dword v[first + i], s[pair:pair+1], v1 at offset + 4 * i.
        void Loads(uint pair, uint first, int offset = 0)
        {
            for (var i = 0; i < 4; i++) w.AddRange([0xDC308000u | ((uint)(offset + (i * 4)) & 0xFFF), ((first + (uint)i) << 24) | (pair << 16) | 1u]);
        }

        // s_buffer_load_dword / x2 / x4 / x8 (8 to 11) into s[destination...] from the base table.
        void Reload(uint opcode, uint destination, uint index, uint half = 0) =>
            w.AddRange([0xF4000000u | (opcode << 18) | (destination << 6) | 4u, 0xFA000000u | (BaseTable + (index * 8) + (half * 4))]);
    }

    private static readonly Regex Refresh = new(@"\n\s+sharpemu_region\d = sharpemu_address_region\([^\n]*", RegexOptions.Compiled);

    // The same program with one thing wrong. Every one of these reads other words or reports other faults.
    private static List<string> Wrong(Shape shape, string source)
    {
        List<string> wrong = shape switch
        {
            // The page behind the range counts as its next one, in the flat table's text.
            Shape.PageBehindTheRange => [source.Replace("    uint page = flat[slot];\n    uint pages",
                "    uint page = (flat[slot] & 0x7FFFFFFFu) == 0u && flat[slot - 1u] != 0u ? flat[slot - 1u] + 1u : flat[slot];\n    uint pages", StringComparison.Ordinal)],
            Shape.LastDwordOfTheRange => [Regex.Replace(source, @"(= sharpemu_load_outside_region\(.*), 1u\);", "$1, 4u);")],
            Shape.HalfReload or Shape.ReloadAtTheEndOfABlock or Shape.BothBasesAtOnce or Shape.EightDwords =>
                [.. Refresh.Matches(source).Select(match => source.Remove(match.Index, match.Length))],
            _ => [],
        };
        if (shape == Shape.BothBasesAtOnce)
        {
            // Each base's region at entry under the other's name.
            wrong.Add(Regex.Replace(source, @"Gen5AddressRegion sharpemu_region([46]) =", match => $"Gen5AddressRegion sharpemu_region{(match.Groups[1].Value == "4" ? 6 : 4)} ="));
        }

        return wrong;
    }

    [Theory]
    [InlineData(Shape.HalfReload, 32, 1)]
    [InlineData(Shape.HalfReload, 64, 1)]
    [InlineData(Shape.ReloadAtTheEndOfABlock, 32, 1)]
    [InlineData(Shape.ReloadAtTheEndOfABlock, 64, 1)]
    [InlineData(Shape.BothBasesAtOnce, 32, 3)]
    [InlineData(Shape.BothBasesAtOnce, 64, 3)]
    [InlineData(Shape.EightDwords, 32, 2)]
    [InlineData(Shape.EightDwords, 64, 2)]
    [InlineData(Shape.PageBehindTheRange, 32, 1)]
    [InlineData(Shape.LastDwordOfTheRange, 32, 1)]
    [InlineData(Shape.NegativeOffset, 32, 0)]
    [InlineData(Shape.MaskMove, 64, 0)]
    [InlineData(Shape.MaskMoveInALoop, 64, 0)]
    [InlineData(Shape.ScratchMask, 64, 0)]
    public void ARegionThatWouldGoWrongShows(Shape shape, int lanes, int wrongPrograms)
    {
        const ulong end = GuestBase + GuestBytes;
        ulong[] bases =
        [
            shape == Shape.LastDwordOfTheRange ? GuestBase + 0x42 : GuestBase + 0x40, GuestBase + 0x1040, 0x1_4000_0040, GuestBase + 0x2080,
            GuestBase + 0x3000, end + 0x20, GuestBase + 0x80, GuestBase + 0x500,
        ];
        var it = Build(1, lanes, "structured", Program(shape, lanes), bases,
            lane => shape == Shape.LastDwordOfTheRange ? (uint)GuestBytes - 0x50 : (uint)lane * 64);
        var source = it.Region.Source;
        // A base an instruction computes keeps the walk, in a wave64 program too, where the write is not in the text yet.
        Assert.Equal(shape is not (Shape.MaskMove or Shape.MaskMoveInALoop), it.TakesRegions);
        if (shape == Shape.NegativeOffset) Assert.Equal(4, Regex.Count(source, @"= sharpemu_load_outside_region\("));
        if (shape == Shape.ScratchMask) Assert.Equal(1, Regex.Count(source, @"\n\s+sharpemu_region4 = Gen5AddressRegion\{ nullptr, 0u \};"));
        var wrong = Wrong(shape, source);
        Assert.Equal(wrongPrograms, wrong.Count);
        Assert.DoesNotContain(source, wrong);
        if (!Executes) return;

        Assert.Null(Difference(it, source));
        Assert.All(wrong, program => Assert.NotNull(Difference(it, program)));
    }
}
