// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Random programs of nested ifs, loops and skips whose bodies write scalar registers, VCC, EXEC, SCC and vector registers, and
/// whose code after each join reads some of them back, in groups of one, two and four waves. Each runs with the branches a half takes alone and with every branch
/// testing the whole wave, and both have to store the words of a translation that keeps every mask as a pair.
/// SHARPEMU_TEST_HALF_BRANCH_FUZZ=first:count runs other seeds, or more.
/// As everywhere in this project, nothing executes without SHARPEMU_TEST_REQUIRE_DEVICE=1.
/// </summary>
public sealed class MslHalfLocalBranchFuzzTests(ITestOutputHelper output)
{
    private const string HalfLocalTest = "sharpemu_ballot(exec) == 0u";
    private const uint Vcc = 106, Exec = 126;

    /// <param name="uniform">Whether the programs also compute in v12-v15, mostly from scalars, and branch on compares of them.</param>
    private sealed class Asm(Random rng, int waves, bool uniform = false)
    {
        /// <summary>The register an if compares: the lane, or in a group of several waves the lane plus eight for each
        /// wave before it, so the waves' halves empty at different ifs.</summary>
        private readonly uint _compared = waves == 1 ? 0u : 11u;

        private static readonly uint[] Pairs = [0, 4, 6, 12, 14, 16, 18, Vcc];
        private readonly List<uint> _words = [];

        /// <summary>The random part of the program: where each instruction the reducer may take out begins.</summary>
        public List<int> Removable { get; } = [];

        private uint Pair() => Pairs[rng.Next(Pairs.Length)];

        private uint Scalar() => Pair() + (uint)rng.Next(2);

        /// <summary>v5, v6 or v7, the registers the program stores.</summary>
        private uint Vector() => 5u + (uint)rng.Next(3);

        /// <summary>A scalar register, a small constant, or (for a vector operation) a vector register.</summary>
        private uint Source(bool vector = false) => rng.Next(vector ? 4 : 3) switch
        {
            0 => 128u + (uint)rng.Next(64),
            3 => 256u + Vector(),
            _ => Scalar(),
        };

        private void Sop1(uint op, uint destination, uint source) => _words.Add(0xBE800000u | (destination << 16) | (op << 8) | source);

        private void Sop2(uint op, uint destination, uint first, uint second) =>
            _words.Add(0x80000000u | (op << 23) | (destination << 16) | (second << 8) | first);

        private void Sopk(uint op, uint register, uint immediate) => _words.Add(0xB0000000u | (op << 23) | (register << 16) | immediate);

        private void Vop2(uint op, uint destination, uint first, uint second) =>
            _words.Add((op << 25) | (destination << 17) | (second << 9) | first);

        private void Vop3(uint op, uint destination, uint first, uint second, uint third = 0, uint scalarDestination = 0) =>
            _words.AddRange([0xD4000000u | (op << 16) | (scalarDestination << 8) | destination, first | (second << 9) | (third << 18)]);

        private void Alu()
        {
            Removable.Add(_words.Count);
            if (uniform && rng.Next(2) == 0)
            {
                Uniform();
                return;
            }

            switch (rng.Next(37))
            {
                case 0 or 1: Sop1(0x03, Scalar(), Source()); break;                         // s_mov_b32
                case 2: Sop1(0x04, Pair(), Pair()); break;                                  // s_mov_b64
                case 3: Sop1(0x05, Scalar(), Source()); break;                              // s_cmov_b32
                case 4: Sop1(0x06, Pair(), Pair()); break;                                  // s_cmov_b64
                case 5: Sop1(0x10, Scalar(), Pair()); break;                                // s_bcnt1_i32_b64
                case 6: Sop1(rng.Next(2) == 0 ? 0x1Bu : 0x1Du, Scalar(), Source()); break;  // s_bitset0/1_b32
                case 7: Sop1(rng.Next(2) == 0 ? 0x1Cu : 0x1Eu, Pair(), Source()); break;    // s_bitset0/1_b64
                case 8 or 9: Sop2(0x00, Scalar(), Source(), Source()); break;               // s_add_u32
                case 10: Sop2(0x04, Scalar(), Source(), Source()); break;                   // s_addc_u32
                case 11: Sop2(0x0A, Scalar(), Source(), Source()); break;                   // s_cselect_b32
                case 12: Sop2(0x0F, Pair(), Pair(), rng.Next(2) == 0 ? Exec : Pair()); break; // s_and_b64
                case 13: Sop2(0x1F, Pair(), Pair(), Source()); break;                       // s_lshl_b64
                case 14: Sop2(0x25, Pair(), Source(), Source()); break;                     // s_bfm_b64
                case 15: _words.Add(0xBF070000u | (Source() << 8) | Source()); break;       // s_cmp_lg_u32
                case 16: _words.Add(0xBF120000u | (Pair() << 8) | Pair()); break;           // s_cmp_eq_u64
                case 17 or 18: Sopk(0x03, Scalar(), (uint)rng.Next(64)); break;             // s_cmpk_eq_i32
                case 19: Sopk(0x02, Scalar(), (uint)rng.Next(64)); break;                   // s_cmovk_i32
                case 20: Sopk(0x0F, Scalar(), (uint)rng.Next(64)); break;                   // s_addk_i32
                case 21: Sopk(0x10, Scalar(), (uint)rng.Next(64)); break;                   // s_mulk_i32
                case 22: Vop2(0x25, Vector(), Source(true), Vector()); break;               // v_add_nc_u32
                case 23: Vop2(0x01, Vector(), Source(true), Vector()); break;               // v_cndmask_b32, by VCC
                case 24: Vop3(0x101, Vector(), Source(true), 256u + Vector(), Pair()); break; // v_cndmask_b32, by a pair
                case 25: Vop2(0x28, Vector(), Source(true), Vector()); break;               // v_add_co_ci_u32, VCC in and out
                case 26: Vop3(0x30F, Vector(), Source(true), 256u + Vector(), 0, Pair()); break; // v_add_co_u32
                case 27: Vop3(0x128, Vector(), Source(true), 256u + Vector(), Pair(), Pair()); break; // v_add_co_ci_u32
                case 28: _words.Add(0x7D880000u | (Vector() << 9) | Source(true)); break;    // v_cmp_gt_u32 vcc
                case 29: Vop3(0xC4, Pair(), Source(true), 256u + Vector()); break;           // v_cmp_gt_u32 pair
                case 30: Vop3(0x169, Vector(), 256u + Vector(), Source(true)); break;        // v_mul_lo_u32
                case 31: Vop3(0x36D, Vector(), 256u + Vector(), Source(true), Source()); break; // v_add3_u32
                case 33: Sop2(0x0B, Pair(), rng.Next(3) == 0 ? Exec : Pair(), rng.Next(3) == 0 ? 128u : Pair()); break; // s_cselect_b64
                case 34: Sop1(0x10, Scalar(), Exec); break;                                 // s_bcnt1_i32_b64 of EXEC
                case 35 when rng.Next(3) == 0:
                    Sop1(rng.Next(2) == 0 ? 0x39u : 0x3Au, Pair(), Pair());                  // s_andn1/andn2_wrexec_b64
                    break;
                case 32: _words.Add(0x7E106D00u); break;                                    // v_cos_f32 v8, v0: writes no VCC
                default:
                    if (rng.Next(3) == 0)
                    {
                        _words.Add(0x7E000500u | (Scalar() << 17) | Vector());               // v_readfirstlane_b32
                    }
                    else
                    {
                        _words.AddRange([0xF4240004u | (Pair() << 6), 0xFA000000u | (uint)(rng.Next(16) * 4)]); // s_buffer_load_dwordx2
                    }

                    break;
            }
        }

        private uint Same() => 12u + (uint)rng.Next(4);

        /// <summary>Work on v12-v15 and masks that is often, not always, the same in every lane of EXEC.</summary>
        private void Uniform()
        {
            switch (rng.Next(12))
            {
                case 0 or 1: _words.Add(0x7E000200u | (Same() << 17) | Source()); break;     // v_mov_b32
                case 2 or 3: Vop2(0x25, Same(), Source(), Same()); break;                   // v_add_nc_u32
                case 4: Vop2(0x25, Same(), 256u + Same(), rng.Next(3) == 0 ? Vector() : Same()); break;
                case 5: Vop2(0x01, Same(), Source(), Same()); break;                        // v_cndmask_b32, by VCC
                case 6 or 7: _words.Add(0x7E000500u | (Scalar() << 17) | Same()); break;    // v_readfirstlane_b32
                case 8: Compare(Pair()); break;
                case 9: Sop2(0x0B, Pair(), rng.Next(2) == 0 ? Exec : 128u, rng.Next(2) == 0 ? Exec : 128u); break; // s_cselect_b64
                case 10: Sop2((uint)(0x0F + (2 * rng.Next(4))), Pair(), Pair(), rng.Next(3) == 0 ? Exec : Pair()); break; // s_and/or/xor/andn2_b64
                default: Vop2(0x25, Vector(), 256u + Same(), Vector()); break;              // v_add_nc_u32 into what is stored
            }
        }

        // v_cmp_gt_u32 pair, of scalars or v12-v15, as VOP3 or SDWA
        private void Compare(uint pair)
        {
            var (first, second) = (Source(), rng.Next(2) == 0 ? Source() : 256u + Same());
            if (rng.Next(2) == 0)
            {
                Vop3(0xC4, pair, first, second);
            }
            else
            {
                _words.AddRange([0x7D8800F9u | ((second & 0xFF) << 9), 0x06868000u | (second < 256 ? 0x80000000u : 0) | (pair << 8) | first]);
            }
        }

        private void Body(int depth)
        {
            for (var count = rng.Next(1, 5); count > 0; count--)
            {
                if (depth < 3 && rng.Next(4) == 0)
                {
                    If(depth + 1);
                }
                else if (depth < 3 && rng.Next(8) == 0)
                {
                    Skip(depth + 1);
                }
                else if (depth < 3 && rng.Next(12) == 0)
                {
                    Loop(depth + 1);
                }
                else
                {
                    Alu();
                }
            }
        }

        private void If(int depth)
        {
            // Lanes under a bound (often only one half's, or none), or an earlier mask.
            var saved = 20u + (2u * (uint)depth);
            if (rng.Next(4) == 0)
            {
                Sop1(0x24, saved, Pair());                                                  // s_and_saveexec_b64 saved, pair
            }
            else
            {
                _words.Add(0x7D880080u | (_compared << 9) | (uint)rng.Next(0, 65));         // v_cmp_gt_u32 vcc, bound, v0 or v11
                Sop1(0x24, saved, Vcc);
            }

            var branch = _words.Count;
            _words.Add(0);
            Body(depth);
            _words[branch] = 0xBF880000u | (uint)(_words.Count - branch - 1);                // s_cbranch_execz
            if (rng.Next(5) == 0)
            {
                Sop1(0x10, Scalar(), Exec);                                                 // s_bcnt1_i32_b64 of the narrowed EXEC
            }

            if (rng.Next(2) == 0)
            {
                Sop1(0x04, Exec, saved);                                                    // s_mov_b64 exec, saved
            }
            else
            {
                Sop2(0x11, Exec, Exec, saved);                                              // s_or_b64 exec, exec, saved
            }
        }

        /// <summary>A body the wave skips as a whole, by SCC, VCCZ or EXECNZ.</summary>
        private void Skip(int depth)
        {
            uint[] branches = [0xBF840000, 0xBF850000, 0xBF860000, 0xBF870000, 0xBF890000];
            if (uniform && rng.Next(4) != 0)
            {
                branches = [0xBF860000, 0xBF870000];
                Compare(Vcc);
            }

            var branch = _words.Count;
            _words.Add(0);
            Body(depth);
            _words[branch] = branches[rng.Next(branches.Length)] | (uint)(_words.Count - branch - 1);
        }

        /// <summary>A body the wave runs one to three times, or until no lane is left.</summary>
        private void Loop(int depth)
        {
            var (counter, saved) = (28u + (uint)depth, 32u + (2u * (uint)depth));
            var narrows = rng.Next(2) == 0;
            Sop1(0x04, saved, Exec);                                                        // s_mov_b64 saved, exec
            Sop1(0x03, counter, 129u + (uint)rng.Next(3));                                  // s_mov_b32 counter, trips
            var top = _words.Count;
            Body(depth);
            if (narrows)
            {
                _words.Add(0x7DA80080u | (_compared << 9) | (uint)rng.Next(0, 65));         // v_cmpx_gt_u32 bound, v0 or v11
                _words.Add(0xBF880003);                                                     // s_cbranch_execz past the loop
            }

            Sop2(0x00, counter, counter, 193);                                              // s_add_u32 counter, counter, -1
            _words.Add(0xBF078000u | counter);                                              // s_cmp_lg_u32 counter, 0
            _words.Add(0xBF850000u | (uint)((top - _words.Count - 1) & 0xFFFF));            // s_cbranch_scc1 top
            Sop1(0x04, Exec, saved);                                                        // s_mov_b64 exec, saved
        }

        public uint[] Program()
        {
            // Every lane gets its own address: an EXEC write may turn on lanes a cut-off group did not launch, and with no
            // address of their own they would race lane 0 for the words at address 0.
            Sop1(0x04, 40, Exec);                                                           // s_mov_b64 s[40:41], exec
            Sop1(0x04, Exec, 193);                                                          // s_mov_b64 exec, -1
            if (waves > 1)
            {
                _words.AddRange([0x361200FF, 0xFFC0]);                                      // v9 = thread & ~63
            }

            _words.AddRange([0xD7650000, 0x000100C1, 0xD7660000, 0x000200C1]);              // v0 = lane
            if (waves > 1)
            {
                Vop2(0x25, 10, 256 + 9, 0);                                                 // v10 = the thread
                _words.Add(0x34081482);                                                     // v4 = thread * 4
                _words.Add(0x2C161283);                                                     // v_lshrrev_b32 v11, 3, v9
                Vop2(0x25, 11, 256 + 11, 0);                                                // v11 = lane + wave * 8
            }
            else
            {
                _words.Add(0x34080082);                                                     // v4 = lane * 4
            }

            Sop1(0x04, Exec, 40);                                                           // s_mov_b64 exec, s[40:41]
            for (var vector = 5u; vector < 8; vector++)
            {
                Vop2(0x25, vector, 128u + (uint)rng.Next(64), 0);
            }

            for (var vector = 12u; uniform && vector < 16; vector++)
            {
                _words.Add(0x7E000200u | (vector << 17) | (128u + (uint)rng.Next(64)));      // v_mov_b32
            }

            foreach (var pair in Pairs)
            {
                _words.AddRange([0xBE8003FFu | (pair << 16), (uint)rng.Next(), 0xBE8003FFu | ((pair + 1) << 16), (uint)rng.Next()]);
            }

            for (var ifs = rng.Next(1, 4); ifs > 0; ifs--)
            {
                if (uniform && rng.Next(2) == 0)
                {
                    Skip(1);
                }

                If(1);
                for (var count = rng.Next(0, 4); count > 0; count--)
                {
                    Alu();
                }
            }

            for (var vector = 12u; uniform && vector < 16; vector++)
            {
                Vop2(0x25, 5 + (vector % 3), 256 + vector, 5 + (vector % 3));
            }

            var (first, apart) = ((uint)Reserved(waves), (uint)waves * 256);
            _words.AddRange([0xE0701000 | first, 0x80020504, 0xE0701000 | (first + apart), 0x80020604,
                0xE0701000 | (first + (2 * apart)), 0x80020704]);                           // store v5, v6, v7
            _words.Add(0xBF810000);
            return [.. _words];
        }
    }

    /// <summary>The bytes at the start of the buffer the programs' scalar loads read: with several waves, no other wave
    /// may be storing there.</summary>
    private static int Reserved(int waves) => waves == 1 ? 0 : 128;

    private static Gen5ComputeFixture Fixture(string name, uint[] words, int waves) =>
        new(name, words, 8, Reserved(waves) + (3 * waves * 64 * 4));

    [Theory]
    [InlineData(1, 96)]
    [InlineData(2, 48)]
    [InlineData(4, 48)]
    public void AHalfThatSkipsAlone_LeavesWhatTheWholeWaveWould(int waves, int count)
    {
        var first = 1;
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_HALF_BRANCH_FUZZ") is { Length: > 0 } range)
        {
            var parts = range.Split(':');
            (first, count) = (int.Parse(parts[0], CultureInfo.InvariantCulture), int.Parse(parts[1], CultureInfo.InvariantCulture));
        }

        var executes = Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1";
        if (executes)
        {
            Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        }

        var (alone, lanes, wrong) = (0, 0, new List<string>());
        for (var seed = first; seed < first + count; seed++)
        {
            var asm = new Asm(new Random(seed), waves);
            var words = asm.Program();
            // One group in four is cut off by the end of its dispatch.
            var threads = seed % 4 == 3 ? (uint)((waves - 1) * 64) + 20u + (uint)(seed % 40) : ShaderCompileRequest.UnboundedThreadCount;
            var fixture = Fixture($"half-branch-fuzz-{seed}", words, waves);
            // A loop each half runs alone tests its lanes with the same words (Gen5MslTranslator.GroupWaves.cs).
            var half = Compile(fixture, HalfSkips, threads, waves);
            if (HalfLocalTests(half) <=
                HalfLocalTests(Compile(fixture, new Gen5MslCodegenOptions { HalfLocalExecBranches = false }, threads, waves)))
            {
                continue;
            }

            alone++;
            lanes += Compile(fixture, new Gen5MslCodegenOptions(), threads, waves).Source != half.Source ? 1 : 0;
            if (!executes)
            {
                continue;
            }

            if (Difference(words, threads, waves) is not null)
            {
                wrong.Add($"seed {seed}: {Reduce(words, asm.Removable, threads, waves)}");
            }
        }

        output.WriteLine($"{alone} of {count} programs have a branch a half takes alone, {lanes} one a lane does");
        Assert.True(wrong.Count == 0, $"{wrong.Count} of {alone} differ\n{string.Join('\n', wrong.Take(5))}");
        Assert.True(alone * 5 >= count, $"only {alone} of {count} programs have a branch a half takes alone");
        Assert.True(lanes * 2 >= alone, $"only {lanes} of {alone} programs have a branch a lane takes alone");
    }

    // The same with values that are often one for the whole wave: compares and first-lane reads of them need no exchange
    // (Gen5MslTranslator.WaveUniform.cs), and the text says so with fewer exchanges than without it.
    [Theory]
    [InlineData(1, 128)]
    [InlineData(2, 48)]
    public void WhatEveryLaneHas_LeavesWhatTheWholeWaveWould(int waves, int count)
    {
        var first = 1;
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_HALF_BRANCH_FUZZ") is { Length: > 0 } range)
        {
            var parts = range.Split(':');
            (first, count) = (int.Parse(parts[0], CultureInfo.InvariantCulture), int.Parse(parts[1], CultureInfo.InvariantCulture));
        }

        static int Exchanges(Gen5MslShader shader) => shader.Source.Split("sharpemu_wave_set ^= 4u;").Length - 1;
        var executes = Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1";
        var (alone, wrong) = (0, new List<string>());
        for (var seed = first; seed < first + count; seed++)
        {
            var asm = new Asm(new Random(seed), waves, uniform: true);
            var words = asm.Program();
            var threads = seed % 4 == 3 ? (uint)((waves - 1) * 64) + 20u + (uint)(seed % 40) : ShaderCompileRequest.UnboundedThreadCount;
            var fixture = Fixture($"wave-uniform-fuzz-{seed}", words, waves);
            if (Exchanges(Compile(fixture, new Gen5MslCodegenOptions(), threads, waves)) >=
                Exchanges(Compile(fixture, new Gen5MslCodegenOptions { WaveUniformValues = false }, threads, waves)))
            {
                continue;
            }

            alone++;
            if (executes && Difference(words, threads, waves) is not null)
            {
                wrong.Add($"seed {seed}: {Reduce(words, asm.Removable, threads, waves)}");
            }
        }

        output.WriteLine($"{alone} of {count} programs lose an exchange");
        Assert.True(wrong.Count == 0, $"{wrong.Count} of {alone} differ\n{string.Join('\n', wrong.Take(5))}");
        Assert.True(alone * 3 >= count, $"only {alone} of {count} programs lose an exchange");
    }

    // Without the branches each lane takes on its own (Gen5MslTranslator.LaneSkips.cs), whose text is another.
    private static readonly Gen5MslCodegenOptions HalfSkips = new() { LaneSkips = false };

    /// <summary>The first stored word the forms disagree on, or null.</summary>
    private static string? Difference(uint[] words, uint threads, int waves)
    {
        var fixture = Fixture("half-branch-fuzz", words, waves);
        var lane = Execute(fixture, Compile(fixture, new Gen5MslCodegenOptions(), threads, waves), waves);
        var half = Execute(fixture, Compile(fixture, HalfSkips, threads, waves), waves);
        var whole = Execute(fixture, Compile(fixture, new Gen5MslCodegenOptions { HalfLocalExecBranches = false }, threads, waves), waves);
        var pairs = Execute(fixture, Compile(fixture,
            new Gen5MslCodegenOptions(ExecGuardElision: false, DeadMaskBallotElision: false) { HalfLocalExecBranches = false, WaveUniformValues = false }, threads, waves), waves);
        if (pairs.AsSpan().SequenceEqual(lane) && pairs.AsSpan().SequenceEqual(half) && pairs.AsSpan().SequenceEqual(whole))
        {
            return null;
        }

        var at = new[] { lane, half, whole }.Min(bytes => pairs.AsSpan().CommonPrefixLength(bytes)) / 4;
        uint Word(byte[] bytes) => BitConverter.ToUInt32(bytes, at * 4);
        var stored = at - (Reserved(waves) / 4);
        return $"v{5 + (stored / (64 * waves))} of lane {stored % (64 * waves)}: lane alone {Word(lane):X}, half alone {Word(half):X}, whole wave {Word(whole):X}, every mask a pair {Word(pairs):X}";
    }

    /// <summary>The program with every instruction gone that the difference does not need, as words for a disassembler.</summary>
    private static string Reduce(uint[] words, List<int> removable, uint threads, int waves)
    {
        var reduced = (uint[])words.Clone();
        for (var index = removable.Count - 1; index >= 0; index--)
        {
            var end = removable[index] + InstructionLength(words[removable[index]]);
            var saved = reduced[removable[index]..end];
            reduced.AsSpan(removable[index]..end).Fill(0xBF800000); // s_nop
            if (Difference(reduced, threads, waves) is null)
            {
                saved.CopyTo(reduced, removable[index]);
            }
        }

        return $"{Difference(reduced, threads, waves)}\n{string.Join(' ', reduced.Select(word => word.ToString("X8", CultureInfo.InvariantCulture)))}";
    }

    private static int InstructionLength(uint word) => (word >> 26) is 0x35 or 0x3D ? 2 : 1;

    private static int HalfLocalTests(Gen5MslShader shader) => shader.Source.Split(HalfLocalTest).Length - 1;

    private static Gen5MslShader Compile(Gen5ComputeFixture fixture, Gen5MslCodegenOptions options, uint threads, int waves)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, 64, (uint)(64 * waves), threadCountX: threads);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader;
    }

    private static byte[] Execute(Gen5ComputeFixture fixture, Gen5MslShader shader, int waves)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint,
            Enumerable.Repeat((byte)0xCD, fixture.StoreBackingBytes).ToArray(), new byte[Resources.PushData.ByteSize],
            shader.ArgumentLayout!, (uint)(64 * waves), out var result, out var runError), runError);
        return result;
    }
}
