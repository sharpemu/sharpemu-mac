// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Wave32 compute programs whose mask registers hold the lane's own bit (Gen5MslTranslator.ComputeLaneBits.cs). Random programs
/// of nested ifs, loops that lanes leave one by one and scalar skips, over registers that hold masks and numbers in turn, with
/// scalars parked in VGPR lanes and reads of other lanes, have to store what the form with a ballot for every mask stores.
/// SHARPEMU_TEST_LANE_BITS_FUZZ=first:count runs other seeds, or more. Nothing executes without SHARPEMU_TEST_REQUIRE_DEVICE=1.
/// </summary>
public sealed class MslComputeLaneBitsTests(ITestOutputHelper output)
{
    private const uint Vcc = 106, Exec = 126, Zero = 128, Ones = 193;
    private const uint Areas = 5;

    private static readonly Gen5MslCodegenOptions Ballots = new() { ComputeLaneBits = false };

    private static readonly Gen5MslCodegenOptions Plain =
        new(ExecGuardElision: false, DeadMaskBallotElision: false) { ComputeLaneBits = false };

    private static uint Sop1(uint op, uint destination, uint source) => 0xBE800000u | (destination << 16) | (op << 8) | source;

    private static uint Sop2(uint op, uint destination, uint first, uint second) =>
        0x80000000u | (op << 23) | (destination << 16) | (second << 8) | first;

    private static uint Vop2(uint op, uint destination, uint first, uint second) =>
        (op << 25) | (destination << 17) | (second << 9) | first;

    private static uint Mov(uint destination, uint source) => Sop1(0x03, destination, source);

    private static uint VMov(uint destination, uint source) => 0x7E000200u | (destination << 17) | source;

    private static uint ReadFirstLane(uint destination, uint vector) => 0x7E000500u | (destination << 17) | vector;

    private static uint[] Vop3(uint op, uint destination, uint first, uint second, uint third = 0) =>
        [0xD4000000u | (op << 16) | destination, first | (second << 9) | (third << 18)];

    private static uint[] CompareGt(uint mask, uint first, uint vector) => Vop3(0xC4, mask, first, 256 + vector);

    private static uint[] WriteLane(uint vector, uint source, uint lane) => Vop3(0x361, vector, source, 128 + lane);

    private static uint[] ReadLane(uint destination, uint vector, uint lane) => Vop3(0x360, destination, 256 + vector, 128 + lane);

    // buffer_store_dword v, s[8:11], at v4 + 128 * area
    private static uint[] Store(uint vector, uint area) => [0xE0701000u | (area * 128), 0x80020004u | (vector << 8)];

    private static readonly uint[] LaneAndAddress =
    [
        0xD7650000, 0x000100C1,         // v_mbcnt_lo_u32_b32 v0, -1, 0
        0x34080082,                     // v_lshlrev_b32 v4, 2, v0
    ];

    private const uint End = 0xBF810000;

    private sealed class Asm(Random rng, bool mixes)
    {
        // s20-s25 and VCC mostly hold masks, s0-s5 numbers.
        private static readonly uint[] MaskRegisters = [20, 21, 22, 23, 24, 25, Vcc];
        private readonly List<uint> _words = [];
        private int _loops;

        public List<int> Removable { get; } = [];

        // Now and then the other kind of register.
        private uint Mask() => mixes && rng.Next(60) == 0 ? (uint)rng.Next(6) : MaskRegisters[rng.Next(MaskRegisters.Length)];

        private uint Number() => mixes && rng.Next(60) == 0 ? MaskRegisters[rng.Next(MaskRegisters.Length)] : (uint)rng.Next(6);

        private uint MaskSource() => rng.Next(12) switch { 0 => Zero, 1 => Ones, 2 or 3 => Exec, _ => Mask() };

        private uint NumberSource() => rng.Next(3) == 0 ? Zero + (uint)rng.Next(64) : Number();

        private uint Vector() => 5u + (uint)rng.Next(3);

        private uint VectorSource() => rng.Next(2) == 0 ? 256 + Vector() : NumberSource();

        // Now and then a lane that holds the other kind: v16 parks masks, v17 numbers.
        private uint Park(bool mask) => (mixes && rng.Next(30) == 0) != mask ? 16u : 17u;

        // SCC of a number or of a mask, for what reads it next.
        private void SetScc(bool ofMask)
        {
            if (!mixes || rng.Next(20) != 0)
            {
                _words.Add(ofMask ? Sop2(0x0E, Mask(), MaskSource(), MaskSource()) : 0xBF070000u | (NumberSource() << 8) | NumberSource());
            }
        }

        private void Alu()
        {
            Removable.Add(_words.Count);
            switch (rng.Next(34))
            {
                case 0: _words.Add(Mov(Mask(), MaskSource())); break;
                case 1: _words.Add(Sop1(0x07, Mask(), MaskSource())); break;                 // s_not_b32
                case 2 or 3 or 4 or 5:                                                       // s_and/or/xor/andn2/orn2/nand/nor/xnor_b32
                    _words.Add(Sop2(0x0Eu + (2u * (uint)rng.Next(8)), Mask(), MaskSource(), MaskSource()));
                    break;
                case 6:                                                                      // s_cselect_b32
                    SetScc(ofMask: false);
                    _words.Add(Sop2(0x0A, Mask(), MaskSource(), MaskSource()));
                    break;
                case 7 or 8 or 9: _words.AddRange(CompareGt(Mask(), VectorSource(), Vector())); break;
                case 10: _words.Add(0x7D880000u | (Vector() << 9) | VectorSource()); break;   // v_cmp_gt_u32 vcc
                case 11 or 12: _words.AddRange(Vop3(0x101, Vector(), VectorSource(), 256 + Vector(), Mask())); break; // v_cndmask_b32
                case 13: _words.Add(Vop2(0x01, Vector(), VectorSource(), Vector())); break;  // v_cndmask_b32, by VCC
                case 14: _words.Add(Vop2(0x28, Vector(), VectorSource(), Vector())); break;  // v_add_co_ci_u32
                case 15 or 16: _words.Add(Vop2(0x25, Vector(), VectorSource(), Vector())); break; // v_add_nc_u32
                case 17: _words.AddRange(Vop3(0x169, Vector(), 256 + Vector(), VectorSource())); break; // v_mul_lo_u32
                case 18: _words.Add(Mov(Number(), NumberSource())); break;
                case 19: _words.Add(Sop2(0x00, Number(), NumberSource(), NumberSource())); break; // s_add_u32
                case 20:                                                                     // s_addc_u32
                    SetScc(ofMask: mixes && rng.Next(4) == 0);
                    _words.Add(Sop2(0x04, Number(), NumberSource(), NumberSource()));
                    break;
                case 21: _words.Add(0xBF070000u | (NumberSource() << 8) | NumberSource()); break; // s_cmp_lg_u32
                case 22 when mixes: _words.Add(Sop1(0x0F, Number(), MaskSource())); break;   // s_bcnt1_i32_b32
                case 23 when mixes: _words.Add(Sop1(0x13, Number(), MaskSource())); break;   // s_ff1_i32_b32
                case 24 when mixes: _words.AddRange(Vop3(0x365, Vector(), MaskSource(), VectorSource())); break; // v_mbcnt_lo_u32_b32
                case 25: _words.Add(ReadFirstLane(Number(), Vector())); break;
                case 26: _words.AddRange(ReadLane(Number(), Vector(), (uint)rng.Next(20))); break;
                case 27: _words.AddRange([0x7E0002FAu | (Vector() << 17), 0xFF010100u | (1u << 18) | Vector()]); break; // v_mov_b32 row_shr:1 fi
                case 28: _words.AddRange(WriteLane(Park(mask: true), MaskSource(), (uint)rng.Next(4))); break;
                case 29: _words.AddRange(WriteLane(Park(mask: false), NumberSource(), (uint)rng.Next(4))); break;
                case 30: _words.AddRange(ReadLane(Mask(), Park(mask: true), (uint)rng.Next(4))); break;
                case 31: _words.AddRange(ReadLane(Number(), Park(mask: false), (uint)rng.Next(4))); break;
                case 32 when mixes && rng.Next(3) == 0: _words.Add(VMov(Vector(), 256 + 16u + (uint)rng.Next(2))); break;
                default: _words.AddRange(Store(Vector(), 3 + (uint)rng.Next(2))); break;
            }
        }

        private void Body(int depth)
        {
            for (var count = rng.Next(1, 6); count > 0; count--)
            {
                switch (depth < 4 ? rng.Next(12) : 12)
                {
                    case 0 or 1 or 2: If(depth + 1); break;
                    case 3: Skip(depth + 1); break;
                    case 4 when _loops < 3: Loop(depth + 1); break;
                    default: Alu(); break;
                }
            }
        }

        private void If(int depth)
        {
            var saved = 26u + (uint)depth;
            switch (rng.Next(4))
            {
                case 0:
                    _words.AddRange(CompareGt(Vcc, Zero + (uint)rng.Next(33), 0));
                    _words.Add(Mov(saved, Exec));
                    _words.Add(Sop1(0x07, Vcc, Vcc));                                         // exec = ~vcc, a lane that is off too
                    _words.Add(rng.Next(2) == 0 ? Mov(Exec, Vcc) : Sop2(0x0E, Exec, Exec, Vcc));
                    break;
                case 1:
                    _words.Add(Sop1(0x3C, saved, Mask()));                                   // s_and_saveexec_b32 saved, mask
                    break;
                default:
                    _words.AddRange(CompareGt(Vcc, Zero + (uint)rng.Next(33), 0));
                    _words.Add(Sop1(0x3C, saved, Vcc));
                    break;
            }

            var branch = _words.Count;
            _words.Add(0);
            Body(depth);
            if (rng.Next(3) == 0)
            {
                _words[branch] = 0xBF880000u | (uint)(_words.Count - branch - 1);
                _words.Add(Sop2(0x14, Exec, saved, Exec));                                    // the else: s_andn2_b32 exec, saved, exec
                branch = _words.Count;
                _words.Add(0);
                Body(depth);
            }

            _words[branch] = 0xBF880000u | (uint)(_words.Count - branch - 1);                 // s_cbranch_execz
            _words.Add(rng.Next(2) == 0 ? Mov(Exec, saved) : Sop2(0x10, Exec, Exec, saved));
        }

        private void Skip(int depth)
        {
            uint[] branches = [0xBF840000, 0xBF850000, 0xBF860000, 0xBF870000, 0xBF890000];
            SetScc(ofMask: rng.Next(2) == 0);
            var branch = _words.Count;
            _words.Add(0);
            Body(depth);
            _words[branch] = branches[rng.Next(branches.Length)] | (uint)(_words.Count - branch - 1);
        }

        // Lanes leave after one to four rounds, each when it is done.
        private void Loop(int depth)
        {
            _loops++;
            var (saved, rounds) = (32u + (uint)depth, 20u + (uint)depth);
            _words.Add(Mov(saved, Exec));
            _words.Add(Vop2(0x1B, rounds, Zero + 3, 0));                                      // v_and_b32 rounds, 3, v0
            var top = _words.Count;
            Body(depth);
            _words.Add(Vop2(0x25, rounds, Ones, rounds));                                     // v_add_nc_u32 rounds, -1, rounds
            _words.Add(0x7D020080u | (rounds << 9));                                          // v_cmp_lt_i32 vcc, 0, rounds
            _words.Add(Sop2(0x0E, Exec, Exec, Vcc));
            _words.Add(0xBF890000u | (uint)((top - _words.Count - 1) & 0xFFFF));              // s_cbranch_execnz top
            _words.Add(Mov(Exec, saved));
        }

        public uint[] Program()
        {
            _words.AddRange(LaneAndAddress);
            for (var vector = 5u; vector < 8; vector++)
            {
                _words.Add(Vop2(0x25, vector, Zero + (uint)rng.Next(64), 0));
            }

            for (var number = 0u; number < 6; number++)
            {
                _words.AddRange([0xBE8003FFu | (number << 16), (uint)rng.Next()]);
            }

            foreach (var mask in MaskRegisters)
            {
                _words.AddRange(CompareGt(mask, Zero + (uint)rng.Next(33), 0));
            }

            for (var slot = 0u; slot < 8; slot++)
            {
                _words.AddRange(WriteLane(16 + (slot / 4), slot < 4 ? MaskRegisters[slot] : slot - 4, slot % 4));
            }

            for (var ifs = rng.Next(2, 5); ifs > 0; ifs--)
            {
                If(1);
                Alu();
                Alu();
            }

            for (var vector = 5u; vector < 8; vector++)
            {
                _words.AddRange(Store(vector, vector - 5));
            }

            _words.Add(End);
            return [.. _words];
        }
    }

    [Theory]
    [InlineData(false, 160)]
    [InlineData(true, 240)]
    public void LanesThatKeepTheirOwnBitStoreWhatTheBallotsStore(bool mixes, int count)
    {
        var first = 1;
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_LANE_BITS_FUZZ") is { Length: > 0 } range)
        {
            var parts = range.Split(':');
            (first, count) = (int.Parse(parts[0], CultureInfo.InvariantCulture), int.Parse(parts[1], CultureInfo.InvariantCulture));
        }

        var executes = Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1";
        var (kept, wrong, refused) = (0, new List<string>(), new Dictionary<string, int>());
        for (var seed = first; seed < first + count; seed++)
        {
            var asm = new Asm(new Random(seed), mixes);
            var words = asm.Program();
            // One group in five is cut off by the end of its dispatch.
            var threads = seed % 5 == 4 ? 9u + (uint)(seed % 20) : ShaderCompileRequest.UnboundedThreadCount;
            var shader = Compile(words, new Gen5MslCodegenOptions(), threads);
            if (!shader.MasksHoldLaneBits)
            {
                var reason = shader.WaveLanesReason ?? "none";
                refused[reason] = refused.GetValueOrDefault(reason) + 1;
                continue;
            }

            kept++;
            if (executes && Difference(words, threads) is not null)
            {
                wrong.Add($"seed {seed}: {Reduce(words, asm.Removable, threads)}");
            }
        }

        output.WriteLine($"{kept} of {count} programs keep lane bits; refused: {string.Join(", ", refused.OrderByDescending(static pair => pair.Value).Select(static pair => $"{pair.Value} {pair.Key}"))}");
        Assert.True(wrong.Count == 0, $"{wrong.Count} of {kept} differ\n{string.Join('\n', wrong.Take(5))}");
        Assert.True(kept * 3 >= count, $"only {kept} of {count} programs keep lane bits");
    }

    private static string? Difference(uint[] words, uint threads)
    {
        var bits = Execute(Compile(words, new Gen5MslCodegenOptions(), threads));
        var ballots = Execute(Compile(words, Ballots, threads));
        var plain = Execute(Compile(words, Plain, threads));
        if (plain.AsSpan().SequenceEqual(bits) && plain.AsSpan().SequenceEqual(ballots))
        {
            return null;
        }

        var at = Math.Min(plain.AsSpan().CommonPrefixLength(bits), plain.AsSpan().CommonPrefixLength(ballots)) / 4;
        uint Word(byte[] bytes) => BitConverter.ToUInt32(bytes, at * 4);
        return $"area {at / 32} lane {at % 32}: lane bits {Word(bits):X}, ballots {Word(ballots):X}, a guard for every write {Word(plain):X}";
    }

    private static string Reduce(uint[] words, List<int> removable, uint threads)
    {
        var reduced = (uint[])words.Clone();
        for (var index = removable.Count - 1; index >= 0; index--)
        {
            var end = removable[index] + ((words[removable[index]] >> 26) is 0x35 or 0x38 || (words[removable[index]] & 0xFE0001FF) == 0x7E0000FA ? 2 : 1);
            var saved = reduced[removable[index]..end];
            reduced.AsSpan(removable[index]..end).Fill(0xBF800000); // s_nop
            if (Difference(reduced, threads) is null)
            {
                saved.CopyTo(reduced, removable[index]);
            }
        }

        return $"{Difference(reduced, threads)}\n{string.Join(' ', reduced.Select(word => word.ToString("X8", CultureInfo.InvariantCulture)))}";
    }

    private static Gen5MslShader Compile(uint[] words, Gen5MslCodegenOptions? options = null, uint threads = ShaderCompileRequest.UnboundedThreadCount)
    {
        var fixture = new Gen5ComputeFixture("compute-lane-bits", words, 8, (int)Areas * 32 * 4);
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, 32, 32, threadCountX: threads);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader;
    }

    private static byte[] Execute(Gen5MslShader shader)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint,
            Enumerable.Repeat((byte)0xCD, (int)Areas * 32 * 4).ToArray(), new byte[Resources.PushData.ByteSize],
            shader.ArgumentLayout!, 32, out var result, out var runError), runError);
        return result;
    }

    private static string Body(Gen5MslShader shader) => shader.Source[shader.Source.IndexOf("kernel void ", StringComparison.Ordinal)..];

    private static void Same(uint[] words)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1")
        {
            Assert.Null(Difference(words, ShaderCompileRequest.UnboundedThreadCount));
        }
    }

    [Fact]
    public void AnIfOverALaneLocalBodyIsTheLanesOwnAndNeedsNoBallot()
    {
        uint[] words =
        [
            .. LaneAndAddress, VMov(5, 256),
            .. CompareGt(20, Zero + 7, 0), Sop1(0x3C, 21, 20),      // s_and_saveexec_b32 s21, s20
            0xBF880001, VMov(5, Zero + 9),                          // s_cbranch_execz over v5 = 9
            Mov(Exec, 21), .. Store(5, 0), End,
        ];
        var body = Body(Compile(words));
        // The entry mask is the one ballot a program has: nothing reads it here.
        Assert.DoesNotContain("sharpemu_ballot(", body, StringComparison.Ordinal);
        Assert.DoesNotContain("simd_any(", body, StringComparison.Ordinal);
        Assert.Contains("sharpemu_ballot(", Body(Compile(words, Ballots)), StringComparison.Ordinal);
        Same(words);
    }

    [Fact]
    public void AMaskReadAsANumberIsBallotedForThatInstruction()
    {
        uint[] words =
        [
            .. LaneAndAddress, .. CompareGt(20, Zero + 7, 0),
            Sop1(0x0F, 0, 20), VMov(5, 0),                          // s_bcnt1_i32_b32 s0, s20
            .. Vop3(0x101, 6, Zero, Zero + 1, 20),                  // v_cndmask_b32 v6, 0, 1, s20: still the lane's bit
            .. Store(5, 0), .. Store(6, 1), End,
        ];
        var shader = Compile(words);
        Assert.True(shader.MasksHoldLaneBits, shader.WaveLanesReason);
        Assert.Equal(1, Body(shader).Split("sharpemu_ballot(").Length - 1);
        Same(words);
    }

    [Fact]
    public void ABranchOverAReadOfAnotherLaneIsTheWaves()
    {
        uint[] words =
        [
            .. LaneAndAddress, VMov(5, 256), Mov(0, Zero),
            .. CompareGt(20, Zero + 7, 0), Sop1(0x3C, 21, 20),
            0xBF880001, ReadFirstLane(0, 5),                        // s_cbranch_execz over v_readfirstlane_b32 s0, v5
            Mov(Exec, 21), VMov(6, 0), .. Store(6, 0), End,
        ];
        var shader = Compile(words);
        Assert.True(shader.MasksHoldLaneBits, shader.WaveLanesReason);
        Assert.Contains("simd_any(exec)", Body(shader), StringComparison.Ordinal);
        Same(words);
    }

    [Fact]
    public void AScalarWrittenBehindABranchAndReadAfterItKeepsTheBranchTheWaves()
    {
        uint[] words =
        [
            .. LaneAndAddress, Mov(0, Zero + 1),
            .. CompareGt(20, Zero + 7, 0), Sop1(0x3C, 21, 20),
            0xBF880001, Mov(0, Zero + 2),                           // s_cbranch_execz over s0 = 2
            Mov(Exec, 21), VMov(5, 0), .. Store(5, 0), End,
        ];
        Assert.Contains("simd_any(exec)", Body(Compile(words)), StringComparison.Ordinal);
        Same(words);
    }

    [Fact]
    public void AMaskParkedInALaneComesBackAsTheLanesBit()
    {
        uint[] words =
        [
            .. LaneAndAddress, .. CompareGt(20, Zero + 7, 0),
            .. WriteLane(16, 20, 3), Mov(20, Zero), .. ReadLane(22, 16, 3),
            .. Vop3(0x101, 5, Zero, Zero + 1, 22), .. Store(5, 0), End,
        ];
        var body = Body(Compile(words));
        Assert.DoesNotContain("sharpemu_ballot(", body, StringComparison.Ordinal);
        Assert.DoesNotContain("simd_shuffle(", body, StringComparison.Ordinal);
        Same(words);

        // Something else reads the lane: the number is parked there.
        uint[] read = [.. words[..^3], VMov(6, 256 + 16), .. words[^3..^1], .. Store(6, 1), End];
        Assert.Contains("sharpemu_ballot(", Body(Compile(read)), StringComparison.Ordinal);
        Same(read);
    }

    [Fact]
    public void ANumberReadAsAMaskGivesEachLaneItsBit()
    {
        uint[] words =
        [
            .. LaneAndAddress, 0xBE8003FF, 0x00F0A5C3,              // s_mov_b32 s0, 0x00F0A5C3
            .. Vop3(0x101, 5, Zero, Zero + 1, 0), VMov(6, 0), .. Store(5, 0), .. Store(6, 1), End,
        ];
        var shader = Compile(words);
        Assert.True(shader.MasksHoldLaneBits, shader.WaveLanesReason);
        Same(words);
    }

    [Fact]
    public void AMaskWithBitsOfLanesThatDoNotRunKeepsTheBallotsOnlyWhereAGroupCanBeCutOff()
    {
        uint[] words =
        [
            .. LaneAndAddress, VMov(5, 256), Mov(0, Zero + 1), .. CompareGt(20, Zero + 7, 0),
            Sop1(0x07, 20, 20), Mov(21, Exec), Mov(Exec, 20),       // exec = ~s20
            0xBF880001, Mov(0, Zero + 2),
            Mov(Exec, 21), VMov(5, 0), .. Store(5, 0), End,
        ];
        Assert.True(Compile(words).MasksHoldLaneBits);
        Assert.False(Compile(words, threads: 20).MasksHoldLaneBits);
        Same(words);
    }
}
