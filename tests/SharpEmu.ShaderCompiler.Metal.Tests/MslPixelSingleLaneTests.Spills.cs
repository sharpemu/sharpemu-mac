// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// Scalars parked in the lanes of a VGPR, masks nothing reads and masks read as numbers (Gen5SingleLaneAnalysis.Spills.cs), drawn
// against the ballots like the programs of the other half of this class, and random programs made of all of it.
public sealed partial class MslPixelSingleLaneTests
{
    private const uint Parking = 40, Word3 = 67, LshlB32 = 0x1E, AddU32 = 0x00, SubU32 = 0x01, FindFirst = 0x14, BitCount = 0x10, QuadMask = 0x2D;

    private static uint[] Park(uint lane, uint source, uint vector = Parking) => [0xD7610000u | vector, source | ((Zero + lane) << 9)];

    private static uint[] Reload(uint destination, uint lane, uint vector = Parking) =>
        [0xD7600000u | destination, V(vector) | ((Zero + lane) << 9)];

    private static uint[] ReadLane(uint destination, uint vector, uint lane) => [0xD7600000u | destination, V(vector) | (lane << 9)];

    private static uint[] SampleAdjusted => [0xF0800F09, 0x02000804];  // image_sample_a v[8:11], v[4:5], s[0:7], s[64:67]

    // The mask of the quads VCC is set in, where compilers put it: bits 12 to 27 of the sampler's last word.
    private static uint[] QuadsIntoTheSampler => [Sop1(QuadMask, Vcc, Vcc), MovB64(64, 8), Sop1(0x03, 66, 10), Sop2(LshlB32, Word3, Vcc, Zero + 12)];

    private static Dictionary<string, uint[]> QualifyingSpills => new(StringComparer.Ordinal)
    {
        // Lane 40 has no thread, lane 3 has one, and both are the same to a scalar.
        ["live-mask-parked"] =
        [
            MovB64(Live, Exec), Vopc(CmpEqU32, Zero, 6), Andn2B64(Live, Live, Vcc), .. Park(40, Live), .. Park(3, Live + 1),
            WqmB64(Exec, Exec), MovB64(Live, Zero), .. Sample, .. Reload(Data, 40), .. Reload(Data + 1, 3),
            AndB64(Exec, Exec, Data), .. Store, .. ExportAndEnd,
        ],
        ["exec-parked"] =
        [
            .. Park(17, Exec), .. Park(18, Exec + 1), WqmB64(Exec, Exec), Vopc(CmpEqU32, Zero, 6), AndB64(Exec, Exec, Vcc),
            Mov(10, 242), .. Reload(Exec, 17), .. Reload(Exec + 1, 18), .. Store, .. ExportAndEnd,
        ],
        ["condition-parked"] =
        [
            Vopc(CmpEqU32, Zero, 6), .. Park(33, Vcc), .. Park(34, Vcc + 1), Vopc(CmpGtF32, Literal, 4), F(1.2f), .. If(Mov(10, 242)),
            .. Reload(Vcc, 33), .. Reload(Vcc + 1, 34), Vop2(0x01, 8, Zero, 11), .. ExportAndEnd,
        ],
        // The saved EXEC of the inner branch waits in a lane, which is written whether or not the lane that holds it is on.
        ["saved-exec-parked-in-a-branch"] =
        [
            Vopc(CmpEqU32, Zero, 6),
            AndSaveexecB64(Mask, Vcc),
            .. Skip(Execz,
            [
                Vopc(CmpGtF32, Literal, 4), F(1.2f), AndSaveexecB64(Data, Vcc), .. Park(0, Data), .. Park(63, Data + 1),
                .. Skip(Execz, [Mov(8, 242), .. Store]),
                .. Reload(Data, 0), .. Reload(Data + 1, 63), OrB64(Exec, Exec, Data), Mov(10, 242),
            ]),
            OrB64(Exec, Exec, Mask),
            .. ExportAndEnd,
        ],
        ["number-parked"] =
        [
            .. Park(5, Literal)[..1], Literal | ((Zero + 5) << 9), F(0.25f), Vopc(CmpEqU32, Zero, 6),
            .. If([.. Reload(Data, 5), Mov(8, Data), .. Store]), .. ExportAndEnd,
        ],
        // Written whole by every lane that runs, the register is an ordinary one again.
        ["register-used-again"] =
        [
            MovB64(Live, Exec), .. Park(2, Live), .. Sample, .. Reload(Data, 2), MovB64(Exec, Live), Mov(Parking, V(4)),
            Mov(8, V(Parking)), .. ExportAndEnd,
        ],
        // M0 is known, and so is the register it picks.
        ["relative-read-beside-a-parked-scalar"] =
        [
            .. Park(4, Live), 0xBEFC0381, Vop1(0x43, 8, V(4)), .. Reload(Data, 4), .. Reload(Data + 1, 4), Vopc(CmpEqU32, Zero, 6),
            .. If(Store), .. ExportAndEnd,
        ],
        ["quad-mask-in-a-sampler"] =
            [Vopc(CmpGtF32, Literal, 4), F(1.7f), .. QuadsIntoTheSampler, .. SampleAdjusted, .. ExportAndEnd],
        ["unread-numbers"] =
        [
            Vopc(CmpEqU32, Zero, 6), Sop1(BitCount, Data, Vcc), Sop2(AddU32, Data, Data, One), .. Park(9, Data), .. Reload(Data, 9),
            Sop2(LshlB32, Data + 1, Data, One), .. If(Mov(8, 242)), .. ExportAndEnd,
        ],
        // Whatever the count is, it is not there any more when it is asked for.
        ["number-overwritten-before-its-reader"] =
        [
            Vopc(CmpEqU32, Zero, 6), Sop1(BitCount, Data, Vcc), Vopc(CmpGtF32, Literal, 4), F(1.2f), 0xBE960380, Mov(9, Data), .. ExportAndEnd,
        ],
    };

    private static Dictionary<string, (uint[] Words, string Reason)> RefusedSpills => new(StringComparer.Ordinal)
    {
        ["parked-register-read"] = ([.. Park(0, Live), Mov(8, V(Parking)), .. ExportAndEnd], "scalars are parked in"),
        ["parked-register-read-by-a-relative-move"] =
            ([.. Park(4, Live), 0xBEFC0381, Vop1(0x43, 8, V(Parking - 1)), .. ExportAndEnd], "scalars are parked in"),
        // Some lanes keep what was parked in them.
        ["parked-register-partly-replaced"] =
        ([
            .. Park(0, Live), Vopc(CmpEqU32, Zero, 6), .. If(Mov(Parking, V(4))), Mov(8, V(Parking)), .. ExportAndEnd,
        ], "scalars are parked in"),
        ["number-parked-in-a-branch"] =
        ([
            .. Park(1, Zero), Vopc(CmpEqU32, Zero, 6), .. If([.. Park(1, One), Mov(8, 242)]), .. Reload(Data, 1), Mov(9, Data), .. ExportAndEnd,
        ], "parked in a lane depends on the other lanes"),
        ["parked-mask-as-a-number"] =
            ([Vopc(CmpEqU32, Zero, 6), .. Park(1, Vcc), .. Reload(Data, 1), Mov(8, Data), .. ExportAndEnd], "a lane mask as a number"),
        ["number-reloaded-into-exec"] = ([.. Park(1, 12), .. Reload(Exec, 1), .. ExportAndEnd], "EXEC set from a number"),
        ["reload-of-a-lane-nothing-parked-in"] =
            ([.. Park(1, Live), .. Reload(Data, 2), Mov(8, Data), .. ExportAndEnd], "another lane"),
        ["quad-mask-in-a-colour"] =
            ([Vopc(CmpEqU32, Zero, 6), .. QuadsIntoTheSampler, Mov(8, Word3), .. ExportAndEnd], "a lane mask as a number"),
        ["count-in-a-branch"] =
        ([
            Vopc(CmpEqU32, Zero, 6), Sop1(BitCount, Data, Vcc), 0xBF068000u | Data, .. Skip(Scc0, Mov(8, 242)), .. ExportAndEnd,
        ], "may be a mask or a number"),
    };

    // What they draw must not depend on how a SIMD-group is packed, so the numbers of a wave have to cancel out.
    private static Dictionary<string, uint[]> MaskNumbers => new(StringComparer.Ordinal)
    {
        // Lanes with the number of the first one still on: found by a search of EXEC and read from that lane.
        ["waterfall-by-search"] =
        [
            MovB64(Live, Exec), Vop2(0x1B, 12, Zero + 3, 2),
            Sop1(FindFirst, Data + 2, Exec), .. ReadLane(Data, 12, Data + 2), Vopc(CmpEqU32, Data, 12), AndSaveexecB64(Mask, Vcc),
            Vop1(6, 10, Data), .. Store, Andn2B64(Exec, Mask, Exec), Sopp(Execnz, -10), MovB64(Exec, Live), .. ExportAndEnd,
        ],
        // |vcc| + |exec & ~vcc| - |exec|
        ["counts-that-cancel"] =
        [
            Vopc(CmpEqU32, Zero, 6), Andn2B64(Mask, Exec, Vcc), Sop1(BitCount, Data, Vcc), Sop1(BitCount, Data + 1, Mask),
            Sop1(BitCount, Data + 2, Exec), Sop2(AddU32, Data, Data, Data + 1), Sop2(SubU32, Data, Data, Data + 2), Vop1(6, 8, Data),
            Vop2(0x01, 9, Zero, 11), .. If(Store), .. ExportAndEnd,
        ],
        // Every lane finds its own bit in EXEC read as a number, which it would not in a mask of one lane.
        ["own-bit-of-a-number"] =
        [
            Vopc(CmpEqU32, Zero, 6), Vop2(0x01, 9, Zero, 11), AndSaveexecB64(Mask, Vcc), Sop2(AddU32, Data, Exec, Zero), OrB64(Exec, Exec, Mask),
            0xD765000D, 0x000100C1, Mov(14, Data), Vop2(0x16, 14, V(13), 14), Vop2(0x1B, 14, One, 14), Vop1(6, 8, V(14)), .. If(Store),
            .. ExportAndEnd,
        ],
        // Both colours of the checkerboard are in every quad, and a quad is in one SIMD-group: every lane is told of a set one.
        ["select-by-any-lane"] =
        [
            Vopc(CmpEqU32, Zero, 6), AndB64(Mask, Exec, Vcc), Sop2(0x0A, Data, One, Zero), Vop1(6, 8, Data), .. If(Store), .. ExportAndEnd,
        ],
        // The mask split by a number and put together again as a number: |m & n| + |m & ~n| - |m|
        ["mask-split-by-a-number"] =
        [
            Vopc(CmpEqU32, Zero, 6), Sop2(0x0E, Data, Vcc, 12), Sop2(0x14, Data + 1, Vcc, 12), Sop1(0x0F, Data, Data), Sop1(0x0F, Data + 1, Data + 1),
            Sop1(0x0F, Data + 2, Vcc), Sop2(AddU32, Data, Data, Data + 1), Sop2(SubU32, Data, Data, Data + 2), Vop1(6, 8, Data),
            .. If(Store), .. ExportAndEnd,
        ],
        // condition ? exec : 0, | ~exec, as compilers leave a loop: a condition that holds, one that does not, and a lane mask.
        ["branch-on-a-complement"] =
        [
            MovB64(Live, Exec), 0xBF060C0C, Sop2(0x0B, Vcc, Exec, Zero), Sop2(0x17, Vcc, Vcc, Exec), AndB64(Exec, Exec, Vcc),
            .. Skip(Vccz, [.. Sample, .. Store]), MovB64(Exec, Live),
            0xBF060E0C, Sop2(0x0B, Vcc, Exec, Zero), Sop2(0x17, Vcc, Vcc, Exec), AndB64(Exec, Exec, Vcc),
            .. Skip(Vccz, [.. Sample, Mov(9, 242)]), MovB64(Exec, Live),
            Vopc(CmpEqU32, Zero, 6), Sop2(0x17, Vcc, Vcc, Exec), AndB64(Exec, Exec, Vcc),
            .. Skip(Vccz, [.. Sample, Mov(10, 242)]), MovB64(Exec, Live), .. ExportAndEnd,
        ],
        // The search is in a body each lane would else skip on its own.
        ["search-in-a-branch"] =
        [
            Vopc(CmpEqU32, Zero, 6), AndSaveexecB64(Mask, Vcc),
            .. Skip(Execz,
            [
                Sop1(FindFirst, Data, Exec), Sop1(FindFirst, Data + 1, Vcc), Sop2(SubU32, Data, Data, Data + 1), Vop1(6, 8, Data), .. Store,
            ]),
            OrB64(Exec, Exec, Mask), .. ExportAndEnd,
        ],
    };

    public static TheoryData<string> QualifyingSpillPrograms => [.. QualifyingSpills.Keys];

    public static TheoryData<string> RefusedSpillPrograms => [.. RefusedSpills.Keys];

    public static TheoryData<string> MaskNumberPrograms => [.. MaskNumbers.Keys];

    [Theory]
    [MemberData(nameof(QualifyingSpillPrograms))]
    public void AProgramThatParksScalarsOrLeavesMasksUnreadRunsWithoutBallots(string name)
    {
        var words = QualifyingSpills[name];
        var shader = Compile(words);
        Assert.True(shader.RunsSingleLanes, shader.WaveLanesReason);
        Assert.DoesNotContain("simd_ballot", shader.Source, StringComparison.Ordinal);
        Assert.False(Compile(words, PlainProof).RunsSingleLanes);
    }

    [Theory]
    [MemberData(nameof(RefusedSpillPrograms))]
    public void AParkedScalarThatNeedsTheWaveKeepsIt(string name)
    {
        var (words, reason) = RefusedSpills[name];
        var counted = Gen5MslTranslator.BallotPrograms;
        var shader = Compile(words, new Gen5MslCodegenOptions { PixelLaneBits = false });
        Assert.False(shader.RunsSingleLanes, shader.Source);
        Assert.True(Gen5MslTranslator.BallotPrograms > counted);
        Assert.Contains(reason, shader.WaveLanesReason, StringComparison.Ordinal);
        Assert.Equal(Compile(words, QuadBallots).Source, shader.Source);
    }

    [Theory]
    [MemberData(nameof(MaskNumberPrograms))]
    public void AMaskReadAsANumberIsBallotedForItsReader(string name)
    {
        var shader = Compile(MaskNumbers[name], SimdLaneBits);
        Assert.False(shader.RunsSingleLanes);
        Assert.True(shader.MasksHoldLaneBits, shader.WaveLanesReason);
        Assert.Matches(
            name.StartsWith("branch-on", StringComparison.Ordinal) ? @"sharpemu_ballot\(true\) != 0xFFFFFFFFu"
            : name.StartsWith("select", StringComparison.Ordinal) ? @"scc = simd_any\(scc\);"
            : @"\bs(\[?\d+\]?) = sharpemu_ballot\(\(s\1 & 1u\) != 0u\);", shader.Source);
        var plain = Compile(MaskNumbers[name], new Gen5MslCodegenOptions { PixelMaskNumbers = false });
        Assert.False(plain.MasksHoldLaneBits);
        Assert.Equal(Compile(MaskNumbers[name], QuadBallots).Source, plain.Source);
    }

    [Fact]
    public void AMaskWithBitsOfLanesThatDoNotRunIsNoNumber()
    {
        // NOT sets them, and a count would find them.
        uint[] words = [Vopc(CmpEqU32, Zero, 6), NotB64(Mask, Vcc), Sop1(BitCount, Data, Mask), Vop1(6, 8, Data), .. ExportAndEnd];
        Assert.False(Compile(words).MasksHoldLaneBits);
    }

    [Fact]
    public void ParkedScalarsDrawTheSamePicture() => DrawBothForms(QualifyingSpills, static shader => shader.RunsSingleLanes);

    [Fact]
    public void BallotedNumbersDrawTheSamePicture() => DrawBothForms(MaskNumbers, static shader => shader.MasksHoldLaneBits);

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void RandomProgramsDrawTheSamePicture(int part)
    {
        var programs = Enumerable.Range(0, 24).ToDictionary(
            index => $"random {(part * 24) + index}", index => new RandomProgram((part * 24) + index).Words, StringComparer.Ordinal);
        var forms = programs.Values.Select(static words => Compile(words)).ToList();
        var (single, bits) = (forms.Count(static shader => shader.RunsSingleLanes), forms.Count(static shader => shader.MasksHoldLaneBits));
        output.WriteLine($"{single} programs of single lanes, {bits} of lane bits, {forms.Count - single - bits} of ballots: " +
            string.Join("; ", forms.Where(static shader => !shader.RunsSingleLanes && !shader.MasksHoldLaneBits)
                .Select(static shader => shader.WaveLanesReason).Distinct()));
        Assert.True(single >= 3 && bits >= 3, "the programs no longer reach both forms");
        DrawBothForms(programs, static _ => true, isRandom: true);
    }

    // Structured programs as a compiler writes them: what a body writes to a scalar is read in that body only, and a lane that is
    // read was parked on every way there, so that the picture does not depend on which fragments share a SIMD-group.
    private sealed class RandomProgram
    {
        private readonly Random _random;
        // Every other program keeps to what needs no other lane.
        private readonly bool _needsWave;
        private readonly bool _readsQuads;
        private readonly List<uint> _words = [];
        private readonly HashSet<uint> _parkedMasks = [];
        private readonly HashSet<uint> _parkedNumbers = [];

        public RandomProgram(int seed, bool readsQuads = false)
        {
            _random = new Random(seed);
            _readsQuads = readsQuads;
            _needsWave = seed % 2 == 0;
            // The live mask, which every kill takes lanes from, and a mask to start with.
            _words.AddRange([MovB64(Live, Exec), Vopc(CmpEqU32, Zero, 6), MovB64(MaskOf(0), Vcc), 0xBE800380u | (NumberOf(0) << 16)]);
            if (_random.Next(2) == 0)
            {
                _words.Add(WqmB64(Exec, Exec));
            }

            Body(0, _random.Next(6, 12));
            _words.AddRange([AndB64(Exec, Exec, Live), .. Store, .. ExportAndEnd]);
        }

        public uint[] Words => [.. _words];

        private static uint MaskOf(int depth) => 24 + ((uint)depth * 8);

        private static uint SavedOf(int depth) => 26 + ((uint)depth * 8);

        private static uint NumberOf(int depth) => 28 + ((uint)depth * 8);

        private void Compare()
        {
            if (_random.Next(2) == 0)
            {
                _words.Add(Vopc(CmpEqU32, Zero + (uint)_random.Next(2), 6));
            }
            else
            {
                _words.AddRange([Vopc(CmpGtF32, Literal, 4 + (uint)_random.Next(2)), F(_random.NextSingle() * 3)]);
            }
        }

        private void Body(int depth, int statements)
        {
            // A body has masks and lanes of its own.
            HashSet<uint> masks = [.. _parkedMasks], numbers = [.. _parkedNumbers];
            if (depth > 0)
            {
                Compare();
                _words.AddRange([MovB64(MaskOf(depth), Vcc), 0xBE800381u | (NumberOf(depth) << 16)]);
            }

            for (var statement = 0; statement < statements; statement++)
            {
                // Mostly where no lane has a branch of its own open: a body with one is the wave's.
                if (_readsQuads && _random.Next(depth == 0 ? 2 : 12) == 0)
                {
                    _words.AddRange(QuadRead(
                        8 + (uint)_random.Next(3), 8 + (uint)_random.Next(4), (uint)_random.Next(256), QuadModes[_random.Next(3)].Flags));
                }

                Statement(depth);
            }

            _parkedMasks.IntersectWith(masks);
            _parkedNumbers.IntersectWith(numbers);
        }

        private void Statement(int depth)
        {
            var (mask, number) = (MaskOf(depth), NumberOf(depth));
            // Lanes 2n and 2n + 1; the first ones are the outermost body's.
            var lane = (uint)((depth * 16) + (_random.Next(8) * 2));
            switch (_random.Next(depth < 3 ? 14 : 11))
            {
                case 0:
                    Compare();
                    _words.Add(_random.Next(3) switch
                    {
                        0 => AndB64(mask, mask, Vcc),
                        1 => OrB64(mask, mask, Vcc),
                        _ => Andn2B64(mask, Exec, Vcc),
                    });
                    break;
                case 1:
                    _words.AddRange([.. Park(lane, mask), .. Park(lane + 1, mask + 1)]);
                    _parkedNumbers.Remove(lane);
                    _parkedMasks.Add(lane);
                    break;
                case 2 when _parkedMasks.Count != 0:
                    lane = _parkedMasks.Order().ElementAt(_random.Next(_parkedMasks.Count));
                    _words.AddRange([.. Reload(mask, lane), .. Reload(mask + 1, lane + 1)]);
                    break;
                case 3:
                    _words.AddRange([Sop2(AddU32, number, number, One), .. Park(lane, number)]);
                    _parkedMasks.Remove(lane);
                    _parkedNumbers.Add(lane);
                    break;
                case 4 when _parkedNumbers.Count != 0:
                    lane = _parkedNumbers.Order().ElementAt(_random.Next(_parkedNumbers.Count));
                    _words.AddRange([.. Reload(number, lane), Vop1(6, 9, number)]);
                    break;
                case 5:
                    _words.AddRange([MovB64(Vcc, mask), Vop2(0x01, 8 + (uint)_random.Next(3), V(4), 11)]);
                    break;
                case 6:
                    _words.AddRange(_random.Next(3) == 0 && (_needsWave || depth == 0) ? Sample : SampleLz);
                    break;
                case 7 when _needsWave || depth == 0:
                    _words.AddRange([MovB64(Vcc, mask), .. QuadsIntoTheSampler, .. SampleAdjusted]);
                    break;
                case 8 when depth == 0:
                    _words.Add(Andn2B64(Live, Live, mask));
                    break;
                case 9 when _needsWave:
                    // A number of the wave that comes to nothing.
                    _words.AddRange(
                    [
                        AndB64(Vcc, Exec, mask), Sop1(BitCount, 60, Vcc), Sop1(BitCount, 61, Vcc), Sop2(SubU32, 60, 60, 61), Vop1(6, 10, 60),
                    ]);
                    break;
                case 10:
                    _words.Add(Vop2(0x03, 8 + (uint)_random.Next(3), V(4), 9));
                    break;
                case 11 or 12 or 13:
                {
                    Compare();
                    _words.Add(AndSaveexecB64(SavedOf(depth), Vcc));
                    var isParked = _random.Next(2) == 0;
                    if (isParked)
                    {
                        _words.AddRange(Park(62, SavedOf(depth), Parking + 1 + (uint)depth));
                    }

                    var branch = _words.Count;
                    _words.Add(0);
                    Body(depth + 1, _random.Next(1, 5));
                    _words[branch] = Sopp(Execz, _words.Count - branch - 1);
                    if (isParked)
                    {
                        _words.AddRange(Reload(SavedOf(depth), 62, Parking + 1 + (uint)depth));
                    }

                    _words.Add(OrB64(Exec, Exec, SavedOf(depth)));
                    break;
                }
            }
        }
    }
}
