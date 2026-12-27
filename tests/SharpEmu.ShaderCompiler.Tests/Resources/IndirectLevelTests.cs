// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

[Collection(nameof(ReadProofModeCollection))]
public sealed class IndirectLevelTests
{
    private sealed class Reader : MaterializationProgram.ILevelReader
    {
        internal uint Pointer = 0x4000;
        internal int Guards, Prepared, Reads;
        internal bool Decline;
        public bool CanSkipFullGuard { get; set; }
        private uint At(ulong a) => a switch { 0x1000 => Pointer, 0x2000 => 0x5000, 0x1008 or 0x2008 => 256, _ => 0 };

        public bool TryLevel(MaterializationProgram.WordRun[] runs, ulong[] addresses, int[] targets, int[] offsets,
            ulong[] values, bool[] valid)
        {
            if (Decline) return false;
            foreach (var run in runs)
                for (var i = run.Start; i < run.End; i++)
                    (values[targets[i]], valid[targets[i]]) = (At(addresses[run.Start] + (uint)offsets[i]), true);
            return true;
        }

        public bool TryGuard(ulong address, Span<uint> words)
        {
            Guards++;
            return Resident(address, MemoryMarshal.AsBytes(words), true);
        }

        private void Prepare(ReadOnlySpan<ulong> addresses) => Prepared++;
        private bool Word(ulong a, out uint word) { Reads++; word = At(a); return true; }
        private bool Resident(ulong a, Span<byte> bytes, bool clean)
        {
            Reads++;
            var words = MemoryMarshal.Cast<byte, uint>(bytes);
            for (var i = 0; i < words.Length; i++) words[i] = At(a + (uint)i * 4);
            return true;
        }

        internal ResourceSnapshot Read(ShaderResourcePlan plan, uint[] user, GuestWordsComparer? compare = null)
        {
            var inputs = new ResourceRuntimeInputs { UserData = user, ReadMemory = Word, ReadCleanMemory = Word,
                ReadResidentMemory = Resident, PrepareWordReads = Prepare, CompareGuestWords = compare };
            var previous = MaterializationProgram.IndirectRebind;
            MaterializationProgram.IndirectRebind = true;
            try
            {
                var snapshot = new ResourceSnapshot();
                var specialization = new ResourceSpecialization();
                Assert.True(ResourceMaterializer.MaterializeFast(plan, inputs, ref snapshot, ref specialization, out _));
                return snapshot;
            }
            finally { MaterializationProgram.IndirectRebind = previous; }
        }
    }

    [Fact]
    public void LevelUsesLivePointersAndFallsBackWhenDeclined()
    {
        var plan = Extract(Program(ScalarLoad(0, 0, 8, 4), ScalarLoad(8, 2, 12, 4), BufferLoad(16, 8),
            BufferLoad(24, 12), EndProgram(32)), userDataCount: 4);
        var reader = new Reader();
        uint Read() => reader.Read(plan, [0x1000, 0, 0x2000, 0]).Buffers[0][0];
        Assert.Equal(0x4000u, Read());
        reader.Pointer = 0x7000;
        Assert.Equal(reader.Pointer, Read());
        Assert.Equal((0, 0), (reader.Reads, reader.Prepared));
        reader.Decline = true;
        Assert.Equal(reader.Pointer, Read());
        var calls = reader.Reads;
        Assert.True(calls > 0);
        reader.Pointer = 0x80007000;
        Assert.Equal(reader.Pointer, Read());
        Assert.True(reader.Prepared > 0);
        Assert.Equal(2 * calls, reader.Reads);
    }

    // Four words at a time and the rest one by one, into registers that follow each other; the ones around them stay.
    [Theory]
    [InlineData(4)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(17)]
    public void ARunIsStoredIntoItsRegistersAlone(int words)
    {
        var bytes = MemoryMarshal.AsBytes(Enumerable.Range(0, words).Select(word => 0xF0000001u + (uint)word).ToArray().AsSpan()).ToArray();
        int[] offsets = [.. Enumerable.Range(0, words).Select(word => word * 4)];
        foreach (var linear in new[] { true, false })
        {
            int[] targets = [.. Enumerable.Range(0, words).Select(word => linear ? 3 + word : 3 + words - 1 - word)];
            var values = Enumerable.Repeat(ulong.MaxValue, words + 6).ToArray();
            var valid = new bool[words + 6];
            MaterializationProgram.StoreRun(new(0, words, words * 4, linear ? 3 : -1), bytes, targets, offsets, values, valid);
            for (var register = 0; register < values.Length; register++)
            {
                var word = Array.IndexOf(targets, register);
                Assert.Equal(word >= 0 ? 0xF0000001ul + (ulong)word : ulong.MaxValue, values[register]);
                Assert.Equal(word >= 0, valid[register]);
            }
        }
    }

    // A host that compares recorded words (ResourceMaterializer.ReadProofs) records every evaluation. The words a level
    // reader read are in the proof as they are without one, so a revalidation still sees any of them change.
    [Fact]
    public void ALevelReadInOneGroupIsRecordedLikeItsWords()
    {
        var onDemand = SharpEmu.HLE.Diagnostics.LiveSwitches.ReadProofOnDemand.Value;
        SharpEmu.HLE.Diagnostics.LiveSwitches.ReadProofOnDemand.SetNow(0);
        try
        {
            CheckLevelReadProofs();
        }
        finally
        {
            SharpEmu.HLE.Diagnostics.LiveSwitches.ReadProofOnDemand.SetNow(onDemand);
        }
    }

    private static void CheckLevelReadProofs()
    {
        var plan = Extract(Program(ScalarLoad(0, 0, 8, 4), ScalarLoad(8, 2, 12, 4), BufferLoad(16, 8),
            BufferLoad(24, 12), EndProgram(32)), userDataCount: 4);
        MaterializationProgram.ReadProof Record(Reader reader)
        {
            var proof = ResourceMaterializer.ReadProofOf(reader.Read(plan, [0x1000, 0, 0x2000, 0],
                (addresses, lengths, recorded) => true));
            Assert.NotNull(proof);
            return proof;
        }

        var grouped = new Reader();
        var words = new Reader { Decline = true };
        var fromGroup = Record(grouped);
        var fromWords = Record(words);
        Assert.Equal(0, grouped.Reads);
        Assert.True(words.Reads > 0);
        Assert.Equal([0x1000ul, 0x2000ul], fromGroup.Addresses);
        Assert.Equal(fromWords.Addresses, fromGroup.Addresses);
        Assert.Equal(fromWords.Lengths, fromGroup.Lengths);
        Assert.Equal(fromWords.Bytes, fromGroup.Bytes);
        Assert.Equal(fromWords.Unreadable, fromGroup.Unreadable);
    }

    [Fact]
    public void FixedRunChecksBothEndsOfTheGuestAddressRange()
    {
        var run = new MaterializationProgram.WordRun(0, 4, 16, 0, -4);
        Assert.False(run.TryFixedAddress(3, out _));
        Assert.True(run.TryFixedAddress(7, out var start));
        Assert.Equal(0ul, start);
        Assert.True(run.TryFixedAddress(0xFFFF_FFFF_FFF4, out _));
        Assert.False(run.TryFixedAddress(0xFFFF_FFFF_FFF8, out _));
    }

    [Fact]
    public void ImageKeyShortcutStillChecksTheStatisticsMaskAndDescriptorLength()
    {
        uint[] key = [1, 2, 3, 4, 5, 6, 7, 8];
        uint[] current = [.. key];
        Assert.True(ResourceMaterializer.MatchImageWords(key, current, 1u, out var changed));
        Assert.False(changed);
        current[5] ^= 1;
        Assert.True(ResourceMaterializer.MatchImageWords(key, current, 1u, out changed));
        Assert.True(changed);
        Assert.False(ResourceMaterializer.MatchImageWords(key, current, 0, out _));
        current[7]++;
        Assert.False(ResourceMaterializer.MatchImageWords(key, current, 1u, out _));
        Assert.False(ResourceMaterializer.MatchImageWords(key, current.AsSpan(0, 7), 1u, out _));
    }

    [Fact]
    public void OnlyCompleteMasksCanSkipSideEffectFreeWriteGuards()
    {
        var plan = ResourceBranchTests.ExtractWithWrites(Program(ScalarLoad(0, 0, 16, 4),
            ScalarBufferLoad(8, 4, 24), Sopc(16, "SCmpEqU32", Gen5Operand.Scalar(24), Operand(0)),
            Branch(20, "SCbranchScc1", 2), BufferLoad(24, 8), BufferStore(32, 16), EndProgram(40)), true, 12);
        Assert.Single(plan.ResourceBranchWrites);
        var reader = new Reader { Pointer = 0x3000 };
        void Check(uint target, int reads)
        {
            var snapshot = reader.Read(plan, [0x1000, 0, 0, 0, target, 0, 256, 0, 0x9000, 0, 256, 0]);
            Assert.Contains(snapshot.Buffers, b => b[0] == 0x9000);
            Assert.Equal(reads, reader.Guards);
        }
        Check(0x2000, 1);
        reader.CanSkipFullGuard = true;
        Check(0x2000, 1);
        Check(0x3000, 2);
    }
}
