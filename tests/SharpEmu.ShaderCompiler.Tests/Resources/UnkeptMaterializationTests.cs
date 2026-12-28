// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.ShaderCompiler.Resources;
using SharpEmu.Tests.Shared;
using Xunit;
using Xunit.Abstractions;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

/// <summary>
/// Materializations no cache keeps (ResourceMaterializer.Unkept.cs): their specialization comes from an earlier one of the same
/// descriptor words, read proofs are recorded only where one is asked for, and what a materialization drops is used again.
/// FastMaterializationCheck compares the remembered results with new ones for every plan the other tests materialize.
/// </summary>
[Collection(nameof(ReadProofModeCollection))]
public sealed class UnkeptMaterializationTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly bool _guards = ResourceMaterializer.SpecializationGuards;
    private readonly int _memo = LiveSwitches.SpecializationMemoUnkept.Value;
    private readonly int _demand = LiveSwitches.ReadProofOnDemand.Value;
    private readonly int _scratch = LiveSwitches.MaterializationScratch.Value;
    private readonly int _heapPrograms = LiveSwitches.FastHeapPrograms.Value;
    // These count what the materializations they make do; the check of every materialization would add its own.
    private readonly MaterializationProgramCheck.Suspension _suspension = MaterializationProgramCheck.Suspend();

    public UnkeptMaterializationTests(ITestOutputHelper output)
    {
        _output = output;
        ResourceMaterializer.SpecializationGuards = false;
        Set(memo: 1, demand: 1, scratch: 1);
        _ = ResourceMaterializer.TakeUnkeptReport();
    }

    public void Dispose()
    {
        ResourceMaterializer.SpecializationGuards = _guards;
        Set(_memo, _demand, _scratch);
        LiveSwitches.FastHeapPrograms.SetNow(_heapPrograms);
        _suspension.Dispose();
    }

    private static void Set(int memo, int demand, int scratch)
    {
        LiveSwitches.SpecializationMemoUnkept.SetNow(memo);
        LiveSwitches.ReadProofOnDemand.SetNow(demand);
        LiveSwitches.MaterializationScratch.SetNow(scratch);
    }

    private static long Counter(string report, string name) => long.Parse(Regex.Match(report, $@"[(,]{name}=(\d+)").Groups[1].Value);

    // A sampled image (T# at s[0:7], S# at s[8:11]) and two buffers (V#s at s[12:15] and s[16:19]).
    private static ShaderResourcePlan ImageAndBuffers() =>
        Extract(Program(Image(0, "ImageSample", 0, 8), BufferLoad(8, 12), BufferLoad(16, 16, formatted: true), EndProgram(24)), userDataCount: 20);

    private static uint[] Words(uint firstBuffer = 0x0002_0000)
    {
        var words = new uint[20];
        ResourceTrackerTests.ImageDescriptor().CopyTo(words, 0);
        uint[] sampler = [0, 0, 0, 0];
        sampler.CopyTo(words, 8);
        uint[] buffer = [firstBuffer, 16u << 16, 64, 0x24FAC];
        buffer.CopyTo(words, 12);
        uint[] formatted = [0x0003_0000, 16u << 16, 64, 0x24FAC];
        formatted.CopyTo(words, 16);
        return words;
    }

    private static (ResourceSnapshot Snapshot, ResourceSpecialization Specialization) Unkept(ShaderResourcePlan plan, uint[] words)
    {
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.MaterializeUnkept(plan, Inputs(words), ref snapshot, ref specialization, out var failure), $"{failure}");
        return (snapshot, specialization);
    }

    private static void AssertSameAsNew(ShaderResourcePlan plan, uint[] words, ResourceSnapshot snapshot, ResourceSpecialization specialization)
    {
        var expected = new ResourceSnapshot();
        var expectedSpecialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(plan, Inputs(words), ref expected, ref expectedSpecialization));
        Assert.Equal(expectedSpecialization, specialization);
        Assert.Equal(expected.Buffers, snapshot.Buffers);
        Assert.Equal(expected.Images, snapshot.Images);
        Assert.Equal(expected.Samplers, snapshot.Samplers);
        Assert.Equal(expected.FlattenedResourceTable, snapshot.FlattenedResourceTable);
    }

    // Draws of one program that move only their buffers: built once, kept the second time, taken from then on.
    [Fact]
    public void DrawsThatOnlyMoveTheirBuffersShareOneSpecialization()
    {
        var plan = ImageAndBuffers();
        var first = Unkept(plan, Words()).Specialization;
        var second = Unkept(plan, Words(0x0004_0000)).Specialization;
        Assert.NotSame(first, second);
        for (var draw = 0u; draw < 5; draw++)
        {
            var words = Words(0x0005_0000 + (draw * 0x100));
            var (snapshot, specialization) = Unkept(plan, words);
            Assert.Same(second, specialization);
            Assert.Equal(0x0005_0000 + (draw * 0x100), snapshot.Buffers[0][0]);
            AssertSameAsNew(plan, words, snapshot, specialization);
        }

        var report = ResourceMaterializer.TakeUnkeptReport();
        Assert.Equal((5, 2, 1), (Counter(report, "hits"), Counter(report, "misses"), Counter(report, "remembered")));
    }

    // The lists a specialization is gathered in are the thread's: what a draw was given stays as it is when the next one,
    // of another shape, is gathered in them, and gathering costs less than with new lists.
    [Fact]
    public void ASpecializationIsTheDrawsOwnAndCostsOnlyItself()
    {
        var plan = ImageAndBuffers();
        ResourceSpecialization Build(bool mirrored)
        {
            var words = Words();
            if (mirrored) words[8] |= 7;
            var snapshot = new ResourceSnapshot();
            var specialization = new ResourceSpecialization();
            Assert.True(ResourceMaterializer.Materialize(plan, Inputs(words), ref snapshot, ref specialization));
            return specialization;
        }

        var bytes = new long[2];
        foreach (var scratch in new[] { 0, 1 })
        {
            Set(memo: 0, demand: 1, scratch);
            var plain = Build(false);
            var kept = plain.Clone();
            var mirrored = Build(true);
            Assert.NotEqual(plain, mirrored);
            var again = Build(false);
            Assert.NotSame(plain, again);
            Assert.NotSame(plain.Buffers, again.Buffers);
            Assert.NotSame(plain.Images, again.Images);
            Assert.NotSame(plain.Samplers, again.Samplers);
            again.Images.Clear();
            again.Buffers.Clear();
            Assert.Equal(kept, plain);
            Assert.Equal(kept, Build(false));
            bytes[scratch] = AllocationMeasurement.LeastOnCurrentThread(() => Build(false));
        }

        _output.WriteLine($"new lists {bytes[0]} B, the thread's {bytes[1]} B");
        Assert.True(bytes[1] < bytes[0], $"{bytes[1]} {bytes[0]}");
    }

    // Draws of one program with other images of the same kind: a memo each, one specialization, and one array for equal words. The
    // key words are the snapshot's own unless building changed them.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MemosOfOtherDescriptorsShareWhatIsEqual(bool unkept)
    {
        var plan = ImageAndBuffers();
        ResourceSpecialization Draw(uint image, bool mirrored = false)
        {
            var words = Words();
            words[0] += image;
            // CLAMP_X MIRROR_ONCE_BORDER, which the shader does itself.
            if (mirrored) words[8] |= 7;
            if (unkept)
            {
                Unkept(plan, words);
                return Unkept(plan, words).Specialization;
            }

            var snapshot = new ResourceSnapshot();
            var specialization = new ResourceSpecialization();
            Assert.True(ResourceMaterializer.MaterializeFast(plan, Inputs(words), ref snapshot, ref specialization, out var failure), $"{failure}");
            Assert.Equal(words[0], snapshot.Images[0][0]);
            return specialization;
        }

        var first = Draw(0);
        Assert.Same(first, Draw(0x100));
        var other = Draw(0x200, mirrored: true);
        Assert.NotEqual(first, other);
        Assert.Same(first, Draw(0x300));

        var entries = (Array)plan.SpecializationMemos!.GetType().GetField("Entries")!.GetValue(plan.SpecializationMemos)!;
        var memos = entries.Cast<object?>().Where(static memo => memo is not null).ToArray();
        Assert.Equal(4, memos.Length);
        // The sampler is the same in the first two, and each of the others follows one with another.
        Assert.Equal(3, memos.Select(static memo => ((uint[][])memo!.GetType().GetField("Samplers")!.GetValue(memo)!)[0]).Distinct(ReferenceEqualityComparer.Instance).Count());
        foreach (var memo in memos)
        {
            uint[][] Field(string name) => (uint[][])memo!.GetType().GetField(name)!.GetValue(memo)!;
            Assert.Same(Field("Images")[0], Field("KeyImages")[0]);
            Assert.Same(Field("Samplers")[0], Field("KeySamplers")[0]);
        }
    }

    // Every word the specialization can depend on, changed after the memo exists: not taken for the draw that differs. Buffer
    // words: the stride and swizzle half of word 1 and all of word 3; image: any word, the mip statistics bits of words 5 and 6
    // too (the full path hands out the draw's own words); sampler: any word.
    [Theory]
    [InlineData(3, 0x1000u)]
    [InlineData(4, 0x100u)]
    [InlineData(5, 1u << 25)]
    [InlineData(6, 0x3u)]
    [InlineData(8, 1u << 29)]
    [InlineData(10, 1u << 20)]
    [InlineData(13, 4u << 16)]
    [InlineData(19, 1u << 12)]
    public void AWordTheSpecializationReadsIsNotSharedOver(int word, uint change)
    {
        var plan = ImageAndBuffers();
        Unkept(plan, Words());
        Unkept(plan, Words());
        _ = ResourceMaterializer.TakeUnkeptReport();
        var words = Words();
        words[word] ^= change;
        var (snapshot, specialization) = Unkept(plan, words);
        AssertSameAsNew(plan, words, snapshot, specialization);
        Assert.Equal(0, Counter(ResourceMaterializer.TakeUnkeptReport(), "hits"));
        // The ones before still have theirs.
        Unkept(plan, Words());
        Assert.Equal(1, Counter(ResourceMaterializer.TakeUnkeptReport(), "hits"));
    }

    // An invalid buffer descriptor is cleared in the draw's own words on both paths; the memo's arrays stay as they were.
    [Fact]
    public void AnInvalidBufferIsClearedAndSharedArraysStay()
    {
        var plan = ImageAndBuffers();
        uint[] Invalid(uint first)
        {
            var words = Words(first);
            words[15] |= 1u << 30;
            return words;
        }

        Unkept(plan, Invalid(0x0002_0000));
        Unkept(plan, Invalid(0x0004_0000));
        var (snapshot, specialization) = Unkept(plan, Invalid(0x0006_0000));
        Assert.All(snapshot.Buffers[0], value => Assert.Equal(0u, value));
        Assert.Equal(0x0003_0000u, snapshot.Buffers[1][0]);
        Assert.Equal(1, Counter(ResourceMaterializer.TakeUnkeptReport(), "hits"));
        Assert.NotNull(specialization);
    }

    // A program that reads the bindless heap: its heaps are the draw's, not the memo's. Off the fast path, which such a
    // program takes unless the switch is off (FastHeapMaterializationTests).
    [Fact]
    public void AHeapProgramKeepsItsOwnHeap()
    {
        LiveSwitches.FastHeapPrograms.SetNow(0);
        var plan = Extract(ResourceTrackerTests.LaneIndexedImageProgram(), stage: ShaderStage.Compute, bindlessHeap: true);
        Assert.False(ResourceMaterializer.CanMaterializeFast(plan));
        for (var draw = 0u; draw < 4; draw++)
        {
            var userData = new uint[64];
            userData[0] = 0x0001_0000 + (draw * 0x1000);
            userData[1] = 32u << 16;
            userData[2] = 4096;
            var (snapshot, specialization) = Unkept(plan, userData);
            Assert.Equal(0x0001_0000ul + (draw * 0x1000), Assert.Single(snapshot.Heaps).Base);
            Assert.Null(snapshot.Origin);
            Assert.Single(specialization.Images);
        }

        Assert.Equal(2, Counter(ResourceMaterializer.TakeUnkeptReport(), "hits"));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    public void OffBuildsEveryOneAndVerifyComparesTheTwo(int mode)
    {
        Set(memo: mode, demand: 1, scratch: 1);
        var plan = ImageAndBuffers();
        var last = Unkept(plan, Words()).Specialization;
        for (var draw = 0; draw < 3; draw++)
        {
            var next = Unkept(plan, Words()).Specialization;
            Assert.NotSame(last, next);
            Assert.Equal(last, next);
            last = next;
        }

        var report = ResourceMaterializer.TakeUnkeptReport();
        Assert.Equal(mode == 0 ? (0, 0, 0) : (2, 2, 0), (Counter(report, "hits"), Counter(report, "verified"), Counter(report, "verify_failed")));
    }

    // A plan whose words never repeat remembers nothing.
    [Fact]
    public void WordsThatNeverRepeatAreNotRemembered()
    {
        var plan = ImageAndBuffers();
        for (var draw = 0u; draw < 40; draw++)
        {
            var words = Words();
            words[0] += draw * 0x100;
            Unkept(plan, words);
        }

        Assert.Equal(0, Counter(ResourceMaterializer.TakeUnkeptReport(), "remembered"));
    }

    // A program that names its buffer through a pointer, so the fast path reads guest words (as ReadProofTests).
    private static (ShaderResourcePlan Plan, ResourceRuntimeInputs Inputs) Pointer()
    {
        var plan = Extract(Program(ScalarLoad(0, 0, 4, 4), BufferLoad(8, 4), EndProgram(16)), userDataCount: 4);
        var memory = new TestWordMemory { Base = 0x1000, Words = [0x8000, 0x10 << 16, 64, 0x24FAC, 0, 0, 0, 0] };
        return (plan, new ResourceRuntimeInputs { ReadMemory = memory.Read, CompareGuestWords = (_, _, _) => true, UserData = new uint[] { 0x1000, 0, 0, 0 } });
    }

    private static ResourceSnapshot Fast(ShaderResourcePlan plan, ResourceRuntimeInputs inputs)
    {
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.MaterializeFast(plan, inputs, ref snapshot, ref specialization, out _));
        return snapshot;
    }

    // No proof until a snapshot of the plan is asked whether it is current; that revalidation answers the same, records one
    // for its snapshot, and has the plan's next materializations record theirs.
    [Fact]
    public void AProofIsRecordedOnceTheirPlansSnapshotsAreAskedFor()
    {
        var (plan, inputs) = Pointer();
        var snapshot = Fast(plan, inputs);
        Assert.Null(ResourceMaterializer.ReadProofOf(snapshot));
        Assert.True(ResourceMaterializer.RevalidateFast(snapshot));
        Assert.NotNull(ResourceMaterializer.ReadProofOf(snapshot));

        var recorded = 0;
        for (var draw = 0; draw < 40; draw++)
        {
            recorded += ResourceMaterializer.ReadProofOf(Fast(plan, inputs)) is null ? 0 : 1;
        }

        Assert.Equal(16, recorded);
        LiveSwitches.ReadProofOnDemand.SetNow(0);
        Assert.NotNull(ResourceMaterializer.ReadProofOf(Fast(plan, inputs)));
    }

    // What one materialization drops: the object that gathered the arrays, its three lists and the list of the sources. The
    // snapshots it handed out are not touched by the next one.
    [Fact]
    public void WhatAMaterializationDropsIsUsedAgain()
    {
        var plan = ImageAndBuffers();
        long Allocated(int scratch, int memo)
        {
            Set(memo, demand: 1, scratch);
            var words = Words();
            var inputs = Inputs(words);
            var snapshot = new ResourceSnapshot();
            var specialization = new ResourceSpecialization();
            void Draw() => Assert.True(ResourceMaterializer.MaterializeUnkept(plan, inputs, ref snapshot, ref specialization, out _));
            return AllocationMeasurement.SteadyState(() => { for (var i = 0; i < 40; i++) Draw(); }, Draw);
        }

        var before = Allocated(scratch: 0, memo: 0);
        var reused = Allocated(scratch: 1, memo: 0);
        var remembered = Allocated(scratch: 1, memo: 1);
        _output.WriteLine($"bytes a materialization: before={before} scratch={reused} scratch+memo={remembered}");
        Assert.True(before - reused >= 200, $"{before} -> {reused}");
        Assert.True(reused - remembered >= 200, $"{reused} -> {remembered}");

        Set(memo: 1, demand: 1, scratch: 1);
        var first = Unkept(plan, Words(0x0002_0000)).Snapshot;
        Unkept(plan, Words(0x0007_0000));
        Assert.Equal(0x0002_0000u, first.Buffers[0][0]);
        Assert.Equal(2, first.Buffers.Length);
        Assert.Equal(ResourceTrackerTests.ImageDescriptor(), first.Images[0]);
    }
}
