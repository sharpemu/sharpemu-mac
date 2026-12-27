// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

/// <summary>
/// A program that reads the bindless heap evaluates its heap V#s in its materialization program and takes the fast path.
/// FastMaterializationCheck compares that with the full path for every heap plan the other tests materialize.
/// </summary>
[Collection(nameof(ReadProofModeCollection))]
public sealed class FastHeapMaterializationTests : IDisposable
{
    private const uint Table = 0x10000;
    private const uint OtherTable = 0x10100;
    private const uint Heap = 0x0020_0000;

    private readonly int _fast = LiveSwitches.FastHeapPrograms.Value;
    private readonly int _demand = LiveSwitches.ReadProofOnDemand.Value;
    private readonly TestWordMemory _memory = new() { Base = Table, Words = new uint[0x400] };

    public FastHeapMaterializationTests()
    {
        LiveSwitches.FastHeapPrograms.SetNow(1);
        WriteTable(Table, Heap);
        WriteTable(OtherTable, Heap);
    }

    public void Dispose()
    {
        LiveSwitches.FastHeapPrograms.SetNow(_fast);
        LiveSwitches.ReadProofOnDemand.SetNow(_demand);
    }

    // The heap V# (s16..s19) and a buffer's V# (s32..s35) come from the resource table s0 points at, the sampler from user data.
    private static ShaderResourcePlan HeapPlan()
    {
        var program = Program(
            ScalarLoad(0, 0, 16, 4),
            MoveScalarRegister(8, 24, 4),
            MoveScalarRegister(12, 25, 5),
            MoveScalarRegister(16, 26, 6),
            MoveScalarRegister(20, 27, 7),
            ScalarLoad(24, 0, 32, 4, immediateOffset: 16),
            BufferLoad(32, 32),
            ReadFirstLane(36, 106, 7),
            Sop2(40, "SMulI32", 106, Gen5Operand.Scalar(106), new Gen5Operand(Gen5OperandKind.LiteralConstant, 440)),
            ScalarBufferLoad(48, 16, destination: 0, count: 8, dynamicOffsetRegister: 106),
            Image(56, "ImageSample", 0, 24),
            EndProgram(64));
        var plan = ShaderResourcePlan.Extract(program, ShaderStage.Compute, Hash, 0, 9, bindlessHeap: true, scalarDataOnDevice: true);
        Assert.Single(plan.HeapRecordSources);
        return plan;
    }

    private Span<uint> TableWords(uint table) => _memory.Words.AsSpan((int)(table - Table) / 4);

    private void WriteTable(uint table, uint heap)
    {
        uint[] words = [heap, 440u << 16, 49, 0, 0x0030_0000, 0, 256, 0x2_0000];
        words.CopyTo(TableWords(table));
    }

    private ResourceSnapshot Fast(ShaderResourcePlan plan, uint table = Table, GuestWordsComparer? compare = null)
    {
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        var inputs = new ResourceRuntimeInputs { UserData = new uint[] { table, 0, 0, 0, 0, 0, 0, 0, 0 }, ReadMemory = _memory.Read, CompareGuestWords = compare };
        Assert.True(ResourceMaterializer.MaterializeFast(plan, inputs, ref snapshot, ref specialization, out var failure), $"{failure}");
        return snapshot;
    }

    [Fact]
    public void AHeapProgramTakesTheFastPathAndTheSwitchTurnsItOff()
    {
        var plan = HeapPlan();
        Assert.True(ResourceMaterializer.CanMaterializeFast(plan));
        var heap = Assert.Single(Fast(plan).Heaps);
        Assert.Equal(new BindlessHeapDescriptor(false, Heap, 49, 440), heap with { Demand = 0 });
        Assert.Equal(ResourceMaterializer.HeapViewDemand(plan.Hash, 0), heap.Demand);

        LiveSwitches.FastHeapPrograms.SetNow(0);
        Assert.False(ResourceMaterializer.CanMaterializeFast(plan));
    }

    // The full path is the reference, for a draw that takes the specialization of an earlier one too.
    [Fact]
    public void TheFastHeapsAreTheFullPaths()
    {
        var plan = HeapPlan();
        for (var draw = 0u; draw < 6; draw++)
        {
            var table = draw % 2 == 0 ? Table : OtherTable;
            WriteTable(table, Heap + ((draw / 2) * 0x1000));
            var expected = new ResourceSnapshot();
            var specialization = new ResourceSpecialization();
            Assert.True(ResourceMaterializer.Materialize(plan, Inputs([table, 0, 0, 0, 0, 0, 0, 0, 0], _memory.Read), ref expected, ref specialization));
            var snapshot = Fast(plan, table);
            Assert.Equal(Heap + ((draw / 2) * 0x1000), Assert.Single(snapshot.Heaps).Base);
            Assert.Equal(expected.Heaps, snapshot.Heaps);
            Assert.Equal(expected.Buffers, snapshot.Buffers);
            Assert.Equal(expected.FlattenedResourceTable, snapshot.FlattenedResourceTable);
        }
    }

    // Draws that read the same heaps share the views; a draw that reads others leaves the shared ones as they were.
    [Fact]
    public void DrawsOfOneHeapShareItsViews()
    {
        var plan = HeapPlan();
        var first = Fast(plan);
        Assert.Same(first.Heaps, Fast(plan, OtherTable).Heaps);
        WriteTable(OtherTable, Heap + 0x1000);
        var other = Fast(plan, OtherTable);
        Assert.NotSame(first.Heaps, other.Heaps);
        Assert.Equal((Heap, Heap + 0x1000), ((uint)first.Heaps[0].Base, (uint)other.Heaps[0].Base));
    }

    // The snapshot is current only while its heap V# reads as it did: the base, the stride and the record count.
    [Theory]
    [InlineData(0, 0x1000u)]
    [InlineData(1, 32u << 16)]
    [InlineData(2, 1u)]
    public void AMovedHeapMakesTheSnapshotStaleAndIsRebuilt(int word, uint change)
    {
        var plan = HeapPlan();
        var snapshot = Fast(plan);
        Assert.True(ResourceMaterializer.RevalidateFast(snapshot));

        TableWords(Table)[word] ^= change;
        Assert.False(ResourceMaterializer.RevalidateFast(snapshot));
        Assert.Equal(ResourceMaterializer.FastRevalidation.Rebuilt, ResourceMaterializer.RevalidateOrRebuildFast(snapshot, out var rebuilt));
        Assert.NotEqual(snapshot.Heaps, rebuilt!.Heaps);
        Assert.Equal(Fast(plan).Heaps, rebuilt.Heaps);
        Assert.True(ResourceMaterializer.RevalidateFast(rebuilt));
    }

    // What an evaluation read (the read proof) includes the heap V#.
    [Fact]
    public void AReadProofCoversTheHeap()
    {
        LiveSwitches.ReadProofOnDemand.SetNow(0);
        var mode = ResourceMaterializer.ReadProofs;
        ResourceMaterializer.ReadProofs = ResourceMaterializer.ReadProofMode.On;
        try
        {
            var plan = HeapPlan();
            var snapshot = Fast(plan, compare: Compare);
            Assert.NotNull(ResourceMaterializer.ReadProofOf(snapshot));
            Assert.True(ResourceMaterializer.RevalidateFast(snapshot));
            TableWords(Table)[0] += 0x1000;
            Assert.False(ResourceMaterializer.RevalidateFast(snapshot));
        }
        finally
        {
            ResourceMaterializer.ReadProofs = mode;
        }

        bool Compare(ReadOnlySpan<ulong> addresses, ReadOnlySpan<int> lengths, ReadOnlySpan<byte> bytes)
        {
            var at = 0;
            for (var range = 0; range < addresses.Length; range++)
            {
                var words = MemoryMarshal.AsBytes(TableWords((uint)addresses[range])[..(lengths[range] / sizeof(uint))]);
                if (!words.SequenceEqual(bytes.Slice(at, lengths[range])))
                {
                    return false;
                }

                at += lengths[range];
            }

            return true;
        }
    }

    // A heap V# nothing can read fails the draw on both paths, as before.
    [Fact]
    public void AnUnreadableHeapDescriptorFailsBothPaths()
    {
        var plan = HeapPlan();
        uint[] userData = [0x0800_0000, 0, 0, 0, 0, 0, 0, 0, 0];
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.False(ResourceMaterializer.Materialize(plan, Inputs(userData, _memory.Read), ref snapshot, ref specialization));
        Assert.False(ResourceMaterializer.MaterializeFast(plan, Inputs(userData, _memory.Read), ref snapshot, ref specialization, out _));
    }

    // A data word the GPU may still write is learned before the program reads it, as the general evaluator learns it: at each
    // of the first evaluations, and after some without one at one in 32.
    [Theory]
    [InlineData(0)]
    [InlineData(40)]
    public void PendingDataWord_IsLearnedOnTheFastPath(int evaluationsBefore)
    {
        var hash = 0xFEA5_7000_0000_0000UL + (ulong)evaluationsBefore;
        var plan = HeapAndDataPlan(hash);
        Assert.Single(plan.HeapRecordSources);
        Assert.NotEmpty(plan.DeviceDataSlots);
        Assert.True(ResourceMaterializer.CanMaterializeFast(plan));

        var pending = false;
        var inputs = new ResourceRuntimeInputs
        {
            UserData = new uint[] { Table, 0, 0, 0, 0, 0, 0, 0, 0 },
            ReadMemory = _memory.Read,
            DataWritePending = _ => pending,
        };
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        for (var index = 0; index < evaluationsBefore; index++)
        {
            Assert.True(ResourceMaterializer.MaterializeFast(plan, inputs, ref snapshot, ref specialization, out _));
        }

        Assert.Equal(0, DeviceDataLoads.CountFor(hash));
        pending = true;
        for (var index = 0; index < 32 && DeviceDataLoads.CountFor(hash) == 0; index++)
        {
            Assert.True(ResourceMaterializer.MaterializeFast(plan, inputs, ref snapshot, ref specialization, out _));
            Assert.True(evaluationsBefore != 0 || DeviceDataLoads.CountFor(hash) != 0);
        }

        Assert.NotEqual(0, DeviceDataLoads.CountFor(hash));
    }

    // A kept snapshot whose words moved is rebuilt without another materialization (RevalidateOrRebuildFast): a program whose
    // heap or buffer moves at every draw takes no other path, so the data word is learned there too.
    [Fact]
    public void PendingDataWord_IsLearnedWhereASnapshotIsRebuilt()
    {
        const ulong hash = 0xFEA5_7100_0000_0000UL;
        var plan = HeapAndDataPlan(hash);
        var pending = false;
        var inputs = new ResourceRuntimeInputs
        {
            UserData = new uint[] { Table, 0, 0, 0, 0, 0, 0, 0, 0 },
            ReadMemory = _memory.Read,
            DataWritePending = _ => pending,
        };
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.MaterializeFast(plan, inputs, ref snapshot, ref specialization, out _));
        pending = true;
        for (var draw = 0; draw < 64 && DeviceDataLoads.CountFor(hash) == 0; draw++)
        {
            // The address of the buffer the program stores through.
            TableWords(Table)[4] += 0x100;
            Assert.Equal(ResourceMaterializer.FastRevalidation.Rebuilt, ResourceMaterializer.RevalidateOrRebuildFast(snapshot, out var rebuilt));
            snapshot = rebuilt!;
        }

        Assert.NotEqual(0, DeviceDataLoads.CountFor(hash));
    }

    // HeapPlan with s40 loaded from the table and only stored: a data word.
    private static ShaderResourcePlan HeapAndDataPlan(ulong hash)
    {
        var program = Program(
            ScalarLoad(0, 0, 16, 4),
            MoveScalarRegister(8, 24, 4),
            MoveScalarRegister(12, 25, 5),
            MoveScalarRegister(16, 26, 6),
            MoveScalarRegister(20, 27, 7),
            ScalarLoad(24, 0, 32, 4, immediateOffset: 16),
            ScalarLoad(32, 0, 40, immediateOffset: 64),
            Vop1(40, "VMovB32", 4, Gen5Operand.Scalar(40)),
            BufferStore(44, 32),
            ReadFirstLane(52, 106, 7),
            Sop2(56, "SMulI32", 106, Gen5Operand.Scalar(106), new Gen5Operand(Gen5OperandKind.LiteralConstant, 440)),
            ScalarBufferLoad(64, 16, destination: 0, count: 8, dynamicOffsetRegister: 106),
            Image(72, "ImageSample", 0, 24),
            EndProgram(80));
        return ShaderResourcePlan.Extract(program, ShaderStage.Compute, hash, 0, 9, bindlessHeap: true, scalarDataOnDevice: false);
    }
}
