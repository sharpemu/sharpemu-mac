// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using SharpEmu.ShaderCompiler.Vulkan;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

public sealed class DeviceRecordCountTests
{
    private static readonly uint[] UserData = [0x1000, 16u << 16, 0x2000, 0];
    private static readonly DispatchBufferFootprint.Dispatch Dispatch = new(2, 1, 1, 8, 1, 1, 64, 1, new(4, null, null, null));

    private static Gen5ShaderProgram CountProgram(bool dataIndex = false) => Program(
        MoveScalarRegister(0, 8, 2), Sop2(4, "SOrB32", 9, Gen5Operand.Scalar(3), Operand(4u << 16)),
        MoveScalar(8, 10, 1), MoveScalar(12, 11, 0x16204), MoveScalar(16, 3, 0x16204),
        ScalarBufferLoad(20, 8, 2),
        Vop3(28, "VLshlAddU32", 1, Gen5Operand.Scalar(4), Operand(3), Gen5Operand.Vector(0)),
        dataIndex ? Vop1(36, "VMovB32", 1, Gen5Operand.Scalar(2)) : Nop(36),
        BufferAccess(40, "BufferStoreDwordx4", 0, dwords: 4, indexEnabled: true, vectorAddress: 1), EndProgram(48));

    private static ShaderResourcePlan Plan(Gen5ShaderProgram program, bool enabled = true)
    {
        var plan = ShaderResourcePlan.Extract(program, ShaderStage.Compute, Hash, 0, 4,
            deviceRecordCounts: enabled);
        if (plan.DeviceRecordCounts is { } counts) counts.QueueProof = action => { action(); return true; };
        return plan;
    }

    [Fact]
    public void PendingProofUsesTheExactCountThenInvalidatesItsCachedMaterialization()
    {
        var plan = Plan(CountProgram());
        var jobs = new Queue<Action>();
        var counts = plan.DeviceRecordCounts!;
        counts.StepsBeforeQueueing = 0;
        counts.QueueProof = action => { jobs.Enqueue(action); return true; };
        var reads = 0;
        bool Read(ulong address, out uint value) { reads++; value = 7; return true; }
        static bool Resident(ulong address, Span<byte> destination, bool clean)
        {
            for (var index = 0; index < destination.Length; index++)
                destination[index] = index % 4 == 0 ? (byte)7 : (byte)0;
            return true;
        }
        var cache = new ResourceMaterializationCache();
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        var inputs = InputsFor(Read);
        Assert.True(cache.Materialize(plan, inputs, Resident, ref snapshot, ref specialization, out _));
        Assert.Equal(112ul, Assert.Single(snapshot.DeviceAddressRanges).Size);
        Assert.Equal(0, counts.ProofRevision);
        Assert.Single(jobs);
        Assert.True(cache.Materialize(plan, inputs, Resident, ref snapshot, ref specialization, out _));
        Assert.Single(jobs); // Pending cache hits never enqueue the shape twice.
        jobs.Dequeue()();
        Assert.Equal(1, counts.ProofRevision);
        var oldReads = reads;
        Assert.True(cache.Materialize(plan, inputs, Resident, ref snapshot, ref specialization, out _));
        Assert.Equal(256ul, Assert.Single(snapshot.DeviceAddressRanges).Size);
        Assert.Equal(oldReads, reads);
        Assert.Empty(jobs);
        Assert.True(cache.Materialize(plan, InputsFor(Read, mapped: false), Resident, ref snapshot, ref specialization, out _));
        // The materialization with the exact count, from before the proof, serves again: its count is compared, not read.
        Assert.Equal(112ul, Assert.Single(snapshot.DeviceAddressRanges).Size);
        Assert.Equal(oldReads, reads);
        Assert.True(cache.Materialize(plan, inputs, Resident, ref snapshot, ref specialization, out _));
        Assert.Equal(256ul, Assert.Single(snapshot.DeviceAddressRanges).Size);
        Assert.Equal(oldReads, reads);
    }

    [Fact]
    public void EvictionByPendingShapesCannotReuseAnUnmappedMaterialization()
    {
        var plan = Plan(CountProgram());
        static bool Read(ulong address, out uint value) { value = 7; return true; }
        static bool Resident(ulong address, Span<byte> destination, bool clean) => false;
        var cache = new ResourceMaterializationCache();
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(cache.Materialize(plan, InputsFor(Read), Resident, ref snapshot, ref specialization, out _));
        Assert.True(cache.Materialize(plan, InputsFor(Read), Resident, ref snapshot, ref specialization, out _));
        Assert.Equal(256ul, Assert.Single(snapshot.DeviceAddressRanges).Size);
        var revision = plan.DeviceRecordCounts!.ProofRevision;
        var jobs = new Queue<Action>();
        plan.DeviceRecordCounts.StepsBeforeQueueing = 0;
        plan.DeviceRecordCounts.QueueProof = action => { jobs.Enqueue(action); return true; };
        for (uint threads = 9; threads < 9 + DeviceRecordCountPlan.MaxProofs; threads++)
            DeviceAddressRangePlanner.Evaluate(plan, InputsFor(Read, threads: threads));
        Assert.Equal(revision, plan.DeviceRecordCounts.ProofRevision);
        Assert.Equal(DeviceRecordCountPlan.MaxProofs, jobs.Count);
        Assert.True(cache.Materialize(plan, InputsFor(Read, mapped: false), Resident, ref snapshot, ref specialization, out _));
        Assert.Equal(112ul, Assert.Single(snapshot.DeviceAddressRanges).Size);
        Assert.Equal(DeviceRecordCountPlan.MaxProofs + 1, jobs.Count);
    }

    [Fact]
    public void FullProofQueueFallsBackAndRetriesAdmissionLater()
    {
        var plan = Plan(CountProgram());
        static bool Read(ulong address, out uint value) { value = 7; return true; }
        static bool Resident(ulong address, Span<byte> destination, bool clean) => false;
        var cache = new ResourceMaterializationCache();
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        plan.DeviceRecordCounts!.StepsBeforeQueueing = 0;
        plan.DeviceRecordCounts.QueueProof = _ => false;
        Assert.True(cache.Materialize(plan, InputsFor(Read), Resident, ref snapshot, ref specialization, out _));
        Assert.Equal(112ul, Assert.Single(snapshot.DeviceAddressRanges).Size);
        plan.DeviceRecordCounts.QueueProof = action => { action(); return true; };
        Assert.True(cache.Materialize(plan, InputsFor(Read), Resident, ref snapshot, ref specialization, out _));
        Assert.Equal(256ul, Assert.Single(snapshot.DeviceAddressRanges).Size);
    }

    // A title that allocates its buffers linearly moves them with every dispatch: the proof for one base is the proof for all.
    [Fact]
    public void AProofHoldsForEveryBaseAddress()
    {
        var plan = Plan(CountProgram());
        var counts = plan.DeviceRecordCounts!;
        var reads = 0;
        bool Read(ulong address, out uint value) { reads++; value = 7; return true; }
        static bool Resident(ulong address, Span<byte> destination, bool clean) => false;
        var cache = new ResourceMaterializationCache();
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        for (var move = 0u; move < 40; move++)
        {
            uint[] userData = [UserData[0] + (move * 0x100), .. UserData[1..]];
            Assert.True(cache.Materialize(plan, InputsFor(Read, userData: userData), Resident, ref snapshot, ref specialization, out _));
            var range = Assert.Single(snapshot.DeviceAddressRanges);
            Assert.Equal(((ulong)userData[0], 256ul), (range.Base, range.Size));
        }

        Assert.Equal(1, counts.ProofRevision);
        Assert.Equal(0, reads);

        // One that ends past the guest's addresses is no range of this proof, whatever it was for the others.
        uint[] last = [0xFFFFFFC0, UserData[1] | 0xFFFF, .. UserData[2..]];
        Assert.ThrowsAny<Exception>(() => DeviceAddressRangePlanner.Evaluate(plan, InputsFor(LargeCount, userData: last)));
        static bool LargeCount(ulong address, out uint value) { value = 1 << 20; return true; }
    }

    // What the range depends on is part of the shape: the stride, and whatever the index is made from.
    [Fact]
    public void AWordTheRangeDependsOnGetsAProofOfItsOwn()
    {
        var plan = Plan(CountProgram());
        static bool Read(ulong address, out uint value) { value = 7; return true; }
        ulong Size(uint stride)
        {
            uint[] userData = [UserData[0], stride << 16, .. UserData[2..]];
            return Assert.Single(DeviceAddressRangePlanner.Evaluate(plan, InputsFor(Read, userData: userData))).Size;
        }

        var narrow = Size(UserData[1] >> 16);
        var wide = Size((UserData[1] >> 16) * 2);
        Assert.True(wide > narrow, $"narrow={narrow} wide={wide}");
        Assert.Equal(2, plan.DeviceRecordCounts!.ProofRevision);
        Assert.Equal(narrow, Size(UserData[1] >> 16));
        Assert.Equal(2, plan.DeviceRecordCounts.ProofRevision);
    }

    [Fact]
    public void AProofTooLongToWaitForIsLeftToTheWorker()
    {
        var plan = Plan(CountProgram());
        var counts = plan.DeviceRecordCounts!;
        var jobs = new Queue<Action>();
        counts.QueueProof = action => { jobs.Enqueue(action); return true; };
        static bool Read(ulong address, out uint value) { value = 7; return true; }
        ulong Size() => Assert.Single(DeviceAddressRangePlanner.Evaluate(plan, InputsFor(Read))).Size;
        counts.StepsBeforeQueueing = 3;
        Assert.Equal(112ul, Size());
        Assert.Single(jobs);
        Assert.Equal(0, counts.ProofRevision);
        jobs.Dequeue()();
        Assert.Equal(256ul, Size());
        Assert.Empty(jobs);
    }

    // The evaluation leaves out what no address, branch or EXEC depends on. What does stays, through a copy and a loop.
    [Fact]
    public void ACopiedBaseIsFollowedAndAChangedOneIsNot()
    {
        uint[] userData = [0x1000, 4u << 16, 100, 0x16204];
        var copied = Program(Sop1(0, "SMovB64", 8, Gen5Operand.Scalar(0)), Sop1(4, "SMovB64", 10, Gen5Operand.Scalar(2)),
            BufferAccess(8, "BufferStoreDword", 8, indexEnabled: true, vectorAddress: 0), EndProgram(16));
        Assert.True(DispatchBufferFootprint.TryEvaluate(copied, userData, 0, Dispatch, new HashSet<uint> { 8 }, out var spans));
        Assert.Equal(new DispatchBufferFootprint.Span(0x1000, 32), spans[8]);

        var changed = Program(Sop2(0, "SAddU32", 0, Gen5Operand.Scalar(0), Operand(16)),
            BufferAccess(4, "BufferStoreDword", 0, indexEnabled: true, vectorAddress: 0), EndProgram(12));
        Assert.True(DispatchBufferFootprint.TryEvaluate(changed, userData, 0, Dispatch, new HashSet<uint> { 4 }, out spans));
        Assert.Equal(new DispatchBufferFootprint.Span(0x1010, 32), spans[4]);
    }

    private static ResourceRuntimeInputs InputsFor(GuestWordReader reader, uint groups = 2, bool mapped = true, bool proof = true,
        uint threads = 8, uint[]? userData = null) => new()
    {
        UserData = userData ?? UserData, ShaderBase = 0x8000, ReadMemory = reader, ReadCleanMemory = reader,
        IsRangeMapped = (_, _) => mapped,
        ComputeState = new(64, 8, 1, 1, false, 0, 1)
        {
            Dispatch = Dispatch with { GroupsX = groups, ThreadsX = threads }, DeviceCountProof = proof,
        },
    };

    [Fact]
    public void CountStaysInTheShaderAndResidencyUsesTheWholeDispatch()
    {
        var program = CountProgram();
        var ordinary = Plan(program, false);
        Assert.Single(ordinary.TableReads);
        var plan = Plan(program);
        Assert.NotNull(plan.DeviceRecordCounts);
        Assert.Empty(plan.TableReads);
        Assert.True(plan.Memory.Find(40)!.DeviceDescriptor);
        static bool NoRead(ulong address, out uint value) => throw new InvalidOperationException($"Unexpected count read: {address:X}");
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(plan, InputsFor(NoRead), ref snapshot, ref specialization));
        var span = Assert.Single(snapshot.DeviceAddressRanges);
        Assert.Equal(0x1000ul, span.Base);
        Assert.Equal(256ul, span.Size);
        Assert.True(span.Written);

        var resources = ResourceMaterializer.ApplyTo(plan, specialization);
        var layout = BindingLayout.Allocate(resources.Info, BindingLayout.CollectUserDataRegisters(program, 0, 4),
            false, ShaderCompileRequest.RequiresFlattenedTable(plan, resources), false, 0);
        Assert.True(Gen5SpirvTranslator.TryCompileProgram(new ShaderCompileRequest(plan, resources, layout)
        {
            WaveSize = 64, LocalSizeX = 8, ComputeSystemRegisters = Dispatch.Registers,
        }, out var compiled, out var error), error);
        Gen5MipStatisticsTests.ValidateWhenAvailable(compiled.Spirv);
    }

    [Theory]
    [InlineData(true, true, true)]
    [InlineData(false, false, true)]
    [InlineData(false, true, false)]
    public void UnknownIndexUnmappedSpanAndOffSwitchReadTheActualCount(bool dataIndex, bool mapped, bool proof)
    {
        var reads = 0;
        bool Read(ulong address, out uint value)
        {
            Assert.Equal(0x2000ul, address);
            reads++; value = 7; return true;
        }
        var plan = Plan(CountProgram(dataIndex));
        var spans = DeviceAddressRangePlanner.Evaluate(plan, InputsFor(Read, mapped: mapped, proof: proof));
        var span = Assert.Single(spans);
        Assert.Equal(112ul, span.Size);
        Assert.Equal(1, reads);
        Assert.True(plan.Memory.Find(40)!.DeviceDescriptor);
    }

    [Fact]
    public void DispatchChangesCannotReuseThePreviousFootprint()
    {
        static bool NoRead(ulong address, out uint value) => throw new InvalidOperationException();
        var plan = Plan(CountProgram());
        Assert.Equal(256ul, Assert.Single(DeviceAddressRangePlanner.Evaluate(plan, InputsFor(NoRead))).Size);
        Assert.Equal(512ul, Assert.Single(DeviceAddressRangePlanner.Evaluate(plan, InputsFor(NoRead, groups: 4))).Size);
    }

    [Fact]
    public void ReturningToACachedShapeRechecksItsMapping()
    {
        var reads = 0;
        bool Read(ulong address, out uint value) { reads++; value = 7; return true; }
        var plan = Plan(CountProgram());
        Assert.Equal(256ul, Assert.Single(DeviceAddressRangePlanner.Evaluate(plan, InputsFor(Read))).Size);
        Assert.Equal(512ul, Assert.Single(DeviceAddressRangePlanner.Evaluate(plan, InputsFor(Read, groups: 4))).Size);
        Assert.Equal(0, reads);
        Assert.Equal(112ul, Assert.Single(DeviceAddressRangePlanner.Evaluate(plan, InputsFor(Read, mapped: false))).Size);
        Assert.Equal(1, reads);
        Assert.Equal(256ul, Assert.Single(DeviceAddressRangePlanner.Evaluate(plan, InputsFor(Read))).Size);
        Assert.Equal(1, reads);
    }

    [Fact]
    public void UnmodifiedDescriptorAndCountStayEligibleAcrossLoopHeaders()
    {
        var instructions = CountProgram().Instructions.Where(instruction => instruction.Pc < 36).ToList();
        instructions.AddRange([
            MoveScalar(36, 6, 0),
            BufferAccess(40, "BufferStoreDwordx4", 0, dwords: 4, indexEnabled: true, vectorAddress: 1),
            Sop2(48, "SAddI32", 6, Gen5Operand.Scalar(6), Operand(1)),
            Sopc(52, "SCmpLtU32", Gen5Operand.Scalar(6), Operand(2)),
            Branch(56, "SCbranchScc1", -5), EndProgram(60),
        ]);
        var plan = Plan(Program(instructions.ToArray()));
        Assert.NotNull(plan.DeviceRecordCounts);
        Assert.Empty(plan.TableReads);
        Assert.True(plan.Memory.Find(40)!.DeviceDescriptor);
        static bool NoRead(ulong address, out uint value) => throw new InvalidOperationException();
        Assert.Equal(256ul, Assert.Single(DeviceAddressRangePlanner.Evaluate(plan, InputsFor(NoRead))).Size);
    }

    [Theory]
    [InlineData(0u)] // The descriptor base changes each iteration.
    [InlineData(2u)] // The loaded count changes each iteration.
    public void ChangingDescriptorWordsAcrossLoopHeadersRemainIneligible(uint changedRegister)
    {
        var instructions = CountProgram().Instructions.Where(instruction => instruction.Pc < 36).ToList();
        instructions.AddRange([
            MoveScalar(36, 6, 0),
            BufferAccess(40, "BufferStoreDwordx4", 0, dwords: 4, indexEnabled: true, vectorAddress: 1),
            Sop2(48, "SAddI32", changedRegister, Gen5Operand.Scalar(changedRegister), Operand(16)),
            Sop2(52, "SAddI32", 6, Gen5Operand.Scalar(6), Operand(1)),
            Sopc(56, "SCmpLtU32", Gen5Operand.Scalar(6), Operand(2)),
            Branch(60, "SCbranchScc1", -6), EndProgram(64),
        ]);
        var graph = ScalarValueGraph.Build(Program(instructions.ToArray()), 0, 4);
        Assert.Null(DeviceRecordCountPlan.Create(graph, ShaderStage.Compute));
    }

    [Fact]
    public void UnsupportedDescriptorModeSelectsTheOrdinaryPlan()
    {
        var plan = Plan(CountProgram());
        Assert.False(plan.DeviceRecordCounts!.SupportsDescriptors(plan, new()
        {
            UserData = [0x1000, (16u << 16) | 0x80000000, 0x2000, 0],
        }));
        Assert.False(Plan(CountProgram(), false).Memory.Find(40)!.DeviceDescriptor);
    }

    [Fact]
    public void UnknownBranchesIncludeBothStoreAddresses()
    {
        var program = Program(ScalarLoad(0, 0, 8), Sopc(8, "SCmpEqU32", Gen5Operand.Scalar(8), Operand(0)),
            Branch(12, "SCbranchScc1", 2), Vop1(16, "VMovB32", 1, Operand(20)), Branch(20, "SBranch", 1),
            Vop1(24, "VMovB32", 1, Operand(40)),
            BufferAccess(28, "BufferStoreDword", 0, indexEnabled: true, vectorAddress: 1), EndProgram(36));
        Assert.True(DispatchBufferFootprint.TryEvaluate(program, [0x1000, 4u << 16, 100, 0x16204], 0,
            Dispatch with { GroupsX = 1 }, new HashSet<uint> { 28 }, out var spans));
        Assert.Equal(164ul, spans[28].Size);
    }

    [Theory]
    [InlineData("SCbranchScc1", 1u)]
    [InlineData("SCbranchScc0", 0u)]
    public void KnownUntakenBranchesStillIncludeFallthroughStores(string opcode, uint compared)
    {
        var program = Program(Sopc(0, "SCmpEqU32", Operand(compared), Operand(0)),
            Branch(4, opcode, 4), Vop1(8, "VMovB32", 1, Operand(20)),
            BufferAccess(12, "BufferStoreDword", 0, indexEnabled: true, vectorAddress: 1),
            EndProgram(20), EndProgram(24));
        Assert.True(DispatchBufferFootprint.TryEvaluate(program, [0x1000, 4u << 16, 100, 0x16204], 0,
            Dispatch with { GroupsX = 1 }, new HashSet<uint> { 12 }, out var spans));
        Assert.Equal(84ul, spans[12].Size);
    }

    [Fact]
    public void SdwaComparePoisonsItsActualScalarDestination()
    {
        var compare = Vopc(4, "VCmpLtU32", Gen5Operand.Vector(2), 3) with
        {
            Control = new Gen5SdwaControl(6, 0, 6, 6, false, false, 0, 0, 0, false, 8),
            Destinations = [Gen5Operand.Scalar(8)],
        };
        var program = Program(MoveScalar(0, 8, 0), compare, Vop1(8, "VMovB32", 1, Gen5Operand.Scalar(8)),
            BufferAccess(12, "BufferStoreDword", 0, indexEnabled: true, vectorAddress: 1), EndProgram(20));
        Assert.False(DispatchBufferFootprint.TryEvaluate(program, [0x1000, 4u << 16, 100, 0x16204], 0,
            Dispatch with { GroupsX = 1 }, new HashSet<uint> { 12 }, out _));
    }

    [Fact]
    public void PartialExecWritesPreserveInactiveLanesInTheBound()
    {
        var program = Program(Vop1(0, "VMovB32", 1, Operand(100)),
            Sop1(4, "SMovB64", 126, Operand(1)), Vop1(8, "VMovB32", 1, Operand(0)),
            Sop1(12, "SMovB64", 126, Gen5Operand.Source(193)),
            BufferAccess(16, "BufferStoreDword", 0, indexEnabled: true, vectorAddress: 1), EndProgram(24));
        Assert.True(DispatchBufferFootprint.TryEvaluate(program, [0x1000, 4u << 16, 200, 0x16204], 0,
            Dispatch with { GroupsX = 1, ThreadsX = 64 }, new HashSet<uint> { 16 }, out var spans));
        Assert.Equal(404ul, spans[16].Size);
        // With 8 threads the same mask turns on lanes that never started, whose registers nobody knows.
        Assert.False(DispatchBufferFootprint.TryEvaluate(program, [0x1000, 4u << 16, 200, 0x16204], 0,
            Dispatch with { GroupsX = 1 }, new HashSet<uint> { 16 }, out _));
    }

    // A group's last wave starts with the lanes it has threads for, and a program can go another way by that: only a wave whose
    // EXEC is not all ones stores here. Taken for a full one, its store was left out of the footprint and lost.
    [Theory]
    [InlineData(64u, 64u, false)]
    [InlineData(64u, 8u, true)]
    [InlineData(64u, 72u, true)]
    [InlineData(32u, 32u, false)]
    [InlineData(32u, 72u, true)]
    public void WhatOnlyAPartialWaveReachesIsInTheBound(uint waveSize, uint threads, bool stores)
    {
        var program = Program(Sopc(0, "SCmpEqU32", Gen5Operand.Scalar(126), Gen5Operand.Source(193)), Branch(4, "SCbranchScc1", 2),
            BufferAccess(8, "BufferStoreDword", 0, indexEnabled: true, vectorAddress: 0), EndProgram(16));
        Assert.True(DispatchBufferFootprint.TryEvaluate(program, [0x1000, 4u << 16, 200, 0x16204], 0,
            Dispatch with { GroupsX = 1, ThreadsX = threads, WaveSize = waveSize }, new HashSet<uint> { 8 }, out var spans));
        // Up to the last thread's dword.
        Assert.Equal(stores ? threads * 4ul : 0, spans.GetValueOrDefault(8u).Size);
    }

    [Fact]
    public void ReciprocalRoundingAlternativesSurviveIntegerConversion()
    {
        var program = Program(Vop1(0, "VCvtF32U32", 1, Operand(8)),
            Vop1(4, "VRcpIflagF32", 1, Gen5Operand.Vector(1)),
            Vop2(8, "VMulF32", 1, Gen5Operand.Vector(1), Operand(BitConverter.SingleToUInt32Bits(32))),
            Vop1(12, "VCvtU32F32", 1, Gen5Operand.Vector(1)), ReadFirstLane(16, 6, 1),
            Vop1(20, "VMovB32", 1, Gen5Operand.Scalar(6)),
            BufferAccess(24, "BufferStoreDword", 0, indexEnabled: true, vectorAddress: 1), EndProgram(32));
        Assert.True(DispatchBufferFootprint.TryEvaluate(program, [0x1000, 4u << 16, 100, 0x16204], 0,
            Dispatch with { GroupsX = 1 }, new HashSet<uint> { 24 }, out var spans));
        Assert.Equal(20ul, spans[24].Size);
    }

    // ---- integer division through the float reciprocal ----

    private const uint DivisionStore = 0x1000;
    private static readonly DispatchBufferFootprint.Dispatch DivisionDispatch = new(1, 1, 1, 8, 1, 1, 64, 1, new(8, null, null, null));

    // Stores one dword at element (workgroup / s4) * s5 + workgroup % s4 + thread, as a merge sort's pass finds its block,
    // with the division compilers expand for this hardware: the reciprocal estimate scaled just under 2^32, one integer
    // refinement, two unsigned corrections. A quotient one too high makes the remainder wrap. The buffer is s0 (and s1), its
    // record count the dword at s2 (and s3).
    private static Gen5ShaderProgram DivisionProgram()
    {
        var program = new List<Gen5ShaderInstruction>();
        void Add(Func<uint, Gen5ShaderInstruction> make) =>
            program.Add(make(program.Count == 0 ? 0 : program[^1].Pc + (uint)program[^1].Words.Count * 4));
        var s = new Func<uint, Gen5Operand>(Gen5Operand.Scalar);
        var v = new Func<uint, Gen5Operand>(Gen5Operand.Vector);
        Add(pc => MoveScalarRegister(pc, 12, 2));
        Add(pc => Sop2(pc, "SOrB32", 13, s(3), Operand(4u << 16)));
        Add(pc => MoveScalar(pc, 14, 1));
        Add(pc => MoveScalar(pc, 15, 0x16204));
        Add(pc => MoveScalar(pc, 3, 0x16204));
        Add(pc => ScalarBufferLoad(pc, 12, 2));
        Add(pc => Vop1(pc, "VCvtF32U32", 1, s(4)));
        Add(pc => Vop1(pc, "VRcpIflagF32", 1, v(1)));
        Add(pc => Vop2(pc, "VMulF32", 1, v(1), Operand(0x4F7FFFFE)));
        Add(pc => Vop1(pc, "VCvtU32F32", 1, v(1)));
        Add(pc => ReadFirstLane(pc, 7, 1));
        Add(pc => Sop2(pc, "SSubI32", 6, Operand(0), s(4)));
        Add(pc => Sop2(pc, "SMulI32", 6, s(6), s(7)));
        Add(pc => Sop2(pc, "SMulHiU32", 6, s(6), s(7)));
        Add(pc => Sop2(pc, "SAddI32", 6, s(7), s(6)));
        Add(pc => Sop2(pc, "SMulHiU32", 7, s(6), s(8)));
        Add(pc => Sop2(pc, "SMulI32", 6, s(7), s(4)));
        Add(pc => Sop2(pc, "SSubI32", 6, s(8), s(6)));
        Add(pc => Sop2(pc, "SSubI32", 10, s(6), s(4)));
        Add(pc => Sopc(pc, "SCmpGeU32", s(6), s(4)));
        Add(pc => Sop2(pc, "SCselectB32", 9, Operand(1), Operand(0)));
        Add(pc => Sop2(pc, "SCselectB32", 6, s(10), s(6)));
        Add(pc => Sop2(pc, "SSubI32", 11, s(6), s(4)));
        Add(pc => Sopc(pc, "SCmpGeU32", s(6), s(4)));
        Add(pc => Sop2(pc, "SCselectB32", 10, Operand(1), Operand(0)));
        Add(pc => Sop2(pc, "SCselectB32", 6, s(11), s(6)));
        Add(pc => Sop2(pc, "SAddI32", 7, s(7), s(9)));
        Add(pc => Sop2(pc, "SAddI32", 7, s(7), s(10)));
        Add(pc => Sop2(pc, "SMulI32", 7, s(7), s(5)));
        Add(pc => Vop2(pc, "VAddI32", 1, s(6), v(0)));
        Add(pc => Vop2(pc, "VAddI32", 1, s(7), v(1)));
        Add(pc => BufferAccess(pc, "BufferStoreDword", 0, indexEnabled: true, vectorAddress: 1));
        Add(EndProgram);
        return Program([.. program]);
    }

    private static uint DivisionStorePc(Gen5ShaderProgram program) =>
        program.Instructions.Single(instruction => instruction.Opcode == "BufferStoreDword").Pc;

    private static uint[] DivisionInputs(uint divisor, uint scale) => [(uint)DivisionStore, 4u << 16, 0x2000, 0, divisor, scale];

    private static bool Bounded(uint divisor, uint scale, uint groups, bool refined, out ulong size)
    {
        var program = DivisionProgram();
        var pc = DivisionStorePc(program);
        var proved = DispatchBufferFootprint.TryEvaluate(program, DivisionInputs(divisor, scale), 0, DivisionDispatch with { GroupsX = groups },
            new HashSet<uint> { pc }, out var spans, refined);
        size = proved ? spans[pc].Size : 0;
        return proved;
    }

    // The bytes the program stores to when the device's reciprocal is `steps` representable values from the correctly
    // rounded one, as the program above computes them, wrapping included.
    private static ulong Touched(uint divisor, uint scale, uint groups, int steps)
    {
        var reciprocal = BitConverter.UInt32BitsToSingle(
            (uint)(BitConverter.SingleToUInt32Bits((float)(1d / (float)divisor)) + steps));
        var estimate = (uint)(BitConverter.UInt32BitsToSingle(0x4F7FFFFE) * reciprocal);
        var refined = unchecked(estimate + (uint)((ulong)unchecked((0u - divisor) * estimate) * estimate >> 32));
        ulong end = 0;
        for (var group = 0u; group < groups; group++)
        {
            var quotient = (uint)((ulong)refined * group >> 32);
            var rest = unchecked(group - quotient * divisor);
            for (var correction = 0; correction < 2; correction++)
            {
                if (rest < divisor) continue;
                quotient++;
                rest -= divisor;
            }

            for (var thread = 0u; thread < 8; thread++)
                end = Math.Max(end, ((ulong)unchecked(quotient * scale + rest + thread) + 1) * 4);
        }

        return end;
    }

    // One title's merge sort divides the workgroup by its stride; the passes of strides 4, 8 and 16 were refused,
    // so the worker read the element count the GPU was still writing (one wait a frame).
    [Fact]
    public void ADivisionByAPowerOfTwoIsBoundedExactly()
    {
        var refusedBefore = 0;
        for (var shift = 0; shift <= 20; shift++)
        {
            foreach (var groups in new uint[] { 1, 16, 32, 100 })
            {
                Assert.True(Bounded(1u << shift, 64, groups, refined: true, out var size), $"divisor=2^{shift} groups={groups}");
                Assert.Equal(Touched(1u << shift, 64, groups, steps: 0), size);
                refusedBefore += Bounded(1u << shift, 64, groups, refined: false, out _) ? 0 : 1;
            }
        }

        Assert.True(refusedBefore > 0, "the wide reciprocal refuses none of them: the refined one changes nothing");
    }

    // Any other divisor: the emitted reciprocal can be one value to either side of the correctly rounded one, and what is
    // bounded has to hold for all three. A divisor for which one of them leads astray is refused.
    [Fact]
    public void WhatIsBoundedCoversEveryReciprocalTheTranslatorsCanProduce()
    {
        var bounded = 0;
        for (var divisor = 1u; divisor <= 257; divisor++)
        {
            if (!Bounded(divisor, 64, 32, refined: true, out var size)) continue;
            bounded++;
            var steps = uint.IsPow2(divisor) ? 0 : 1;
            for (var step = -steps; step <= steps; step++)
                Assert.True(Touched(divisor, 64, 32, step) <= size, $"divisor={divisor} step={step} size={size}");
        }

        Assert.True(bounded > 9, $"only {bounded} divisors are bounded");
    }

    // The reciprocal with nothing after it to correct it: a byte offset near 2^24, where neighbouring floats are one apart,
    // scaled from the reciprocal of 2^n - 1, whose neighbours are twice as far apart as the product's. A device one value
    // above the correctly rounded reciprocal stores two bytes further, past what the product's own rounding covers.
    [Theory]
    [InlineData(255u)]
    [InlineData(1023u)]
    [InlineData(65535u)]
    public void AnOffsetScaledFromAnInexactReciprocalIsBoundedForItsNeighboursToo(uint divisor)
    {
        var scale = (float)(divisor * 15_900_000d);
        var program = Program(Vop1(0, "VCvtF32U32", 1, Operand(divisor)), Vop1(4, "VRcpIflagF32", 1, Gen5Operand.Vector(1)),
            Vop2(8, "VMulF32", 1, Gen5Operand.Vector(1), Operand(BitConverter.SingleToUInt32Bits(scale))),
            Vop1(12, "VCvtU32F32", 1, Gen5Operand.Vector(1)),
            BufferAccess(16, "BufferStoreDword", 0, offsetEnabled: true, vectorAddress: 1), EndProgram(24));
        Assert.True(DispatchBufferFootprint.TryEvaluate(program, [0x1000, 4u << 16, 100, 0x16204], 0,
            Dispatch with { GroupsX = 1 }, new HashSet<uint> { 16 }, out var spans, refinedReciprocal: true));
        ulong End(int steps) => (uint)(scale * BitConverter.UInt32BitsToSingle(
            (uint)(BitConverter.SingleToUInt32Bits((float)(1d / divisor)) + steps))) + 4ul;
        Assert.True(End(1) >= End(0) + 2, "the neighbour stores no further: this divisor tests nothing");
        for (var step = -1; step <= 1; step++)
            Assert.True(End(step) <= spans[16].Size, $"step={step} stores to {End(step)}, bounded at {spans[16].Size}");
    }

    // Through the plan and its cache: bounded without reading the count, read again as soon as the switch is off, and
    // bounded again when it is back on, with nothing kept from one setting to the other.
    [Fact]
    public void TheSwitchChoosesBetweenTheBoundAndTheCountAtEveryUse()
    {
        var plan = ShaderResourcePlan.Extract(DivisionProgram(), ShaderStage.Compute, Hash, 0, 6, deviceRecordCounts: true);
        var counts = plan.DeviceRecordCounts!;
        counts.QueueProof = action => { action(); return true; };
        var reads = 0;
        bool Read(ulong address, out uint value) { Assert.Equal(0x2000ul, address); reads++; value = 7; return true; }
        static bool Resident(ulong address, Span<byte> destination, bool clean) => false;
        var cache = new ResourceMaterializationCache();
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        var inputs = new ResourceRuntimeInputs
        {
            UserData = DivisionInputs(4, 64), ShaderBase = 0x8000, ReadMemory = Read, ReadCleanMemory = Read, IsRangeMapped = (_, _) => true,
            ComputeState = new(64, 8, 1, 1, false, 0, 1) { Dispatch = DivisionDispatch with { GroupsX = 32 }, DeviceCountProof = true },
        };
        Assert.False(Bounded(4, 64, 32, refined: false, out _));
        ulong Size()
        {
            Assert.True(cache.Materialize(plan, inputs, Resident, ref snapshot, ref specialization, out _));
            return Assert.Single(snapshot.DeviceAddressRanges).Size;
        }

        try
        {
            var whole = Touched(4, 64, 32, steps: 0);
            DeviceRecordCountPlan.t_refinedOverride = true;
            _ = Size();
            reads = 0;
            Assert.Equal(whole, Size());
            Assert.Equal(whole, Size());
            Assert.Equal(0, reads);
            DeviceRecordCountPlan.t_refinedOverride = false;
            Assert.Equal(7ul * 4, Size());
            Assert.True(reads > 0);
            DeviceRecordCountPlan.t_refinedOverride = true;
            reads = 0;
            Assert.Equal(whole, Size());
            Assert.Equal(0, reads);
        }
        finally
        {
            DeviceRecordCountPlan.t_refinedOverride = null;
        }
    }
}
