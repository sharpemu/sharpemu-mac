// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

/// <summary>
/// Buffers whose record count or address the dispatch before stored (DeviceBindingPlan): planned like any other until a host
/// is about to wait for one of the words, then left to the shader.
/// </summary>
public sealed class DeviceBindingPlanTests
{
    private const uint Header = 0x1000;
    private const uint Target = 0x2_0000;
    private const uint CountOffset = 0x7C;
    private const uint AddressOffset = 0x58;
    private const uint DataOffset = 0x60;
    private const uint StorePc = 60, LoadPc = 100, LaneStorePc = 140, ExtraPc = 160;

    // The registry of learned words is process-wide: a hash of its own for every test.
    private static ulong _hash = 0xB1ED_1265_0000_0000;

    private static ulong NewHash() => Interlocked.Increment(ref _hash);

    // s[0:1] a header, s[2:3] the target. Stores through a V# with the header's count, loads through one at the header's address
    // and stores through a V# its lanes put together, which no host can evaluate.
    private static Gen5ShaderProgram BuilderProgram(bool laneStore = true, uint word1 = 4u << 16, uint word3 = 0x16204, bool typed = false, bool data = false) => Program(
    [
        ScalarLoad(0, 0, 20, immediateOffset: (int)CountOffset),
        ScalarLoad(8, 0, 12, 2, immediateOffset: (int)AddressOffset),
        MoveScalarRegister(16, 8, 2), Sop2(20, "SOrB32", 9, Gen5Operand.Scalar(3), Operand(word1)),
        Sop2(28, "SAddU32", 10, Gen5Operand.Scalar(20), Operand(1)), MoveScalar(36, 11, word3),
        Sop2(44, "SOrB32", 13, Gen5Operand.Scalar(13), Operand(4u << 16)), MoveScalar(52, 14, 64), MoveScalarRegister(56, 15, 11),
        BufferAccess(StorePc, "BufferStoreDword", 8, indexEnabled: true),
        BufferAccess(LoadPc, "BufferLoadDword", 12, vectorData: 2, indexEnabled: true),
        Vop2(108, "VLshrrevB32", 5, Operand(31), Gen5Operand.Vector(0)), Vop2(112, "VAddU32", 5, Gen5Operand.Scalar(2), Gen5Operand.Vector(5)),
        ReadFirstLane(116, 16, 5), MoveVector(120, 6, 4u << 16), ReadFirstLane(128, 17, 6),
        MoveScalar(132, 18, 1), MoveScalarRegister(136, 19, 11),
        laneStore ? BufferAccess(LaneStorePc, "BufferStoreDword", 16, indexEnabled: true) : Nop(LaneStorePc),
        // A typed access through the counted V#: its binding needs the words in any case.
        typed ? BufferLoad(ExtraPc, 8, formatted: true) : Nop(ExtraPc),
        // A word of the header that is stored and nothing else.
        .. data ? new[]
        {
            ScalarLoad(168, 0, 40, immediateOffset: (int)DataOffset), Vop1(176, "VMovB32", 7, Gen5Operand.Scalar(40)),
            BufferAccess(180, "BufferStoreDword", 8, vectorData: 7, indexEnabled: true),
        } : [],
        EndProgram(188),
    ]);

    private static ShaderResourcePlan Plan(Gen5ShaderProgram program, ulong hash) =>
        ShaderResourcePlan.Extract(program, ShaderStage.Compute, hash, 0, 4, scalarDataOnDevice: false);

    private static TestWordMemory HeaderMemory(uint count = 7, uint address = 0x3_0000)
    {
        var memory = new TestWordMemory { Base = Header, Words = new uint[64] };
        memory.At(Header + CountOffset) = count;
        memory.At(Header + AddressOffset) = address;
        return memory;
    }

    private static ResourceRuntimeInputs InputsFor(GuestWordReader reader, uint target = Target) => Inputs([Header, 0, target, 0], reader, reader);

    private static bool NoRead(ulong address, out uint value) => throw new InvalidOperationException($"The host read 0x{address:X}.");

    [Fact]
    public void AWaitForOneWordLearnsAllOfThemAndTheNextPlanReadsNone()
    {
        var (program, hash) = (BuilderProgram(), NewHash());
        var plan = Plan(program, hash);
        Assert.True(plan.UnplannedDeviceDescriptorWrites);
        Assert.Null(plan.DeviceBindings);
        Assert.Equal(3, plan.TableReads.Count);
        var words = plan.DeviceBindingCandidates!.Words;
        Assert.Equal([AddressOffset, AddressOffset + 4, CountOffset], words.Select(static word => word.Offset).Order());
        Assert.False(plan.Memory.Find(StorePc)!.DeviceDescriptor);

        var memory = HeaderMemory();
        var asked = new List<ulong>();
        Assert.False(DeviceBindingPlan.LearnPending(plan, InputsFor(memory.Read), address => { asked.Add(address); return false; }));
        Assert.Equal([Header + AddressOffset, Header + AddressOffset + 4, Header + CountOffset], asked.Order());
        Assert.Null(DeviceDataLoads.For(hash));
        Assert.True(DeviceBindingPlan.LearnPending(plan, InputsFor(memory.Read), static address => address == Header + CountOffset));
        Assert.False(DeviceBindingPlan.LearnPending(plan, InputsFor(memory.Read), static _ => throw new InvalidOperationException("Asked again.")));

        var learned = Plan(program, hash);
        Assert.Equal(2, learned.DeviceBindings!.Count);
        Assert.Null(learned.DeviceBindingCandidates);
        Assert.Empty(learned.TableReads);
        Assert.All([StorePc, LoadPc, LaneStorePc], pc => Assert.True(learned.Memory.Find(pc)!.DeviceDescriptor));
        Assert.All([0u, 8u], pc => Assert.False(learned.Memory.Find(pc)!.PlanningOnly));

        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(learned, InputsFor(NoRead), ref snapshot, ref specialization));
        // Where the counted buffer begins is known, how far it goes is not; of the loaded address nothing is.
        Assert.Contains(snapshot.DeviceAddressRanges, static range => range is { Planned: false, Written: true, Base: Target, Size: DeviceBindingPlan.BaseReachBytes });
        Assert.Contains(snapshot.DeviceAddressRanges, static range => range is { Planned: false, Written: false, Base: 0 });
    }

    [Fact]
    public void ThePlansBeforeAndAfterTranslate()
    {
        var (program, hash) = (BuilderProgram(), NewHash());
        for (var pass = 0; pass < 2; pass++)
        {
            var plan = Plan(program, hash);
            var resources = ResourceMaterializer.ApplyTo(plan, ResourceSpecialization.Default(plan.Info, plan.StableImageBindings));
            var layout = BindingLayout.Allocate(resources.Info, BindingLayout.CollectUserDataRegisters(program, 0, 4), false,
                ShaderCompileRequest.RequiresFlattenedTable(plan, resources), false, 0);
            Assert.Equal(pass == 0, resources.Info.Buffers.Count != 0);
            Assert.True(Gen5MslTranslator.TryCompileProgram(new ShaderCompileRequest(plan, resources, layout) { LocalSizeX = 64 }, out _, out var error), error);
            DeviceBindingPlan.LearnPending(plan, InputsFor(HeaderMemory().Read), static _ => true);
        }
    }

    // Without a store nobody can evaluate the program has a reach, and giving it up would cost more than the wait.
    [Fact]
    public void AProgramWithAReachKeepsItsWordsWithTheHost()
    {
        var plan = Plan(BuilderProgram(laneStore: false), NewHash());
        Assert.False(plan.UnplannedDeviceDescriptorWrites);
        Assert.Null(plan.DeviceBindingCandidates);
        Assert.False(DeviceBindingPlan.LearnPending(plan, InputsFor(HeaderMemory().Read), static _ => true));
    }

    // Learning a word the host reads anyway would save no wait.
    [Fact]
    public void AWordATypedAccessNeedsIsNoCandidate()
    {
        var plan = Plan(BuilderProgram(typed: true), NewHash());
        Assert.Equal([AddressOffset, AddressOffset + 4], plan.DeviceBindingCandidates!.Words.Select(static word => word.Offset).Order());
    }

    // The shader takes the swizzle and the thread index from the words it loads, so they are learned like any other.
    [Theory]
    [InlineData((4u << 16) | 0x8000_0000, 0x16204u)]
    [InlineData(4u << 16, 0x16204u | (1u << 23))]
    public void ASwizzledOrThreadIndexedBufferIsLearnedToo(uint word1, uint word3)
    {
        var (program, hash) = (BuilderProgram(word1: word1, word3: word3), NewHash());
        Assert.True(DeviceBindingPlan.LearnPending(Plan(program, hash), InputsFor(HeaderMemory().Read), static _ => true));
        var learned = Plan(program, hash);
        Assert.Equal(2, learned.DeviceBindings!.Count);
        Assert.Contains(DeviceAddressRangePlanner.Evaluate(learned, InputsFor(NoRead)), static range => range is { Planned: false, Written: true, Base: Target });
    }

    // Learned at an earlier dispatch, or in an earlier start, with a V# that is swizzled now. This is asked on the thread that
    // draws, where an exception ends all drawing.
    [Fact]
    public void ABaseThatIsSwizzledLaterStaysWhereItWas()
    {
        var (program, hash) = (BuilderProgram(word1: 4u << 16), NewHash());
        Assert.True(DeviceBindingPlan.LearnPending(Plan(program, hash), InputsFor(HeaderMemory().Read), static _ => true));
        var learned = Plan(program, hash);
        var plain = DeviceAddressRangePlanner.Evaluate(learned, InputsFor(NoRead));
        Assert.Equal(plain, DeviceAddressRangePlanner.Evaluate(learned, Inputs([Header, 0, Target, 0x8000_0000], NoRead, NoRead)));
    }

    // A base the inputs do not give is one nobody knows: ordered against everything, and never an exception.
    [Fact]
    public void ABaseThatDoesNotEvaluateIsUnknown()
    {
        var (program, hash) = (BuilderProgram(), NewHash());
        Assert.True(DeviceBindingPlan.LearnPending(Plan(program, hash), InputsFor(HeaderMemory().Read), static _ => true));
        _ = DeviceBindingPlan.TakeCounters();
        var ranges = DeviceAddressRangePlanner.Evaluate(Plan(program, hash), Inputs([Header, 0], NoRead, NoRead));
        Assert.Contains(ranges, static range => range is { Planned: false, Written: true, Base: 0, Size: 0 });
        Assert.DoesNotContain("unknown_bases=0", DeviceBindingPlan.TakeCounters(), StringComparison.Ordinal);
    }

    // Such a plan is materialized from its program and by no cache (MaterializeUnkept), so nothing walks its table: a data word
    // the GPU may still write has to be learned there, or every dispatch waits for it.
    [Fact]
    public void ADataWordOfALearnedPlanIsLearnedWithoutACache()
    {
        // The check of every materialization walks the table itself, and would learn the word.
        using var suspension = MaterializationProgramCheck.Suspend();
        var (program, hash) = (BuilderProgram(data: true), NewHash());
        Assert.True(DeviceBindingPlan.LearnPending(Plan(program, hash), InputsFor(HeaderMemory().Read), static _ => true));
        var plan = Plan(program, hash);
        Assert.NotNull(plan.DeviceBindings);
        Assert.NotEmpty(plan.DeviceDataSlots);
        Assert.True(ResourceMaterializer.CanMaterializeUncached(plan));
        var learned = DeviceDataLoads.CountFor(hash);

        var memory = HeaderMemory();
        var inputs = new ResourceRuntimeInputs
        {
            UserData = new uint[] { Header, 0, Target, 0 },
            ReadMemory = memory.Read,
            ReadCleanMemory = memory.Read,
            DataWritePending = static address => address == Header + DataOffset,
        };
        for (var dispatch = 0; dispatch < 64; dispatch++)
        {
            var snapshot = new ResourceSnapshot();
            var specialization = new ResourceSpecialization();
            Assert.True(ResourceMaterializer.MaterializeUnkept(plan, inputs, ref snapshot, ref specialization, out var failure), $"{failure}");
        }

        Assert.NotEqual(learned, DeviceDataLoads.CountFor(hash));
    }
}
