// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using ImageResourceClass = SharpEmu.Libs.Gpu.Rendering.ImageResourceClass;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

[Collection(SchedulingStateCollection.Name)]
public sealed class DispatchChainTests : IDisposable
{
    private const ulong BufferA = RecordingRenderHost.MemoryBase + 0x70_0000;
    private const ulong BufferB = RecordingRenderHost.MemoryBase + 0x71_0000;
    private readonly RecordingRenderHost _host = new() { DeferBarriers = true };
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();
    private readonly bool _sameProgramWrites = DispatchChain.SameProgramWrites;
    private readonly int _buffersApart = LiveSwitches.OverlapBuffersApart.Value;
    private readonly int _programOrder = LiveSwitches.OverlapProgramOrder.Value;
    private readonly int _sameProgram = LiveSwitches.OverlapSameProgram.Value;

    // The finer overlap rules below are those of SHARPEMU_DISPATCH_OVERLAP_BUFFERS_APART=0.
    public DispatchChainTests()
    {
        _executor = new RenderExecutor(_host, _pipelines);
        LiveSwitches.OverlapBuffersApart.SetNow(0);
        LiveSwitches.OverlapSameProgram.SetNow(0);
    }

    public void Dispose()
    {
        LiveSwitches.OverlapBuffersApart.SetNow(_buffersApart);
        LiveSwitches.OverlapProgramOrder.SetNow(_programOrder);
        LiveSwitches.OverlapSameProgram.SetNow(_sameProgram);
        DispatchChain.SameProgramWrites = _sameProgramWrites;
        _fatal.Dispose();
    }

    private static BufferResourceInfo Written => new(false, true, false, false, false, 4);

    private static BufferResourceInfo Read => new(true, false, false, false, false, 4);

    private static BufferResourceInfo AtomicOnly => new(true, true, true, false, false, 4, AtomicOnly: true);

    // Atomics beside a load or a store of the same buffer.
    private static BufferResourceInfo AtomicAndPlain => new(true, true, true, false, false, 4);

    // As the shader tracker records an atomic binding: read, written and atomic.
    private static BufferResourceInfo Atomic => new(true, true, true, false, false, 4);

    private void Dispatch(ulong submitId, BufferResourceInfo[] buffers, uint[][] descriptors)
    {
        _pipelines.Compute = ComputeProgram(Stage(Program(ShaderStageKind.Compute, buffers: buffers), buffers: descriptors));
        _executor.Dispatch(submitId, Banks(), 1, 1, 1, 0x41);
    }

    // A dispatch the stream reached from the one before it through register writes alone (DispatchOverlap).
    private void DispatchMarked(ulong submitId, BufferResourceInfo[] buffers, uint[][] descriptors)
    {
        _pipelines.Compute = ComputeProgram(Stage(Program(ShaderStageKind.Compute, buffers: buffers), buffers: descriptors));
        _executor.Dispatch(submitId, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit);
    }

    private int HazardBarriers => _host.Calls.Count(call => call == "write_hazard_barrier");

    private void DispatchStage(ulong submitId, ShaderStageResources stage)
    {
        _pipelines.Compute = ComputeProgram(stage);
        _executor.Dispatch(submitId, Banks(), 1, 1, 1, 0x41);
    }

    private static ShaderStageResources OtherProgram(BufferResourceInfo access, uint[] descriptor) =>
        Stage(new ShaderProgramInfo { Stage = ShaderStageKind.Compute, Hash = 0x0BAD_C0DE, Buffers = [access] }, [descriptor]);

    private void DispatchIndirect(ulong submitId, ShaderStageResources stage, ulong arguments)
    {
        _pipelines.Compute = ComputeProgram(stage);
        _executor.Dispatch(submitId, Banks(), 1, 1, 1, 0x41, indirectArgumentsAddress: arguments);
    }

    // The guest put no wait or cache event between these dispatches, so on the GPU they run concurrently and it does not
    // rely on their order: whatever their buffers share, the second barrier is dropped.
    [Theory]
    [InlineData("write-write-same-program")]
    [InlineData("write-write-two-programs")]
    [InlineData("read-after-write")]
    [InlineData("write-after-read")]
    [InlineData("atomic-after-write")]
    [InlineData("read-after-atomic")]
    [InlineData("buffer-with-no-records")]
    public void BufferAccessesTheGuestLeftUnorderedShareTheChain(string overlap)
    {
        var a16 = BufferDescriptor(BufferA, 4, 16);
        switch (overlap)
        {
            case "write-write-same-program":
                Dispatch(1, [Written], [a16]);
                Dispatch(2, [Written], [a16]);
                break;
            case "write-write-two-programs":
                Dispatch(1, [Written], [a16]);
                DispatchStage(2, OtherProgram(Written, a16));
                break;
            case "read-after-write":
                Dispatch(1, [Written], [a16]);
                Dispatch(2, [Read], [BufferDescriptor(BufferA + 0x20, 4, 4)]);
                break;
            case "write-after-read":
                Dispatch(1, [Read, Written], [a16, BufferDescriptor(BufferB, 4, 16)]);
                Dispatch(2, [Written], [BufferDescriptor(BufferA + 0x10, 4, 4)]);
                break;
            case "atomic-after-write":
                Dispatch(1, [Written], [a16]);
                Dispatch(2, [Atomic], [a16]);
                break;
            case "read-after-atomic":
                Dispatch(1, [Atomic], [a16]);
                Dispatch(2, [Read], [BufferDescriptor(BufferA + 0x20, 4, 4)]);
                break;
            default:
                // Same bytes as the chain write, but no records: the dispatch reaches none of them.
                Dispatch(1, [Written], [a16]);
                Dispatch(2, [Read, Written], [BufferDescriptor(BufferA, 4, 0), BufferDescriptor(BufferB, 4, 16)]);
                break;
        }

        Assert.Equal(1, HazardBarriers);
    }

    // The guest waited or released a completion between the dispatches: it may rely on their order, so the barrier stays.
    // The wait itself takes none: dispatches that share nothing still run together.
    [Theory]
    [InlineData(true, 2)]
    [InlineData(false, 1)]
    public void ABarrierIsNotDroppedAcrossAGuestWait(bool overlapping, int barriers)
    {
        Dispatch(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        _executor.NoteGuestSync();
        Dispatch(2, [Read], [BufferDescriptor(overlapping ? BufferA + 0x20 : BufferB, 4, 4)]);

        Assert.Equal(barriers, HazardBarriers);
    }

    // A barrier was dropped and the guest then waited: the first dispatch behind the wait takes the barrier, whatever it
    // touches, so everything left unordered is ordered there. Without the wait nothing does.
    [Theory]
    [InlineData(true, 2)]
    [InlineData(false, 1)]
    public void ABarrierDroppedInFrontOfAGuestWaitIsTakenBehindIt(bool wait, int barriers)
    {
        Dispatch(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        Dispatch(2, [Read, Written], [BufferDescriptor(BufferA + 0x20, 4, 4), BufferDescriptor(BufferB, 4, 16)]);
        Assert.Equal(1, HazardBarriers);
        if (wait)
        {
            _executor.NoteGuestSync();
        }

        var third = OtherProgram(Written, BufferDescriptor(BufferB + 0x1000, 4, 16));
        DispatchStage(3, third);
        DispatchStage(4, third);

        Assert.Equal(barriers, HazardBarriers);
    }

    // The emulator itself orders written images and the indirect arguments it reads before a dispatch's shaders run: the
    // barrier stays when both dispatches use an image and one of them writes it, when an earlier dispatch of the chain read
    // unguarded arguments, and when the dispatch reads its arguments from bytes written in the chain, also in front of a
    // dropped barrier.
    [Theory]
    [InlineData("image")]
    [InlineData("arguments")]
    [InlineData("argument-read")]
    [InlineData("argument-read-after-a-dropped-barrier")]
    public void ABarrierIsNotDroppedOverWhatTheEmulatorOrders(string earlier)
    {
        var a16 = BufferDescriptor(BufferA, 4, 16);
        var reader = Stage(Program(ShaderStageKind.Compute, buffers: [Read, Written]), buffers: [a16, BufferDescriptor(BufferB, 4, 16)]);
        switch (earlier)
        {
            case "image":
                DispatchStage(1, WithImage(Written, a16, written: true));
                DispatchStage(2, WithImage(Read, a16, written: false));
                break;
            case "arguments":
                DispatchIndirect(1, Stage(Program(ShaderStageKind.Compute, buffers: [Written]), buffers: [a16]), BufferB + 0x1000);
                DispatchStage(2, reader);
                break;
            case "argument-read":
                Dispatch(1, [Written], [a16]);
                DispatchIndirect(2, reader, BufferA + 0x10);
                break;
            default:
                Dispatch(1, [Written], [a16]);
                DispatchStage(2, reader);
                DispatchIndirect(3, Stage(Program(ShaderStageKind.Compute, buffers: [Read]), buffers: [BufferDescriptor(BufferB, 4, 16)]), BufferA + 0x10);
                break;
        }

        Assert.Equal(2, HazardBarriers);
    }

    private static ShaderStageResources WithImage(BufferResourceInfo access, uint[] descriptor, bool written) =>
        new(Program(ShaderStageKind.Compute, buffers: [access], images: [new ImageResourceInfo(ImageResourceClass.Sampled, written)]),
            new ResourceSnapshot { Buffers = [descriptor], Images = [[0x0012_3400, 0, 0, 0, 0, 0, 0, 0]] });

    [Fact]
    public void ImagesTheChainOnlyReadsDoNotKeepTheBarrier()
    {
        var a16 = BufferDescriptor(BufferA, 4, 16);
        DispatchStage(1, WithImage(Written, a16, written: false));
        DispatchStage(2, WithImage(Read, a16, written: false));

        Assert.Equal(1, HazardBarriers);
    }

    [Fact]
    public void AnImageWriteInFrontOfADroppedBarrierKeepsTheNextImageBarrier()
    {
        var a16 = BufferDescriptor(BufferA, 4, 16);
        DispatchStage(1, WithImage(Written, a16, written: true));
        Dispatch(2, [Read, Written], [a16, BufferDescriptor(BufferB, 4, 16)]);
        Assert.Equal(1, HazardBarriers);
        DispatchStage(3, WithImage(Read, BufferDescriptor(BufferB + 0x1000, 4, 16), written: false));

        Assert.Equal(2, HazardBarriers);
    }

    [Fact]
    public void GuardedArgumentsDoNotKeepTheBarrier()
    {
        _host.GuardsIndirectArguments = true;
        var a16 = BufferDescriptor(BufferA, 4, 16);
        DispatchIndirect(1, Stage(Program(ShaderStageKind.Compute, buffers: [Written]), buffers: [a16]), BufferB + 0x1000);
        Dispatch(2, [Read, Written], [a16, BufferDescriptor(BufferB, 4, 16)]);

        Assert.Equal(1, HazardBarriers);
    }

    [Theory]
    [InlineData(0x40, true)]
    [InlineData(0x3C, false)]
    [InlineData(0x10, false)]
    public void AGuardPassHoldsArgumentsNoLaterDispatchWrote(uint offset, bool held)
    {
        var chain = new DispatchChain();
        Assert.False(chain.HoldsGuardedArguments(BufferA + offset, 12));
        chain.NoteGuardPass();
        Assert.True(chain.HoldsGuardedArguments(BufferA + offset, 12));
        var stage = Stage(Program(ShaderStageKind.Compute, buffers: [Written]), buffers: [BufferDescriptor(BufferA, 4, 16)]);
        chain.NeedsHazardBarrier(new ResolvedDispatch { HasStorageWrites = true }, in stage, promotions: 0);
        chain.Commit(deferred: false, promotions: 0);

        Assert.Equal(held, chain.HoldsGuardedArguments(BufferA + offset, 12));
    }

    // Reads of unknown places write nothing: the guard still holds behind a program that reads the bindless heap and pointers.
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void AGuardPassHoldsArgumentsBehindUnknownReadsButNotUnknownWrites(bool writes, bool held)
    {
        var chain = new DispatchChain();
        chain.NoteGuardPass();
        var program = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute, Hash = 5, UsesDeviceAddresses = true, WritesDeviceAddresses = writes,
        };
        var stage = new ShaderStageResources(program, new ResourceSnapshot
        {
            DeviceAddressRanges = [new DeviceAddressRange(0, 0, 0, Planned: false, Written: writes)],
        });
        chain.NeedsHazardBarrier(new ResolvedDispatch { HasStorageWrites = true }, in stage, promotions: 0);
        chain.Commit(deferred: false, promotions: 0);

        Assert.Equal(held, chain.HoldsGuardedArguments(BufferA, 12));
    }

    private static bool Places(DispatchChain chain, ShaderStageResources stage, ulong arguments, bool marked)
    {
        chain.NeedsHazardBarrier(new ResolvedDispatch { HasStorageWrites = true, IndirectArgumentsAddress = arguments }, in stage, promotions: 0,
            argumentsGuarded: true);
        var kept = chain.KeepsOverlap(marked);
        chain.Commit(deferred: false, promotions: 0);
        return kept;
    }

    private static ShaderStageResources ProgramOf(ulong hash, BufferResourceInfo access, ulong buffer) =>
        Stage(new ShaderProgramInfo { Stage = ShaderStageKind.Compute, Hash = hash, Buffers = [access] }, [BufferDescriptor(buffer, 4, 16)]);

    private static ShaderStageResources ProgramOfPointers(ulong hash, bool writes) =>
        new(new ShaderProgramInfo { Stage = ShaderStageKind.Compute, Hash = hash, UsesDeviceAddresses = true, WritesDeviceAddresses = writes },
            new ResourceSnapshot { DeviceAddressRanges = [new DeviceAddressRange(0, 0, 0, Planned: false, Written: writes)] });

    // Indirect dispatches behind a guard, their counts in groups or in threads. The latter build and refit acceleration
    // structures, where a wrong overlap damages a heap later frames read: they run beside each other only where the guest left
    // them unordered and the checks agree, and one that stores at a place the host cannot name not even beside its own program.
    [Theory]
    [InlineData("two programs, buffers apart", true)]
    [InlineData("one program on one arena", true)]
    [InlineData("the guest orders them", false)]
    [InlineData("reads what the first wrote", false)]
    [InlineData("writes what the first read", false)]
    [InlineData("counts the first wrote", false)]
    [InlineData("a pointer read behind a write", false)]
    [InlineData("one program storing through pointers", false)]
    public void GuardedDispatchesArePlacedByTheChecks(string pair, bool kept)
    {
        const ulong counts = BufferA + 0x10_0000;
        LiveSwitches.OverlapSameProgram.SetNow(1);
        var (first, second, marked, arguments) = pair switch
        {
            "two programs, buffers apart" => (ProgramOf(1, Written, BufferA), ProgramOf(2, Written, BufferB), true, counts + 16),
            "one program on one arena" => (ProgramOf(1, Atomic, BufferA), ProgramOf(1, Atomic, BufferA), true, counts + 16),
            "the guest orders them" => (ProgramOf(1, Written, BufferA), ProgramOf(2, Written, BufferB), false, counts + 16),
            "reads what the first wrote" => (ProgramOf(1, Written, BufferA), ProgramOf(2, Read, BufferA), true, counts + 16),
            "writes what the first read" => (ProgramOf(1, Read, BufferA), ProgramOf(2, Written, BufferA), true, counts + 16),
            "counts the first wrote" => (ProgramOf(1, Written, BufferA), ProgramOf(2, Written, BufferB), true, BufferA + 16),
            "a pointer read behind a write" => (ProgramOf(1, Written, BufferA), ProgramOfPointers(2, writes: false), true, counts + 16),
            _ => (ProgramOfPointers(1, writes: true), ProgramOfPointers(1, writes: true), true, counts + 16),
        };
        var chain = new DispatchChain();
        Assert.False(Places(chain, first, counts, marked: false));
        Assert.Equal(kept, Places(chain, second, arguments, marked));
    }

    // A write of unknown extent may reach anything, indirect arguments included.
    [Fact]
    public void AnUnplannedWriteKeepsTheBarrier()
    {
        Dispatch(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        DispatchStage(2, new(new ShaderProgramInfo { Stage = ShaderStageKind.Compute, Buffers = [Written], UsesDeviceAddresses = true },
            new ResourceSnapshot { Buffers = [BufferDescriptor(BufferB, 4, 16)], DeviceAddressRanges = [new(1, 0, 0, false, true)] }));

        Assert.Equal(2, HazardBarriers);
    }

    [Fact]
    public void SameProgramAtomicsOverOneSpanShareTheChain()
    {
        DispatchChain.SameProgramWrites = true;
        Dispatch(1, [Atomic], [BufferDescriptor(BufferA, 4, 16)]);
        Dispatch(2, [Atomic], [BufferDescriptor(BufferA, 4, 16)]);

        Assert.Equal(1, HazardBarriers);
    }

    [Fact]
    public void APromotionBetweenSameProgramWritersStartsANewChain()
    {
        DispatchChain.SameProgramWrites = true;
        Dispatch(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        _host.Promotions++;
        Dispatch(2, [Written], [BufferDescriptor(BufferA, 4, 16)]);

        Assert.Equal(2, HazardBarriers);
    }

    [Fact]
    public void ALongSameProgramRunOverOneSpanKeepsOneBarrierAndShortLists()
    {
        DispatchChain.SameProgramWrites = true;
        var chain = new DispatchChain();
        var stage = Stage(Program(ShaderStageKind.Compute, buffers: [Written]), [BufferDescriptor(BufferA, 4, 16)]);
        var record = new ResolvedDispatch { HasStorageWrites = true };
        var barriers = 0;
        for (var index = 0; index < 2000; index++)
        {
            barriers += chain.NeedsHazardBarrier(record, in stage, promotions: 0) ? 1 : 0;
            chain.Commit(deferred: true, promotions: 0);
        }

        Assert.Equal(1, barriers);
        Assert.True(chain.SpanCount <= 2, $"spans {chain.SpanCount}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RuntimeCalleeAccessesKeepTheBarrierOnEitherSideOfTheChain(bool calleeFirst)
    {
        var caller = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute,
            Buffers = [Written],
            UsesDeviceAddresses = true,
            CallRecordCallees = [new CallRecordCallee([], [], 16)],
        };
        var hidden = new ShaderStageResources(caller, new ResourceSnapshot
        {
            Buffers = [BufferDescriptor(BufferB, 4, 16)],
            // A nonempty ordinary range list must not hide the missing callee accesses.
            DeviceAddressRanges = [new(1, BufferB, 64, true, true)],
        })
        {
            CallRecords = [(0x1000, BufferA)],
        };
        DispatchWithHiddenAccesses(hidden, calleeFirst);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BindlessImageAccessesKeepTheBarrierOnEitherSideOfTheChain(bool heapFirst)
    {
        // The heap may read an image written by a previous dispatch, or write an image
        // the next dispatch reads. Neither image is in the caller's explicit image list.
        var caller = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute,
            Buffers = [Written],
            Bindings = new BindingLayout { UsesBindlessHeap = true },
        };
        DispatchWithHiddenAccesses(Stage(caller, [BufferDescriptor(BufferB, 4, 16)]), heapFirst);
    }

    private void DispatchWithHiddenAccesses(ShaderStageResources hidden, bool hiddenFirst)
    {
        var ordinary = Stage(Program(ShaderStageKind.Compute, buffers: [Written]), [BufferDescriptor(BufferA, 4, 16)]);
        _pipelines.Compute = ComputeProgram(hiddenFirst ? hidden : ordinary);
        _executor.Dispatch(1, Banks(), 1, 1, 1, 0x41);
        _pipelines.Compute = ComputeProgram(hiddenFirst ? ordinary : hidden);
        _executor.Dispatch(2, Banks(), 1, 1, 1, 0x41);

        Assert.Equal(2, HazardBarriers);
    }

    [Fact]
    public void DisjointDispatchesShareOneHazardBarrierAndDeferTheirAccessBarriers()
    {
        Dispatch(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        Dispatch(2, [Written], [BufferDescriptor(BufferB, 4, 16)]);

        Assert.Equal(1, HazardBarriers);
        Assert.Equal(2, _host.Calls.Count(call => call == "defer_access_barrier"));
        Assert.DoesNotContain("access_barrier", _host.Calls);
        var window = _host.Calls.IndexOf("checked_begin");
        Assert.True(window >= 0 && _host.Calls.IndexOf("dispatch 1 1 1") > window && _host.Calls.IndexOf("checked_end") > _host.Calls.IndexOf("dispatch 1 1 1"));
    }

    [Fact]
    public void APromotionOutsideTheChainStartsANewOne()
    {
        Dispatch(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        _host.Promotions++;
        Dispatch(2, [Written], [BufferDescriptor(BufferB, 4, 16)]);

        Assert.Equal(2, HazardBarriers);
    }

    // HostKernelCopySceneTests' reader: a marked dispatch reading what the marked dispatch before it wrote ran beside it
    // and read the bytes from before the write. It is ordered after it now, and counted; disjoint ones still overlap.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AMarkedDispatchThatReadsWhatTheOneBeforeItWroteIsOrderedAfterIt(bool checkHazards)
    {
        var saved = DispatchChain.OverlapHazardsChecked;
        DispatchChain.OverlapHazardsChecked = checkHazards;
        try
        {
            var before = DispatchChainTally.OverlapsOrdered;
            DispatchMarked(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
            DispatchMarked(2, [Read], [BufferDescriptor(BufferA + 0x20, 4, 4)]);
            // A third, disjoint from both, still runs beside the second (the group restarts at the ordered one).
            DispatchMarked(3, [Written], [BufferDescriptor(BufferB, 4, 16)]);

            Assert.Equal(checkHazards ? [true, false, true] : new[] { true, true, true }, _host.DispatchOverlaps);
            Assert.Equal(before.Hazard + (checkHazards ? 1 : 0), DispatchChainTally.OverlapsOrdered.Hazard);
            Assert.Equal(before.Unknown, DispatchChainTally.OverlapsOrdered.Unknown);
        }
        finally
        {
            DispatchChain.OverlapHazardsChecked = saved;
        }
    }

    // The stream orders a dispatch that turns out to run nothing: the next one is ordered in its place, whatever its own mark
    // says, or it would run beside the dispatches from before the wait. One the stream did not order leaves no order behind.
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void ADispatchThatRunsNothingLeavesItsOrderToTheNext(bool emptyIsMarked, bool overlaps)
    {
        DispatchMarked(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        _executor.Dispatch(2, Banks(), 0, 1, 1, 0x41 | (emptyIsMarked ? RenderExecutor.DispatchMayOverlapBit : 0));
        DispatchMarked(3, [Written], [BufferDescriptor(BufferB, 4, 16)]);
        DispatchMarked(4, [Written], [BufferDescriptor(BufferB + 0x100, 4, 16)]);

        Assert.Equal([true, overlaps, true], _host.DispatchOverlaps);
    }

    // What the guest left unordered (no wait or cache event) stays unordered when the shaders reach the shared bytes
    // through buffer descriptors, whichever side reads or writes. It can be switched while the game runs.
    [Fact]
    public void MarkedDispatchesSharingBytesThroughDescriptorsStayBesideEachOtherUnlessSwitchedOff()
    {
        void round(ulong first)
        {
            DispatchMarked(first, [Written], [BufferDescriptor(BufferA, 4, 16)]);
            DispatchMarked(first + 1, [Read], [BufferDescriptor(BufferA + 0x20, 4, 4)]);
            DispatchMarked(first + 2, [Written], [BufferDescriptor(BufferA + 0x20, 4, 4)]);
            DispatchMarked(first + 3, [AtomicAndPlain], [BufferDescriptor(BufferA, 4, 16)]);
            // No mark: the stream passed a wait or a cache event, and everything before it is ordered.
            Dispatch(first + 4, [Read], [BufferDescriptor(BufferB, 4, 4)]);
        }

        LiveSwitches.OverlapBuffersApart.SetNow(1);
        round(1);
        LiveSwitches.OverlapBuffersApart.SetNow(0);
        round(6);

        Assert.Equal([true, true, true, true, false, true, false, false, false, false], _host.DispatchOverlaps);
    }

    // A producer and its consumer are two programs, and one that repeats over an arena is one: only the first keep their
    // order. Two writes, and atomics on both sides, need none whoever makes them.
    [Theory]
    [InlineData("read-after-write", true)]
    [InlineData("read-after-atomic", true)]
    [InlineData("atomic-after-write", true)]
    [InlineData("write-after-read", true)]
    [InlineData("atomic-after-read", true)]
    [InlineData("write-after-write", false)]
    [InlineData("atomic-after-atomic", false)]
    public void MarkedDispatchesOfTwoProgramsThatMeetAsWriterAndReaderAreOrdered(string kind, bool ordered)
    {
        LiveSwitches.OverlapBuffersApart.SetNow(1);
        var shared = BufferDescriptor(BufferA, 4, 16);
        var (first, second) = kind switch
        {
            "read-after-write" => (Written, Read),
            "read-after-atomic" => (AtomicOnly, Read),
            "atomic-after-write" => (Written, AtomicOnly),
            "write-after-read" => (Read, Written),
            "atomic-after-read" => (Read, AtomicOnly),
            "write-after-write" => (Written, Written),
            _ => (AtomicOnly, AtomicOnly),
        };
        void round(ulong submitId, ulong secondHash)
        {
            // No mark: a new group.
            DispatchHashed(submitId, 0xA, Read, BufferDescriptor(BufferB, 4, 4), marked: false);
            DispatchHashed(submitId + 1, 0xA, first, shared, marked: true);
            DispatchHashed(submitId + 2, secondHash, second, shared, marked: true);
        }

        var before = DispatchChainTally.OverlapsOrdered;
        LiveSwitches.OverlapProgramOrder.SetNow(1);
        round(1, 0xB);
        round(4, 0xA);
        // A program without a hash is never the same one.
        round(7, 0);
        LiveSwitches.OverlapProgramOrder.SetNow(0);
        round(10, 0xB);

        Assert.Equal(
            [false, true, !ordered, false, true, true, false, true, !ordered, false, true, true], _host.DispatchOverlaps);
        Assert.Equal(before.Hazard + (ordered ? 2 : 0), DispatchChainTally.OverlapsOrdered.Hazard);
        Assert.Equal(before.Unknown, DispatchChainTally.OverlapsOrdered.Unknown);
    }

    // The writer need not be the dispatch just before: the group remembers whose each span is.
    [Fact]
    public void AProgramIsOrderedAfterAnotherProgramsWriteAnywhereInTheGroup()
    {
        LiveSwitches.OverlapBuffersApart.SetNow(1);
        LiveSwitches.OverlapProgramOrder.SetNow(1);
        var arena = BufferDescriptor(BufferA, 4, 0x400);
        var piece = BufferDescriptor(BufferA + 0x800, 4, 4);
        DispatchHashed(1, 0xA, Written, arena, marked: true);
        DispatchHashed(2, 0xA, Read, arena, marked: true);
        DispatchHashed(3, 0xB, Written, BufferDescriptor(BufferB, 4, 4), marked: true);
        DispatchHashed(4, 0xA, Read, arena, marked: true);
        DispatchHashed(5, 0xB, Read, piece, marked: true);
        // The ordered dispatch starts a new group, which holds its read alone.
        DispatchHashed(6, 0xA, Read, piece, marked: true);
        DispatchHashed(7, 0xA, Written, piece, marked: true);

        Assert.Equal([true, true, true, true, false, true, false], _host.DispatchOverlaps);
    }

    // SHARPEMU_DISPATCH_OVERLAP_SAME_PROGRAM: repeats of one program take the same time on the console, so nothing hides an order
    // between them, known accesses or not. Another program between them ends that.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void MarkedRepeatsOfOneProgramStayBesideEachOtherWhateverTheyAccess(bool enabled)
    {
        LiveSwitches.OverlapSameProgram.SetNow(enabled ? 1 : 0);
        var shared = BufferDescriptor(BufferA, 4, 16);
        DispatchHeap(1, 0xA);
        DispatchHeap(2, 0xA);
        DispatchHeap(3, 0xA);
        DispatchHeap(4, 0xB);
        DispatchHeap(5, 0xA);
        DispatchHeap(6, 0xA);
        DispatchHashed(7, 0xC, Written, shared, marked: false);
        DispatchHashed(8, 0xC, Read, shared, marked: true);
        DispatchHashed(9, 0xC, Written, shared, marked: true);
        // Beside the group by the finer rules, but it leaves the group with two programs.
        DispatchHashed(10, 0xD, Read, BufferDescriptor(BufferB, 4, 4), marked: true);
        DispatchHashed(11, 0xC, Read, shared, marked: true);
        // No hash, no "same".
        DispatchHeap(12, 0);
        DispatchHeap(13, 0);

        Assert.Equal(enabled
                ? [false, true, true, false, false, true, false, true, true, true, false, false, false]
                : new[] { false, false, false, false, false, false, false, false, false, true, false, false, false },
            _host.DispatchOverlaps);
    }

    // What the emulator itself orders stays ordered between repeats: images that meet, and arguments the group may have written.
    [Fact]
    public void MarkedRepeatsAreOrderedWhereTheEmulatorOrdersThem()
    {
        LiveSwitches.OverlapSameProgram.SetNow(1);
        const ulong image = 0x1_7000_0000;
        DispatchImage(1, image, store: true);
        DispatchImage(2, image, store: false);
        DispatchImage(3, image + 0x100_0000, store: true);
        DispatchImage(4, image, store: false);
        void indirect(ulong submitId, ulong arguments)
        {
            _pipelines.Compute = ComputeProgram(Stage(Program(ShaderStageKind.Compute, buffers: [Written]), buffers: [BufferDescriptor(BufferA, 4, 16)]));
            _executor.Dispatch(submitId, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit, indirectArgumentsAddress: arguments);
        }

        Dispatch(5, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        indirect(6, BufferB);
        indirect(7, BufferA);

        Assert.Equal([true, false, true, true, false, true, false], _host.DispatchOverlaps);
    }

    private void DispatchHeap(ulong submitId, ulong hash)
    {
        _pipelines.Compute = ComputeProgram(Stage(
            new ShaderProgramInfo
            {
                Stage = ShaderStageKind.Compute, Hash = hash, Buffers = [Written], Bindings = new BindingLayout { UsesBindlessHeap = true },
            },
            [BufferDescriptor(BufferB, 4, 16)]));
        _executor.Dispatch(submitId, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit);
    }

    private void DispatchHashed(ulong submitId, ulong hash, BufferResourceInfo access, uint[] descriptor, bool marked)
    {
        _pipelines.Compute = ComputeProgram(Stage(
            new ShaderProgramInfo { Stage = ShaderStageKind.Compute, Hash = hash, Buffers = [access] }, [descriptor]));
        _executor.Dispatch(submitId, Banks(), 1, 1, 1, 0x41 | (marked ? RenderExecutor.DispatchMayOverlapBit : 0));
    }

    // What the emulator itself has to order: an access by address (565323eee: the reader took the bytes from before the
    // copy its pointer names), in either direction and also behind a dispatch that shared its buffer without an order.
    [Theory]
    [InlineData("pointer-read-after-write")]
    [InlineData("write-after-pointer-read")]
    [InlineData("read-after-pointer-write")]
    [InlineData("pointer-write-after-read")]
    public void AMarkedDispatchThatMeetsAnAccessByAddressIsOrdered(string kind)
    {
        LiveSwitches.OverlapBuffersApart.SetNow(1);
        var shared = new[] { BufferDescriptor(BufferA, 4, 16) };
        if (kind == "pointer-read-after-write") DispatchMarked(1, [Written], shared);
        else if (kind == "pointer-write-after-read") DispatchMarked(1, [Read], shared);
        else DispatchPointer(1, BufferA + 0x10, written: kind == "read-after-pointer-write");
        // One that shares nothing by address between them does not end the group.
        DispatchMarked(2, [Written], [BufferDescriptor(BufferB, 4, 16)]);
        DispatchMarked(3, [Read], [BufferDescriptor(BufferB, 4, 16)]);
        if (kind == "write-after-pointer-read") DispatchMarked(4, [Written], shared);
        else if (kind == "read-after-pointer-write") DispatchMarked(4, [Read], shared);
        else DispatchPointer(4, BufferA + 0x10, written: kind == "pointer-write-after-read");

        Assert.Equal([true, true, true, false], _host.DispatchOverlaps);
    }

    // The arguments an indirect dispatch reads are the host's to order, on both sides.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AMarkedDispatchThatMeetsIndirectArgumentsIsOrdered(bool argumentsFirst)
    {
        LiveSwitches.OverlapBuffersApart.SetNow(1);
        void indirect(ulong submitId)
        {
            _pipelines.Compute = ComputeProgram(Stage(Program(ShaderStageKind.Compute, buffers: [Read]), buffers: [BufferDescriptor(BufferB, 4, 4)]));
            _executor.Dispatch(submitId, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit, indirectArgumentsAddress: BufferA);
        }

        if (argumentsFirst) indirect(1);
        DispatchMarked(2, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        if (!argumentsFirst) indirect(3);

        Assert.Equal([true, false], _host.DispatchOverlaps);
    }

    private void DispatchPointer(ulong submitId, ulong address, bool written)
    {
        var program = new ShaderProgramInfo { Stage = ShaderStageKind.Compute, Hash = 0x0BAD_C0DE, UsesDeviceAddresses = true };
        _pipelines.Compute = ComputeProgram(new ShaderStageResources(program, new ResourceSnapshot
        {
            DeviceAddressRanges = [new DeviceAddressRange(1, address, 16, Planned: true, Written: written)],
        }));
        _executor.Dispatch(submitId, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit);
    }

    [Fact]
    public void AMarkedDispatchIsCheckedAgainstEveryDispatchSinceTheLastOrderedOne()
    {
        DispatchMarked(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        DispatchMarked(2, [Written], [BufferDescriptor(BufferB, 4, 16)]);
        // Reads what the first wrote, two dispatches back, with no barrier between them either.
        DispatchMarked(3, [Read], [BufferDescriptor(BufferA + 0x10, 4, 4)]);

        Assert.Equal([true, true, false], _host.DispatchOverlaps);
    }

    // Two marked dispatches writing the same buffer bytes, neither reading them, leave whichever lands last on the
    // console too: they stay beside each other (SHARPEMU_DISPATCH_OVERLAP_WRITES_APART=0 orders them). A write over
    // bytes the group read is ordered either way.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void MarkedWritesOfTheSameBytesThatNeitherReadsStayBesideEachOther(bool apart)
    {
        var saved = DispatchChain.OverlapWritesApart;
        DispatchChain.OverlapWritesApart = apart;
        try
        {
            DispatchMarked(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
            DispatchMarked(2, [Written], [BufferDescriptor(BufferA + 0x10, 4, 4)]);
            DispatchMarked(3, [Read], [BufferDescriptor(BufferB, 4, 16)]);
            DispatchMarked(4, [Written], [BufferDescriptor(BufferB + 0x10, 4, 4)]);

            Assert.Equal([true, apart, true, false], _host.DispatchOverlaps);
        }
        finally
        {
            DispatchChain.OverlapWritesApart = saved;
        }
    }

    [Fact]
    public void AMarkedDispatchWhoseAccessesAreNotAllKnownIsOrdered()
    {
        var before = DispatchChainTally.OverlapsOrdered;
        DispatchMarked(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        var heap = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute,
            Buffers = [Written],
            Bindings = new BindingLayout { UsesBindlessHeap = true },
        };
        _pipelines.Compute = ComputeProgram(Stage(heap, [BufferDescriptor(BufferB, 4, 16)]));
        _executor.Dispatch(2, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit);

        Assert.Equal([true, false], _host.DispatchOverlaps);
        Assert.Equal(before.Unknown + 1, DispatchChainTally.OverlapsOrdered.Unknown);
    }

    // A V# without records reaches no bytes: every access through it is out of range. The dispatch that binds one is placed by
    // its other buffers, and the ones behind it are too.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ABufferWithoutRecordsOrdersNothing(bool written)
    {
        var before = DispatchChainTally.OverlapsOrdered;
        var none = BufferDescriptor(BufferA, 4, 0);
        DispatchMarked(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        DispatchMarked(2, [written ? Written : Read, Written], [none, BufferDescriptor(BufferB, 4, 16)]);
        DispatchMarked(3, [Written], [BufferDescriptor(BufferB + 0x100, 4, 16)]);
        // Its other buffer reads what the first dispatch wrote.
        DispatchMarked(4, [Read, Read], [none, BufferDescriptor(BufferA, 4, 16)]);

        Assert.Equal([true, true, true, false], _host.DispatchOverlaps);
        Assert.Equal(before.Unknown, DispatchChainTally.OverlapsOrdered.Unknown);
    }

    // A marked dispatch sampling an image beside one that wrote an image meets it only where their data does (the span
    // the request builders resolve); SHARPEMU_DISPATCH_OVERLAP_IMAGE_SPANS=0 makes any written image meet every other.
    [Theory]
    [InlineData(false, true, true)]
    [InlineData(true, true, false)]
    [InlineData(false, false, false)]
    public void AMarkedDispatchMeetsAnImageWrittenBesideItOnlyWhereTheirDataMeets(bool sameImage, bool spans, bool overlaps)
    {
        var saved = DispatchChain.OverlapImageSpans;
        DispatchChain.OverlapImageSpans = spans;
        try
        {
            const ulong written = 0x1_7000_0000;
            DispatchImage(1, written, store: true);
            DispatchImage(2, sameImage ? written : written + 0x100_0000, store: false);

            Assert.Equal([true, overlaps], _host.DispatchOverlaps);
        }
        finally
        {
            DispatchChain.OverlapImageSpans = saved;
        }
    }

    // Two marked dispatches storing to the same image, neither reading it (tile classes of one lighting pass), stay beside
    // each other; one that also loads the image it stores to is ordered after a store to it.
    [Theory]
    [InlineData(false, true, true)]
    [InlineData(true, true, false)]
    [InlineData(false, false, false)]
    public void MarkedStoresToOneImageThatNeitherReadsStayBesideEachOther(bool secondLoads, bool apart, bool overlaps)
    {
        var saved = DispatchChain.OverlapWritesApart;
        DispatchChain.OverlapWritesApart = apart;
        try
        {
            const ulong written = 0x1_7000_0000;
            DispatchImage(1, written, store: true);
            DispatchImage(2, written, store: true, load: secondLoads);

            Assert.Equal([true, overlaps], _host.DispatchOverlaps);
        }
        finally
        {
            DispatchChain.OverlapWritesApart = saved;
        }
    }

    // A leftover T# the texture builder rejects (its base layer lies outside the image) binds as null on the host:
    // the chain neither stops the GPU on it nor guesses its bytes, so the next dispatch is ordered after it (false),
    // where one after a valid descriptor for other bytes runs beside it (true).
    [Theory]
    [InlineData(0u, true)]
    [InlineData(4u, false)]
    public void AMarkedDispatchAfterAnImageWhoseDescriptorIsRejectedIsOrdered(uint baseArray, bool overlaps)
    {
        var saved = DispatchChain.OverlapImageSpans;
        DispatchChain.OverlapImageSpans = true;
        try
        {
            const ulong written = 0x1_7400_0000;
            DispatchImage(1, written, store: true, baseArray: baseArray);
            DispatchImage(2, written + 0x100_0000, store: false);

            Assert.Equal([true, overlaps], _host.DispatchOverlaps);
        }
        finally
        {
            DispatchChain.OverlapImageSpans = saved;
        }
    }

    private void DispatchImage(ulong submitId, ulong address, bool store, bool load = false, uint baseArray = 0)
    {
        var image = new ImageResource
        {
            Read = !store || load,
            ResourceClass = store ? SharpEmu.ShaderCompiler.Resources.ImageResourceClass.Storage : SharpEmu.ShaderCompiler.Resources.ImageResourceClass.Sampled,
            NumericClass = ImageNumericClass.Float,
            Dimension = ImageDimension.Dim2D,
            Written = store,
        };
        var program = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute,
            Images = [new ImageResourceInfo(store ? SharpEmu.Libs.Gpu.Rendering.ImageResourceClass.Storage : SharpEmu.Libs.Gpu.Rendering.ImageResourceClass.Sampled, store)],
            Resources = new SpecializedResourceInfo { Info = new ShaderResourceInfo { Images = [image] } },
        };
        var words = RegisterWords.Texture(address, GuestPixelFormat.Bits11_11_10Float, 256, 256, tile: GuestTileMode.RenderTarget, baseArray: baseArray);
        _pipelines.Compute = ComputeProgram(new ShaderStageResources(program, new ResourceSnapshot { Images = [words] }));
        _executor.Dispatch(submitId, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit);
    }

    // Two marked dispatches bumping the same counters, each through atomics alone, run beside each other as on the
    // console (SHARPEMU_DISPATCH_OVERLAP_ATOMICS_APART=0 orders them). A load of the counters after their atomics, or a
    // buffer the shader also loads or stores, is ordered either way.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void MarkedAtomicsOnTheSameBytesStayBesideEachOther(bool apart)
    {
        var saved = DispatchChain.OverlapAtomicsApart;
        DispatchChain.OverlapAtomicsApart = apart;
        try
        {
            DispatchMarked(1, [AtomicOnly], [BufferDescriptor(BufferA, 4, 16)]);
            DispatchMarked(2, [AtomicOnly], [BufferDescriptor(BufferA + 0x10, 4, 4)]);
            DispatchMarked(3, [Read], [BufferDescriptor(BufferA, 4, 16)]);
            DispatchMarked(4, [AtomicAndPlain], [BufferDescriptor(BufferB, 4, 16)]);
            DispatchMarked(5, [AtomicAndPlain], [BufferDescriptor(BufferB + 0x10, 4, 4)]);

            Assert.Equal([true, apart, false, true, false], _host.DispatchOverlaps);
        }
        finally
        {
            DispatchChain.OverlapAtomicsApart = saved;
        }
    }

    [Fact]
    public void AnUndeferredHostKeepsTheAccessBarrierAfterEveryDispatch()
    {
        _host.DeferBarriers = false;
        Dispatch(1, [Written], [BufferDescriptor(BufferA, 4, 16)]);
        Dispatch(2, [Written], [BufferDescriptor(BufferB, 4, 16)]);

        Assert.Equal(2, HazardBarriers);
        Assert.Equal(2, _host.Calls.Count(call => call == "access_barrier"));
    }

    // ABarrierIsNotDroppedOverWhatTheEmulatorOrders for the mark: the mark may not put the reader of a buffer beside a
    // dispatch that wrote it next to images or indirect arguments. Two writes of the same bytes stay beside each other there
    // too (OverlapWritesApart). The mark's rule is stricter than the chain's, which drops the barrier over images that are
    // only read (ImagesTheChainOnlyReadsDoNotKeepTheBarrier).
    [Theory]
    [InlineData("image", true)]
    [InlineData("arguments", true)]
    [InlineData("image", false)]
    [InlineData("arguments", false)]
    public void AMarkedDispatchBehindWhatTheEmulatorOrdersIsOrderedByItsBuffers(string earlier, bool reads)
    {
        LiveSwitches.OverlapBuffersApart.SetNow(1);
        const uint marked = 0x41 | RenderExecutor.DispatchMayOverlapBit;
        var a16 = BufferDescriptor(BufferA, 4, 16);
        if (earlier == "image")
        {
            _pipelines.Compute = ComputeProgram(new(Program(ShaderStageKind.Compute, buffers: [Written], images: [new ImageResourceInfo(ImageResourceClass.Sampled, false)]),
                new ResourceSnapshot { Buffers = [a16], Images = [[0x0012_3400, 0, 0, 0, 0, 0, 0, 0]] }));
            _executor.Dispatch(1, Banks(), 1, 1, 1, marked);
        }
        else
        {
            _pipelines.Compute = ComputeProgram(Stage(Program(ShaderStageKind.Compute, buffers: [Written]), buffers: [a16]));
            _executor.Dispatch(1, Banks(), 1, 1, 1, marked, indirectArgumentsAddress: BufferB + 0x1000);
        }

        DispatchMarked(2, [reads ? Read : Written, Written], [a16, BufferDescriptor(BufferB, 4, 16)]);
        // An ordered dispatch starts a new group, which has used neither: its buffers are left unordered again.
        DispatchMarked(3, [Read], [BufferDescriptor(BufferB, 4, 16)]);

        Assert.Equal(earlier == "image" ? 1 : 2, HazardBarriers);
        Assert.Equal([true, !reads, reads], _host.DispatchOverlaps);
    }

    // A pointer whose offset nothing bounds has the planner's 16 MiB for a range and reads anywhere in its 4 GiB window. A
    // write past the range is ordered against it, counted apart, and can be left unordered while the game runs.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AMarkedDispatchThatMeetsAPointersWindowPastItsRangeIsOrdered(bool pointerFirst)
    {
        LiveSwitches.OverlapBuffersApart.SetNow(1);
        var window = LiveSwitches.OverlapPointerWindow.Value;
        const ulong pointer = 0x3_0000_0000;
        void pair(ulong first, ulong written)
        {
            // No mark: a new group.
            Dispatch(first, [Read], [BufferDescriptor(BufferB, 4, 4)]);
            if (pointerFirst) DispatchWindowedPointer(first + 1, pointer);
            DispatchMarked(first + 2, [Written], [BufferDescriptor(written, 4, 16)]);
            if (!pointerFirst) DispatchWindowedPointer(first + 3, pointer);
        }

        try
        {
            LiveSwitches.OverlapPointerWindow.SetNow(1);
            pair(1, pointer + 0x480_0000);
            pair(5, pointer + 0xFFFF_FF00);
            pair(9, pointer + 0x1_0000_0100);
            pair(13, pointer - 0x100);
            LiveSwitches.OverlapPointerWindow.SetNow(0);
            pair(17, pointer + 0x480_0000);
            pair(21, pointer + 0x10_0000);
        }
        finally
        {
            LiveSwitches.OverlapPointerWindow.SetNow(window);
        }

        Assert.Equal([false, true, false, false, true, false, false, true, true, false, true, true, false, true, true, false, true, false], _host.DispatchOverlaps);
    }

    // The range the planner evaluates for a handle whose offset it cannot bound, in a program that keeps its pointers' reads
    // in one 4 GiB window each.
    private void DispatchWindowedPointer(ulong submitId, ulong address)
    {
        var program = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute, Hash = 0x0BAD_C0DE, UsesDeviceAddresses = true,
            DeviceAddressReadsWindowed = true, DeviceAddressWindowBytes = 1UL << 32,
        };
        _pipelines.Compute = ComputeProgram(new ShaderStageResources(program, new ResourceSnapshot
        {
            DeviceAddressRanges = [new DeviceAddressRange(0, address, DeviceAddressRangePlanner.MaxRangeBytes, Planned: true, Written: false)],
        }));
        _executor.Dispatch(submitId, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit);
    }
}
