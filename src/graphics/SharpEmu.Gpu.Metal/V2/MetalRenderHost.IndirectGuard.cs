// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Clamps the counts of indirect draws and dispatches only the GPU can read
/// (<see cref="IndirectArgumentGuard"/>, on the GPU).
/// </summary>
/// <remarks>
/// <para>
/// A record nothing wrote yet, or that a program filled with garbage, would otherwise draw billions of instances or
/// launch 2^32 groups, which hangs the GPU (the dispatch cap: MetalRenderHost.IndirectGroupCap.cs). The draw or dispatch
/// takes its counts from a slot the guard writes from the guest's record; the guest's record is never changed.
/// </para>
/// <para>
/// Draws: the guard is a point draw without rasterization in the draw's own render pass, one vertex per record, with a
/// vertex-to-vertex buffer barrier behind it (MetalRenderHost.RectangleRebase.cs has the same shape), so it never ends
/// the pass, whoever wrote the record. Its record list and vertex count are host memory read when the GPU runs it, so the
/// later indirect draws of the pass add their records to it and record nothing of their own. They may while no vertex
/// stage of the pass has stored to memory since: only such a store could have changed a record behind the guard (a pass
/// ends before a draw that reads what its fragment stages stored). Mesh pipelines and rectangle lists without indices
/// clamp in their launch kernel instead (MetalRenderHost.MeshIndirect.cs), from the guest's record.
/// </para>
/// <para>
/// Dispatches: the guard is a one-thread kernel on the dispatch's encoder, one group per record, ordered as the dispatch
/// would be; a concurrent encoder needs a barrier behind it. The later dispatches the stream lets run beside this one
/// add their records to the same guard, so they still overlap: none of the group writes their records (DispatchChain).
/// So do those the stream orders, as long as no dispatch or host work wrote their records since the guard
/// (DispatchChain.HoldsGuardedArguments, LiveSwitches.DispatchGuardsKept): a guard of their own would only add a pass and a
/// second barrier to each step.
/// </para>
/// </remarks>
internal sealed partial class MetalRenderHost
{
    // Records of one guard; its list and header take 6 KiB of ring. A guard that fills up in a row of dispatches that run
    // beside each other splits the row: the barrier behind the next one is for all of them.
    private const int GuardBatchRecords = 128;

    // The guard's own indirect arguments: a vertex count and MTLDrawPrimitivesIndirectArguments' other three words, or
    // three group counts.
    private const int GuardHeaderBytes = 16;
    private const int GuardRecordBytes = 48;

    // The guard draw's vertex buffer slot. No vertex program keeps state there across draws: ApplyGraphicsState binds the
    // vertex buffers again (_boundVertexBuffers) and the others bind it per draw.
    private const int DrawGuardSlot = 30;

    private const uint GuardKindDispatch = 0;
    private const uint GuardKindDrawIndexed = 1;
    private const uint GuardKindDraw = 2;
    private const uint GuardKindThreads = 3;

    private const string DrawGuardFunction = "sharpemu_guard_draws";
    private const string DispatchGuardFunction = "sharpemu_guard_dispatches";

    [StructLayout(LayoutKind.Sequential, Size = GuardRecordBytes)]
    private struct GuardRecord
    {
        public ulong Source;
        public ulong Slot;
        public uint Kind;
        public uint Limit0;
        public uint Limit1;
        public uint Limit2;
        public uint Axis0;
        public uint Axis1;
        public uint Axis2;
        public uint Program;
    }

    // The clamps are IndirectArgumentGuard's: GuardDispatchRecord, ClampDrawIndexed and GuardDrawRecord with a first
    // instance allowed (every Apple GPU takes one).
    private const string IndirectGuardSource = GroupCapSource + """


        struct sharpemu_guard_record
        {
            device const uint* source;
            device uint* slot;
            uint kind;
            uint limits[3];
            uint axes[3];
            uint program;
        };

        // The record of counts in threads: the group size takes the limits' place, and where the thread limits go the axes'.
        struct sharpemu_guard_threads
        {
            device const uint* source;
            device uint* slot;
            uint kind;
            uint local_size[3];
            device uint* limits;
            uint axes;
            uint program;
        };

        static void sharpemu_guard_draw(device const sharpemu_guard_record& record)
        {
            device const uint* source = record.source;
            device uint* slot = record.slot;
            const uint count = source[0];
            const uint instances = source[1];
            const uint first = source[2];
            slot[1] = instances > record.limits[1] ? 0u : instances;
            if (record.kind == 1u)
            {
                const bool in_range = first < record.limits[0];
                slot[0] = in_range ? min(count, record.limits[0] - first) : 0u;
                slot[2] = in_range ? first : 0u;
                slot[3] = source[3];
                slot[4] = source[4];
                return;
            }

            slot[0] = count > record.limits[0] ? 0u : count;
            slot[2] = first;
            slot[3] = source[3];
        }

        vertex void sharpemu_guard_draws(uint index [[vertex_id]], device const uchar* batch [[buffer(30)]])
        {
            sharpemu_guard_draw(reinterpret_cast<device const sharpemu_guard_record*>(batch + 16)[index]);
        }

        kernel void sharpemu_guard_dispatches(uint3 group [[threadgroup_position_in_grid]],
                                              device const uchar* batch [[buffer(0)]],
                                              device sharpemu_refused_groups& refused [[buffer(1)]])
        {
            device const sharpemu_guard_record& record = reinterpret_cast<device const sharpemu_guard_record*>(batch + 16)[group.x];
            if (record.kind == 3u)
            {
                device const sharpemu_guard_threads& counted = reinterpret_cast<device const sharpemu_guard_threads*>(batch + 16)[group.x];
                const uint3 threads = uint3(counted.source[0], counted.source[1], counted.source[2]);
                const uint3 size = max(uint3(counted.local_size[0], counted.local_size[1], counted.local_size[2]), 1u);
                const uint3 wanted = sharpemu_capped_groups(
                    select((threads - 1u) / size + 1u, uint3(0u), threads == 0u), reinterpret_cast<device const uint*>(batch)[3],
                    counted.program, refused);
                for (uint axis = 0u; axis < 3u; axis++)
                {
                    counted.slot[(counted.axes >> (axis * 2u)) & 3u] = wanted[axis];
                    if (counted.limits != nullptr)
                    {
                        counted.limits[axis] = threads[axis];
                    }
                }

                return;
            }

            const uint3 groups = sharpemu_capped_groups(
                uint3(record.source[0], record.source[1], record.source[2]), record.limits[0], record.program, refused);
            for (uint axis = 0u; axis < 3u; axis++)
            {
                record.slot[record.axes[axis]] = groups[axis];
            }
        }
        """;

    // One encoded guard and the records given to it so far. The GPU reads the list when it runs, after the submission
    // that holds it was committed; records are only added while its encoder is open.
    private unsafe struct GuardBatch
    {
        private byte* _contents;
        public int Count;

        // What Count's records may still be joined under: the render pass and its vertex stores, or the dispatch group.
        public long Scope;
        public long Stores;

        // _computeHostWork when a dispatch guard was recorded.
        public long HostWork;

        public void Open(Span<byte> contents)
        {
            contents[..GuardHeaderBytes].Clear();
            _contents = (byte*)Unsafe.AsPointer(ref MemoryMarshal.GetReference(contents));
            Count = 0;
        }

        public readonly bool Takes(int records) => _contents != null && Count + records <= GuardBatchRecords;

        public void Add(in GuardRecord record)
        {
            ((GuardRecord*)(_contents + GuardHeaderBytes))[Count++] = record;
            *(uint*)_contents = (uint)Count;
        }

        public readonly void SetHeader(uint second, uint third, uint fourth = 0)
        {
            ((uint*)_contents)[1] = second;
            ((uint*)_contents)[2] = third;
            ((uint*)_contents)[3] = fourth;
        }
    }

    // The draw between GuardIndirect[Indexed]Draw and its DrawIndirect calls.
    private struct DrawGuard
    {
        public BufferBinding Source;
        public BufferBinding Slots;
        public ulong SlotAddress;
        public int Records;
        public bool Indexed;
        public uint Bound;
        public long VertexStores;
        public bool Owed;
    }

    private nint _drawGuardPipeline;
    private nint _dispatchGuardPipeline;
    private DrawGuard _drawGuard;
    private uint[] _drawGuardOffsets = new uint[16];
    private GuardBatch _drawGuardBatch;
    private GuardBatch _dispatchGuardBatch;

    // Draws whose vertex stage stores to memory, counted when their bindings are committed.
    private long _vertexStoreDraws;

    // Counts the ordering points between dispatches of a compute encoder: one the stream orders after those before it,
    // and host work recorded between two of them.
    private long _dispatchGroup;

    // Counts the pipelines bound again in a compute encoder that had none: a new encoder, or host work in it.
    private long _computeHostWork;

    // What the recorder knows of the records written since the last guard, for the dispatch it records now.
    private IGuardedArguments? _guardedArguments;

    private long _drawGuardsRecorded;
    private long _drawGuardRecords;
    private long _dispatchGuardsRecorded;
    private long _dispatchGuardRecords;

    public bool GuardsIndirectArguments => true;

    public bool MayHoldGpuWrites(ulong address, ulong size) =>
        HasPendingGpuWrite(address, size) || _imageCache.HasStaleHtile(address, size);

    /// <summary>Guard draws and dispatches recorded and the records they clamp; reported and reset.</summary>
    internal string TakeIndirectGuardCounters() =>
        $"guard_draws={Interlocked.Exchange(ref _drawGuardsRecorded, 0)}/{Interlocked.Exchange(ref _drawGuardRecords, 0)} " +
        $"guard_dispatches={Interlocked.Exchange(ref _dispatchGuardsRecorded, 0)}/{Interlocked.Exchange(ref _dispatchGuardRecords, 0)} " +
        $"guard_refused={TakeRefusedGroups()}";

    /// <summary>Guard draws and dispatches recorded, and the records given to them, for tests.</summary>
    internal (long Draws, long DrawRecords, long Dispatches, long DispatchRecords) IndirectGuardCounts =>
        (Interlocked.Read(ref _drawGuardsRecorded), Interlocked.Read(ref _drawGuardRecords),
         Interlocked.Read(ref _dispatchGuardsRecorded), Interlocked.Read(ref _dispatchGuardRecords));

    public BufferBinding GuardIndirectIndexedDraw(BufferBinding arguments, uint boundIndexRange, ReadOnlySpan<uint> offsets) =>
        RequestDrawGuard(arguments, indexed: true, boundIndexRange, offsets);

    public BufferBinding GuardIndirectDraw(BufferBinding arguments) =>
        RequestDrawGuard(arguments, indexed: false, IndirectArgumentGuard.MaxAutoVertexCount, []);

    // The guard is recorded in whatever pass the draw ends up in, so a replayed draw takes it as any other does.
    public bool TryGuardIndirectDrawInScope(BufferBinding arguments, bool indexed, uint boundIndexRange, ReadOnlySpan<uint> offsets,
        out BufferBinding guarded)
    {
        guarded = indexed ? GuardIndirectIndexedDraw(arguments, boundIndexRange, offsets) : GuardIndirectDraw(arguments);
        return true;
    }

    // CommitBindings of a draw, after its guard was asked for: its own stores come after its record is read.
    private void NoteVertexStores(ReadOnlySpan<IPreparedBindings> stages)
    {
        foreach (var prepared in stages)
        {
            var program = ((MetalStageBindings)prepared).Program;
            if (StageIndexOf(program.Stage) != StageFragment &&
                (program.WritesAnyBuffer || program.WritesDeviceAddresses || program.WritesAnyStorageImage ||
                    program.CallRecordCallees.Count != 0))
            {
                _vertexStoreDraws++;
            }
        }
    }

    // Only the slots are made here; the guard is recorded with the draw (EncodeDrawGuard), once its pass is open.
    private BufferBinding RequestDrawGuard(BufferBinding arguments, bool indexed, uint bound, ReadOnlySpan<uint> offsets)
    {
        var records = Math.Max(offsets.Length, 1);
        if (arguments.Handle == 0 || records > GuardBatchRecords)
        {
            throw Fatal($"An indirect draw's arguments cannot be guarded: buffer=0x{arguments.Handle:X} records={records}.");
        }

        if (_drawGuardOffsets.Length < records)
        {
            _drawGuardOffsets = new uint[GuardBatchRecords];
        }

        _drawGuardOffsets[0] = 0;
        offsets.CopyTo(_drawGuardOffsets);
        for (var index = 0; index < records; index++)
        {
            if (((arguments.Offset + _drawGuardOffsets[index]) & 3) != 0)
            {
                throw Fatal($"An indirect draw's record is not dword aligned: offset=0x{arguments.Offset + _drawGuardOffsets[index]:X}.");
            }
        }

        var slots = _guestMemory.Allocate((ulong)records * IndirectArgumentGuard.SlotBytes, IndirectArgumentGuard.SlotBytes, out var contents);
        contents.Clear();
        _drawGuard = new DrawGuard
        {
            Source = arguments,
            Slots = new BufferBinding((ulong)slots.Buffer, slots.Offset),
            SlotAddress = slots.GpuAddress,
            Records = records,
            Indexed = indexed,
            Bound = bound,
            VertexStores = _vertexStoreDraws,
            Owed = true,
        };
        return _drawGuard.Slots;
    }

    // The record of the pending guard this slot stands for, or -1.
    private int GuardedRecord(BufferBinding slot)
    {
        ref readonly var guard = ref _drawGuard;
        if (guard.Records == 0 || slot.Handle != guard.Slots.Handle || slot.Offset < guard.Slots.Offset)
        {
            return -1;
        }

        var index = (slot.Offset - guard.Slots.Offset) / IndirectArgumentGuard.SlotBytes;
        return index < (ulong)guard.Records ? (int)index : -1;
    }

    // The guest's record behind a slot, for the launch kernel, which clamps on its own.
    private BufferBinding UnguardedRecord(BufferBinding arguments) =>
        GuardedRecord(arguments) is >= 0 and var index
            ? _drawGuard.Source with { Offset = _drawGuard.Source.Offset + _drawGuardOffsets[index] }
            : arguments;

    // Before ApplyGraphicsState of the draw, which puts back the pipeline and vertex buffer the guard draw replaces.
    private void EncodeDrawGuard(BufferBinding arguments, bool indexed)
    {
        if (_pendingGraphicsPipeline is { } entry && (entry.Mesh is not null || (entry.RectangleStates is not null && !indexed)))
        {
            return;
        }

        if (GuardedRecord(arguments) < 0)
        {
            throw Fatal($"An indirect draw reached the pass without guarded arguments: buffer=0x{arguments.Handle:X} offset=0x{arguments.Offset:X}.");
        }

        ref var guard = ref _drawGuard;
        if (!guard.Owed)
        {
            return;
        }

        guard.Owed = false;
        NameSubmissionResidents(_renderEncoder, DrawGuardStages, ResidentMarkGraphics);
        ref var batch = ref _drawGuardBatch;
        if (!GuardReadsLateRecords || batch.Scope != _renderPassSerial || batch.Stores != guard.VertexStores || !batch.Takes(guard.Records))
        {
            var list = _guestMemory.Allocate(GuardHeaderBytes + (GuardBatchRecords * GuardRecordBytes), 16, out var contents);
            batch.Open(contents);
            batch.SetHeader(1, 0);
            batch.Scope = _renderPassSerial;
            batch.Stores = guard.VertexStores;
            MetalNative.SendVoid(_renderEncoder, SelSetRenderPipelineState, DrawGuardPipeline());
            MetalNative.SendSetBuffer(_renderEncoder, SelSetVertexBuffer, list.Buffer, (nuint)list.Offset, DrawGuardSlot);
            MetalV2Native.SendDrawIndirect(_renderEncoder, SelDrawIndirect, Mtl.PrimitivePoint, list.Buffer, (nuint)list.Offset);
            MetalV2Native.SendMemoryBarrierStages(
                _renderEncoder, SelRenderMemoryBarrier, Mtl.BarrierScopeBuffers, Mtl.RenderStageVertex, Mtl.RenderStageVertex);
            _boundGraphicsPipeline = null;
            _boundRenderState = _drawGuardPipeline;
            _boundVertexBuffers[DrawGuardSlot - VertexBufferSlotBase] = -1;
            Interlocked.Increment(ref _drawGuardsRecorded);
        }

        var source = MetalNative.SendGpuAddress((nint)guard.Source.Handle, SelBufferGpuAddress) + guard.Source.Offset;
        for (var index = 0; index < guard.Records; index++)
        {
            batch.Add(new GuardRecord
            {
                Source = source + _drawGuardOffsets[index],
                Slot = guard.SlotAddress + ((ulong)index * IndirectArgumentGuard.SlotBytes),
                Kind = guard.Indexed ? GuardKindDrawIndexed : GuardKindDraw,
                Limit0 = guard.Bound,
                Limit1 = IndirectArgumentGuard.MaxInstanceCount,
            });
        }

        Interlocked.Add(ref _drawGuardRecords, guard.Records);
    }

    private const nuint DrawGuardStages = Mtl.RenderStageVertex | Mtl.RenderStageFragment;

    // A record added after the guard was recorded is read through its address: its buffer has to be resident for the whole
    // command buffer. Named per encoder (SHARPEMU_METAL_V2_RESIDENCY_SET=0), it is only from there on, and every draw
    // and dispatch records a guard of its own.
    private bool GuardReadsLateRecords =>
        _guestMemory.NamesWindowsPerCommandBuffer || _guestMemory.Residency == MetalGuestMemory.ResidencyMode.WholeSet;

    // The slot DispatchIndirect takes its group counts from. Called with the encoder the dispatch goes into, before its
    // pipeline and bindings are set and before OrderGuestDispatch.
    internal MetalGuestRange EncodeDispatchGuard(nint encoder, in MetalGuestRange record, ulong guestAddress,
        ReadOnlySpan<int> physicalAxisOfLogical, in ThreadCounts? threads = null)
    {
        if ((record.GpuAddress & 3) != 0)
        {
            throw Fatal($"An indirect dispatch's record is not dword aligned: address=0x{record.GpuAddress:X}.");
        }

        var slot = _guestMemory.Allocate(4 * sizeof(uint), 16, out var slotContents);
        slotContents.Clear();
        ReportRefusedGroups();
        NameSubmissionResidents(encoder, stages: 0, ResidentMarkCompute);
        ref var batch = ref _dispatchGuardBatch;
        var overlaps = _computeEncoderConcurrent && _nextDispatchMayOverlap;
        var arguments = _guardedArguments;
        _guardedArguments = null;
        // Host work left no pipeline bound: it may have written the record behind the guard.
        var joins = GuardReadsLateRecords && _boundComputePipeline != 0 && batch.Takes(1) &&
            ((overlaps && batch.Scope == _dispatchGroup) ||
             (LiveSwitches.DispatchGuardsKept.Value != 0 && batch.HostWork == _computeHostWork && arguments is not null &&
              arguments.HoldsGuardedArguments(guestAddress, 3 * sizeof(uint))));
        if (!joins)
        {
            if (_computeEncoderConcurrent && _computeBarrierPending && !overlaps)
            {
                MetalV2Native.SendMemoryBarrierScope(
                    encoder, SelComputeMemoryBarrier, Mtl.BarrierScopeBuffers | Mtl.BarrierScopeTextures);
                _computeBarrierPending = false;
            }

            var list = _guestMemory.Allocate(GuardHeaderBytes + (GuardBatchRecords * GuardRecordBytes), 16, out var contents);
            batch.Open(contents);
            batch.SetHeader(1, 1, IndirectGroupCap);
            // OrderGuestDispatch starts a group with a dispatch that may not overlap.
            batch.Scope = overlaps ? _dispatchGroup : _dispatchGroup + 1;
            batch.HostWork = _computeHostWork;
            if (!overlaps)
            {
                arguments?.NoteGuardPass();
            }

            MetalNative.SendVoid(encoder, SelSetComputePipelineState, DispatchGuardPipeline());
            _boundComputePipeline = _dispatchGuardPipeline;
            // The stage bindings set slots 0 and 1 again.
            MetalNative.SendSetBuffer(encoder, SelSetComputeBuffer, list.Buffer, (nuint)list.Offset, 0);
            BindRefusedGroups(encoder, 1);
            MetalV2Native.SendDispatchIndirect(
                encoder, SelDispatchIndirect, list.Buffer, (nuint)list.Offset, new MtlSize { Width = 1, Height = 1, Depth = 1 });
            if (_computeEncoderConcurrent)
            {
                MetalV2Native.SendMemoryBarrierScope(encoder, SelComputeMemoryBarrier, Mtl.BarrierScopeBuffers);
            }

            Interlocked.Increment(ref _dispatchGuardsRecorded);
        }

        if (threads is { } counted)
        {
            var limits = counted.Limits.IsValid ? counted.Limits.GpuAddress : 0;
            batch.Add(new GuardRecord
            {
                Source = record.GpuAddress,
                Slot = slot.GpuAddress,
                Kind = GuardKindThreads,
                Limit0 = counted.LocalX,
                Limit1 = counted.LocalY,
                Limit2 = counted.LocalZ,
                Axis0 = (uint)limits,
                Axis1 = (uint)(limits >> 32),
                Axis2 = (uint)(physicalAxisOfLogical[0] | (physicalAxisOfLogical[1] << 2) | (physicalAxisOfLogical[2] << 4)),
                Program = (uint)(_pendingComputePipeline?.VertexHash ?? 0),
            });
            Interlocked.Increment(ref _dispatchGuardRecords);
            return slot;
        }

        batch.Add(new GuardRecord
        {
            Source = record.GpuAddress,
            Slot = slot.GpuAddress,
            Kind = GuardKindDispatch,
            Limit0 = IndirectGroupCap,
            Axis0 = (uint)physicalAxisOfLogical[0],
            Axis1 = (uint)physicalAxisOfLogical[1],
            Axis2 = (uint)physicalAxisOfLogical[2],
            Program = (uint)(_pendingComputePipeline?.VertexHash ?? 0),
        });
        Interlocked.Increment(ref _dispatchGuardRecords);
        return slot;
    }

    private static readonly nint SelBufferGpuAddress = MetalNative.Selector("gpuAddress");

    private nint DrawGuardPipeline() =>
        _drawGuardPipeline != 0 ? _drawGuardPipeline : _drawGuardPipeline = BuildGuardPipeline(IndirectGuardSource, DrawGuardFunction, render: true);

    private nint DispatchGuardPipeline() =>
        _dispatchGuardPipeline != 0
            ? _dispatchGuardPipeline
            : _dispatchGuardPipeline = BuildGuardPipeline(IndirectGuardSource, DispatchGuardFunction, render: false);

    private nint BuildGuardPipeline(string source, string functionName, bool render)
    {
        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            var options = MetalNative.Send(
                MetalNative.Send(MetalNative.Class("MTLCompileOptions"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
            MetalNative.ApplyMslCompileOptions(options);
            nint error = 0;
            var library = MetalCompilerService.Send(
                _device, MetalNative.Selector("newLibraryWithSource:options:error:"), MetalNative.NsString(source), options, ref error);
            MetalNative.SendVoid(options, SelRelease);
            if (library == 0)
            {
                throw Fatal($"The indirect argument guard did not compile: {MetalNative.DescribeError(error)}.");
            }

            var function = MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString(functionName));
            MetalNative.SendVoid(library, SelRelease);
            if (function == 0)
            {
                throw Fatal($"The indirect argument guard function {functionName} is missing.");
            }

            error = 0;
            nint pipeline;
            if (render)
            {
                // No attachment and no rasterization: the state goes into any pass.
                var descriptor = MetalNative.Send(
                    MetalNative.Send(MetalNative.Class("MTLRenderPipelineDescriptor"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
                MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexFunction:"), function);
                MetalNative.SendVoidBool(descriptor, MetalNative.Selector("setRasterizationEnabled:"), false);
                pipeline = MetalCompilerService.Send(
                    _device, MetalNative.Selector("newRenderPipelineStateWithDescriptor:error:"), descriptor, ref error);
                MetalNative.SendVoid(descriptor, SelRelease);
            }
            else
            {
                pipeline = MetalCompilerService.Send(
                    _device, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), function, ref error);
            }

            MetalNative.SendVoid(function, SelRelease);
            return pipeline != 0
                ? pipeline
                : throw Fatal($"The indirect argument guard pipeline {functionName} did not build: {MetalNative.DescribeError(error)}.");
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }

    private void DisposeIndirectGuard()
    {
        if (_drawGuardPipeline != 0) MetalNative.SendVoid(_drawGuardPipeline, SelRelease);
        if (_dispatchGuardPipeline != 0) MetalNative.SendVoid(_dispatchGuardPipeline, SelRelease);
        _drawGuardPipeline = 0;
        _dispatchGuardPipeline = 0;
    }
}
