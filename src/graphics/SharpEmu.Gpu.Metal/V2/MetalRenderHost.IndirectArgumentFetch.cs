// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The command processor's fetch of indirect arguments (upstream #1210/#1223, IndirectArgumentWindow): an indirect
/// packet's record is fetched when the packet is interpreted, and when the packet's OWN shader then overwrites the
/// record, a later indirect packet over the same record before any synchronisation reads the operand the first one
/// fetched, not the new bytes. The shared interpreter keeps that operand (ResolvedDispatch.FetchedArguments); this host
/// takes part by giving the window its tracker, answering which records GPU work may still write (those are read when
/// they execute, as before) and dispatching a kept operand's counts as the counts actually used.
/// <para>
/// Metal's guest memory is the record's backing (no buffer copy), so <see cref="ICommandStreamHost.TryReadIndirectBacking"/>
/// reads it in place: a CPU store to a kept record between the packets changes it and ends the kept operand, as a write
/// fault does on upstream. The GPU's own stores land there too, so a kept operand whose overwrite has already run on the
/// GPU when the later packet is fetched (no synchronisation between, yet a commit and the GPU's run between two packets)
/// is dropped and that packet reads its record when it executes, the behaviour before this port.
/// </para>
/// <para>SHARPEMU_METAL_V2_INDIRECT_FETCH=0 turns the window off (every record read when its packet executes).</para>
/// </summary>
internal sealed partial class MetalRenderHost
{
    internal static readonly bool IndirectArgumentFetchEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_INDIRECT_FETCH") != "0";

    private readonly IndirectArgumentWrites? _indirectArgumentWrites = IndirectArgumentFetchEnabled ? new() : null;

    private long _fetchedArgumentDispatches;

    /// <summary>Indirect dispatches that ran the operand the command processor kept for their record (FetchedArguments).</summary>
    internal long FetchedArgumentDispatches => Interlocked.Read(ref _fetchedArgumentDispatches);

    IndirectArgumentWrites? ICommandStreamHost.IndirectArgumentWrites => _indirectArgumentWrites;

    bool ICommandStreamHost.TryReadIndirectBacking(ulong address, Span<byte> bytes) => _memory.TryRead(address, bytes);

    private long _indirectSettleWaits;

    // A packet fetches a record the window already holds again (IndirectArgumentWindow.Fetch): the whole draws and
    // dispatches queued since its first fetch are recorded first, the only point where the command thread waits for them.
    bool ICommandStreamHost.SettleDeferredWork()
    {
        if (OnCommandThread)
        {
            if (!_commandThread!.HasWork)
            {
                return false;
            }

            Interlocked.Increment(ref _indirectSettleWaits);
            _commandThread.RunQueued();
            return true;
        }

        if (_translation is { HasPendingDraws: true, IsDraining: false } translation)
        {
            Interlocked.Increment(ref _indirectSettleWaits);
            translation.DrainPendingDraws();
            return true;
        }

        return false;
    }

    // The PERF line's count of those waits since the last line.
    private long TakeIndirectSettleWaits() => Interlocked.Exchange(ref _indirectSettleWaits, 0);

    // A record GPU work may still write is read when its packet executes: keeping its operand would mean waiting for that
    // work here. The same owners a command-thread read of command memory goes to the worker for (ReadOnCommandThread),
    // and the writes of records the executor made that have not been recorded yet. Work the worker holds unrecorded is not
    // in this answer: the window gets its writes when it is recorded, in stream order, before a held record is fetched
    // again (SettleDeferredWork). That is not enough for a register or ticket table captured at submit, and GPU stores that
    // already landed leave no trace here, so HasGpuWrittenCommandData keeps its default (true: tables are read again).
    bool ICommandStreamHost.HasGpuWrittenIndirectArguments(ulong address, ulong size)
    {
        if (size == 0)
        {
            return false;
        }

        if (_translation is { } translation)
        {
            if (translation.HasPendingRecordedWrite(address, size))
            {
                return true;
            }

            if (OnCommandThread)
            {
                if (_commandThread!.HoldsPendingRange(address, size))
                {
                    return true;
                }
            }
            else if (translation is { HasPendingDraws: true, IsDraining: false } && translation.PendingWorkMayWrite(address, size))
            {
                return true;
            }
        }

        return IsOwnedConcurrent(ConcurrentQuery.Word, address, size) || _imageCache.HasStaleHtile(address, size);
    }

    public IIndirectDispatchArguments PrepareFetchedDispatchArguments(byte[] words)
    {
        if (words.Length < 3 * sizeof(uint))
        {
            throw Fatal($"A fetched indirect dispatch operand holds {words.Length} bytes; it needs three group counts.");
        }

        var groups = MemoryMarshal.Cast<byte, uint>(words.AsSpan(0, 3 * sizeof(uint)));
        return new FetchedDispatchArguments(groups[0], groups[1], groups[2]);
    }

    // The recorder hands a kept operand here (RenderRecorder.TryDispatchIndirect): its counts are known, so they are
    // dispatched directly, placed on the physical axes as a direct dispatch's are. A zero axis dispatches nothing, as an
    // indirect dispatch of that record would.
    public bool TryDispatchIndirect(IIndirectDispatchArguments arguments, ReadOnlySpan<int> physicalAxisOfLogical)
    {
        if (arguments is not FetchedDispatchArguments fetched)
        {
            throw Fatal($"The Metal host was handed indirect dispatch arguments it did not prepare: {arguments.GetType().Name}.");
        }

        Span<uint> logical = [fetched.X, fetched.Y, fetched.Z];
        Span<uint> physical = stackalloc uint[3];
        for (var axis = 0; axis < 3; axis++)
        {
            physical[physicalAxisOfLogical.Length == 3 ? physicalAxisOfLogical[axis] : axis] = logical[axis];
        }

        Interlocked.Increment(ref _fetchedArgumentDispatches);
        if (physical[0] != 0 && physical[1] != 0 && physical[2] != 0)
        {
            Dispatch(physical[0], physical[1], physical[2]);
        }

        return true;
    }

    private sealed class FetchedDispatchArguments(uint x, uint y, uint z) : IIndirectDispatchArguments
    {
        public readonly uint X = x;
        public readonly uint Y = y;
        public readonly uint Z = z;

        // The counts live here, not in a guest buffer an owner change could move.
        public void Rebind()
        {
        }

        public void Dispose()
        {
        }
    }
}
