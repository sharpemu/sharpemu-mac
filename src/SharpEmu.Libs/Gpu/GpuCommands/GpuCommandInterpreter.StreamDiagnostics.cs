// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Libs.Gpu.GpuCommands;

public sealed partial class GpuCommandInterpreter
{
    // The SET_BASE packet that set each indirect arguments base, and the submission it ran in (diagnostics only: a base
    // set by another submission than the draw's names memory that submission's owner may since have unmapped or reused).
    private (ulong Packet, ulong Submit) _drawIndirectBaseSetBy;
    private (ulong Packet, ulong Submit) _dispatchIndirectBaseSetBy;

    private string DescribeIndirectBase(bool dispatch)
    {
        var (packet, submit) = dispatch ? _dispatchIndirectBaseSetBy : _drawIndirectBaseSetBy;
        return $"base=0x{(dispatch ? DispatchIndirectArgumentsBase : DrawIndirectArgumentsBase):X16} " +
            $"base_set_by=0x{packet:X16} base_set_in_submit={submit} submit={SubmitId} queue={QueueId}";
    }

    // Which buffer the packet is in: the top-level stream (depth 1) or a buffer it calls or chains to, innermost last.
    private string DescribeCursors()
    {
        if (_execution is not { IsEmpty: false } execution)
        {
            return " cursors=none";
        }

        var text = new System.Text.StringBuilder($" depth={execution.Depth} cursors=[");
        for (var index = 0; index < execution.Depth; index++)
        {
            var frame = execution.At(index);
            text.Append(index == 0 ? "" : ", ").Append(
                $"{DescribeCursorKind(execution, index)} 0x{frame.Address:X16}+{frame.DwordCount}dw@0x{frame.Offset:X5}");
        }

        return text.Append(']').ToString();
    }

    // The packet's dwords as the handler got them, and what guest memory holds there now. A word that changed proves the
    // guest rewrote the packet after the stream read it; equal words mean the guest wrote these bytes as they are.
    private string DescribePacketReread(ulong packetAddress, uint header, ReadOnlySpan<uint> payload)
    {
        if (payload.IsEmpty)
        {
            return string.Empty;
        }

        Span<uint> now = stackalloc uint[payload.Length + 1];
        var reread = _host.TryReadGuest(packetAddress, MemoryMarshal.AsBytes(now));
        var text = new System.Text.StringBuilder(" dwords=");
        var changed = 0;
        for (var index = 0; index <= payload.Length; index++)
        {
            var parsed = index == 0 ? header : payload[index - 1];
            text.Append(index == 0 ? "" : ",").Append($"{parsed:X8}");
            // The handler's header has bit 0 (the predicate bit) cleared.
            var current = index == 0 ? now[0] & ~1u : now[index];
            if (reread && current != parsed)
            {
                changed++;
                text.Append($"->{current:X8}");
            }
        }

        return text.Append(!reread ? " reread=unreadable" : changed == 0 ? " reread=same" : $" reread=changed({changed})").ToString();
    }

    private long _sliceStartTicks;

    // How much of a buffer the walk reads again for a fatal's report.
    private const uint LiveWalkDwords = 1u << 16;

    // What a stream fatal says about the command memory under the walk, for a stream that read one thing and would read
    // another now (a guest that records into a buffer it has submitted, or a write that patches a packet ahead):
    //   - where the failing packet's words came from: a block copied some milliseconds ago, or a read made for it;
    //   - how much of that block differs from memory now, and where. Four words in one packet are a patch; a run to
    //     the end of the block is a buffer being recorded again;
    //   - how long this slice has run (a draw that waited for a pipeline keeps a block that long);
    //   - whether memory from this packet on is a whole packet stream now, or where it stops being one.
    internal string DescribeCommandMemory()
    {
        if (_execution is not { IsEmpty: false } execution)
        {
            return string.Empty;
        }

        var depth = execution.Depth - 1;
        var cursor = execution.At(depth);
        if (cursor.Offset >= cursor.DwordCount)
        {
            return string.Empty;
        }

        var packetAddress = cursor.Address + ((ulong)cursor.Offset * sizeof(uint));
        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        var text = new System.Text.StringBuilder($"Command memory under the walk: packet=0x{packetAddress:X16}");
        var block = depth < _packetBlocks.Count ? _packetBlocks[depth] : null;
        if ((ServeRootFromCopy || !UsePacketBlocks) &&
            TrySubmittedWords(packetAddress, cursor.Remaining, 1, PacketBlockDwords, out var submitted))
        {
            // The walk reads these words from the copy made at submit; memory now may hold another recording.
            text.Append(System.Globalization.CultureInfo.InvariantCulture,
                $" words_from=submit_copy(0x{_submittedCommandAddress:X16}+{_submittedCommands.Length / sizeof(uint)}dw)");
            var live = new uint[submitted.Length];
            if (!_host.TryReadGuest(packetAddress, MemoryMarshal.AsBytes(live.AsSpan())))
            {
                text.Append(" memory_now=unreadable");
            }
            else
            {
                var changed = 0;
                var first = -1;
                for (var index = 0; index < submitted.Length; index++)
                {
                    if (live[index] != submitted[index])
                    {
                        changed++;
                        first = first < 0 ? index : first;
                    }
                }

                text.Append(changed == 0
                    ? $" memory_now=same({submitted.Length} dwords)"
                    : $" memory_now=changed({changed} of {submitted.Length} dwords, first 0x{packetAddress + ((ulong)first * sizeof(uint)):X16})");
            }
        }
        else if (block is { Count: > 0, Refused: false } && block.Slice == _packetBlockSlice && block.Writes == _packetBlockWrites &&
            packetAddress >= block.Address && packetAddress < block.End)
        {
            var age = System.Diagnostics.Stopwatch.GetElapsedTime(block.FilledTicks, now).TotalMilliseconds;
            text.Append(System.Globalization.CultureInfo.InvariantCulture,
                $" words_from=block(0x{block.Address:X16}+{block.Count}dw read {age:F1} ms ago)");
            var live = new uint[block.Count];
            if (!_host.TryReadGuest(block.Address, MemoryMarshal.AsBytes(live.AsSpan())))
            {
                text.Append(" block_now=unreadable");
            }
            else
            {
                var changed = 0;
                var first = -1;
                var last = -1;
                for (var index = 0; index < block.Count; index++)
                {
                    if (live[index] != block.Words[index])
                    {
                        changed++;
                        first = first < 0 ? index : first;
                        last = index;
                    }
                }

                text.Append(changed == 0
                    ? " block_now=same"
                    : $" block_now=changed({changed} of {block.Count} dwords, 0x{block.Address + ((ulong)first * sizeof(uint)):X16}.." +
                      $"0x{block.Address + ((ulong)last * sizeof(uint)):X16})");
            }
        }
        else
        {
            text.Append(" words_from=host");
        }

        text.Append(System.Globalization.CultureInfo.InvariantCulture,
            $" slice_ms={System.Diagnostics.Stopwatch.GetElapsedTime(_sliceStartTicks, now).TotalMilliseconds:F1}");
        return text.Append(DescribeLiveWalk(in cursor)).ToString();
    }

    // Walks the packet headers memory holds now, from the cursor to the end of its buffer.
    private string DescribeLiveWalk(in PacketCursor cursor)
    {
        var live = new uint[Math.Min(cursor.Remaining, LiveWalkDwords)];
        var start = cursor.Address + ((ulong)cursor.Offset * sizeof(uint));
        if (!_host.TryReadGuest(start, MemoryMarshal.AsBytes(live.AsSpan())))
        {
            return " live_walk=unreadable";
        }

        var (stop, packets, whole) = CommandStreamCheck.WalkHeaders(live, 0, cursor.Remaining);
        return whole
            ? $" live_walk={CommandStreamCheck.DescribeWhole(live.Length, packets, (uint)live.Length == cursor.Remaining)}"
            : $" live_walk=stops@0x{cursor.Offset + stop:X5}(header=0x{live[stop]:X8} after {packets} packets)" +
              CommandStreamCheck.DescribeZeros(live, stop, cursor.Remaining, cursor.Offset);
    }

    // The recorded GPU-side writes (SHARPEMU_GPU_WRITE_RING=1) over the 64 bytes from the packet the walk stopped at, the small
    // ones first: a range that a dispatch binds whole covers everything.
    private void DumpWritesOverWalk()
    {
        if (!SharpEmu.HLE.GpuWriteRing.Enabled || _execution is not { IsEmpty: false } execution)
        {
            return;
        }

        const ulong smallWriteBytes = 0x10000;
        var cursor = execution.At(execution.Depth - 1);
        var start = cursor.Address + ((ulong)cursor.Offset * sizeof(uint));
        var small = SharpEmu.HLE.GpuWriteRing.Describe(start, start + 64, byBacking: false, limit: 24, 0, smallWriteBytes);
        var large = SharpEmu.HLE.GpuWriteRing.Describe(start, start + 64, byBacking: false, limit: 16, smallWriteBytes, ulong.MaxValue);
        Console.Error.WriteLine($"[GPU][FATAL] Recorded GPU-side writes over 0x{start:X16}+0x40, newest first: small={small.Count} large={large.Count}");
        foreach (var line in small.Concat(large))
        {
            Console.Error.WriteLine($"\t{line}");
        }
    }

    private Exception IndirectInitiatorFatal(ulong packetAddress, uint opcode, uint drawInitiator, bool indexed, ReadOnlySpan<uint> payload)
    {
        DumpPacketTrace();
        var header = PacketHeader.Make((uint)payload.Length + 1, opcode);
        return _host.Fatal(
            $"The indirect draw initiator is not supported: initiator=0x{drawInitiator:X8} address=0x{packetAddress:X16}. " +
            $"indexed={indexed} {DescribeIndirectBase(dispatch: false)}{DescribeCursors()}{DescribePacketReread(packetAddress, header, payload)}");
    }

    // An indirect draw or dispatch reads its whole argument record as the packet executes.
    private void ReadIndirectArguments(ulong packetAddress, ulong argumentsAddress, uint drawIndex, bool dispatch, Span<uint> record)
    {
        var bytes = MemoryMarshal.AsBytes(record);
        RenderPhaseProfile.RecordCommandRead(RenderPhaseProfile.CommandReadKind.Operand32, bytes.Length);
        if (_host.TryReadGuestOperand(argumentsAddress, bytes))
        {
            return;
        }

        DumpPacketTrace();
        var argumentsBase = dispatch ? DispatchIndirectArgumentsBase : DrawIndirectArgumentsBase;
        throw _host.Fatal(
            $"The indirect {(dispatch ? "dispatch" : "draw")} arguments cannot be read: arguments=0x{argumentsAddress:X16} size={bytes.Length} " +
            $"offset=0x{argumentsAddress - argumentsBase:X} draw={drawIndex} {DescribeIndirectBase(dispatch)} address=0x{packetAddress:X16}." +
            $"{DescribeCursors()} {_host.DescribeGuestRead(argumentsAddress, (ulong)bytes.Length)}");
    }

    // The instance count an earlier indirect draw left in guest memory (InstanceCount), read at a later draw that needs
    // NUM_INSTANCES, possibly in a later submission: the fatal names the draw that left it, since its memory may have
    // been unmapped or reused since.
    private uint ReadDeferredInstanceCount()
    {
        Span<uint> count = stackalloc uint[1];
        var bytes = MemoryMarshal.AsBytes(count);
        RenderPhaseProfile.RecordCommandRead(RenderPhaseProfile.CommandReadKind.Operand32, bytes.Length);
        if (_host.TryReadGuestOperand(_deferredInstanceCountAddress, bytes))
        {
            return count[0];
        }

        DumpPacketTrace();
        throw _host.Fatal(
            $"The instance count an earlier indirect draw left cannot be read: address=0x{_deferredInstanceCountAddress:X16} " +
            $"left_by=0x{_deferredInstanceCountSetBy.Packet:X16} left_in_submit={_deferredInstanceCountSetBy.Submit} " +
            $"submit={SubmitId} queue={QueueId} packet=0x{_packetAddress:X16}.{DescribeCursors()} " +
            _host.DescribeGuestRead(_deferredInstanceCountAddress, sizeof(uint)));
    }

    private (ulong Packet, ulong Submit) _deferredInstanceCountSetBy;

    private void DeferInstanceCount(ulong address, ulong packetAddress)
    {
        _deferredInstanceCountAddress = address;
        _deferredInstanceCountSetBy = (packetAddress, SubmitId);
    }

    // Any other operand of a packet (a label, a predicate, a count) the stream cannot read.
    private Exception GuestReadFatal(ulong address, ulong size) =>
        _host.Fatal(
            $"The command stream cannot read guest memory: address=0x{address:X16} size={size} packet=0x{_packetAddress:X16}." +
            $"{DescribeCursors()} {_host.DescribeGuestRead(address, size)}");

    // Runs only on a fatal: the stream around the cursor, the cursor stack, and a re-read of
    // the packet the walk started from. Words that changed since that read prove a rewrite.
    private void ReportStreamContext(string reason)
    {
        _streamContextReportedPacket = _packetSerial + 1;
        var execution = _execution;
        if (execution is null || execution.IsEmpty)
        {
            Console.Error.WriteLine($"[GPU][FATAL] {reason}: no cursor is loaded (queue={QueueId}).");
            DumpPacketTrace();
            return;
        }

        var topIndex = execution.Depth - 1;
        var cursor = execution.At(topIndex);
        DumpUnknownPacket(cursor, cursor.Offset);
        DumpPacketTrace();

        var packetAddress = cursor.Address + ((ulong)cursor.Offset * sizeof(uint));
        Console.Error.WriteLine(
            $"[GPU][FATAL] {reason}: queue={QueueId} depth={execution.Depth} kind={DescribeCursorKind(execution, topIndex)} " +
            $"buffer=0x{cursor.Address:X16} dwords={cursor.DwordCount} offset=0x{cursor.Offset:X5} " +
            $"packet=0x{packetAddress:X16} ringChunkBase=0x{cursor.RingChunkBase:X16}");
        for (var index = 0; index <= topIndex; index++)
        {
            var frame = execution.At(index);
            Console.Error.WriteLine(
                $"\tcursor[{index}] kind={DescribeCursorKind(execution, index)} buffer=0x{frame.Address:X16} " +
                $"dwords={frame.DwordCount} offset=0x{frame.Offset:X5}");
        }

        if (topIndex >= _payloadScratchByDepth.Count)
        {
            return;
        }

        // The window read when the walk reached this packet is still in the depth's scratch.
        var scratch = _payloadScratchByDepth[topIndex];
        var header = scratch[0];
        var length = PacketHeader.Length(header);
        var covered = (int)Math.Min(Math.Min(length, PacketWindowDwords), cursor.Remaining);
        var reread = new uint[covered];
        if (!_host.TryReadGuest(packetAddress, MemoryMarshal.AsBytes(reread.AsSpan())))
        {
            Console.Error.WriteLine($"[GPU][FATAL] The packet cannot be re-read: address=0x{packetAddress:X16}.");
            return;
        }

        var changed = 0;
        var text = new System.Text.StringBuilder();
        for (var index = 0; index < covered; index++)
        {
            text.Append(index == 0 ? " " : ", ").Append($"{scratch[index]:X8}");
            if (scratch[index] != reread[index])
            {
                changed++;
                text.Append($"->{reread[index]:X8}");
            }
        }

        Console.Error.WriteLine(
            $"[GPU][FATAL] Packet as read: header=0x{header:X8} type={PacketHeader.PacketType(header)} " +
            $"opcode=0x{PacketHeader.Opcode(header):X2} length={length} payloadDwords={covered - 1} " +
            $"dwords={text}");
        Console.Error.WriteLine(
            changed == 0
                ? "[GPU][FATAL] Re-read matches: the words did not change under the worker."
                : $"[GPU][FATAL] The guest rewrote this packet while it was being read: {changed} of {covered} dwords changed.");
    }

    // SHARPEMU_GPU_CLOBBER_DIAG: the packet a stream-context report was printed for (serial
    // plus one, zero for none), and the register table the current packet pointed at.
    private ulong _streamContextReportedPacket;
    private ulong _clobberTablePacket;
    private ulong _clobberTableAddress;
    private uint _clobberTableCount;

    private void NoteClobberRegisterTable(ulong tableAddress, uint count)
    {
        _clobberTablePacket = _packetSerial + 1;
        _clobberTableAddress = tableAddress;
        _clobberTableCount = count;
    }

    /// <summary>
    /// SHARPEMU_GPU_CLOBBER_DIAG: what a late write into recycled command memory leaves
    /// behind, printed by the queue before a fatal ends the process. A submit-time table
    /// address that differs from the packet now, or a landed label at the packet's bytes,
    /// is the clobber; the same bad words at submit mean the guest wrote them.
    /// </summary>
    /// <summary>Where the walk stands (SHARPEMU_CP_HISTORY=reuse): the next packet of the innermost buffer, 0 when idle.</summary>
    internal ulong ReuseWalkPosition() =>
        _execution is { IsEmpty: false } execution
            ? execution.Top.Address + ((ulong)execution.Top.Offset * sizeof(uint))
            : 0;

    internal void ReportClobber(CommandSubmission submission, string queues)
    {
        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        var execution = _execution;
        var packetAddress = 0UL;
        var remaining = 0u;
        if (execution is { IsEmpty: false })
        {
            ref var top = ref execution.Top;
            packetAddress = top.Address + ((ulong)top.Offset * sizeof(uint));
            remaining = top.Remaining;
        }

        Console.Error.WriteLine(
            $"[GPU][CLOBBER] packet=0x{packetAddress:X16} queue={QueueId} submission={submission.SubmissionId} " +
            $"submitId={SubmitId} enqueueAgeMs={GpuClobberDiagnostics.AgeMilliseconds(submission.EnqueuedTicks, now)} " +
            $"dcb=0x{submission.Address:X16} dcbDwords={submission.DwordCount} depth={execution?.Depth ?? 0}");
        Console.Error.WriteLine($"[GPU][CLOBBER] queues {queues}");
        if (_streamContextReportedPacket != _packetSerial + 1)
        {
            ReportStreamContext("Clobber report");
        }

        if (packetAddress == 0)
        {
            return;
        }

        var covered = (int)Math.Min(PacketWindowDwords, Math.Max(remaining, 1u));
        Span<uint> words = stackalloc uint[(int)PacketWindowDwords];
        if (_host.TryReadGuest(packetAddress, MemoryMarshal.AsBytes(words[..covered])))
        {
            var length = (int)Math.Min(Math.Max(PacketHeader.Length(words[0]), 1u), (uint)covered);
            var text = new System.Text.StringBuilder();
            for (var index = 0; index < length; index++)
            {
                text.Append(index == 0 ? "" : ",").Append($"{words[index]:X8}");
            }

            Console.Error.WriteLine(
                $"[GPU][CLOBBER] reread packet=0x{packetAddress:X16} header=0x{words[0]:X8} " +
                $"opcode=0x{PacketHeader.Opcode(words[0]):X2} length={PacketHeader.Length(words[0])} dwords={text}");
        }
        else
        {
            Console.Error.WriteLine($"[GPU][CLOBBER] reread packet=0x{packetAddress:X16} unreadable=1");
        }

        var tables = GpuClobberDiagnostics.FindSubmittedTables(packetAddress, 4);
        if (tables.Count == 0)
        {
            Console.Error.WriteLine($"[GPU][CLOBBER] submitTable packet=0x{packetAddress:X16} recorded=0");
        }

        foreach (var table in tables)
        {
            Console.Error.WriteLine(
                $"[GPU][CLOBBER] submitTable packet=0x{packetAddress:X16} table=0x{table.TableAddress:X16} " +
                $"count={table.Count} register=0x{table.Register:X4} ageMs={GpuClobberDiagnostics.AgeMilliseconds(table.Ticks, now)}");
        }

        var parseTable = _clobberTablePacket == _packetSerial + 1;
        if (parseTable)
        {
            Console.Error.WriteLine(
                $"[GPU][CLOBBER] parseTable packet=0x{packetAddress:X16} table=0x{_clobberTableAddress:X16} count={_clobberTableCount}");
        }

        const ulong Margin = 64;
        var packetBytes = (ulong)covered * sizeof(uint);
        ReportClobberHistory("packet", packetAddress, packetAddress >= Margin ? packetAddress - Margin : 0, packetBytes + 2 * Margin, now);
        if (parseTable && _clobberTableAddress != 0)
        {
            var tableBytes = Math.Min((ulong)_clobberTableCount * 2 * sizeof(uint), 4096UL);
            ReportClobberHistory("table", _clobberTableAddress,
                _clobberTableAddress >= Margin ? _clobberTableAddress - Margin : 0, tableBytes + 2 * Margin, now);
        }
    }

    private static void ReportClobberHistory(string near, ulong origin, ulong address, ulong size, long now)
    {
        const int Limit = 32;
        var entries = CommandProcessorWriteHistory.Find(address, size);
        Console.Error.WriteLine(
            $"[GPU][CLOBBER] history near={near} origin=0x{origin:X16} from=0x{address:X16} bytes={size} " +
            $"entries={entries.Count} shown={Math.Min(entries.Count, Limit)}");
        for (var index = Math.Max(0, entries.Count - Limit); index < entries.Count; index++)
        {
            var entry = entries[index];
            var delta = (long)(entry.Address - origin);
            Console.Error.WriteLine(
                $"[GPU][CLOBBER] history near={near} ageMs={GpuClobberDiagnostics.AgeMilliseconds(entry.Ticks, now)} " +
                $"queue={entry.QueueId} address=0x{entry.Address:X16} delta={(delta < 0 ? "-" : "+")}0x{Math.Abs(delta):X} " +
                $"size={entry.Size} value=0x{entry.Value:X16} kind={entry.Kind} deferred={(entry.Deferred ? 1 : 0)}");
        }
    }

    private static string DescribeCursorKind(PacketCursorStack execution, int index)
    {
        if (execution.At(index).FollowedChunkAdvance)
        {
            return "followed-ring-chunk";
        }

        return index == 0 ? "top-level-dcb" : "indirect-buffer";
    }

    private Exception FatalUnknownEvent(uint eventType, uint eventIndex)
    {
        ReportStreamContext("Unknown event");
        return _host.Fatal($"The event type is unknown: type=0x{eventType:X8} index=0x{eventIndex:X8}.");
    }
}
