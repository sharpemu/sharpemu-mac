// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers;
using System.Globalization;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands.Packets;

namespace SharpEmu.Libs.Gpu.GpuCommands;

/// <summary>Which half of the command processor the packets since the last call made wait for earlier work.</summary>
internal enum CallReadOrder : byte
{
    None,

    // The micro engine, which executes the packets. The parser in front of it goes on fetching.
    MicroEngine,

    // The prefetch parser, which fetches the packets, the buffers they call and their indirect arguments.
    Parser,
}

// Which calls and chains are read behind the work before them (GpuCommandInterpreter.cs, ReadBehindEarlierWork).
//
// The graphics command processor is two engines. The prefetch parser fetches packets and the buffers they call; the micro engine
// executes them behind it. A wait, an acquire, a partial flush or a write holds the engine it names, by default the micro engine,
// while the parser runs on into the next buffer. A guest that has the GPU write a buffer it then calls has to stop the parser: with
// PFP_SYNC_ME (sceAgcDcbStallCommandBufferParser), or a wait that names the parser. Behind anything else the buffer may have been
// fetched before the write, so no guest can count on what the write left.
//
// SHARPEMU_CALL_READ_BEHIND=parser reads a call behind earlier work only behind a packet that holds the parser. =any does behind
// one that holds either engine: an open-world title chains ~150 buffers a frame, nearly each behind a wait of the micro engine, and
// the host ran everything it had queued before every one of them, so the thread that walks the packets and the one that records
// their work took turns. =verify does as =any and compares the buffer with what =parser would have read. The compute queues have one
// engine for both, and stay with =any. A write with a known range, recorded or queued, is waited for in every mode.
public sealed partial class GpuCommandInterpreter
{
    internal const int CallReadBehindAny = 0;
    internal const int CallReadBehindParser = 1;
    internal const int CallReadBehindVerify = 2;
    internal const int CallReadBehindAll = 3;

    private const int MaxCallReadReports = 8;
    private const int MaxVerifiedCallBytes = 1 << 18;

    private static readonly string[] CallOrderKindNames =
        ["pfp_sync", "wait_me", "wait_pfp", "acquire_me", "acquire_pfp", "event", "write_me", "write_pfp", "dma_me", "dma_pfp", "other"];

    private static readonly long[] _callOrderKinds = new long[CallOrderKindNames.Length];
    private static readonly long[] _callOrders = new long[3];
    private static long _computeCalls, _callsLeftUnordered, _callsVerified, _callsDiffered;
    private static int _callReadReports;

    // Set by a packet that orders earlier work before one of the engines; cleared by the read behind that work. Kept across
    // submissions: an ordering packet at the end of one submission still covers a call at the start of the next.
    private CallReadOrder _callReadOrder = CallReadOrder.Parser;

    // The kinds of ordering packets since the last call, for the report.
    private uint _callOrderKindsSeen;

    /// <summary>Tests: the rule in place of the switch's (which every interpreter of the process shares).</summary>
    internal int? CallReadBehindForTest { get; set; }

    /// <summary>Tests: the calls verify compared, and those that differed.</summary>
    internal (int Compared, int Differed) CallsCompared { get; private set; }

    private void NoteCallReadOrder(uint opcode, uint header, ReadOnlySpan<uint> payload)
    {
        var (order, kind) = CallReadOrderOf(opcode, header, payload);
        if (order != CallReadOrder.None)
        {
            _callOrderKindsSeen |= 1u << kind;
            _callReadOrder = order > _callReadOrder ? order : _callReadOrder;
        }
    }

    /// <summary>The engine the packet makes wait for work before it, and its index among the kinds that are counted.</summary>
    internal static (CallReadOrder Order, int Kind) CallReadOrderOf(uint opcode, uint header, ReadOnlySpan<uint> payload)
    {
        if (LeavesCallReadUnordered(opcode, header))
        {
            return (CallReadOrder.None, 0);
        }

        var first = payload.IsEmpty ? 0 : payload[0];
        switch (opcode)
        {
            case PacketOpcode.PfpSyncMe:
                return (CallReadOrder.Parser, 0);
            case PacketOpcode.WaitRegisterMemory or PacketOpcode.WaitRegisterMemory64:
                return Of(1, WaitNamesParser(first, opcode == PacketOpcode.WaitRegisterMemory64));
            case PacketOpcode.AcquireMemory or PacketOpcode.SurfaceSync:
                return Of(3, first >> 31 == 0);
            case PacketOpcode.EventWrite:
                return (CallReadOrder.MicroEngine, 5);
            case PacketOpcode.WriteData or PacketOpcode.CopyData:
                return Of(6, first >> 30 != 0);
            case PacketOpcode.DmaData:
                return Of(8, (first & 1) != 0);
            case PacketOpcode.Nop:
                // As the library wraps them (GpuCommandInterpreter.Adaptations.cs).
                switch (PacketHeader.CustomCode(header))
                {
                    case PacketCustomCode.WaitMemory32 when payload.Length >= 5:
                        return Of(1, WaitNamesParser(payload[payload.Length == 5 ? 3 : 4], is64Bit: false));
                    case PacketCustomCode.WaitMemory64 when payload.Length >= 8:
                        return Of(1, WaitNamesParser(payload[6], is64Bit: true));
                    case PacketCustomCode.AcquireMemory:
                        return Of(3, first >> 31 == 0);
                    case PacketCustomCode.WriteData:
                        return Of(6, (first & 1) != 0);
                    case PacketCustomCode.DmaData when payload.Length == 7:
                        return Of(8, (payload[1] & 1) != 0);
                }

                break;
        }

        // What is not known to leave the parser alone holds it.
        return (CallReadOrder.Parser, CallOrderKindNames.Length - 1);

        static (CallReadOrder, int) Of(int kind, bool parser) =>
            parser ? (CallReadOrder.Parser, kind + 1) : (CallReadOrder.MicroEngine, kind);

        // The operation's low bits are the packet's engine: 0 the micro engine, 1 the parser.
        static bool WaitNamesParser(uint control, bool is64Bit) => (WaitOperation.Decode(control, is64Bit) & (is64Bit ? 1u : 3u)) != 0;
    }

    // The read names the whole buffer, so a host that waits for that work brings all of it in at once.
    private void ReadBehindEarlierWork(ulong address, uint dwordCount)
    {
        var order = _callReadOrder;
        NoteCall(order);
        var mode = CallReadBehindForTest ?? LiveSwitches.CallReadBehind.Value;
        if (order == CallReadOrder.None && mode != CallReadBehindAll)
        {
            return;
        }

        var span = CommandSpan(address, BufferEnd(address, dwordCount));
        byte[]? early = null;
        var earlyBytes = 0;
        if (order == CallReadOrder.MicroEngine && !IsComputeQueue)
        {
            if (mode == CallReadBehindParser)
            {
                // The work before it stays before a later call that a packet does hold the parser for.
                Interlocked.Increment(ref _callsLeftUnordered);
                return;
            }

            if (mode == CallReadBehindVerify)
            {
                early = ArrayPool<byte>.Shared.Rent(MaxVerifiedCallBytes);
                earlyBytes = (int)Math.Min(span, MaxVerifiedCallBytes);
                if (!_host.TryReadCommandSpan(address, early.AsSpan(0, earlyBytes), span, operand: false))
                {
                    earlyBytes = 0;
                }
            }
        }

        _callReadOrder = CallReadOrder.None;
        Span<byte> first = stackalloc byte[sizeof(uint)];
        _ = mode == CallReadBehindAll
            ? _host.TryReadCommandSpan(address, first, span, operand: true)
            : _host.TryReadCalledCommands(address, first, span, (ulong)dwordCount * sizeof(uint));
        if (early is not null)
        {
            CompareCall(address, early.AsSpan(0, earlyBytes), span);
            ArrayPool<byte>.Shared.Return(early);
        }
    }

    // What the parser would have fetched against what the work before the call left.
    private void CompareCall(ulong address, ReadOnlySpan<byte> early, ulong span)
    {
        if (early.IsEmpty)
        {
            return;
        }

        var late = ArrayPool<byte>.Shared.Rent(early.Length);
        try
        {
            var now = late.AsSpan(0, early.Length);
            if (!_host.TryReadCommandSpan(address, now, span, operand: false))
            {
                return;
            }

            Interlocked.Increment(ref _callsVerified);
            var same = early.CommonPrefixLength(now);
            CallsCompared = (CallsCompared.Compared + 1, CallsCompared.Differed + (same == early.Length ? 0 : 1));
            if (same == early.Length)
            {
                return;
            }

            Interlocked.Increment(ref _callsDiffered);
            if (Interlocked.Increment(ref _callReadReports) <= MaxCallReadReports)
            {
                var at = same & ~3;
                var bytes = Math.Min(16, early.Length - at);
                Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"[LOADER][WARN] command_stream.call_read_differed queue={QueueId} buffer=0x{address:X16} bytes=0x{early.Length:X} at=0x{at:X} ") +
                    $"before={Convert.ToHexString(early.Slice(at, bytes))} after={Convert.ToHexString(now.Slice(at, bytes))}: work before the call, " +
                    "or the guest's CPU, wrote a buffer that no packet makes the parser wait for.");
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(late);
        }
    }

    private void NoteCall(CallReadOrder order)
    {
        var seen = _callOrderKindsSeen;
        _callOrderKindsSeen = 0;
        if (IsComputeQueue)
        {
            Interlocked.Increment(ref _computeCalls);
            return;
        }

        Interlocked.Increment(ref _callOrders[(int)order]);
        for (; seen != 0; seen &= seen - 1)
        {
            Interlocked.Increment(ref _callOrderKinds[System.Numerics.BitOperations.TrailingZeroCount(seen)]);
        }
    }

    /// <summary>
    /// The graphics queue's calls since the last report by the engine that waited before them, those left unordered for it, and in
    /// front of how many each kind of ordering packet stood; the compute queues' calls; and what verify compared.
    /// </summary>
    public static string TakeCallReadOrders()
    {
        var kinds = new List<string>();
        for (var kind = 0; kind < _callOrderKinds.Length; kind++)
        {
            if (Interlocked.Exchange(ref _callOrderKinds[kind], 0) is not 0 and var count)
            {
                kinds.Add(string.Create(CultureInfo.InvariantCulture, $"{CallOrderKindNames[kind]}:{count}"));
            }
        }

        return string.Create(CultureInfo.InvariantCulture,
            $"call_order=[none:{Interlocked.Exchange(ref _callOrders[0], 0)},me:{Interlocked.Exchange(ref _callOrders[1], 0)}," +
            $"parser:{Interlocked.Exchange(ref _callOrders[2], 0)},left:{Interlocked.Exchange(ref _callsLeftUnordered, 0)}," +
            $"compute:{Interlocked.Exchange(ref _computeCalls, 0)},verified:{Interlocked.Exchange(ref _callsVerified, 0)}," +
            $"differed:{Interlocked.Exchange(ref _callsDiffered, 0)},behind=({string.Join(',', kinds)})]");
    }
}
