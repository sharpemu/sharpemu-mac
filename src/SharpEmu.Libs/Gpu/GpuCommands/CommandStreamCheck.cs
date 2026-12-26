// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Libs.Gpu.GpuCommands;

/// <summary>
/// Whether the buffers a submission reaches are whole packet streams, looked at when the guest submits them and again when
/// a stream fatal ends the process (SHARPEMU_STREAM_CHECK=1). A hole that is there at submit was left by the guest or by one
/// of the packet builders; one that is not was made while the worker was on its way to it. Diagnostics only: the check reads
/// every buffer of every submission.
/// </summary>
public static class CommandStreamCheck
{
    public static readonly bool Enabled = Environment.GetEnvironmentVariable("SHARPEMU_STREAM_CHECK") == "1";

    private const int MaxBuffers = 1024;
    private const uint MaxBufferDwords = 1u << 20;

    /// <summary>The packets from an index on: where the headers stop being ones, after how many, and whether they never did.</summary>
    /// <param name="remaining">The dwords from <paramref name="words"/>'s start to the end of the buffer, which may lie behind them.</param>
    internal static (uint Stop, int Packets, bool Whole) WalkHeaders(ReadOnlySpan<uint> words, uint index, uint remaining,
        Action<uint>? visit = null)
    {
        var packets = 0;
        while (index < (uint)words.Length)
        {
            var header = words[(int)index];
            if (header == PacketHeader.FillerHeader)
            {
                index++;
                continue;
            }

            var length = PacketHeader.PacketType(header) == 3 ? PacketHeader.Length(header) : 0;
            if (length == 0 || length > remaining - index)
            {
                return (index, packets, false);
            }

            if (length > (uint)words.Length - index)
            {
                break;
            }

            visit?.Invoke(index);
            index += length;
            packets++;
        }

        return (index, packets, true);
    }

    /// <summary>
    /// "whole(...)" when the buffer and every buffer its jumps and calls lead to are packets to their ends, else where the
    /// first one stops being so. Conditional branches are not followed.
    /// </summary>
    /// <param name="submitting">On the thread that submits: the bytes as they are. The host's own read waits for the GPU and
    /// commits what is recorded to do so, which only the worker may.</param>
    internal static string Describe(ICommandStreamHost host, ulong address, uint dwordCount, bool submitting)
    {
        var pending = new Queue<(ulong Address, uint Dwords)>();
        var seen = new HashSet<(ulong Address, uint Dwords)>();
        var total = 0UL;
        Add(address, dwordCount);
        while (pending.TryDequeue(out var buffer))
        {
            if (buffer.Dwords > MaxBufferDwords)
            {
                return $"unchecked(buffer=0x{buffer.Address:X16}+{buffer.Dwords}dw is too long)";
            }

            var words = new uint[buffer.Dwords];
            var bytes = MemoryMarshal.AsBytes(words.AsSpan());
            if (!(submitting ? host.Memory.TryRead(buffer.Address, bytes) : host.TryReadGuest(buffer.Address, bytes)))
            {
                return $"unreadable(buffer=0x{buffer.Address:X16}+{buffer.Dwords}dw)";
            }

            total += buffer.Dwords;
            var (stop, packets, whole) = WalkHeaders(words, 0, buffer.Dwords, index =>
            {
                if (words[index] == PacketHeader.Make(4, PacketOpcode.IndirectBuffer))
                {
                    Add(words[index + 1] | ((ulong)(words[index + 2] & 0xFFFFu) << 32), words[index + 3] & 0xFFFFFu);
                }
            });
            if (!whole)
            {
                return $"hole@0x{buffer.Address + ((ulong)stop * sizeof(uint)):X16}(buffer=0x{buffer.Address:X16}+{buffer.Dwords}dw " +
                    $"offset=0x{stop:X5} header=0x{words[stop]:X8} after {packets} packets{DescribeZeros(words, stop, buffer.Dwords)})";
            }
        }

        return $"whole(buffers={seen.Count} dwords={total})";

        void Add(ulong target, uint dwords)
        {
            if (target != 0 && dwords != 0 && seen.Count < MaxBuffers && seen.Add((target, dwords)))
            {
                pending.Enqueue((target, dwords));
            }
        }
    }

    /// <summary>
    /// For headers that stop at a zero: how many zeros there are, and whether packets go on behind them. A hole in a stream is
    /// a packet nobody wrote or a wipe, zeros to the end a stream cut short. Empty for any other word.
    /// </summary>
    internal static string DescribeZeros(ReadOnlySpan<uint> words, uint stop, uint remaining, uint firstOffset = 0)
    {
        if (words[(int)stop] != 0)
        {
            return string.Empty;
        }

        var next = stop;
        while (next < (uint)words.Length && words[(int)next] == 0)
        {
            next++;
        }

        var text = $" zeros={next - stop}dw";
        var toEnd = (uint)words.Length == remaining;
        if (next == (uint)words.Length)
        {
            return text + (toEnd ? "(to_end)" : "(at_least)");
        }

        var (after, packets, whole) = WalkHeaders(words, next, remaining);
        return text + $" then@0x{firstOffset + next:X5}=0x{words[(int)next]:X8}(" +
            (whole ? DescribeWhole(words.Length, packets, toEnd) : $"stops@0x{firstOffset + after:X5} after {packets} packets") + ")";
    }

    internal static string DescribeWhole(int dwords, int packets, bool toEnd) =>
        toEnd ? $"to_end({packets} packets)" : $"first_{dwords}dw_ok({packets} packets)";
}
