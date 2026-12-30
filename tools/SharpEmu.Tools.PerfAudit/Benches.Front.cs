// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Host.MacOS;

namespace SharpEmu.PerfAudit;

/// <summary>
/// The small things the program resolver and the command stream thread do at every draw, in instructions and cycles of the
/// thread, which hold on a busy machine. Select with <c>front</c>.
/// </summary>
internal static class FrontBenches
{
    private static void Measure(string name, int count, Action<int> body)
    {
        // Until the compiler has looked at the loop, and all it calls, for the second time.
        for (var warm = Stopwatch.StartNew(); warm.ElapsedMilliseconds < 700;) body(count);
        var rounds = new List<(double Instructions, double Cycles)>();
        for (var round = 0; round < 9; round++)
        {
            var before = ThreadCounts.Now();
            body(count);
            var after = ThreadCounts.Now();
            rounds.Add(((after.Instructions - before.Instructions) / (double)count, (after.Cycles - before.Cycles) / (double)count));
        }

        var (instructions, cycles) = (rounds.Select(round => round.Instructions).Order().ElementAt(4), rounds.Select(round => round.Cycles).Order().ElementAt(4));
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{name,-78}{instructions,10:F1} instructions {cycles,10:F1} cycles"));
    }

    public static void Run()
    {
        CodeCompares();
        HeapCompares();
    }

    // ShaderIdentity.Compute compares each program's code with the code it was translated from.
    private static void CodeCompares()
    {
        HostMemoryAuthority.Initialize(MacOSHost.CreateMemory);
        var views = MacOSHost.CreateViewMemory();
        using var memory = new PhysicalVirtualMemory(viewHost: views, backingBytes: 32UL * 1024 * 1024);
        const ulong Region = 8UL << 20;
        var hole = (Region + views.Granularity - 1) / views.Granularity * views.Granularity;
        if (!memory.TryHoldRangeAtOrAbove(0x2_0000_0000, hole, views.Granularity, out var address) ||
            !memory.TryMapBacked(address, Region, 0, GuestPageProtection.Read | GuestPageProtection.Write, out _))
        {
            throw new InvalidOperationException("The guest memory could not be mapped.");
        }

        var all = new byte[Region];
        new Random(5).NextBytes(all);
        if (!memory.TryWrite(address, all)) throw new InvalidOperationException("The guest memory could not be written.");
        foreach (var size in new[] { 300, 1300, 6000 })
        foreach (var inPlace in new[] { 0, 1 })
        {
            LiveSwitches.CompareInPlace.SetNow(inPlace);
            Measure($"compare {size} bytes of code, SHARPEMU_COMPARE_IN_PLACE={inPlace}", 20_000, count =>
            {
                // A few hundred programs in turn, as a frame's draws name them.
                for (var index = 0; index < count; index++)
                {
                    var at = index % 300 * 0x4000;
                    if (!memory.TryCompare(address + (ulong)at, all.AsSpan(at, size))) throw new InvalidOperationException("The code differs.");
                }
            });
        }

        LiveSwitches.CompareInPlace.SetNow(1);
    }

    // The GPU worker compares a title's texture heap with its copy, 64 KB at a time (MetalRenderHost.CompareHeapBlock).
    private static void HeapCompares()
    {
        const int Block = 64 << 10, Blocks = 64;
        var heap = new byte[Block * Blocks];
        new Random(9).NextBytes(heap);
        var copy = heap.ToArray();
        Measure("compare a 4 MB heap, a 64 KB block, SequenceEqual", 2 * Blocks, count =>
        {
            for (var index = 0; index < count; index++)
                if (!heap.AsSpan(index % Blocks * Block, Block).SequenceEqual(copy.AsSpan(index % Blocks * Block, Block))) throw new InvalidOperationException("The heap differs.");
        });
        Measure("compare a 4 MB heap, a 64 KB block, GuestBytesCompare", 2 * Blocks, count =>
        {
            for (var index = 0; index < count; index++)
                if (!GuestBytesCompare.Equal(heap.AsSpan(index % Blocks * Block, Block), copy.AsSpan(index % Blocks * Block, Block))) throw new InvalidOperationException("The heap differs.");
        });
    }
}
