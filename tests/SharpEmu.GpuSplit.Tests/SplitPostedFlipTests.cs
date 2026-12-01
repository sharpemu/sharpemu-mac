// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using Xunit;

namespace SharpEmu.GpuSplit.Tests;

/// <summary>
/// Protocol 13: the Metal host's posted flips across the split. The command thread takes a flip's id from the
/// guest process where it parses the flip (<c>AllocateFlipId</c>); the worker reserves the flip under that id when
/// it captures it, later and on another thread.
/// </summary>
public sealed class SplitPostedFlipTests
{
    [MacOSFact]
    public void PostedFlipIdsReachTheGuestBeforeTheirReservationsAndInStreamOrder()
    {
        const int flips = 32;
        using var split = new InProcessSplit();
        var bridge = split.Host.VideoOut!;
        var parsed = new BlockingCollection<ulong>();
        var held = new ConcurrentQueue<bool>();
        var results = new ConcurrentQueue<int>();
        Exception? failure = null;
        // The command thread: ids as it parses the flips, without waiting for any capture.
        var parser = new Thread(() =>
        {
            try
            {
                for (var flip = 0; flip < flips; flip++)
                {
                    var id = bridge.AllocateGpuFlipId(1, flip % 3);
                    Assert.NotEqual(0UL, id);
                    // From the allocation on, the guest counts the buffer as flipped.
                    held.Enqueue(!bridge.IsFlipDone(1, flip % 3));
                    parsed.Add(id);
                }
            }
            catch (Exception exception)
            {
                failure = exception;
            }
            finally
            {
                parsed.CompleteAdding();
            }
        }) { IsBackground = true };
        // The worker: each capture reserves its flip under the parsed id, in the order posted.
        var worker = new Thread(() =>
        {
            try
            {
                var flip = 0;
                foreach (var id in parsed.GetConsumingEnumerable())
                {
                    results.Enqueue(bridge.TryReserveFlipRequest(1, flip % 3, 1, flip, gpuQueued: true, out var reserved, id));
                    Assert.Equal(id, reserved);
                    flip++;
                }

                // An id the guest never handed out (or already reserved) is refused, not reserved twice.
                Assert.NotEqual(0, bridge.TryReserveFlipRequest(1, 0, 1, 99, gpuQueued: true, out _, allocatedId: 1));
            }
            catch (Exception exception)
            {
                failure ??= exception;
            }
        }) { IsBackground = true };
        parser.Start();
        worker.Start();
        Assert.True(parser.Join(30_000));
        Assert.True(worker.Join(30_000));
        Assert.Null(failure);
        Assert.All(held, Assert.True);
        Assert.All(results, result => Assert.Equal(0, result));

        var calls = split.GuestSide.Calls.ToArray();
        var allocations = calls.Where(call => call.StartsWith("allocate ", StringComparison.Ordinal))
            .Select(call => ulong.Parse(call.Split(' ')[3])).ToArray();
        Assert.Equal(flips, allocations.Length);
        Assert.True(allocations.Zip(allocations.Skip(1)).All(pair => pair.First < pair.Second));
        for (var flip = 0; flip < flips; flip++)
        {
            var allocation = Array.IndexOf(calls, $"allocate 1 {flip % 3} {allocations[flip]}");
            var reservation = Array.IndexOf(calls, $"reserve 1 {flip % 3} 1 {flip} id={allocations[flip]}");
            Assert.True(allocation >= 0 && reservation > allocation, $"flip {flip}: {string.Join(" | ", calls)}");
        }

        // Every buffer is free again once its flips were reserved (the guest's own completion takes it from there).
        var done = new bool[3];
        var checker = new Thread(() =>
        {
            for (var index = 0; index < done.Length; index++) done[index] = bridge.IsFlipDone(1, index);
        }) { IsBackground = true };
        checker.Start();
        Assert.True(checker.Join(10_000));
        Assert.All(done, Assert.True);
    }
}
