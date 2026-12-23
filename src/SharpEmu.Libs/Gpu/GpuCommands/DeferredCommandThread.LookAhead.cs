// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Agc;

namespace SharpEmu.Libs.Gpu.GpuCommands;

public sealed partial class DeferredCommandThread
{
    /// <summary>
    /// Looks at one queued draw or dispatch. <paramref name="distance"/>: how many items after the one running now it runs
    /// (1 is the next). True when nothing more is to be done for it; false to be asked again at the next look.
    /// </summary>
    public delegate bool QueuedWorkVisitor(AgcExports.DeferredWork work, int distance);

    // Slots of items already run that may stay in front of _draining before a look drops them.
    private const int MaxRunSlots = 1024;

    // The managed thread that runs RunBatch, set while an item runs: only there may the queue be looked over.
    private int _consumerThreadId;

    /// <summary>The caller is the consumer, inside an item of the queue: it may call <see cref="VisitQueuedWork"/>.</summary>
    public bool CanVisitQueuedWork =>
        _executing is not null && _consumerThreadId == Environment.CurrentManagedThreadId;

    /// <summary>
    /// The consumer waits inside an item and looks over the draws and dispatches still queued, oldest first,
    /// until <paramref name="stop"/> answers true (asked before each). An item is visited until its visitor is done with it,
    /// so a look repeated while the wait lasts costs a flag per item already seen. The items run later as they would have:
    /// what the producer queued meanwhile only moves from its list to the end of the consumer's, in order.
    /// Nothing is allocated once the consumer's list has grown.
    /// </summary>
    public void VisitQueuedWork(QueuedWorkVisitor visit, Func<bool> stop)
    {
        if (!CanVisitQueuedWork)
        {
            throw new InvalidOperationException("Only the consumer looks over the queue, inside an item it runs.");
        }

        if (_drainIndex > MaxRunSlots)
        {
            _draining.RemoveRange(0, _drainIndex);
            _drainIndex = 0;
        }

        lock (_lock)
        {
            if (_incoming.Count != 0)
            {
                _draining.AddRange(_incoming);
                _incoming.Clear();
            }
        }

        for (var index = _drainIndex; index < _draining.Count; index++)
        {
            var item = _draining[index];
            if (item.LookedAhead || (!item.IsDraw && !item.IsDispatch))
            {
                continue;
            }

            if (stop())
            {
                return;
            }

            item.LookedAhead = visit(item.Work!, index - _drainIndex + 1);
        }
    }
}
