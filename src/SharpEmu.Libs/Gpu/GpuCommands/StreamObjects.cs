// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Libs.Gpu.GpuCommands;

// What the command thread makes for each draw and dispatch it queues (the work's wrapper, its resolution's job, the register
// snapshot and the register parts a later write replaces), used again once nothing reads it any more. The command thread
// alone takes and retires; an object is retired when the live state lets go of it, so everything that can hold it was queued
// by then, and it is taken again only when all the items queued by then have run and all the jobs submitted by then are
// finished. A holder that outlives its item keeps a copy or a RegisterBanksMark, never the object.
// SHARPEMU_STREAM_OBJECT_REUSE=0 (live) makes a new one each time; =verify checks at the end of each item and each resolution
// that the snapshot it read still holds what it was taken with.
internal sealed class StreamObjects(AgcExports.IDeferredWorkSink sink, ParallelProgramPrefetch? prefetch)
{
    public const int VerifyMode = 2;

    // More than the queue is deep (DeferredCommandThread.DeepOutstanding); what does not fit is left to the collector.
    private const int Capacity = 2048;

    private long _ran, _finished;
    private long _taken, _made;

    public readonly Ring<RegisterBanks> Banks = new();
    public readonly Ring<VertexStageRegisters> VertexStages = new();
    public readonly Ring<PixelStageRegisters> PixelStages = new();
    public readonly Ring<ComputeStageRegisters> ComputeStages = new();
    public readonly Ring<UserScalarRegisters> Scalars = new();
    public readonly Ring<ParallelProgramPrefetch.Job> Jobs = new();
    public readonly Ring<AgcExports.DeferredWork> Draws = new();
    public readonly Ring<AgcExports.DeferredWork> Dispatches = new();

    public static bool Verifies => LiveSwitches.StreamObjectReuse.Value == VerifyMode;

    public sealed class Ring<T> where T : class
    {
        internal readonly (T? Object, long Items, long Jobs)[] Entries = new (T?, long, long)[Capacity];
        internal int First, Count;
    }

    public T? Take<T>(Ring<T> ring) where T : class
    {
        if (LiveSwitches.StreamObjectReuse.Value != 0 && ring.Count != 0)
        {
            ref var entry = ref ring.Entries[ring.First];
            if (Settled(entry.Items, entry.Jobs))
            {
                var taken = entry.Object;
                entry.Object = null;
                ring.First = (ring.First + 1) & (Capacity - 1);
                ring.Count--;
                _taken++;
                return taken;
            }
        }

        _made++;
        return null;
    }

    public void Retire<T>(Ring<T> ring, T retired) where T : class
    {
        if (ring.Count < Capacity && LiveSwitches.StreamObjectReuse.Value != 0)
        {
            ring.Entries[(ring.First + ring.Count++) & (Capacity - 1)] = (retired, sink.QueuedItems, prefetch?.Submitted ?? 0);
        }
    }

    // The counters are other threads' and written per item: read again only when what they said last is not enough.
    private bool Settled(long items, long jobs)
    {
        if (_ran < items)
        {
            _ran = sink.RanItems;
        }

        if (_finished < jobs)
        {
            _finished = prefetch!.FinishedJobs;
        }

        return _ran >= items && _finished >= jobs;
    }

    // Read by the reporting thread, so only nearly exact.
    public string TakeReport() =>
        $"stream_objects=(taken={Interlocked.Exchange(ref _taken, 0)},made={Interlocked.Exchange(ref _made, 0)})";
}
