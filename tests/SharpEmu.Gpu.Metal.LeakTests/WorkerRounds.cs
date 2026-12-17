// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.Tests.Scenes;
using SharpEmu.Gpu.Metal.V2;

namespace SharpEmu.Gpu.Metal.LeakTests;

/// <summary>
/// Runs the worker's own pass (<see cref="MetalV2Presenter.RunWorkerStep"/>) until the worker has recorded
/// every submission queued before the call.
/// </summary>
/// <remarks>
/// The pass reporting "park" does not say that: the command stream is interpreted on a thread of its own
/// (MetalRenderHost.CommandThread, on by default since 2de518eb4), and the pass parks as soon as that
/// thread has handed nothing over yet, usually before it has even read the submission. The worker loop
/// then waits for the hand-over; a test that flushes right away instead commits nothing, and the round's
/// work joins a later round's buffer (about one command buffer per four rounds was measured). A control
/// barrier queued behind the submissions, run on the worker as the presenter runs its own, is reached only
/// after the worker ran every item handed over before it.
/// </remarks>
internal static class WorkerRounds
{
    private static readonly long Timeout = Stopwatch.Frequency * 30;

    public static void RecordQueued(SceneRig rig)
    {
        var host = rig.Host;
        var reached = 0;
        if (!host.CommandStream.TryEnqueueControlBarrier(
                () => host.RunControlBarrier(() => Volatile.Write(ref reached, 1)),
                () => Volatile.Write(ref reached, -1)))
        {
            throw new InvalidOperationException("The round's recording barrier could not be queued.");
        }

        var deadline = Stopwatch.GetTimestamp() + Timeout;
        while (true)
        {
            var parked = MetalV2Presenter.RunWorkerStep(host, rig.Relay);
            // Read before the work flags: items handed over ahead of the barrier are queued before it is reached.
            var state = Volatile.Read(ref reached);
            if (state < 0)
            {
                throw new InvalidOperationException("The command stream cancelled the round's recording barrier.");
            }

            if (state == 1 && !host.CommandThreadHasWork && !rig.Relay.HasPendingCommands)
            {
                return;
            }

            if (Stopwatch.GetTimestamp() > deadline)
            {
                throw new TimeoutException(
                    $"The worker did not reach the round's recording barrier: reached={state} " +
                    $"command_thread_work={host.CommandThreadHasWork} relay={rig.Relay.HasPendingCommands}.");
            }

            if (parked)
            {
                Thread.Yield();
            }
        }
    }
}
