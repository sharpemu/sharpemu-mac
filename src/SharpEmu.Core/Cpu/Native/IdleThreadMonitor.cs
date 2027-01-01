// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Core.Cpu.Native;

internal sealed class IdleThreadMonitor(
    Func<IReadOnlyList<IdleThreadMonitor.GuestThread>> snapshotThreads,
    Func<IReadOnlyList<(ulong Start, ulong End)>> snapshotGuestCode,
    ulong threadPointerSlot)
{
    internal readonly record struct GuestThread(int HostThreadId, ulong ThreadPointer, ulong StackStart, ulong StackEnd, string Name)
    {
        private const ulong UnknownStackBytes = 0x10000;

        internal (ulong Start, ulong End) StackAround(ulong stackPointer) =>
            stackPointer >= StackStart && stackPointer < StackEnd
                ? (StackStart, StackEnd)
                : (stackPointer - UnknownStackBytes, stackPointer + UnknownStackBytes);
    }

    /// <summary>SHARPEMU_LOG_IDLE_THREADS=1 says why a busy thread was not taken for a waiting one, and counts the sleeps.</summary>
    internal const string LogEnvironmentVariable = "SHARPEMU_LOG_IDLE_THREADS";

    internal const string NoRegisters = "its registers cannot be read";

    private const int PeriodsPerSleepReport = 100;
    private const int StopMilliseconds = 2000;

    private sealed class Suspect
    {
        public ulong Cycles;
        public long Seen;
        public int Backoff = 1;
        public long NextProof;
    }

    private readonly Dictionary<int, Suspect> _suspects = [];
    private readonly HashSet<ulong> _provenOnce = [];
    private readonly HashSet<string> _reportedRefusals = [];
    private readonly bool _logs = Environment.GetEnvironmentVariable(LogEnvironmentVariable) == "1";
    private volatile bool _stopping;
    private Thread? _thread;

    /// <summary>The share of a core from which a thread is looked at.</summary>
    internal double SuspiciousShare { get; init; } = 0.4;

    /// <summary>The most periods between two looks at a thread that stays busy.</summary>
    internal int LongestBackoffPeriods { get; init; } = 100;

    internal void Start()
    {
        _thread = new Thread(Run) { IsBackground = true, Name = "SharpEmu idle loop monitor" };
        _thread.Start();
    }

    /// <summary>Waits for the end, so that no guest code is changed while the session goes away.</summary>
    internal void Stop()
    {
        _stopping = true;
        if (_thread is { } thread && !thread.Join(StopMilliseconds))
        {
            Console.Error.WriteLine("[LOADER][WARN] The idle loop monitor did not end in time.");
        }
    }

    private void Run()
    {
        var guard = new IdleSleepGuard(CreateMachine);
        IReadOnlyList<GuestThread> threads = [];
        for (var period = 0L; !_stopping; period++)
        {
            guard.WatchForOnePeriod(threads);
            threads = snapshotThreads();
            foreach (var thread in threads)
            {
                if (_stopping) return;
                Inspect(thread, period);
            }

            if (_logs && period % PeriodsPerSleepReport == PeriodsPerSleepReport - 1 && (IdleWaitHooks.IsInUse || IdleClockWaits.CountSleeps() != 0))
            {
                Console.Error.WriteLine($"[LOADER][TRACE] Idle guest loops: {IdleWaitHooks.CountSleeps() + IdleClockWaits.CountSleeps()} sleeps so far.");
            }

            if (_suspects.Count > threads.Count * 2)
            {
                var running = threads.Select(static thread => thread.HostThreadId).ToHashSet();
                foreach (var gone in _suspects.Keys.Where(id => !running.Contains(id)).ToArray())
                {
                    _suspects.Remove(gone);
                }
            }
        }
    }

    private void Inspect(in GuestThread thread, long period)
    {
        using var handle = DirectExecutionBackend.OpenThreadForContext((uint)thread.HostThreadId);
        if (handle is null || !DirectExecutionBackend.TryReadThreadCycles(handle, out var cycles))
        {
            return;
        }

        var now = Stopwatch.GetTimestamp();
        if (!_suspects.TryGetValue(thread.HostThreadId, out var suspect))
        {
            _suspects.Add(thread.HostThreadId, new Suspect { Cycles = cycles, Seen = now });
            return;
        }

        var elapsed = (double)(now - suspect.Seen) / Stopwatch.Frequency * KernelRuntimeCompatExports.HostTscFrequency;
        var share = (cycles - suspect.Cycles) / elapsed;
        suspect.Cycles = cycles;
        suspect.Seen = now;
        if (share < SuspiciousShare || period < suspect.NextProof)
        {
            return;
        }

        // A thread can wait in more than one place, a main loop for its jobs and for the GPU: what is left of a core after one
        // of its loops sleeps is looked at again soon, and so is a loop that was proven once.
        if (Look(thread, handle) != Finding.Nothing)
        {
            suspect.Backoff = 1;
        }

        suspect.NextProof = period + suspect.Backoff;
        suspect.Backoff = Math.Min(suspect.Backoff * 2, LongestBackoffPeriods);
    }

    /// <summary>The loop in which a thread waits, or null and why it does not.</summary>
    internal IdleLoop? FindLoop(in GuestThread thread, DirectExecutionBackend.HostThreadHandle handle, out string reason)
    {
        var state = new GuestMachineState();
        if (!DirectExecutionBackend.TryCaptureGuestState(handle, state))
        {
            reason = NoRegisters;
            return null;
        }

        // Translated code shows a thread at a jump or a call back. The calls of an installed loop often go back to their stubs.
        state.InstructionPointer = IdleWaitHooks.ResolveTarget(state.InstructionPointer);
        if (!IsGuestCode(state.InstructionPointer))
        {
            reason = "it runs host code";
            return null;
        }

        var stack = thread.StackAround(state.StackPointer);
        reason = string.Empty;
        foreach (var pause in IdleLoopProver.PauseMicroseconds)
        {
            var copy = new GuestMachineState();
            copy.CopyFrom(state);
            var machine = CreateMachine(thread, copy, pause);
            if (IdleLoopProver.Prove(machine, stack.Start, stack.End, out reason, DirectExecutionBackend.TranslatesGuestCode) is { } loop)
            {
                return loop;
            }

            if (!machine.WatchedClock)
            {
                break;
            }
        }

        return null;
    }

    private enum Finding
    {
        /// <summary>It works, or waits in a loop that sleeps already.</summary>
        Nothing,

        /// <summary>A loop proven for the first time, or put to sleep now.</summary>
        NewLoop,
    }

    private Finding Look(in GuestThread thread, DirectExecutionBackend.HostThreadHandle handle)
    {
        if (FindLoop(thread, handle, out var reason) is not { } loop)
        {
            return Refuse(thread, reason);
        }

        if (IdleClockWaits.IsInstalled(loop))
        {
            return Finding.Nothing;
        }

        if (IdleWaitHooks.IsInstalled(loop))
        {
            if (!IdleWaitHooks.Covers(loop))
            {
                IdleWaitHooks.Extend(loop);
                Console.Error.WriteLine(
                    $"[LOADER][INFO] Idle guest loop at 0x{loop.WaitCalls[0]:X} also waits in a longer round: " +
                    $"thread='{thread.Name}' round={loop.Instructions} instructions.");
            }

            return Finding.Nothing;
        }

        if (_provenOnce.Add(loop.WaitCalls[0]))
        {
            return Finding.NewLoop;
        }

        var installed = loop.WaitsAtClock || IdleWaitHooks.TryInstall(loop, IdleWaitHooks.SingleWaiter);
        if (loop.WaitsAtClock)
        {
            IdleClockWaits.Install(loop, IdleWaitHooks.SingleWaiter);
        }

        Console.Error.WriteLine(
            $"[LOADER][INFO] Idle guest loop at 0x{loop.WaitCalls[0]:X} {(installed ? "waits without spinning" : "keeps spinning")}: " +
            $"thread='{thread.Name}' round={loop.Instructions} instructions work_calls={loop.WorkCalls.Length}" +
            (loop.WaitsAtClock ? " at its clock read" : string.Empty) +
            (loop.PausedTicks != 0 ? $" pause_us={loop.PausedTicks * 1_000_000.0 / IdleWaitHooks.CounterFrequency:F0}" : string.Empty));
        return installed ? Finding.NewLoop : Finding.Nothing;
    }

    private Finding Refuse(in GuestThread thread, string reason)
    {
        if (_logs && _reportedRefusals.Add(thread.Name + reason))
        {
            Console.Error.WriteLine($"[LOADER][TRACE] Busy guest thread '{thread.Name}' is not waiting: {reason}.");
        }

        return Finding.Nothing;
    }

    // For a loop that is known to wait, whatever it pauses.
    private GuestCodeInterpreter CreateMachine(GuestThread thread, GuestMachineState state) =>
        CreateMachine(thread, state, IdleLoopProver.PauseMicroseconds[^1]);

    private GuestCodeInterpreter CreateMachine(GuestThread thread, GuestMachineState state, double pauseMicroseconds) => new(
        state,
        DirectExecutionBackend.TryReadGuestBytes,
        IsGuestCode,
        IdleWaitHooks.ResolveTarget,
        thread.ThreadPointer,
        threadPointerSlot,
        ReadGuestCounter(),
        (ulong)(pauseMicroseconds * IdleWaitHooks.CounterFrequency / 1_000_000));

    // What rdtsc gives in guest code.
    private static ulong ReadGuestCounter()
    {
        if (DirectExecutionBackend.TranslatesGuestCode) return KernelRuntimeCompatExports.ReadTscCounter();
        return KernelRuntimeCompatExports.TryReadHostTsc(out var clock) ? clock : 0;
    }

    private bool IsGuestCode(ulong address)
    {
        foreach (var (start, end) in snapshotGuestCode())
        {
            if (address >= start && address < end) return true;
        }

        return false;
    }
}
