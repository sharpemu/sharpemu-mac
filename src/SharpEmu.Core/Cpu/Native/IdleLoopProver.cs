// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Core.Cpu.Native;

internal sealed record IdleLoop(int Instructions, ulong[] WaitCalls, ulong[] WorkCalls)
{
    /// <summary>The loop makes no call: <see cref="WaitCalls"/> are its clock reads (<see cref="IdleClockWaits"/>).</summary>
    internal bool WaitsAtClock { get; init; }

    /// <summary>Every call a round of the wait makes, also those it makes under a lock.</summary>
    internal ulong[] RoundCalls { get; init; } = [];

    /// <summary>How long a round may do nothing but look at the clock, in clock ticks.</summary>
    internal ulong PausedTicks { get; init; }
}

internal static class IdleLoopProver
{
    internal const int InstructionLimit = 200_000;

    /// <summary>
    /// How long a round may let pass by looking at the clock, tried in this order: a pause between two looks at what the thread
    /// waits for, as a <c>pause</c> instruction is. What the loop passes is part of how long a round may take before it counts as
    /// work, so the shortest that will do is the best. A longer one is a wait for that time, which must not end late.
    /// </summary>
    internal static readonly double[] PauseMicroseconds = [2, 20, 100];

    private const int CallBytes = 5;
    private const int CacheLineBytes = 64;
    private const int ExplorationLimit = 4096;
    private const int MaximumSharedStates = 16;
    private const int LongestRound = 4;
    private const int ShortestCheck = 20_000;

    /// <param name="clockReads">Whether a loop without a call can wait at a clock read.</param>
    internal static IdleLoop? Prove(GuestCodeInterpreter machine, ulong stackStart, ulong stackEnd, out string reason, bool clockReads = false)
    {
        var instructions = FindRepetition(machine);
        if (instructions == 0)
        {
            reason = machine.Failure ?? "no repetition";
            return null;
        }

        var outerStack = 0UL;
        for (var index = 0; index < instructions; index++)
        {
            outerStack = Math.Max(outerStack, machine.StackPointer);
            machine.Step();
        }

        var around = machine.State.InstructionPointer;
        reason = string.Empty;
        for (var atClock = false; ; atClock = true)
        {
            for (var index = 0; index < instructions; index++)
            {
                if (machine.StackPointer == outerStack && IsWaitPlace(machine, machine.State.InstructionPointer, atClock) &&
                    Observe(machine, instructions, outerStack, stackStart, stackEnd, atClock, out reason) is { } loop)
                {
                    return loop;
                }

                if (!machine.Step())
                {
                    reason = machine.Failure!;
                    return null;
                }
            }

            if (reason.Length != 0)
            {
                return null;
            }

            if (atClock || !clockReads)
            {
                reason = $"no call in the loop around 0x{around:X}";
                return null;
            }
        }
    }

    internal static bool StillWaits(GuestCodeInterpreter machine, int instructions, ulong stackStart, ulong stackEnd)
    {
        var call = machine.State.InstructionPointer;
        var stack = machine.StackPointer;
        var reference = new GuestMachineState();
        reference.CopyFrom(machine.State);
        machine.BeginObservation(stackStart, stackEnd);
        var window = 1;
        var visits = 0;
        var limit = Math.Clamp(instructions * LongestRound * 2, ShortestCheck, InstructionLimit * 2);
        while (limit-- != 0 && machine.Step())
        {
            if (machine.State.InstructionPointer != call || machine.StackPointer != stack || machine.SharedMemoryHash != 0)
            {
                continue;
            }

            if (machine.State.Matches(reference))
            {
                return true;
            }

            if (++visits == window)
            {
                reference.CopyFrom(machine.State);
                window *= 2;
                visits = 0;
            }
        }

        return false;
    }

    internal static bool CanRedirect(in Instruction call) =>
        call.Code == Code.Call_rel32_64 && call.Length == CallBytes &&
        (call.IP + 1) % CacheLineBytes <= CacheLineBytes - sizeof(int);

    private static int FindRepetition(GuestCodeInterpreter machine)
    {
        var reference = new GuestMachineState();
        reference.CopyFrom(machine.State);
        var window = 1;
        var distance = 0;
        for (var executed = 0; executed < InstructionLimit; executed++)
        {
            if (!machine.Step())
            {
                return 0;
            }

            distance++;
            if (machine.State.Matches(reference))
            {
                return distance;
            }

            if (distance == window)
            {
                reference.CopyFrom(machine.State);
                window *= 2;
                distance = 0;
            }
        }

        return 0;
    }

    private static IdleLoop? Observe(
        GuestCodeInterpreter machine, int instructions, ulong outerStack, ulong stackStart, ulong stackEnd, bool atClock, out string reason)
    {
        var start = new GuestMachineState();
        start.CopyFrom(machine.State);
        machine.BeginObservation(stackStart, stackEnd);
        var path = new HashSet<ulong>();
        var waitCalls = new SortedSet<ulong>();
        var sharedStates = new Dictionary<ulong, int> { [0] = 0 };
        for (var index = 0; index < instructions; index++)
        {
            if (machine.StackPointer == outerStack)
            {
                var address = machine.State.InstructionPointer;
                path.Add(address);
                sharedStates.TryAdd(machine.SharedMemoryHash, index);
                if (machine.SharedMemoryHash == 0 && IsWaitPlace(machine, address, atClock))
                {
                    waitCalls.Add(address);
                }
            }

            machine.Step();
        }

        if (!machine.State.Matches(start) || machine.ChangedWords != 0)
        {
            reason = "the repetition is not exact";
            return null;
        }

        if (machine.ReadClock && !machine.ReadSharedMemory)
        {
            reason = "the loop waits only for time";
            return null;
        }

        if (sharedStates.Count > MaximumSharedStates)
        {
            reason = $"shared memory changes too often around 0x{start.InstructionPointer:X}";
            return null;
        }

        var pausedTicks = machine.PausedTicks;
        foreach (var steps in sharedStates.Values.Where(static steps => steps != 0))
        {
            var runs = CanRunBesideWaiter(machine, instructions, outerStack, steps);
            machine.Rewind(start);
            if (!runs)
            {
                reason = $"the loop holds a lock at 0x{start.InstructionPointer:X}";
                return null;
            }
        }

        reason = "";
        return new IdleLoop(instructions, waitCalls.ToArray(), FindWorkCalls(machine, path))
        {
            WaitsAtClock = atClock,
            RoundCalls = path.Where(address => IsWaitPlace(machine, address, atClock: false)).ToArray(),
            PausedTicks = pausedTicks,
        };
    }

    private static bool CanRunBesideWaiter(GuestCodeInterpreter machine, int instructions, ulong outerStack, int steps)
    {
        for (var index = 0; index < steps; index++)
        {
            machine.Step();
        }

        var address = machine.State.InstructionPointer;
        machine.RestoreSharedMemory();
        var limit = instructions * LongestRound;
        do
        {
            if (limit-- == 0 || !machine.Step())
            {
                return false;
            }
        }
        while (machine.State.InstructionPointer != address || machine.StackPointer != outerStack);

        return true;
    }

    private static bool IsWaitPlace(GuestCodeInterpreter machine, ulong address, bool atClock) =>
        machine.TryDecode(address, out var instruction) && (atClock ? instruction.Code == Code.Rdtsc : CanRedirect(instruction));

    private static ulong[] FindWorkCalls(GuestCodeInterpreter machine, HashSet<ulong> path)
    {
        var calls = new List<ulong>();
        var visited = new HashSet<ulong>(path);
        var pending = new Stack<ulong>();
        foreach (var address in path)
        {
            if (machine.TryDecode(address, out var branch) && branch.IsJccShortOrNear)
            {
                pending.Push(branch.NextIP);
                pending.Push(branch.NearBranchTarget);
            }
        }

        while (pending.TryPop(out var address) && visited.Count < path.Count + ExplorationLimit)
        {
            while (visited.Add(address) && machine.TryDecode(address, out var instruction))
            {
                if (instruction.FlowControl == FlowControl.Call)
                {
                    if (CanRedirect(instruction)) calls.Add(address);
                    break;
                }

                if (instruction.IsJccShortOrNear)
                {
                    pending.Push(instruction.NearBranchTarget);
                }
                else if (instruction.IsJmpShortOrNear)
                {
                    address = instruction.NearBranchTarget;
                    continue;
                }
                else if (instruction.FlowControl != FlowControl.Next)
                {
                    break;
                }

                address = instruction.NextIP;
            }
        }

        return calls.ToArray();
    }
}
