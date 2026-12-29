// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Core.Diagnostics;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.VideoOut.Overlay;

namespace SharpEmu.Core.Cpu.Native;

// SHARPEMU_GUEST_CPU_CENSUS=<seconds>: reports which guest threads use up a core (GuestThreadCpuCensus).
public sealed unsafe partial class DirectExecutionBackend
{
    private const int GuestCpuCensusStackBytes = 1024 * 1024;

    private static readonly int _guestCpuCensusSeconds =
        GuestThreadCpuCensus.ParsePeriod(Environment.GetEnvironmentVariable(GuestThreadCpuCensus.EnvironmentVariable));

    private ManualResetEventSlim? _guestCpuCensusStop;

    private void StartGuestCpuCensus()
    {
        if (_guestCpuCensusSeconds == 0 || _guestCpuCensusStop is not null) return;
        if (OverlayThreadSampler.CreateForCurrentProcess() is not { } sampler)
        {
            Console.Error.WriteLine("[PERF][GUEST_CPU] off: this host has no per-thread CPU times.");
            return;
        }

        var stop = _guestCpuCensusStop = new ManualResetEventSlim();
        HostHelperThread.Start("SharpEmu guest CPU census", GuestCpuCensusStackBytes, () => RunGuestCpuCensus(sampler, stop));
    }

    private void StopGuestCpuCensus() => Interlocked.Exchange(ref _guestCpuCensusStop, null)?.Set();

    private void RunGuestCpuCensus(OverlayThreadSampler sampler, ManualResetEventSlim stop)
    {
        var census = new GuestThreadCpuCensus(TryCaptureCensusRegisters);
        var hostThreads = new List<OverlayThreadSampler.ThreadCpu>();
        var cpu = new Dictionary<uint, long>();
        var last = Stopwatch.GetTimestamp();
        do
        {
            var guestThreads = SnapshotGuestCpuCensusThreads();
            if (!sampler.Sample(hostThreads))
            {
                Console.Error.WriteLine("[PERF][GUEST_CPU] a reading failed: the host did not list its threads.");
                continue;
            }

            var now = Stopwatch.GetTimestamp();
            cpu.Clear();
            foreach (var thread in hostThreads) cpu[unchecked((uint)thread.ThreadId)] = thread.CpuNanoseconds;
            var rows = census.Measure((long)Stopwatch.GetElapsedTime(0, now).TotalNanoseconds, guestThreads, cpu);
            if (rows.Count != 0)
            {
                foreach (var line in GuestThreadCpuCensus.Format(rows, Stopwatch.GetElapsedTime(last, now).TotalSeconds, DescribeCensusAddress))
                    Console.Error.WriteLine(line);
            }

            last = now;
        }
        while (!stop.Wait(TimeSpan.FromSeconds(_guestCpuCensusSeconds)));
    }

    /// <summary>The registers of a thread that runs, from the host or, where that refuses (macOS), as the idle-thread monitor gets them.</summary>
    internal static bool TryCaptureCensusRegisters(uint hostThreadId, out HostCapturedRegisters registers)
    {
        if (HostPlatform.Current.Threading.TryCaptureThreadRegisters(hostThreadId, out registers))
        {
            return true;
        }

        var state = new GuestMachineState();
        using var handle = OpenThreadForContext(hostThreadId);
        if (handle is null || !TryCaptureGuestState(handle, state))
        {
            return false;
        }

        // RAX, RCX, RDX, RBX, RSP, RBP, ...
        var general = state.Registers;
        registers = new HostCapturedRegisters(state.InstructionPointer, general[4], general[5], general[0], general[3], general[1], general[2]);
        return true;
    }

    private List<GuestThreadCpuCensus.GuestThread> SnapshotGuestCpuCensusThreads()
    {
        using (LockGate("SnapshotGuestCpuCensusThreads"))
        {
            var threads = new List<GuestThreadCpuCensus.GuestThread>(_guestThreads.Count + _externalGuestThreads.Count + 1);
            foreach (var thread in _guestThreads.Values)
            {
                if (Volatile.Read(ref thread.HostThreadId) is var id and not 0)
                {
                    threads.Add(new(unchecked((uint)id), thread.Name, Interlocked.Read(ref thread.ImportCount),
                        Volatile.Read(ref thread.LastImportNid), Volatile.Read(ref thread.LastReturnRip)));
                }
            }

            foreach (var thread in _externalGuestThreads.Values)
            {
                if (Volatile.Read(ref thread.HostThreadId) is var id and not 0)
                    threads.Add(new(unchecked((uint)id), thread.Name, -1, null, 0));
            }

            // The program's first thread runs on the emulation thread and is in neither list until it asks for its own handle.
            if (Volatile.Read(ref _mainExecutionThreadId) is var main and not 0)
                threads.Add(new(unchecked((uint)main), "main", -1, null, 0));
            return threads;
        }
    }

    private static string DescribeCensusAddress(ulong address) => address >= GuestImageBase && address < GuestImageLimit
        ? $"0x{address:X}(app+0x{address - GuestImageBase:X})"
        : $"0x{address:X}";
}
