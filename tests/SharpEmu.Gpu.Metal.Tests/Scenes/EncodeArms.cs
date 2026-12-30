// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A cost bench's rounds shared out between encoder modes (SHARPEMU_ENCODE_ARMS=0,2: MetalRenderHost.EncodeMode), in blocks
/// of a few rounds, there and back again (A B B A), so that what else the machine does falls on each alike. Per arm and
/// frame: the recording thread's CPU time and instructions, the whole process's instructions (every thread: the encoder's,
/// the resolver's, the collector's), and the time from the first submission to the GPU's end.
/// </summary>
internal sealed unsafe class EncodeArms
{
    private readonly int[] _modes;
    private readonly int _block;
    private readonly int _warm;
    private readonly List<(double CpuMs, double Instructions, double Process, double WallMs)>[] _rounds;
    private long _started;
    private ulong _processBefore;

    private EncodeArms(int[] modes, int block, int warm)
    {
        (_modes, _block, _warm) = (modes, block, warm);
        _rounds = modes.Select(static _ => new List<(double, double, double, double)>()).ToArray();
    }

    /// <summary>Null where the bench measures the mode the process was started with.</summary>
    public static EncodeArms? Requested(int block, int warm) =>
        Environment.GetEnvironmentVariable("SHARPEMU_ENCODE_ARMS") is { Length: > 0 } text
            ? new EncodeArms(text.Split(',').Select(static mode => int.Parse(mode, CultureInfo.InvariantCulture)).ToArray(), block, warm)
            : null;

    private int ArmOf(int round)
    {
        var turn = round / _block % (_modes.Length * 2);
        return turn < _modes.Length ? turn : (_modes.Length * 2) - 1 - turn;
    }

    /// <summary>With nothing being recorded.</summary>
    public void Begin(MetalRenderHost host, int round)
    {
        host.EncodeMode = _modes[ArmOf(round)];
        _processBefore = ProcessInstructions();
        _started = Stopwatch.GetTimestamp();
    }

    /// <summary>After the GPU has finished the round. The first round after a change of mode is left out.</summary>
    public void End(int round, double workerCpuMs, double workerInstructions)
    {
        var wall = Stopwatch.GetElapsedTime(_started).TotalMilliseconds;
        var process = ProcessInstructions() - _processBefore;
        if (round >= _warm && round % _block != 0)
        {
            _rounds[ArmOf(round)].Add((workerCpuMs, workerInstructions, process, wall));
        }
    }

    public IEnumerable<string> Report()
    {
        static double Median(IEnumerable<double> values)
        {
            var sorted = values.Order().ToArray();
            return sorted.Length == 0 ? double.NaN : sorted[sorted.Length / 2];
        }

        for (var arm = 0; arm < _modes.Length; arm++)
        {
            var rounds = _rounds[arm];
            yield return string.Create(CultureInfo.InvariantCulture,
                $"ENCODE_ARM mode={_modes[arm]} rounds={rounds.Count} worker_cpu_ms={Median(rounds.Select(static r => r.CpuMs)):F2} " +
                $"worker_minstr={Median(rounds.Select(static r => r.Instructions)) / 1e6:F1} " +
                $"process_minstr={Median(rounds.Select(static r => r.Process)) / 1e6:F1} frame_ms={Median(rounds.Select(static r => r.WallMs)):F2}");
        }
    }

    [DllImport("libSystem.dylib")]
    private static extern int proc_pid_rusage(int pid, int flavor, ulong* info);

    // rusage_info_v4: 16 bytes of uuid, then 64-bit fields; ri_instructions is the 30th of them.
    private static ulong ProcessInstructions()
    {
        const int V4 = 4;
        const int Instructions = 31;
        var info = stackalloc ulong[64];
        return proc_pid_rusage(Environment.ProcessId, V4, info) == 0
            ? info[Instructions]
            : throw new InvalidOperationException("proc_pid_rusage failed.");
    }
}
