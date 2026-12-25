// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// Samples where the threads of this process are and reports the guest instructions they are found at most. A profiler
/// from outside sees the same places, but only as addresses without a name.
/// </summary>
/// <remarks>
/// A thread that waits is in the kernel and does not count. A thread that runs the emulator's own code counts as busy
/// outside guest code. Nothing is stopped for a sample, so a report costs about a tenth of a core and no pauses.
/// </remarks>
public sealed unsafe partial class GuestProfile : IDisposable
{
    private const int ThreadBasicInfo = 3;
    private const int ArmThreadState64 = 6;
    private const int StateRunning = 1;
    private const int ProgramCounter = 32;
    private const int Threads = 5;
    private const int Places = 12;

    private static readonly TimeSpan Interval = TimeSpan.FromMilliseconds(2);

    private readonly GuestCode _code;
    private readonly TimeSpan _period;
    private readonly Action<string> _report;
    private readonly Thread _sampler;
    private readonly ManualResetEventSlim _stop = new();
    private readonly Dictionary<uint, Samples> _threads = [];

    /// <param name="code">The translations to look the places up in. It has to outlive this.</param>
    /// <param name="period">The time between two reports.</param>
    /// <param name="report">Takes one line at a time.</param>
    public GuestProfile(GuestCode code, TimeSpan period, Action<string> report)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(period, TimeSpan.Zero);
        (_code, _period, _report) = (code, period, report);
        _sampler = new Thread(Run) { IsBackground = true, Name = "SharpEmu guest profile" };
        _sampler.Start();
    }

    public void Dispose()
    {
        _stop.Set();
        _sampler.Join();
        _stop.Dispose();
    }

    private void Run()
    {
        var self = mach_thread_self();
        var rounds = 0;
        var started = Stopwatch.GetTimestamp();
        while (!_stop.Wait(Interval))
        {
            Sample(self);
            rounds++;
            var elapsed = Stopwatch.GetElapsedTime(started);
            if (elapsed >= _period)
            {
                Report(rounds, elapsed);
                (rounds, started) = (0, Stopwatch.GetTimestamp());
            }
        }

        if (rounds > 0)
        {
            Report(rounds, Stopwatch.GetElapsedTime(started));
        }

        _ = mach_port_deallocate(task_self_trap(), self);
    }

    private void Sample(uint self)
    {
        var task = task_self_trap();
        uint* ports;
        uint count;
        if (task_threads(task, &ports, &count) != 0)
        {
            return;
        }

        var state = stackalloc uint[68];
        var info = stackalloc int[10];
        for (var i = 0u; i < count; i++)
        {
            var (size, infoSize) = (68u, 10u);
            if (ports[i] != self && thread_info(ports[i], ThreadBasicInfo, info, &infoSize) == 0 && info[6] == StateRunning &&
                thread_get_state(ports[i], ArmThreadState64, state, &size) == 0)
            {
                ref var samples = ref CollectionsMarshal.GetValueRefOrAddDefault(_threads, ports[i], out var known);
                samples ??= new Samples(NameOf(ports[i]));
                samples.Busy++;
                if (_code.TryGetGuestAddress((nint)((ulong*)state)[ProgramCounter], out var guest))
                {
                    samples.InGuest++;
                    CollectionsMarshal.GetValueRefOrAddDefault(samples.Guest, guest, out _)++;
                }
            }

            _ = mach_port_deallocate(task, ports[i]);
        }

        _ = vm_deallocate(task, (nuint)ports, count * sizeof(uint));
    }

    private void Report(int rounds, TimeSpan elapsed)
    {
        foreach (var samples in _threads.Values.Where(samples => samples.InGuest > 0).OrderByDescending(samples => samples.InGuest).Take(Threads))
        {
            var line = new StringBuilder();
            line.Append(CultureInfo.InvariantCulture, $"thread='{samples.Name}' seconds={elapsed.TotalSeconds:F1} ");
            line.Append(CultureInfo.InvariantCulture, $"busy={Share(samples.Busy)} guest={Share(samples.InGuest)} top=");
            line.AppendJoin(',', samples.Guest.OrderByDescending(place => place.Value).ThenBy(place => place.Key).Take(Places)
                .Select(place => string.Create(CultureInfo.InvariantCulture, $"0x{place.Key:X}:{Share(place.Value)}")));
            _report(line.ToString());
        }

        _threads.Clear();

        string Share(int count) => (100.0 * count / rounds).ToString("F1", CultureInfo.InvariantCulture) + "%";
    }

    private static string NameOf(uint port)
    {
        var name = stackalloc byte[64];
        var thread = pthread_from_mach_thread_np(port);
        return thread != 0 && pthread_getname_np(thread, name, 64) == 0 && *name != 0
            ? Marshal.PtrToStringUTF8((nint)name)!
            : string.Create(CultureInfo.InvariantCulture, $"port {port}");
    }

    private sealed class Samples(string name)
    {
        public string Name { get; } = name;

        public Dictionary<ulong, int> Guest { get; } = [];

        public int Busy { get; set; }

        public int InGuest { get; set; }
    }

    [LibraryImport("libSystem.dylib")]
    private static partial uint task_self_trap();

    [LibraryImport("libSystem.dylib")]
    private static partial uint mach_thread_self();

    [LibraryImport("libSystem.dylib")]
    private static partial int task_threads(uint task, uint** threads, uint* count);

    [LibraryImport("libSystem.dylib")]
    private static partial int thread_info(uint thread, int flavor, int* info, uint* count);

    [LibraryImport("libSystem.dylib")]
    private static partial int thread_get_state(uint thread, int flavor, uint* state, uint* count);

    [LibraryImport("libSystem.dylib")]
    private static partial int mach_port_deallocate(uint task, uint port);

    [LibraryImport("libSystem.dylib")]
    private static partial int vm_deallocate(uint task, nuint address, nuint size);

    [LibraryImport("libSystem.dylib")]
    private static partial nint pthread_from_mach_thread_np(uint port);

    [LibraryImport("libSystem.dylib")]
    private static partial int pthread_getname_np(nint thread, byte* name, nuint size);
}
