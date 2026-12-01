// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Logging;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The background linked prewarm's admission (upstream fcc6d3c09b, LinkedCompileAdmission as upstream's background linked
/// lane takes it, Source.BackgroundPrewarm): a linked compute record the guest is not held for compiles only once the
/// shared admission admits it, and waits (retried every <c>retry</c>, never dropped) until then or until the prewarm stops.
/// A compile the game waits for (a held record, the session's own linked compiles) does not ask.
/// The memory reading is HostSystemInfo.GetMemoryAvailability, upstream's: on macOS the available physical memory is the
/// same free + file-backed reading as MetalHostMemory's, and the free commit is unreadable (macOS has no commit limit; swap
/// grows), so the admission runs one background linked compile at a time, as upstream does wherever the commit cannot be
/// read; the size passed (the MSL source's length) then decides nothing. SHARPEMU_METAL_V2_LINKED_ADMISSION=0 lets every
/// prewarm worker compile a linked record at once again.
/// </summary>
internal sealed class MetalLinkedCompileAdmission(
    LinkedCompileAdmission admission,
    TimeSpan retry,
    Action<string> log)
{
    private static readonly TimeSpan LogInterval = TimeSpan.FromSeconds(10);

    public static bool Enabled { get; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_LINKED_ADMISSION") != "0";

    public static MetalLinkedCompileAdmission Shared { get; } = new(
        new LinkedCompileAdmission(HostSystemInfo.GetMemoryAvailability),
        TimeSpan.FromMilliseconds(500),
        Console.Error.WriteLine);

    private long _lastLog;
    private int _deferred;

    /// <summary>Compiles that had to wait for their admission at least once.</summary>
    public int Deferred => Volatile.Read(ref _deferred);

    /// <summary>
    /// Waits until the admission admits a compile of <paramref name="sourceBytes"/>. True when admitted (the caller then
    /// calls <see cref="Release"/> with the same size once its compile is done); false, with nothing admitted, when
    /// <paramref name="stopping"/> turns true first. A deferral is logged at most once per ten seconds.
    /// </summary>
    public bool WaitForAdmission(ulong hash, long sourceBytes, Func<bool> stopping)
    {
        var waitStarted = 0L;
        while (!stopping())
        {
            var result = admission.Admit(sourceBytes, out var memory, out var reserved, LinkedCompileAdmission.Source.BackgroundPrewarm);
            if (result == LinkedCompileAdmission.Result.Admitted)
            {
                if (waitStarted != 0)
                {
                    Log(string.Create(CultureInfo.InvariantCulture,
                        $"[METAL-V2][LINKED_ADMISSION] admitted hash=0x{hash:X16} after {Stopwatch.GetElapsedTime(waitStarted).TotalSeconds:F1}s"));
                }

                return true;
            }

            if (waitStarted == 0)
            {
                waitStarted = Stopwatch.GetTimestamp();
                var deferred = Interlocked.Increment(ref _deferred);
                Log(string.Create(CultureInfo.InvariantCulture,
                    $"[METAL-V2][LINKED_ADMISSION] background linked compile deferred: hash=0x{hash:X16} " +
                    $"reason={(result == LinkedCompileAdmission.Result.WaitForRam ? "low_ram" : "admission")} " +
                    $"source_kb={sourceBytes >> 10} available_commit_mib={(memory.AvailableCommitBytes < 0 ? "unknown" : (memory.AvailableCommitBytes >> 20).ToString(CultureInfo.InvariantCulture))} " +
                    $"available_ram_mib={memory.AvailablePhysicalBytes >> 20} reserved_mib={reserved >> 20} deferred={deferred}"));
            }

            Thread.Sleep(retry);
        }

        return false;
    }

    public void Release(long sourceBytes) => admission.Release(sourceBytes);

    /// <summary>
    /// <see cref="WaitForAdmission"/> as a scope: <see cref="Ticket.Entered"/> says whether to compile, and disposing it
    /// releases what was admitted.
    /// </summary>
    public Ticket Enter(ulong hash, long sourceBytes, Func<bool> stopping) =>
        WaitForAdmission(hash, sourceBytes, stopping) ? new Ticket(this, sourceBytes, true) : new Ticket(null, 0, false);

    public readonly struct Ticket(MetalLinkedCompileAdmission? owner, long sourceBytes, bool entered) : IDisposable
    {
        /// <summary>A compile that does not ask for the admission.</summary>
        public static Ticket NotAsked => new(null, 0, true);

        public bool Entered => entered;

        public void Dispose() => owner?.Release(sourceBytes);
    }

    // Rate-limited: a first line always goes out, then at most one per LogInterval.
    private void Log(string line)
    {
        var last = Interlocked.Read(ref _lastLog);
        var now = Stopwatch.GetTimestamp();
        if (last != 0 && Stopwatch.GetElapsedTime(last, now) < LogInterval)
        {
            return;
        }

        if (Interlocked.CompareExchange(ref _lastLog, now, last) == last)
        {
            log(line);
        }
    }
}
