// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Runtime.CompilerServices;

namespace SharpEmu.HLE.Host;

/// <summary>
/// The host's helper threads still running, counted by kind (the thread's name without its index),
/// and the bounded join their owners end them with.
/// </summary>
/// <remarks>
/// An owner that started a thread ends it when it is disposed. The counts let a test see that it did:
/// a render host the scene tests made and disposed by the hundred left its command stream and program
/// resolve threads parked, some two thousand of them by the end of a run, waking on timed waits.
/// A thread that does not end in time is reported once and left: a shutdown never waits forever.
/// </remarks>
public static class HostThreadLifetime
{
    private static readonly ConcurrentDictionary<string, StrongBox<int>> _live = new(StringComparer.Ordinal);

    /// <summary>The kind a thread named <paramref name="name"/> is counted under: the name without a trailing index.</summary>
    public static string KindOf(string name) => name.TrimEnd(' ', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9');

    /// <summary>Counts the calling thread as running under <paramref name="name"/>'s kind until the scope ends.</summary>
    public static Scope Enter(string name)
    {
        var box = _live.GetOrAdd(KindOf(name), static _ => new StrongBox<int>());
        Interlocked.Increment(ref box.Value);
        return new Scope(box);
    }

    /// <summary>Runs <paramref name="body"/> counted under <paramref name="name"/>'s kind.</summary>
    public static Action Tracked(string name, Action body) => () =>
    {
        using var scope = Enter(name);
        body();
    };

    /// <summary>How many threads of <paramref name="kind"/> are running.</summary>
    public static int Live(string kind) =>
        _live.TryGetValue(KindOf(kind), out var box) ? Volatile.Read(ref box.Value) : 0;

    /// <summary>Every kind ever counted and how many of it run now.</summary>
    public static IReadOnlyDictionary<string, int> Snapshot() =>
        _live.ToDictionary(pair => pair.Key, pair => Volatile.Read(ref pair.Value.Value), StringComparer.Ordinal);

    /// <summary>
    /// Waits up to <paramref name="timeout"/> for a thread to end (<paramref name="join"/> answers whether it
    /// did); one that has not is reported with its name and left running.
    /// </summary>
    public static bool JoinOrReport(string name, Func<TimeSpan, bool> join, TimeSpan timeout)
    {
        ArgumentNullException.ThrowIfNull(join);
        if (join(timeout))
        {
            return true;
        }

        Console.Error.WriteLine(FormattableString.Invariant(
            $"[HOST][WARN] The thread \"{name}\" did not end within {timeout.TotalMilliseconds:F0} ms of its owner's shutdown; it is left running."));
        return false;
    }

    /// <summary>
    /// <see cref="JoinOrReport(string, Func{TimeSpan, bool}, TimeSpan)"/> for a managed thread. The calling thread is
    /// not joined (it would wait for itself the whole timeout): it has not ended, so the answer is false.
    /// </summary>
    public static bool JoinOrReport(Thread thread, TimeSpan timeout)
    {
        ArgumentNullException.ThrowIfNull(thread);
        return !ReferenceEquals(Thread.CurrentThread, thread) && JoinOrReport(thread.Name ?? "unnamed", thread.Join, timeout);
    }

    public readonly struct Scope : IDisposable
    {
        private readonly StrongBox<int>? _box;

        internal Scope(StrongBox<int> box) => _box = box;

        public void Dispose()
        {
            if (_box is not null)
            {
                Interlocked.Decrement(ref _box.Value);
            }
        }
    }
}
