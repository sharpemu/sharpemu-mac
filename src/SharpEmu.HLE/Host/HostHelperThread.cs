// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.Host;

/// <summary>
/// A helper thread a frame-deadline thread or the guest waits on (the GPU worker's program resolver, the
/// completion thread, the split's ring, call and inbound threads, the guest's vblank, timer and file threads): started natively at a QoS class
/// through <see cref="HostQosThread"/>, since a thread CoreCLR creates cannot take one later, and
/// as a managed background thread where that fails or is switched off.
/// </summary>
/// <remarks>
/// Left at the default class these threads queue behind a title's spinning job threads in the
/// other process while the worker waits on them. SHARPEMU_SPLIT_THREAD_QOS=0 starts them all as
/// managed threads, as before.
/// </remarks>
public sealed class HostHelperThread
{
    public static readonly bool QosEnabled =
        !string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_SPLIT_THREAD_QOS"), "0", StringComparison.Ordinal);

    private readonly HostQosThread? _native;
    private readonly Thread? _managed;

    private HostHelperThread(string name, HostQosThread? native, Thread? managed)
    {
        Name = name;
        _native = native;
        _managed = managed;
    }

    /// <summary>The name it was started with.</summary>
    public string Name { get; }

    /// <summary>Whether the thread runs at the class it asked for.</summary>
    public bool HasQos => _native is not null;

    public bool IsCurrentThread => _native?.IsCurrentThread ?? ReferenceEquals(Thread.CurrentThread, _managed);

    /// <summary>For tests: the runtime's object of this thread, null until it has started.</summary>
    internal Thread? ManagedThread => _native is null ? _managed : _native.ManagedThread;

    /// <summary>Waits for the body to return.</summary>
    public bool Join(TimeSpan timeout) =>
        _native?.Join((int)Math.Min(timeout.TotalMilliseconds, int.MaxValue)) ?? _managed!.Join(timeout);

    /// <summary>
    /// Waits up to <paramref name="timeout"/> for the body to return; reports the thread if it has not. Called on the
    /// thread itself it does not wait: that thread has not ended, so the answer is false.
    /// </summary>
    public bool JoinOrReport(TimeSpan timeout) => !IsCurrentThread && HostThreadLifetime.JoinOrReport(Name, Join, timeout);

    /// <param name="qos">The class it starts at; null starts a managed thread at the runtime's own class.</param>
    /// <param name="managedPriority">The priority of the managed thread that stands in where the class cannot be given.</param>
    public static HostHelperThread Start(string name, int stackBytes, Action body,
        HostThreadQos? qos = HostThreadQos.UserInteractive, ThreadPriority managedPriority = ThreadPriority.Normal)
    {
        ArgumentNullException.ThrowIfNull(body);
        // Counted while it runs (HostThreadLifetime), so a test sees whether its owner ended it.
        body = HostThreadLifetime.Tracked(name, body);
        if (QosEnabled && qos is { } wanted && HostQosThread.TryStart(name, wanted, stackBytes, body, out _) is { } native)
        {
            return new HostHelperThread(name, native, null);
        }

        var managed = new Thread(() => body(), stackBytes) { IsBackground = true, Name = name, Priority = managedPriority };
        managed.Start();
        return new HostHelperThread(name, null, managed);
    }
}
