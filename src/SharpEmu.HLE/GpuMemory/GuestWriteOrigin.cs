// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.GpuMemory;

/// <summary>What kind of code made a managed write into guest memory, for diagnostics.</summary>
public enum GuestWriteKind : uint
{
    Other = 0,
    AmprRead = 1,
    FileRead = 2,
    Memcpy = 3,
    GuestStore = 4,
}

/// <summary>
/// The kind of the managed write the calling thread is making, and the thread it is made for, so
/// the GPU caches can name the writer when a write has to wait (a writeback fence that stalls). A
/// thread acting for another - the GPU process answering the guest's call - enters the guest
/// thread's id. Diagnostics only: nothing decides on it.
/// </summary>
public static class GuestWriteOrigin
{
    [ThreadStatic]
    private static GuestWriteKind t_kind;

    [ThreadStatic]
    private static int t_remoteThreadId;

    public static GuestWriteKind Current => t_kind;

    /// <summary>The guest thread a remote write was made on; 0 for a write made on this thread.</summary>
    public static int RemoteThreadId => t_remoteThreadId;

    public static Scope Enter(GuestWriteKind kind, int remoteThreadId = 0)
    {
        var scope = new Scope(t_kind, t_remoteThreadId);
        t_kind = kind;
        t_remoteThreadId = remoteThreadId;
        return scope;
    }

    public static string Name(GuestWriteKind kind) => kind switch
    {
        GuestWriteKind.AmprRead => "ampr-read",
        GuestWriteKind.FileRead => "file-read",
        GuestWriteKind.Memcpy => "memcpy",
        GuestWriteKind.GuestStore => "guest-store",
        _ => "other",
    };

    /// <summary>"thread=12(name)" for this thread, "thread=guest:12" for a remote writer's.</summary>
    public static string DescribeThread()
    {
        if (t_remoteThreadId != 0)
        {
            return $"thread=guest:{t_remoteThreadId}";
        }

        var name = Thread.CurrentThread.Name;
        return string.IsNullOrEmpty(name)
            ? $"thread={Environment.CurrentManagedThreadId}"
            : $"thread={Environment.CurrentManagedThreadId}({name})";
    }

    public readonly struct Scope : IDisposable
    {
        private readonly GuestWriteKind _previousKind;
        private readonly int _previousThreadId;

        internal Scope(GuestWriteKind previousKind, int previousThreadId)
        {
            _previousKind = previousKind;
            _previousThreadId = previousThreadId;
        }

        public void Dispose()
        {
            t_kind = _previousKind;
            t_remoteThreadId = _previousThreadId;
        }
    }
}
