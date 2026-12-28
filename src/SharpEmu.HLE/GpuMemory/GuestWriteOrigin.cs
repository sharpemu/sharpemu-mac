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
/// The kind of the managed write the calling thread is making, so the GPU caches can name the writer
/// when a write has to wait (a writeback fence that stalls). Diagnostics only: nothing decides on it.
/// </summary>
public static class GuestWriteOrigin
{
    [ThreadStatic]
    private static GuestWriteKind t_kind;

    public static GuestWriteKind Current => t_kind;

    public static Scope Enter(GuestWriteKind kind)
    {
        var scope = new Scope(t_kind);
        t_kind = kind;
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

    /// <summary>"thread=12(name)" for this thread.</summary>
    public static string DescribeThread()
    {
        var name = Thread.CurrentThread.Name;
        return string.IsNullOrEmpty(name)
            ? $"thread={Environment.CurrentManagedThreadId}"
            : $"thread={Environment.CurrentManagedThreadId}({name})";
    }

    public readonly struct Scope : IDisposable
    {
        private readonly GuestWriteKind _previousKind;

        internal Scope(GuestWriteKind previousKind)
        {
            _previousKind = previousKind;
        }

        public void Dispose()
        {
            t_kind = _previousKind;
        }
    }
}
