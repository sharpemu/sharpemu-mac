// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Gpu.Scheduling;

/// <summary>
/// A read of guest bytes that a GPU write still owes, refused because the wait for that write returned before the GPU got
/// there: the GPU host is stopping (its waits are cancelled, or its teardown ran out of time). Memory as it is would be the
/// bytes from before the write, so the read does not answer at all. Also thrown by a wait for the whole GPU that the stop
/// cut short, since what follows it (a data-share read, a label published after the work) takes every write as landed.
/// Thrown where the command processor reads or waits; the slice that asked ends there, as every other work of a stopping
/// host does.
/// </summary>
public sealed class UnlandedReadException : Exception
{
    public UnlandedReadException(string message)
        : base(message)
    {
    }

    /// <summary>
    /// A refusal handed to another thread (DeferredCommandThread): wrapped in this type rather than in an
    /// InvalidOperationException, which callers along the way catch as a failed shader or plan and go on from.
    /// </summary>
    public UnlandedReadException(string message, Exception inner)
        : base(message, inner)
    {
    }

    /// <summary>Whether <paramref name="exception"/> is, or wraps, a refused read: the stop, not a failure of the work.</summary>
    public static bool IsStop(Exception? exception)
    {
        for (var current = exception; current is not null; current = current.InnerException)
        {
            if (current is UnlandedReadException)
            {
                return true;
            }
        }

        return false;
    }
}
