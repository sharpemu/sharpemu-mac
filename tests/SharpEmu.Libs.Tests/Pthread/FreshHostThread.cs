// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.ExceptionServices;

namespace SharpEmu.Libs.Tests.Pthread;

/// <summary>
/// Runs a test body on a new host thread. Per-thread pthread state (cancel state and type, a
/// pending cancel) is keyed by the host thread's handle, and xUnit reuses its worker threads, so a
/// body that assumes the defaults or leaves state behind must not share a thread with other tests.
/// </summary>
internal static class FreshHostThread
{
    public static void Run(Action body)
    {
        ExceptionDispatchInfo? failure = null;
        var thread = new Thread(() =>
        {
            try
            {
                body();
            }
            catch (Exception exception)
            {
                failure = ExceptionDispatchInfo.Capture(exception);
            }
        });
        thread.Start();
        thread.Join();
        failure?.Throw();
    }
}
