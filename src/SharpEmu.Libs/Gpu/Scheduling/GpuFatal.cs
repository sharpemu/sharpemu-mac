// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Gpu.Scheduling;

/// <summary>A reported GPU failure; callers must let it terminate execution.</summary>
public sealed class GpuFatalException(string message, Exception? innerException = null)
    : InvalidOperationException(message, innerException);

/// <summary>
/// How the GPU engine gives up. Every backend and every layer of the shared
/// engine reports a fatal error the same way, so the helper carries no backend
/// dependency of its own; the Vulkan submission scheduler forwards its own
/// Fatal to this one.
/// </summary>
public static class GpuFatal
{
    internal static Action<string> OnFatal = message => SharpEmu.Logging.ConsoleFileMirror.FailFast(message);

    // Set on a thread that does work ahead of the render thread: there a fatal condition only
    // abandons that work, which the render thread then does itself and fails on if it is real.
    [ThreadStatic]
    internal static bool ThrowOnFatal;

    public sealed class AbandonedWorkException(string message) : Exception(message);

    /// <summary>
    /// Whether this thread is doing work ahead of need (<see cref="ThrowOnFatal"/>): a backend
    /// may abandon it rather than block, for example rather than wait for the GPU.
    /// </summary>
    public static bool IsSpeculative => ThrowOnFatal;

    /// <summary>
    /// Runs work done ahead of need on any thread with <see cref="ThrowOnFatal"/> set: a fatal
    /// condition inside it abandons the work instead of ending the process, and whoever needs the
    /// result does the work itself and fails on it if it is real.
    /// </summary>
    public static T Speculatively<T>(Func<T> work)
    {
        var previous = ThrowOnFatal;
        ThrowOnFatal = true;
        try
        {
            return work();
        }
        finally
        {
            ThrowOnFatal = previous;
        }
    }

    /// <summary>
    /// Runs shared work that is not ahead of need with <see cref="ThrowOnFatal"/> cleared, on a thread that may be inside
    /// <see cref="Speculatively{T}"/>: work queued for everyone that a speculative caller happens to run itself (a backend's
    /// queued shader library compile, run inline instead of waiting for a pool thread) fails for real, as it would on the
    /// thread it was queued for, instead of being abandoned and keeping the abandonment as its outcome for every later caller.
    /// </summary>
    public static void NotSpeculatively(Action work)
    {
        var previous = ThrowOnFatal;
        ThrowOnFatal = false;
        try
        {
            work();
        }
        finally
        {
            ThrowOnFatal = previous;
        }
    }

    /// <summary>
    /// Begins work that is not ahead of need, on a thread that may be in the middle of something else (a backend playing
    /// recorded GPU work): until the scope is disposed a fatal condition is real, and <paramref name="describe"/> prints
    /// what the work was in front of it.
    /// </summary>
    public static WorkScope EnterWork(Action describe)
    {
        var scope = new WorkScope(ThrowOnFatal, BeforeFatal);
        var outer = BeforeFatal;
        ThrowOnFatal = false;
        BeforeFatal = outer is null ? describe : () =>
        {
            describe();
            outer();
        };
        return scope;
    }

    /// <summary>What <see cref="EnterWork"/> puts back.</summary>
    public readonly struct WorkScope : IDisposable
    {
        private readonly bool _throwOnFatal;
        private readonly Action? _beforeFatal;

        internal WorkScope(bool throwOnFatal, Action? beforeFatal) => (_throwOnFatal, _beforeFatal) = (throwOnFatal, beforeFatal);

        public void Dispose() => (ThrowOnFatal, BeforeFatal) = (_throwOnFatal, _beforeFatal);
    }

    /// <summary>
    /// Run once on this thread before a fatal ends the process. <see cref="OnFatal"/> fails
    /// fast, so neither an exception filter nor a catch above the throw ever sees the fatal;
    /// the command stream worker registers what it has to print while it runs a slice.
    /// </summary>
    [ThreadStatic]
    internal static Action? BeforeFatal;

    /// <summary>
    /// Reports the fatal error, then returns an exception for the caller to
    /// throw so control stops there.
    /// </summary>
    /// <remarks>Backend contract.</remarks>
    public static Exception Fatal(string message) => Fatal(message, null);

    // Verify mismatches (a verify mode found a fast path handing out other results than a full resolution) raised on a
    // speculative thread: that work is abandoned like any other, so each is counted here as well, for the prefetch PERF
    // line (abandoned_verify=), instead of disappearing among the plain abandons.
    private static long _speculativeVerifyFailures;

    public static long TakeSpeculativeVerifyFailures() => Interlocked.Exchange(ref _speculativeVerifyFailures, 0);

    // Fatal for a verify mismatch: on a speculative thread also counted (TakeSpeculativeVerifyFailures).
    public static Exception VerifyFailed(string message)
    {
        if (ThrowOnFatal)
        {
            Interlocked.Increment(ref _speculativeVerifyFailures);
        }

        return Fatal(message, null);
    }

    /// <summary>Reports a GPU failure without losing its original cause.</summary>
    public static Exception Fatal(string message, Exception? innerException)
    {
        if (ThrowOnFatal)
        {
            throw new AbandonedWorkException(message);
        }

        if (BeforeFatal is { } beforeFatal)
        {
            BeforeFatal = null;
            try
            {
                beforeFatal();
            }
            catch (Exception exception)
            {
                Console.Error.WriteLine($"[GPU][FATAL] The pre-fatal report failed: {exception.GetType().Name}: {exception.Message}");
            }
        }

        var diagnostic = innerException is null ? message : $"{message}{Environment.NewLine}{innerException}";
        Console.Error.WriteLine($"[GPU][FATAL] {diagnostic}");
        OnFatal(diagnostic);
        return new GpuFatalException(message, innerException);
    }
}
