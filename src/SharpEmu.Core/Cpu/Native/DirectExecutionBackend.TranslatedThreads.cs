// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.Cpu.Translation;

namespace SharpEmu.Core.Cpu.Native;

// Another thread's guest registers, where guest code is translated. A signal or a suspended thread would show those of
// the translation, so the guest thread writes its own down (GuestRunner.TryCapture).
public sealed unsafe partial class DirectExecutionBackend
{
    private static readonly TimeSpan _captureTimeout = TimeSpan.FromMilliseconds(100);

    [ThreadStatic]
    private static TranslatedThread? _translatedThread;

    /// <summary>A host thread that runs translated code, found by <see cref="IDirectExecutionPlatform.CurrentThreadId"/>.</summary>
    private sealed class TranslatedThread
    {
        // Keeps a few words for each thread that has ended.
        private static readonly ConcurrentDictionary<uint, TranslatedThread> _threads = new();

        private readonly int _managedId = Environment.CurrentManagedThreadId;

        /// <summary>The innermost one: a guest callback inside an import has its own.</summary>
        public volatile GuestRunner? Runner;

        public static TranslatedThread Current => _translatedThread ??= _threads[GetCurrentThreadId()] = new TranslatedThread();

        public static bool TryCapture(uint hostThreadId, out GuestState state)
        {
            state = default;
            return _threads.TryGetValue(hostThreadId, out var thread) && thread.Runner is { } runner &&
                runner.TryCapture(out state, _captureTimeout, out var answered) && answered == thread._managedId;
        }
    }

    /// <summary>
    /// The registers of a guest thread as a Win64 CONTEXT record. A thread that waits in an import does not answer; nor
    /// is it in guest code then.
    /// </summary>
    private static bool TryCaptureTranslatedThread(nint threadHandle, void* contextRecord)
    {
        if (!TranslatedThread.TryCapture(ExecutionPlatform.GetThreadId(threadHandle), out var state))
        {
            return false;
        }

        var registers = (byte*)contextRecord;
        new ReadOnlySpan<ulong>(state.Gpr, 16).CopyTo(new Span<ulong>(registers + DirectExecutionFaultFrame.RaxOffset, 16));
        WriteCtxU64(contextRecord, CTX_RIP, state.Rip);
        WriteCtxU32(contextRecord, ContextEflagsOffset, state.Flags);
        new ReadOnlySpan<ulong>(state.Lower, 32).CopyTo(new Span<ulong>(registers + ContextVectorsOffset, 32));
        return true;
    }
}
