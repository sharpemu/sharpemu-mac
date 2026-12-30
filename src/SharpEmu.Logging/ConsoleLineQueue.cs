// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.IO;
using System.Text;

namespace SharpEmu.Logging;

/// <summary>
/// Takes what the process prints and writes it on a thread of its own, so a thread that logs (the GPU worker, a guest
/// thread) never waits for a pipe, a disk or another thread's line. Order is kept. <see cref="TextWriter.Flush"/> on the
/// console writes everything printed so far before it returns, on the thread that calls it: the fault handlers do that
/// before the process dies. When the reader cannot keep up, lines beyond <see cref="DefaultLimit"/> characters are left
/// out, and one line says how many. SHARPEMU_ASYNC_LOG=0 writes on the printing thread, as before.
/// </summary>
public sealed class ConsoleLineQueue
{
    public const string EnvironmentVariable = "SHARPEMU_ASYNC_LOG";
    internal const int DefaultLimit = 32 * 1024 * 1024;
    private const int BatchCharacters = 64 * 1024;

    // Lines come in groups: what follows the first one shares its write.
    private const int GatherMilliseconds = 10;
    private static readonly TimeSpan FlushTimeout = TimeSpan.FromSeconds(1);

    private static ConsoleLineQueue? _installed;

    private readonly record struct Entry(TextWriter Target, string Text, bool Line);

    private readonly ConcurrentQueue<Entry> _entries = new();
    private readonly AutoResetEvent _work = new(false);
    private readonly object _writing = new();
    private readonly StringBuilder _batch = new();
    private readonly long _limit;
    private long _characters;
    private long _leftOut;
    private int _asleep;
    private volatile bool _stopped;

    internal ConsoleLineQueue(long limit = DefaultLimit)
    {
        _limit = limit;
        new Thread(Run) { IsBackground = true, Name = "SharpEmu log", Priority = ThreadPriority.BelowNormal }.Start();
    }

    /// <summary>Puts the queue in front of the console, over a log file's mirror when one is installed. A stream that
    /// goes to a terminal stays direct: colours are set on the terminal itself, between the writes.</summary>
    public static void Install()
    {
        if (_installed is not null || Environment.GetEnvironmentVariable(EnvironmentVariable) == "0" ||
            (!Console.IsOutputRedirected && !Console.IsErrorRedirected))
        {
            return;
        }

        var queue = new ConsoleLineQueue();
        if (Console.IsOutputRedirected)
        {
            Console.SetOut(queue.Wrap(Console.Out));
        }

        if (Console.IsErrorRedirected)
        {
            Console.SetError(queue.Wrap(Console.Error));
        }

        Volatile.Write(ref _installed, queue);
        AppDomain.CurrentDomain.UnhandledException += static (_, _) => FlushInstalled();
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => StopInstalled();
    }

    /// <summary>Writes what is queued; nothing without an installed queue.</summary>
    public static void FlushInstalled() => Volatile.Read(ref _installed)?.Flush();

    /// <summary>Writes what is queued. From here on a line is written by the thread that prints it.</summary>
    public static void StopInstalled() => Volatile.Read(ref _installed)?.Stop();

    internal TextWriter Wrap(TextWriter target) => new Writer(this, target);

    internal void Stop()
    {
        _stopped = true;
        Flush();
    }

    // The process may be dying with a thread stuck in a write, so the wait for that thread has an end.
    internal void Flush()
    {
        if (!Monitor.TryEnter(_writing, FlushTimeout))
        {
            return;
        }

        try
        {
            WriteQueued();
        }
        finally
        {
            Monitor.Exit(_writing);
        }
    }

    private void Add(TextWriter target, string text, bool line)
    {
        if (!_stopped && Volatile.Read(ref _characters) >= _limit)
        {
            Interlocked.Increment(ref _leftOut);
            return;
        }

        _entries.Enqueue(new Entry(target, text, line));
        // After the entry and with a full fence: the thread that goes to sleep looks at the queue once more behind its flag.
        Interlocked.Add(ref _characters, text.Length + 1);
        if (_stopped)
        {
            Flush();
        }
        else if (Volatile.Read(ref _asleep) != 0 && Interlocked.Exchange(ref _asleep, 0) != 0)
        {
            _work.Set();
        }
    }

    private void Run()
    {
        while (true)
        {
            lock (_writing)
            {
                WriteQueued();
            }

            Interlocked.Exchange(ref _asleep, 1);
            if (_entries.IsEmpty)
            {
                _work.WaitOne();
                Thread.Sleep(GatherMilliseconds);
            }

            Volatile.Write(ref _asleep, 0);
        }
    }

    // Called inside _writing.
    private void WriteQueued()
    {
        TextWriter? target = null;
        while (_entries.TryDequeue(out var entry))
        {
            Interlocked.Add(ref _characters, -(entry.Text.Length + 1));
            if (target is not null && (!ReferenceEquals(target, entry.Target) || _batch.Length >= BatchCharacters))
            {
                WriteBatch(target);
            }

            target = entry.Target;
            _batch.Append(entry.Text);
            if (entry.Line)
            {
                _batch.Append(target.NewLine);
            }

            if (Volatile.Read(ref _leftOut) != 0)
            {
                _batch.Append($"[LOG][WARN] {Interlocked.Exchange(ref _leftOut, 0)} lines are missing here: they came faster than the log could be written.");
                _batch.Append(target.NewLine);
            }
        }

        if (target is not null)
        {
            WriteBatch(target);
        }
    }

    private void WriteBatch(TextWriter target)
    {
        var text = _batch.ToString();
        _batch.Clear();
        try
        {
            target.Write(text);
            target.Flush();
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ObjectDisposedException)
        {
            // The console itself is gone: there is nowhere left to say so, and the game goes on.
        }
    }

    // Every overload that a caller uses hands over whole strings: TextWriter's own versions go through Write(char).
    private sealed class Writer : TextWriter
    {
        private readonly ConsoleLineQueue _queue;
        private readonly TextWriter _target;

        public Writer(ConsoleLineQueue queue, TextWriter target)
        {
            _queue = queue;
            _target = target;
            CoreNewLine = target.NewLine.ToCharArray();
        }

        public override Encoding Encoding => _target.Encoding;

        public override void Write(char value) => _queue.Add(_target, value.ToString(), line: false);

        public override void Write(string? value)
        {
            if (!string.IsNullOrEmpty(value))
            {
                _queue.Add(_target, value, line: false);
            }
        }

        public override void Write(char[] buffer, int index, int count) => Write(new string(buffer, index, count));

        public override void Write(ReadOnlySpan<char> buffer) => Write(new string(buffer));

        public override void WriteLine() => _queue.Add(_target, string.Empty, line: true);

        public override void WriteLine(string? value) => _queue.Add(_target, value ?? string.Empty, line: true);

        public override void WriteLine(ReadOnlySpan<char> buffer) => WriteLine(new string(buffer));

        public override void Flush() => _queue.Flush();
    }
}
