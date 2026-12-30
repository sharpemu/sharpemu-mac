// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics.CodeAnalysis;
using System.IO;
using System.Text;

namespace SharpEmu.Logging;

/// <summary>
/// Copies this process's console output to a log file. The thread that writes a line to the console writes the file
/// too (that of <see cref="ConsoleLineQueue"/>, or the one that prints), so a file that can no longer be written (disk
/// full, drive gone, closed at exit) must not throw into it: the copy ends there, with one line on the console, and
/// the console goes on.
/// </summary>
public sealed class ConsoleFileMirror : IDisposable
{
    private static readonly TimeSpan CrashLockTimeout = TimeSpan.FromSeconds(1);

    private static ConsoleFileMirror? _installed;

    // Ends the process; a test replaces it.
    internal static Action<string, Exception?> EndProcess = Environment.FailFast;

    private readonly object _sync = new();
    private TextWriter? _file;

    internal ConsoleFileMirror(TextWriter file) => _file = file;

    public static ConsoleFileMirror Open(string path, bool append)
    {
        var stream = new FileStream(
            path,
            append ? FileMode.Append : FileMode.Create,
            FileAccess.Write,
            FileShare.ReadWrite,
            bufferSize: 4096,
            FileOptions.SequentialScan);
        return new ConsoleFileMirror(new StreamWriter(stream, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false))
        {
            AutoFlush = true,
        });
    }

    /// <summary>
    /// Sends the console's output and errors through the mirror. The runtime prints an unhandled exception straight to
    /// the error descriptor, past <see cref="Console.Error"/>, so the file gets a copy of its own: without it the log
    /// of a crashed run ended with no reason.
    /// </summary>
    public void Install()
    {
        Volatile.Write(ref _installed, this);
        Console.SetOut(Wrap(Console.Out));
        Console.SetError(Wrap(Console.Error));
        AppDomain.CurrentDomain.UnhandledException += (_, arguments) =>
        {
            ConsoleLineQueue.FlushInstalled();
            WriteLastLine($"Unhandled exception. {arguments.ExceptionObject}");
        };
    }

    /// <summary>
    /// <see cref="Environment.FailFast(string, Exception)"/> with its reason in the log file: the runtime prints it to
    /// the error descriptor only, and no event is raised.
    /// </summary>
    [DoesNotReturn]
    public static void FailFast(string message, Exception? exception = null)
    {
        ConsoleLineQueue.FlushInstalled();
        Volatile.Read(ref _installed)?.WriteLastLine($"Process terminated. {message}{(exception is null ? null : Environment.NewLine + exception)}");
        EndProcess(message, exception);
        throw new InvalidOperationException(message, exception);
    }

    public void Dispose()
    {
        lock (_sync)
        {
            CloseFile();
        }
    }

    internal TextWriter Wrap(TextWriter console) => new Writer(this, console);

    internal void WriteLastLine(string text)
    {
        // The crashing process must end even if a thread is stuck in a write.
        var taken = false;
        try
        {
            Monitor.TryEnter(_sync, CrashLockTimeout, ref taken);
            if (taken)
            {
                WriteFile(console: null, text, line: true);
            }
        }
        finally
        {
            if (taken)
            {
                Monitor.Exit(_sync);
            }
        }
    }

    private void WriteFile(TextWriter? console, string? value, bool line)
    {
        if (_file is not { } file)
        {
            return;
        }

        try
        {
            if (line)
            {
                file.WriteLine(value);
            }
            else
            {
                file.Write(value);
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ObjectDisposedException)
        {
            CloseFile();
            console?.WriteLine($"[LOG][WARN] The log file cannot be written any more and ends here: {exception.Message}");
        }
    }

    private void CloseFile()
    {
        var file = _file;
        _file = null;
        try
        {
            file?.Dispose();
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ObjectDisposedException)
        {
            // What it still buffered cannot be written either.
        }
    }

    private sealed class Writer(ConsoleFileMirror mirror, TextWriter console) : TextWriter
    {
        public override Encoding Encoding => console.Encoding;

        public override void Write(char value)
        {
            lock (mirror._sync)
            {
                console.Write(value);
                mirror.WriteFile(console, value.ToString(), line: false);
            }
        }

        public override void Write(string? value)
        {
            lock (mirror._sync)
            {
                console.Write(value);
                mirror.WriteFile(console, value, line: false);
            }
        }

        public override void WriteLine(string? value)
        {
            lock (mirror._sync)
            {
                console.WriteLine(value);
                mirror.WriteFile(console, value, line: true);
            }
        }

        public override void Flush()
        {
            lock (mirror._sync)
            {
                console.Flush();
            }
        }
    }
}
