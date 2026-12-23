// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.IO;
using System.Text;

namespace SharpEmu.Logging;

/// <summary>
/// Copies this process's console output to a log file. Any thread that prints a line writes the file too, so a file
/// that can no longer be written (disk full, drive gone, closed at exit) must not throw into it: the copy ends there,
/// with one line on the console, and the console goes on.
/// </summary>
public sealed class ConsoleFileMirror : IDisposable
{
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
    /// Sends the console's output and errors through the mirror.
    /// </summary>
    public void Install()
    {
        Console.SetOut(Wrap(Console.Out));
        Console.SetError(Wrap(Console.Error));
    }

    public void Dispose()
    {
        lock (_sync)
        {
            CloseFile();
        }
    }

    internal TextWriter Wrap(TextWriter console) => new Writer(this, console);

    private void WriteFile(TextWriter console, string? value, bool line)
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
            console.WriteLine($"[LOG][WARN] The log file cannot be written any more and ends here: {exception.Message}");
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
