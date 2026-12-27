// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Globalization;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The pipelines the Metal compiler service goes away on when they are archived, kept in a file beside the archive (one
/// device and OS), so no later start tries one again. Such a pipeline only stays out of the archive, and is compiled at each
/// start as if there were none; trying it takes every other compile of that moment down, three times over
/// (<see cref="MetalCompilerService"/>).
/// <para>
/// macOS also kills the service when it is short of memory, whatever it compiles. A pipeline it went away on then is only
/// suspected (<see cref="MetalCompilerLoss.Unexplained"/>): this start leaves it alone and the next one tries it again. It is
/// listed for good when that one loses the service on it as well, and cleared when the service answers.
/// </para>
/// </summary>
internal sealed class MetalCrashingPipelines
{
    internal const string FileName = "compiler-crashes.txt";

    // How a line starts: a pipeline's key when it is listed, or one of these before the key.
    private const string Suspected = "? ";
    private const string Cleared = "+ ";

    private readonly ConcurrentDictionary<UInt128, byte> _keys = new();

    // Suspected, by this start (true) or by an earlier one.
    private readonly ConcurrentDictionary<UInt128, bool> _suspects = new();
    private readonly string _path;
    private readonly object _writeLock = new();

    public MetalCrashingPipelines(string directory)
    {
        _path = Path.Combine(directory, FileName);
        try
        {
            if (!File.Exists(_path))
            {
                return;
            }

            foreach (var line in File.ReadLines(_path))
            {
                Read(line);
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] The pipelines that crash the compiler are unknown: {exception.Message}");
        }
    }

    private void Read(string line)
    {
        var suspected = line.StartsWith(Suspected, StringComparison.Ordinal);
        var cleared = line.StartsWith(Cleared, StringComparison.Ordinal);
        var text = suspected || cleared ? line[2..] : line;
        var end = text.IndexOf(' ');
        if (!UInt128.TryParse(end < 0 ? text : text[..end], NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var key))
        {
            return;
        }

        if (suspected)
        {
            _suspects[key] = false;
        }
        else if (cleared)
        {
            _suspects.TryRemove(key, out _);
        }
        else
        {
            _keys.TryAdd(key, 0);
        }
    }

    public int Count => _keys.Count;

    /// <summary>Whether this start leaves the pipeline alone: it is listed, or this start has lost the service on it.</summary>
    public bool Contains(UInt128 key) => IsListed(key) || (!_suspects.IsEmpty && _suspects.GetValueOrDefault(key));

    /// <summary>Whether every later start leaves the pipeline alone too.</summary>
    public bool IsListed(UInt128 key) => !_keys.IsEmpty && _keys.ContainsKey(key);

    /// <summary>
    /// Remembers that the service went away on a pipeline, with what tells it apart for whoever reads the file. True when
    /// it is listed from now on, false when the next start tries it again.
    /// </summary>
    public bool Add(UInt128 key, string description, MetalCompilerLoss loss)
    {
        if (key == default || loss == MetalCompilerLoss.None)
        {
            return false;
        }

        if (loss == MetalCompilerLoss.Unexplained && !IsListed(key))
        {
            if (_suspects.TryAdd(key, true))
            {
                Write($"{Suspected}{Text(key)} {description.ReplaceLineEndings(" ")}");
                return false;
            }

            if (_suspects.GetValueOrDefault(key))
            {
                // This start's own, which says nothing new.
                return false;
            }
        }

        if (_keys.TryAdd(key, 0))
        {
            Write($"{Text(key)} {description.ReplaceLineEndings(" ")}");
        }

        return true;
    }

    /// <summary>The service answered for a pipeline: what took it away before was something else.</summary>
    public void Clear(UInt128 key)
    {
        if (!_suspects.IsEmpty && _suspects.TryRemove(key, out _))
        {
            Write($"{Cleared}{Text(key)}");
        }
    }

    private static string Text(UInt128 key) => key.ToString("x32", CultureInfo.InvariantCulture);

    private void Write(string line)
    {
        try
        {
            lock (_writeLock)
            {
                File.AppendAllText(_path, line + "\n");
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] What crashes the compiler could not be written: {exception.Message}");
        }
    }
}
