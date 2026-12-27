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
/// </summary>
internal sealed class MetalCrashingPipelines
{
    internal const string FileName = "compiler-crashes.txt";

    private readonly ConcurrentDictionary<UInt128, byte> _keys = new();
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
                var end = line.IndexOf(' ');
                if (UInt128.TryParse(end < 0 ? line : line[..end], NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var key))
                {
                    _keys.TryAdd(key, 0);
                }
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] The pipelines that crash the compiler are unknown: {exception.Message}");
        }
    }

    public int Count => _keys.Count;

    public bool Contains(UInt128 key) => !_keys.IsEmpty && _keys.ContainsKey(key);

    /// <summary>Remembers a pipeline, with what tells it apart for whoever reads the file.</summary>
    public void Add(UInt128 key, string description)
    {
        if (key == default || !_keys.TryAdd(key, 0))
        {
            return;
        }

        try
        {
            lock (_writeLock)
            {
                File.AppendAllText(_path, $"{key.ToString("x32", CultureInfo.InvariantCulture)} {description.ReplaceLineEndings(" ")}\n");
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] A pipeline that crashes the compiler is not remembered: {exception.Message}");
        }
    }
}
