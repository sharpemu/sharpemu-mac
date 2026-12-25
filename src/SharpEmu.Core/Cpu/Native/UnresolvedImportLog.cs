// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Text;
using SharpEmu.HLE;

namespace SharpEmu.Core.Cpu.Native;

/// <summary>
/// Counts the calls to imports that no library exports and decides which of them are written to the log. A title can
/// call one on every frame: the first calls are written with their arguments, then only the 10th, 100th, 1000th and so
/// on, and <see cref="Summarize"/> gives the total per import for the end of the run.
/// </summary>
internal sealed class UnresolvedImportLog
{
    // The first calls show whether the arguments change.
    private const long AlwaysLoggedCalls = 3;
    private const int MaxSummaryImports = 40;

    private readonly ConcurrentDictionary<string, Import> _imports = new(StringComparer.Ordinal);
    private int _summaryTaken;

    private sealed class Import(string nid)
    {
        public long Calls;

        public string Name { get; } = Describe(nid);

        public string Error { get; } = $"Missing HLE export for NID: {nid} ({Describe(nid)})";
    }

    /// <summary>
    /// The symbol name of an import NID from the aerolib catalog (scripts/ps5_names.txt); "?" when the catalog does not
    /// know it.
    /// </summary>
    public static string Describe(string nid) => Aerolib.Instance.TryGetName(nid, out var name) ? name : "?";

    /// <summary>
    /// Counts a call. Returns whether to log it; <paramref name="call"/> is its number, from 1.
    /// </summary>
    public bool Record(string nid, out long call, out string error)
    {
        var import = _imports.GetOrAdd(nid, static key => new Import(key));
        call = Interlocked.Increment(ref import.Calls);
        error = import.Error;
        return call <= AlwaysLoggedCalls || IsPowerOfTen(call);
    }

    /// <summary>The imports and their number of calls, the most called first; null when there were none.</summary>
    public string? Summarize()
    {
        var imports = _imports
            .Select(static pair => (Nid: pair.Key, pair.Value.Name, Calls: Interlocked.Read(ref pair.Value.Calls)))
            .OrderByDescending(static import => import.Calls)
            .ThenBy(static import => import.Nid, StringComparer.Ordinal)
            .ToArray();
        if (imports.Length == 0)
        {
            return null;
        }

        var text = new StringBuilder($"Unresolved imports called in this run: {imports.Length}.");
        foreach (var (nid, name, calls) in imports.Take(MaxSummaryImports))
        {
            text.Append($" {name} ({nid}) x{calls};");
        }

        if (imports.Length > MaxSummaryImports)
        {
            text.Append($" and {imports.Length - MaxSummaryImports} more;");
        }

        text.Length--;
        return text.ToString();
    }

    /// <summary>
    /// <see cref="Summarize"/> for the first caller after a <see cref="Clear"/>, null for the others: a run that is told
    /// to stop may never return, and one that does return has said it already.
    /// </summary>
    public string? TakeSummary() => Interlocked.Exchange(ref _summaryTaken, 1) == 0 ? Summarize() : null;

    public void Clear()
    {
        _imports.Clear();
        Volatile.Write(ref _summaryTaken, 0);
    }

    private static bool IsPowerOfTen(long value)
    {
        while (value % 10 == 0)
        {
            value /= 10;
        }

        return value == 1;
    }
}
