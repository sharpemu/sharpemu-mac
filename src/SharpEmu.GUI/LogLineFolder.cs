// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;

namespace SharpEmu.GUI;

/// <summary>
/// Folds a line that keeps coming back into "Repeated N times". A game stuck on one message prints it millions of times,
/// which pushed everything that explains it out of the console and made the log file too large to send. Other lines in
/// between do not end a run, so a flood that alternates with a second line folds too. Not thread-safe.
/// </summary>
internal sealed class LogLineFolder
{
    /// <summary>A run goes on while the line comes back within this many lines...</summary>
    internal const int WindowLines = 16;

    /// <summary>...and within this time: a line every few seconds is a rhythm worth seeing, not a flood.</summary>
    internal const long WindowMilliseconds = 2000;

    /// <summary>The first lines of a run are passed on as they are.</summary>
    internal const int LinesShown = 3;

    private readonly List<Run> _runs = new(WindowLines + 1);
    private long _lineNumber;

    /// <summary>Whether lines were held back that no "Repeated" line has told of yet.</summary>
    public bool HasHeldLines => _runs.Exists(static run => run.Held);

    public void Add(string line, long nowMilliseconds, Action<string> emit)
    {
        if (string.IsNullOrWhiteSpace(line))
        {
            emit(line);
            return;
        }

        _lineNumber++;
        EndRuns(run => _lineNumber - run.LastLine > WindowLines || nowMilliseconds - run.LastSeen > WindowMilliseconds, emit);
        var run = _runs.Find(candidate => string.Equals(candidate.Text, line, StringComparison.Ordinal));
        if (run is null)
        {
            _runs.Add(run = new Run(line));
        }

        run.LastLine = _lineNumber;
        run.LastSeen = nowMilliseconds;
        run.Count++;
        if (run.Count <= LinesShown)
        {
            run.Told = run.Count;
            emit(line);
        }
        else if (IsPowerOfTen(run.Count))
        {
            run.Told = run.Count;
            emit(Describe(run, " so far"));
        }
    }

    /// <summary>Ends the runs that have gone quiet. Call it now and then while no lines come.</summary>
    public void EndQuietRuns(long nowMilliseconds, Action<string> emit) =>
        EndRuns(run => nowMilliseconds - run.LastSeen > WindowMilliseconds, emit);

    /// <summary>Ends every run: the game exited or the file closes.</summary>
    public void EndAllRuns(Action<string> emit) => EndRuns(static _ => true, emit);

    /// <summary>Forgets everything: a new log begins.</summary>
    public void Clear() => _runs.Clear();

    private void EndRuns(Predicate<Run> ended, Action<string> emit)
    {
        for (var index = 0; index < _runs.Count;)
        {
            var run = _runs[index];
            if (!ended(run))
            {
                index++;
                continue;
            }

            _runs.RemoveAt(index);
            if (run.Held)
            {
                emit(Describe(run, string.Empty));
            }
        }
    }

    private static string Describe(Run run, string soFar) =>
        string.Create(CultureInfo.InvariantCulture, $"[LOG] Repeated {run.Count:N0} times{soFar}: {run.Text}");

    private static bool IsPowerOfTen(long value)
    {
        while (value % 10 == 0)
        {
            value /= 10;
        }

        return value == 1;
    }

    private sealed class Run(string text)
    {
        public readonly string Text = text;
        public long Count;
        public long Told;
        public long LastLine;
        public long LastSeen;

        public bool Held => Count > Told;
    }
}
