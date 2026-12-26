// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;

namespace SharpEmu.Core.Cpu.Native;

/// <summary>
/// Where each guest thread last called the emulator, for the report of a game that crashed or stopped: the thread that
/// ends a game is often only a watchdog, and what it noticed is another thread that waits for something.
/// </summary>
internal static class GuestThreadReport
{
    /// <param name="Name">The guest's name of the thread.</param>
    /// <param name="State">What the thread does as far as the scheduler knows, with what it waits for.</param>
    /// <param name="Call">The last call, with its first arguments.</param>
    /// <param name="Frames">Who made the call, innermost first.</param>
    internal readonly record struct Entry(string Name, string State, string Call, string Frames);

    /// <summary>
    /// One line per place. Worker threads idle in the same place by the dozen, so those share a line; places with the
    /// fewest threads come first, because the thread that matters is rarely one of many.
    /// </summary>
    internal static IEnumerable<string> Lines(IEnumerable<Entry> entries, int maxLines)
    {
        var places = entries
            .GroupBy(static entry => (entry.State, entry.Call, entry.Frames))
            .Select(static group => (group.Key, Names: group.Select(static entry => entry.Name).ToArray()))
            .OrderBy(static place => place.Names.Length)
            .ToArray();
        foreach (var (key, names) in places.Take(maxLines))
        {
            var line = new StringBuilder();
            line.Append(names.Length == 1 ? names[0] : $"{names.Length} threads ({string.Join(", ", names.Take(3))}{(names.Length > 3 ? ", ..." : string.Empty)})");
            line.Append($": {key.State}, last call {key.Call}");
            if (key.Frames.Length != 0)
            {
                line.Append(" from ").Append(key.Frames);
            }
            yield return line.ToString();
        }

        if (places.Length > maxLines)
        {
            yield return $"and {places.Skip(maxLines).Sum(static place => place.Names.Length)} more threads in {places.Length - maxLines} places";
        }
    }
}
