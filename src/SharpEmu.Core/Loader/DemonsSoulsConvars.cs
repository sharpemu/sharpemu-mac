// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using System.Text.RegularExpressions;

namespace SharpEmu.Core.Loader;

/// <summary>
/// Turns off Demon's Souls' (PPSA01342) XPR index-buffer culling through the engine's own convar.
/// With <c>doIndexBufferCulling</c> on, the title runs a compute pass that culls every object's
/// triangles before drawing it, ~2800 small dispatches a frame in Boletaria 1-1; with it off the
/// GPU draws the unculled triangles and the pass is gone.
/// <para>The engine builds its command line from <c>$/CoreData/EngineSupport/DefaultCmdLineArgs.txt</c>
/// at start-up (<c>$/</c> is /app0; v01.004 reads it at 0x853792 through the loader at 0x84A7D0,
/// which splits the file on CR and LF and parses <c>+name=value</c> commands; the title's
/// <c>CmdLine:</c> log line lists them; they run when the main loop starts, after the renderer
/// has registered the convar, whose byte is read every frame). The served copy of that file gets one more line,
/// <see cref="ConvarCommand"/>, appended in the file's own line ending; nothing is written to disk.
/// A file that already carries a <c>+doIndexBufferCulling</c> command outside a <c>//</c> comment
/// is left as it is, so a value put there by hand wins. Only this file is looked at: the other
/// command-line sources are on /hostapp (<c>#/</c>), which a retail install does not have, namely
/// <c>#/CommandLineArgs.txt</c>, which the shipped file loads before the appended line, and the
/// debug menu's save file <c>#/savedCmdArgs.txt</c>.</para>
/// <para>The served file grows, which <see cref="SharpEmu.HLE.FileSystem.App0FileOverlay"/> allows
/// for a file served from an archive-mounted /app0 (a .zar) but not for one on disk, which is
/// served at its own length: there the command takes the place of the file's last comment line
/// long enough to hold it and a newline (<see cref="MergeInPlace"/>; the rest of that line stays
/// a <c>//</c> comment). A file on disk without such a line logs a warning and keeps the culling.</para>
/// <see cref="EnvironmentVariable"/>=1 keeps the game's culling.
/// </summary>
internal static class DemonsSoulsConvars
{
    public const string EnvironmentVariable = "SHARPEMU_DS_INDEX_BUFFER_CULLING";
    public const string TitleId = DemonsSoulsIdleNapPatch.TitleId;
    public const string ConvarName = "doIndexBufferCulling";
    public const string ConvarCommand = "+" + ConvarName + "=false";
    public const string ArgsGuestPath = "/app0/CoreData/EngineSupport/DefaultCmdLineArgs.txt";

    internal enum Outcome
    {
        /// <summary>Not Demon's Souls, or no /app0.</summary>
        NotApplicable,

        /// <summary><see cref="EnvironmentVariable"/>=1: the game's culling stays.</summary>
        KeptBySwitch,

        /// <summary>The file already sets the convar; its value stands.</summary>
        AlreadySet,

        /// <summary>The file is not in /app0, so there is nothing to serve it from.</summary>
        Absent,

        /// <summary>The file is on disk, where a served copy must keep the file's length.</summary>
        CannotGrow,

        Injected,

        /// <summary>The file is on disk: the command replaced a comment line at the file's length.</summary>
        InjectedInPlace,
    }

    // "+doIndexBufferCulling" as a command: '+' and the name, then '=', blank or the end, on a
    // line (the engine splits on CR and LF) with no "//" before it. A commented-out command sets
    // nothing, so it does not count.
    private static readonly Regex ExistingCommand = new(
        @"(?:^|(?<=[\r\n]))(?:(?!//)[^\r\n])*\+" + ConvarName + @"(?=[\s=]|$)",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    internal static bool KeepsCulling(string? switchValue) =>
        string.Equals(switchValue?.Trim(), "1", StringComparison.Ordinal);

    internal static string HostPath(string app0Root) =>
        Path.Combine(app0Root, "CoreData", "EngineSupport", "DefaultCmdLineArgs.txt");

    /// <summary>Serves the title's command-line file with the convar turned off; called once at load.</summary>
    public static Outcome Apply(string? titleId)
    {
        var app0Root = EngineResolution.App0Root;
        var outcome = Apply(
            titleId,
            app0Root,
            KeepsCulling(Environment.GetEnvironmentVariable(EnvironmentVariable)),
            path => EngineResolution.TryReadApp0File(path),
            (path, content) => EngineResolution.TryReplaceApp0File(path, content, "Demon's Souls " + ConvarCommand));
        Report(outcome, outcome == Outcome.Absent && ExistsInApp0(HostPath(app0Root!)));
        return outcome;
    }

    /// <summary>The decision, with the file access passed in: <paramref name="read"/> returns the
    /// file's bytes or null when it is absent, <paramref name="replace"/> serves new content and
    /// returns false when it cannot.</summary>
    internal static Outcome Apply(
        string? titleId,
        string? app0Root,
        bool keepCulling,
        Func<string, byte[]?> read,
        Func<string, byte[], bool> replace)
    {
        if (!string.Equals(titleId, TitleId, StringComparison.Ordinal) || string.IsNullOrEmpty(app0Root))
        {
            return Outcome.NotApplicable;
        }

        if (keepCulling)
        {
            return Outcome.KeptBySwitch;
        }

        var path = HostPath(app0Root);
        var original = read(path);
        if (original is null)
        {
            return Outcome.Absent;
        }

        var merged = Merge(original);
        if (merged is null)
        {
            return Outcome.AlreadySet;
        }

        if (replace(path, merged))
        {
            return Outcome.Injected;
        }

        return MergeInPlace(original) is { } inPlace && replace(path, inPlace) ? Outcome.InjectedInPlace : Outcome.CannotGrow;
    }

    /// <summary>The file at its own length with <see cref="ConvarCommand"/> in place of its last
    /// <c>//</c> comment line that holds the command, the file's line ending and <c>//</c>: the line
    /// becomes the command, a line ending and <c>//</c> padded with spaces to the old line's length.
    /// Null when the file already has a <c>+doIndexBufferCulling</c> command or no such line.</summary>
    internal static byte[]? MergeInPlace(byte[] original)
    {
        ArgumentNullException.ThrowIfNull(original);
        var text = Encoding.Latin1.GetString(original);
        if (ExistingCommand.IsMatch(text))
        {
            return null;
        }

        var newline = text.Contains("\r\n", StringComparison.Ordinal) ? "\r\n" : "\n";
        var needed = ConvarCommand.Length + newline.Length + 2;
        var end = text.Length;
        while (end > 0)
        {
            var start = text.LastIndexOfAny(['\r', '\n'], end - 1) + 1;
            var line = text[start..end];
            if (line.Length >= needed && line.TrimStart().StartsWith("//", StringComparison.Ordinal))
            {
                var replacement = (ConvarCommand + newline + "//").PadRight(line.Length);
                var merged = (byte[])original.Clone();
                Encoding.ASCII.GetBytes(replacement).CopyTo(merged, start);
                return merged;
            }

            end = start - 1;
            while (end > 0 && text[end - 1] is '\r' or '\n')
            {
                end--;
            }
        }

        return null;
    }

    /// <summary>The file with <see cref="ConvarCommand"/> appended as a line of its own, in the
    /// file's line ending (CRLF when it has any, else LF); a leading byte-order mark and the rest
    /// stay as they are. Null when the file already has a <c>+doIndexBufferCulling</c> command.</summary>
    internal static byte[]? Merge(byte[] original)
    {
        ArgumentNullException.ThrowIfNull(original);
        // Latin-1 maps every byte to one char, so offsets and the ASCII command survive any encoding.
        var text = Encoding.Latin1.GetString(original);
        if (ExistingCommand.IsMatch(text))
        {
            return null;
        }

        var newline = text.Contains("\r\n", StringComparison.Ordinal) ? "\r\n" : "\n";
        var unterminated = text.Length != 0 && text[^1] is not ('\n' or '\r');
        var tail = Encoding.ASCII.GetBytes((unterminated ? newline : string.Empty) + ConvarCommand + newline);
        return [.. original, .. tail];
    }

    // A file the read returned nothing for is either missing or over the read's 1 MiB limit.
    private static bool ExistsInApp0(string hostPath) =>
        File.Exists(hostPath) || SharpEmu.HLE.FileSystem.App0Archive.TryGetFile(hostPath, out _);

    private static void Report(Outcome outcome, bool presentButUnread = false)
    {
        switch (outcome)
        {
            case Outcome.Injected:
                Console.Error.WriteLine(
                    $"[LOADER][INFO] [DS] {ConvarName}=false injected via {ArgsGuestPath} " +
                    $"(no XPR index-buffer culling pass; {EnvironmentVariable}=1 keeps it)");
                break;
            case Outcome.InjectedInPlace:
                Console.Error.WriteLine(
                    $"[LOADER][INFO] [DS] {ConvarName}=false injected via {ArgsGuestPath} in place of a comment line " +
                    $"(the file is on disk; no XPR index-buffer culling pass; {EnvironmentVariable}=1 keeps it)");
                break;
            case Outcome.KeptBySwitch:
                Console.Error.WriteLine($"[LOADER][INFO] [DS] {ConvarName} left to the game ({EnvironmentVariable}=1)");
                break;
            case Outcome.AlreadySet:
                Console.Error.WriteLine($"[LOADER][INFO] [DS] {ConvarName} left as {ArgsGuestPath} sets it");
                break;
            case Outcome.Absent:
                Console.Error.WriteLine(
                    $"[LOADER][WARN] [DS] {ConvarName} not injected: {ArgsGuestPath} " +
                    (presentButUnread ? "is larger than 1 MiB" : "is missing"));
                break;
            case Outcome.CannotGrow:
                Console.Error.WriteLine(
                    $"[LOADER][WARN] [DS] {ConvarName} not injected: {ArgsGuestPath} is on disk, where a served " +
                    "copy must keep its length, and has no comment line long enough to hold the command (run the " +
                    "game from a .zar to turn the culling pass off)");
                break;
        }
    }
}
