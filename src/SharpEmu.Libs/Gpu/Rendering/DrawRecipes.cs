// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// Draw recipes (SHARPEMU_DIRECT_DRAWS): upstream's draw record reuse for a host that binds through argument buffers. The
/// draw replay repeats the draw just before; a recipe repeats any draw seen before with the same programs, images and
/// samplers. It keeps what the host prepared for those. Buffers, the flattened table and user data are not part of it: the
/// draw that plays it binds and writes its own, as a replay with other buffers does (IRenderHost.TryReplayDrawTables).
/// <list type="bullet">
/// <item>unset or 1: on.</item>
/// <item>0: off, such a draw takes the full path. Upstream's switch: on Vulkan it turns the direct draws off.</item>
/// <item>verify: a draw that would play a recipe takes the full path, and what that bound is compared with what the recipe
/// would have bound; a difference is fatal.</item>
/// </list>
/// Public for the Metal host (no InternalsVisibleTo reaches it).
/// </summary>
public static class DrawRecipes
{
    public enum RecipeMode
    {
        Off,
        On,
        Verify,
    }

    public static RecipeMode Mode
    {
        get => (RecipeMode)LiveSwitches.DirectDraws.Value;
        set => LiveSwitches.DirectDraws.SetNow((int)value);
    }

    /// <summary>Why a draw with a recipe took the full path. Count: it did not.</summary>
    public enum Refusal
    {
        // The recorder's: the attachments of the draw before it could not be taken over, or a guard pass would end the pass.
        Targets,
        Guard,
        // The host's, before anything is bound.
        Rendering,
        Traces,
        Bindless,
        HostMovie,
        // The texture memo or the samplers were dropped since: the recipe is made anew.
        Generation,
        // An image it samples changed; the full path looks it up again.
        Images,
        SamplerClass,
        // Binding the draw's own buffers moved what it stands on.
        Rebind,
        Count,
    }

    /// <summary>Why a draw seen twice left no recipe. Count: it did.</summary>
    public enum CaptureRefusal
    {
        Unsealed,
        // An image it samples is not in the texture memo, by which a play confirms it.
        ImageNotMemoised,
        Count,
    }

    // Two generations of at most this many recipes: those a frame uses outlive the next one.
    internal const int Capacity = 2048;

    private static readonly string[] RefusalNames =
        ["targets", "guard", "rendering", "traces", "bindless", "host_movie", "generation", "images", "sampler_class", "rebind"];

    private static readonly string[] CaptureRefusalNames = ["unsealed", "image_not_memoised"];

    private static readonly ThreadCounter _lookups = new();
    private static readonly ThreadCounter _unknown = new();
    private static readonly ThreadCounter _waiting = new();
    private static readonly ThreadCounter _plays = new();
    private static readonly ThreadCounter _captures = new();
    private static readonly ThreadCounter _turnovers = new();
    private static readonly ThreadCounter _verified = new();
    private static readonly ThreadCounter _verifyApart = new();
    private static readonly ThreadCounter[] _refusals = Array.ConvertAll(RefusalNames, _ => new ThreadCounter());
    private static readonly ThreadCounter[] _captureRefusals = Array.ConvertAll(CaptureRefusalNames, _ => new ThreadCounter());

    internal static void NoteLookup() => _lookups.Increment();

    // No recipe yet: the first or second draw of its kind.
    internal static void NoteUnknown() => _unknown.Increment();

    // Its recipe failed repeatedly and is left alone for a while.
    internal static void NoteWaiting() => _waiting.Increment();

    internal static void NotePlay() => _plays.Increment();

    internal static void NoteCapture() => _captures.Increment();

    internal static void NoteTurnover() => _turnovers.Increment();

    internal static void NoteVerified(bool compared) => (compared ? _verified : _verifyApart).Increment();

    internal static void Refuse(Refusal refusal) => _refusals[(int)refusal].Increment();

    internal static void Refuse(CaptureRefusal refusal) => _captureRefusals[(int)refusal].Increment();

    /// <summary>
    /// The counters since the last call: draws the replay could not take that were looked up, those without a recipe yet,
    /// those whose recipe is left alone for a while, plays, recipes made, table turnovers, draws compared under verify (and
    /// those a commit kept from being compared), and the refusals by reason.
    /// </summary>
    public static string TakeReport()
    {
        var builder = new StringBuilder();
        builder.Append(CultureInfo.InvariantCulture,
            $"mode={LiveSwitches.DirectDraws.Text} lookups={_lookups.Take()} unknown={_unknown.Take()} waiting={_waiting.Take()} plays={_plays.Take()} made={_captures.Take()} turnovers={_turnovers.Take()} verified={_verified.Take()} verify_apart={_verifyApart.Take()} refused=(");
        AppendCounts(builder, RefusalNames, _refusals);
        builder.Append(") not_made=(");
        AppendCounts(builder, CaptureRefusalNames, _captureRefusals);
        return builder.Append(')').ToString();
    }

    private static void AppendCounts(StringBuilder builder, string[] names, ThreadCounter[] counters)
    {
        var first = true;
        for (var index = 0; index < names.Length; index++)
        {
            var count = counters[index].Take();
            if (count == 0) continue;
            builder.Append(first ? "" : ",").Append(names[index]).Append(':').Append(count.ToString(CultureInfo.InvariantCulture));
            first = false;
        }
    }
}
