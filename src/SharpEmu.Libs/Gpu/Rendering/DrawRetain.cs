// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// Retained draw records (SHARPEMU_DRAW_RETAIN): the draw replay (RenderRecorder.TryReplayDraw) with its basis looked up
/// by content among the draws recorded before (this frame's and earlier frames'), not only the draw just before. A draw
/// the adjacent replay cannot take (the previous draw had other programs, descriptors or vertex input, or was not
/// sealed) looks up the retained basis whose key (program identities, shader bases, every descriptor word the replay
/// compares, vertex input) is its own; the entry is then compared word for word exactly as the adjacent replay compares
/// (StageInputMismatch, SameVertexInput, program handles), and the host binds what that draw bound, checked again in
/// full against the current submission, pass and caches (MetalRenderHost.Retain.cs): every texture through its image
/// cache stamp (the texture memo's rule), every read buffer and vertex stream through the read-binding memo, the
/// argument buffers written again into this command buffer (the flattened table uploaded again). A draw that takes it
/// is still one worker item in its own position: targets, pipeline, dynamic state, index buffer, pass and emit run as
/// the replay runs them.
/// <list type="bullet">
/// <item>unset, 0 or off: off (the default until a game run under =verify has passed).</item>
/// <item>1 or on: on.</item>
/// <item>verify: every retained hit runs the full path instead and the host compares what the full path bound (argument
/// bytes of each stage, which name every texture, sampler, buffer and table the stage binds; push data; vertex buffers
/// and offsets) with what the hit would have bound; any difference is fatal with the field named. The pipeline, dynamic
/// state, index buffer and draw arguments are not compared: a hit derives them with the same calls as the adjacent
/// replay and the full path (ResolvePipeline, SetDynamicState, AcquireIndexBuffer, the record's emission).</item>
/// </list>
/// </summary>
public static class DrawRetain
{
    public enum RetainMode
    {
        Off,
        On,
        Verify,
    }

    // A live switch (SharpEmu.HLE.Diagnostics.LiveSwitches.DrawRetain): a change commits on the worker at its frame boundary,
    // sets Mode and moves Epoch, and every recorder drops its retained bases before its next lookup (SyncRetainEpoch), so
    // no basis captured under one mode serves a draw under another.
    public static RetainMode Mode { get; set; } = SubscribeLive();

    public static bool Enabled => Mode != RetainMode.Off;

    private static long _epoch;

    /// <summary>Moves at every live change of the mode; a recorder holding bases of another epoch drops them.</summary>
    internal static long Epoch => Volatile.Read(ref _epoch);

    // The mode at start, and the subscription that moves it at a live change.
    private static RetainMode SubscribeLive()
    {
        SharpEmu.HLE.Diagnostics.LiveSwitches.DrawRetain.Subscribe(value =>
        {
            Mode = (RetainMode)value;
            Interlocked.Increment(ref _epoch);
        });
        return (RetainMode)SharpEmu.HLE.Diagnostics.LiveSwitches.DrawRetain.Value;
    }

    internal static RetainMode Parse(string? value) =>
        (RetainMode)SharpEmu.HLE.Diagnostics.LiveSwitches.ParseDrawRetainEnvironment(value);

    /// <summary>
    /// Retained bases per generation: the recorder keeps two (RenderRecorder.Retain.cs), so at most 2 x Capacity bases
    /// and their host captures (a stage copy cut to its counts: about 0.3 KB per image plus a few hundred bytes) are held.
    /// A generation turning over is counted as an eviction.
    /// </summary>
    public const int Capacity = 4096;

    /// <summary>Why a draw that looked up a retained basis did not take it. Every refused draw takes the full path.</summary>
    public enum Refusal
    {
        // Engine.
        NoEntry,
        Content,
        // Host (MetalRenderHost.Retain.cs), in the order it checks.
        HostOff,
        Rendering,
        Traces,
        Bindless,
        // A host movie has a frame: the full path may swap a texture for a decoded plane (FindHostMovieBindings),
        // which depends on the movie's state, not on anything the capture is stamped by.
        HostMovie,
        // The host released its samplers since the capture (a sampler generation moved): the captured handles may be gone.
        Samplers,
        Patch,
        VertexClamp,
        Images,
        Buffers,
        Vertex,
        Count,
    }

    private static readonly string[] RefusalNames =
        ["no_entry", "content", "host_off", "rendering", "traces", "bindless", "host_movie", "samplers", "patch", "vertex_clamp", "images", "buffers", "vertex"];

    /// <summary>Why a sealed draw left no retained basis.</summary>
    public enum CaptureRefusal
    {
        HostOff,
        Unsealed,
        Stale,
        Images,
        Count,
    }

    private static readonly string[] CaptureRefusalNames = ["host_off", "unsealed", "stale", "images"];

    private static readonly ThreadCounter _lookups = new();
    private static readonly ThreadCounter _hits = new();
    private static readonly ThreadCounter _verified = new();
    private static readonly ThreadCounter _verifySkipped = new();
    private static readonly ThreadCounter _captures = new();
    private static readonly ThreadCounter _evictions = new();
    private static readonly ThreadCounter[] _refusals = Array.ConvertAll(RefusalNames, _ => new ThreadCounter());
    private static readonly ThreadCounter[] _captureRefusals = Array.ConvertAll(CaptureRefusalNames, _ => new ThreadCounter());

    internal static void NoteLookup() => _lookups.Increment();

    internal static void NoteHit() => _hits.Increment();

    // Verify: a retained draw whose bindings were compared with the full path's and found equal, and one whose
    // comparison was skipped (the full path bound nothing, or committed the command buffer in between).
    internal static void NoteVerified() => _verified.Increment();

    internal static void NoteVerifySkipped() => _verifySkipped.Increment();

    internal static void NoteCapture() => _captures.Increment();

    internal static void NoteEviction() => _evictions.Increment();

    internal static bool Refuse(Refusal refusal)
    {
        _refusals[(int)refusal].Increment();
        return false;
    }

    internal static void RefuseCapture(CaptureRefusal refusal) => _captureRefusals[(int)refusal].Increment();

    public static string RefusalName(Refusal refusal) => RefusalNames[(int)refusal];

    /// <summary>
    /// The counters since the last call: lookups (draws the adjacent replay did not take that looked up a basis),
    /// hits, verified (under verify, draws that would have hit whose bindings compared equal with the full path's),
    /// verify_skipped (such draws with nothing to compare), captures, table evictions, and the
    /// refusals of lookups and of captures by reason.
    /// </summary>
    public static string TakeReport()
    {
        var builder = new StringBuilder();
        builder.Append(CultureInfo.InvariantCulture,
            $"draw_retain=(mode={Mode.ToString().ToLowerInvariant()},lookups={_lookups.Take()},hits={_hits.Take()},verified={_verified.Take()},verify_skipped={_verifySkipped.Take()},captures={_captures.Take()},evictions={_evictions.Take()},refused=[");
        Append(builder, RefusalNames, _refusals);
        builder.Append("],capture_refused=[");
        Append(builder, CaptureRefusalNames, _captureRefusals);
        builder.Append("])");
        return builder.ToString();
    }

    private static void Append(StringBuilder builder, string[] names, ThreadCounter[] counters)
    {
        var first = true;
        for (var index = 0; index < names.Length; index++)
        {
            var count = counters[index].Take();
            if (count == 0)
            {
                continue;
            }

            builder.Append(CultureInfo.InvariantCulture, $"{(first ? "" : ",")}{names[index]}:{count}");
            first = false;
        }

        if (first)
        {
            builder.Append("none");
        }
    }
}
