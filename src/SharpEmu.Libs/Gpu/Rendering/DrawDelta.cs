// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// Draw delta (SHARPEMU_DRAW_DELTA): the draw a repeat (DrawRepeat) refuses because its register snapshot is another one,
/// when only the user data words differ. Everything else the executor and the recorder derive from the registers is then
/// what they derived for the previous draw, so neither runs again: the draw takes the programs its resolver job made, the
/// recorder compares them with the sealed draw as an adjacent replay does, the host binds the stages whose buffers or
/// flattened table differ, and the draw is encoded from the repeat's template.
/// <list type="bullet">
/// <item>unset or 1: on.</item>
/// <item>0: off, such a draw takes the full path.</item>
/// <item>verify: such a draw takes the full path with the programs already taken, and what it records is compared with what
/// the delta would have encoded; a difference is fatal.</item>
/// </list>
/// Draw repeat has to be on (or verify) as well: a delta is encoded from its template.
/// </summary>
public static class DrawDelta
{
    public enum DeltaMode
    {
        Off,
        On,
        Verify,
    }

    public static DeltaMode Mode
    {
        get => (DeltaMode)LiveSwitches.DrawDelta.Value;
        set => LiveSwitches.DrawDelta.SetNow((int)value);
    }

    /// <summary>
    /// SHARPEMU_DRAW_DELTA_NON_INDEXED (on by default): a draw without an index buffer arms a template and is drawn as a delta, with
    /// the counts of its packet, of its record read on the CPU, or of its record read by the GPU, as its full path would. One with
    /// counts the CPU knows repeats too, and one of those that draws nothing leaves the sealed draw as it is for the draw after it. 0: each takes the full path. verify: each is verified as SHARPEMU_DRAW_DELTA=verify does.
    /// </summary>
    internal static bool TakesNonIndexed => LiveSwitches.DrawDeltaNonIndexed.Value != 0;

    public static bool VerifiesNonIndexed => LiveSwitches.DrawDeltaNonIndexed.Value == (int)DeltaMode.Verify;

    // Whether a delta of the kind takes the full path, to be compared.
    internal static bool Verifies(bool indexed) => Mode == DeltaMode.Verify || (!indexed && VerifiesNonIndexed);

    // Whether draws are encoded as deltas or checked: the census of repeats takes none and Off arms no template.
    internal static bool Active =>
        Mode != DeltaMode.Off && DrawRepeat.Mode is DrawRepeat.RepeatMode.On or DrawRepeat.RepeatMode.Verify;

    // Why a candidate (the same registers but for the user data) took the full path, in the order asked.
    public enum Refusal
    {
        // What a repeat asks of the two draws too.
        Kind,
        Snapshots,
        Queue,
        Arguments,
        ArgumentWindow,
        ZeroCount,
        NoTemplate,
        Trace,
        PendingStores,
        // The host's sealed draw moved (CheckDrawRepeat).
        HostMoved,
        RecordPending,
        IndexUnmapped,
        // Its record says to draw nothing.
        Empty,
        // The open command buffer is due to be committed (its command or upload budget), which only a full path does.
        CommitDue,
        // The open pass holds a guest fill, which the full path lands first when the draw may read its bytes.
        HeldFills,
        // The template reads through device addresses, and SHARPEMU_DRAW_REPLAY_POINTER_READS went off or compares its replay.
        PointerReads,
        // What the sealed replay stands on besides the programs.
        NoReplay,
        Targets,
        // The resolution: none was submitted, the last programs are not the previous draw's, the take refused.
        NoJob,
        Inputs,
        Take,
        // The programs: not available, or of a kind the replay never seals.
        Programs,
        PixelActive,
        Handles,
        Stores,
        // Each kind of stage input an adjacent replay refuses (RenderRecorder.StageInputMismatch), nine per stage in its order.
        VertexProgram,
        VertexImages,
        VertexSamplers,
        VertexBuffers,
        VertexTable,
        VertexExtras,
        VertexRanges,
        VertexHeaps,
        VertexMips,
        PixelProgram,
        PixelImages,
        PixelSamplers,
        PixelBuffers,
        PixelTable,
        PixelExtras,
        PixelRanges,
        PixelHeaps,
        PixelMips,
        VertexInput,
        Interpolators,
        // Obtaining the index range moved the host's state, or the host's replay refused, or left another state than it found.
        IndexMoved,
        // The same for a record whose counts the GPU reads; the host cannot guard it inside the open pass.
        RecordMoved,
        RecordGuard,
        HostReplay,
        HostReplayMoved,
        Count,
    }

    private static readonly string[] RefusalNames =
    [
        "kind", "snapshots", "queue", "arguments", "argument_window", "zero_count", "no_template", "trace", "pending_stores", "host_moved",
        "record_pending", "index_unmapped", "empty", "commit_due", "held_fills", "pointer_reads", "no_replay", "targets", "no_job", "inputs", "take", "programs",
        "pixel_active", "handles", "stores",
        "vertex_program", "vertex_images", "vertex_samplers", "vertex_buffers", "vertex_table", "vertex_extras", "vertex_ranges",
        "vertex_heaps", "vertex_mips",
        "pixel_program", "pixel_images", "pixel_samplers", "pixel_buffers", "pixel_table", "pixel_extras", "pixel_ranges",
        "pixel_heaps", "pixel_mips",
        "vertex_input", "interpolators", "index_moved", "record_moved", "record_guard", "host_replay", "host_replay_moved",
    ];

    // Of RegisterStamp, in its order; then the snapshot's fields no stamp covers.
    private static readonly string[] MovedNames =
    [
        "color_targets", "depth_targets", "shader_interface", "pipeline_state", "context_dynamic", "shader_programs",
        "vertex_user_data", "pixel_user_data", "compute_user_data", "user_config",
        "index_type", "composite_depth", "user_data_marker",
    ];

    // The stamps a draw's registers may move by and still be a delta. A draw reads no compute user data.
    internal const uint UserDataStamps = (1u << (int)RegisterStamp.VertexUserData) | (1u << (int)RegisterStamp.PixelUserData) |
        (1u << (int)RegisterStamp.ComputeUserData);

    private const int FirstField = RegisterStamps.Count;

    /// <summary>
    /// What a snapshot held, by value: the object is used again for another one (StreamObjects), so the draw after the next
    /// cannot ask it. A stamp never goes back to an earlier value but with the registers it had then.
    /// </summary>
    internal struct SnapshotCopy
    {
        private RegisterStampSet _stamps;
        private uint _indexTypeAndSize;
        private uint? _compositeDepthSizeXy;
        private UserScalarKind _userDataMarker;

        public SnapshotCopy(RegisterBanks banks)
        {
            banks.CopyStamps(ref _stamps);
            _indexTypeAndSize = banks.IndexTypeAndSize;
            _compositeDepthSizeXy = banks.CompositeDepthSizeXy;
            _userDataMarker = banks.UserDataMarker;
        }

        /// <summary>What differs in <paramref name="banks"/>: a bit per RegisterStamp, then one per field without a stamp.</summary>
        public readonly uint MovedIn(RegisterBanks banks)
        {
            var moved = 0u;
            for (var index = 0; index < RegisterStamps.Count; index++)
            {
                if (_stamps[index] != banks.Stamp((RegisterStamp)index))
                {
                    moved |= 1u << index;
                }
            }

            if (_indexTypeAndSize != banks.IndexTypeAndSize) moved |= 1u << FirstField;
            if (_compositeDepthSizeXy != banks.CompositeDepthSizeXy) moved |= 1u << (FirstField + 1);
            if (_userDataMarker != banks.UserDataMarker) moved |= 1u << (FirstField + 2);
            return moved;
        }
    }

    // Whether a snapshot that differs by these (SnapshotCopy.MovedIn) differs in nothing but the user data.
    internal static bool OnlyUserDataMoved(uint moved) => (moved & ~UserDataStamps) == 0;

    private static readonly ThreadCounter _candidates = new();
    private static readonly ThreadCounter _drawn = new();
    private static readonly ThreadCounter _rebound = new();
    private static readonly ThreadCounter _nonIndexed = new();
    private static readonly ThreadCounter _gpuCounts = new();
    private static readonly ThreadCounter _empty = new();
    private static readonly ThreadCounter _verified = new();
    private static readonly ThreadCounter _verifyMissed = new();
    private static readonly ThreadCounter[] _refusals = Array.ConvertAll(RefusalNames, _ => new ThreadCounter());
    private static readonly ThreadCounter[] _moved = Array.ConvertAll(MovedNames, _ => new ThreadCounter());

    internal static void NoteCandidate() => _candidates.Increment();

    internal static void NoteDrawn(bool rebound, bool indexed = true, bool gpuCounts = false)
    {
        _drawn.Increment();
        if (!indexed)
        {
            _nonIndexed.Increment();
        }

        if (gpuCounts)
        {
            _gpuCounts.Increment();
        }

        if (rebound)
        {
            _rebound.Increment();
        }
    }

    // An indirect draw with nothing to draw, passed over with the sealed draw kept for the next one.
    internal static void NoteEmpty() => _empty.Increment();

    internal static void NoteVerified() => _verified.Increment();

    // Nothing to compare: the host's replay refused the draw as it would have refused the delta, or what the delta was checked
    // against moved before the full path had bound the draw (another thread's command ran first, or a commit),
    // or one path left the draw's record to the GPU and it cannot be read to compare its counts.
    internal static void NoteVerifyMissed() => _verifyMissed.Increment();

    internal static void Refuse(Refusal refusal) => _refusals[(int)refusal].Increment();

    // A draw with other registers than the previous one's: each part that moved, the user data too.
    internal static void NoteMoved(uint moved)
    {
        while (moved != 0)
        {
            _moved[System.Numerics.BitOperations.TrailingZeroCount(moved)].Increment();
            moved &= moved - 1;
        }
    }

    // The kind of stage input StageInputMismatch names, as a refusal.
    internal static Refusal StageRefusal(int mismatch, bool pixel) =>
        (pixel ? Refusal.PixelProgram : Refusal.VertexProgram) + mismatch;

    /// <summary>
    /// The counters since the last call, for the repeat's report: candidates, deltas drawn and those of them that bound a
    /// stage again or have no index buffer or counts the GPU reads, the empty draws passed over, the ones verified and those whose check the host's replay left out, the refusals, and what had moved
    /// in the draws whose other registers did (moved_*).
    /// </summary>
    internal static void AppendReport(StringBuilder builder)
    {
        builder.Append(CultureInfo.InvariantCulture,
            $" delta={Mode.ToString().ToLowerInvariant()} delta_candidates={_candidates.Take()} deltas={_drawn.Take()} deltas_rebound={_rebound.Take()} deltas_non_indexed={_nonIndexed.Take()} deltas_gpu_counts={_gpuCounts.Take()} deltas_empty={_empty.Take()} delta_verified={_verified.Take()} delta_verify_missed={_verifyMissed.Take()} delta_refused=(");
        DrawRepeat.AppendCounts(builder, RefusalNames, _refusals, "delta_");
        builder.Append(") moved=(");
        DrawRepeat.AppendCounts(builder, MovedNames, _moved, "moved_");
        builder.Append(')');
    }
}
