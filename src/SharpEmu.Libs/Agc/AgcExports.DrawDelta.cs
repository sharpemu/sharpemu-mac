// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Libs.Agc;

public static partial class AgcExports
{
    // Draw delta (DrawDelta): the draw a repeat refuses for its registers (TryRepeatPendingDraw) when only the user data of
    // the two differs. It asks what a repeat asks, takes the draw's own programs, and is bound and encoded by the recorder.
    public sealed partial class CommandStreamTranslation
    {
        private enum DeltaTake : byte
        {
            // The draw's job stands for the full path.
            NotAsked,
            // It gave the draw's programs, which are the last resolved ones.
            Taken,
            // It was asked and refused.
            Refused,
        }

        // What the delta did with the job of the draw now running; reset before each whole draw.
        private DeltaTake _deltaTake;

        // The host's item sequence as the delta was checked (SHARPEMU_DRAW_DELTA=verify).
        private long _checkedSequence;

        // Counted beside the repeat's own refusal, which the caller notes.
        private static bool RefuseDelta(DrawDelta.Refusal refusal)
        {
            DrawDelta.Refuse(refusal);
            return false;
        }

        // The draw is the item right after the previous one, with nothing recorded between, under another snapshot. True when it
        // was drawn as a delta. Under verify it takes the full path with what the delta would have done in verification.
        private bool TryDrawPendingDelta(PendingDraw draw, DrawKind kind, long item, out RepeatVerification? verification)
        {
            verification = null;
            if (!DrawDelta.Active)
            {
                return false;
            }

            var moved = _repeatSnapshot.MovedIn(draw.Banks);
            if (!DrawDelta.OnlyUserDataMoved(moved))
            {
                DrawDelta.NoteMoved(moved);
                return false;
            }

            // Its share of the time is the repeat's (RenderPhaseProfile), refusals included.
            using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawRepeat);
            DrawDelta.NoteCandidate();
            if (CheckDeltaDraw(draw, kind) is var refusal && refusal != DrawDelta.Refusal.Count)
            {
                return RefuseDelta(refusal);
            }

            var recorder = _recorder!;
            if (!TryDescribePendingDraw(draw, out var resolved, out var repeated))
            {
                return RefuseDelta(DrawDelta.Refusal.RecordPending);
            }

            // Nothing would be encoded, so nothing bound: the full path of an indexed draw leaves the next draw a sealed state.
            if (repeated.DrawsNothing)
            {
                return TryPassEmptyDraw(draw, item) || RefuseDelta(DrawDelta.Refusal.Empty);
            }

            if (!recorder.RepeatIndexMapped(in repeated))
            {
                return RefuseDelta(DrawDelta.Refusal.IndexUnmapped);
            }

            _checkedSequence = _host.RenderHost!.CurrentItemSequence;
            refusal = recorder.CheckDelta();
            if (refusal != DrawDelta.Refusal.Count)
            {
                return RefuseDelta(refusal);
            }

            if (draw.Job is null || _parallel is null)
            {
                return RefuseDelta(DrawDelta.Refusal.NoJob);
            }

            var executing = _executing;
            _executing = draw.State;
            try
            {
                return TryDrawDelta(draw, item, in resolved, in repeated, out verification);
            }
            finally
            {
                _executing = executing;
                _parallel.Current = null;
            }
        }

        // A repeat's conditions (TryRepeatPendingDraw), in its order.
        private DrawDelta.Refusal CheckDeltaDraw(PendingDraw draw, DrawKind kind)
        {
            if (draw.Indexed != _repeatIndexed || !TakesKind(draw, kind) || (!draw.Indexed && !DrawDelta.TakesNonIndexed))
            {
                return DrawDelta.Refusal.Kind;
            }

            if (draw.VertexSnapshot is not null || draw.IndexSnapshot is not null)
            {
                return DrawDelta.Refusal.Snapshots;
            }

            if (!ReferenceEquals(draw.State, _repeatState) || draw.SubmitId != _repeatSubmitId)
            {
                return DrawDelta.Refusal.Queue;
            }

            if (!RepeatsArguments(draw))
            {
                return DrawDelta.Refusal.Arguments;
            }

            if (_repeatWindow != (draw.Arguments.Window, draw.Arguments.Generation))
            {
                return DrawDelta.Refusal.ArgumentWindow;
            }

            if (HasZeroCount(draw, kind))
            {
                return DrawDelta.Refusal.ZeroCount;
            }

            if (!TemplateTakes(draw, kind))
            {
                return DrawDelta.Refusal.NoTemplate;
            }

            switch (_recorder!.CheckRepeat())
            {
                case DrawRepeat.Refusal.Count:
                    return DrawDelta.Refusal.Count;
                case DrawRepeat.Refusal.NoTemplate:
                    return DrawDelta.Refusal.NoTemplate;
                case DrawRepeat.Refusal.Trace:
                    return DrawDelta.Refusal.Trace;
                case DrawRepeat.Refusal.PendingStores:
                    return DrawDelta.Refusal.PendingStores;
                default:
                    _repeatTemplate = false;
                    return DrawDelta.Refusal.HostMoved;
            }
        }

        private bool TryDrawDelta(PendingDraw draw, long item, in DrawAutoArguments resolved, in RenderRecorder.RepeatedDraw repeated,
            out RepeatVerification? verification)
        {
            verification = null;
            var recorder = _recorder!;
            // As before a full path's take.
            RecordKnownColorTargets(draw.State, draw.Banks);
            _parallel!.Current = draw.Job;
            if (!_executor!.TryTakeDeltaPrograms(draw.Banks, in _repeatBanks, out var taken, out var refusal))
            {
                _deltaTake = refusal == DrawDelta.Refusal.Take ? DeltaTake.Refused : DeltaTake.NotAsked;
                return RefuseDelta(refusal);
            }

            _deltaTake = DeltaTake.Taken;
            refusal = recorder.CompareDelta(in taken, out var stages);
            if (refusal != DrawDelta.Refusal.Count)
            {
                return RefuseDelta(refusal);
            }

            var indexOffset = draw.Banks.UserConfig.IndexOffset;
            var described = draw.Indexed
                ? RenderRecorder.DescribeDelta(in repeated, indexOffset, in draw.IndexedArguments, stages.VertexInput)
                : RenderRecorder.DescribeDelta(in repeated, indexOffset, in resolved, stages.VertexInput);
            if (DrawDelta.Verifies(draw.Indexed))
            {
                verification = new RepeatVerification(
                    _host.RenderHost!.DescribeDrawDeltaState(in stages.Vertex, in stages.Pixel, stages.PixelActive,
                        stages.VertexTable, stages.PixelTable),
                    described, recorder.RepeatTemplate.PrimitiveType, (stages.VertexTable, stages.PixelTable, _checkedSequence));
                recorder.ForgetReplayOutcome();
                return false;
            }

            refusal = recorder.TryDrawDelta(draw.SubmitId, in described, in stages);
            if (refusal != DrawDelta.Refusal.Count)
            {
                _repeatTemplate = false;
                return RefuseDelta(refusal);
            }

            // The job gave its result, so there is nothing to give up; RunDeferred retires it as after any draw.
            if (draw.Arguments.Keeper is { } keeper)
            {
                IndirectArgumentWindow.ReleaseKeeper(keeper);
            }

            DrawDelta.NoteDrawn(stages.Rebinds, draw.Indexed, described.CountsOnGpu);
            _repeatBanks = new RegisterBanksMark(draw.Banks);
            _repeatSnapshot = new DrawDelta.SnapshotCopy(draw.Banks);
            _repeatArguments = draw.IndexedArguments;
            _repeatAutoArguments = draw.AutoArguments;
            _repeatItem = item;
            return true;
        }
    }
}
