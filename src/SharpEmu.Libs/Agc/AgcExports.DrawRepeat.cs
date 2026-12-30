// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Libs.Agc;

public static partial class AgcExports
{
    // Draw repeat (DrawRepeat): where the worker receives a whole deferred draw, before the executor runs. An indexed
    // draw that shares the previous draw's register snapshot (no register written between them: the banks hand out the
    // same snapshot object only then), its kind (direct or indirect), arguments other than its index range and indirect
    // record, queue and submission, and that runs in the item right after it with nothing recorded between, is drawn by
    // the recorder from the template the previous draw armed, when the recorder's and the host's conditions hold.
    //
    // The command thread sees the same snapshot, so it submits no resolution for a draw it expects to repeat
    // (ExpectsRepeat). One that does not repeat after all takes the full path with the programs the previous draw
    // resolved, when that draw ran right before it and stored nothing: nothing ran between the two that could have changed
    // what a resolution reads. Otherwise it resolves its own on the worker, as any draw whose resolution was refused.
    public sealed partial class CommandStreamTranslation
    {
        // Records the executor handed the recorder on this thread (ExecutorSink): a draw item that added exactly one is a
        // template candidate, and one recorded between two draws keeps them apart.
        private long _sinkRecords;
        // One of them stored to guest memory; reset before each whole draw.
        private bool _sinkStores;

        // The last whole draw the worker ran (full path or repeated).
        private RegisterBanksMark _repeatBanks;
        private SubmittedDcbState? _repeatState;
        private ulong _repeatSubmitId;
        private bool _repeatIndexed;
        private DrawKind _repeatKind;
        private DrawIndexedArguments _repeatArguments;
        private (IndirectArgumentWindow? Window, long Generation) _repeatWindow;
        // The previous draw, or the one it repeats, recorded no store.
        private bool _repeatStoreless;
        // The draw now running runs right after the previous one, under its registers; reset before each whole draw.
        private bool _followsRepeatable;
        private long _repeatItem;
        private long _repeatRecords;
        // Its registers by value, for a draw under another snapshot (AgcExports.DrawDelta.cs).
        private DrawDelta.SnapshotCopy _repeatSnapshot;
        // It armed the recorder's template (one record, recorded as a plain draw).
        private bool _repeatTemplate;

        private long _repeatReportAt = Stopwatch.GetTimestamp();
        private uint _repeatReportDraws;

        // SHARPEMU_DRAW_REPEAT=verify or SHARPEMU_DRAW_DELTA=verify: what the fast path would have done for the draw now
        // taking the full path. Delta: the stages a delta binds again, and the host's item sequence it was checked at; null for
        // a repeat.
        private sealed record RepeatVerification(
            IReadOnlyList<(string Name, object? Value)> Before,
            RenderRecorder.RepeatedDraw Repeated,
            GuestPrimitiveType PrimitiveType,
            (bool Vertex, bool Pixel, long Sequence)? Delta = null);

        private enum DrawKind : byte
        {
            Direct,
            Indirect,
            // Several indirect draws in one item (TryDrawIndexedRun).
            Run,
        }

        private static DrawKind KindOf(PendingDraw draw) =>
            draw.IndirectOffsets is not null ? DrawKind.Run
            : (draw.Indexed ? draw.IndexedArguments.IndirectArgumentsAddress : draw.AutoArguments.IndirectArgumentsAddress) == 0 ? DrawKind.Direct
            : DrawKind.Indirect;

        // The command thread's view of the last whole draw it deferred (ExpectsRepeat).
        private RegisterBanksMark _deferredBanks;
        private SubmittedDcbState? _deferredState;
        private ulong _deferredSubmitId;
        private long _deferredGate;
        private DrawKind _deferredKind;
        private int _deferredStartInstance;
        private int _deferredBaseVertex;

        // Whether the draw now deferred will find the previous one's template: an indexed draw of the same kind, under the
        // same snapshot, queue and submission, with no gated item queued between the two. Only a guess: the worker decides.
        private bool ExpectsRepeat(ulong submitId, SubmittedDcbState state, RegisterBanks snapshot, bool indexed,
            in DrawIndexedArguments arguments, uint[]? offsets, long gate)
        {
            if (!DrawRepeat.SkipsJobs)
            {
                _deferredBanks = default;
                return false;
            }

            var kind = offsets is not null ? DrawKind.Run : arguments.IndirectArgumentsAddress != 0 ? DrawKind.Indirect : DrawKind.Direct;
            if (!indexed || kind == DrawKind.Run || state.CurrentVertexSnapshot is not null || state.CurrentIndexSnapshot is not null)
            {
                _deferredBanks = default;
                return false;
            }

            var expected = _deferredBanks.Is(snapshot) && ReferenceEquals(state, _deferredState) &&
                submitId == _deferredSubmitId && gate == _deferredGate && kind == _deferredKind &&
                arguments.StartInstanceUserData == _deferredStartInstance && arguments.BaseVertexUserData == _deferredBaseVertex;
            _deferredBanks = new RegisterBanksMark(snapshot);
            _deferredState = state;
            _deferredSubmitId = submitId;
            _deferredGate = gate;
            _deferredKind = kind;
            _deferredStartInstance = arguments.StartInstanceUserData;
            _deferredBaseVertex = arguments.BaseVertexUserData;
            if (expected)
            {
                DrawRepeat.NoteJobSkipped();
            }

            return expected;
        }

        // Before the full path of a draw deferred without a resolution: the previous draw's programs are offered to it when
        // that draw ran right before it under the same registers and stored nothing.
        private void OfferPreviousPrograms(PendingDraw draw)
        {
            if (draw.Job is not null || _parallel is null)
            {
                return;
            }

            DrawRepeat.NoteSkippedJobTaken(_followsRepeatable && _repeatStoreless && _executor!.CarryProgramsIntoNextDraw(draw.Banks));
        }

        // True when the draw was repeated and nothing else is left to do for it. Under verify, the draw takes the full path
        // with what the fast path would have done in verification; under census it takes the full path.
        private bool TryRepeatPendingDraw(PendingDraw draw, out RepeatVerification? verification)
        {
            verification = null;
            DrawRepeat.NoteDraw();
            ReportDrawRepeat();
            var renderHost = _host.RenderHost;
            var item = renderHost?.DrawRepeatItem ?? 0;
            var kind = KindOf(draw);
            if (item == 0 || item != _repeatItem + 1 || _repeatBanks.IsNone || _sinkRecords != _repeatRecords || _recorder is null)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.NotAdjacent);
            }

            if (!_repeatBanks.Is(draw.Banks))
            {
                return TryDrawPendingDelta(draw, kind, item, out verification) || DrawRepeat.Refuse(DrawRepeat.Refusal.OtherBanks);
            }

            _followsRepeatable = true;
            if (draw.Indexed != _repeatIndexed)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.OtherKind);
            }

            if (!TakesKind(draw, kind))
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.Indirect);
            }

            DrawRepeat.NoteCandidate();
            if (!draw.Indexed && !DrawDelta.TakesNonIndexed)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.Automatic);
            }

            if (draw.VertexSnapshot is not null || draw.IndexSnapshot is not null)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.Snapshots);
            }

            if (!ReferenceEquals(draw.State, _repeatState) || draw.SubmitId != _repeatSubmitId)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.Queue);
            }

            if (!RepeatsArguments(draw))
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.Arguments);
            }

            // The writes the previous draw noted end the held records of its own window generation (BeforeDeferredWrite).
            if (_repeatWindow != (draw.Arguments.Window, draw.Arguments.Generation))
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.ArgumentWindow);
            }

            if (HasZeroCount(draw, kind))
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.ZeroCount);
            }

            if (!TemplateTakes(draw, kind))
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.NoTemplate);
            }

            // The full path replays the draw, which binds the ranges again.
            if (_recorder.RepeatReadsPointers)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.DeviceAddresses);
            }

            var refusal = _recorder.CheckRepeat();
            if (refusal != DrawRepeat.Refusal.Count)
            {
                _repeatTemplate = false;
                return DrawRepeat.Refuse(refusal);
            }

            if (!TryDescribePendingDraw(draw, out _, out var repeated))
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.RecordPending);
            }

            // The full path replays the draw with the counts left to the GPU.
            if (repeated.CountsOnGpu)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.RecordPending);
            }

            if (!_recorder.RepeatIndexMapped(in repeated))
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.IndexUnmapped);
            }

            if (!_recorder.RepeatIndexClearOfHeldFills(in repeated))
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.HeldFills);
            }

            if (DrawRepeat.Mode == DrawRepeat.RepeatMode.Census)
            {
                DrawRepeat.NoteRepeated();
                return false;
            }

            if (DrawRepeat.Verifies(draw.Indexed))
            {
                // The full path of a draw that draws nothing encodes nothing to compare with.
                if (!repeated.DrawsNothing)
                {
                    verification = new RepeatVerification(renderHost!.DescribeDrawRepeatState(), repeated,
                        _recorder.RepeatTemplate.PrimitiveType);
                    _recorder.CompareNextReplay();
                }

                return false;
            }

            using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawRepeat);
            RecordKnownColorTargets(draw.State, draw.Banks);
            var executing = _executing;
            _executing = draw.State;
            try
            {
                if (!_recorder.TryRepeat(draw.SubmitId, in repeated))
                {
                    _repeatTemplate = false;
                    return false;
                }
            }
            finally
            {
                _executing = executing;
            }

            if (repeated.DrawsNothing)
            {
                DrawRepeat.NoteEmpty();
            }

            DropPendingDraw(draw);
            DrawRepeat.NoteRepeated();
            _repeatArguments = draw.IndexedArguments;
            _repeatAutoArguments = draw.AutoArguments;
            _repeatItem = item;
            return true;
        }

        // The draw took no resolution: its job is given up in stream order, and its argument window's keeper released.
        private void DropPendingDraw(PendingDraw draw)
        {
            _parallel?.Drop(draw.Job);
            if (draw.Arguments.Keeper is { } keeper)
            {
                IndirectArgumentWindow.ReleaseKeeper(keeper);
            }
        }

        // Whether the draw's arguments are the previous draw's but for its index range and its indirect record.
        private bool RepeatsArguments(in DrawIndexedArguments arguments)
        {
            var previous = _repeatArguments;
            return (arguments with
            {
                IndexAddress = previous.IndexAddress,
                IndexCount = previous.IndexCount,
                PacketAddress = previous.PacketAddress,
                MustExecute = previous.MustExecute,
                IndirectArgumentsAddress = previous.IndirectArgumentsAddress,
            }) == previous;
        }

        // After the full path ran the draw: it is the previous draw for the next one, and a template when its records are those of
        // one draw and it armed one.
        private void NoteRepeatedDrawRan(PendingDraw draw, long recordsBefore, long armsBefore, RepeatVerification? verification)
        {
            var recorder = _recorder!;
            var records = _sinkRecords - recordsBefore;
            var oneDraw = IsOneDraw(draw, records);
            var armed = oneDraw && recorder.RepeatArms == armsBefore + 1 && recorder.RepeatArmed;
            if (verification is not null)
            {
                VerifyRepeat(draw, verification, records, oneDraw, armed);
            }

            _repeatBanks = new RegisterBanksMark(draw.Banks);
            _repeatSnapshot = new DrawDelta.SnapshotCopy(draw.Banks);
            _repeatState = draw.State;
            _repeatSubmitId = draw.SubmitId;
            _repeatIndexed = draw.Indexed;
            _repeatKind = KindOf(draw);
            _repeatArguments = draw.IndexedArguments;
            _repeatAutoArguments = draw.AutoArguments;
            _repeatWindow = (draw.Arguments.Window, draw.Arguments.Generation);
            _repeatStoreless = !_sinkStores;
            _repeatItem = _host.RenderHost?.DrawRepeatItem ?? 0;
            _repeatRecords = _sinkRecords;
            _repeatTemplate = armed && _repeatKind != DrawKind.Run;
            _repeatLeavesRecord = !draw.Indexed && _repeatKind == DrawKind.Indirect && (recorder.RepeatIndirect || _executor!.ReadCountsForLaunch);
            if (_repeatTemplate)
            {
                _host.RenderHost!.SealDrawRepeat();
            }
            else
            {
                recorder.DisarmRepeat();
            }
        }

        private void VerifyRepeat(PendingDraw draw, RepeatVerification expected, long records, bool oneDraw, bool armed)
        {
            var renderHost = _host.RenderHost!;
            var differences = new List<string>();
            // The full path bound everything itself. Two things are compared with that: the bindings of the host's replay, run just
            // before it, which a delta binds through (ReplayComparison), and the encoder's state and the draw, which the check
            // described beforehand (Before, Repeated). The fast path's own encode does not run. Not covered are therefore the
            // index range and the record a delta obtains itself, what ApplyDeltaBindings sends of the bindings and the pipeline
            // variant it chooses for the buffers' words, the launch and the guard of a record the GPU reads, and what the encode
            // leaves for the draw after it. A repeat the replay does not take is compared by the state alone, and a delta whose
            // replay the host refuses, or whose full path commits, not at all (delta_verify_missed).
            var replay = _recorder!.TakeReplayComparison();
            if (expected.Delta is { } delta)
            {
                if (!replay.Offered)
                {
                    if ((replay.Sequence != 0 && replay.Sequence != delta.Sequence) ||
                        !Equals(SubmissionOf(expected.Before), SubmissionOf(renderHost.DescribeDrawRepeatState())))
                    {
                        // Another thread's command ran, or a commit, after the check: the delta finds that too and is refused.
                        DrawDelta.NoteVerifyMissed();
                        return;
                    }

                    differences.Add("replay: the full path found no replay of the draw before it");
                }
                else if ((replay.VertexTable, replay.PixelTable) != (delta.Vertex, delta.Pixel))
                {
                    differences.Add($"replay: binds again vertex={replay.VertexTable} pixel={replay.PixelTable} != vertex={delta.Vertex} pixel={delta.Pixel}");
                }
                else if (!replay.Compared)
                {
                    // The host's replay refused the draw, and would have refused the delta, which then takes this path; or the
                    // full path committed.
                    DrawDelta.NoteVerifyMissed();
                    return;
                }
            }

            if (replay.Difference is { } bindings)
            {
                differences.Add($"bindings: {bindings}");
            }

            // The draw's counts are in a record that cannot be read.
            var uncounted = false;
            if (!oneDraw)
            {
                differences.Add($"records={records}");
            }

            if (!armed)
            {
                differences.Add("the full path did not record a plain draw");
            }
            else
            {
                var actual = _recorder.RepeatTemplate;
                uncounted = !TryCountAlike(draw, expected.Repeated, actual.Repeated, out var repeated, out var recorded);
                var (repeatedDraw, emission, index) = repeated;
                if (!uncounted && recorded.Draw != repeatedDraw) differences.Add($"draw: {recorded.Draw} != {repeatedDraw}");
                if (!uncounted && recorded.Emission != emission) differences.Add($"emission: {recorded.Emission} != {emission}");
                if (recorded.Index != index) differences.Add($"index: {recorded.Index} != {index}");
                if (actual.PrimitiveType != expected.PrimitiveType) differences.Add($"primitive: {actual.PrimitiveType} != {expected.PrimitiveType}");
                if (draw.Indexed)
                {
                    var bound = renderHost.BoundIndexBuffer;
                    var obtained = renderHost.ObtainBuffer(index.Address, index.Size, isWritten: false);
                    if (!renderHost.SameBufferBytes(bound, obtained, index.Size)) differences.Add($"index buffer: {bound} != {obtained}");
                }
            }

            differences.AddRange(DrawRepeat.StateDifferences(expected.Before, renderHost.DescribeDrawRepeatState(), out var apart));
            if (differences.Count != 0)
            {
                throw _host.Fatal(
                    (expected.Delta is null
                        ? "SHARPEMU_DRAW_REPEAT=verify: the full path of a repeatable draw differs from its repeat: "
                        : "SHARPEMU_DRAW_DELTA=verify: the full path of a draw differs from its delta: ") +
                    $"submit={draw.SubmitId} " +
                    (draw.Indexed
                        ? $"index=0x{draw.IndexedArguments.IndexAddress:X16} count={draw.IndexedArguments.IndexCount}"
                        : $"record=0x{draw.AutoArguments.IndirectArgumentsAddress:X16} count={expected.Repeated.Draw.Count}") +
                    $": {string.Join("; ", differences)}.");
            }

            if (uncounted)
            {
                DrawDelta.NoteVerifyMissed();
            }
            else if (expected.Delta is null)
            {
                DrawRepeat.NoteVerified(apart);
            }
            else
            {
                DrawDelta.NoteVerified();
            }
        }

        private static object? SubmissionOf(IReadOnlyList<(string Name, object? Value)> state)
        {
            foreach (var (name, value) in state)
            {
                if (name == DrawRepeat.SubmissionEntry) return value;
            }

            return null;
        }

        private void ReportDrawRepeat()
        {
            // Asked for every draw: the clock is read for one in 1,024.
            if ((++_repeatReportDraws & 1023) != 0)
            {
                return;
            }

            var now = Stopwatch.GetTimestamp();
            if (now - _repeatReportAt < Stopwatch.Frequency * 5)
            {
                return;
            }

            _repeatReportAt = now;
            Console.Error.WriteLine($"[GPU][DRAW-REPEAT] {DrawRepeat.TakeReport()} jobs_dropped={_parallel?.TakeDroppedCount() ?? 0}");
        }
    }
}
