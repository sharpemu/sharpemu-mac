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
    // Draw repeat (DrawRepeat): where the worker receives a whole deferred draw, before the executor runs. A direct
    // indexed draw that shares the previous draw's register snapshot (no register written between them: the banks
    // hand out the same snapshot object only then), arguments other than its index range, queue and submission, and
    // that runs in the item right after it with nothing recorded between, is drawn by the recorder from the template
    // the previous draw armed, when the recorder's and the host's conditions hold.
    public sealed partial class CommandStreamTranslation
    {
        // Records the executor handed the recorder on this thread (ExecutorSink): a draw item that added exactly one is a
        // template candidate, and one recorded between two draws keeps them apart.
        private long _sinkRecords;

        // The last whole draw the worker ran (full path or repeated).
        private RegisterBanks? _repeatBanks;
        private SubmittedDcbState? _repeatState;
        private ulong _repeatSubmitId;
        private bool _repeatIndexed;
        private bool _repeatDirect;
        private DrawIndexedArguments _repeatArguments;
        private long _repeatItem;
        private long _repeatRecords;
        // It armed the recorder's template (one record, recorded as a plain draw).
        private bool _repeatTemplate;

        private long _repeatReportAt = Stopwatch.GetTimestamp();

        // SHARPEMU_DRAW_REPEAT=verify: what the fast path would have done for the draw now taking the full path.
        private sealed record RepeatVerification(
            IReadOnlyList<(string Name, object? Value)> Before,
            DrawCall Draw,
            DrawEmission Emission,
            IndexSource Index,
            GuestPrimitiveType PrimitiveType);

        private static bool IsDirect(PendingDraw draw) =>
            draw.IndirectOffsets is null &&
            (draw.Indexed ? draw.IndexedArguments.IndirectArgumentsAddress : draw.AutoArguments.IndirectArgumentsAddress) == 0;

        // True when the draw was repeated and nothing else is left to do for it. Under verify, the draw takes the full path
        // with what the fast path would have done in verification; under census it takes the full path.
        private bool TryRepeatPendingDraw(PendingDraw draw, out RepeatVerification? verification)
        {
            verification = null;
            DrawRepeat.NoteDraw();
            ReportDrawRepeat();
            var renderHost = _host.RenderHost;
            var item = renderHost?.DrawRepeatItem ?? 0;
            var direct = IsDirect(draw);
            if (item == 0 || item != _repeatItem + 1 || _repeatBanks is null || _sinkRecords != _repeatRecords || _recorder is null)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.NotAdjacent);
            }

            if (!ReferenceEquals(draw.Banks, _repeatBanks))
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.OtherBanks);
            }

            if (draw.Indexed != _repeatIndexed)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.OtherKind);
            }

            if (!direct || !_repeatDirect)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.Indirect);
            }

            DrawRepeat.NoteCandidate();
            if (!draw.Indexed)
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

            ref readonly var arguments = ref draw.IndexedArguments;
            var previous = _repeatArguments;
            if ((arguments with { IndexAddress = previous.IndexAddress, IndexCount = previous.IndexCount, PacketAddress = previous.PacketAddress, MustExecute = previous.MustExecute }) != previous)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.Arguments);
            }

            if (arguments.IndexCount == 0 || arguments.InstanceCount == 0)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.ZeroCount);
            }

            if (!_repeatTemplate)
            {
                return DrawRepeat.Refuse(DrawRepeat.Refusal.NoTemplate);
            }

            var refusal = _recorder.CheckRepeat();
            if (refusal != DrawRepeat.Refusal.Count)
            {
                _repeatTemplate = false;
                return DrawRepeat.Refuse(refusal);
            }

            switch (DrawRepeat.Mode)
            {
                case DrawRepeat.RepeatMode.Census:
                    DrawRepeat.NoteRepeated();
                    return false;
                case DrawRepeat.RepeatMode.Verify:
                {
                    var (repeatedDraw, emission, index) = _recorder.RepeatedDraw(arguments.IndexAddress, arguments.IndexCount);
                    verification = new RepeatVerification(renderHost!.DescribeDrawRepeatState(), repeatedDraw, emission, index,
                        _recorder.RepeatTemplate.PrimitiveType);
                    return false;
                }
            }

            using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawRepeat);
            RecordKnownColorTargets(draw.State, draw.Banks);
            var executing = _executing;
            _executing = draw.State;
            try
            {
                if (!_recorder.TryRepeat(draw.SubmitId, arguments.IndexAddress, arguments.IndexCount))
                {
                    _repeatTemplate = false;
                    return false;
                }
            }
            finally
            {
                _executing = executing;
            }

            // The draw took no resolution: its job is given up in stream order, and its argument window's keeper released.
            _parallel?.Drop(draw.Job);
            if (draw.Arguments.Keeper is { } keeper)
            {
                IndirectArgumentWindow.ReleaseKeeper(keeper);
            }

            DrawRepeat.NoteRepeated();
            _repeatArguments = arguments;
            _repeatItem = item;
            _repeatTemplate = _recorder.RepeatArmed;
            if (_repeatTemplate)
            {
                renderHost!.SealDrawRepeat();
            }

            return true;
        }

        // After the full path ran the draw: it is the previous draw for the next one, and a template when it recorded
        // exactly one record that armed one.
        private void NoteRepeatedDrawRan(PendingDraw draw, long recordsBefore, long armsBefore, RepeatVerification? verification)
        {
            var recorder = _recorder!;
            var records = _sinkRecords - recordsBefore;
            var armed = records == 1 && recorder.RepeatArms == armsBefore + 1 && recorder.RepeatArmed;
            if (verification is not null)
            {
                VerifyRepeat(draw, verification, records, armed);
            }

            _repeatBanks = draw.Banks;
            _repeatState = draw.State;
            _repeatSubmitId = draw.SubmitId;
            _repeatIndexed = draw.Indexed;
            _repeatDirect = IsDirect(draw);
            _repeatArguments = draw.IndexedArguments;
            _repeatItem = _host.RenderHost?.DrawRepeatItem ?? 0;
            _repeatRecords = _sinkRecords;
            _repeatTemplate = armed && _repeatDirect && draw.Indexed;
            if (_repeatTemplate)
            {
                _host.RenderHost!.SealDrawRepeat();
            }
            else
            {
                recorder.DisarmRepeat();
            }
        }

        private void VerifyRepeat(PendingDraw draw, RepeatVerification expected, long records, bool armed)
        {
            var renderHost = _host.RenderHost!;
            var differences = new List<string>();
            if (records != 1)
            {
                differences.Add($"records={records}");
            }

            if (!armed)
            {
                differences.Add("the full path did not record a plain draw");
            }
            else
            {
                var actual = _recorder!.RepeatTemplate;
                if (actual.Draw != expected.Draw) differences.Add($"draw: {actual.Draw} != {expected.Draw}");
                if (actual.Emission != expected.Emission) differences.Add($"emission: {actual.Emission} != {expected.Emission}");
                if (actual.Index != expected.Index) differences.Add($"index: {actual.Index} != {expected.Index}");
                if (actual.PrimitiveType != expected.PrimitiveType) differences.Add($"primitive: {actual.PrimitiveType} != {expected.PrimitiveType}");
                var bound = renderHost.BoundIndexBuffer;
                var obtained = renderHost.ObtainBuffer(expected.Index.Address, expected.Index.Size, isWritten: false);
                if (bound != obtained) differences.Add($"index buffer: {bound} != {obtained}");
            }

            var after = renderHost.DescribeDrawRepeatState();
            if (after.Count != expected.Before.Count)
            {
                differences.Add($"state entries {after.Count} != {expected.Before.Count}");
            }
            else
            {
                for (var index = 0; index < after.Count; index++)
                {
                    if (!Equals(after[index].Value, expected.Before[index].Value))
                    {
                        differences.Add($"{after[index].Name}: {after[index].Value} != {expected.Before[index].Value}");
                    }
                }
            }

            if (differences.Count != 0)
            {
                throw _host.Fatal(
                    $"SHARPEMU_DRAW_REPEAT=verify: the full path of a repeatable draw differs from its repeat: submit={draw.SubmitId} " +
                    $"index=0x{draw.IndexedArguments.IndexAddress:X16} count={draw.IndexedArguments.IndexCount}: {string.Join("; ", differences)}.");
            }

            DrawRepeat.NoteVerified();
        }

        private void ReportDrawRepeat()
        {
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
