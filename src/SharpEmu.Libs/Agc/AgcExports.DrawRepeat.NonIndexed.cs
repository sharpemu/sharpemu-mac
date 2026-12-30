// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Libs.Agc;

public static partial class AgcExports
{
    // What a repeat and a delta ask by the draw's kind (SHARPEMU_DRAW_DELTA_NON_INDEXED): a draw without an index buffer takes
    // every count and offset from its packet or from its record. Where the full path would read the record on the CPU (a mesh
    // pipeline sized from it, a program that has to know the count) it is read for each draw, while no GPU work can still write
    // it. Where the full path would leave it to the GPU (a plain pipeline, or a mesh pipeline whose record GPU work still writes) a
    // delta does too. The two leave the same state on the encoder, so either may follow the other.
    public sealed partial class CommandStreamTranslation
    {
        private DrawAutoArguments _repeatAutoArguments;

        // The full path of a draw like the sealed one leaves its record to the GPU when the host takes it so.
        private bool _repeatLeavesRecord;

        private bool RepeatsArguments(PendingDraw draw) =>
            draw.Indexed ? RepeatsArguments(in draw.IndexedArguments) : RepeatsArguments(in draw.AutoArguments);

        // An indexed draw follows one of its own kind. Without an index buffer a direct draw follows any, and an indirect one only a
        // chain that began with an indirect one: where its full path reads the record is known from that one alone.
        private bool TakesKind(PendingDraw draw, DrawKind kind) =>
            kind != DrawKind.Run && (kind == _repeatKind || (!draw.Indexed && _repeatKind == DrawKind.Indirect));

        // Whether the arguments are the previous draw's but for the counts and the offsets, with where those are: they are resolved
        // for each draw (RenderExecutor.ResolveAutoOffsets). The registers a program takes its offsets from are part of its inputs.
        // Of a packet's, a first instance is none a draw may carry (DrawAutoCore stops there).
        private bool RepeatsArguments(in DrawAutoArguments arguments)
        {
            var previous = _repeatAutoArguments;
            return (arguments.OffsetSource != DrawOffsetSource.Packet || arguments.FirstInstance == 0) &&
                (arguments with
                {
                    PacketAddress = previous.PacketAddress,
                    Opcode = previous.Opcode,
                    OffsetSource = previous.OffsetSource,
                    FirstVertexInRegister = previous.FirstVertexInRegister,
                    FirstInstanceInRegister = previous.FirstInstanceInRegister,
                    VertexCount = previous.VertexCount,
                    InstanceCount = previous.InstanceCount,
                    FirstVertex = previous.FirstVertex,
                    FirstInstance = previous.FirstInstance,
                    IndirectArgumentsAddress = previous.IndirectArgumentsAddress,
                    MustExecute = previous.MustExecute,
                }) == previous;
        }

        // An indirect draw's packet holds no counts, but for the bound an indexed one's index buffer sets.
        private static bool HasZeroCount(PendingDraw draw, DrawKind kind) =>
            draw.Indexed ? draw.IndexedArguments.IndexCount == 0 || draw.IndexedArguments.InstanceCount == 0
            : kind == DrawKind.Direct && (draw.AutoArguments.VertexCount == 0 || draw.AutoArguments.InstanceCount == 0);

        // An indexed indirect draw whose record the executor read on the CPU armed as a direct one, and repeats nothing: its record
        // is read otherwise (TakeFinalRecord).
        private bool TemplateTakes(PendingDraw draw, DrawKind kind) =>
            _repeatTemplate && (!draw.Indexed || _recorder!.RepeatIndirect == (kind == DrawKind.Indirect));

        // resolved: of a draw without an index buffer, its arguments with the counts read, or its record's address still there.
        private bool TryDescribePendingDraw(PendingDraw draw, out DrawAutoArguments resolved, out RenderRecorder.RepeatedDraw repeated)
        {
            if (draw.Indexed)
            {
                resolved = default;
                return _recorder!.TryDescribeRepeat(in draw.IndexedArguments, out repeated);
            }

            return _recorder!.TryDescribeRepeat(in draw.AutoArguments, draw.Banks.UserConfig.IndexOffset, _repeatLeavesRecord, out resolved, out repeated);
        }

        // Verify: the fast path's draw and the full path's, comparable. Who reads the record of a draw without an index buffer may
        // differ between them, as with launches outside the pass (SHARPEMU_METAL_V2_LAUNCH_IN_PASS=0), where only the full path
        // leaves it to the GPU: both draw what it holds, so the one that names its address is compared by its words. False when
        // they cannot be read.
        private bool TryCountAlike(PendingDraw draw, in RenderRecorder.RepeatedDraw fast, in RenderRecorder.RepeatedDraw full,
            out RenderRecorder.RepeatedDraw fastCounted, out RenderRecorder.RepeatedDraw fullCounted)
        {
            (fastCounted, fullCounted) = (fast, full);
            return draw.Indexed || fast.CountsOnGpu == full.CountsOnGpu ||
                (fast.CountsOnGpu ? _recorder!.TryReadCounts(in fast, out fastCounted) : _recorder!.TryReadCounts(in full, out fullCounted));
        }

        // An indirect draw without an index buffer whose record is read on the CPU is recorded a first time for its targets, with no
        // draw, before it starts again from the counts (RenderExecutor.DrawAutoAgainWithCpuArguments).
        private static bool IsOneDraw(PendingDraw draw, long records) =>
            records == 1 || (records == 2 && !draw.Indexed && KindOf(draw) == DrawKind.Indirect);

        // The draw's record says to draw nothing. Its full path acquires the targets, which the sealed draw holds, and records no
        // draw (RenderExecutor.TrySkipEmptyAutoDraw), but leaves nothing sealed: here the sealed draw stays the one the next draw is
        // compared with. An indexed draw's full path seals, and a verified one has nothing to compare.
        private bool TryPassEmptyDraw(PendingDraw draw, long item)
        {
            if (draw.Indexed || DrawDelta.Verifies(indexed: false) || LiveSwitches.SkipEmptyDraws.Value != 1)
            {
                return false;
            }

            RecordKnownColorTargets(draw.State, draw.Banks);
            _recorder!.PassSealedDraw();
            DropPendingDraw(draw);
            DrawDelta.NoteEmpty();
            _repeatItem = item;
            return true;
        }
    }
}
