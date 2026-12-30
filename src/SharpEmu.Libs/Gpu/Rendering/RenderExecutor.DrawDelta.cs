// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;

namespace SharpEmu.Libs.Gpu.Rendering;

// Draw delta (DrawDelta): the executor's half. A draw whose registers are the previous draw's but for the user data has the
// previous draw's program inputs (ResolveShaderPrograms derives them from the targets, the topology and the sample state),
// so its resolver job is taken with those, by the same take and the same checks as the full path's.
public sealed partial class RenderExecutor
{
    // The programs of a draw about to be drawn as a delta, with what the previous draw's were.
    internal readonly struct DeltaPrograms(GraphicsPrograms programs, GraphicsPrograms previous, bool pixelActive, bool storesMemory)
    {
        public GraphicsPrograms Programs { get; } = programs;

        public GraphicsPrograms Previous { get; } = previous;

        // Whether the draw runs its pixel stage (FillDraw: one that only drops pixels runs too).
        public bool PixelActive { get; } = pixelActive;

        // A written buffer the previous draw's descriptors left null may be a real one here (FillDraw's write stages).
        public bool StoresMemory { get; } = storesMemory;
    }

    /// <summary>
    /// Takes the resolver job of the draw (Prefetch.Current) for the program inputs of the draw before it, whose banks
    /// <paramref name="previous"/> marks. False with <paramref name="refusal"/>: Inputs when the last resolution was not that
    /// draw's, with the job left as it was; Take when the job was asked and refused, which no take may ask again.
    /// </summary>
    internal bool TryTakeDeltaPrograms(RegisterBanks banks, in RegisterBanksMark previous, out DeltaPrograms taken, out DrawDelta.Refusal refusal)
    {
        taken = default;
        if (_lastResolvedPrograms is not { } before || !_lastResolvedBanks.IsSameAs(in previous) || Prefetch is not { } prefetch)
        {
            refusal = DrawDelta.Refusal.Inputs;
            return false;
        }

        // As ResolveShaderPrograms: read before the take, so a state that moves after it leaves the carry a stale stamp.
        var programState = ProgramState;
        var inputs = _lastResolvedInputs;
        if (!prefetch.TryTakeGraphics(banks, in inputs, out var programs, DrawTakePath.Delta))
        {
            refusal = DrawDelta.Refusal.Take;
            return false;
        }

        NoteResolvedPrograms(banks, in inputs, programState, programs);
        refusal = DrawDelta.Refusal.Count;
        if (!programs.Available)
        {
            taken = new DeltaPrograms(programs, before, false, false);
            return true;
        }

        var pixelActive = inputs.PixelActive || programs.PixelInput.QuadDrop != QuadDrop.None;
        taken = new DeltaPrograms(programs, before, pixelActive,
            HasBufferWrites(programs.VertexInput.StageRef) || (pixelActive && DrawWritesMemory(programs.PixelInput.StageRef)));
        return true;
    }

    // The programs TryTakeDeltaPrograms took go to the draw's full path, whatever SHARPEMU_CARRY_DRAW_PROGRAMS says: its job
    // cannot be taken again. TryTakeCarriedPrograms asks for the same inputs and program state; the caller ends the carry.
    internal void CarryTakenPrograms(RegisterBanks banks)
    {
        _carryVerifies = false;
        _carryArmed = _lastResolvedBanks.Is(banks);
    }

    // The vertex offset and first instance an indexed draw is drawn with. An offset the indirect packet passes in a named
    // register is 0 in the arguments; a fetch the host replaced adds it from that register (ResolveVertexOffset(0, ...) and
    // ResolveInstanceOffset are 0 for a program that fetches itself).
    internal static (int VertexOffset, uint FirstInstance) ResolveIndexedOffsets(uint indexOffset, in DrawIndexedArguments arguments,
        VertexInputInfo vertexInput) =>
        arguments.OffsetSource == DrawOffsetSource.IndirectArguments
            ? (arguments.BaseVertex + (arguments.BaseVertexInRegister ? ResolveVertexOffset(0, vertexInput) : 0),
                arguments.FirstInstance + (arguments.FirstInstanceInRegister ? ResolveInstanceOffset(vertexInput) : 0))
            : (ResolveVertexOffset(indexOffset, vertexInput) + arguments.BaseVertex, ResolveInstanceOffset(vertexInput));

    // The same for a draw without an index buffer, once its counts are read (WithRecord): its first vertex and first instance.
    internal static (uint FirstVertex, uint FirstInstance) ResolveAutoOffsets(uint indexOffset, in DrawAutoArguments arguments,
        VertexInputInfo vertexInput) =>
        arguments.OffsetSource == DrawOffsetSource.IndirectArguments
            ? (unchecked((uint)((int)arguments.FirstVertex + (arguments.FirstVertexInRegister ? ResolveVertexOffset(0, vertexInput) : 0))),
                arguments.FirstInstance + (arguments.FirstInstanceInRegister ? ResolveInstanceOffset(vertexInput) : 0))
            : (unchecked((uint)(ResolveVertexOffset(indexOffset, vertexInput) + (int)arguments.FirstVertex)), ResolveInstanceOffset(vertexInput));

    // Whether the counts of the last indirect draw without an index buffer were read on the CPU for the host's launch alone
    // (IRenderHost.TakesIndirectDrawArguments): another draw of its state, whose record the GPU still writes, leaves them there.
    internal bool ReadCountsForLaunch { get; private set; }

    // An indirect draw's arguments with the counts and offsets its record holds, as a draw that has them.
    internal static DrawAutoArguments WithRecord(in DrawAutoArguments arguments, ReadOnlySpan<uint> record) => arguments with
    {
        VertexCount = record[0],
        InstanceCount = record[1],
        FirstVertex = record[2],
        FirstInstance = record[3],
        IndirectArgumentsAddress = 0,
    };
}
