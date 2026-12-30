// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Rendering;

// Draw delta (DrawDelta): the recorder's half. The draw is an adjacent replay of the sealed draw (IsReplayCandidate,
// TryReplayDraw) that is encoded as a repeat is (TryRepeat): the caller has shown that its registers are the sealed draw's
// but for the user data, so there is no record to compare and no state to send but what the replay binds.
internal sealed partial class RenderRecorder
{
    // The full path of a draw SHARPEMU_DRAW_DELTA=verify or SHARPEMU_DRAW_DELTA_NON_INDEXED=verify checks, against the host's
    // replay of it. Sequence: the host's item sequence as the draw was compared with the sealed one, 0 when it never was.
    // Offered: it is a replay of that draw, with these stages bound again. Compared: the host replayed it and the full path then
    // bound everything itself; Difference is what the two left bound apart.
    internal readonly record struct ReplayComparison(
        long Sequence, bool Offered, bool VertexTable, bool PixelTable, bool Compared = false, string? Difference = null);

    private bool _comparesReplay;
    private ReplayComparison _replayComparison;

    /// <summary>
    /// The next draw takes the full path to be checked: its bindings are made in full, never by the replay a repeat or a delta
    /// binds through, and compared with that replay's.
    /// </summary>
    internal void CompareNextReplay()
    {
        _comparesReplay = true;
        _replayComparison = default;
    }

    internal ReplayComparison TakeReplayComparison()
    {
        _comparesReplay = false;
        return _replayComparison;
    }

    // The stages of a delta as the replay binds them, and which of them it binds again. Read in the inputs, which nothing sets
    // between the comparison and the draw.
    internal readonly struct DeltaStages(VertexInputInfo vertexInput, PixelInputInfo pixelInput, bool pixelActive, bool vertexTable, bool pixelTable)
    {
        public readonly VertexInputInfo VertexInput = vertexInput;
        private readonly PixelInputInfo _pixelInput = pixelInput;
        public readonly bool PixelActive = pixelActive;
        public readonly bool VertexTable = vertexTable;
        public readonly bool PixelTable = pixelTable;

        public ref readonly ShaderStageResources Vertex => ref VertexInput.StageRef;
        public ref readonly ShaderStageResources Pixel => ref PixelStageOf(PixelActive, _pixelInput);
        public bool Rebinds => VertexTable || PixelTable;
    }

    /// <summary>
    /// What a delta needs of this recorder and the host before it takes its programs, besides CheckRepeat (which passed):
    /// the sealed draw right before it, its targets kept, and nothing the full path would do first that a delta leaves out.
    /// </summary>
    internal DrawDelta.Refusal CheckDelta()
    {
        if (ImageClearTrace.Enabled)
        {
            return DrawDelta.Refusal.Trace;
        }

        // The switch may have moved since the template armed; under verify the replay itself is what is compared.
        if (_repeatReadsPointers && (!ReplaysPointerReads || VerifiesPointerReads))
        {
            return DrawDelta.Refusal.PointerReads;
        }

        var sequence = _host.CurrentItemSequence;
        if (!DrawReplayEnabled || !_replayValid || sequence == 0 || sequence != _replaySequence + 1)
        {
            return DrawDelta.Refusal.NoReplay;
        }

        if (_host.CheckDrawDelta() is var host && host != DrawDelta.Refusal.Count)
        {
            return host;
        }

        // RepeatsKeptTargets and TryRestoreAttachments ask this and compare the targets, which the same registers give.
        return _inPlace.Valid && _host.DrawScope is { IsActive: true } scope && scope == _inPlace.Token
            ? DrawDelta.Refusal.Count
            : DrawDelta.Refusal.Targets;
    }

    /// <summary>
    /// The comparisons of the taken programs with the sealed draw (IsReplayCandidate, RefuseArm). Of a record the replay asks more;
    /// it holds here without one:
    /// <list type="bullet">
    /// <item>Its kind, topology, restart, dynamic state, targets, object id and quad coverage come from the registers and from
    /// program properties: both are the sealed draw's, once the handles and the stages' programs are.</item>
    /// <item>No trace, run, mesh or tessellation program, or metadata clear quad: the template armed without
    /// (RefuseArm), and each follows from the registers and the programs. CheckRepeat asks for the traces again.</item>
    /// <item>No store: a program without written buffers, storage images or device-address stores has none in any draw; the
    /// descriptors of written buffers are the draw's own, so those are asked again (StoresMemory).</item>
    /// <item>The pipeline: its key is the registers' stamps, the targets, the handles, the vertex input, the interpolator words
    /// and the blending flag. The last three come from the resolution and are compared.</item>
    /// </list>
    /// </summary>
    internal DrawDelta.Refusal CompareDelta(in RenderExecutor.DeltaPrograms taken, out DeltaStages stages)
    {
        stages = default;
        var programs = taken.Programs;
        if (RefusePrograms(programs, taken.Previous) is var refusal && refusal != DrawDelta.Refusal.Count)
        {
            return refusal;
        }

        if (taken.StoresMemory)
        {
            return DrawDelta.Refusal.Stores;
        }

        if (taken.PixelActive != _replayPixelActive)
        {
            return DrawDelta.Refusal.PixelActive;
        }

        if (programs.Vertex != _replayVertexProgram || (taken.PixelActive && programs.Pixel != _replayPixelProgram))
        {
            return DrawDelta.Refusal.Handles;
        }

        var vertexInput = programs.VertexInput;
        var vertexTable = false;
        var pixelTable = false;
        if (StageInputMismatch(vertexInput.StageRef, _replayVertex) is var vertexMismatch and >= 0)
        {
            if (!OnlyTableInputsDiffer(vertexMismatch, vertexInput.StageRef, _replayVertex))
            {
                return DrawDelta.StageRefusal(vertexMismatch, pixel: false);
            }

            vertexTable = true;
        }

        if (taken.PixelActive)
        {
            ref readonly var pixel = ref programs.PixelInput.StageRef;
            if (StageInputMismatch(pixel, _replayPixel) is var pixelMismatch and >= 0)
            {
                if (!OnlyTableInputsDiffer(pixelMismatch, pixel, _replayPixel))
                {
                    return DrawDelta.StageRefusal(pixelMismatch, pixel: true);
                }

                pixelTable = true;
            }

            var interpolators = programs.PixelInput.InterpolatorSettings;
            if (!ReferenceEquals(interpolators, _repeatInterpolators) && !interpolators.AsSpan().SequenceEqual(_repeatInterpolators))
            {
                return DrawDelta.Refusal.Interpolators;
            }
        }

        if (!SameVertexInput(vertexInput))
        {
            return DrawDelta.Refusal.VertexInput;
        }

        stages = new DeltaStages(vertexInput, programs.PixelInput, taken.PixelActive, vertexTable, pixelTable);
        return DrawDelta.Refusal.Count;
    }

    // What the executor and the pipeline take from a resolution besides its stages (ApplyProgramAdaptations, PipelineKey,
    // DropUnwrittenColorTargets).
    internal static DrawDelta.Refusal RefusePrograms(GraphicsPrograms programs, GraphicsPrograms previous) =>
        !programs.Available || programs.SolidClear is not null || programs.MeshInput is not null || programs.Tessellation is not null ||
        programs.VertexInput.Tessellation is not null || programs.DisableBlending != previous.DisableBlending ||
        programs.DropUnwrittenColorTargets != previous.DropUnwrittenColorTargets
            ? DrawDelta.Refusal.Programs
            : DrawDelta.Refusal.Count;

    /// <summary>
    /// The described draw with the offsets of its own user data. An indirect one's are its record's words, which TryDescribeRepeat
    /// read (TakeFinalRecord gives the full path the same).
    /// </summary>
    internal static RepeatedDraw DescribeDelta(in RepeatedDraw repeated, uint indexOffset, in DrawIndexedArguments arguments, VertexInputInfo vertexInput)
    {
        if (arguments.IndirectArgumentsAddress != 0)
        {
            return repeated;
        }

        var (vertexOffset, firstInstance) = RenderExecutor.ResolveIndexedOffsets(indexOffset, in arguments, vertexInput);
        return repeated with { Emission = repeated.Emission with { VertexOffset = vertexOffset, FirstInstance = firstInstance } };
    }

    /// <summary>
    /// The same for a draw without an index buffer: its counts are those of <paramref name="resolved"/>, which TryDescribeRepeat read,
    /// or left to the GPU at its record's address.
    /// </summary>
    internal static RepeatedDraw DescribeDelta(in RepeatedDraw repeated, uint indexOffset, in DrawAutoArguments resolved, VertexInputInfo vertexInput)
    {
        var (firstVertex, firstInstance) = RenderExecutor.ResolveAutoOffsets(indexOffset, in resolved, vertexInput);
        return repeated with
        {
            Draw = repeated.Draw with { Count = resolved.VertexCount, InstanceCount = resolved.InstanceCount, FirstInstance = resolved.FirstInstance },
            Emission = repeated.Emission with
            {
                FirstVertex = firstVertex, FirstInstance = firstInstance, IndirectArgumentsAddress = resolved.IndirectArgumentsAddress,
            },
        };
    }

    /// <summary>
    /// Binds the delta through the host's replay and encodes it (CheckRepeat, CheckDelta and CompareDelta passed just before).
    /// Afterwards the template, the sealed replay and the host's seals are those the full path's replay of the draw leaves.
    /// On a refusal nothing is drawn, the template is disarmed and the draw takes the full path.
    /// </summary>
    internal DrawDelta.Refusal TryDrawDelta(ulong submitId, in RepeatedDraw repeated, in DeltaStages stages)
    {
        // As before a full path's preparation: single-copy chunks under the ranges are given back, which can end the submission.
        if (_repeatReadsPointers)
        {
            _host.BeforeDeviceAddressPreparation(stages.PixelActive ? [stages.Vertex, stages.Pixel] : [stages.Vertex]);
            if (_host.CheckDrawRepeat() != DrawRepeat.Refusal.Count)
            {
                _repeatArmed = false;
                return DrawDelta.Refusal.HostMoved;
            }
        }

        var refusal = DrawDelta.Refusal.Count;
        using (_host.BeginDrawDelta())
        {
            refusal = EncodeDelta(submitId, in repeated, in stages);
        }

        // As the end of a record (ResolvedDraw.ResetBindings); it moves the acquisition count the repeat's seal holds, so that comes after.
        _host.ResetBindings();
        if (refusal != DrawDelta.Refusal.Count)
        {
            _repeatArmed = false;
            return refusal;
        }

        _host.SealDrawRepeat();
        return refusal;
    }

    private DrawDelta.Refusal EncodeDelta(ulong submitId, in RepeatedDraw repeated, in DeltaStages stages)
    {
        var (draw, emission, index) = repeated;
        ref readonly var vertex = ref stages.Vertex;
        // The full path's order: the index range first, then what the replay binds.
        BufferBinding binding;
        if (index == _repeatIndex)
        {
            binding = _host.BoundIndexBuffer;
        }
        else
        {
            using (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Tag(SharpEmu.HLE.GpuMemory.OverlapTag.Index))
            {
                binding = _host.ObtainBuffer(index.Address, index.Size, isWritten: false);
            }

            if (_host.CheckDrawRepeat() != DrawRepeat.Refusal.Count)
            {
                return DrawDelta.Refusal.IndexMoved;
            }
        }

        var arguments = default(BufferBinding);
        if (repeated.CountsOnGpu)
        {
            arguments = _host.ObtainBuffer(emission.IndirectArgumentsAddress, RenderExecutor.AutoIndirectArgumentsSize, isWritten: false);
            if (_host.CheckDrawRepeat() != DrawRepeat.Refusal.Count)
            {
                return DrawDelta.Refusal.RecordMoved;
            }

            if (!TryGuardInScope(in emission, draw.Count, null, ref arguments))
            {
                return DrawDelta.Refusal.RecordGuard;
            }
        }

        var replayed = stages.Rebinds
            ? _host.TryReplayDrawTables(in _repeatPipeline, in vertex, in stages.Pixel, stages.PixelActive, stages.VertexTable, stages.PixelTable)
            : _host.TryReplayDraw(in _repeatPipeline, vertex.Resources.UserData,
                stages.PixelActive ? stages.Pixel.Resources.UserData : ReadOnlySpan<uint>.Empty);
        if (!replayed)
        {
            // The host's seal is spent: the full path does not offer the draw to the replay again.
            _replayValid = false;
            return DrawDelta.Refusal.HostReplay;
        }

        // The replay asks for the pass, the submission and the images again after it bound buffers, not for the rest of what
        // the encoder's state stands on.
        if (_host.CheckDrawRepeat() != DrawRepeat.Refusal.Count)
        {
            _replayValid = false;
            return DrawDelta.Refusal.HostReplayMoved;
        }

        SetSealedDrawDebugInformation(submitId, in repeated);
        // Whether the stages count any texture depends on the program and its mip statistics, which the comparison covers.
        if (_repeatNotesSampled)
        {
            NoteSampledTextures(vertex);
            NoteSampledTextures(stages.Pixel);
        }

        if (_repeatSetBindDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x100);
        }

        if (_repeatIndexed)
        {
            _host.DrawDeltaIndexed(binding, index.Type, draw.Count, draw.InstanceCount, emission.FirstIndex, emission.VertexOffset, emission.FirstInstance);
        }
        else if (repeated.CountsOnGpu)
        {
            _host.PrepareIndirectDraw(in _repeatPipeline, emission.IndirectArgumentsAddress, arguments, indexed: false, emission.IndirectIndexLimit);
            _host.DrawDeltaIndirect(arguments);
        }
        else
        {
            _host.DrawSealedNonIndexed(draw.Count, draw.InstanceCount, emission.FirstVertex, emission.FirstInstance, rebound: true);
        }

        if (_repeatSetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x600);
        }

        // As TryReplayDraw: which draw the next one is compared with.
        if (stages.Rebinds && _host.KeepsReboundDraw)
        {
            _replayVertex = vertex;
            _replayPixel = stages.Pixel;
        }

        _replaySequence = _host.CurrentItemSequence;
        _host.SealDrawReplay();
        _drawReplays.Increment();
        if (_repeatReadsPointers)
        {
            _pointerReplays.Increment();
        }

        if (ReadsFlattenedTable(vertex.Program) || (stages.PixelActive && ReadsFlattenedTable(stages.Pixel.Program)))
        {
            _drawTableReplays.Increment();
        }

        _repeatVertexInput = stages.VertexInput;
        KeepRepeatStages(in vertex, in stages.Pixel);
        _repeatIndex = index;
        _repeatDraw = draw;
        _repeatEmission = emission;
        return DrawDelta.Refusal.Count;
    }
}
