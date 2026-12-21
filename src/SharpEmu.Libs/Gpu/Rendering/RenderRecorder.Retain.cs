// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;

namespace SharpEmu.Libs.Gpu.Rendering;

// Retained draw records (DrawRetain, SHARPEMU_DRAW_RETAIN): the replay's basis looked up by content. Every full draw the
// replay seals (SealReplay) also leaves a retained basis keyed by what the replay compares; a draw the adjacent replay
// refuses for a comparison (another program, descriptor word, vertex input, or no sealed previous draw) looks its key up,
// compares the entry exactly as the adjacent replay compares the previous draw, and binds through the host's retained
// capture (IRenderHost.TryRetainDraw), which re-checks every binding against the current submission, pass and caches.
internal sealed partial class RenderRecorder
{
    private sealed class RetainedBasis
    {
        public ulong Key;
        public ShaderStageResources Vertex;
        public ShaderStageResources Pixel;
        public VertexInputBuffer[] VertexBuffers = [];
        public VertexAttributeResource[] VertexAttributes = [];
        public bool PixelActive;
        public ShaderProgram VertexProgram;
        public ShaderProgram PixelProgram;
        public object Capture = null!;
    }

    // Two generations of at most DrawRetain.Capacity bases each: when the young one is full it becomes the old one (the
    // old one dropped); a basis found in the old one moves to the young one. So the bases a frame uses survive the next
    // frame, and at most 2 x Capacity bases (with the host's captures) are held.
    private Dictionary<ulong, RetainedBasis> _retained = new();
    private Dictionary<ulong, RetainedBasis> _retainedOld = new();
    private RetainedBasis? _retainHit;
    private bool _retainVerifyPending;

    /// <summary>Draws this recorder bound from a retained basis, for the worker's per-draw cost split.</summary>
    internal long DrawsRetained;

    /// <summary>Retained bases held, for tests.</summary>
    internal int RetainedCount => _retained.Count + _retainedOld.Count;

    private long _retainEpoch;

    // A live change of SHARPEMU_DRAW_RETAIN (DrawRetain.Epoch) drops the bases held under the mode before.
    private void SyncRetainEpoch()
    {
        var epoch = DrawRetain.Epoch;
        if (_retainEpoch != epoch)
        {
            _retainEpoch = epoch;
            ClearRetained();
        }
    }

    /// <summary>Drops every retained basis (tests, teardown).</summary>
    internal void ClearRetained()
    {
        _retained.Clear();
        _retainedOld.Clear();
    }

    private bool TryGetRetained(ulong key, out RetainedBasis basis)
    {
        if (_retained.TryGetValue(key, out basis!))
        {
            return true;
        }

        if (!_retainedOld.Remove(key, out basis!))
        {
            return false;
        }

        AddRetained(basis);
        return true;
    }

    private void AddRetained(RetainedBasis basis)
    {
        if (!_retained.ContainsKey(basis.Key) && _retained.Count >= DrawRetain.Capacity)
        {
            (_retainedOld, _retained) = (_retained, _retainedOld);
            _retained.Clear();
            DrawRetain.NoteEviction();
        }

        _retainedOld.Remove(basis.Key);
        _retained[basis.Key] = basis;
    }

    // The adjacent replay's misses a retained basis may answer: the comparisons with the previous draw and a previous
    // draw that was not sealed or was not the item just before. Not: a draw the replay never takes (an indexed run,
    // targets not kept, another kind, writes, stores, a trace), nor the host's or the attachments' refusals.
    // Device-address ranges and heaps (vertex/pixel _ranges, _heaps: 8, 9, 17, 18) are never sealed, so they look nothing up.
    internal static bool RetainableMiss(int reason) => reason is (>= 0 and <= 20 or 23 or 30) and not (8 or 9 or 17 or 18);

    private static ulong Mix(ulong hash, ulong value) => (hash ^ value) * 0x100000001B3UL + (value >> 29);

    private static ulong HashWords(ulong hash, uint[]? words)
    {
        if (words is null)
        {
            return Mix(hash, 0xFFFF_FFFFUL);
        }

        hash = Mix(hash, (ulong)words.Length);
        for (var index = 0; index < words.Length; index++)
        {
            hash = Mix(hash, words[index]);
        }

        return hash;
    }

    private static ulong HashWordSets(ulong hash, uint[][] sets)
    {
        hash = Mix(hash, (ulong)sets.Length);
        foreach (var words in sets)
        {
            hash = HashWords(hash, words);
        }

        return hash;
    }

    private static ulong HashStage(ulong hash, in ShaderStageResources stage)
    {
        hash = Mix(hash, (ulong)RuntimeHelpers.GetHashCode(stage.Program));
        hash = Mix(hash, stage.ShaderBase);
        hash = Mix(hash, (ulong)(stage.ThreadLimits?.GetHashCode() ?? 0));
        var resources = stage.Resources;
        hash = HashWordSets(hash, resources.Images);
        hash = HashWordSets(hash, resources.Samplers);
        hash = HashWordSets(hash, resources.Buffers);
        return HashWords(hash, resources.FlattenedResourceTable);
    }

    // The key of everything the replay compares but the user data (which the host patches): equal keys may still differ
    // (a collision), so a found entry is compared in full (RetainedMismatch) before it is used.
    internal static ulong RetainKey(in ShaderStageResources vertex, in ShaderStageResources pixel, bool pixelActive,
        ShaderProgram vertexProgram, ShaderProgram pixelProgram, VertexInputBuffer[] buffers, VertexAttributeResource[] attributes)
    {
        var hash = 0xCBF29CE484222325UL;
        hash = Mix(hash, pixelActive ? 1UL : 2UL);
        hash = Mix(hash, (ulong)vertexProgram.GetHashCode());
        hash = HashStage(hash, in vertex);
        if (pixelActive)
        {
            hash = Mix(hash, (ulong)pixelProgram.GetHashCode());
            hash = HashStage(hash, in pixel);
        }

        hash = Mix(hash, (ulong)buffers.Length);
        foreach (var buffer in buffers)
        {
            hash = Mix(hash, (ulong)buffer.GetHashCode());
        }

        hash = Mix(hash, (ulong)attributes.Length);
        foreach (var attribute in attributes)
        {
            hash = Mix(hash, (ulong)attribute.GetHashCode());
        }

        return hash;
    }

    private static ulong RetainKeyOf(in DrawState state, VertexInputInfo vertexInput, PixelInputInfo pixelInput) =>
        RetainKey(vertexInput.Stage, state.PixelActive ? pixelInput.Stage : default, state.PixelActive,
            state.Programs.Vertex, state.PixelActive ? state.Programs.Pixel : default, vertexInput.Buffers, vertexInput.Attributes);

    // The adjacent replay's comparisons (IsAdjacentReplayCandidate) against a retained basis; false on any difference.
    private static bool RetainedMatches(RetainedBasis basis, in DrawState state, VertexInputInfo vertexInput, PixelInputInfo pixelInput) =>
        state.PixelActive == basis.PixelActive &&
        state.Programs.Vertex == basis.VertexProgram &&
        (!state.PixelActive || state.Programs.Pixel == basis.PixelProgram) &&
        StageInputMismatch(vertexInput.Stage, basis.Vertex) < 0 &&
        (!state.PixelActive || StageInputMismatch(pixelInput.Stage, basis.Pixel) < 0) &&
        vertexInput.Tessellation is null &&
        (ReferenceEquals(vertexInput.Buffers, basis.VertexBuffers) || vertexInput.Buffers.AsSpan().SequenceEqual(basis.VertexBuffers)) &&
        (ReferenceEquals(vertexInput.Attributes, basis.VertexAttributes) || vertexInput.Attributes.AsSpan().SequenceEqual(basis.VertexAttributes));

    private bool TryFindRetained(in DrawState state, VertexInputInfo vertexInput, PixelInputInfo pixelInput)
    {
        SyncRetainEpoch();
        DrawRetain.NoteLookup();
        var key = RetainKeyOf(in state, vertexInput, pixelInput);
        if (!TryGetRetained(key, out var basis))
        {
            return DrawRetain.Refuse(DrawRetain.Refusal.NoEntry);
        }

        if (!RetainedMatches(basis, in state, vertexInput, pixelInput))
        {
            return DrawRetain.Refuse(DrawRetain.Refusal.Content);
        }

        _retainHit = basis;
        return true;
    }

    // Inside TryReplayDraw, where the adjacent replay asks the host: the host binds the retained capture (or, under
    // verify, only works out what it would bind, and the draw takes the full path).
    private bool TryBindRetained(RetainedBasis basis, in PipelineHandle pipeline, in DrawState state, VertexInputInfo vertexInput,
        PixelInputInfo pixelInput)
    {
        var verify = DrawRetain.Mode == DrawRetain.RetainMode.Verify;
        var refusal = _host.TryRetainDraw(basis.Capture, in pipeline, vertexInput.Stage,
            state.PixelActive ? pixelInput.Stage : default, state.PixelActive, verify);
        if (refusal != DrawRetain.Refusal.Count)
        {
            // A capture the host refused does not come back (its stamps or memo answers moved): the next full draw
            // with this key captures again.
            _retained.Remove(basis.Key);
            _retainedOld.Remove(basis.Key);

            return DrawRetain.Refuse(refusal);
        }

        if (verify)
        {
            // Counted as verified once the full path's bindings compared equal (FinishRetainVerify).
            _retainVerifyPending = true;
            return false;
        }

        DrawRetain.NoteHit();
        DrawsRetained++;
        return true;
    }

    // After a retained draw: it is the adjacent basis, as SealReplay makes a full draw.
    private void SealRetainedAsBasis(in DrawState state, VertexInputInfo vertexInput, PixelInputInfo pixelInput, long sequence)
    {
        _replayVertex = vertexInput.Stage;
        _replayPixel = state.PixelActive ? pixelInput.Stage : default;
        _replayVertexBuffers = vertexInput.Buffers;
        _replayVertexAttributes = vertexInput.Attributes;
        _replayPixelActive = state.PixelActive;
        _replayVertexProgram = state.Programs.Vertex;
        _replayPixelProgram = state.PixelActive ? state.Programs.Pixel : default;
        _replaySequence = sequence;
        _replayValid = sequence != 0;
        _host.SealDrawReplay();
    }

    // After a full draw SealReplay sealed: the host's capture of what it bound, kept under the draw's key.
    private void RetainSealed(in DrawState state, VertexInputInfo vertexInput, PixelInputInfo pixelInput)
    {
        SyncRetainEpoch();
        // Verify: this full draw stands in for one a retained capture would have served. Keep that capture, as =1 would
        // keep serving it: recaptured here, verify only ever compared captures one occurrence old and never saw what
        // goes stale over many frames.
        if (_retainVerifyPending)
        {
            return;
        }

        var capture = _host.CaptureRetainedDraw(out var refusal);
        if (capture is null)
        {
            DrawRetain.RefuseCapture(refusal);
            return;
        }

        var key = RetainKeyOf(in state, vertexInput, pixelInput);
        AddRetained(new RetainedBasis
        {
            Key = key,
            Vertex = vertexInput.Stage,
            Pixel = state.PixelActive ? pixelInput.Stage : default,
            VertexBuffers = vertexInput.Buffers,
            VertexAttributes = vertexInput.Attributes,
            PixelActive = state.PixelActive,
            VertexProgram = state.Programs.Vertex,
            PixelProgram = state.PixelActive ? state.Programs.Pixel : default,
            Capture = capture,
        });
        DrawRetain.NoteCapture();
    }

    // Verify: the full path of a draw a retained basis would have served has run; the host compares what it bound.
    private void FinishRetainVerify()
    {
        _retainVerifyPending = false;
        if (_host.VerifyRetainedDraw(out var compared) is { } difference)
        {
            throw _host.Fatal($"A retained draw (SHARPEMU_DRAW_RETAIN=verify) differs from the full path: {difference}.");
        }

        if (compared)
        {
            DrawRetain.NoteVerified();
        }
        else
        {
            DrawRetain.NoteVerifySkipped();
        }
    }
}
