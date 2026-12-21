// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// SHARPEMU_METAL_ENCODE_VERIFY=1 (a debug check, off by default): a record of what was really sent to the open render
/// encoder for the state the host shadows (the vertex, mesh and fragment buffer slots, cull, winding, depth clip, fill
/// and the depth/stencil state), kept apart from the host's own shadows. Every writer of those slots on the render
/// encoder notes its send here, the draw notes what the unshadowed path would have bound (Expect*), and the draw's check
/// compares the two: a skipped or offset-only send that left the encoder holding something else is caught at the draw.
/// </summary>
internal sealed class MetalEncodeVerify(bool armed = true)
{
    internal const int SlotCount = 31;
    private const int StageCount = 3;

    private enum SlotKind : byte { Unset, Buffer, Bytes }

    private struct Slot
    {
        public SlotKind Kind;
        public nint Buffer;
        public ulong Offset;
    }

    private readonly Slot[] _slots = new Slot[StageCount * SlotCount];
    private readonly nint[] _raster = [-1, -1, -1, -1];
    private bool _depthStencilKnown;
    private nint _depthStencil;

    // The binds the draw asked for (stage, slot, buffer, offset), checked at its end.
    private readonly List<(MetalGraphicsBindingStage Stage, int Slot, nint Buffer, ulong Offset)> _expected = [];

    // Set once a new encoder starts: a verify turned on mid-encoder cannot know what was sent before it.
    private bool _armed = armed;
    private string? _offsetDivergence;

    internal long Checks { get; private set; }

    internal void Reset()
    {
        Array.Clear(_slots);
        _raster.AsSpan().Fill(-1);
        _depthStencilKnown = false;
        _depthStencil = 0;
        _expected.Clear();
        _offsetDivergence = null;
        _armed = true;
    }

    private ref Slot At(MetalGraphicsBindingStage stage, int slot)
    {
        if ((uint)slot >= SlotCount)
        {
            throw new ArgumentOutOfRangeException(nameof(slot), slot, "A Metal buffer slot is out of range.");
        }

        return ref _slots[((int)stage * SlotCount) + slot];
    }

    internal void NoteBuffer(MetalGraphicsBindingStage stage, int slot, nint buffer, ulong offset) =>
        At(stage, slot) = new Slot { Kind = SlotKind.Buffer, Buffer = buffer, Offset = offset };

    internal void NoteBytes(MetalGraphicsBindingStage stage, int slot) =>
        At(stage, slot) = new Slot { Kind = SlotKind.Bytes };

    // -set*BufferOffset:atIndex: moves the offset of the buffer the slot holds; on a slot without one Metal's behaviour
    // is undefined, which the next check reports.
    internal void NoteOffset(MetalGraphicsBindingStage stage, int slot, ulong offset)
    {
        ref var held = ref At(stage, slot);
        if (_armed && (held.Kind != SlotKind.Buffer || held.Buffer == 0))
        {
            _offsetDivergence ??= $"{stage} slot {slot} took an offset-only bind while it holds {Describe(in held)}";
        }

        held.Offset = offset;
    }

    internal void NoteRaster(int which, nint value) => _raster[which] = value;

    internal void NoteDepthStencil(nint state)
    {
        _depthStencilKnown = true;
        _depthStencil = state;
    }

    internal void ExpectBuffer(MetalGraphicsBindingStage stage, int slot, nint buffer, ulong offset) =>
        _expected.Add((stage, slot, buffer, offset));

    // Null when every bind the draw asked for is what its slot holds.
    internal string? CheckExpectedBuffers()
    {
        if (!_armed)
        {
            return null;
        }

        Checks++;
        if (_offsetDivergence is not null)
        {
            return _offsetDivergence;
        }

        foreach (var (stage, slot, buffer, offset) in _expected)
        {
            ref readonly var held = ref At(stage, slot);
            var holds = held.Kind == SlotKind.Buffer
                ? held.Buffer == buffer && held.Offset == offset
                // A slot nothing was sent to holds no buffer, which is what a draw that binds none there needs.
                : held.Kind == SlotKind.Unset && buffer == 0;
            if (!holds)
            {
                return $"{stage} slot {slot} holds {Describe(in held)}, the draw binds buffer 0x{buffer:X} at {offset}";
            }
        }

        return null;
    }

    internal bool HoldsRaster(int which, nint value, out nint held)
    {
        held = _raster[which];
        return !_armed || held == value;
    }

    internal bool HoldsDepthStencil(nint state, out nint held)
    {
        held = _depthStencilKnown ? _depthStencil : -1;
        return !_armed || (_depthStencilKnown && _depthStencil == state);
    }

    internal void FinishDraw()
    {
        _expected.Clear();
        _offsetDivergence = null;
    }

    private static string Describe(in Slot slot) => slot.Kind switch
    {
        SlotKind.Buffer => $"buffer 0x{slot.Buffer:X} at {slot.Offset}",
        SlotKind.Bytes => "inline bytes",
        _ => "nothing",
    };
}
