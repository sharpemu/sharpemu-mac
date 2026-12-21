// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

internal enum MetalGraphicsBindingStage { Vertex, Mesh, Fragment }

internal enum MetalGraphicsBindingMatch { Rebind, Same, Offset }

// Only graphics argument/push slots. The host resets these decisions whenever it forgets
// encoder state, including when a new native encoder reuses an old encoder's pointer.
internal sealed class MetalGraphicsBindingMemo
{
    private struct Entry
    {
        internal bool Known;
        internal nint Selector;
        internal nint Buffer;
        internal ulong Offset;
    }

    private readonly Entry[] _entries = new Entry[6];

    internal bool Matches(MetalGraphicsBindingStage stage, nint selector, int slot, nint buffer, ulong offset) =>
        Compare(stage, selector, slot, buffer, offset) == MetalGraphicsBindingMatch.Same;

    // Same: the slot holds this buffer at this offset. Offset: it holds this (non-null) buffer at another offset, which
    // -set*BufferOffset:atIndex: moves without binding the buffer again. Rebind: anything else.
    internal MetalGraphicsBindingMatch Compare(MetalGraphicsBindingStage stage, nint selector, int slot, nint buffer, ulong offset)
    {
        ref var entry = ref _entries[(int)stage * 2 + slot];
        if (!entry.Known || entry.Selector != selector || entry.Buffer != buffer)
        {
            return MetalGraphicsBindingMatch.Rebind;
        }

        return entry.Offset == offset ? MetalGraphicsBindingMatch.Same
            : buffer != 0 ? MetalGraphicsBindingMatch.Offset
            : MetalGraphicsBindingMatch.Rebind;
    }

    // Call only after the corresponding native binding call succeeds.
    internal void Record(MetalGraphicsBindingStage stage, nint selector, int slot, nint buffer, ulong offset) =>
        _entries[(int)stage * 2 + slot] = new Entry { Known = true, Selector = selector, Buffer = buffer, Offset = offset };

    // Another writer sent something else to the slot (MetalRenderHost.SendRenderBuffer and its siblings).
    internal void Forget(MetalGraphicsBindingStage stage, int slot)
    {
        if ((uint)slot < 2)
        {
            _entries[(int)stage * 2 + slot] = default;
        }
    }

    internal void Reset() => Array.Clear(_entries);
}
