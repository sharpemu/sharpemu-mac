// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

// The only senders of buffer, bytes and buffer-offset binds to the open render encoder's vertex, mesh and fragment slots.
// Each send is noted in SHARPEMU_METAL_ENCODE_VERIFY's record, and every bind but an offset move forgets what the host's
// shadows (the vertex-buffer slots, the stage-buffer memo) say the slot holds; the two shadow owners (the vertex-buffer
// loops, BindStageBuffer) record their own bind after the send. Metal offers no way to read an encoder's bindings back,
// so the record cannot be checked against the encoder itself; what keeps it complete is that no other code sends these
// selectors (MetalRenderEncoderBindSourceTests scans the backend for a send outside this file).
internal sealed partial class MetalRenderHost
{
    private static nint BufferSelectorOf(MetalGraphicsBindingStage stage) => stage switch
    {
        MetalGraphicsBindingStage.Vertex => SelSetVertexBuffer,
        MetalGraphicsBindingStage.Mesh => SelSetMeshBuffer,
        _ => SelSetFragmentBuffer,
    };

    private static nint BytesSelectorOf(MetalGraphicsBindingStage stage) => stage switch
    {
        MetalGraphicsBindingStage.Vertex => SelSetVertexBytes,
        MetalGraphicsBindingStage.Mesh => SelSetMeshBytes,
        _ => SelSetFragmentBytes,
    };

    private static nint OffsetSelectorOf(MetalGraphicsBindingStage stage) => stage switch
    {
        MetalGraphicsBindingStage.Vertex => SelSetVertexBufferOffset,
        MetalGraphicsBindingStage.Mesh => SelSetMeshBufferOffset,
        _ => SelSetFragmentBufferOffset,
    };

    private static readonly nint SelSetMeshBytes = MetalNative.Selector("setMeshBytes:length:atIndex:");
    private static readonly nint SelSetFragmentBytes = MetalNative.Selector("setFragmentBytes:length:atIndex:");

    /// <summary>Binds <paramref name="buffer"/> at <paramref name="offset"/> to a slot of the open render encoder.</summary>
    private void SendRenderBuffer(MetalGraphicsBindingStage stage, nint buffer, ulong offset, int slot)
    {
        MetalNative.SendSetBuffer(_renderEncoder, BufferSelectorOf(stage), buffer, (nuint)offset, (nuint)slot);
        _encodeVerify?.NoteBuffer(stage, slot, buffer, offset);
        ForgetShadowedSlot(stage, slot);
    }

    // The mesh and rectangle-list slot constants are unsigned.
    private void SendRenderBuffer(MetalGraphicsBindingStage stage, nint buffer, ulong offset, uint slot) =>
        SendRenderBuffer(stage, buffer, offset, checked((int)slot));

    /// <summary>Sends inline bytes to a slot of the open render encoder.</summary>
    private void SendRenderBytes(MetalGraphicsBindingStage stage, nint bytes, nuint length, int slot)
    {
        MetalV2Native.SendSetBytes(_renderEncoder, BytesSelectorOf(stage), bytes, length, (nuint)slot);
        _encodeVerify?.NoteBytes(stage, slot);
        ForgetShadowedSlot(stage, slot);
    }

    /// <summary>Moves the offset of the buffer a slot of the open render encoder holds; the caller owns the shadow.</summary>
    private void SendRenderBufferOffset(MetalGraphicsBindingStage stage, ulong offset, int slot)
    {
        MetalV2Native.SendSetBufferOffset(_renderEncoder, OffsetSelectorOf(stage), (nuint)offset, (nuint)slot);
        _encodeVerify?.NoteOffset(stage, slot, offset);
    }

    private void ForgetShadowedSlot(MetalGraphicsBindingStage stage, int slot)
    {
        if (stage == MetalGraphicsBindingStage.Vertex && (uint)(slot - VertexBufferSlotBase) < (uint)_boundVertexBuffers.Length)
        {
            _boundVertexBuffers[slot - VertexBufferSlotBase] = -1;
        }

        _graphicsBindings.Forget(stage, slot);
    }
}
