// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;

namespace SharpEmu.Libs.Gpu.Rendering;

internal sealed partial class RenderRecorder
{
    // An indexed indirect draw whose record no GPU work can still write is drawn from the words the record holds now:
    // the host binds no argument buffer for it and its GPU fetches none. The bound index range and the program stay those
    // of the indirect draw. A rectangle list keeps the record, which its pass reads itself.
    private void TakeFinalRecord(ResolvedDraw record, ref DrawCall draw, ref DrawEmission emission)
    {
        if (LiveSwitches.DirectFinalRecords.Value == 0 || record.IndirectOffsets is not null ||
            record.PrimitiveType is GuestPrimitiveType.RectangleList or GuestPrimitiveType.RectangleListLegacy)
        {
            return;
        }

        Span<uint> words = stackalloc uint[(int)(RenderExecutor.IndexedIndirectArgumentsSize / sizeof(uint))];
        if (!_host.TryReadFinalIndirectRecord(emission.IndirectArgumentsAddress, MemoryMarshal.AsBytes(words)))
        {
            return;
        }

        // The same bounds as a record the interpreter or the GPU's guard reads.
        var guarded = IndirectArgumentGuard.ClampDrawIndexed(words, emission.IndirectIndexLimit);
        draw = draw with { Count = guarded.IndexCount, InstanceCount = guarded.InstanceCount, FirstInstance = words[4] };
        emission = emission with
        {
            IndirectArgumentsAddress = 0,
            FirstIndex = guarded.FirstIndex,
            VertexOffset = unchecked((int)words[3]),
            FirstInstance = words[4],
        };
    }

    // Whether the draw came with an indirect record that says nothing and would open a render pass for it. Nothing is drawn
    // from such a record, but the pass is an encoder of its own between the ones around it, with every attachment to load
    // and store: Ghost of Tsushima draws its ground cover from counts that are zero most of the time, one such pass after
    // each count. Asked once everything of the draw is prepared, where a draw whose pipeline still compiles is left out
    // too: the pipeline is made now and not at the first count above zero. A pass whose load actions clear is opened all the
    // same, since the acquisition took that clear for it, and one that is open on these attachments goes on.
    private bool OpensPassForNothing(ResolvedDraw record, in DrawState state, in DrawCall draw, in DrawEmission emission, bool reusedAttachments) =>
        record.Emission.IndirectArgumentsAddress != 0 && emission.IndirectArgumentsAddress == 0 &&
        (draw.Count == 0 || draw.InstanceCount == 0) &&
        !(reusedAttachments && _host.DrawScope.Scope == _inPlace.Token.Scope) && !CarriesClear(in state.Rendering);
}
