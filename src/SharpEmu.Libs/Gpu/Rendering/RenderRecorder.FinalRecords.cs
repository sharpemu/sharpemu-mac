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
}
