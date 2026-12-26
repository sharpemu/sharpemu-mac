// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// The guest bytes under every texture a shader can reach through the bindless heap (IHeapTextures), for the check that orders
// a dispatch after the ones before it. Kept where an entry takes, loses or shows a texture, so an answer costs no walk over
// the entries.
internal sealed partial class MetalRenderHost
{
    private readonly HeapTextureSpans _heapTextureSpans = new();

    IHeapTextures? IRenderHost.HeapTextures => _heapTextureSpans;

    // What the entry's record names, once the request builders make an image of it: also a record that gets no texture now.
    // It may get one at a later pass, whose handle reaches the element table under dispatches recorded before it.
    private void NoteHeapSpan(HeapEntry entry, in ImageRequest request)
    {
        // The call records' elements (no region) are read by programs with callees only, which are always ordered.
        if (entry.Region is not null)
        {
            entry.RecordBytes = request.Description.Data;
            _heapTextureSpans.Set(ref entry.RecordSpan, entry.Slot, entry.RecordBytes, inPlace: false);
        }
    }

    // The entry's texture is one of this image: all of its bytes, whichever levels the view shows. The record's own bytes stay
    // noted where they are not among them (the stencil plane of a depth image).
    private void NoteHeapSpan(HeapEntry entry, MetalCachedImage image)
    {
        if (entry.Region is null)
        {
            return;
        }

        entry.SpanBytes = image.Description.Data;
        entry.SpanInPlace = image.IsWindowLinearView;
        _heapTextureSpans.Set(ref entry.Span, entry.Slot, entry.SpanBytes, entry.SpanInPlace);
        if (entry.RecordBytes.Address >= entry.SpanBytes.Address && entry.RecordBytes.End <= entry.SpanBytes.End)
        {
            _heapTextureSpans.Remove(ref entry.RecordSpan, covered: true);
        }
    }

    private void DropHeapSpan(HeapEntry entry)
    {
        _heapTextureSpans.Remove(ref entry.Span);
        _heapTextureSpans.Remove(ref entry.RecordSpan);
        entry.SpanBytes = default;
        entry.SpanInPlace = false;
    }

    // The element shows the entry's own texture, or none, from now on.
    private void NoteHeapSpanShown(HeapEntry entry, bool shown)
    {
        _heapTextureSpans.Remove(ref entry.ShownSpan);
        (entry.ShownSpanBytes, entry.ShownSpanInPlace) = shown ? (entry.SpanBytes, entry.SpanInPlace) : default;
    }

    // The element goes on showing the texture it showed before the entry took another one (PublishHeapImage).
    private void HoldShownHeapSpan(HeapEntry entry) =>
        _heapTextureSpans.Set(ref entry.ShownSpan, entry.Slot, entry.ShownSpanBytes, entry.ShownSpanInPlace);

    // Another entry took the element over while it still shows that texture.
    private static void KeepShownHeapSpan(HeapEntry from, HeapEntry to)
    {
        if (!ReferenceEquals(from, to))
        {
            (to.ShownSpan, from.ShownSpan) = (from.ShownSpan, to.ShownSpan);
            (to.ShownSpanBytes, to.ShownSpanInPlace) = (from.ShownSpanBytes, from.ShownSpanInPlace);
        }
    }

    private void DropShownHeapSpan(HeapEntry entry) => _heapTextureSpans.Remove(ref entry.ShownSpan);
}
