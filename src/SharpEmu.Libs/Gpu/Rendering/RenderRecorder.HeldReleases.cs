// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Libs.Gpu.Rendering;

// A guest cache flush behind fragment stores the host already orders per pixel leaves the render pass open.
//
// A deferred material or decal pass of an open-world title draws about 70 full-screen programs one after another, each of
// which loads and stores the same few packed images at its own pixel, with a cache flush after every draw. The flush makes
// the stores visible to later work, which a tile-based GPU can only do by ending the pass (ReleaseFragmentWrites), and an
// indirect draw behind a storage-image store ends it too, because the store might have written its arguments. So every one
// of those draws got a pass of its own.
//
// The pass end is needed only for work that could meet the stores unordered. Where every deferred store of the pass is an
// own-pixel image store (RenderRecorder.FragmentImageReads: resolved bytes, known layout, a host that orders such accesses
// with raster order groups), a later own-pixel access through the same layout waits for them by itself. So the flush is
// held instead: it is remembered, and every later draw of the pass is checked against the stored bytes before it is
// recorded. One that could meet them any other way ends the pass first, which is where the guest's flush then takes
// effect. Work that is not a draw (dispatches, copies, the commit) ends the pass anyway.
//
// A flush also orders what the draws before it read against what the draws after it store. So under a held flush a draw
// may store only to images the pass's stores already named, through the same layout: a draw that read those bytes any
// other way since the first store has already refused the hold, and any other store ends the pass first. What a draw
// before the first store read is not known, so the first storing draw has to be the first draw of its pass: in a pass
// that drew before, the first flush ends it, and the chain goes on in the next pass.
//
// Refused (HoldRefusal, counted): a store that is not own-pixel or has unknown bytes, buffer and vertex-stage stores,
// the GDS; a draw that reads memory no binding names (device addresses, the bindless heap, bindless image tables); an
// image, buffer, vertex, index or argument range, or an attachment, over the stored bytes; mesh and tessellated draws,
// whose launches run in other encoders. SHARPEMU_HOLD_OWN_PIXEL_RELEASES=0 (live) ends the pass at every flush as before.
internal sealed partial class RenderRecorder
{
    internal enum HoldRefusal
    {
        None,
        Off,
        EarlierDraws,
        NotOwnPixel,
        OtherImage,
        ImageRead,
        DeviceAddress,
        Heap,
        Buffer,
        BufferStore,
        VertexStore,
        VertexData,
        Attachment,
        Launch,
        Count,
    }

    private static readonly ThreadCounter _releasesHeld = new();

    // Passes ended because a deferred store might have written an indirect draw's arguments (FragmentWritesMayCover).
    private static readonly ThreadCounter _argumentReleases = new();
    private static readonly ThreadCounter[] _releasesRefused = NewRefusalCounters();
    private static readonly ThreadCounter[] _heldReleaseEnds = NewRefusalCounters();

    // Why a flush would have to end the pass now (None: it can be held), and whether one was held since the first
    // deferred store. Both belong to the pass _fragmentWritesPass names while _fragmentWritesPending is set.
    private HoldRefusal _holdRefusal = HoldRefusal.Off;
    private bool _releaseHeld;

    // The pass that was open, and had drawn, when the draw being recorded began; -1 when there was none.
    private long _drawnPassBefore = -1;

    private static ThreadCounter[] NewRefusalCounters()
    {
        var counters = new ThreadCounter[(int)HoldRefusal.Count];
        for (var index = 0; index < counters.Length; index++)
        {
            counters[index] = new ThreadCounter();
        }

        return counters;
    }

    /// <summary>
    /// Since the last call: guest flushes held in an open pass, the flushes that ended one because its stores could not
    /// be held (by reason), and the passes a held flush ended before a draw that could meet the stores (by reason).
    /// </summary>
    internal static (long Held, long[] Refused, long[] Ended) TakeHeldReleases() =>
        (_releasesHeld.Take(), Array.ConvertAll(_releasesRefused, static counter => counter.Take()),
            Array.ConvertAll(_heldReleaseEnds, static counter => counter.Take()));

    private static string TakeHeldReleaseReport()
    {
        var (held, refused, ended) = TakeHeldReleases();
        return FormattableString.Invariant($" argument_releases={_argumentReleases.Take()} releases_held={held} releases_refused=[{Describe(refused)}] held_ends=[{Describe(ended)}]");

        static string Describe(long[] counts) => string.Join(",", counts
            .Select(static (count, reason) => (count, reason))
            .Where(static entry => entry.count != 0)
            .Select(static entry => FormattableString.Invariant($"{(HoldRefusal)entry.reason}:{entry.count}")));
    }

    private bool StoresPendInOpenPass => _fragmentWritesPending && _host.RenderPassSerial == _fragmentWritesPass;

    /// <summary>
    /// A guest flush that leaves the open pass as it is: the pass holds deferred stores, and every later draw is checked
    /// against them. False when there is nothing to hold or it cannot be held; the caller then orders the stores itself.
    /// </summary>
    internal bool TryHoldRelease()
    {
        if (!StoresPendInOpenPass || _holdRefusal != HoldRefusal.None ||
            (_vertexStoresUnordered && _host.RenderPassSerial == _vertexStoresPass))
        {
            return false;
        }

        _releaseHeld = true;
        _releasesHeld.Increment();
        return true;
    }

    // Before a draw is recorded: whether it may share the pass with the deferred stores. Under a held flush one that may
    // not ends the pass here; without one, it only keeps a later flush from being held.
    private void CheckDrawAgainstHeldStores(ResolvedDraw record, ref DrawState state)
    {
        _drawnPassBefore = _host.RenderPassHasDraws ? _host.RenderPassSerial : -1;
        if (!StoresPendInOpenPass || _holdRefusal != HoldRefusal.None)
        {
            return;
        }

        var refusal = MeetsStoresUnordered(record, ref state);
        if (refusal == HoldRefusal.None)
        {
            return;
        }

        if (!_releaseHeld)
        {
            _holdRefusal = refusal;
            return;
        }

        _heldReleaseEnds[(int)refusal].Increment();
        ReleaseFragmentWrites();
    }

    // After NoteFragmentWrites of a draw whose stores are the first the pass defers: whether a flush behind it can be held.
    // The draws after it answer before they are recorded (CheckDrawAgainstHeldStores).
    private void NoteFirstStoresForHold(ResolvedDraw record, ref DrawState state)
    {
        _releaseHeld = false;
        _holdRefusal = LiveSwitches.HoldOwnPixelReleases.Value == 0 || !ReleaseForImageReads
            ? HoldRefusal.Off
            : _drawnPassBefore == _host.RenderPassSerial
                ? HoldRefusal.EarlierDraws
                : MeetsStoresUnordered(record, ref state);
    }

    // Whether the draw could meet the deferred image stores of the pass other than through own-pixel accesses of their
    // layout, or stores anything else.
    private HoldRefusal MeetsStoresUnordered(ResolvedDraw record, ref DrawState state)
    {
        if (_fragmentImageStoresUnresolved || _fragmentImageAtomicsUnresolved || _fragmentWriteRanges.Count != 0 ||
            _fragmentImageWriteRanges.Count == 0)
        {
            return HoldRefusal.NotOwnPixel;
        }

        foreach (var range in _fragmentImageWriteRanges)
        {
            if (range.OwnPixel is null)
            {
                return HoldRefusal.NotOwnPixel;
            }
        }

        if (state.Programs.MeshInput is not null || record.Kind == ResolvedDrawKind.Tessellation)
        {
            return HoldRefusal.Launch;
        }

        var vertexInput = state.Programs.VertexInput;
        ref readonly var vertexStage = ref vertexInput.StageRef;
        if (vertexStage.Program is not { } vertexProgram)
        {
            return HoldRefusal.Launch;
        }

        if (RenderExecutor.WriteOutsideTargets(vertexStage, mipStatisticsAllowed: true) is not null)
        {
            return HoldRefusal.VertexStore;
        }

        var refusal = ReadsStoresOutsideImages(in vertexStage, vertexProgram);
        if (refusal != HoldRefusal.None)
        {
            return refusal;
        }

        if (ReadsFragmentWrites(in vertexStage, count: false))
        {
            return HoldRefusal.ImageRead;
        }

        if (state.PixelActive && state.Programs.PixelInput.StageRef is { Program: { } pixelProgram } pixelStage)
        {
            refusal = StoresOutsideHeldImages(in pixelStage, pixelProgram);
            if (refusal == HoldRefusal.None)
            {
                refusal = ReadsStoresOutsideImages(in pixelStage, pixelProgram);
            }

            if (refusal != HoldRefusal.None)
            {
                return refusal;
            }

            if (ReadsFragmentWrites(in pixelStage, count: false))
            {
                return HoldRefusal.ImageRead;
            }
        }

        if (FetchesHeldBytes(record, vertexInput))
        {
            return HoldRefusal.VertexData;
        }

        return AttachesHeldBytes(ref state) ? HoldRefusal.Attachment : HoldRefusal.None;
    }

    private bool OverHeldBytes(ulong address, ulong size)
    {
        // A range past the end of the address space is not a range: it overlaps.
        if (size > ulong.MaxValue - address)
        {
            return true;
        }

        foreach (var range in _fragmentImageWriteRanges)
        {
            if (range.Start < address + size && address < range.End)
            {
                return true;
            }
        }

        return false;
    }

    // The memory a stage reads other than through its image bindings.
    private HoldRefusal ReadsStoresOutsideImages(in ShaderStageResources stage, ShaderProgramInfo program)
    {
        if (program.UsesDeviceAddresses || program.WritesDeviceAddresses)
        {
            return HoldRefusal.DeviceAddress;
        }

        // The descriptor of an image read through a table or the heap names no bytes (it reads as a null one).
        if (program.HeapImageArrays is not null || program.Bindings is { UsesBindlessHeap: true } or { BindlessImageTableCount: not 0 })
        {
            return HoldRefusal.Heap;
        }

        var descriptors = stage.Resources.Buffers;
        for (var index = 0; index < program.Buffers.Length; index++)
        {
            if (index >= descriptors.Length)
            {
                return HoldRefusal.Buffer;
            }

            if (descriptors[index].Length < 4)
            {
                continue;
            }

            var descriptor = BufferDescriptorWords.From(descriptors[index]);
            if (descriptor.Address == 0)
            {
                continue;
            }

            if (descriptor.Footprint() is not { } footprint || OverHeldBytes(descriptor.Address, footprint))
            {
                return HoldRefusal.Buffer;
            }
        }

        return HoldRefusal.None;
    }

    // What a pixel stage stores beside own-pixel stores to the bytes the pass's stores already named, through their layout.
    private HoldRefusal StoresOutsideHeldImages(in ShaderStageResources stage, ShaderProgramInfo program)
    {
        foreach (var buffer in program.Buffers)
        {
            if (buffer.Written || buffer.Atomic)
            {
                return HoldRefusal.BufferStore;
            }
        }

        if (RenderExecutor.UsesGlobalDataShare(program))
        {
            return HoldRefusal.BufferStore;
        }

        var descriptors = stage.Resources.Images;
        var shapes = program.Resources?.Info.Images;
        for (var index = 0; index < program.Images.Length; index++)
        {
            if (!program.Images[index].Written)
            {
                continue;
            }

            var shape = shapes is not null && index < shapes.Count ? shapes[index] : null;
            var bytes = ResolveImageBytes(program, shape, descriptors, index, out var start, out var end);
            if (bytes == ImageBytes.NoTexture)
            {
                continue;
            }

            if (bytes == ImageBytes.Unknown || shape is { Atomic: true } || OwnPixelLayout(program, descriptors, index) is not { } layout)
            {
                return HoldRefusal.NotOwnPixel;
            }

            var held = false;
            foreach (var range in _fragmentImageWriteRanges)
            {
                held |= range.OwnPixel == layout && range.Start <= start && end <= range.End;
            }

            if (!held)
            {
                return HoldRefusal.OtherImage;
            }
        }

        return HoldRefusal.None;
    }

    // The vertices, indices and argument records of the draw.
    private bool FetchesHeldBytes(ResolvedDraw record, VertexInputInfo vertexInput)
    {
        foreach (var buffer in vertexInput.Buffers)
        {
            if (buffer.Address != 0 && OverHeldBytes(buffer.Address, buffer.Size))
            {
                return true;
            }
        }

        if (record.Index is { Enabled: true, HostData: null } index && index.Address != 0 && OverHeldBytes(index.Address, index.Size))
        {
            return true;
        }

        var arguments = record.Emission.IndirectArgumentsAddress;
        if (arguments == 0)
        {
            return false;
        }

        ulong size = record.Emission.Indexed ? RenderExecutor.IndexedIndirectArgumentsSize : RenderExecutor.AutoIndirectArgumentsSize;
        var last = 0ul;
        foreach (var offset in record.IndirectOffsets ?? [])
        {
            last = Math.Max(last, offset);
        }

        return OverHeldBytes(arguments, last + size);
    }

    // An attachment's pixels are in the tile, not in the image the stores went to.
    private bool AttachesHeldBytes(ref DrawState state)
    {
        foreach (ref readonly var color in DrawState.BoundColors(ref state))
        {
            if (OverHeldBytes(color.Resolution.BaseAddress, color.Resolution.BackingSize))
            {
                return true;
            }
        }

        if (!state.Depth.HasTarget)
        {
            return false;
        }

        var depth = state.Depth.Target.Target;
        return (depth.DepthAddress != 0 && OverHeldBytes(depth.DepthAddress, depth.DepthSize)) ||
            (depth.HasStencil && depth.StencilAddress != 0 && OverHeldBytes(depth.StencilAddress, depth.StencilSize)) ||
            (depth.HasHtile && OverHeldBytes(depth.HtileAddress, depth.HtileSize));
    }
}
