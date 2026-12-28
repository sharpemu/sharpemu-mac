// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// One staged copy for the storage bindings of a stage whose guest ranges overlap. A shader reaches the same bytes
/// through several V#s: one title's BVH builder (0xFB51A489D861EB4A) counts a node's finished children
/// down through a buffer that starts 12 bytes into the one it then stores the node's links with. In
/// place both are one window, one GPU address per byte. A range no window covers is staged (MetalStagedStorage), and
/// each range got a copy of its own, so an access through one never met the stores through the other, and the two
/// writebacks merged their bytes afterwards: the count changed only the low byte of the word in its copy, and that byte
/// went over the low byte of the finished link. Every streamed BVH that crossed a mapping came out with each node's
/// fourth child pointing into the header, and the rays that met one walked past the end of the leaf records until
/// the step cap.
///
/// So the written ranges of a stage that overlap are staged as the one range they span, and each binding is a part of it.
/// A read-only range inside that span is bound inside it as well, and a small one that only overlaps it widens it: it
/// costs no more than the copy the range would get, and the shader may read there what it stored through another
/// buffer. A large one that is not inside stays on its own (it is a guest view, or a cached copy refreshed page by
/// page), as does every binding of a span whose written ranges all have windows.
/// SHARPEMU_METAL_V2_SHARED_STAGING=0 stages each range on its own again.
/// </summary>
internal sealed partial class MetalRenderHost
{
    internal static readonly bool SharedStagingDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_SHARED_STAGING") != "0";

    internal bool SharedStaging { get; set; } = SharedStagingDefault;

    // A read-only range below this widens a span it overlaps: from here on a staged read is refreshed by its written
    // pages (MetalStagedRangeCache.PartialMinBytes), which a copy the stage writes cannot be.
    internal const ulong SharedStagingReadMaxBytes = MetalStagedRangeCache.PartialMinBytes;

    /// <summary>A storage binding's guest range.</summary>
    internal readonly record struct StorageSpanBinding(ulong Address, ulong Size, bool Written)
    {
        public ulong End => Address + Size;
    }

    internal enum StorageSpanState
    {
        // Nothing of the span is bound yet.
        Planned,

        // Its bindings go their own ways: windows cover them, or the span cannot be staged whole.
        Separate,

        // Bound as Range.
        Shared,
    }

    internal struct StorageSpan
    {
        public ulong Start;
        public ulong End;
        public StorageSpanState State;
        public MetalGuestRange Range;

        public readonly bool Holds(ulong address, ulong size) =>
            address >= Start && address < End && size <= End - address;

        public readonly bool Overlaps(ulong address, ulong end) => address < End && Start < end;
    }

    private readonly List<StorageSpanBinding> _spanBindings = new();
    private readonly List<StorageSpan> _spans = new();
    private long _sharedSpans;
    private long _sharedSpanBindings;
    private long _sharedSpanBytes;
    private long _sharedSpansDeclined;

    internal (long Spans, long Bindings, long Declined) SharedStagingCounts =>
        (Interlocked.Read(ref _sharedSpans), Interlocked.Read(ref _sharedSpanBindings), Interlocked.Read(ref _sharedSpansDeclined));

    private string SharedStagingCounters() =>
        $"shared_spans={Interlocked.Read(ref _sharedSpans)} shared_span_binds={Interlocked.Read(ref _sharedSpanBindings)} " +
        $"shared_span_mb={Interlocked.Read(ref _sharedSpanBytes) / (1024 * 1024)} " +
        $"shared_spans_declined={Interlocked.Read(ref _sharedSpansDeclined)}";

    /// <summary>
    /// The spans of a stage's bindings that at least two of them reach into and one of them writes. The ranges are not
    /// empty and do not wrap.
    /// </summary>
    internal static void PlanStorageSpans(List<StorageSpanBinding> bindings, List<StorageSpan> spans)
    {
        spans.Clear();
        foreach (var binding in bindings)
        {
            if (binding.Written)
            {
                Merge(spans, binding.Address, binding.End);
            }
        }

        if (spans.Count == 0)
        {
            return;
        }

        foreach (var binding in bindings)
        {
            if (!binding.Written && binding.Size < SharedStagingReadMaxBytes && OverlapsAny(spans, binding))
            {
                Merge(spans, binding.Address, binding.End);
            }
        }

        for (var index = spans.Count - 1; index >= 0; index--)
        {
            var span = spans[index];
            var held = 0;
            foreach (var binding in bindings)
            {
                held += span.Holds(binding.Address, binding.Size) ? 1 : 0;
            }

            if (held < 2)
            {
                spans.RemoveAt(index);
            }
        }
    }

    private static bool OverlapsAny(List<StorageSpan> spans, in StorageSpanBinding binding)
    {
        foreach (var span in spans)
        {
            if (span.Overlaps(binding.Address, binding.End))
            {
                return true;
            }
        }

        return false;
    }

    // Adds a range, taking in every span it overlaps: the spans stay disjoint, so one look at each is enough.
    private static void Merge(List<StorageSpan> spans, ulong start, ulong end)
    {
        var (low, high) = (start, end);
        for (var index = spans.Count - 1; index >= 0; index--)
        {
            var span = spans[index];
            if (span.Overlaps(start, end))
            {
                low = Math.Min(low, span.Start);
                high = Math.Max(high, span.End);
                spans.RemoveAt(index);
            }
        }

        spans.Add(new StorageSpan { Start = low, End = high });
    }

    /// <summary>Binds the storage buffers of a stage, in order, the ones that overlap as parts of one range.</summary>
    internal void BindStorageBuffers(MetalStageBindings stage, ShaderResourceInfo info, ResourceSnapshot snapshot)
    {
        PlanSharedStaging(stage, info, snapshot);
        _storageBindHash = stage.Program.Hash;
        var computeStage = stage.Program.Stage == ShaderStageKind.Compute;
        var memoAsked = _spans.Count == 0 && !SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled;
        for (var index = 0; index < stage.BufferCount; index++)
        {
            BindStageStorageBuffer(stage, index, info, snapshot, computeStage, memoAsked);
        }

        NoteCapCaptureStage(stage);
    }

    // Before a stage's storage buffers are bound: its spans. A stage that writes no buffer, nearly every draw's, has none.
    private void PlanSharedStaging(MetalStageBindings stage, ShaderResourceInfo info, ResourceSnapshot snapshot)
    {
        _spans.Clear();
        if (!SharedStaging || stage.BufferCount < 2 || !stage.Plan.WritesBuffers)
        {
            return;
        }

        _spanBindings.Clear();
        for (var index = 0; index < stage.BufferCount; index++)
        {
            // The bind itself refuses a descriptor too short or too long to name a range.
            var words = snapshot.Buffers[index];
            if (words.Length < 4 || BufferDescriptorWords.From(words) is not { Address: not 0 } descriptor ||
                descriptor.Footprint() is not { } size || size == 0 || size > ulong.MaxValue - descriptor.Address)
            {
                continue;
            }

            _spanBindings.Add(new StorageSpanBinding(descriptor.Address, size, stage.Plan.WrittenBuffers[index]));
        }

        PlanStorageSpans(_spanBindings, _spans);
        DropUnmappedSpans();
    }

    // A range that runs past its mapping is bound shorter than its descriptor says, and one that starts outside it as null:
    // such bindings keep the path that does so.
    private void DropUnmappedSpans()
    {
        for (var index = _spans.Count - 1; index >= 0; index--)
        {
            if (!_memory.CanRead(_spans[index].Start, _spans[index].End - _spans[index].Start))
            {
                _spans.RemoveAt(index);
            }
        }
    }

    /// <summary>Test seam: the dispatch the staged copies were bound for has been recorded.</summary>
    internal void ArmStagedStoresForTest() => StagedStorage.Arm();

    /// <summary>
    /// The part of its span's shared copy a storage binding reads and writes; false when the binding is in no span or its
    /// span is not shared. The first binding of a span binds all of it, so what an image or the command processor still
    /// owes any of its bindings is in guest memory first, as each binding has it for its own range.
    /// </summary>
    private bool TryBindSharedStaging(ulong address, ulong size, bool computeStage, out MetalGuestRange range)
    {
        range = default;
        for (var index = 0; index < _spans.Count; index++)
        {
            var span = _spans[index];
            if (!span.Holds(address, size))
            {
                continue;
            }

            if (span.State == StorageSpanState.Planned)
            {
                ResolveSpan(ref span, computeStage);
                _spans[index] = span;
            }

            if (span.State != StorageSpanState.Shared)
            {
                return false;
            }

            var offset = address - span.Start;
            range = new MetalGuestRange(span.Range.Buffer, span.Range.Offset + offset, size, span.Range.GpuAddress + offset);
            Interlocked.Increment(ref _sharedSpanBindings);
            return true;
        }

        return false;
    }

    private void ResolveSpan(ref StorageSpan span, bool computeStage)
    {
        span.State = StorageSpanState.Separate;
        if (WritesInPlace(in span))
        {
            return;
        }

        foreach (var binding in _spanBindings)
        {
            if (span.Holds(binding.Address, binding.Size))
            {
                OrderAfterCompletionStores(binding.Address, binding.Size);
                _imageCache.FlushGpuWrites(binding.Address, binding.Size, MetalWritebackCause.StorageDescriptor, binding.Written);
            }
        }

        var size = span.End - span.Start;
        var range = ResolveStorageBuffer(span.Start, size, written: true, computeStage);
        if (!range.IsValid || range.Size < size)
        {
            // Too large to stage: its first bytes in place are not all of the bindings.
            Interlocked.Increment(ref _sharedSpansDeclined);
            return;
        }

        span.State = StorageSpanState.Shared;
        span.Range = range;
        Interlocked.Increment(ref _sharedSpans);
        Interlocked.Add(ref _sharedSpanBytes, (long)size);
    }

    // Whether windows cover what the stage writes in the span, each byte at one GPU address: the whole span, or each written
    // range where only a read-only one runs past the window.
    private bool WritesInPlace(in StorageSpan span)
    {
        if (_guestMemory.TryResolveInPlace(span.Start, span.End - span.Start, out _))
        {
            return true;
        }

        foreach (var binding in _spanBindings)
        {
            if (binding.Written && span.Holds(binding.Address, binding.Size) &&
                !_guestMemory.TryResolveInPlace(binding.Address, binding.Size, out _))
            {
                return false;
            }
        }

        return true;
    }
}
