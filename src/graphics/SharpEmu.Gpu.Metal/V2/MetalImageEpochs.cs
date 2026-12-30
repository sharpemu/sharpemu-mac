// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Counts of the image-cache mutations that a memo keyed on the cache's state has to see:
/// a memo stores the counts it was built at and is stale once one has moved. Nothing reads
/// them yet; the packet block (ownership), the draw-target memo (set and shape) and the
/// stage-binding memo (binding) will.
///
/// Every count is bumped with Interlocked after the mutation it counts, so a reader that
/// reads the count (Volatile) before it reads the state built from it never pairs an old
/// count with state newer than it, and a mutation racing the read moves the count after.
/// Only real changes count: a call that leaves the state as it was bumps nothing, so a
/// steady-state draw that touches the same images the same way leaves every count still.
///
/// <list type="bullet">
/// <item><b>Shape</b>: an image's texture, its views or its DCC metadata changed. The
/// texture is replaced with its views (<see cref="MetalCachedImage.PromoteToOwned"/> from
/// PromoteLinearView, <see cref="MetalCachedImage.ReplaceLevels"/> from
/// ReshapeLevelsLocked and FitResidentLevelsLocked,
/// <see cref="MetalCachedImage.ReplaceWithCopy"/> from a usage promotion or a sparse grow,
/// <see cref="MetalCachedImage.ReplaceTexture"/>), or a lookup changed the image's
/// Description.Metadata (AdoptDccMetadataLocked, AcquireColorTargetView,
/// AcquireDepthTargetView).</item>
/// <item><b>GpuModified</b>: an image went from clean to GPU-modified
/// (<see cref="MetalCachedImage.MarkGpuModified"/>, whoever calls it): from then on its
/// bytes in guest memory are owed by the texture. With
/// <see cref="MetalImageCache.ImageSetVersion"/> it is the image ownership of guest
/// memory.</item>
/// <item><b>Dcc</b>: the DCC clear bookkeeping changed. A claim was taken or removed
/// (TryClaimMaterializedDccLocked; ReArmMaterializedDccLocked and
/// ForgetImageBookkeepingLocked), a deferral was taken or removed, or a recorded fill was
/// recorded, given its own store or forgotten. A deferral that settles because recorded
/// work completed changes none of these: a lookup applies it then.</item>
/// <item><b>Binding</b>: anything that can change which texture or view a binding of a
/// cached image resolves to, or what acquiring it would do first. Every Shape,
/// GpuModified and Dcc bump, and: an image inserted (InsertImage) or released, dropped or
/// evicted (ReleaseImage); an image going CPU-dirty or its dirty range widening
/// (<see cref="MetalCachedImage.MarkCpuDirty(MetalImageDirtyCause, ulong, ulong)"/>); an
/// image going clean from CPU-dirty (<see cref="MetalCachedImage.RefreshComplete()"/>) or
/// from GPU-modified (<see cref="MetalCachedImage.ClearGpuModified"/>: a writeback, an
/// unmap, a CPU store over it); the range an alias publication put in guest memory
/// changing (<see cref="MetalCachedImage.MarkPublished"/>); and a drain of deferred
/// refreshes that had any (DrainDeferredRefreshesLocked).</item>
/// </list>
/// </summary>
internal sealed class MetalImageEpochs
{
    private long _shape;
    private long _gpuModified;
    private long _dcc;
    private long _binding;

    public long Shape => Volatile.Read(ref _shape);

    public long GpuModified => Volatile.Read(ref _gpuModified);

    public long Dcc => Volatile.Read(ref _dcc);

    public long Binding => Volatile.Read(ref _binding);

    // What the calling thread itself did to an image cache's binding epoch and image set, for a check that has to tell its own
    // work from another thread's (IRenderHost.DrawScopeMoves). Read as differences, so one count serves every cache.
    [ThreadStatic]
    private static long t_ownMoves;
    [ThreadStatic]
    private static long t_ownChanges;

    /// <summary>
    /// The calling thread's moves of <see cref="Binding"/> and the image set, and its changes: the moves that were more than
    /// a lookup settling DCC keys (<see cref="NoteDccSettled"/>), and the clears it applied to images.
    /// </summary>
    public static (long Moves, long Changes) Own => (t_ownMoves, t_ownChanges);

    /// <summary>One move of the binding epoch or the image set (MetalImageCache.NoteImageSetChanged), and a change.</summary>
    public static void NoteOwnMove()
    {
        t_ownMoves++;
        t_ownChanges++;
    }

    /// <summary>The calling thread cleared an image's pixels, which moves no epoch when the GPU had written it before.</summary>
    public static void NoteOwnClear() => t_ownChanges++;

    /// <summary>
    /// The change just noted was a claim taken for a clear that is not made, the surface having been written since it was due:
    /// settling too (<see cref="NoteDccSettled"/>), since the surface stays written and a later lookup decides the same.
    /// </summary>
    public static void NoteOwnChangeSettled() => t_ownChanges--;

    public void NoteShapeChanged()
    {
        NoteOwnMove();
        Interlocked.Increment(ref _shape);
        Interlocked.Increment(ref _binding);
    }

    public void NoteGpuModified()
    {
        NoteOwnMove();
        Interlocked.Increment(ref _gpuModified);
        Interlocked.Increment(ref _binding);
    }

    public void NoteDccChanged()
    {
        NoteOwnMove();
        Interlocked.Increment(ref _dcc);
        Interlocked.Increment(ref _binding);
    }

    /// <summary>
    /// <see cref="NoteDccChanged"/> for a lookup that dropped what it no longer needs to know of keys whose GPU work has
    /// completed: a deferral, or the record of a fill. No event tells of the completion, so the first lookup behind it does
    /// this, whichever draw it belongs to; no image, view, content or claim changed, and a lookup that does not come leaves
    /// the same to the next one.
    /// </summary>
    public void NoteDccSettled()
    {
        t_ownMoves++;
        Interlocked.Increment(ref _dcc);
        Interlocked.Increment(ref _binding);
    }

    public void NoteBindingChanged()
    {
        NoteOwnMove();
        Interlocked.Increment(ref _binding);
    }

    // The images whose BindingVersion or ContentVersion moved, in order: slot n of the ring names the image of change n. A
    // reader that holds a set of bindings current asks for the images changed since it last looked and checks only those
    // (MetalRenderHost.BindlessHeap: a texture heap of thousands of records, looked at thousands of times a frame). A
    // change is numbered first and its slot written after, so a slot whose number is not the one asked for was not
    // written yet, or was written over: the reader then checks everything.
    internal const int ChangeRingSize = 1 << 14;
    private readonly MetalCachedImage?[] _changedImages = new MetalCachedImage?[ChangeRingSize];
    private readonly long[] _changeNumbers = new long[ChangeRingSize];
    private long _changes;

    /// <summary>How many image changes were noted so far.</summary>
    public long Changes => Volatile.Read(ref _changes);

    /// <summary>The image's BindingVersion or ContentVersion just moved. Any thread.</summary>
    public void NoteImageChanged(MetalCachedImage image)
    {
        var number = Interlocked.Increment(ref _changes);
        var slot = (int)(number & (ChangeRingSize - 1));
        // Nobody may take the slot for the change that was in it while the image is replaced.
        Volatile.Write(ref _changeNumbers[slot], 0);
        Volatile.Write(ref _changedImages[slot], image);
        Volatile.Write(ref _changeNumbers[slot], number);
    }

    /// <summary>
    /// Adds the images of the changes after <paramref name="after"/> up to <paramref name="last"/> to
    /// <paramref name="images"/>; false when one of them is not in the ring any more, or not yet.
    /// </summary>
    public bool TryGetChangedImages(long after, long last, HashSet<MetalCachedImage> images)
    {
        if (last - after > ChangeRingSize / 2)
        {
            return false;
        }

        for (var number = after + 1; number <= last; number++)
        {
            var slot = (int)(number & (ChangeRingSize - 1));
            if (Volatile.Read(ref _changeNumbers[slot]) != number)
            {
                return false;
            }

            var image = Volatile.Read(ref _changedImages[slot]);
            if (image is null || Volatile.Read(ref _changeNumbers[slot]) != number)
            {
                return false;
            }

            images.Add(image);
        }

        return true;
    }

    /// <summary>Whether two metadata descriptions are the same field for field.</summary>
    public static bool SameMetadata(in MetadataDescription left, in MetadataDescription right) =>
        left.Range == right.Range &&
        left.Kind == right.Kind &&
        left.Control == right.Control &&
        left.DccClearWord == right.DccClearWord &&
        left.DccClearWord1 == right.DccClearWord1 &&
        left.Compression == right.Compression &&
        left.StencilCompressed == right.StencilCompressed &&
        left.DccClearRegisterValid == right.DccClearRegisterValid &&
        left.DccAlphaMsb == right.DccAlphaMsb &&
        left.NativeColorClear == right.NativeColorClear &&
        left.ColorAlphaOnLeastSignificantBits == right.ColorAlphaOnLeastSignificantBits &&
        left.ColorMetadataBaseLayer == right.ColorMetadataBaseLayer &&
        left.PackedColorClearSupported == right.PackedColorClearSupported &&
        left.PackedColorClear.Uint32_0 == right.PackedColorClear.Uint32_0 &&
        left.PackedColorClear.Uint32_1 == right.PackedColorClear.Uint32_1 &&
        left.PackedColorClear.Uint32_2 == right.PackedColorClear.Uint32_2 &&
        left.PackedColorClear.Uint32_3 == right.PackedColorClear.Uint32_3;
}
