// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

internal sealed partial class MetalRenderHost
{
    private MetalStagedStorage? _stagedStorageCopies;

    private MetalStagedRangeCache? _stagedRanges;

    private MetalStagedStorage StagedStorage => _stagedStorageCopies ??= new MetalStagedStorage(_guestMemory, _stagedRanges);

    /// <summary>
    /// Tests: a staged copy of these bytes, written by a recorded dispatch, to be written back at the encoder end; not
    /// armed (<paramref name="armed"/> false), a copy whose dispatch is still being bound, which TryShare answers with.
    /// </summary>
    internal MetalGuestRange StageRecordedStoresForTest(ulong address, ulong size, bool armed = true)
    {
        var staging = _guestMemory.Stage(address, size);
        StagedStorage.Add(address, size, staging, _guestMemory.Stage(address, size), written: true);
        if (armed)
        {
            StagedStorage.Arm();
        }

        return staging;
    }

    private bool _encodingStagedStores;

    /// <summary>
    /// The buffer a storage binding reads and writes: its window when one covers the
    /// range, otherwise a staged copy that sees the GPU's earlier writes and whose stores
    /// reach guest memory (<see cref="MetalStagedStorage"/>).
    /// </summary>
    internal MetalGuestRange ResolveStorageBuffer(ulong address, ulong size, bool written, bool computeStage = false) =>
        ResolveStorageBuffer(address, size, written, computeStage, out _, out _);

    // inPlaceAlias: the backing alias MetalGuestMemory.TryResolveInPlace placed the range by when the range is its
    // window, else 0; inPlaceWindow: that window, else null (MetalReadBindingMemo, MetalReadBindingMemoV2).
    private MetalGuestRange ResolveStorageBuffer(
        ulong address, ulong size, bool written, bool computeStage, out ulong inPlaceAlias,
        out MetalWindowPartition.Window? inPlaceWindow)
    {
        inPlaceAlias = 0;
        inPlaceWindow = null;
        using var phaseScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.StorageDeferredLabels);
        // A read of held label copies gets a view the dispatch fills with them, the copies left held
        // (MetalRenderHost.LabelStagedReads.cs); not in place, so no read-binding memo keeps it.
        var untouched = false;
        if (!written && TryStageLabelRead(address, size, computeStage, out var labelView, out untouched))
        {
            return labelView;
        }

        if (!untouched)
        {
            OrderAfterDeferredCopies(address, size, written ? LabelLandCause.BindWritten : LabelLandCause.BindRead);
        }
        phaseScope.SwitchPhase(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.StorageSharedLookup);
        var staged = StagedStorage;
        if (staged.TryShare(address, size, written, out var shared))
        {
            return shared;
        }

        phaseScope.SwitchPhase(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.StorageStoreOrder);
        OrderAfterStagedStores(address, size);
        phaseScope.SwitchPhase(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.StorageBufferResolve);
        if (_guestMemory.TryResolveInPlace(address, size, out var window, out var alias, out var placedIn))
        {
            inPlaceAlias = alias;
            inPlaceWindow = placedIn;
            return window;
        }

        if (!written && TryBindGuestView(address, size, out var view))
        {
            return view;
        }

        if (written && TryBindWrittenGuestView(address, size, computeStage, out var writtenView))
        {
            return writtenView;
        }

        if (MetalStagedRangeCache.Eligible(size) && _stagedRanges is not null)
        {
            var cached = BindStagedRange(address, size, written);
            if (cached.IsValid)
            {
                return cached;
            }
        }

        // The GPU copy is a transfer, which ends an open render pass; the CPU staging only ever
        // did when the GPU still had to write the bytes, so with a pass open it still does.
        if (written && size >= WholeGatherMinBytes && (_renderEncoder.IsNull || PendingSerialHinted(address, size) != 0) &&
            StageWrittenOnGpu(address, size) is { IsValid: true } gpuStaged)
        {
            return gpuStaged;
        }

        var pending = PendingBeforeStaging(address, size);
        var staging = _guestMemory.Stage(address, size);
        if (!staging.IsValid || _guestMemory.IsInPlace(staging))
        {
            // A range too large to stage binds its window prefix in place: that is guest
            // memory, ordered like any window binding, with no copy to gather into or
            // write back from.
            return staging;
        }

        // The CPU staged what guest memory held as it read. Bytes the GPU had yet to write
        // there are copied in by the GPU, behind that work.
        var gathered = GathersAfterStaging(pending, address, size);
        if (!written && !gathered)
        {
            return staging;
        }

        MetalGuestRange pristine;
        if (gathered)
        {
            pristine = _guestMemory.Allocate(staging.Size, 256, out _);
            OrderAfterDeferredCopies(address, staging.Size, LabelLandCause.Gather);
            var context = ((IMetalImageCacheOwner)this).BeginTransfer(MetalTransferCause.GuestCopy);
            staged.EncodeGather(context.CommandBuffer, address, staging, pristine, context);
            if (context.WantsEncodedLabels)
            {
                context.ProfileEncoded($"stage storage bytes=0x{staging.Size:X}");
            }
        }
        else if (SnapshotsOnGpu(!_renderEncoder.IsNull, !_computeEncoder.IsNull, staging.Size))
        {
            pristine = _guestMemory.Allocate(staging.Size, 256, out _);
            SnapshotOnGpu(staging, pristine, null);
        }
        else
        {
            pristine = _guestMemory.Duplicate(staging);
            Interlocked.Add(ref _cpuPristineBytes, (long)staging.Size);
        }

        if (!pristine.IsValid)
        {
            throw GpuFatal.Fatal(
                $"A staged storage buffer has no pristine copy: address=0x{address:X16} size=0x{staging.Size:X}.");
        }

        staged.Add(address, size, staging, pristine, written);
        return staging;
    }

    /// <summary>When the host asks whether the GPU still writes a range the CPU stages (<see cref="PendingBeforeStaging"/>).</summary>
    internal enum StagePendingMode
    {
        // Only after the CPU has copied it.
        After,

        // The same, but the copies that go wrong are counted and named.
        Count,

        // Before the CPU copies it as well.
        First,
    }

    // SHARPEMU_METAL_V2_STAGE_PENDING_FIRST=0 asks only afterwards, as before; =count does too, and reports the copies that
    // were overtaken.
    internal StagePendingMode StagePending { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_STAGE_PENDING_FIRST") switch
        {
            "0" => StagePendingMode.After,
            "count" => StagePendingMode.Count,
            _ => StagePendingMode.First,
        };

    private const int StageOvertakenLines = 64;

    private long _stagesOvertaken;

    // The program whose storage buffers are being bound, for the line below; 0 for a buffer no program names.
    private ulong _storageBindHash;

    /// <summary>Ranges whose last pending GPU write completed while the CPU was staging them.</summary>
    internal long StagesOvertaken => Interlocked.Read(ref _stagesOvertaken);

    /// <summary>
    /// Whether recorded or in-flight GPU work still writes a range the CPU is about to stage. It has to be asked before the
    /// CPU reads the bytes: work that completes while it reads is no longer pending afterwards, and the copy, which holds
    /// what was there before that work or half of each, was then taken for what guest memory holds. A BVH built in memory
    /// just streamed in, whose pages lie scattered over the backing, is where it shows: its keys take eleven bitonic passes
    /// in place, and when a commit between two of them completes while the next one's keys are staged, that pass sorts keys
    /// from before the last one. More often than not the tree over them then has cycles, the walks up it run until the step
    /// cap, and what follows its links stores wherever they point.
    /// </summary>
    private bool PendingBeforeStaging(ulong address, ulong size) =>
        StagePending != StagePendingMode.After && _gpuWrites.MayCover(address, size) && PendingSerialHinted(address, size) != 0;

    // Whether the GPU copies the range in behind the work that writes it. pending: PendingBeforeStaging's answer.
    private bool GathersAfterStaging(bool pending, ulong address, ulong size) =>
        PendingSerialHinted(address, size) != 0 || (pending && NoteStageOvertaken(address, size, _storageBindHash));

    // A range's last pending GPU write completed while the CPU was staging it for a program's storage buffer (hash), or for a
    // vertex stream, an index buffer or an image (0); whether the GPU copies it in again.
    private bool NoteStageOvertaken(ulong address, ulong size, ulong hash)
    {
        var gathers = StagePending == StagePendingMode.First;
        if (Interlocked.Increment(ref _stagesOvertaken) <= StageOvertakenLines)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][STAGE-OVERTAKEN] A GPU write completed while the CPU staged its range: address=0x{address:X16} " +
                $"size=0x{size:X} gathered={gathers} binding_hash=0x{hash:X16} serial={_submissionSerial} " +
                $"completed={CompletedSerialHint} n={StagesOvertaken}.");
        }

        return gathers;
    }

    bool IMetalImageCacheOwner.AsksBeforeStaging => StagePending != StagePendingMode.After;

    bool IMetalImageCacheOwner.StageOvertaken(ulong address, ulong size) => NoteStageOvertaken(address, size, 0);

    // An image upload's staged source over bytes recorded or in-flight GPU work still writes
    // (MetalImageCache.ResolveUploadSource): the GPU copies them in from the windows, behind that work.
    void IMetalImageCacheOwner.GatherStagedRange(ulong address, in MetalGuestRange staging)
    {
        OrderAfterDeferredCopies(address, staging.Size, LabelLandCause.Gather);
        var context = ((IMetalImageCacheOwner)this).BeginTransfer(MetalTransferCause.GuestCopy);
        StagedStorage.EncodeGather(context.CommandBuffer, address, staging, default, context);
        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded($"gather upload source bytes=0x{staging.Size:X}");
        }
    }

    // A written range at least this large is staged by the GPU alone (StageWrittenOnGpu).
    internal const ulong WholeGatherMinBytes = 4UL * 1024 * 1024;

    private long _wholeGathers;
    private long _wholeGatherBytes;

    /// <summary>
    /// A written range no window covers, staged by the GPU alone: the copy and its pristine
    /// twin are both filled from the windows over the range's runs, behind the work that
    /// writes there. The CPU stages nothing. Before, it copied the whole range into the ring
    /// first, and then either copied it again for the pristine twin or had the GPU gather
    /// over every byte of it: Black Myth: Wukong binds a 128 MiB written range two runs of
    /// the backing make about sixteen times a second, a 2 GB/s memcpy on the worker. Invalid
    /// when the range is too large to stage whole; a range with a run no window covers is
    /// staged by the CPU and gathered as before.
    /// </summary>
    private MetalGuestRange StageWrittenOnGpu(ulong address, ulong size)
    {
        var staging = _guestMemory.ReserveWholeStaging(address, size);
        if (!staging.IsValid)
        {
            return default;
        }

        var pristine = _guestMemory.Allocate(staging.Size, 256, out _);
        OrderAfterDeferredCopies(address, staging.Size, LabelLandCause.Gather);
        var context = ((IMetalImageCacheOwner)this).BeginTransfer(MetalTransferCause.GuestCopy);
        if (StagedStorage.TryEncodeWholeGather(context.CommandBuffer, address, staging, pristine, context))
        {
            Interlocked.Increment(ref _wholeGathers);
            Interlocked.Add(ref _wholeGatherBytes, (long)staging.Size);
        }
        else
        {
            _guestMemory.FillStaging(address, staging);
            StagedStorage.EncodeGather(context.CommandBuffer, address, staging, pristine, context);
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded($"stage storage on the gpu bytes=0x{staging.Size:X}");
        }

        StagedStorage.Add(address, size, staging, pristine, written: true);
        return staging;
    }

    // SHARPEMU_METAL_V2_GPU_PRISTINE=0 copies the pristine twin of a written staged copy on the CPU again.
    internal static readonly bool GpuPristine =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_GPU_PRISTINE") != "0";

    // Below this a blit encoder costs the worker about what the memcpy does.
    internal const ulong GpuPristineMinBytes = 64 * 1024;

    private long _cpuPristineBytes;
    private long _gpuPristines;
    private long _gpuPristineBytes;

    internal long GpuPristines => Interlocked.Read(ref _gpuPristines);

    /// <summary>
    /// True when the pristine twin of a written copy the CPU staged is better copied from it by the GPU: a
    /// blit ahead of the shader that stores into the copy, instead of a second memcpy of the whole range on the
    /// worker, which costs as much as staging it did. Never with a pass open, which the blit would end; with a
    /// compute encoder open only from the size at which the GPU stages a written range whole anyway
    /// (<see cref="WholeGatherMinBytes"/>), since the blit ends that encoder too.
    /// </summary>
    internal static bool SnapshotsOnGpu(bool renderOpen, bool computeOpen, ulong size) =>
        GpuPristine && !renderOpen && size >= GpuPristineMinBytes && (!computeOpen || size >= WholeGatherMinBytes);

    private void SnapshotOnGpu(in MetalGuestRange staging, in MetalGuestRange pristine, MetalStagedRangeCache.Entry? entry)
    {
        var context = ((IMetalImageCacheOwner)this).BeginTransfer(MetalTransferCause.GuestCopy);
        if (entry is not null)
        {
            // The blit reads and writes the entry's buffers in this submission.
            _stagedRanges!.Touch(entry, context.SubmissionSerial);
        }

        StagedStorage.EncodeSnapshot(context.CommandBuffer, staging, pristine, context);
        Interlocked.Increment(ref _gpuPristines);
        Interlocked.Add(ref _gpuPristineBytes, (long)staging.Size);
        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded($"snapshot staged storage bytes=0x{staging.Size:X}");
        }
    }

    private long _guestViewRefusedWrites;

    /// <summary>
    /// A read of a range no window covers through a guest view (MetalGuestMemory.GuestViews.cs):
    /// guest memory itself, no copy. Not when this command buffer has recorded a write to any
    /// of the bytes: that write went through another GPU address (a window, a fill, a staged
    /// copy's writeback), and inside one command buffer a read through the view would not see
    /// it. The staged paths gather such bytes behind the write instead. A write of an earlier command
    /// buffer that has not completed is waited for on the GPU (MetalRenderHost.AliasOrder.cs).
    /// </summary>
    private bool TryBindGuestView(ulong address, ulong size, out MetalGuestRange range)
    {
        range = default;
        if (!_guestMemory.MayUseGuestView(size))
        {
            return false;
        }

        if (_gpuWrites.WrittenSince(address, size, SubmissionSerial))
        {
            Interlocked.Increment(ref _guestViewRefusedWrites);
            return false;
        }

        if (!_guestMemory.TryResolveGuestView(address, size, out range))
        {
            return false;
        }

        // Earlier command buffers write these bytes through the windows still.
        OrderViewBehindWrites(address, size);
        return true;
    }

    // The view ranges this command buffer has asked about: what earlier ones write is settled when it opens, so a range they do
    // not write, or that it already waits for, needs no second look. A frame binds a few views thousands of times, and each
    // look walks every write record.
    private readonly HashSet<(ulong Address, ulong Size)> _viewsOrdered = new();
    private ulong _viewsOrderedSerial;

    // A guest view was resolved over a range: what is recorded next runs behind the earlier submissions that write it.
    private void OrderViewBehindWrites(ulong address, ulong size)
    {
        // Nothing earlier runs beside this command buffer any more: it waits for the one right before it.
        if (!AliasOrder || _aliasOrderedThrough + 1 >= _submissionSerial)
        {
            return;
        }

        if (_viewsOrderedSerial != _submissionSerial)
        {
            _viewsOrderedSerial = _submissionSerial;
            _viewsOrdered.Clear();
        }

        if (_viewsOrdered.Add((address, size)) && _gpuWrites.MayCover(address, size))
        {
            OrderBehindSubmission(PendingSerialHinted(address, size));
        }
    }

    private string GuestViewCounters()
    {
        var v = _guestMemory.GuestViewCounts;
        var cost = _guestMemory.GuestViewCreateCost;
        return $" guest_views={v.Alive} guest_view_mb={v.Bytes / (1024 * 1024)} guest_views_created={v.Created} " +
            $"guest_view_runs={cost.Runs} guest_view_create_ms={cost.Milliseconds:F1} guest_views_released={v.Released} guest_view_binds={v.Binds} guest_view_bind_mb={v.BindBytes / (1024 * 1024)} " +
            $"guest_view_unmapped={v.Invalidated} guest_view_refused={v.CreateFailures} guest_view_unbacked={v.Unbacked} " +
            $"guest_view_refused_writes={Interlocked.Read(ref _guestViewRefusedWrites)} " +
            WrittenGuestViewCounters() + " " + SharedStagingCounters() + " " + UnmapCounters() + " " +
            AliasOrderCounters() + " " +
            $"stages_overtaken={StagesOvertaken} cap_guard_binds={CapGuardBinds} " +
            $"oversized_staged={_guestMemory.OversizedStaged} oversized_prefix={_guestMemory.OversizedInPlace} " +
            $"gpu_staged={Interlocked.Read(ref _wholeGathers)} gpu_staged_mb={Interlocked.Read(ref _wholeGatherBytes) / (1024 * 1024)} " +
            $"pristine_cpu_mb={Interlocked.Read(ref _cpuPristineBytes) / (1024 * 1024)} " +
            $"pristine_gpu={Interlocked.Read(ref _gpuPristines)} pristine_gpu_mb={Interlocked.Read(ref _gpuPristineBytes) / (1024 * 1024)}";
    }

    /// <summary>
    /// The cached staging of a range no window covers (<see cref="MetalStagedRangeCache"/>): the
    /// buffer a bind earlier made while nothing has written its bytes since, otherwise a
    /// fresh fill of one no in-flight submission can read. Invalid when the cache is full.
    /// </summary>
    private MetalGuestRange BindStagedRange(ulong address, ulong size, bool written)
    {
        var cache = _stagedRanges!;
        EnsureCommandBuffer();
        var hit = cache.Acquire(address, size, written, _submissionSerial, CompletedSerial, out var entry);
        if (entry is null)
        {
            return default;
        }

        var staged = StagedStorage;
        if (hit)
        {
            if (MetalStagedRangeCache.VerifyMode != MetalStagedRangeCache.VerifyKind.Off)
            {
                VerifyStagedHit(cache, entry);
            }

            if (written)
            {
                staged.Bind(entry, written: true);
            }

            return entry.Staging;
        }

        FillStagedRange(entry, staged);
        if (written)
        {
            staged.Bind(entry, written: true);
        }

        return entry.Staging;
    }

    private MetalStagedRangeCache.GuestReader? _stagingReader;

    private unsafe void FillStagedRange(MetalStagedRangeCache.Entry entry, MetalStagedStorage staged)
    {
        if (entry.Plan is not null)
        {
            // Stores touched a few pages of the entry: those are copied, unless the GPU still has
            // bytes to write there, which the gather below picks up for the whole entry.
            if (_gpuWrites.PendingSerial(entry.Address, entry.Size, CompletedSerial) == 0 &&
                _stagedRanges!.RefillDirty(entry, _stagingReader ??= _guestMemory.ReadForStaging))
            {
                return;
            }

            entry.Plan = null;
        }

        var size = entry.Size;
        var bytes = new Span<byte>((void*)entry.StagingBuffer!.Contents, checked((int)size));
        var pending = PendingBeforeStaging(entry.Address, size);
        _guestMemory.ReadForStaging(entry.Address, bytes);
        if (GathersAfterStaging(pending, entry.Address, size))
        {
            // The CPU staged what guest memory held as it read. Bytes the GPU had yet to write
            // there are copied in by the GPU, behind that work.
            entry.Gathered = true;
            OrderAfterDeferredCopies(entry.Address, size, LabelLandCause.Gather);
            var context = ((IMetalImageCacheOwner)this).BeginTransfer(MetalTransferCause.GuestCopy);
            _stagedRanges!.Touch(entry, context.SubmissionSerial);
            staged.EncodeGather(context.CommandBuffer, entry.Address, entry.Staging, entry.Pristine, context);
            if (context.WantsEncodedLabels)
            {
                context.ProfileEncoded($"stage storage bytes=0x{size:X}");
            }
        }
        else if (entry.Pristine.IsValid)
        {
            if (SnapshotsOnGpu(!_renderEncoder.IsNull, !_computeEncoder.IsNull, size))
            {
                SnapshotOnGpu(entry.Staging, entry.Pristine, entry);
            }
            else
            {
                bytes.CopyTo(new Span<byte>((void*)entry.PristineBuffer!.Contents, checked((int)size)));
                Interlocked.Add(ref _cpuPristineBytes, (long)size);
            }
        }
    }

    // SHARPEMU_METAL_V2_STAGED_CACHE_VERIFY=1 compares a hit with what guest memory holds now;
    // =sample does so for a slice of one hit in 64 of each entry.
    private unsafe void VerifyStagedHit(MetalStagedRangeCache cache, MetalStagedRangeCache.Entry entry)
    {
        var sample = MetalStagedRangeCache.VerifyMode == MetalStagedRangeCache.VerifyKind.Sample;
        entry.HitCount++;
        if ((sample && entry.HitCount % MetalStagedRangeCache.SampleEvery != 0) ||
            entry.Dirty || (entry.Gathered && entry.StagedSerial > CompletedSerial) ||
            _gpuWrites.PendingSerial(entry.Address, entry.Size, CompletedSerial) != 0)
        {
            return;
        }

        var cached = new ReadOnlySpan<byte>((void*)entry.StagingBuffer!.Contents, checked((int)entry.Size));
        var address = entry.Address;
        var offset = MetalStagedRangeCache.FirstMismatch(
            cached, (at, destination) => _guestMemory.ReadForStaging(address + at, destination), sample, entry.HitCount);
        cache.NoteVerify(offset >= 0);
        if (offset >= 0)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][WARN][STAGED-VERIFY] mismatch addr=0x{entry.Address:X16} size=0x{entry.Size:X} off=0x{offset:X}");
        }
    }

    /// <summary>
    /// A binding over bytes a staged copy has recorded stores into is recorded after those
    /// stores reach guest memory: ending the open encoder writes them back.
    /// </summary>
    private void OrderAfterStagedStores(ulong address, ulong size)
    {
        if (_stagedStorageCopies is { Count: > 0 } staged && staged.HasRecordedStoresOver(address, size))
        {
            EndEncoders(PassEndCause.Other);
        }
    }

    /// <summary>
    /// Writes every recorded store of a staged copy back into guest memory. Called where
    /// no encoder is open, like the deferred label copies, so the copies run after the
    /// work that stored and before whatever is recorded next.
    /// </summary>
    private void EncodeStagedStores()
    {
        if (_encodingStagedStores || _stagedStorageCopies is not { Count: > 0 } staged || !staged.HasRecordedStores)
        {
            return;
        }

        _encodingStagedStores = true;
        try
        {
            var written = staged.EncodeWritebacks(EnsureCommandBuffer(), _submissionSerial, this);
            NoteRecordedWork();
            foreach (var (address, size) in written)
            {
                // The copy lands the stores in guest memory without re-arming DCC claims there.
                _imageCache.ForgetStandingDccClaims(address, size);
                NoteGuestMemoryWrite(address, size, MetalGpuWriteOrigin.StorageBuffer);
            }

            staged.MarkWrittenBack();
            if (PassProfileEnabled)
            {
                PassProfileNoteBetween($"staged-writeback n={written.Count}");
            }
        }
        finally
        {
            _encodingStagedStores = false;
        }
    }
}
