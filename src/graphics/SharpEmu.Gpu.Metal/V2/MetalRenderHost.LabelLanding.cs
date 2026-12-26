// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Why held label copies landed, and what they were, for the WAITS line: the counts that say
/// which landings the frame could do without and which barrier each one paid.
/// </summary>
/// <remarks>
/// label_land     what landed the held copies: the commit, a storage binding that reads or writes them, a planned or
///                unplanned device-address range, indirect arguments, a persistent-thread kernel, a staged gather, a
///                join, a transfer, a copy that could not wait, a compute encoder opening, the image cache, other.
/// label_batch    copies per landing.
/// label_barrier  what ordered the landing: a shared event, a device-only event, the encoder fence alone, or a
///                dispatch inside the open compute encoder.
/// label_barrier_wait how each CPU-visible barrier (label ones and every other EncodeEventBarrier) waited: on its shared
///                event, or on a device-only event signalled after it (SHARPEMU_METAL_V2_LABEL_BARRIER_DEVICE_WAIT).
/// label_mix      the landed copies: command-processor writes, causal ones, CPU-visible and device-only end-of-pipe
///                labels, and the rest (GDS stores, occlusion dumps).
/// label_wb_carried labels ordered for the CPU because of a write-back asked for in an earlier packet
///                (GpuCommandInterpreter.LabelWriteBackCarry).
/// label_force_by the first held copy a forcing range overlapped, and label_force_range that range's size.
/// label_in_encoder_refused why a landing with a compute encoder open did not fold into it (cpu_order: a label in it
///                follows a store the CPU cannot see yet, CpuOrderedLabels).
/// label_staged   read-only compute bindings answered by a staged view instead of a landing (binds), views filled before
///                a dispatch (fills), fills skipped as still exact (reuse), KiB filled, and =verify checks and failures;
///                label_staged_refused why a binding over held copies landed them instead (MetalRenderHost.LabelStagedReads.cs).
/// </remarks>
internal sealed partial class MetalRenderHost
{
    internal enum LabelLandCause : byte
    {
        None,
        Commit,
        BindRead,
        BindWritten,
        DaPlanned,
        DaUnplanned,
        Indirect,
        Persistent,
        Gather,
        Join,
        Transfer,
        CannotWait,
        EnsureCompute,
        Image,
        Other,
    }

    // What a held copy is: it decides whether the copy needs the shared event (CpuVisible) and is counted by label_mix.
    internal enum LabelCopyKind : byte
    {
        Other,
        CpWrite,
        CpCausal,
        EndOfPipe,
    }

    private static readonly string[] LabelLandNames =
        ["commit", "bind_read", "bind_written", "da_planned", "da_unplanned", "indirect", "persistent", "gather", "join",
         "transfer", "cannot_wait", "ensure_compute", "image", "other"];

    private static readonly string[] LabelBatchNames = ["1", "2-5", "6-15", "16+"];
    private static readonly string[] LabelBarrierNames = ["shared", "device", "fence_only", "in_encoder"];
    private static readonly string[] LabelMixNames = ["cp", "cp_causal", "eop_cpu", "eop_dev", "other"];
    private static readonly string[] LabelForceByNames = ["cp", "eop_cpu", "eop_dev", "other"];
    private static readonly string[] LabelForceRangeNames = ["<64K", "<16M", "<1G", ">=1G"];
    private static readonly string[] LabelRefusedNames = ["occlusion", "scatter", "no_fence", "staged", "cpu_order"];

    private const int BarrierKindShared = 0, BarrierKindDevice = 1, BarrierKindFenceOnly = 2, BarrierKindInEncoder = 3;

    private readonly long[] _labelLand = new long[LabelLandNames.Length];
    private readonly long[] _labelBatch = new long[LabelBatchNames.Length];
    private readonly long[] _labelBarrierKinds = new long[LabelBarrierNames.Length];
    private readonly long[] _labelMix = new long[LabelMixNames.Length];
    private readonly long[] _labelForceBy = new long[LabelForceByNames.Length];
    private readonly long[] _labelForceRange = new long[LabelForceRangeNames.Length];
    private readonly long[] _labelInEncoderRefused = new long[LabelRefusedNames.Length];

    // What asked for the held copies to land next (set with _landDeferredLabels), None for a plain boundary.
    private LabelLandCause _labelLandCause;

    // The label_force_by class of the copy the last DeferredLabelCopiesTouch(address, size) found, -1 for none.
    private int _labelTouchClass = -1;

    // The landing cause a site asks for with _landDeferredLabels; the first one asked keeps it until the copies land.
    private void RequestLabelLanding(LabelLandCause cause)
    {
        _landDeferredLabels = true;
        if (_labelLandCause == LabelLandCause.None)
        {
            _labelLandCause = cause;
        }
    }

    /// <summary>Tests: the held copies land at the next boundary, as a join that ends a pass asks (Join).</summary>
    internal void RequestLabelLandingForTest() => RequestLabelLanding(LabelLandCause.Join);

    private static int LabelMixIndex(in DeferredLabelCopy copy) => copy.Kind switch
    {
        LabelCopyKind.CpWrite => 0,
        LabelCopyKind.CpCausal => 1,
        LabelCopyKind.EndOfPipe => copy.CpuVisible ? 2 : 3,
        _ => 4,
    };

    private static int LabelForceIndex(in DeferredLabelCopy copy) => copy.Kind switch
    {
        LabelCopyKind.CpWrite or LabelCopyKind.CpCausal => 0,
        LabelCopyKind.EndOfPipe => copy.CpuVisible ? 1 : 2,
        _ => 3,
    };

    // A range that forced the held copies to land: the first copy it overlapped, and how wide it was.
    private void NoteLabelForce(ulong size)
    {
        if (_labelTouchClass >= 0)
        {
            _labelForceBy[_labelTouchClass]++;
        }

        _labelForceRange[size switch
        {
            < 64UL << 10 => 0,
            < 16UL << 20 => 1,
            < 1UL << 30 => 2,
            _ => 3,
        }]++;
    }

    // One landing of held copies: why, how many, and what they were.
    private void NoteLabelLanding(ReadOnlySpan<DeferredLabelCopy> copies, LabelLandCause cause)
    {
        _labelLand[(int)(cause == LabelLandCause.None ? LabelLandCause.Other : cause) - 1]++;
        _labelBatch[copies.Length switch
        {
            1 => 0,
            <= 5 => 1,
            <= 15 => 2,
            _ => 3,
        }]++;
        foreach (ref readonly var copy in copies)
        {
            _labelMix[LabelMixIndex(in copy)]++;
        }
    }

    // SHARPEMU_METAL_V2_CP_WRITE_DEVICE_ORDER (on; =0 off): a command-processor write its queue made with nothing causal
    // before it (TakeCommandProcessorWriteCausal: no read of a value not yet landed, no flush, cache action or acquire
    // since its previous write) is held device-ordered rather than CPU-visible. On the console such a WRITE_DATA waits
    // for no earlier work and publishes nothing for the CPU, so it needs no shared event, and a batch of them lands
    // inside the open compute encoder. Every Demon's Souls batch held one and paid the shared event for it.
    // =verify keeps every write CPU-visible and counts at the read: every read this host answers from bytes not yet
    // landed (the command-processor overlay, a pending copy) and every hit in a queue's pending-label table bumps a
    // counter, and a write its queue does not flag causal, made after that counter moved since the queue's previous
    // write, is counted (cp_write_order_suspects) and logged once with the read's address and size
    // (GpuCommandInterpreter.CpWriteOrderVerify). A causal read site the interpreter does not flag shows up there.
    private static readonly string? CpWriteDeviceOrderMode =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_CP_WRITE_DEVICE_ORDER");

    internal bool CpWritesDeviceOrdered { get; set; } = CpWriteDeviceOrderMode is not ("0" or "verify");

    private static readonly bool CpWriteDeviceOrderVerify =
        SharpEmu.Libs.Gpu.GpuCommands.GpuCommandInterpreter.CpWriteOrderVerify = CpWriteDeviceOrderMode == "verify";

    // A read answered from bytes not yet landed (counted for =verify only).
    private static void NotePendingAnswer(ulong address, int size)
    {
        if (CpWriteDeviceOrderVerify)
        {
            SharpEmu.Libs.Gpu.GpuCommands.GpuCommandInterpreter.NotePendingAnswer(address, size);
        }
    }

    // A causal command-processor write is held: every later one is held CPU-visible behind it until the held copies
    // land, so none overtakes it and the order of the writes is kept across the landing.
    private bool _causalCpWriteHeld;

    // Command-processor writes recorded as a dispatch in the open compute encoder rather than held (label_cp_in_encoder).
    private long _labelCpInEncoder;

    private (bool CpuVisible, LabelCopyKind Kind) CommandProcessorWriteClass(bool causal)
    {
        var ordered = causal || _causalCpWriteHeld;
        return (!CpWritesDeviceOrdered || ordered, ordered ? LabelCopyKind.CpCausal : LabelCopyKind.CpWrite);
    }

    // heldBefore: the held copies before the write was recorded; more now means it was held.
    private void NoteCommandProcessorWriteHeld(bool causal, int heldBefore)
    {
        if (causal && _deferredLabelCopies.Count > heldBefore)
        {
            _causalCpWriteHeld = true;
        }
    }

    private string TakeLabelLandingCounters()
    {
        var text = new System.Text.StringBuilder(256);
        text.Append(" cp_write_order_suspects=")
            .Append(SharpEmu.Libs.Gpu.GpuCommands.GpuCommandInterpreter.TakeCpWriteOrderSuspects());
        text.Append(" label_wb_carried=")
            .Append(SharpEmu.Libs.Gpu.GpuCommands.GpuCommandInterpreter.TakeLabelsCarryingWriteBack());
        text.Append(" label_cp_in_encoder=").Append(Interlocked.Exchange(ref _labelCpInEncoder, 0));
        Append(text, "label_land", LabelLandNames, _labelLand);
        Append(text, "label_batch", LabelBatchNames, _labelBatch);
        Append(text, "label_barrier", LabelBarrierNames, _labelBarrierKinds);
        Append(text, "label_barrier_wait", CpuBarrierWaitNames, _cpuBarrierWaits);
        Append(text, "label_mix", LabelMixNames, _labelMix);
        Append(text, "label_force_by", LabelForceByNames, _labelForceBy);
        Append(text, "label_force_range", LabelForceRangeNames, _labelForceRange);
        Append(text, "label_in_encoder_refused", LabelRefusedNames, _labelInEncoderRefused);
        AppendLabelStagedCounters(text);
        return text.ToString();

        static void Append(System.Text.StringBuilder text, string field, string[] names, long[] counts)
        {
            text.Append(' ').Append(field).Append("=[");
            for (var index = 0; index < names.Length; index++)
            {
                if (index != 0) text.Append(',');
                text.Append(names[index]).Append(':').Append(Interlocked.Exchange(ref counts[index], 0));
            }

            text.Append(']');
        }
    }

    /// <summary>Landings per cause since the last take, for tests; same order as <see cref="LabelLandCause"/> minus None.</summary>
    internal long[] TakeLabelLandCounts()
    {
        var counts = new long[_labelLand.Length];
        for (var index = 0; index < counts.Length; index++) counts[index] = Interlocked.Exchange(ref _labelLand[index], 0);
        return counts;
    }

    /// <summary>label_barrier since the last take: shared, device, fence_only, in_encoder.</summary>
    internal long[] TakeLabelBarrierKinds()
    {
        var counts = new long[_labelBarrierKinds.Length];
        for (var index = 0; index < counts.Length; index++) counts[index] = Interlocked.Exchange(ref _labelBarrierKinds[index], 0);
        return counts;
    }

    /// <summary>label_in_encoder_refused since the last take: occlusion, scatter, no_fence, staged, cpu_order.</summary>
    internal long[] TakeLabelInEncoderRefusals()
    {
        var counts = new long[_labelInEncoderRefused.Length];
        for (var index = 0; index < counts.Length; index++) counts[index] = Interlocked.Exchange(ref _labelInEncoderRefused[index], 0);
        return counts;
    }

    // SHARPEMU_METAL_V2_LABEL_CPU_ORDER (on; =0 off): an end-of-pipe label never reaches memory the CPU reads before a store
    // recorded ahead of it does. On the console the command processor's stores (WRITE_DATA, COPY_DATA immediates, the
    // copies and dumps a held batch carries) land in stream order, so a guest polling a label reads every earlier store
    // once it sees the label, whatever cache action the label asked for. Here the copies of one blit encoder or scatter
    // dispatch, and copies ordered only by a device-only event, reach CPU-visible memory in no fixed order: the gpuflip
    // synthetic guest saw its label while the four WRITE_DATA words before it still held its own zeros, and saw the words
    // 2 ms later. So a label recorded after a store no CPU-visible barrier has published yet lands behind one
    // (EncodeEventBarrier), recorded after that store. Labels with no such store before them keep their device-only event.
    internal bool CpuOrderedLabels { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_LABEL_CPU_ORDER") != "0";

    // A store (a held copy other than a label, a command-processor write landed in the compute encoder) has been encoded
    // and no CPU-visible barrier has been encoded after it: a label encoded now could reach the CPU ahead of it. Set when
    // such a store is encoded, cleared by EncodeEventBarrier, which publishes everything encoded before it.
    private bool _storesAwaitCpuBarrier;

    // With SHARPEMU_METAL_V2_LABEL_BARRIER=0 there is no barrier to order labels behind, so nothing is planned.
    private bool LabelsCpuOrderedNow => CpuOrderedLabels && LabelBarrierEnabled;

    private static bool IsLabel(in DeferredLabelCopy copy) => copy.Kind == LabelCopyKind.EndOfPipe;

    // A copy into guest memory other than a label. Host-only copies (GuestAddress 0: the occlusion counter reset) are not.
    private static bool IsStore(in DeferredLabelCopy copy) => !IsLabel(in copy) && copy.GuestAddress != 0;

    // Whether landing these copies in stream order behind one barrier could let a label reach the CPU before a store
    // recorded ahead of it: a label after a store of the batch, or any label while an earlier store is unpublished.
    internal static bool NeedsCpuOrderedLabels(ReadOnlySpan<DeferredLabelCopy> copies, bool storesUnpublished)
    {
        var pending = storesUnpublished;
        foreach (ref readonly var copy in copies)
        {
            if (IsLabel(in copy))
            {
                if (pending) return true;
            }
            else
            {
                pending |= IsStore(in copy);
            }
        }

        return false;
    }

    private static bool HasStore(ReadOnlySpan<DeferredLabelCopy> copies)
    {
        foreach (ref readonly var copy in copies)
        {
            if (IsStore(in copy)) return true;
        }

        return false;
    }

    /// <summary>
    /// The order in which a batch that <see cref="NeedsCpuOrderedLabels"/> lands: <paramref name="ordered"/> receives the
    /// copies, <paramref name="cpuBarriers"/> the indices into it where a CPU-visible barrier goes first. Every label that
    /// follows an unpublished store moves behind one barrier at the end of the batch, after the rest in stream order: a
    /// label that lands later still only says that the work before it has finished. The moved labels keep their own
    /// order. A label a later store of the batch writes over or reads (the store must see it, or win) cannot move; the
    /// batch is then cut in stream order instead, a barrier ahead of each label that follows a store.
    /// </summary>
    internal static void PlanCpuOrderedLabels(
        ReadOnlySpan<DeferredLabelCopy> copies, bool storesUnpublished, List<DeferredLabelCopy> ordered, List<int> cpuBarriers)
    {
        ordered.Clear();
        cpuBarriers.Clear();
        var pending = storesUnpublished;
        var movable = true;
        for (var index = 0; index < copies.Length && movable; index++)
        {
            if (IsLabel(in copies[index]))
            {
                movable = !pending || !LaterCopyMeets(copies, index);
            }
            else
            {
                pending |= IsStore(in copies[index]);
            }
        }

        pending = storesUnpublished;
        if (movable)
        {
            var moved = 0;
            foreach (ref readonly var copy in copies)
            {
                if (IsLabel(in copy) && pending)
                {
                    moved++;
                    continue;
                }

                pending |= IsStore(in copy);
                ordered.Add(copy);
            }

            if (moved == 0) return;
            cpuBarriers.Add(ordered.Count);
            pending = storesUnpublished;
            foreach (ref readonly var copy in copies)
            {
                if (IsLabel(in copy) && pending)
                {
                    ordered.Add(copy);
                }

                pending |= IsStore(in copy);
            }

            return;
        }

        foreach (ref readonly var copy in copies)
        {
            if (IsLabel(in copy))
            {
                if (pending)
                {
                    cpuBarriers.Add(ordered.Count);
                    pending = false;
                }
            }
            else
            {
                pending |= IsStore(in copy);
            }

            ordered.Add(copy);
        }
    }

    // Whether a store after copies[index] writes the same bytes (by guest address or by destination buffer range) or reads
    // them (its source is the same buffer range), so that copies[index] has to land before it. Later labels move with it,
    // in order, so they do not count.
    private static bool LaterCopyMeets(ReadOnlySpan<DeferredLabelCopy> copies, int index)
    {
        ref readonly var label = ref copies[index];
        var bytes = (ulong)label.Bytes;
        for (var later = index + 1; later < copies.Length; later++)
        {
            ref readonly var copy = ref copies[later];
            if (IsLabel(in copy)) continue;
            var size = (ulong)copy.Bytes;
            if (Overlaps(label.GuestAddress, bytes, copy.GuestAddress, size) ||
                (copy.DestinationBuffer == label.DestinationBuffer &&
                 Overlaps(label.DestinationOffset, bytes, copy.DestinationOffset, size)) ||
                (copy.StagingBuffer == label.DestinationBuffer &&
                 Overlaps(label.DestinationOffset, bytes, copy.StagingOffset, size)))
            {
                return true;
            }
        }

        return false;

        static bool Overlaps(ulong a, ulong aSize, ulong b, ulong bSize) =>
            aSize != 0 && bSize != 0 && a < (bSize > ulong.MaxValue - b ? ulong.MaxValue : b + bSize) &&
            b < (aSize > ulong.MaxValue - a ? ulong.MaxValue : a + aSize);
    }
}
