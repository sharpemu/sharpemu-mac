// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// What the host still owes guest memory the guest is about to unmap. The Vulkan backend finishes all its GPU work before
/// any unmap (GuestGpuMemory.Unregister, SubmissionScheduler.FinishMemoryAccess); Metal has no such scheduler, so an unmap
/// went ahead with whatever was recorded or running. A store of that work lands in the backing bytes the range mapped when
/// it was recorded, and those belong to the next mapping by then: it overwrites whatever the guest keeps there.
///
/// A well-behaved guest unmaps only what its fences say the GPU is done with, so there is normally nothing to wait for:
/// only a write with a known range that overlaps the unmapped bytes, a held label or copy into them, or a staged store
/// over them is waited out. Stores with no known range are not (they would make every unmap wait).
/// SHARPEMU_METAL_V2_UNMAP_WAIT=0 lets the unmap go ahead as before; what was still owed is counted and named either way
/// (unmap_owed, unmap_waits on the PERF line, the first UnmapReportCap in the log).
/// </summary>
internal sealed partial class MetalRenderHost
{
    internal static readonly bool UnmapWaitDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_UNMAP_WAIT") != "0";

    internal bool UnmapWait { get; set; } = UnmapWaitDefault;

    private const int UnmapReportCap = 48;
    private long _unmaps;
    private long _unmapsOwed;
    private long _unmapWaits;

    /// <summary>Unmaps seen, those with writes still owed to the range, and those that waited for them.</summary>
    internal (long Seen, long Owed, long Waited) UnmapCounts =>
        (Interlocked.Read(ref _unmaps), Interlocked.Read(ref _unmapsOwed), Interlocked.Read(ref _unmapWaits));

    private string UnmapCounters() =>
        $"unmaps={Interlocked.Read(ref _unmaps)} unmap_owed={Interlocked.Read(ref _unmapsOwed)} " +
        $"unmap_waits={Interlocked.Read(ref _unmapWaits)}";

    // On the worker, between its packets, before the range's views and owners go.
    void IMetalImageCacheOwner.BeforeGuestUnmap(ulong address, ulong size)
    {
        if (size == 0 || size > ulong.MaxValue - address)
        {
            return;
        }

        Interlocked.Increment(ref _unmaps);
        var staged = _stagedStorageCopies is { Count: > 0 } copies && copies.HasRecordedStoresOver(address, size);
        var held = _deferredLabelCopies.Count != 0 && DeferredLabelCopiesTouch(address, size);
        var pending = _gpuWrites.PendingKnownWrite(address, size, CompletedSerial);
        if (!staged && !held && pending.Serial == 0)
        {
            return;
        }

        var owed = Interlocked.Increment(ref _unmapsOwed);
        // Inside a preparation nothing may commit (MetalRenderHost.PreparationCommits.cs); an unmap never runs in one.
        var waits = UnmapWait && _preparation is null;
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var recording = SubmissionSerial;
        if (waits)
        {
            Interlocked.Increment(ref _unmapWaits);
            if (!staged && !held && pending.Serial <= _previousSerial)
            {
                // The guest sees its fence while the rest of the submission still runs, so a well-timed unmap can be owed a
                // write too: that submission is all it needs, not what was recorded since.
                WaitForCommittedSerial(pending.Serial, MetalWaitReason.Other);
            }
            else
            {
                FlushAndWaitForGpu(MetalWaitReason.Other);
            }
        }

        if (owed <= UnmapReportCap)
        {
            var waited = waits
                ? $"waited {(System.Diagnostics.Stopwatch.GetTimestamp() - started) * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F1} ms"
                : "not waited for";
            var write = pending.Serial == 0
                ? "none"
                : $"[0x{pending.Start:X}, 0x{pending.End:X}) {MetalGpuWriteOrigins.Names[(int)pending.Origin]} serial={pending.Serial}";
            Console.Error.WriteLine(
                $"[METAL-V2][UNMAP-OWED] the guest unmaps memory the GPU still writes: range=[0x{address:X}, 0x{address + size:X}) " +
                $"write={write} held_copy={held} staged_store={staged} recording={recording}; {waited}" +
                $"{(owed == UnmapReportCap ? " (further reports suppressed)" : string.Empty)}.");
        }
    }

    // The value a small copy stores, for the write ring (SHARPEMU_GPU_WRITE_RING_MIN=1); null otherwise.
    private ulong? _ringValue;

    // The staged bytes of a copy whose source the host wrote: a label's or a command-processor word's value.
    private static unsafe ulong? RingValueOf(in DeferredLabelCopy copy)
    {
        if (!SharpEmu.HLE.GpuWriteRing.Enabled || !SharpEmu.HLE.GpuWriteRing.KeepsSmallWrites || copy.StagingBuffer == 0 ||
            copy.Bytes is <= 0 or > sizeof(ulong))
        {
            return null;
        }

        var contents = MetalNative.Send(copy.StagingBuffer, SelBufferContents);
        if (contents == 0)
        {
            return null;
        }

        Span<byte> value = stackalloc byte[sizeof(ulong)];
        value.Clear();
        new ReadOnlySpan<byte>((byte*)contents + copy.StagingOffset, copy.Bytes).CopyTo(value);
        return System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(value);
    }
}
