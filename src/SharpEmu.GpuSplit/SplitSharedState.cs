// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.GpuRemote;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;

namespace SharpEmu.GpuSplit;

/// <summary>
/// The split's state in the transport's application block, which both processes read in place:
/// the page-protection acknowledgement and the GPU-interest page summary.
/// </summary>
/// <remarks>
/// <para><b>Protection acknowledgement.</b> B numbers every page protection it asks A to apply
/// (a <see cref="GpuRemoteMessage.ProtectRequest"/>), and A raises <see cref="ProtectApplied"/>
/// to a request's number once that request and every one before it is applied. B waits on it
/// before it relies on a watch it armed.</para>
///
/// <para><b>GPU-interest summary.</b> One bit per 4 KiB page of guest address space below
/// <see cref="TrackerLayout.SpaceBytes"/>, set while the page carries a page watch in B
/// (<see cref="IPageWatchObserver"/>). A reports a managed write to B only when a bit under it is
/// set: GTA V makes ~1.2 million managed writes a second, and the GPU caches care about a few of
/// them. (The first version had one bit per 64 KiB, so a write to a page nobody watches, next to
/// one somebody does, still cost a blocking call; command buffers sit next to the images they
/// draw to.) A page's watch changes under its 4 MiB block's lock in B, and one block is 16 words
/// of the summary. B sets a bit before the watch's protection is requested, and the set is a full
/// barrier: a managed write in A either sees the bit (and is reported) or lands before B reads
/// the bytes the watch covers.</para>
///
/// <para><b>Pending-writeback summary.</b> One bit per 4 KiB page, set while B holds bytes for the
/// page that guest memory does not have yet: an image the GPU wrote and has not written back, or a
/// recorded writeback whose submission has not completed (<see cref="PendingWritebackPages"/>).
/// Those are the only cases in which B's answer to a managed write's <see cref="GpuRemoteSyncOpcode.CpuWrite"/>
/// call does anything before the write lands (it writes the image back, or waits for the
/// writeback); everything else the call does, B's handling of the write's ordered record does as
/// well. So A calls only when a bit under the write is set, and otherwise sends the record. A bit
/// is set before the state it stands for exists and cleared only once B's image cache, as it lets
/// its lock go, finds the state gone: a clear bit at any moment means a call made then would have
/// found nothing to write back or wait for. Until B's cache keeps the summary
/// (<see cref="PendingLive"/> is 0) every page counts as pending.</para>
///
/// <para><b>Host compile stall.</b> B's <see cref="HostCompileStall"/> (its GPU worker waiting for a
/// shader or pipeline compile) writes the state of its waits here on every change, and A's reads
/// it while it holds a long guest sleep (<see cref="HostCompileStall.Remote"/>): the waits are in
/// B, the sleeps in A, and no message crosses per compile. One writer (B, under its stall's lock)
/// with a sequence word around each write, odd while it writes; A retries a read that saw it
/// change. The timestamps are Stopwatch timestamps, which both processes read from one clock.</para>
///
/// <para><b>GPU progress.</b> What A's stall watchdog asks of B (<see cref="GuestGpuProgress"/>): when B's command stream
/// or worker last finished a piece of work, and the shader compiles they wait for. One writer, a thread of B's that
/// samples it every <see cref="SplitGpuHost.ProgressPublishMilliseconds"/>, so the threads that do the work never write
/// here. The sample's own time comes with it: a compile counts up to there, so a B that is stopped or dead, which leaves
/// its last state behind, does not compile for ever in A's eyes.</para>
///
/// <para><b>AGC display buffers.</b> A publishes, under its video-out lock, what every AGC display wait asks
/// (<see cref="Libs.VideoOut.AgcBufferStateTable"/> at <see cref="AgcBufferStateOffset"/>): B's command stream polls
/// the wait, and a round trip per poll is what this avoids. A changes it before the call that changed it returns, so
/// a wait B polls after a flip step it called sees the step.</para>
///
/// <para>Layout: the counter at 0 (<see cref="SharedCounter.BlockSize"/> bytes), the pending
/// summary's live word at <see cref="PendingLiveOffset"/>, the compile-stall state at
/// <see cref="CompileStallOffset"/> (sequence, waits in progress, joined start, last end: four
/// 64-bit words), the GPU progress at <see cref="GpuProgressOffset"/> (last work, compiles running,
/// compiling since, sampled at: four 64-bit words), the interest summary at
/// <see cref="SummaryOffset"/> and the pending summary at <see cref="PendingOffset"/>,
/// <see cref="SummaryWords"/> words each (64 MiB of address space in the region apiece, touched only
/// where watches and GPU-written images are).</para>
/// </remarks>
public sealed unsafe class SplitSharedState : IInterestSummary, IHostCompileStallChannel
{
    public const int PageShift = 12;
    public const int PendingLiveOffset = SharedCounter.BlockSize;
    public const int CompileStallOffset = 256;
    public const int GpuProgressOffset = 384;
    public const int AgcBufferStateOffset = 512;
    private const int MaxCompileStallReadSpins = 10_000;
    public const int SummaryOffset = 4096;
    // Does not compile when the AGC buffer table runs into the interest summary.
    private const uint AgcBufferStateRoom = (uint)(SummaryOffset - AgcBufferStateOffset - Libs.VideoOut.AgcBufferStateTable.Bytes);
    public const int SummaryWords = (int)(TrackerLayout.SpaceBytes >> PageShift >> 6);
    public const int PendingOffset = SummaryOffset + SummaryWords * sizeof(ulong);
    public const int Bytes = PendingOffset + SummaryWords * sizeof(ulong);

    private readonly ulong* _summary;
    private readonly ulong* _pending;
    private readonly long* _pendingLive;
    private readonly long* _compileStall;
    private readonly long* _gpuProgress;

    public SplitSharedState(GpuRemoteChannel channel)
    {
        ArgumentNullException.ThrowIfNull(channel);
        if (channel.Application == null || channel.ApplicationBytes < Bytes)
        {
            throw new InvalidDataException(
                $"The GPU region's application block holds {channel.ApplicationBytes} bytes; the split needs {Bytes}.");
        }

        ProtectApplied = SharedCounter.InApplicationBlock(channel, 0);
        _summary = (ulong*)(channel.Application + SummaryOffset);
        _pending = (ulong*)(channel.Application + PendingOffset);
        _pendingLive = (long*)(channel.Application + PendingLiveOffset);
        _compileStall = (long*)(channel.Application + CompileStallOffset);
        _gpuProgress = (long*)(channel.Application + GpuProgressOffset);
        AgcBuffers = new Libs.VideoOut.AgcBufferStateTable(channel.Application + AgcBufferStateOffset);
    }

    /// <summary>The AGC display buffers' holds: written by A's video-out state, read by B's display waits.</summary>
    public Libs.VideoOut.AgcBufferStateTable AgcBuffers { get; }

    /// <summary>The layout of a region that holds this state.</summary>
    public static GpuRemoteLayout Layout { get; } = new() { ApplicationBytes = Bytes };

    /// <summary>The number of the last page protection A applied (with every one before it).</summary>
    public SharedCounter ProtectApplied { get; }

    /// <summary>A: whether any 4 KiB page under [address, address + size) carries a watch.</summary>
    public bool MayInterest(ulong address, ulong size) => AnyPage(_summary, address, size);

    /// <summary>A: the interest summary itself, one bit per page, for the guest's copy stubs (<see cref="GuestCopyWatchMap"/>).</summary>
    public nint InterestMap => (nint)_summary;

    /// <summary>Whether B keeps the pending-writeback summary (until it does, every page counts as pending).</summary>
    public bool PendingLive => Volatile.Read(ref *_pendingLive) != 0;

    /// <summary>
    /// A: whether B may hold bytes for a page under [address, address + size) that guest memory
    /// lacks, so a managed write there has to wait for B before it lands.
    /// </summary>
    public bool MayPendWriteback(ulong address, ulong size) => !PendingLive || AnyPage(_pending, address, size);

    /// <summary>B: its image cache keeps the pending summary from now on.</summary>
    public void SetPendingLive() => Interlocked.Exchange(ref *_pendingLive, 1);

    /// <summary>B: sets the pending bits in <paramref name="mask"/> of summary word <paramref name="word"/> (a full barrier).</summary>
    public void SetPendingBits(ulong word, ulong mask) => Interlocked.Or(ref _pending[word], mask);

    /// <summary>B: clears the pending bits in <paramref name="mask"/> of summary word <paramref name="word"/>.</summary>
    public void ClearPendingBits(ulong word, ulong mask) => Interlocked.And(ref _pending[word], ~mask);

    /// <summary>The pending bits of summary word <paramref name="word"/>.</summary>
    public ulong PendingBits(ulong word) => Volatile.Read(ref _pending[word]);

    /// <summary>B: the state of its compile waits (<see cref="HostCompileStall.Publisher"/>; one writer).</summary>
    public void Publish(in HostCompileStallState state)
    {
        var sequence = Volatile.Read(ref _compileStall[0]);
        Volatile.Write(ref _compileStall[0], sequence + 1);
        Interlocked.MemoryBarrier();
        Volatile.Write(ref _compileStall[1], state.Active);
        Volatile.Write(ref _compileStall[2], state.JoinedStart);
        Volatile.Write(ref _compileStall[3], state.LastEnd);
        Volatile.Write(ref _compileStall[0], sequence + 2);
    }

    /// <summary>A: the last state B published (<see cref="HostCompileStall.Remote"/>).</summary>
    public HostCompileStallState Read()
    {
        var spinner = new SpinWait();
        while (true)
        {
            var before = Volatile.Read(ref _compileStall[0]);
            if ((before & 1) == 0)
            {
                var state = new HostCompileStallState(
                    Volatile.Read(ref _compileStall[1]), Volatile.Read(ref _compileStall[2]), Volatile.Read(ref _compileStall[3]));
                Interlocked.MemoryBarrier();
                if (Volatile.Read(ref _compileStall[0]) == before)
                {
                    return state;
                }
            }

            // A writer that died inside a write leaves the word odd: its waits are over.
            if (spinner.Count >= MaxCompileStallReadSpins)
            {
                return default;
            }

            spinner.SpinOnce(sleep1Threshold: -1);
        }
    }

    /// <summary>
    /// B: how its command stream and worker get on (one writer, the publisher thread). <see cref="ReadGpuProgress"/> reads
    /// in the opposite order, so a reader that finds a compile over also finds the work dated at its end, and the sample's
    /// time is never newer than what it vouches for.
    /// </summary>
    public void PublishGpuProgress(in GuestGpuProgressState state)
    {
        Volatile.Write(ref _gpuProgress[0], state.LastWork);
        Volatile.Write(ref _gpuProgress[2], state.CompilingSince);
        Volatile.Write(ref _gpuProgress[1], state.Compiles);
        Volatile.Write(ref _gpuProgress[3], state.SampledAt);
    }

    /// <summary>A: what B last published (<see cref="GuestGpuProgress.Remote"/>); nothing done and nothing compiling before that.</summary>
    public GuestGpuProgressState ReadGpuProgress()
    {
        var sampledAt = Volatile.Read(ref _gpuProgress[3]);
        var compiles = Volatile.Read(ref _gpuProgress[1]);
        var compilingSince = Volatile.Read(ref _gpuProgress[2]);
        return new GuestGpuProgressState(sampledAt, Volatile.Read(ref _gpuProgress[0]), compiles, compiles == 0 ? 0 : compilingSince);
    }

    private static bool AnyPage(ulong* bitmap, ulong address, ulong size)
    {
        if (size == 0 || address >= TrackerLayout.SpaceBytes)
        {
            return false;
        }

        var end = size > TrackerLayout.SpaceBytes - address ? TrackerLayout.SpaceBytes : address + size;
        var page = address >> PageShift;
        var last = (end - 1) >> PageShift;
        while (page <= last)
        {
            var word = page >> 6;
            var bits = Volatile.Read(ref bitmap[word]);
            var wordLast = Math.Min(last, (word << 6) | 63);
            if (bits != 0)
            {
                var low = (int)(page & 63);
                var high = (int)(wordLast & 63);
                var mask = (high == 63 ? ulong.MaxValue : (1UL << (high + 1)) - 1) & ~((1UL << low) - 1);
                if ((bits & mask) != 0)
                {
                    return true;
                }
            }

            page = wordLast + 1;
        }

        return false;
    }

    /// <summary>B: marks the page holding <paramref name="address"/> as watched (a full barrier).</summary>
    public void SetPage(ulong address)
    {
        var page = address >> PageShift;
        Interlocked.Or(ref _summary[page >> 6], 1UL << (int)(page & 63));
    }

    /// <summary>B: the page holding <paramref name="address"/> has no watch any more.</summary>
    public void ClearPage(ulong address)
    {
        var page = address >> PageShift;
        Interlocked.And(ref _summary[page >> 6], ~(1UL << (int)(page & 63)));
    }
}
