// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>What the recorder knows of the records of indirect dispatches behind the guard a host recorded last.</summary>
public interface IGuardedArguments
{
    /// <summary>Whether no dispatch since the last <see cref="NoteGuardPass"/> can have written these bytes.</summary>
    bool HoldsGuardedArguments(ulong address, ulong size);

    /// <summary>
    /// The host records a guard here, ordered after every dispatch so far. Not called for a guard that runs beside the
    /// dispatches before it: it may copy a record before one of them has written it, so their writes stay noted.
    /// </summary>
    void NoteGuardPass();
}

// Consecutive dispatches whose shader access barriers the host deferred (TryDeferShaderAccessBarrier):
// a dispatch joins the chain without a hazard barrier when it touches nothing an earlier member
// wrote and writes nothing an earlier member touched. A host that records every barrier at once
// resets the chain after each dispatch, so every dispatch with storage writes takes its barrier.
internal sealed partial class DispatchChain : IGuardedArguments
{
    private const int MaxSpans = 1024;
    private const ulong IndirectArgumentBytes = 12;

    // SHARPEMU_CHAIN_SAME_PROGRAM_WRITES (on unless "0"): inside a chain whose dispatches all run one program, a dispatch
    // whose only overlaps with the chain are plain writes over plain writes, or atomic accesses over atomic accesses,
    // takes no barrier. The guest orders compute dispatches only with its own wait and cache events, which end the chain
    // with a full barrier; it put none between these dispatches, so it does not rely on their order (an append through
    // an atomic counter is the common case). A read of a chain write, a write over a chain read, an atomic access against
    // a plain one, image conflicts and a different program keep the barrier.
    internal static bool SameProgramWrites { get; set; } =
        !string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_CHAIN_SAME_PROGRAM_WRITES"), "0", StringComparison.Ordinal);

    // The rule below (NeedsHazardBarrier up to EndSegment) decides where a barrier may be: EndSegment is its only barrier,
    // so a dispatch that took none before takes none now. There, the barrier is dropped when buffer overlaps between
    // shader accesses are all that asks for it: the guest orders compute dispatches only with its own wait and cache
    // events, which end the chain, so on the GPU these dispatches run concurrently and it does not rely on their order.
    // The barrier stays when the dispatches before it used what the emulator itself must order (an image one of them or
    // this one writes, unguarded indirect arguments, accesses of unknown extent), when the dispatch reads its arguments from bytes written
    // since the last barrier, or when the guest waited or released a completion since the last barrier (it may rely on
    // the order across those). A dropped barrier leaves the earlier dispatches unordered against every later one, and no
    // later barrier makes up for it, with one exception: the first dispatch behind a guest wait or release takes the
    // barrier when one was dropped in front of it, so every order the rule before gave across a wait is still given.
    private readonly List<GuestSpan> _unordered = new();
    private readonly List<GuestSpan> _recordArguments = new();
    private bool _unknownAccesses;
    private bool _indirect;
    private bool _recordUnknownAccesses;
    // Not all of its writes are known: more than reads of an unknown place, which _recordUnknownAccesses counts too.
    private bool _recordUnknownWrites;
    private bool _recordArgumentsGuarded;
    private bool _dropped;
    private bool _guestSynced;
    private long _guestSyncs;

    private readonly List<GuestSpan> _read = new();
    private readonly List<GuestSpan> _written = new();
    private readonly List<GuestSpan> _atomic = new();
    private readonly List<GuestSpan> _recordRead = new();
    private readonly List<GuestSpan> _recordWritten = new();
    private readonly List<GuestSpan> _recordAtomic = new();
    private readonly List<GuestSpan> _writtenSinceGuard = new();
    private bool _unknownSinceGuard = true;
    private bool _open;
    private bool _conservative;
    private bool _readImages;
    private bool _wroteImages;
    private bool _recordConservative;
    // Why this dispatch's accesses are not all known, for the report.
    private UnknownAccess _recordUnknown;
    private bool _recordReadsImages;
    private bool _recordWritesImages;
    private long _promotions;
    private ulong _recordProgram;
    private ulong _program;
    private bool _oneProgram;

    /// <summary>What the bindless heap holds, from a host that has one; without it a dispatch that reads the heap is ordered.</summary>
    public IHeapTextures? HeapTextures { get; init; }

    // The chain's distinct spans (tests).
    internal int SpanCount => _read.Count + _written.Count + _atomic.Count;

    // The dispatches recorded since the last one the stream ordered (DispatchOverlap): those an overlap-marked dispatch
    // runs beside on a host that honours the mark. Kept apart from the deferred-barrier chain above, which a host that
    // records its barriers at once resets after every dispatch.
    private readonly OverlapSpans _groupTouched = new();
    private readonly OverlapSpans _groupWritten = new();
    // One of them, or this dispatch, may write anywhere, or reads what only an order can keep whole.
    private bool _groupUnknown;
    private bool _groupRecordUnknown;
    private bool _groupReadImages;
    private bool _groupWroteImages;
    private bool _groupIndirect;
    // The data each image the group's and this dispatch's shaders use covers (OverlapImageSpans), and whether one of them
    // has none the request builders resolve.
    private readonly OverlapSpans _groupImageRead = new();
    private readonly OverlapSpans _groupImageWritten = new();
    private bool _groupImagesUnresolved;
    // For the group's checks: the bytes read and written other than by atomics, and those of buffers every access of
    // which is an atomic (BufferResourceInfo.AtomicOnly), which are both read and written. A read of an arena its dispatch
    // also writes has the tag ArenaTag.
    private readonly OverlapSpans _groupRead = new();
    private readonly OverlapSpans _groupPlainWritten = new();
    private readonly OverlapSpans _groupAtomic = new();
    // The one program all dispatches of the group run, 0 when they run several or one without a hash.
    private ulong _groupProgram;
    private bool _groupEmpty = true;
    // Reads whose place nothing here knows (LiveSwitches.OverlapHeap): the heap's textures, by the image arrays they are read
    // through, and buffers read through pointers without a bound or V#s the shader loads itself. They only read, so only a
    // write can conflict with them: for the heap one of bytes its textures lie over, for a pointer one of any buffer.
    private uint _recordHeapArrays;
    private uint _groupHeapArrays;
    private bool _recordUnprovenReads;
    // IHeapTextures.Removals when the group began.
    private long _groupHeapSince;
    // The first _groupInPlaceApart spans of _groupWritten share no bytes with a texture these arrays read in place, as of
    // IHeapTextures.InPlaceChanges (HeapCause).
    private int _groupInPlaceApart;
    private uint _groupInPlaceArrays;
    private long _groupInPlaceChanges;
    // What the dispatch writes, as one number, when it reads nothing it writes and either writes an image
    // (LiveSwitches.OverlapSameOutputs) or is one of an indirect step (LiveSwitches.OverlapIndirectStep), else 0; and that of
    // the group's dispatches that write buffers, read the heap, or read unproven places.
    private ulong _recordOutputs;
    private bool _recordReadsOutputs;
    // _recordOutputs names an indirect step (StepOutputs), not just a set of outputs.
    private bool _recordIsStep;
    // It writes a buffer through a V# without a stride: bytes of a span that may hold more than this output.
    private bool _recordWritesRawBuffer;
    // The indirect step the last dispatch with outputs belonged to (StepOutputs): what it writes, where its counts are, and
    // which step it is.
    private ulong _stepOutputs;
    private ulong _stepArguments;
    private ulong _step;
    private OutputsOf _groupBufferWriters;
    private OutputsOf _groupHeapReaders;
    private OutputsOf _groupUnprovenReaders;
    // The spans of at least ArenaBytes this dispatch both reads and writes (LiveSwitches.OverlapSharedArena).
    private readonly List<GuestSpan> _recordArenas = new();
    // Whether the program loads V#s and reads through them, which no check above sees (report count).
    private bool _recordHiddenReads;
    // A program behind an unknown access of the group (trace).
    private ulong _groupUnknownProgram;
    private ulong _groupUnprovenProgram;
    // This dispatch's spans for the group's checks, apart from the chain's (_recordRead, _recordWritten, _recordAtomic),
    // which class an atomic binding by any atomic access rather than by atomic-only access.
    private readonly List<GuestSpan> _groupRecordTouched = new();
    private readonly List<GuestSpan> _groupRecordWritten = new();
    private readonly List<GuestSpan> _groupRecordRead = new();
    private readonly List<GuestSpan> _recordPlainWritten = new();
    private readonly List<GuestSpan> _groupRecordAtomic = new();
    private readonly List<GuestSpan> _recordImageRead = new();
    private readonly List<GuestSpan> _recordImageWritten = new();
    private bool _recordImagesUnresolved;
    private GuestSpan _recordIndirect;
    // The accesses of the group and of this dispatch that go through no buffer descriptor: device-address ranges (which
    // all count as reads) and the indirect arguments. They stay ordered when descriptor accesses do not.
    private readonly OverlapSpans _groupAddressed = new();
    private readonly OverlapSpans _groupAddressedWritten = new();
    private readonly List<GuestSpan> _recordAddressed = new();
    private readonly List<GuestSpan> _recordAddressedWritten = new();
    // What the pointers of the group and of this dispatch can read past the ranges above: a handle whose run-time offset
    // nothing bounds (DeviceAddressBands.TryGetTail). One with a proven offset counts with its bands above instead.
    private readonly OverlapSpans _groupPointerTails = new();
    private readonly List<GuestSpan> _recordPointerTails = new();
    private readonly List<DeviceAddressRange> _recordWide = new();

    // The counters of the global data share among the group's spans: past every guest address.
    private static readonly GuestSpan AppendCounters = new(1ul << 60, 1);
    private bool _recordAppends;
    private readonly List<(ulong Start, ulong End)> _addressWindows = new();
    private readonly List<DeviceAddressBands.Entry> _addressBands = new();

    /// <summary>
    /// Called after <see cref="NeedsHazardBarrier"/> for the same dispatch: whether it may still run beside the dispatches
    /// recorded since the last ordered one, as the stream marked it (<paramref name="marked"/>). The console runs such
    /// dispatches together too, so a guest only leaves the barrier out where it believes they share nothing; but the
    /// host's dispatches do not take the console's time, and a dependency the console's timing hides (a small producer
    /// finishing before its consumer reads) becomes a race here. A marked dispatch that touches what one of them wrote,
    /// writes what one of them touched, or whose accesses (or theirs) are not all known is ordered after them instead,
    /// and counted (<see cref="DispatchChainTally.OverlapsOrdered"/>, by cause in the report). An image meets another
    /// only where their data does (<see cref="OverlapImageSpans"/>), and two writes of the same buffer or image bytes that
    /// neither reads are not ordered (<see cref="OverlapWritesApart"/>), nor atomics against atomics on buffers both sides access
    /// solely through atomics (<see cref="OverlapAtomicsApart"/>), nor, while <see cref="LiveSwitches.OverlapBuffersApart"/>
    /// is on and the group used no images and no indirect arguments, any two accesses through buffer descriptors but a read
    /// and a write by different programs (<see cref="LiveSwitches.OverlapProgramOrder"/>). A pointer reads the bytes its offset
    /// is proven to reach, the same the host binds, or its whole window without a proof (<see cref="LiveSwitches.OverlapPointerWindow"/>).
    /// A read of an unknown place - a texture of the bindless heap, a buffer behind a pointer nothing bounds - is ordered against
    /// writes it can meet only (<see cref="LiveSwitches.OverlapHeap"/>, <see cref="LiveSwitches.OverlapSameOutputs"/>).
    /// SHARPEMU_DISPATCH_OVERLAP_HAZARDS=0 runs every marked dispatch beside the ones before it again.
    /// </summary>
    public bool KeepsOverlap(bool marked)
    {
        if (!marked || !OverlapHazardsChecked)
        {
            ResetGroup();
            AddToGroup();
            return marked;
        }

        var unknown = _groupUnknown || _groupRecordUnknown || _groupTouched.Count > MaxSpans;
        var imagesMeet = (_recordReadsImages && _groupWroteImages) || (_recordWritesImages && (_groupWroteImages || _groupReadImages));
        var cause = OverlapCause.None;
        var unknownBy = UnknownAccess.None;
        var arenas = false;
        if (LiveSwitches.OverlapSameProgram.Value != 0 && RepeatsTheGroupsProgram() &&
            (!imagesMeet || ImageCause() is OverlapCause.None ||
             // Of a program that reads the heap no image was looked at before LiveSwitches.OverlapHeap: one that cannot be
             // resolved is no reason to order its repeats now.
             (_recordHeapArrays != 0 && ImageCause() == OverlapCause.ImageUnresolved)))
        {
            DispatchChainTally.NoteOverlapSameProgram();
            AddToGroup();
            return true;
        }

        if (unknown)
        {
            unknownBy = _groupRecordUnknown ? _recordUnknown : _groupUnknown ? UnknownAccess.Before : UnknownAccess.Spans;
        }
        else
        {
            unknownBy = UnprovenReadsMeet();
            if (unknownBy != UnknownAccess.None)
            {
                NoteFollowVerdict();
            }
        }

        if (unknownBy != UnknownAccess.None)
        {
            cause = OverlapCause.Unknown;
            DispatchChainTally.NoteOverlapUnknown(unknownBy);
        }
        else if (_recordIndirect.Size != 0 && _groupWritten.Meets(_recordIndirect))
        {
            cause = OverlapCause.Indirect;
        }
        else if (BuffersApart && !_groupReadImages && !_groupWroteImages && !_groupIndirect)
        {
            // The rule of EndSegment: the guest put no wait or cache event between these dispatches, so it does not rely
            // on their order for what their shaders do to buffers. A guest wait clears the mark (DispatchOverlap.Keeps),
            // and the dispatch behind it takes a barrier against everything before it. As there, the rule is not for a
            // group that used images or indirect arguments, whose buffers the rules below compare. An access by address is
            // still ordered: a reader ran beside the copy that writes what its pointer names, and read the bytes from
            // before it.
            cause = _groupWritten.Meets(_recordAddressed) || _groupAddressedWritten.Meets(_groupRecordTouched)
                    ? OverlapCause.BufferReadAfterWrite
                : _groupAddressed.Meets(_groupRecordWritten) || _groupTouched.Meets(_recordAddressedWritten)
                    ? OverlapCause.BufferWriteAfterRead
                : OverlapCause.None;
            if (cause == OverlapCause.None && LiveSwitches.OverlapProgramOrder.Value != 0)
            {
                // Two programs that meet as writer and reader look like a producer and its consumer, which the console may
                // only seem to run together: a short producer is done before the next dispatch starts there. Repeats of one
                // program share the arenas their descriptors span (a skinning pass, the builds of one step) and are what the
                // rule is worth having for.
                cause = _groupPlainWritten.MeetsOtherProgram(_groupRecordRead, _recordProgram) ||
                        _groupAtomic.MeetsOtherProgram(_groupRecordRead, _recordProgram) ||
                        _groupPlainWritten.MeetsOtherProgram(_groupRecordAtomic, _recordProgram)
                        ? OverlapCause.OtherProgramReadAfterWrite
                    : _groupRead.MeetsOtherProgram(_recordPlainWritten, _recordProgram) ||
                        _groupAtomic.MeetsOtherProgram(_recordPlainWritten, _recordProgram) ||
                        _groupRead.MeetsOtherProgram(_groupRecordAtomic, _recordProgram)
                        ? OverlapCause.OtherProgramWriteAfterRead
                    : OverlapCause.None;
            }
        }
        else if (ReadsMeetWritten(ref arenas) || _groupAtomic.Meets(_groupRecordRead) || _groupPlainWritten.Meets(_groupRecordAtomic))
        {
            cause = OverlapCause.BufferReadAfterWrite;
        }
        else if (WritesMeetRead(ref arenas) || _groupAtomic.Meets(_recordPlainWritten) || _groupRead.Meets(_groupRecordAtomic))
        {
            cause = OverlapCause.BufferWriteAfterRead;
        }
        else if (_groupAtomic.Meets(_groupRecordAtomic))
        {
            // Atomics against atomics: the GPU performs each one whole, in whatever order the two dispatches reach the
            // bytes, as the console does with the two running together (an append counter both bump). Nothing else
            // either of them does touches those bytes, so they stay beside each other (OverlapAtomicsApart).
            if (OverlapAtomicsApart)
            {
                DispatchChainTally.NoteOverlapAtomicsApart();
            }
            else
            {
                cause = OverlapCause.BufferAtomics;
            }
        }
        else if (_groupPlainWritten.Meets(_recordPlainWritten))
        {
            // Writes of the same bytes with no read of them between leave whichever lands last on the console as well:
            // nothing reads a value the order decides, so they stay beside each other (OverlapWritesApart).
            if (OverlapWritesApart)
            {
                DispatchChainTally.NoteOverlapWritesApart();
            }
            else
            {
                cause = OverlapCause.BufferWriteAfterWrite;
            }
        }

        if (cause == OverlapCause.None && imagesMeet)
        {
            cause = ImageCause();
            if (cause == OverlapCause.None)
            {
                DispatchChainTally.NoteOverlapImagesApart();
            }
        }

        if (cause == OverlapCause.None)
        {
            cause = HeapCause();
        }

        if (cause == OverlapCause.None)
        {
            // Last, so that its counts are the orderings nothing else asked for.
            // Between the programs of one indirect step such a reach says no more than a pointer without a planned range does
            // (UnprovenReadsMeet): all that is known is where it starts. A row whose outputs lay behind its geometry in one
            // arena was ordered program by program for it.
            var step = _recordIsStep && LiveSwitches.OverlapStepWindows.Value != 0 ? _recordOutputs : 0;
            cause = _groupWritten.MeetsOtherTag(_recordPointerTails, step) ? OverlapCause.PointerWindowReadAfterWrite
                : _groupPointerTails.MeetsOtherTag(_groupRecordWritten, step) ? OverlapCause.PointerWindowWriteAfterRead
                : OverlapCause.None;
        }

        if (cause != OverlapCause.None)
        {
            DispatchChainTally.NoteOverlapOrdered(cause);
            if (DispatchChainTally.TracesOverlaps)
            {
                TraceOrdered(cause, unknownBy);
            }

            ResetGroup();
            AddToGroup();
            return false;
        }

        NoteFreed(arenas);
        AddToGroup();
        return true;
    }

    // A read of an unknown buffer meets every buffer write, except where the group's writers and this dispatch are
    // alternatives of one step (_recordOutputs). It does not meet an image write: a written image has storage of its own, and
    // a buffer sees its texels only after a copy the host records and orders by itself.
    private UnknownAccess UnprovenReadsMeet() =>
        _recordUnprovenReads && !_groupBufferWriters.AreAll(_recordOutputs) ? UnknownAccess.Reads
        : _groupRecordWritten.Count != 0 && !_groupUnprovenReaders.AreAll(_recordOutputs) ? UnknownAccess.ReadsBefore
        : UnknownAccess.None;

    // Whether a texture of the heap lies over what is written on the other side: an image, or, for a texture that reads the
    // guest bytes themselves, a buffer. The heap is asked once this dispatch is prepared, so it holds what this dispatch reads;
    // what it let go of since the group began counts too, for the readers in front.
    private OverlapCause HeapCause()
    {
        if (_recordHeapArrays == 0 && _groupHeapArrays == 0)
        {
            return OverlapCause.None;
        }

        if (HeapTextures is not { } heap)
        {
            return OverlapCause.HeapReadAfterWrite;
        }

        var inPlace = heap.HoldsInPlace(_groupHeapSince);
        if (_recordHeapArrays != 0)
        {
            for (var index = 0; index < _groupImageWritten.Count; index++)
            {
                if ((_recordOutputs == 0 || _groupImageWritten.TagAt(index) != _recordOutputs) &&
                    heap.Meets(_recordHeapArrays, _groupImageWritten[index], _groupHeapSince))
                {
                    return OverlapCause.HeapReadAfterWrite;
                }
            }

            if (inPlace)
            {
                // A group only gains spans: those found apart from the arrays stay so until a texture in place comes or goes.
                var changes = heap.InPlaceChanges;
                if (changes != _groupInPlaceChanges || (_recordHeapArrays & ~_groupInPlaceArrays) != 0)
                {
                    (_groupInPlaceApart, _groupInPlaceArrays, _groupInPlaceChanges) = (0, _recordHeapArrays, changes);
                }

                for (; _groupInPlaceApart < _groupWritten.Count; _groupInPlaceApart++)
                {
                    var written = _groupWritten[_groupInPlaceApart];
                    if (!heap.MeetsInPlace(_groupInPlaceArrays, written, _groupHeapSince))
                    {
                        continue;
                    }

                    if (_groupInPlaceArrays == _recordHeapArrays || heap.MeetsInPlace(_recordHeapArrays, written, _groupHeapSince))
                    {
                        return OverlapCause.HeapReadAfterWrite;
                    }

                    // Only an array this dispatch does not read lies over it.
                    _groupInPlaceArrays = _recordHeapArrays;
                }
            }

            if (_groupWroteImages && (_groupImagesUnresolved || !OverlapImageSpans))
            {
                return OverlapCause.HeapReadAfterWrite;
            }
        }

        if (_groupHeapArrays != 0)
        {
            if (!_groupHeapReaders.AreAll(_recordOutputs))
            {
                foreach (var span in _recordImageWritten)
                {
                    if (heap.Meets(_groupHeapArrays, span, _groupHeapSince))
                    {
                        return OverlapCause.HeapWriteAfterRead;
                    }
                }
            }

            if (inPlace)
            {
                foreach (var span in _groupRecordWritten)
                {
                    if (heap.MeetsInPlace(_groupHeapArrays, span, _groupHeapSince))
                    {
                        return OverlapCause.HeapWriteAfterRead;
                    }
                }
            }

            if (_recordWritesImages && (_recordImagesUnresolved || !OverlapImageSpans))
            {
                return OverlapCause.HeapWriteAfterRead;
            }
        }

        return OverlapCause.None;
    }

    // Counts what this dispatch, which stays beside the group, would have been ordered for.
    private void NoteFreed(bool arenas)
    {
        if (_groupEmpty)
        {
            return;
        }

        if (arenas)
        {
            DispatchChainTally.NoteOverlapArena();
        }

        if (_recordAppends && _groupAtomic.Meets(AppendCounters))
        {
            DispatchChainTally.NoteOverlapAppends();
        }

        if (_recordHiddenReads && _groupWritten.Count != 0)
        {
            DispatchChainTally.NoteOverlapHiddenReads();
        }

        var unproven = (_recordUnprovenReads && _groupBufferWriters.Any) || (_groupUnprovenReaders.Any && _groupRecordWritten.Count != 0);
        var sampled = _recordIsStep && StepOutputIsInTheHeap();
        if (_recordIsStep && (unproven || sampled))
        {
            // Beside each other by LiveSwitches.OverlapIndirectStep alone.
            DispatchChainTally.NoteOverlapIndirectStep(sampled);
        }
        else if (unproven || (!_recordIsStep && _recordOutputs != 0 && (_recordHeapArrays | _groupHeapArrays) != 0 && _groupHeapReaders.AreAll(_recordOutputs)))
        {
            // Beside each other by LiveSwitches.OverlapSameOutputs.
            DispatchChainTally.NoteOverlapSameOutputs();
        }
        else if ((_recordHeapArrays | _groupHeapArrays) != 0)
        {
            DispatchChainTally.NoteOverlapHeapApart();
        }
        else if (_recordUnprovenReads || _groupUnprovenReaders.Any)
        {
            DispatchChainTally.NoteOverlapReadsApart();
        }
    }

    // Whether a texture this dispatch or the ones before it can reach through the heap lies over an image their step writes: the
    // one known read the rule leaves out (HeapCause). Such an output is in the heap for the pass behind the step; a program of
    // the step itself that sampled it would read what the others are writing.
    private bool StepOutputIsInTheHeap()
    {
        var arrays = _recordHeapArrays | _groupHeapArrays;
        if (arrays == 0 || HeapTextures is null || !_groupImageWritten.HoldsTag(_recordOutputs))
        {
            return false;
        }

        // The programs of a step write the same images, so this one's stand for those of all before it: the group has them once
        // for each of its programs.
        foreach (var span in _recordImageWritten)
        {
            if (HeapTextures.Meets(arrays, span, _groupHeapSince))
            {
                return true;
            }
        }

        return false;
    }

    // DispatchChainTally.TracesOverlaps: what this dispatch was ordered for, and the first pair of spans that shows it.
    private void TraceOrdered(OverlapCause cause, UnknownAccess unknownBy)
    {
        var (span, other, program) = cause switch
        {
            OverlapCause.Unknown => (default, default, unknownBy == UnknownAccess.Before ? _groupUnknownProgram
                : unknownBy == UnknownAccess.ReadsBefore ? _groupUnprovenProgram
                : _groupWritten.Count != 0 ? _groupWritten.ProgramAt(0) : 0),
            OverlapCause.Indirect => Pair([_recordIndirect], _groupWritten),
            OverlapCause.BufferReadAfterWrite or OverlapCause.OtherProgramReadAfterWrite => First(Pair(_groupRecordRead, _groupPlainWritten),
                Pair(_groupRecordRead, _groupAtomic), Pair(_groupRecordAtomic, _groupPlainWritten), Pair(_recordAddressed, _groupWritten)),
            OverlapCause.BufferWriteAfterRead or OverlapCause.OtherProgramWriteAfterRead => First(Pair(_recordPlainWritten, _groupRead),
                Pair(_recordPlainWritten, _groupAtomic), Pair(_groupRecordAtomic, _groupRead), Pair(_groupRecordWritten, _groupAddressed)),
            OverlapCause.BufferWriteAfterWrite => Pair(_recordPlainWritten, _groupPlainWritten),
            OverlapCause.BufferAtomics => Pair(_groupRecordAtomic, _groupAtomic),
            OverlapCause.Image => First(Pair(_recordImageRead, _groupImageWritten), Pair(_recordImageWritten, _groupImageRead)),
            OverlapCause.ImageWriteAfterWrite => Pair(_recordImageWritten, _groupImageWritten),
            OverlapCause.PointerWindowReadAfterWrite => Pair(_recordPointerTails, _groupWritten),
            OverlapCause.PointerWindowWriteAfterRead => Pair(_groupRecordWritten, _groupPointerTails),
            OverlapCause.HeapReadAfterWrite => HeapPair(_recordHeapArrays, _groupImageWritten),
            OverlapCause.HeapWriteAfterRead => (_recordImageWritten.Find(written => HeapTextures?.Meets(_groupHeapArrays, written, _groupHeapSince) == true),
                default, _groupProgram),
            _ => default,
        };
        DispatchChainTally.Trace(FormattableString.Invariant(
            $"cause={cause}{(unknownBy == UnknownAccess.None ? string.Empty : $"/{unknownBy}")} before=0x{program:X16} after=0x{_recordProgram:X16} ") +
            FormattableString.Invariant($"span=0x{span.Address:X}+0x{span.Size:X} other=0x{other.Address:X}+0x{other.Size:X}"));

        static (GuestSpan Span, GuestSpan Other, ulong Program) First(params ReadOnlySpan<(GuestSpan Span, GuestSpan Other, ulong Program)> pairs)
        {
            foreach (var pair in pairs)
            {
                if (pair.Span.Size != 0)
                {
                    return pair;
                }
            }

            return default;
        }

        static (GuestSpan Span, GuestSpan Other, ulong Program) Pair(List<GuestSpan> spans, OverlapSpans group)
        {
            foreach (var span in spans)
            {
                if (group.Find(span, 0) is var index and >= 0)
                {
                    return (span, group[index], group.ProgramAt(index));
                }
            }

            return default;
        }

        (GuestSpan Span, GuestSpan Other, ulong Program) HeapPair(uint arrays, OverlapSpans written)
        {
            for (var index = 0; index < written.Count; index++)
            {
                if (HeapTextures?.Meets(arrays, written[index], _groupHeapSince) == true)
                {
                    return (default, written[index], written.ProgramAt(index));
                }
            }

            return default;
        }
    }

    // LiveSwitches.OverlapSharedArena: a V# often spans an arena many dispatches share, each taking its own part at an offset the
    // shader reads from a record, so all of them read and write one and the same span. A reader of such a span that also
    // writes it, beside another writer of it, is taken for a job of the same step.
    internal const ulong ArenaBytes = 1 << 20;
    private const ulong ArenaTag = 1;

    private bool ReadsMeetWritten(ref bool arenas)
    {
        foreach (var read in _groupRecordRead)
        {
            for (var index = _groupPlainWritten.Find(read, 0); index >= 0; index = _groupPlainWritten.Find(read, index + 1))
            {
                if (_groupPlainWritten[index] != read || !_recordArenas.Contains(read))
                {
                    return true;
                }

                arenas = true;
            }
        }

        return false;
    }

    private bool WritesMeetRead(ref bool arenas)
    {
        foreach (var written in _recordPlainWritten)
        {
            for (var index = _groupRead.Find(written, 0); index >= 0; index = _groupRead.Find(written, index + 1))
            {
                if (_groupRead.TagAt(index) != ArenaTag || _groupRead[index] != written)
                {
                    return true;
                }

                arenas = true;
            }
        }

        return false;
    }

    // Two images meet only where their data does; one whose data is not resolved meets every other. Images both sides only
    // write meet as two buffer writes do (OverlapWritesApart).
    private OverlapCause ImageCause() =>
        !OverlapImageSpans || _recordImagesUnresolved || _groupImagesUnresolved ? OverlapCause.ImageUnresolved
        : ImagesReadAndWritten() ? OverlapCause.Image
        : !OverlapWritesApart && _groupImageWritten.Meets(_recordImageWritten) ? OverlapCause.ImageWriteAfterWrite
        : OverlapCause.None;

    // Whether one side reads an image the other writes. Not so, with LiveSwitches.OverlapStepInPlace, between the programs of one
    // indirect step: their step (StepOutputs) names what each reads of its own outputs, so where one of them reads an image
    // the row writes, all of them do. A renderer that lights its tiles by class runs a program per class like that, each
    // reading back what it adds to, and with one that only writes, or only reads, the step is another and the order stays.
    // Not for two dispatches of one program: a program that runs again over the images it reads and writes is a pass that needs
    // the one before (the levels of a mip chain, a filter that reads the texels around its own), not another class.
    private bool ImagesReadAndWritten()
    {
        if (!_recordIsStep || LiveSwitches.OverlapStepInPlace.Value == 0)
        {
            return _groupImageWritten.Meets(_recordImageRead) || _groupImageRead.Meets(_recordImageWritten);
        }

        return _groupImageWritten.MeetsOtherTagOrOwnProgram(_recordImageRead, _recordOutputs, _recordProgram) ||
            _groupImageRead.MeetsOtherTagOrOwnProgram(_recordImageWritten, _recordOutputs, _recordProgram);
    }

    // SHARPEMU_DISPATCH_OVERLAP_SAME_PROGRAM (live, on by default): whether this dispatch only repeats what the group runs. What
    // the checks of KeepsOverlap guard against is a dependency the console's timing hides, a short producer that is done
    // before its consumer starts. Repeats of one program take the same time each, so on the console the next one starts
    // while the one before still runs, and a guest that needed their order would have had to ask for it. That holds
    // whether their accesses are known or not, and a game whose buffers come from descriptor tables read in the shader
    // (one title) has few known ones. Shared data the host keeps in memory (but for appends to its counters), and arguments the
    // group may have written, are the emulator's to order.
    private bool RepeatsTheGroupsProgram() =>
        _recordProgram != 0 && _recordProgram == _groupProgram && _recordUnknown != UnknownAccess.SharedData &&
        (_recordIndirect.Size == 0 || (!_groupUnknown && !_groupWritten.Meets(_recordIndirect)));

    /// <summary>A dispatch recorded without the mark whose own ordering the host decides: kept in the group, never ending it.</summary>
    public void JoinOverlapGroup() => AddToGroup();

    // SHARPEMU_DISPATCH_OVERLAP_BUFFERS_APART (live, on by default). It includes the two finer rules below: with either of
    // them off, every buffer access is compared as before.
    private static bool BuffersApart => LiveSwitches.OverlapBuffersApart.Value != 0 && OverlapWritesApart && OverlapAtomicsApart;

    internal static bool OverlapHazardsChecked
    {
        get => LiveSwitches.OverlapHazards.Value != 0;
        set => LiveSwitches.OverlapHazards.SetNow(value ? 1 : 0);
    }

    // SHARPEMU_DISPATCH_OVERLAP_IMAGE_SPANS (on by default, =0 off): an image read or written beside one written meets it
    // only where their data meets (the span the request builders resolve, as RenderExecutor.MarkStageWrites marks for a
    // storage image); off, any image a dispatch writes meets every image another one beside it uses, which orders most
    // marked dispatches of a frame that writes images (Demon's Souls: ~290 of ~640 per frame).
    // SHARPEMU_DISPATCH_OVERLAP_WRITES_APART (on by default, =0 off): a marked dispatch whose buffers meet the group's only
    // where both write (no read on either side of the shared bytes) stays beside it; off, it is ordered after it.
    internal static bool OverlapWritesApart { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_DISPATCH_OVERLAP_WRITES_APART") != "0";

    // SHARPEMU_DISPATCH_OVERLAP_ATOMICS_APART (on by default, =0 off): a marked dispatch whose buffers meet the group's
    // only where both sides access buffers solely through atomics stays beside it; off, it is ordered after it.
    internal static bool OverlapAtomicsApart { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_DISPATCH_OVERLAP_ATOMICS_APART") != "0";

    internal static bool OverlapImageSpans { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_DISPATCH_OVERLAP_IMAGE_SPANS") != "0";

    private void ResetGroup()
    {
        _groupTouched.Clear();
        _groupWritten.Clear();
        _groupRead.Clear();
        _groupPlainWritten.Clear();
        _groupAtomic.Clear();
        _groupAddressed.Clear();
        _groupAddressedWritten.Clear();
        _groupPointerTails.Clear();
        _groupUnknown = false;
        _groupReadImages = false;
        _groupWroteImages = false;
        _groupIndirect = false;
        _groupImageRead.Clear();
        _groupImageWritten.Clear();
        _groupImagesUnresolved = false;
        _groupProgram = 0;
        _groupEmpty = true;
        _groupHeapArrays = 0;
        _groupInPlaceApart = 0;
        _groupInPlaceArrays = 0;
        _groupBufferWriters = default;
        _groupHeapReaders = default;
        _groupUnprovenReaders = default;
        _groupUnknownProgram = 0;
        _groupUnprovenProgram = 0;
        ResetFollowedGroup();
    }

    private void AddToGroup()
    {
        if (_groupEmpty)
        {
            _groupHeapSince = HeapTextures?.Removals ?? 0;
        }

        _groupProgram = _groupEmpty || _groupProgram == _recordProgram ? _recordProgram : 0;
        _groupEmpty = false;
        _groupTouched.Add(_groupRecordTouched, 0);
        _groupWritten.Add(_groupRecordWritten, _recordProgram, _recordOutputs);
        foreach (var span in _groupRecordRead)
        {
            _groupRead.Add(span, _recordProgram, _recordArenas.Count != 0 && _recordArenas.Contains(span) ? ArenaTag : 0);
        }

        _groupPlainWritten.Add(_recordPlainWritten, _recordProgram);
        _groupAtomic.Add(_groupRecordAtomic, _recordProgram);
        _groupAddressed.Add(_recordAddressed, 0);
        _groupAddressedWritten.Add(_recordAddressedWritten, 0);
        _groupPointerTails.Add(_recordPointerTails, _recordProgram, _recordOutputs);
        AddFollowedToGroup();
        _groupReadImages |= _recordReadsImages;
        _groupWroteImages |= _recordWritesImages;
        _groupIndirect |= _recordIndirect.Size != 0;
        _groupImageRead.Add(_recordImageRead, _recordProgram, _recordOutputs);
        _groupImageWritten.Add(_recordImageWritten, _recordProgram, _recordOutputs);
        _groupImagesUnresolved |= _recordImagesUnresolved;
        if (_groupRecordUnknown)
        {
            _groupUnknown = true;
            _groupUnknownProgram = _recordProgram;
        }

        if (_groupRecordWritten.Count != 0)
        {
            _groupBufferWriters.Add(_recordOutputs);
        }

        if (_recordHeapArrays != 0)
        {
            _groupHeapArrays |= _recordHeapArrays;
            _groupHeapReaders.Add(_recordOutputs);
        }

        if (_recordUnprovenReads)
        {
            _groupUnprovenReaders.Add(_recordOutputs);
            _groupUnprovenProgram = _recordProgram;
        }
    }

    // What some dispatches of the group write, while all of them write the same (_recordOutputs).
    private struct OutputsOf
    {
        private bool _mixed;
        private ulong _outputs;

        public bool Any { get; private set; }

        public void Add(ulong outputs)
        {
            _mixed |= outputs == 0 || (Any && _outputs != outputs);
            _outputs = outputs;
            Any = true;
        }

        // Whether each of them, if there is any, writes exactly what a dispatch with these outputs does.
        public readonly bool AreAll(ulong outputs) => !Any || (!_mixed && outputs != 0 && _outputs == outputs);
    }

    public bool NeedsHazardBarrier(ResolvedDispatch record, in ShaderStageResources stage, long promotions, bool argumentsGuarded = false)
    {
        _recordArgumentsGuarded = argumentsGuarded;
        if (_open && promotions != _promotions)
        {
            Reset();
        }

        _guestSynced |= _open && record.GuestSyncs != _guestSyncs;
        _guestSyncs = record.GuestSyncs;
        // A dropped barrier is only followed by a guest wait or release here: none is dropped behind one in its segment.
        var orderAcrossGuestSync = _guestSynced && _dropped;
        if (orderAcrossGuestSync)
        {
            _dropped = false;
            _unordered.Clear();
        }

        Collect(record, in stage);
        if (!_open)
        {
            DispatchChainTally.Count(record.HasStorageWrites ? ChainDecision.Start : ChainDecision.Open);
            return record.HasStorageWrites;
        }

        var images = (_recordReadsImages && _wroteImages) || (_recordWritesImages && (_wroteImages || _readImages));
        if (_conservative || _recordConservative || _read.Count > MaxSpans || _written.Count > MaxSpans || _atomic.Count > MaxSpans)
        {
            return EndSegment(ChainDecision.Conservative, images);
        }

        // An atomic access against a plain one is ordered like any other read and write.
        var readAfterWrite = Overlaps(_recordRead, _written) || Overlaps(_recordRead, _atomic) || Overlaps(_recordAtomic, _written);
        var writeAfterRead = Overlaps(_recordWritten, _read) || Overlaps(_recordWritten, _atomic) || Overlaps(_recordAtomic, _read);
        if (!images && !readAfterWrite && !writeAfterRead)
        {
            if (!Overlaps(_recordWritten, _written) && !Overlaps(_recordAtomic, _atomic))
            {
                return NoSegmentEnd(ChainDecision.Skipped, orderAcrossGuestSync);
            }

            // A program without a hash is never "the same program".
            if (SameProgramWrites && _oneProgram && _recordProgram != 0 && _recordProgram == _program)
            {
                return NoSegmentEnd(ChainDecision.SameProgramWrites, orderAcrossGuestSync);
            }
        }

        return EndSegment(ChainDecision.Overlap, images);
    }

    // The rule before takes no barrier here. The barrier taken for a guest wait orders every dispatch in front of it, so
    // the next barrier of the segment may be dropped again.
    private bool NoSegmentEnd(ChainDecision decision, bool orderAcrossGuestSync)
    {
        if (orderAcrossGuestSync)
        {
            _guestSynced = false;
        }

        DispatchChainTally.Count(orderAcrossGuestSync ? ChainDecision.Overlap : decision);
        return orderAcrossGuestSync;
    }

    private bool EndSegment(ChainDecision decision, bool images)
    {
        var keep = _guestSynced || _unknownAccesses || _recordUnknownAccesses || images || _indirect || _unordered.Count > MaxSpans ||
            Overlaps(_recordArguments, _written) || Overlaps(_recordArguments, _atomic) || Overlaps(_recordArguments, _unordered);
        _dropped = !keep;
        if (keep)
        {
            _unordered.Clear();
        }
        else
        {
            AddMerged(_unordered, _written);
            AddMerged(_unordered, _atomic);
        }

        DispatchChainTally.Count(keep ? decision : ChainDecision.Skipped);
        var (readImages, wroteImages) = (_readImages && !keep, _wroteImages && !keep);
        EndSegment();
        _readImages = readImages;
        _wroteImages = wroteImages;
        return keep;
    }

    public bool HoldsGuardedArguments(ulong address, ulong size)
    {
        if (_unknownSinceGuard)
        {
            return false;
        }

        foreach (var span in _writtenSinceGuard)
        {
            if (span.Address < address + size && address < span.End)
            {
                return false;
            }
        }

        return true;
    }

    public void NoteGuardPass()
    {
        _writtenSinceGuard.Clear();
        _unknownSinceGuard = false;
    }

    private void NoteWritesSinceGuard()
    {
        if (_unknownSinceGuard)
        {
            return;
        }

        AddMerged(_writtenSinceGuard, _recordWritten);
        AddMerged(_writtenSinceGuard, _recordAtomic);
        _unknownSinceGuard = _recordUnknownWrites || _writtenSinceGuard.Count > MaxSpans;
    }

    public void Commit(bool deferred, long promotions)
    {
        NoteWritesSinceGuard();
        if (!deferred)
        {
            Reset();
            return;
        }

        if (!_open)
        {
            _program = _recordProgram;
            _oneProgram = true;
        }
        else if (_recordProgram != _program)
        {
            _oneProgram = false;
        }

        AddMerged(_read, _recordRead);
        AddMerged(_written, _recordWritten);
        AddMerged(_atomic, _recordAtomic);
        _readImages |= _recordReadsImages;
        _wroteImages |= _recordWritesImages;
        _conservative |= _recordConservative;
        _unknownAccesses |= _recordUnknownAccesses;
        _indirect |= _recordArguments.Count != 0 && !_recordArgumentsGuarded;
        _open = true;
        _promotions = promotions;
    }

    private void Reset()
    {
        _dropped = false;
        _unordered.Clear();
        EndSegment();
    }

    private void EndSegment()
    {
        _guestSynced = false;
        _unknownAccesses = false;
        _indirect = false;
        _read.Clear();
        _written.Clear();
        _atomic.Clear();
        _open = false;
        _conservative = false;
        _readImages = false;
        _wroteImages = false;
        _oneProgram = false;
    }

    private void Collect(ResolvedDispatch record, in ShaderStageResources stage)
    {
        _recordRead.Clear();
        _recordWritten.Clear();
        _recordAtomic.Clear();
        _groupRecordTouched.Clear();
        _groupRecordWritten.Clear();
        _groupRecordRead.Clear();
        _recordPlainWritten.Clear();
        _groupRecordAtomic.Clear();
        _recordAddressed.Clear();
        _recordAddressedWritten.Clear();
        _recordPointerTails.Clear();
        _recordWide.Clear();
        _recordAppends = false;
        _recordConservative = false;
        _recordUnknown = UnknownAccess.None;
        _recordReadsImages = false;
        _recordWritesImages = false;
        _recordImageRead.Clear();
        _recordImageWritten.Clear();
        _recordImagesUnresolved = false;
        _recordIndirect = default;
        _groupRecordUnknown = false;
        _recordHeapArrays = 0;
        _recordUnprovenReads = false;
        _recordHiddenReads = false;
        _recordFollowed.Clear();
        _recordFollowKnown = false;
        _recordOutputs = 0;
        _recordReadsOutputs = false;
        _recordWritesRawBuffer = false;
        _recordIsStep = false;
        _recordUnknownWrites = false;
        _recordArenas.Clear();
        _recordProgram = 0;
        _recordArguments.Clear();
        _recordUnknownAccesses = false;
        if (stage.Program is not { } program)
        {
            NoteUnknown(UnknownAccess.Calls, unknownAccesses: true);
            return;
        }

        _recordProgram = program.Hash;
        var resources = stage.Resources;
        // LiveSwitches.OverlapHeap: a read of a place not known here is only that, a read.
        // Not of a program that stores by address, unless evaluated tables name every buffer it can store to: an unknown read
        // is then all that says it has accesses missing here.
        var readsApart = LiveSwitches.OverlapHeap.Value != 0 && (!program.WritesDeviceAddresses || program.DeviceWritesOnlyThroughTables);
        // Runtime callees and heap accesses can touch resources outside the snapshot below.
        // Keep their barriers until the chain can account for that complete access set.
        var readsHeap = program.Bindings is { UsesBindlessHeap: true };
        if (program.CallRecordCallees.Count != 0 || readsHeap || stage.CallRecordRanges is { Length: > 0 })
        {
            // The overlap group can: the host knows what the heap holds, and the program's other accesses are in the snapshot.
            // Not those of callees, whose records name what they like.
            if (!readsApart || !readsHeap || HeapTextures is null || program.Bindings!.HeapViewCount == 0 ||
                program.CallRecordCallees.Count != 0 || stage.CallRecordRanges is { Length: > 0 })
            {
                NoteUnknown(readsHeap ? UnknownAccess.Heap : UnknownAccess.Calls, unknownAccesses: true);
                return;
            }

            _recordConservative = true;
            _recordUnknownAccesses = true;
            foreach (var arrays in program.HeapImageArrays ?? [uint.MaxValue])
            {
                _recordHeapArrays |= arrays;
            }

            // Pointers, V#s it loads itself and acceleration structures (DeviceAddressRangePlanner.Plan).
            _recordUnprovenReads = program.UsesDeviceAddresses && !program.DeviceAddressReadsBounded;
        }
        else
        {
            _recordHiddenReads = program.LoadsThroughOwnDescriptors;
        }

        // Consecutive dispatches of programs whose LDS is in device memory use the same slots (LocalDataShareSpill).
        var sharesCounters = program.Bindings?.Find(DescriptorBindingKind.GlobalDataShare) is not null;
        if (program.Bindings?.Find(DescriptorBindingKind.LocalDataShareSpill) is not null ||
            (sharesCounters && (LiveSwitches.OverlapAppends.Value == 0 || !OverlapAtomicsApart || !program.OnlyAppendsToGlobalDataShare)))
        {
            NoteUnknown(UnknownAccess.SharedData, unknownAccesses: true);
        }
        else if (sharesCounters)
        {
            // An append adds to its counter as a whole, whatever runs beside it, and gives the slots it took to its own wave
            // alone. Which dispatch gets which is open on the console too when nothing keeps the two apart. So for the group
            // the counters are a buffer both sides access by atomics; whoever reads or takes from them is unknown, as above.
            _recordConservative = true;
            _recordUnknownAccesses = true;
            _recordUnknownWrites = true;
            _recordAppends = true;
            _groupRecordAtomic.Add(AppendCounters);
        }

        var buffers = resources.Buffers;
        for (var index = 0; index < program.Buffers.Length && index < buffers.Length; index++)
        {
            var words = buffers[index];
            if (words.Length < 4)
            {
                continue;
            }

            var descriptor = BufferDescriptorWords.From(words);
            if (descriptor.Address == 0)
            {
                continue;
            }

            if (descriptor.Footprint() is not { } footprint)
            {
                NoteUnknown(UnknownAccess.Records, unknownAccesses: true);
                continue;
            }

            if (footprint == 0)
            {
                // No records: every access is out of range, so loads return zero and stores drop. For the overlap group that is
                // an access of no bytes, not one of unknown bytes: a skinning program that binds such a V# for each stream a
                // mesh does not have was ordered after, and before, every other one.
                _recordConservative = true;
                continue;
            }

            // An atomic binding is its own kind. Otherwise only a buffer the program purely writes is not a read:
            // scalar loads and anything not marked written count as reads.
            var span = new GuestSpan(descriptor.Address, footprint);
            var info = program.Buffers[index];
            if (info.Atomic)
            {
                _recordAtomic.Add(span);
            }
            else
            {
                if (!info.Written || info.Read || info.Scalar)
                {
                    _recordRead.Add(span);
                }

                if (info.Written)
                {
                    _recordWritten.Add(span);
                }
            }

            // The overlap group's view of the same buffer (KeepsOverlap): only a buffer every access of which is an
            // atomic is the group's atomic kind.
            _groupRecordTouched.Add(span);
            if (info.Written)
            {
                _groupRecordWritten.Add(span);
                _recordWritesRawBuffer |= descriptor.Stride == 0;
            }

            if (info.AtomicOnly)
            {
                _groupRecordAtomic.Add(span);
                continue;
            }

            if (info.Written)
            {
                _recordPlainWritten.Add(span);
                _recordReadsOutputs |= info.Read || info.Atomic || info.Scalar;
            }

            // A buffer the shader neither reads nor writes per its info counts as read.
            if (info.Read || info.Atomic || !info.Written)
            {
                _groupRecordRead.Add(span);
            }
        }

        if (LiveSwitches.OverlapSharedArena.Value != 0)
        {
            foreach (var written in _recordPlainWritten)
            {
                if (written.Size >= ArenaBytes && _groupRecordRead.Contains(written))
                {
                    _recordArenas.Add(written);
                }
            }
        }

        var images = resources.Images;
        var shapes = program.Resources?.Info.Images;
        var resolveImages = OverlapHazardsChecked && OverlapImageSpans;
        for (var index = 0; index < program.Images.Length && index < images.Length; index++)
        {
            var words = images[index];
            if (program.Images[index].Class == ImageResourceClass.None || words.Length < 4 || new TextureDescriptorWords(words).BaseAddress == 0)
            {
                continue;
            }

            var written = program.Images[index].Written;
            _recordReadsImages = true;
            if (written)
            {
                _recordWritesImages = true;
            }

            if (!resolveImages)
            {
                continue;
            }

            if (shapes is not null && index < shapes.Count && TryGetImageData(program, shapes[index], words, index, out var data))
            {
                // An image the shader only stores to is not read (ImageResource.Read: loads, samples and atomics).
                if (!written || shapes[index].Read || shapes[index].Atomic)
                {
                    _recordImageRead.Add(data);
                    _recordReadsOutputs |= written;
                }

                if (written)
                {
                    _recordImageWritten.Add(data);
                }
            }
            else if (!readsHeap || shapes is null || index >= shapes.Count)
            {
                _recordImagesUnresolved = true;
            }

            // Else words the request builders make no image of, which the host binds as null (RenderExecutor.TryGetImageData). A
            // program that reads the heap binds the T#s of whole tables, unused ones among them.
        }

        // Device-address ranges always count as reads; written ones as writes too. They are the ranges the host binds: a
        // handle with a run-time offset is the bytes it is proven to read, or its first 16 MiB and the tail behind them.
        var narrowed = DeviceAddressBands.TryNarrow(program, resources, TrackerLayout.SpaceBytes, _addressWindows, _addressBands);
        var ranges = resources.DeviceAddressRanges;
        var rangeCount = narrowed ? _addressBands.Count : ranges.Length;
        var unplaced = false;
        for (var index = 0; index < rangeCount; index++)
        {
            var (range, band) = narrowed ? _addressBands[index] : new DeviceAddressBands.Entry(ranges[index], Band: false);
            if (!range.Planned || range.Size == 0)
            {
                // A read of unknown extent is one more access the guest left unordered; a write may reach indirect arguments.
                if (readsApart && !range.Written)
                {
                    _recordConservative = true;
                    unplaced = true;
                }
                else
                {
                    NoteUnknown(UnknownAccess.Addresses, unknownAccesses: range.Written);
                }

                continue;
            }

            var span = new GuestSpan(range.Base, range.Size);
            _recordRead.Add(span);
            if (!band && DeviceAddressBands.IsWide(in range))
            {
                _recordWide.Add(range);
                continue;
            }

            _groupRecordTouched.Add(span);
            _groupRecordRead.Add(span);
            _recordAddressed.Add(span);
            if (range.Written)
            {
                _recordAddressedWritten.Add(span);
                _recordWritten.Add(span);
                _groupRecordWritten.Add(span);
                _recordPlainWritten.Add(span);
            }

            if (!band && LiveSwitches.OverlapPointerWindow.Value != 0 && DeviceAddressBands.TryGetTail(program, in range, out var tail))
            {
                _recordPointerTails.Add(tail);
            }
        }

        if (program.UsesDeviceAddresses && resources.DeviceAddressRanges.Length == 0)
        {
            if (readsApart)
            {
                _recordConservative = true;
                _recordUnknownAccesses = true;
                unplaced = true;
            }
            else
            {
                NoteUnknown(UnknownAccess.Addresses, unknownAccesses: true);
            }
        }

        // The textures and pointers of a program that reads the heap are not all in its plan's ranges and V#s.
        var followed = false;
        if (unplaced && !_recordUnprovenReads)
        {
            followed = !readsHeap && !_groupRecordUnknown && TryFollowReads(record, in stage);
            _recordUnprovenReads = !followed;
        }

        // A read-only range as wide as the planner's cap stands for a pointer whose offset nothing bounds: it reads anywhere in
        // its window, unless what it reads was found with the rest.
        foreach (var range in _recordWide)
        {
            if (followed && !program.Plan!.DeviceAddressRanges[(int)range.Handle].Bounded)
            {
                continue;
            }

            var span = new GuestSpan(range.Base, range.Size);
            _groupRecordTouched.Add(span);
            _groupRecordRead.Add(span);
            _recordAddressed.Add(span);
            if (LiveSwitches.OverlapPointerWindow.Value != 0 && DeviceAddressBands.TryGetTail(program, in range, out var tail))
            {
                _recordPointerTails.Add(tail);
            }
        }

        if (record.IndirectArgumentsAddress != 0)
        {
            _recordIndirect = new GuestSpan(record.IndirectArgumentsAddress, IndirectArgumentBytes);
            _recordRead.Add(_recordIndirect);
            _groupRecordTouched.Add(_recordIndirect);
            _groupRecordRead.Add(_recordIndirect);
            _recordAddressed.Add(_recordIndirect);
            _recordArguments.Add(_recordIndirect);
        }

        if (!_recordReadsOutputs && !_recordImagesUnresolved && _recordAddressedWritten.Count == 0 && !_groupRecordUnknown)
        {
            if (LiveSwitches.OverlapSameOutputs.Value != 0 && _recordImageWritten.Count != 0)
            {
                _recordOutputs = OutputsHash();
            }
            else if (LiveSwitches.OverlapIndirectStep.Value != 0)
            {
                _recordOutputs = StepOutputs(record.IndirectArgumentsAddress);
                _recordIsStep = _recordOutputs != 0;
            }
        }
    }

    // How far apart the counts of two dispatches of one step may be: the table of a step has a record per program.
    internal const ulong StepTableBytes = 64 << 10;

    // LiveSwitches.OverlapIndirectStep. A renderer that sorts its pixels or rays by material counts each material's work in
    // one table and launches a program per material from it, with nothing between them: they fill the same arrays, each the
    // elements of its own work items. Such programs read their geometry through pointers, which nothing here can bound, so
    // every one of them was ordered after the one before; and each takes as long as its longest thread, whatever its
    // group count, so a row of 64 cost the sum of 64 latencies.
    // The console runs the row side by side, and no timing there can hide an order between them (DispatchChain.KeepsOverlap):
    // they are of one length and store at their end.
    // Told apart from a chain of steps by all of this: the counts come from one small table, which the row does not write (a
    // dispatch whose counts the group wrote is ordered for them); each writes exactly the same outputs; none reads one of
    // them through a descriptor; and every buffer among them is an array of its own (a V# with a stride), not a span of
    // an arena that may hold a step's input beside its output. Another table or another set of outputs is another step.
    private ulong StepOutputs(ulong arguments)
    {
        if (arguments == 0 || _recordWritesRawBuffer || (_recordImageWritten.Count == 0 && _groupRecordWritten.Count == 0))
        {
            return 0;
        }

        var outputs = OutputsHash();
        foreach (var read in _recordImageRead)
        {
            foreach (var written in _recordImageWritten)
            {
                if (read.Address < written.End && written.Address < read.End)
                {
                    outputs += MixOutput(read, 3);
                    break;
                }
            }
        }

        var distance = arguments > _stepArguments ? arguments - _stepArguments : _stepArguments - arguments;
        if (outputs != _stepOutputs || distance > StepTableBytes)
        {
            _step++;
        }

        _stepOutputs = outputs;
        _stepArguments = arguments;
        var step = (outputs ^ (_step * 0x9E37_79B9_7F4A_7C15)) * 0xD6E8_FEB8_6659_FD93;
        return step == 0 ? 1 : step;
    }

    // What the dispatch writes, in any order (LiveSwitches.OverlapSameOutputs, StepOutputs). A dispatch that needs a result of one before it
    // reads that result; it does not write the same images and buffers over it as well. Dispatches that write one and the same
    // set of them are alternatives of one step, each with its own pixels (one program per material). An image has to be among
    // them: a buffer V# can span an arena that holds a step's input beside its output.
    private ulong OutputsHash()
    {
        var hash = 0ul;
        foreach (var span in _recordImageWritten)
        {
            hash += MixOutput(span, 1);
        }

        foreach (var span in _groupRecordWritten)
        {
            hash += MixOutput(span, 2);
        }

        return hash == 0 ? 1 : hash;
    }

    private static ulong MixOutput(GuestSpan span, ulong kind)
    {
        var value = (span.Address * 0x9E37_79B9_7F4A_7C15) ^ ((span.Size + kind) * 0xC2B2_AE3D_27D4_EB4F);
        value ^= value >> 29;
        value *= 0xBF58_476D_1CE4_E5B9;
        return value ^ (value >> 32);
    }

    // An access that may be anywhere, or one only an order keeps whole: this dispatch and the next one keep their barriers.
    private void NoteUnknown(UnknownAccess by, bool unknownAccesses)
    {
        _recordConservative = true;
        _groupRecordUnknown = true;
        _recordUnknown = by;
        _recordUnknownAccesses |= unknownAccesses;
        _recordUnknownWrites |= unknownAccesses;
    }

    // RenderExecutor.TryGetImageData, kept by the T#'s words and the shader's view of it: the materials of a pass bind the same
    // T#s hundreds of times.
    private struct ImageData
    {
        public UInt128 Low;
        public UInt128 High;
        public ShaderImageShape Shape;
        public ulong Domain;
        public GuestSpan Data;
        public int Length;
        public bool Covers;
    }

    private readonly ImageData[] _imageData = new ImageData[2048];

    private bool TryGetImageData(ShaderProgramInfo program, ImageResource image, uint[] words, int index, out GuestSpan data)
    {
        Span<uint> padded = stackalloc uint[8];
        words.AsSpan(0, Math.Min(words.Length, 8)).CopyTo(padded);
        var halves = MemoryMarshal.Cast<uint, UInt128>(padded);
        var shape = ImageRequestBuilders.ShapeOf(image);
        var domain = program.Frontend?.CacheDomain ?? 0;
        var hash = (((ulong)padded[1] << 32) | padded[0]) * 0x9E37_79B9_7F4A_7C15 ^ (((ulong)padded[3] << 32) | padded[2]) * 0xC2B2_AE3D_27D4_EB4F;
        ref var known = ref _imageData[(int)(hash >> 53)];
        if (known.Length != words.Length || known.Low != halves[0] || known.High != halves[1] || known.Domain != domain || known.Shape != shape)
        {
            var covers = RenderExecutor.TryGetImageData(program, image, words, index, out var span);
            known = new ImageData
            {
                Low = halves[0],
                High = halves[1],
                Shape = shape,
                Domain = domain,
                Data = span,
                Length = words.Length,
                Covers = covers,
            };
        }

        data = known.Data;
        return known.Covers;
    }

    // Adds the spans, widening an overlapping or adjacent one instead of growing the list, so a long run of dispatches
    // over the same or neighbouring bytes keeps a short list.
    private static void AddMerged(List<GuestSpan> target, List<GuestSpan> spans)
    {
        foreach (var span in spans)
        {
            var merged = false;
            for (var index = 0; index < target.Count; index++)
            {
                var existing = target[index];
                if (span.Address <= existing.End && existing.Address <= span.End)
                {
                    var begin = Math.Min(span.Address, existing.Address);
                    target[index] = new GuestSpan(begin, Math.Max(span.End, existing.End) - begin);
                    merged = true;
                    break;
                }
            }

            if (!merged)
            {
                target.Add(span);
            }
        }
    }

    private static bool Overlaps(GuestSpan span, List<GuestSpan> right)
    {
        foreach (var other in right)
        {
            if (span.Address < other.End && other.Address < span.End)
            {
                return true;
            }
        }

        return false;
    }

    private static bool Overlaps(List<GuestSpan> left, List<GuestSpan> right)
    {
        foreach (var span in left)
        {
            foreach (var other in right)
            {
                if (span.Address < other.End && other.Address < span.End)
                {
                    return true;
                }
            }
        }

        return false;
    }
}

internal enum OverlapCause
{
    None,
    Unknown,
    Indirect,
    BufferReadAfterWrite,
    BufferWriteAfterRead,
    BufferWriteAfterWrite,
    BufferAtomics,
    PointerWindowReadAfterWrite,
    PointerWindowWriteAfterRead,
    Image,
    ImageWriteAfterWrite,
    ImageUnresolved,
    OtherProgramReadAfterWrite,
    OtherProgramWriteAfterRead,
    // A texture of the bindless heap over what an earlier dispatch wrote, or over what this one writes.
    HeapReadAfterWrite,
    HeapWriteAfterRead,
    Count,
}

// What keeps a dispatch's accesses from being known (OverlapCause.Unknown).
internal enum UnknownAccess
{
    None,
    // Its own: a bindless heap view, a run-time callee, shared data in memory, a buffer of unbounded size, an address range
    // that is not planned.
    Heap,
    Calls,
    SharedData,
    Records,
    Addresses,
    // Those of a dispatch before it in the group.
    Before,
    // Its reads of unknown places against the group's buffer writes, and the group's against its own (LiveSwitches.OverlapHeap).
    Reads,
    ReadsBefore,
    // The group reached MaxSpans.
    Spans,
    Count,
}

public enum ChainDecision
{
    Open,
    Start,
    Skipped,
    Overlap,
    Conservative,
    SameProgramWrites,
    Count,
}

// What DispatchChain decided, counted while the render phase profile runs; the GPU backends'
// sync reports take it (TakeReport).
public static class DispatchChainTally
{
    private static readonly long[] _decisions = new long[(int)ChainDecision.Count];

    public static void Count(ChainDecision decision)
    {
        if (VideoOut.RenderPhaseProfile.Enabled)
        {
            Interlocked.Increment(ref _decisions[(int)decision]);
        }
    }

    private static long _overlapsOrderedHazard;
    private static long _overlapsOrderedUnknown;
    private static readonly long[] _overlapCauses = new long[(int)OverlapCause.Count];
    private static long _overlapImagesApart;
    private static long _overlapWritesApart;
    private static long _overlapAtomicsApart;
    private static long _overlapSameProgram;

    private static long _overlapHeapApart;
    private static long _overlapReadsApart;
    private static long _overlapSameOutputs;
    private static long _overlapIndirectStep;
    private static long _overlapIndirectStepInHeap;
    private static long _overlapArena;
    private static long _overlapHiddenReads;

    /// <summary>A marked dispatch kept beside the group although one of them reads the bindless heap: nothing the other side
    /// writes is under its textures.</summary>
    internal static void NoteOverlapHeapApart() => Interlocked.Increment(ref _overlapHeapApart);

    /// <summary>A marked dispatch kept beside the group although one of them reads buffers at unknown places: the other side
    /// writes none.</summary>
    internal static void NoteOverlapReadsApart() => Interlocked.Increment(ref _overlapReadsApart);

    /// <summary>A marked dispatch kept beside the group because both write the same outputs, whatever they read.</summary>
    internal static void NoteOverlapSameOutputs() => Interlocked.Increment(ref _overlapSameOutputs);

    /// <summary>A marked dispatch kept beside the group because all of it that it could meet is of its own indirect step;
    /// and whether a heap texture it can sample lies over an image of that step.</summary>
    internal static void NoteOverlapIndirectStep(bool inHeap)
    {
        Interlocked.Increment(ref _overlapIndirectStep);
        if (inHeap)
        {
            Interlocked.Increment(ref _overlapIndirectStepInHeap);
        }
    }

    /// <summary>A marked dispatch kept beside the group because both work in one and the same arena.</summary>
    internal static void NoteOverlapArena() => Interlocked.Increment(ref _overlapArena);

    private static long _overlapAppends;

    /// <summary>A marked dispatch kept beside the group although both append to counters of the global data share.</summary>
    internal static void NoteOverlapAppends() => Interlocked.Increment(ref _overlapAppends);

    /// <summary>A marked dispatch kept beside buffer writes of another program although it reads through V#s it loads itself,
    /// which no check compares.</summary>
    internal static void NoteOverlapHiddenReads() => Interlocked.Increment(ref _overlapHiddenReads);

    // SHARPEMU_TRACE_DISPATCH_OVERLAP=1: which pairs of dispatches were ordered and over what, the most frequent first, with
    // every overlap report.
    internal static bool TracesOverlaps { get; set; } = Environment.GetEnvironmentVariable("SHARPEMU_TRACE_DISPATCH_OVERLAP") == "1";
    private const int TracedPairs = 40;
    private const int MaxTracedPairs = 4096;
    private static readonly Dictionary<string, int> _ordered = [];

    internal static void Trace(string pair)
    {
        lock (_ordered)
        {
            if (_ordered.Count < MaxTracedPairs || _ordered.ContainsKey(pair))
            {
                _ordered[pair] = _ordered.GetValueOrDefault(pair) + 1;
            }
        }
    }

    internal static string TakeTrace()
    {
        lock (_ordered)
        {
            var lines = _ordered.OrderByDescending(static pair => pair.Value).Take(TracedPairs)
                .Select(static pair => $"[GPU][OVERLAP] {pair.Value} {pair.Key}");
            var text = string.Join(Environment.NewLine, lines);
            _ordered.Clear();
            return text;
        }
    }

    /// <summary>A marked dispatch kept beside the group because all of it runs its own program.</summary>
    internal static void NoteOverlapSameProgram() => Interlocked.Increment(ref _overlapSameProgram);

    /// <summary>A marked dispatch kept beside the group although both access the same bytes, each solely by atomics.</summary>
    internal static void NoteOverlapAtomicsApart() => Interlocked.Increment(ref _overlapAtomicsApart);

    /// <summary>A marked dispatch kept beside the group although both write the same buffer bytes, neither reading them.</summary>
    internal static void NoteOverlapWritesApart() => Interlocked.Increment(ref _overlapWritesApart);

    /// <summary>Overlap-marked dispatches ordered after the ones before them (DispatchChain.KeepsOverlap), always counted.</summary>
    public static void NoteOverlapOrdered(bool unknown) =>
        Interlocked.Increment(ref unknown ? ref _overlapsOrderedUnknown : ref _overlapsOrderedHazard);

    private static readonly long[] _overlapUnknown = new long[(int)UnknownAccess.Count];

    internal static void NoteOverlapUnknown(UnknownAccess access) => Interlocked.Increment(ref _overlapUnknown[(int)access]);

    private static long TakeUnknown(UnknownAccess access) => Interlocked.Exchange(ref _overlapUnknown[(int)access], 0);

    internal static void NoteOverlapOrdered(OverlapCause cause)
    {
        NoteOverlapOrdered(cause == OverlapCause.Unknown);
        Interlocked.Increment(ref _overlapCauses[(int)cause]);
    }

    /// <summary>A marked dispatch kept beside the group although both use images, their data apart.</summary>
    internal static void NoteOverlapImagesApart() => Interlocked.Increment(ref _overlapImagesApart);

    /// <summary>Overlap-marked dispatches ordered for a shared range (Hazard) or for accesses not all known (Unknown).</summary>
    public static (long Hazard, long Unknown) OverlapsOrdered =>
        (Interlocked.Read(ref _overlapsOrderedHazard), Interlocked.Read(ref _overlapsOrderedUnknown));

    /// <summary>The overlap orderings since the last call, for a backend's report line.</summary>
    public static string TakeOverlapReport()
    {
        if (TracesOverlaps && TakeTrace() is { Length: > 0 } trace)
        {
            Console.Error.WriteLine(trace);
        }

        return TakeOverlapCounts();
    }

    private static long _followedReads;
    private static long _followsRefused;
    private static long _followedBytes;
    private static long _followedTicks;
    private static long _followsApart;
    private static long _followsMeet;
    private static long _followsChanged;
    private static long _followsLooked;
    private static long _followsDropped;
    private static int _followChangesTold;

    /// <summary>With verify: followed dispatches whose words were all compared after they had run, and ones that were not.</summary>
    internal static void NoteFollowAudits(int looked, int dropped)
    {
        Interlocked.Add(ref _followsLooked, looked);
        Interlocked.Add(ref _followsDropped, dropped);
    }

    /// <summary>The unplaced reads of one dispatch were followed, or could not be (DispatchChain.TryFollowReads).</summary>
    internal static void NoteFollowedReads(bool known, int bytes, long ticks)
    {
        Interlocked.Increment(ref known ? ref _followedReads : ref _followsRefused);
        Interlocked.Add(ref _followedBytes, bytes);
        Interlocked.Add(ref _followedTicks, ticks);
    }

    /// <summary>With verify: an order given for unknown reads that the followed ones would have dropped, or kept.</summary>
    internal static void NoteFollowVerdict(bool apart) => Interlocked.Increment(ref apart ? ref _followsApart : ref _followsMeet);

    /// <summary>With verify: a word a dispatch's reads were followed through was another one once the dispatch had run.</summary>
    internal static void NoteFollowChanged(ulong program, ulong address, uint word, uint now)
    {
        Interlocked.Increment(ref _followsChanged);
        if (Interlocked.Increment(ref _followChangesTold) <= 16)
        {
            Console.Error.WriteLine(FormattableString.Invariant(
                $"[GPU][OVERLAP] followed word changed: program=0x{program:X16} address=0x{address:X} recorded=0x{word:X8} now=0x{now:X8}"));
        }
    }

    private static string TakeFollowedReads() =>
        FormattableString.Invariant($" followed_reads=[resolved:{Interlocked.Exchange(ref _followedReads, 0)},refused:{Interlocked.Exchange(ref _followsRefused, 0)},") +
        FormattableString.Invariant($"bytes:{Interlocked.Exchange(ref _followedBytes, 0)},us:{Interlocked.Exchange(ref _followedTicks, 0) * 1_000_000 / System.Diagnostics.Stopwatch.Frequency},") +
        FormattableString.Invariant($"apart:{Interlocked.Exchange(ref _followsApart, 0)},meet:{Interlocked.Exchange(ref _followsMeet, 0)},changed:{Interlocked.Exchange(ref _followsChanged, 0)},") +
        FormattableString.Invariant($"looked:{Interlocked.Exchange(ref _followsLooked, 0)},dropped:{Interlocked.Exchange(ref _followsDropped, 0)}]");

    private static string TakeOverlapCounts() =>
        FormattableString.Invariant($"overlap_ordered=[hazard:{Interlocked.Exchange(ref _overlapsOrderedHazard, 0)},unknown:{Interlocked.Exchange(ref _overlapsOrderedUnknown, 0)}] ") +
        FormattableString.Invariant($"overlap_by=[indirect:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.Indirect], 0)},raw:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.BufferReadAfterWrite], 0)},") +
        FormattableString.Invariant($"war:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.BufferWriteAfterRead], 0)},waw:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.BufferWriteAfterWrite], 0)},") +
        FormattableString.Invariant($"window_raw:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.PointerWindowReadAfterWrite], 0)},window_war:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.PointerWindowWriteAfterRead], 0)},") +
        FormattableString.Invariant($"image:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.Image], 0)},image_waw:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.ImageWriteAfterWrite], 0)},image_unresolved:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.ImageUnresolved], 0)},") +
        FormattableString.Invariant($"images_apart:{Interlocked.Exchange(ref _overlapImagesApart, 0)},writes_apart:{Interlocked.Exchange(ref _overlapWritesApart, 0)},atomics:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.BufferAtomics], 0)},atomics_apart:{Interlocked.Exchange(ref _overlapAtomicsApart, 0)},") +
        FormattableString.Invariant($"program_raw:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.OtherProgramReadAfterWrite], 0)},program_war:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.OtherProgramWriteAfterRead], 0)},same_program:{Interlocked.Exchange(ref _overlapSameProgram, 0)},") +
        FormattableString.Invariant($"heap_raw:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.HeapReadAfterWrite], 0)},heap_war:{Interlocked.Exchange(ref _overlapCauses[(int)OverlapCause.HeapWriteAfterRead], 0)},") +
        FormattableString.Invariant($"heap_apart:{Interlocked.Exchange(ref _overlapHeapApart, 0)},reads_apart:{Interlocked.Exchange(ref _overlapReadsApart, 0)},same_outputs:{Interlocked.Exchange(ref _overlapSameOutputs, 0)},") +
        FormattableString.Invariant($"arena:{Interlocked.Exchange(ref _overlapArena, 0)},hidden_reads:{Interlocked.Exchange(ref _overlapHiddenReads, 0)},") +
        FormattableString.Invariant($"indirect_step:{Interlocked.Exchange(ref _overlapIndirectStep, 0)},indirect_step_heap:{Interlocked.Exchange(ref _overlapIndirectStepInHeap, 0)}] ") +
        FormattableString.Invariant($"unknown_by=[heap:{TakeUnknown(UnknownAccess.Heap)},calls:{TakeUnknown(UnknownAccess.Calls)},shared_data:{TakeUnknown(UnknownAccess.SharedData)},records:{TakeUnknown(UnknownAccess.Records)},") +
        FormattableString.Invariant($"addresses:{TakeUnknown(UnknownAccess.Addresses)},before:{TakeUnknown(UnknownAccess.Before)},spans:{TakeUnknown(UnknownAccess.Spans)},") +
        FormattableString.Invariant($"reads:{TakeUnknown(UnknownAccess.Reads)},reads_before:{TakeUnknown(UnknownAccess.ReadsBefore)}]") +
        TakeFollowedReads() + FormattableString.Invariant($" appends_apart={Interlocked.Exchange(ref _overlapAppends, 0)}");

    public static string TakeReport() =>
        FormattableString.Invariant($"chain_open={Interlocked.Exchange(ref _decisions[(int)ChainDecision.Open], 0)} chain_start={Interlocked.Exchange(ref _decisions[(int)ChainDecision.Start], 0)} ") +
        FormattableString.Invariant($"chain_skipped={Interlocked.Exchange(ref _decisions[(int)ChainDecision.Skipped], 0)} chain_overlap={Interlocked.Exchange(ref _decisions[(int)ChainDecision.Overlap], 0)} chain_conservative={Interlocked.Exchange(ref _decisions[(int)ChainDecision.Conservative], 0)} chain_same_program={Interlocked.Exchange(ref _decisions[(int)ChainDecision.SameProgramWrites], 0)}");
}
