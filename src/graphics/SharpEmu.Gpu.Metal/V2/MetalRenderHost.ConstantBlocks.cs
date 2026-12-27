// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// The constants a guest writes for its draws lie in the arena its programs store to, like its command buffers, but in blocks no
// packet names. Once the stream does not wait for a program that binds the whole arena any more (MetalCommandBlocks), the first
// draw behind it does: resolving its resources reads a word the write record covers, and that wait is for everything the GPU
// was given. (An open-world title: 0.3 such waits a frame of 13 to 32 ms each.)
//
// So the same is done for that memory, with proofs and refusals of its own, since a program that leaves commands alone may
// well make what a draw reads. A block is entered when a program's resource read is about to wait in it and nothing but whole
// bindings is pending over the words. While one of their programs is not trusted the read waits, and the block is compared
// before and after: that is what comes to trust it. Once all are trusted the block belongs to the running submission's constants
// until the submission ends. No other read waits in it then, nor does the look-ahead give up on the draws behind, and it is
// compared when the write has completed, as command memory is.
//
// Being trusted is not enough: a program may leave the constants of one block alone and make an indirect record in the next. So a
// write is left out over pages alone that a wait compared before, every byte of them (ComparedBlocksOnly). A guest fills such
// memory from one end, so a wait compares the blocks behind the one read with it, and they are entered with it. The records lie
// among the constants: a page that was seen to change is waited for, and the others of its block are not.
//
// And only the reads a resolution makes are answered so (MetalHostRead.Program): they are the ones that waited. Who asks for
// another reason, whether an indirect record is final or an upload may be made now, is told of the write.
internal sealed partial class MetalRenderHost
{
    internal const int ConstantsApartOfDraws = 1;
    internal const int ConstantsApartOfAll = 2;

    // Blocks entered with the one that is read, itself included, and compared with it by a wait: 1 MB.
    private const ulong ConstantBlocksAhead = 8;

    // A wider read is a table's or a buffer's, not constants.
    private const ulong MaxConstantReadBytes = 4096;

    private readonly MetalCommandBlocks _constantBlocks;
    private readonly List<(ulong Writer, ulong Bytes, ulong Serial)> _constantBlockWriters = [];
    private readonly List<(ulong Writer, ulong Bytes, ulong Serial)> _constantAheadWriters = [];
    private readonly SortedDictionary<string, long> _constantBlockRefusals = new(StringComparer.Ordinal);

    // Set by the worker with the first block, never cleared: from then on every submission's end is told to it. (One that had
    // ended for the command thread by then leaves its blocks with the queue's next.)
    private bool _constantBlocksEntered;
    private long _constantReadsApart, _constantReadsProving;

    // The programs the waits since the last report were for, and why each of them was not left out.
    private readonly HashSet<ulong> _constantWaitedFor = [];
    private readonly SortedDictionary<string, long> _constantWaitCauses = new(StringComparer.Ordinal);

    /// <summary>Tests: how the blocks compared, and the proofs a program needs.</summary>
    internal MetalCommandBlocks ConstantBlocks => _constantBlocks;

    private MetalCommandBlocks CreateConstantBlocks() => new((address, bytes) => _memory.TryRead(address, bytes))
    {
        Name = ("CONSTANTS-APART", "constant memory"),
        ComparedBlocksOnly = true,
        CountsPages = static () => LiveSwitches.ConstantsApartPages.Value != 0,
        LeftOut = serial => NoteAwaited(serial, _gpuWrites.LastSequence),
    };

    // What this thread reads guest memory for, once it is to be read by the host: resolving a program's resources (or comparing
    // those kept from before with memory), or anything else.
    private static MetalHostRead HostRead =>
        MaterializingShader.Hash != 0 || GuestReadContext.KeptStage is not null ? MetalHostRead.Program : MetalHostRead.Commands;

    // A read is about to wait. True when it is for constants in a block that counts as such from here on; whether it still has to
    // wait is asked again then.
    private bool EnterConstantBlock(ulong address, ulong size)
    {
        var mode = LiveSwitches.ConstantsApart.Value;
        // Resolving a program's resources, or comparing those kept from before with memory: the same words.
        var stage = MaterializingShader.Hash != 0 ? GuestReadContext.ShaderStage : GuestReadContext.KeptStage;
        if (mode == 0 || size is 0 or > MaxConstantReadBytes || stage is null || !_relay.IsGpuQueueThread || _streamQueue < 0 ||
            (mode == ConstantsApartOfDraws && stage == "Compute"))
        {
            if (mode != 0)
            {
                CountRefusal(stage is null ? "Stream" : size > MaxConstantReadBytes ? "Wide" : mode == ConstantsApartOfDraws ? "Dispatch" : "Elsewhere");
            }

            return false;
        }

        if (!_gpuWrites.TryListWholeBindings(address, size, CompletedSerial, _constantBlockWriters))
        {
            CountRefusal(_gpuWrites.ListRefusedBy);
            return false;
        }

        var first = address >> MetalCommandBlocks.Shift;
        var last = (address + size - 1) >> MetalCommandBlocks.Shift;
        for (var block = first; block <= Math.Max(last, first + ConstantBlocksAhead - 1); block++)
        {
            // Command memory has its own rule, and its own programs.
            var start = block << MetalCommandBlocks.Shift;
            if (!_commandBlocks.Holds(start, start + MetalCommandBlocks.BlockBytes))
            {
                _constantBlocks.Enter(_streamQueue, _streamSubmission, start, MetalCommandBlocks.BlockBytes);
            }
            else if (block <= last)
            {
                CountRefusal("Commands");
                return false;
            }
        }

        Volatile.Write(ref _constantBlocksEntered, true);
        return true;

        void CountRefusal(string by) => _constantBlockRefusals[by] = _constantBlockRefusals.GetValueOrDefault(by) + 1;
    }

    // It has to: the programs waited for are judged by what the wait changes in the block, and the blocks behind it by whether
    // it changes anything there. One a small write is pending over as well tells nothing.
    private bool WatchConstantWait(ulong address, ulong size)
    {
        var watched = false;
        var completed = CompletedSerial;
        foreach (var write in _constantBlockWriters)
        {
            _ = _constantWaitedFor.Add(write.Writer);
            var why = _constantBlocks.WhyWaited(write.Writer, address, address + size);
            _constantWaitCauses[why] = _constantWaitCauses.GetValueOrDefault(why) + 1;
            watched |= _constantBlocks.Watch(address, address + size, write.Writer, write.Serial, completed, waits: true);
        }

        var first = address >> MetalCommandBlocks.Shift;
        for (var block = ((address + size - 1) >> MetalCommandBlocks.Shift) + 1; block < first + ConstantBlocksAhead; block++)
        {
            var start = block << MetalCommandBlocks.Shift;
            if (_gpuWrites.TryListWholeBindings(start, MetalCommandBlocks.BlockBytes, completed, _constantAheadWriters))
            {
                foreach (var write in _constantAheadWriters)
                {
                    _constantBlocks.WatchAhead(start, write.Writer, write.Serial, completed);
                }
            }
        }

        _constantReadsProving += watched ? 1 : 0;
        return watched;
    }

    private void PrintConstantBlocks()
    {
        if (LiveSwitches.ConstantsApart.Value != 0 || _constantBlocks.Count != 0)
        {
            Console.Error.WriteLine(DescribeConstantBlocks());
            _constantReadsApart = _constantReadsProving = 0;
            _constantBlockRefusals.Clear();
            _constantWaitedFor.Clear();
            _constantWaitCauses.Clear();
        }
    }

    // read_apart: waits that were not made. waited: those made to judge a program, and those behind something else, by what.
    // behind: why the writes of those waits were not left out (WhyWaited), one for each write. writers: whose they were, with the
    // proofs of each so far and those it needs, and how often it was a suspect of a changed word (*n).
    internal string DescribeConstantBlocks() =>
        $"[METAL-V2][CONSTANTS-APART] mode={LiveSwitches.ConstantsApart.Text} {_constantBlocks.TakeCounters()} read_apart={_constantReadsApart} " +
        $"waited=[proving:{_constantReadsProving}{string.Concat(_constantBlockRefusals.Select(static pair => $",{pair.Key}:{pair.Value}"))}] " +
        $"behind=[{string.Join(',', _constantWaitCauses.Select(static pair => $"{pair.Key}:{pair.Value}"))}] " +
        $"writers=[{string.Join(',', _constantWaitedFor.Order().Take(16).Select(_constantBlocks.Describe))}]";
}
