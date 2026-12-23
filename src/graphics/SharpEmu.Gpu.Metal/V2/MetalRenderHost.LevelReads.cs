// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// One level of a materialization program is a few runs of descriptor words, each from its own pointer. Read one by one,
// every run asks who owns its bytes and takes the backing's alias access for itself. An indirect dispatch's rebind (which
// nothing resolves ahead) reads the level in one group instead: ownership is asked once for each cluster of nearby runs
// and all of them are copied under one alias access (MaterializationProgram.ILevelReader; the Vulkan presenter's reader
// is VulkanVideoPresenter.MaterialLevels). Only runs whose every word a word read would take straight from memory are
// answered. Anything else leaves the registers untouched and the materializer reads the level as before.
internal sealed partial class MetalRenderHost : MaterializationProgram.ILevelReader
{
    private const int MaxLevelRuns = 128;

    // Finding out that a pending write owns a table costs more (~1.3 us over 250 live write records) than a group saves
    // (~0.1 us for sixteen tables), and the levels after it are likely owned too: they are read as before for a while.
    internal const int LevelsSkippedAfterRefusal = 16;
    private int _levelsToSkip;

    private long _levelReads;
    private long _levelReadRuns;
    private long _levelReadsRefused;
    private long _guardGroupReads;

    /// <summary>SHARPEMU_METAL_V2_LEVEL_READS=0 reads every run and every write-guard word on its own.</summary>
    internal bool LevelReads { get; set; } = PerfSwitches.Enabled("SHARPEMU_METAL_V2_LEVEL_READS");

    internal (long Levels, long Runs, long Refused, long Guards) LevelReadCounters =>
        (Interlocked.Read(ref _levelReads), Interlocked.Read(ref _levelReadRuns), Interlocked.Read(ref _levelReadsRefused),
            Interlocked.Read(ref _guardGroupReads));

    /// <summary>The level-read fields of the WAITS line; resets them.</summary>
    private string TakeLevelReadCounters() =>
        $" level_reads={Interlocked.Exchange(ref _levelReads, 0)}" +
        $" level_read_runs={Interlocked.Exchange(ref _levelReadRuns, 0)}" +
        $" level_reads_refused={Interlocked.Exchange(ref _levelReadsRefused, 0)}" +
        $" guard_groups={Interlocked.Exchange(ref _guardGroupReads, 0)}";

    // A guard that could only keep sources already kept is worth reading only if its reads publish something. Here they
    // never do while a pending word is refused instead of waited for (GuardReadsRefusePending).
    bool MaterializationProgram.ILevelReader.CanSkipFullGuard => LevelReads && GuardReadsRefusePending;

    unsafe bool MaterializationProgram.ILevelReader.TryLevel(MaterializationProgram.WordRun[] runs, ulong[] addresses, int[] targets,
        int[] offsets, ulong[] values, bool[] valid)
    {
        // A resolution on another thread records an ownership answer for each word it reads.
        if (!LevelReads || _concurrentAssumptions is not null || runs.Length > MaxLevelRuns)
        {
            return false;
        }

        if (_levelsToSkip != 0)
        {
            _levelsToSkip--;
            return false;
        }

        if (!ReadsLevelStraightFromMemory(runs, addresses) || !_backing.TryEnterBackingAliasAccess(out var lease))
        {
            return RefuseLevel();
        }

        try
        {
            // Every run is resolved before a register is written.
            Span<ulong> sources = stackalloc ulong[runs.Length];
            var singleCopy = _backing.SingleCopy is { ReleasedChunks: > 0 } copy ? copy : null;
            for (var index = 0; index < runs.Length; index++)
            {
                ref readonly var run = ref runs[index];
                if (!_backing.TryResolveBackingAlias(addresses[run.Start], (ulong)run.Bytes, out sources[index]) ||
                    (singleCopy is not null && singleCopy.AnyReleased(sources[index] - singleCopy.AliasBase, (ulong)run.Bytes)))
                {
                    return RefuseLevel();
                }
            }

            for (var index = 0; index < runs.Length; index++)
            {
                ref readonly var run = ref runs[index];
                var source = (byte*)sources[index];
                for (var word = run.Start; word < run.End; word++)
                {
                    var target = targets[word];
                    values[target] = Unsafe.ReadUnaligned<uint>(source + offsets[word]);
                    valid[target] = true;
                }
            }
        }
        finally
        {
            _backing.ExitBackingAliasAccess(lease);
        }

        _levelReads++;
        _levelReadRuns += runs.Length;
        return true;
    }

    private bool RefuseLevel()
    {
        _levelReadsRefused++;
        _levelsToSkip = LevelsSkippedAfterRefusal;
        return false;
    }

    // The four words of a written descriptor. A clean resident read answers exactly where a clean read of each word would
    // and never waits; a refusal leaves the words to be read (and refused) one by one.
    bool MaterializationProgram.ILevelReader.TryGuard(ulong address, Span<uint> words)
    {
        if (!LevelReads || _concurrentAssumptions is not null || words.Length != 4 ||
            !TryReadResidentGuestBytes(address, MemoryMarshal.AsBytes(words), clean: true))
        {
            return false;
        }

        _guardGroupReads++;
        return true;
    }

    // Asks once for each cluster of nearby runs, and for the runs of a cluster on their own only when something in it is
    // owned: a write pending beside the tables must not send every level to the slow path.
    private bool ReadsLevelStraightFromMemory(MaterializationProgram.WordRun[] runs, ulong[] addresses)
    {
        for (var start = 0; start < runs.Length;)
        {
            var low = addresses[runs[start].Start];
            var high = low + (uint)runs[start].Bytes;
            var end = start + 1;
            for (; end < runs.Length; end++)
            {
                var address = addresses[runs[end].Start];
                if (address < low || (address > high && address - high > CompareClusterGapBytes))
                {
                    break;
                }

                high = Math.Max(high, address + (uint)runs[end].Bytes);
            }

            if (!ReadsStraightFromMemory(low, high - low))
            {
                if (end - start == 1)
                {
                    return false;
                }

                for (var index = start; index < end; index++)
                {
                    if (!ReadsStraightFromMemory(addresses[runs[index].Start], (uint)runs[index].Bytes))
                    {
                        return false;
                    }
                }
            }

            start = end;
        }

        return true;
    }

    // Whether a word read (TryReadGuestWord) of every word in the range would take it from memory as it lies: no label or
    // command-processor bytes over it, no GPU-modified image and no recorded write still pending.
    private bool ReadsStraightFromMemory(ulong address, ulong size) =>
        (_labelOverlay.Count == 0 || !_labelOverlay.MayOverlap(address, size) ||
         _labelOverlay.Coverage(address, size, _completedSerialReader ??= () => CompletedSerial) == MetalOverlayCoverage.None) &&
        IsUnowned(address, size);
}
