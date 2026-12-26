// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;

namespace SharpEmu.Libs.Gpu.Rendering;

// A GPU-driven game issues an indirect draw for every object or batch it may see, and most of them draw nothing: the culling
// that ran before wrote a count of zero. A draw the host sizes from its counts (a primitive shader as a mesh pipeline, a
// rectangle list as patches) was found empty only after its programs were resolved, by the resolving thread or, when that was
// behind, by the drawing thread waiting for it: ~1,250 of ~5,000 draws a frame in one such game.
//
// Whether a draw is read on the CPU follows from its program, which is what is not resolved yet. So it is remembered per
// program addresses (LearnCpuCounts) from draws that went that way. A remembered draw asks for its record first: when no
// GPU work can still write the record and it holds a zero count, it is recorded exactly as it would have been, its targets
// acquired and the draw skipped, and only the resolution is left out. Nothing else about the draw is guessed: the counts are
// the ones the full path would read at the same point of the command stream, and a draw that draws nothing needs no program.
// Programs never resolved before are resolved even for an empty draw, so their translation still starts ahead of the first
// draw that shows them.
//
// The resolving thread asks the same of its own (ParallelProgramPrefetch.DrawsNothing) and leaves such a job without
// programs. That is a hint: a count that changed until the draw runs makes the draw resolve its programs itself.
public sealed partial class RenderExecutor
{
    private readonly record struct CpuCountsKey(ulong Export, ulong Geometry, ulong Pixel, uint Stages);

    // The programs learned under one set of shader header registrations: a registration can put another program at an
    // address (as for _pixelVertexOrder). Written by the drawing thread, read by the resolving ones too.
    private sealed class CpuCountsPrograms(long registrations)
    {
        public readonly long Registrations = registrations;
        public readonly ConcurrentDictionary<CpuCountsKey, byte> Keys = new();
        public int Count;
    }

    private const int MaximumCpuCountsPrograms = 4096;

    private volatile CpuCountsPrograms _cpuCounts = new(0);

    // SHARPEMU_SKIP_EMPTY_DRAWS=verify: the draw running now was found empty before its programs were resolved.
    private bool _expectedEmptyDraw;

    private static long _emptyDrawsSkipped;
    private static long _expectedEmptyConfirmed;
    private static long _expectedEmptyWrong;
    private static long _expectedEmptyUnread;

    /// <summary>Draws skipped before their programs were resolved, and =verify's: those the full path found empty too, those
    /// it did not, and those whose counts it left to the GPU, since the last call.</summary>
    public static (long Skipped, long Confirmed, long Wrong, long Unread) TakeEmptyDrawCounters() =>
        (Interlocked.Exchange(ref _emptyDrawsSkipped, 0), Interlocked.Exchange(ref _expectedEmptyConfirmed, 0),
            Interlocked.Exchange(ref _expectedEmptyWrong, 0), Interlocked.Exchange(ref _expectedEmptyUnread, 0));

    private static CpuCountsKey CpuCountsKeyOf(RegisterBanks banks) =>
        new(banks.Shader.Vertex.ExportAddress, banks.Shader.Vertex.GeometryAddress, banks.Shader.Pixel.Address, banks.Context.ShaderStages);

    // On the drawing thread, for a draw that reads its counts on the CPU because of its programs.
    private void LearnCpuCounts(RegisterBanks banks)
    {
        var registrations = _pipelines.ProgramState.Registrations;
        var known = _cpuCounts;
        if (known.Registrations != registrations || known.Count >= MaximumCpuCountsPrograms)
        {
            _cpuCounts = known = new CpuCountsPrograms(registrations);
        }

        var key = CpuCountsKeyOf(banks);
        if (!known.Keys.ContainsKey(key) && known.Keys.TryAdd(key, 0))
        {
            known.Count++;
        }
    }

    /// <summary>Whether a non-indexed indirect draw with these programs read its counts on the CPU before. Any thread.</summary>
    internal bool ReadsCountsOnCpu(RegisterBanks banks)
    {
        var known = _cpuCounts;
        return known.Registrations == _pipelines.ProgramState.Registrations && known.Keys.ContainsKey(CpuCountsKeyOf(banks));
    }

    internal static bool DrawsNothing(ReadOnlySpan<uint> autoRecord) => autoRecord[0] == 0 || autoRecord[1] == 0;

    private bool TrySkipEmptyAutoDraw(RegisterBanks banks, in DrawAutoArguments arguments, ResolvedDraw record)
    {
        var mode = LiveSwitches.SkipEmptyDraws.Value;
        if (mode == 0 || !ReadsCountsOnCpu(banks))
        {
            return false;
        }

        // The whole record, as the full path asks whether the GPU still writes it.
        Span<uint> words = stackalloc uint[(int)(AutoIndirectArgumentsSize / sizeof(uint))];
        if (!_host.TryReadFinalDrawCounts(arguments.IndirectArgumentsAddress, MemoryMarshal.AsBytes(words)) || !DrawsNothing(words))
        {
            return false;
        }

        if (mode == VerifyMode)
        {
            _expectedEmptyDraw = true;
            return false;
        }

        Prefetch?.DropGraphics(banks);
        Interlocked.Increment(ref _emptyDrawsSkipped);
        // What the full path records: the draw's record for what acquiring its targets does, then the skipped draw
        // (DrawAutoAgainWithCpuArguments, DrawAutoWithCpuArguments).
        Record(record);
        var skipped = _pool.RentDraw();
        skipped.ResetBindings = true;
        Record(skipped);
        return true;
    }

    // =verify, as the next draw begins: the full path never read the last one's counts.
    private void NoteUnreadEmptyDraw()
    {
        if (_expectedEmptyDraw)
        {
            _expectedEmptyDraw = false;
            Interlocked.Increment(ref _expectedEmptyUnread);
        }
    }

    // =verify: the full path read the counts of a draw found empty before.
    private void NoteExpectedEmptyDraw(bool empty)
    {
        if (_expectedEmptyDraw)
        {
            _expectedEmptyDraw = false;
            Interlocked.Increment(ref empty ? ref _expectedEmptyConfirmed : ref _expectedEmptyWrong);
        }
    }
}
