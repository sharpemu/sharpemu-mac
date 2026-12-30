// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Text;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>What asks for a draw's programs (IProgramPrefetch.TryTakeGraphics), for the count of the takes refused.</summary>
public enum DrawTakePath : byte
{
    Other,
    Indexed,
    IndexedIndirect,
    Auto,
    AutoIndirect,
    /// <summary>A draw without attachments, asked whether it stores to memory.</summary>
    Stores,
    Tessellation,
    /// <summary>A draw about to be encoded as a delta of the one before it (DrawDelta).</summary>
    Delta,
    Count,
}

// Take repair (SHARPEMU_TAKE_REPAIR). A draw whose take refuses its job was resolved on the worker as any other: the memo's key
// and lookup, the shape, and the pipeline cache's gate, which the resolver holds for most of its own work. The refused job's
// programs are those of this very draw, only made at another moment, so they are the base of a resolve delta
// (ShaderPipelineCache.TryResolveGraphicsDelta) with nothing changed in the registers.
//
// Which of the host's answers the job rests on still stand is not asked: none of them is relied on. On the worker the delta reads
// again everything the base read of guest memory (each stage's code, the vertex tables, each stage's descriptor words and the
// branches over them), with the reads a resolution made here uses, so a write the job missed, an effect the host did not log and
// an owner that came or went all show in what is read now, and a stage is made again only when its words did move. What the delta
// takes from the base without asking is what the registers and the program cache state decide:
//   - the registers are the job's (the same snapshot) and the program inputs are equal, or the refusal is Inputs;
//   - the program cache state is the one the job began under, or the refusal is Replanned; the delta compares it again at its end.
// So neither of those two refusals is repaired, nor a job that has no programs. The delta refuses what it cannot make from the
// base (another permutation, other vertex attributes, a read left to the worker), and the draw is resolved as before.
//
// verify: a repaired draw is also resolved in full from its registers (RenderExecutor.ResolveReferencePrograms), and a difference
// is fatal unless guest memory moved in between. Not as before: the memo would revalidate the very stages the repair did.
public sealed partial class ParallelProgramPrefetch
{
    internal enum TakeRepairMode
    {
        Off,
        On,
        Verify,
    }

    internal static TakeRepairMode TakeRepair => (TakeRepairMode)LiveSwitches.TakeRepair.Value;

    // The worker's. Taken while a repair runs: a guest read may run deferred work, whose draws take jobs of their own.
    private ResolveDeltaBase? _repairBase;

    // Refused draw takes by reason and by who asked, and what became of them. The reasons no repair is tried for are counted by
    // the take's own refusal.
    private readonly long[,] _drawTakesRefused = new long[(int)DrawLookaheadRefusal.Count, (int)DrawTakePath.Count];
    private readonly long[] _repairsNotTried = new long[(int)DrawLookaheadRefusal.Count];
    private readonly long[] _repairsRefused = new long[(int)ResolveDeltaRefusal.Count];
    private long _repaired, _repairedUnchanged, _repairTicks;
    private long _repairsVerified, _repairVerifyRaced, _repairVerifyReplanned;

    private static readonly string[] DrawTakePathNames =
        ["other", "indexed", "indexed_indirect", "auto", "auto_indirect", "stores", "tessellation", "delta"];

    // The end of every refused draw take, on the worker: counts it, and gives the draw's programs when they could be made from the
    // job's. False: the draw resolves them itself.
    private bool TryRepairTake(Job job, RegisterBanks banks, in GraphicsProgramInputs inputs, DrawLookaheadRefusal refusal, DrawTakePath path,
        out GraphicsPrograms programs)
    {
        programs = null!;
        Interlocked.Increment(ref _drawTakesRefused[(int)refusal, (int)path]);
        var mode = TakeRepair;
        if (mode == TakeRepairMode.Off)
        {
            return false;
        }

        if (refusal is DrawLookaheadRefusal.Abandoned or DrawLookaheadRefusal.Inputs or DrawLookaheadRefusal.Replanned)
        {
            Interlocked.Increment(ref _repairsNotTried[(int)refusal]);
            return false;
        }

        var started = Stopwatch.GetTimestamp();
        var last = _repairBase ?? new ResolveDeltaBase();
        _repairBase = null;
        try
        {
            last.Keep(job.Index, job.Programs!, in job.Inputs, job.ProgramState, delta: false);
            var why = ResolveDeltaRefusal.Unresolved;
            var repaired = last.Programs is null ? null : RepairFrom(banks, last, out why);
            Interlocked.Add(ref _repairTicks, Stopwatch.GetTimestamp() - started);
            if (repaired is null)
            {
                Interlocked.Increment(ref _repairsRefused[(int)why]);
                return false;
            }

            Interlocked.Increment(ref _repaired);
            if (ReferenceEquals(repaired, last.Programs))
            {
                Interlocked.Increment(ref _repairedUnchanged);
            }

            programs = mode == TakeRepairMode.Verify ? VerifyRepair(job, banks, in inputs, refusal, last, repaired) : repaired;
            return true;
        }
        finally
        {
            // It holds no draw's programs between repairs.
            last.KeepNone(-1);
            _repairBase = last;
        }
    }

    private GraphicsPrograms? RepairFrom(RegisterBanks banks, ResolveDeltaBase last, out ResolveDeltaRefusal refusal)
    {
        try
        {
            return _executor.TryResolveGraphicsDelta(banks, last, out refusal);
        }
        catch (Exception exception) when (exception is GpuFatal.AbandonedWorkException or SerialResolveRequiredException)
        {
            // The draw's own resolution makes the read again, and fails there if it has to.
            refusal = ResolveDeltaRefusal.Abandoned;
            return null;
        }
    }

    private GraphicsPrograms VerifyRepair(Job job, RegisterBanks banks, in GraphicsProgramInputs inputs, DrawLookaheadRefusal refusal,
        ResolveDeltaBase last, GraphicsPrograms repaired)
    {
        var held = inputs;
        var settled = ResolveDelta.Settle(repaired, () => _executor.ResolveReferencePrograms(banks, in held), static () => false,
            (out ResolveDeltaRefusal why) => RepairFrom(banks, last, out why), out var outcome, out var difference);
        Interlocked.Increment(ref _repairsVerified);
        switch (outcome)
        {
            case ResolveDelta.VerifyOutcome.Raced:
                Interlocked.Increment(ref _repairVerifyRaced);
                break;
            case ResolveDelta.VerifyOutcome.Replanned:
                Interlocked.Increment(ref _repairVerifyReplanned);
                break;
            case ResolveDelta.VerifyOutcome.Differs:
                throw GpuFatal.VerifyFailed($"[GPU][TAKE_REPAIR] verify mismatch {difference} vs=0x{banks.Shader.Vertex.ExportAddress:X16} " +
                    $"ps=0x{banks.Shader.Pixel.Address:X16} refused={DrawLookaheadRefusalNames[(int)refusal]} job={job.Index} " +
                    $"executed_at_start={job.ExecutedAtStart} full_gate={job.FullGate} looked_over=[{DescribeLookedOver(job.ExecutedAtStart, job.FullGate)}].");
        }

        return settled;
    }

    // take_repair=(mode,repaired,unchanged,ms,refused_by,verified..) draw_takes_refused=(reason=(path=n,..),..), the latter
    // with what is not 0 only: 48 counts otherwise. ms: the worker's time in repairs, refused ones too, without the verify.
    public string TakeRepairReport()
    {
        var culture = CultureInfo.InvariantCulture;
        static long Take(ref long counter) => Interlocked.Exchange(ref counter, 0);
        var text = new StringBuilder();
        text.Append(culture, $"take_repair=(mode={TakeRepair.ToString().ToLowerInvariant()},repaired={Take(ref _repaired)},unchanged={Take(ref _repairedUnchanged)},");
        text.Append(culture, $"ms={Take(ref _repairTicks) * 1000.0 / Stopwatch.Frequency:F2},verified={Take(ref _repairsVerified)},");
        text.Append(culture, $"verify_raced={Take(ref _repairVerifyRaced)},verify_replanned={Take(ref _repairVerifyReplanned)},refused_by=(");
        text.Append(culture, $"job_abandoned={Take(ref _repairsNotTried[(int)DrawLookaheadRefusal.Abandoned])},");
        text.Append(culture, $"inputs={Take(ref _repairsNotTried[(int)DrawLookaheadRefusal.Inputs])},");
        text.Append(culture, $"replanned={Take(ref _repairsNotTried[(int)DrawLookaheadRefusal.Replanned])}");
        for (var reason = 0; reason < _repairsRefused.Length; reason++)
        {
            text.Append(culture, $",{ResolveDelta.RefusalNames[reason]}={Take(ref _repairsRefused[reason])}");
        }

        text.Append(")) draw_takes_refused=(");
        var separator = string.Empty;
        for (var reason = 0; reason < (int)DrawLookaheadRefusal.Count; reason++)
        {
            var inner = string.Empty;
            for (var path = 0; path < (int)DrawTakePath.Count; path++)
            {
                var count = Take(ref _drawTakesRefused[reason, path]);
                if (count == 0)
                {
                    continue;
                }

                text.Append(inner.Length == 0 ? $"{separator}{DrawLookaheadRefusalNames[reason]}=(" : inner);
                text.Append(culture, $"{DrawTakePathNames[path]}={count}");
                inner = ",";
            }

            if (inner.Length != 0)
            {
                text.Append(')');
                separator = ",";
            }
        }

        return text.Append(')').ToString();
    }
}
