// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

// The dispatcher step cap, made observable. Every translated program bounds its
// while(active){switch(pc)} loop so a mistranslated loop-exit condition terminates the
// invocation instead of wedging the queue, but that bound used to be silent: a shader
// that spun to the cap only looked slow, and nothing said which one it was. The last
// field of every stage argument buffer is now a pointer to one word of this buffer,
// private to the program's hash, which the dispatcher increments when it gives up. The
// host reads the words back after each flush, so hitting the cap reads as
// [METAL-V2][STEP-CAP] with the hash to dump with SHARPEMU_SHADER_MSL_DUMP_HASH. The waits the
// translation adds of its own (between the halves of a wave, for a lock) give up into the same
// word; the line then ends with waits=<which> (Gen5MslStepReport). Without it, a guest loop did.
internal sealed partial class MetalRenderHost
{
    private const int StepReportSlots = 8192;

    // Each program's report is a counter followed by seven probe words a capped invocation
    // may fill (SHARPEMU_MSL_STEPCAP_PROBE).
    private const int StepReportStride = 8;
    private const int MaxStepCapReports = 64;
    private long _stepCapTotalTicks;

    // SHARPEMU_MSL_PC_PROBE in log mode (<hash>:<pc>:log:<regs>..., several separated by ';'): each
    // probed program's report pointer goes to its own region after the slots, a counter followed by
    // Gen5MslTranslator.PcProbeLogRecords records of one word per register. The records of the flushes
    // around a dump-trigger frame are appended to SHARPEMU_MSL_PC_PROBE_LOG as (count, registers |
    // probe index << 16) headers followed by the words.
    private static readonly (ulong Hash, int Registers)[] ProbeLogs = ParseProbeLogs();
    private static readonly string? ProbeLogPath = Environment.GetEnvironmentVariable("SHARPEMU_MSL_PC_PROBE_LOG");

    // SHARPEMU_MSL_PC_PROBE_LOG_FLUSHES=<n>: how many flushes after the dump flip are logged (default 8).
    private static readonly int ProbeLogFlushes =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_MSL_PC_PROBE_LOG_FLUSHES"), out var flushes) && flushes > 0
            ? flushes
            : 8;
    // SHARPEMU_MSL_PC_PROBE_LOG_ALWAYS=1: every flush with records is logged, without a dump flip. Either way the file stops
    // growing at ProbeLogMaxBytes: a probed loop can fill every flush.
    private static readonly bool ProbeLogAlways =
        Environment.GetEnvironmentVariable("SHARPEMU_MSL_PC_PROBE_LOG_ALWAYS") == "1";
    private const long ProbeLogMaxBytes = 256L << 20;

    // SHARPEMU_MSL_PC_PROBE_LOG_DUMP=<minimum>,<register>,<shift>,<KiB before>,<KiB after>: a logged record whose first register
    // is at least <minimum> (a loop's trip count, say) also writes the guest memory around the address its registers <register>
    // and <register>+1 (0-based) hold, shifted left by <shift>, to <log>.<flush>.<address>.bin. One file for each address of a
    // flush, at most ProbeLogMaxDumps files of at most 4 MiB in a run.
    private const int ProbeLogMaxDumps = 12;
    private static readonly int[]? ProbeLogDump = ParseProbeLogDump(
        Environment.GetEnvironmentVariable("SHARPEMU_MSL_PC_PROBE_LOG_DUMP"));
    private readonly HashSet<(long Flush, ulong Address)> _probeLogDumps = [];
    private long _probeLogWrites;
    private long _probeLogBytes;
    private int _probeLogFlushes;

    private static int[]? ParseProbeLogDump(string? text) =>
        string.IsNullOrWhiteSpace(text)
            ? null
            : text.Split(',') is { Length: 5 } parts
                ? Array.ConvertAll(parts, static part => int.Parse(part, CultureInfo.InvariantCulture))
                : throw new FormatException($"SHARPEMU_MSL_PC_PROBE_LOG_DUMP needs five numbers: {text}");

    // The records are Registers words each: the probe index, then the registers.
    private void DumpAroundProbeRecords(ReadOnlySpan<uint> records, int stride)
    {
        if (ProbeLogDump is not [var minimum, var register, var shift, var before, var after] || register + 2 >= stride)
        {
            return;
        }

        for (var start = 0; start + stride <= records.Length && _probeLogDumps.Count < ProbeLogMaxDumps; start += stride)
        {
            if (records[start + 1] < (uint)minimum)
            {
                continue;
            }

            var address = ((((ulong)records[start + 2 + register] << 32) | records[start + 1 + register]) << shift) & 0xFFFF_FFFF_FFFFUL;
            if (!_probeLogDumps.Add((_probeLogWrites, address)))
            {
                continue;
            }

            var from = address - Math.Min(address, (ulong)before << 10);
            var bytes = new byte[Math.Min(((ulong)(before + after)) << 10, 4UL << 20)];
            var read = 0;
            // In 16 KiB pieces: an unmapped piece stays zero instead of failing the whole range.
            for (var offset = 0; offset < bytes.Length; offset += 0x4000)
            {
                var piece = bytes.AsSpan(offset, Math.Min(0x4000, bytes.Length - offset));
                read += _memory.TryRead(from + (ulong)offset, piece) ? piece.Length : 0;
            }

            var path = $"{ProbeLogPath}.{_probeLogWrites}.{address:X}.bin";
            File.WriteAllBytes(path, bytes);
            Console.Error.WriteLine($"[METAL-V2][PC-PROBE] memory from 0x{from:X} ({read} of {bytes.Length} bytes mapped) is in {path}.");
        }
    }

    // One region per probed program; its records are Gen5MslTranslator.PcProbeLogRecordWords long
    // (the probe index, then the registers), so a program probed at several PCs keeps them apart.
    private static (ulong Hash, int Registers)[] ParseProbeLogs()
    {
        var logs = new List<(ulong, int)>();
        foreach (var spec in (Environment.GetEnvironmentVariable("SHARPEMU_MSL_PC_PROBE") ?? string.Empty)
            .Split(';', StringSplitOptions.RemoveEmptyEntries))
        {
            var parts = spec.Split(':');
            if (parts.Length is (4 or 5) && parts[2] == "log" &&
                ulong.TryParse(parts[0].Replace("0x", string.Empty, StringComparison.OrdinalIgnoreCase),
                    NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var hash) &&
                !logs.Exists(log => log.Item1 == hash))
            {
                logs.Add((hash, Gen5MslTranslator.PcProbeLogRecordWords(hash)));
            }
        }

        return logs.ToArray();
    }

    private static int ProbeLogWords(int index) => 1 + Gen5MslTranslator.PcProbeLogRecords * ProbeLogs[index].Registers;

    private static int ProbeLogOffset(int index)
    {
        var offset = StepReportSlots * StepReportStride;
        for (var i = 0; i < index; i++)
        {
            offset += ProbeLogWords(i);
        }

        return offset;
    }

    private static int ProbeLogTotalWords => ProbeLogs.Length == 0 ? 0 : ProbeLogOffset(ProbeLogs.Length) - StepReportSlots * StepReportStride;

    private nint _stepReportBuffer;
    private nint _stepReportContents;
    private ulong _stepReportGpuAddress;
    private int _stepReportUsed;
    private int _stepCapReports;
    private readonly Dictionary<ulong, int> _stepReportSlotByHash = new();
    private readonly ulong[] _stepReportHashBySlot = new ulong[StepReportSlots];
    private readonly string[] _stepReportStageBySlot = new string[StepReportSlots];
    private readonly long[] _stepCapTotalBySlot = new long[StepReportSlots];

    // Per stage: the program that last took a slot here, and that slot plus one (zero: none yet).
    private readonly ulong[] _stepReportLastHash = new ulong[StageCount];
    private readonly int[] _stepReportLastSlot = new int[StageCount];

    /// <summary>
    /// The GPU address of the step-report word reserved for one program, or zero when
    /// no slot is left; the shader null-checks the pointer, so zero just disables the
    /// report for that program.
    /// </summary>
    private ulong StepReportAddress(ProgramPlan plan, ulong hash, int stageIndex)
    {
        // A program keeps its word for good, in the buffer of the host that gave it.
        if (ReferenceEquals(plan.StepReportHost, this))
        {
            NoteUsedResource(_stepReportBuffer, Mtl.ResourceUsageRead | Mtl.ResourceUsageWrite);
            return _stepReportGpuAddress + (ulong)(plan.StepReportSlot * StepReportStride * sizeof(uint));
        }

        var address = StepReportAddress(hash, stageIndex);
        // Not a probed program's own log, nor a program the buffer had no word left for: those are asked again.
        if (_stepReportSlotByHash.TryGetValue(hash, out var slot) &&
            address == _stepReportGpuAddress + (ulong)(slot * StepReportStride * sizeof(uint)))
        {
            plan.StepReportSlot = slot;
            plan.StepReportHost = this;
        }

        return address;
    }

    private ulong StepReportAddress(ulong hash, int stageIndex)
    {
        for (var index = 0; index < ProbeLogs.Length; index++)
        {
            if (ProbeLogs[index].Hash == hash)
            {
                EnsureStepReportBuffer();
                NoteUsedResource(_stepReportBuffer, Mtl.ResourceUsageRead | Mtl.ResourceUsageWrite);
                return _stepReportGpuAddress + (ulong)(ProbeLogOffset(index) * sizeof(uint));
            }
        }

        // A program keeps its slot for good, so the stage's last program answers without the map: consecutive
        // draws mostly run the same programs.
        int slot;
        if (_stepReportLastSlot[stageIndex] != 0 && _stepReportLastHash[stageIndex] == hash)
        {
            slot = _stepReportLastSlot[stageIndex] - 1;
        }
        else if (!_stepReportSlotByHash.TryGetValue(hash, out slot))
        {
            if (_stepReportUsed == StepReportSlots)
            {
                MetalV2Diagnostics.WarnOnce(
                    "step-report-full",
                    $"The step-report buffer has no slot left; later programs cannot report the " +
                    $"dispatcher step cap: slots={StepReportSlots}.");
                return 0;
            }

            EnsureStepReportBuffer();
            slot = _stepReportUsed++;
            _stepReportSlotByHash[hash] = slot;
            _stepReportHashBySlot[slot] = hash;
            _stepReportStageBySlot[slot] = StepReportStageName(stageIndex);
        }

        _stepReportLastHash[stageIndex] = hash;
        _stepReportLastSlot[stageIndex] = slot + 1;
        NoteUsedResource(_stepReportBuffer, Mtl.ResourceUsageRead | Mtl.ResourceUsageWrite);
        return _stepReportGpuAddress + (ulong)(slot * StepReportStride * sizeof(uint));
    }

    private void EnsureStepReportBuffer()
    {
        if (_stepReportBuffer != 0)
        {
            return;
        }

        _stepReportBuffer = _guestMemory.CreateReportBuffer(
            (ulong)((StepReportSlots * StepReportStride + ProbeLogTotalWords) * sizeof(uint)),
            "SharpEmu StepReport",
            out _stepReportContents,
            out _stepReportGpuAddress);
        StepReportWords.Clear();
        for (var index = 0; index < ProbeLogs.Length; index++)
        {
            ProbeLogWordsSpan(index).Clear();
        }
    }

    private unsafe Span<uint> StepReportWords =>
        _stepReportContents == 0
            ? []
            : new Span<uint>((void*)_stepReportContents, StepReportSlots * StepReportStride);

    private unsafe Span<uint> ProbeLogWordsSpan(int index) =>
        _stepReportContents == 0
            ? []
            : new Span<uint>((uint*)_stepReportContents + ProbeLogOffset(index), ProbeLogWords(index));

    private void DrainProbeLog()
    {
        if (ProbeLogs.Length == 0 || _stepReportContents == 0)
        {
            return;
        }

        if (_dumpThisFlip)
        {
            _probeLogFlushes = ProbeLogFlushes;
        }

        var write = (ProbeLogAlways || _probeLogFlushes > 0) && ProbeLogPath is not null &&
            _probeLogBytes < ProbeLogMaxBytes;
        if (_probeLogFlushes > 0)
        {
            _probeLogFlushes--;
        }

        for (var index = 0; index < ProbeLogs.Length; index++)
        {
            var words = ProbeLogWordsSpan(index);
            var count = Math.Min(words[0], (uint)Gen5MslTranslator.PcProbeLogRecords);
            words[0] = 0;
            if (count == 0 || !write)
            {
                continue;
            }

            using var file = new FileStream(ProbeLogPath!, FileMode.Append, FileAccess.Write);
            Span<uint> header = [count, (uint)ProbeLogs[index].Registers | ((uint)index << 16)];
            file.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(header));
            file.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.Slice(1, (int)count * ProbeLogs[index].Registers)));
            DumpAroundProbeRecords(words.Slice(1, (int)count * ProbeLogs[index].Registers), ProbeLogs[index].Registers);
            _probeLogWrites++;
            _probeLogBytes += sizeof(uint) * (header.Length + ((long)count * ProbeLogs[index].Registers));
        }
    }

    // SHARPEMU_METAL_V2_DUMP_ON_CAP=<dir> with SHARPEMU_METAL_V2_DUMP_ON_CAP_VSHARP=<i> (diagnostic): the probe words i, i+1
    // and i+2 (0-based, SHARPEMU_MSL_STEPCAP_PROBE order) are a V#'s first three words (base low, base high | stride, records);
    // the first four capped reports write the guest bytes from that base - max(records x stride, 4 MiB or
    // SHARPEMU_METAL_V2_DUMP_ON_CAP_MB, for what lies past the V#'s end), at most 16 MiB - to
    // <dir>/cap-<n>-<base>.bin, so the data a runaway loop walked can be read after the run.
    private static readonly string? DumpOnCapDirectory = Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DUMP_ON_CAP");
    private static readonly int DumpOnCapVSharp =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DUMP_ON_CAP_VSHARP"), out var vsharp) ? vsharp : -1;
    private static readonly ulong DumpOnCapMinBytes =
        (ulong.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DUMP_ON_CAP_MB"), out var minimum) && minimum is > 0 and <= 16
            ? minimum
            : 4UL) << 20;
    private int _dumpOnCapCount;

    private void DumpProbedBufferRange(ulong hash, ReadOnlySpan<uint> probe)
    {
        if (DumpOnCapDirectory is null || DumpOnCapVSharp < 0 || DumpOnCapVSharp + 2 >= probe.Length || _dumpOnCapCount >= 4)
        {
            return;
        }

        var baseAddress = ((ulong)(probe[DumpOnCapVSharp + 1] & 0xFFFFu) << 32) | probe[DumpOnCapVSharp];
        var stride = (probe[DumpOnCapVSharp + 1] >> 16) & 0x3FFFu;
        var size = Math.Min(Math.Max((ulong)probe[DumpOnCapVSharp + 2] * Math.Max(stride, 1u), DumpOnCapMinBytes), 16UL << 20);
        _dumpOnCapCount++;
        try
        {
            Directory.CreateDirectory(DumpOnCapDirectory);
            // In 64 KiB pieces: an unmapped piece stays zero instead of failing the whole range.
            var bytes = new byte[size];
            var read = 0;
            for (ulong offset = 0; offset < size; offset += 0x10000)
            {
                var piece = bytes.AsSpan((int)offset, (int)Math.Min(0x10000UL, size - offset));
                if (_memory.TryRead(baseAddress + offset, piece))
                {
                    read++;
                }
            }

            var path = Path.Combine(DumpOnCapDirectory, $"cap-{_dumpOnCapCount}-{baseAddress:X}.bin");
            File.WriteAllBytes(path, bytes);
            Console.Error.WriteLine(string.Format(CultureInfo.InvariantCulture,
                "[METAL-V2][DUMP-ON-CAP] hash=0x{0:X16} base=0x{1:X} stride={2} records={3} bytes=0x{4:X} pieces_read={5} -> {6}",
                hash, baseAddress, stride, probe[DumpOnCapVSharp + 2], size, read, path));
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[METAL-V2][DUMP-ON-CAP] cannot write: {error.Message}");
        }
    }

    // SHARPEMU_METAL_V2_CAP_GUARD_MB=<n> (unset or 0: off): from the first compute shader that hits the step cap on, a compute
    // stage's written buffer of at least that many MiB binds as null. A capped invocation returns where it stands, so what
    // it had yet to store never lands, and the kernels behind it take whatever is there for its result: a BVH header made of
    // that gave the later passes of its builder, and the refit of every frame after, written buffers of 2.6 and 3.5 GiB over
    // the guest's heap, where the largest of a healthy frame was 174 MiB. Off by default: other titles bind a whole heap to
    // every shader, and some have a loop that always ends at the cap.
    internal ulong CapGuardBytes { get; set; } =
        ulong.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_CAP_GUARD_MB"), out var guard) ? guard << 20 : 0;

    private bool _computeCapped;
    private long _capGuardBinds;

    /// <summary>Written buffers bound as null because a compute shader had hit the step cap (<see cref="CapGuardBytes"/>).</summary>
    internal long CapGuardBinds => _capGuardBinds;

    private bool RefusesAfterCap(ulong size) => CapGuardBytes != 0 && size >= CapGuardBytes && ComputeCapped();

    // The words themselves too: the report of the work a CPU read just waited for is only taken at the next flush.
    private bool ComputeCapped()
    {
        if (_computeCapped || _stepReportContents == 0)
        {
            return _computeCapped;
        }

        var words = StepReportWords;
        for (var slot = 0; slot < _stepReportUsed && !_computeCapped; slot++)
        {
            _computeCapped = Volatile.Read(ref words[slot * StepReportStride]) != 0 && _stepReportStageBySlot[slot] == StepReportStageName(StageCompute);
        }

        return _computeCapped;
    }

    private void BindAsNullAfterCap(MetalStageBindings stage, int index, ulong address, ulong size)
    {
        stage.Buffers[index] = default;
        stage.BufferLengths[index] = 0;
        if (++_capGuardBinds <= 16)
        {
            Console.Error.WriteLine(string.Format(
                CultureInfo.InvariantCulture,
                "[METAL-V2][CAP-GUARD] A compute shader hit the step cap before, and this written buffer binds as null: " +
                "address=0x{0:X16} size=0x{1:X} buffer={2} hash=0x{3:X16}{4}",
                address, size, index, stage.Program.Hash, _capGuardBinds == 16 ? " (further ones suppressed)" : string.Empty));
        }
    }

    /// <summary>Test seam: a compute invocation of the program runs out of steps.</summary>
    internal unsafe void CapComputeForTest(ulong hash)
    {
        var offset = StepReportAddress(hash, StageCompute) - _stepReportGpuAddress;
        ++*(uint*)(_stepReportContents + (nint)offset);
    }

    /// <summary>
    /// Reads back and clears the step-report words. Called once per flush: the counts
    /// may belong to the submission before last, which is immaterial for a diagnostic
    /// that only has to name the shader.
    /// </summary>
    private void ReportStepCaps()
    {
        DrainProbeLog();
        if (_stepReportUsed == 0 || _stepReportContents == 0)
        {
            return;
        }

        var words = StepReportWords;
        for (var slot = 0; slot < _stepReportUsed; slot++)
        {
            var word = words[slot * StepReportStride];
            if (word == 0)
            {
                continue;
            }

            words[slot * StepReportStride] = 0;
            var hits = Gen5MslStepReport.Count(word);
            _computeCapped |= _stepReportStageBySlot[slot] == StepReportStageName(StageCompute);
            NoteStepCapForDispatchInputs(_stepReportHashBySlot[slot], hits);
            var probe = words.Slice(slot * StepReportStride + 1, StepReportStride - 1);
            var probeText = probe.IndexOfAnyExcept(0u) < 0
                ? string.Empty
                : " probe=[" + string.Join(" ", probe.ToArray().Select(static word => $"{word:X8}")) + "]";
            if (probeText.Length != 0)
            {
                DumpProbedBufferRange(_stepReportHashBySlot[slot], probe);
            }

            probe.Clear();
            _stepCapTotalBySlot[slot] += hits;
            if (_stepCapReports >= MaxStepCapReports)
            {
                // Past the cap, a probed program's running total every two seconds says when it still runs.
                var now = System.Diagnostics.Stopwatch.GetTimestamp();
                if (now - _stepCapTotalTicks > 2 * System.Diagnostics.Stopwatch.Frequency)
                {
                    _stepCapTotalTicks = now;
                    Console.Error.WriteLine(string.Format(CultureInfo.InvariantCulture,
                        "[METAL-V2][STEP-CAP] running hash=0x{0:X16} total={1}", _stepReportHashBySlot[slot], _stepCapTotalBySlot[slot]));
                }

                continue;
            }

            _stepCapReports++;
            Console.Error.WriteLine(string.Format(
                CultureInfo.InvariantCulture,
                "[METAL-V2][STEP-CAP] hash=0x{0:X16} stage={1} invocations={2} total={3}{6}{5}{4}",
                _stepReportHashBySlot[slot],
                _stepReportStageBySlot[slot],
                hits,
                _stepCapTotalBySlot[slot],
                _stepCapReports == MaxStepCapReports ? " (further reports suppressed)" : string.Empty,
                probeText,
                Gen5MslStepReport.DescribeWaits(word)));
        }
    }

    private void DisposeStepReport()
    {
        if (_stepReportBuffer == 0)
        {
            return;
        }

        for (var slot = 0; slot < _stepReportUsed; slot++)
        {
            if (_stepCapTotalBySlot[slot] != 0)
            {
                Console.Error.WriteLine(string.Format(
                    CultureInfo.InvariantCulture,
                    "[METAL-V2][STEP-CAP] final hash=0x{0:X16} stage={1} total={2}",
                    _stepReportHashBySlot[slot],
                    _stepReportStageBySlot[slot],
                    _stepCapTotalBySlot[slot]));
            }
        }

        MetalNative.SendVoid(_stepReportBuffer, MetalNative.Selector("release"));
        _stepReportBuffer = 0;
        _stepReportContents = 0;
        _stepReportGpuAddress = 0;
    }

    private static string StepReportStageName(int stageIndex) => stageIndex switch
    {
        StageVertex => "vertex",
        StageFragment => "fragment",
        _ => "compute",
    };
}
