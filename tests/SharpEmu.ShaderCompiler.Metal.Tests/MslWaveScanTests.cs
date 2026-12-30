// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The wave reductions of wave64 compute programs (Gen5MslTranslator.WaveScans.cs): a scan of the rows whose only readers
/// are V_READLANE_B32 of lanes 31 and 63 becomes one SIMD-group reduction a half. Each test runs the same words with and
/// without it, and against the scan worked out lane by lane here.
/// </summary>
public sealed class MslWaveScanTests
{
    private const uint AllLanes = 0xBEFE04C1;      // s_mov_b64 exec, -1
    private const uint SaveExec = 0xBEEA287E;      // s_orn2_saveexec_b64 vcc, exec
    private const uint SaveExecCopy = 0xBEEA286A;  // s_orn2_saveexec_b64 vcc, vcc
    private const uint RestoreExec = 0xBEFE046A;   // s_mov_b64 exec, vcc
    private const uint KeepDenormals = 0xF0;
    private const uint FlushDenormals = 0xC0;

    public sealed record Operation(string Name, uint Opcode, uint Identity, string Reduction, Func<uint, uint, bool, uint> Combine)
    {
        public bool IsFloat => Name is "VMinF32" or "VMaxF32";
        public override string ToString() => Name;
    }

    private static readonly Operation[] Operations =
    [
        new("VMinF32", 0x0F, 0x7F800000, "simd_min(", static (left, right, keep) => MinMax(left, right, keep, max: false)),
        new("VMaxF32", 0x10, 0xFF800000, "simd_max(", static (left, right, keep) => MinMax(left, right, keep, max: true)),
        new("VMinI32", 0x11, 0x7FFFFFFF, "simd_min(", static (left, right, _) => (uint)Math.Min((int)left, (int)right)),
        new("VMaxI32", 0x12, 0x80000000, "simd_max(", static (left, right, _) => (uint)Math.Max((int)left, (int)right)),
        new("VMinU32", 0x13, 0xFFFFFFFF, "simd_min(", static (left, right, _) => Math.Min(left, right)),
        new("VMaxU32", 0x14, 0, "simd_max(", static (left, right, _) => Math.Max(left, right)),
        new("VAndB32", 0x1B, 0xFFFFFFFF, "simd_and(", static (left, right, _) => left & right),
        new("VOrB32", 0x1C, 0, "simd_or(", static (left, right, _) => left | right),
        new("VXorB32", 0x1D, 0, "simd_xor(", static (left, right, _) => left ^ right),
        new("VAddU32", 0x25, 0, "simd_sum(", static (left, right, _) => left + right),
    ];

    private static Operation Op(string name) => Operations.Single(operation => operation.Name == name);

    public static TheoryData<string> OperationNames => [.. Operations.Select(static operation => operation.Name)];

    // V_MIN_F32 and V_MAX_F32 outside IEEE mode: the number of a number and a NaN, the second of two NaNs, -0 below +0.
    private static uint MinMax(uint left, uint right, bool keepDenormals, bool max)
    {
        uint Flush(uint bits) => !keepDenormals && (bits & 0x7F800000) == 0 ? bits & 0x80000000 : bits;
        (left, right) = (Flush(left), Flush(right));
        if (IsNaN(left)) return right;
        if (IsNaN(right)) return left;
        long Order(uint bits) => (bits & 0x80000000) != 0 ? -1L - (bits & 0x7FFFFFFF) : bits;
        return Order(left) < Order(right) != max ? left : right;
    }

    private static bool IsNaN(uint bits) => (bits & 0x7FFFFFFF) > 0x7F800000;

    // ---- the guest's words ----

    private static uint[] Vop2(uint opcode, uint destination, uint source0, uint vector1) =>
        [(opcode << 25) | (destination << 17) | (vector1 << 9) | source0];

    private static uint[] Step(uint opcode, uint vector, uint shift, uint low = 0xFF000000) =>
        [(opcode << 25) | (vector << 17) | (vector << 9) | 0xFA, low | ((0x110 + shift) << 8) | vector];

    private static uint[] Exchange(uint destination, uint vector, uint lowSelect = 193) =>
        [0xD7780000 | destination, (193u << 18) | (lowSelect << 9) | (0x100 + vector)];

    private static uint[] ReadLane(uint scalar, uint vector, uint lane) =>
        [0xD7600000 | scalar, ((128 + lane) << 9) | (0x100 + vector)];

    // v_cndmask_b32 vector, identity, value, vcc
    private static uint[] Select(uint vector, uint value, uint identity) =>
        [0x020000FF | (vector << 17) | (value << 9), identity];

    // The scan of one register from its first step to the combine.
    private static uint[] Rows(uint opcode, uint vector, uint exchanged, bool swapped = false) =>
    [
        .. Step(opcode, vector, 1), .. Step(opcode, vector, 2), .. Step(opcode, vector, 4), .. Step(opcode, vector, 8),
        .. Exchange(exchanged, vector),
        .. swapped ? Vop2(opcode, vector, 0x100 + exchanged, vector) : Vop2(opcode, vector, 0x100 + vector, exchanged),
    ];

    // v1 = the thread's value, EXEC = the lanes whose mask word is set; body; every thread that is on, or every lane of
    // the wave, stores s0 and s1. The buffer: values, masks, s0s, s1s, one word a thread each.
    private static uint[] Program(uint threads, bool storeEveryLane, params uint[][] body) =>
    [
        0x34080082,                                     // v_lshlrev_b32 v4, 2, v0
        0xE0301000, 0x80020104,                         // buffer_load_dword v1, v4, s[8:11], 0 offen
        0xE0301000 | (threads * 4), 0x80020304,         // buffer_load_dword v3, v4, s[8:11], 0 offen offset:threads * 4
        0xBF8C0000,                                     // s_waitcnt 0
        0x7D8A0680,                                     // v_cmp_ne_u32 vcc, 0, v3
        0x87FE6A7E,                                     // s_and_b64 exec, exec, vcc
        .. body.SelectMany(static words => words),
        .. storeEveryLane ? new[] { AllLanes } : [],
        0x7E0A0200,                                     // v_mov_b32 v5, s0
        0x7E0C0201,                                     // v_mov_b32 v6, s1
        0xE0701000 | (threads * 8), 0x80020504,         // buffer_store_dword v5, v4, s[8:11], 0 offen
        0xE0701000 | (threads * 12), 0x80020604,        // buffer_store_dword v6, v4, s[8:11], 0 offen
        0xBF810000,                                     // s_endpgm
    ];

    private static uint[][] ExactScan(Operation operation, bool swapped = false) =>
    [
        [SaveExec], Select(2, 1, operation.Identity), Rows(operation.Opcode, 2, 3, swapped), [RestoreExec],
        ReadLane(0, 2, 31), ReadLane(1, 2, 63),
    ];

    private static Gen5ComputeFixture Fixture(uint[] words, uint threads) => new("wave-scan", words, 8, (int)threads * 16);

    private static string Translate(uint[] words, bool reduce, uint threads = 64, uint threadCount = ShaderCompileRequest.UnboundedThreadCount,
        uint floatMode = FlushDenormals, bool ieeeMode = false, uint waveSize = 64) =>
        Compile(words, reduce, threads, threadCount, floatMode, ieeeMode, waveSize).Source;

    private static Gen5MslShader Compile(uint[] words, bool reduce, uint threads, uint threadCount = ShaderCompileRequest.UnboundedThreadCount,
        uint floatMode = FlushDenormals, bool ieeeMode = false, uint waveSize = 64)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(Fixture(words, threads), waveSize, threads, floatMode: floatMode, threadCountX: threadCount,
            ieeeMode: ieeeMode);
        // With the guest's minimum of two zeros and of denormals, which the inputs hold and the reductions keep.
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error,
            new Gen5MslCodegenOptions { WaveScanReductions = reduce, NativeFloatEdges = false }), error);
        return shader;
    }

    private static int Count(string source, string text) => source.Split(text).Length - 1;

    private static int Reductions(string source) =>
        Operations.Select(static operation => operation.Reduction).Distinct().Sum(call => Count(source, call));

    // ---- what is reduced and what is not ----

    [Theory]
    [MemberData(nameof(OperationNames))]
    public void EachOperation_IsOneReductionAHalf(string name)
    {
        var operation = Op(name);
        var words = Program(64, false, ExactScan(operation));
        var source = Translate(words, reduce: true);
        Assert.Equal(1, Count(source, operation.Reduction));
        Assert.Equal(1, Reductions(source));
        // Of NaNs only, one lane's bits are the answer.
        Assert.Equal(operation.IsFloat ? 1 : 0, Count(source, "simd_shuffle"));
        Assert.Equal(0, Reductions(Translate(words, reduce: false)));
    }

    public static TheoryData<string, uint[], int> Shapes()
    {
        const uint min = 0x0F, max = 0x10;
        const uint infinity = 0x7F800000;
        var shapes = new TheoryData<string, uint[], int>();
        void Add(string name, int reductions, params uint[][] body) => shapes.Add(name, Program(64, false, body), reductions);

        uint[][] Around(uint[] between, uint[] after) =>
        [
            [SaveExec], Select(2, 1, infinity), Step(min, 2, 1), Step(min, 2, 2), between, Step(min, 2, 4), Step(min, 2, 8), Exchange(3, 2),
            Vop2(min, 2, 0x102, 3), [RestoreExec], ReadLane(0, 2, 31), ReadLane(1, 2, 63), after,
        ];

        Add("exact", 1, ExactScan(Op("VMinF32")));
        Add("combined-from-the-other-row", 1, ExactScan(Op("VMinF32"), swapped: true));
        Add("one-read", 1, [SaveExec], Select(2, 1, infinity), Rows(min, 2, 3), [RestoreExec], ReadLane(0, 2, 63), [0xBE810380]);
        Add("read-again-later", 1, Around([], [0x7E0E0280, .. ReadLane(1, 2, 63)]));
        // v_mov_b32 v7, v1; v_mov_b32 v8, v3 before the exchange writes v3.
        Add("other-registers-between", 1, Around([0x7E0E0301, 0x7E100303], []));
        // v2 is written again for every lane that reads it.
        Add("register-written-again", 1, Around([], [0x7E040280, 0x7E0E0302, 0xE0701000 | 512, 0x80020704]));
        // Reads after unrelated work, and with every lane left on.
        Add("lanes-left-on", 1, [AllLanes], Select(2, 1, infinity), Rows(min, 2, 3), ReadLane(0, 2, 31), [0x7E0E0301], ReadLane(1, 2, 63));
        Add("two-scans", 2, [SaveExec], Select(2, 1, infinity), Select(5, 1, 0xFF800000), Rows(min, 2, 3), Rows(max, 5, 6), [RestoreExec],
            ReadLane(0, 2, 31), ReadLane(1, 5, 63));
        Add("two-sections", 2, [SaveExec], Select(2, 1, infinity), Rows(min, 2, 3), [RestoreExec], ReadLane(0, 2, 31),
            [SaveExecCopy], Select(5, 1, 0xFF800000), Rows(max, 5, 6), [RestoreExec], ReadLane(1, 5, 63));

        // v_mov_b32 v7, v2 reads what the scan left in each lane, and is stored.
        uint[] store7 = [0xE0701000 | 512, 0x80020704];
        Add("scan-read-by-the-lanes", 0, Around([], [0x7E0E0302, .. store7]));
        Add("exchanged-row-read-by-the-lanes", 0, Around([], [0x7E0E0303, .. store7]));
        Add("another-lane-read", 0, Around([], ReadLane(1, 2, 30)));
        Add("rows-read-before-the-end", 0, Around([0x7E0E0302], store7));
        Add("register-written-between", 0, Around([0x7E040280], []));
        // Only the lanes of the mask get a new v2; with every lane on, the others show the scan's.
        Add("written-again-by-some-lanes", 0, Around([], [0x7E040280, AllLanes, 0x7E0E0302, .. store7]));
        // s_cbranch_scc0 over nothing: the reads are in the next block.
        Add("reads-in-another-block", 0, [SaveExec], Select(2, 1, infinity), Rows(min, 2, 3), [RestoreExec, 0xBF068080, 0xBF840001, 0xBF800000],
            ReadLane(0, 2, 31), ReadLane(1, 2, 63));
        // The register is read only on one way out of a branch.
        Add("read-on-one-path", 0, Around([], [0xBF068080, 0xBF840003, 0x7E0E0302, .. store7]));

        Add("not-every-lane-on", 0, [0xBEEA247E], Select(2, 1, infinity), Rows(min, 2, 3), [RestoreExec], ReadLane(0, 2, 31), ReadLane(1, 2, 63));
        Add("lanes-off-before-the-end", 0, [SaveExec], Select(2, 1, infinity), Step(min, 2, 1), Step(min, 2, 2), Step(min, 2, 4), Step(min, 2, 8),
            [RestoreExec], Exchange(3, 2), Vop2(min, 2, 0x102, 3), ReadLane(0, 2, 31), ReadLane(1, 2, 63));
        // VCC is no copy of EXEC here: s_mov_b64 vcc, 0 came between.
        Add("copy-written", 0, [SaveExec, RestoreExec, 0xBEEA0480, SaveExecCopy], Select(2, 1, infinity), Rows(min, 2, 3), [RestoreExec],
            ReadLane(0, 2, 31), ReadLane(1, 2, 63));
        Add("steps-in-another-order", 0, [SaveExec], Select(2, 1, infinity), Step(min, 2, 2), Step(min, 2, 1), Step(min, 2, 4), Step(min, 2, 8),
            Exchange(3, 2), Vop2(min, 2, 0x102, 3), [RestoreExec], ReadLane(0, 2, 31), ReadLane(1, 2, 63));
        Add("a-step-missing", 0, [SaveExec], Select(2, 1, infinity), Step(min, 2, 1), Step(min, 2, 2), Step(min, 2, 4),
            Exchange(3, 2), Vop2(min, 2, 0x102, 3), [RestoreExec], ReadLane(0, 2, 31), ReadLane(1, 2, 63));
        // The DPP's BOUND_CTRL (bit 19) and a row mask that leaves row 0 out.
        Add("bound-control", 0, [SaveExec], Select(2, 1, infinity), Step(min, 2, 1), Step(min, 2, 2, 0xFF080000), Step(min, 2, 4), Step(min, 2, 8),
            Exchange(3, 2), Vop2(min, 2, 0x102, 3), [RestoreExec], ReadLane(0, 2, 31), ReadLane(1, 2, 63));
        Add("row-mask", 0, [SaveExec], Select(2, 1, infinity), Step(min, 2, 1), Step(min, 2, 2, 0xEF000000), Step(min, 2, 4), Step(min, 2, 8),
            Exchange(3, 2), Vop2(min, 2, 0x102, 3), [RestoreExec], ReadLane(0, 2, 31), ReadLane(1, 2, 63));
        Add("another-lane-exchanged", 0, [SaveExec], Select(2, 1, infinity), Step(min, 2, 1), Step(min, 2, 2), Step(min, 2, 4), Step(min, 2, 8),
            Exchange(3, 2, 128), Vop2(min, 2, 0x102, 3), [RestoreExec], ReadLane(0, 2, 31), ReadLane(1, 2, 63));
        Add("another-operation-combines", 0, [SaveExec], Select(2, 1, infinity), Step(min, 2, 1), Step(min, 2, 2), Step(min, 2, 4), Step(min, 2, 8),
            Exchange(3, 2), Vop2(max, 2, 0x102, 3), [RestoreExec], ReadLane(0, 2, 31), ReadLane(1, 2, 63));
        // The sum of floats depends on its order.
        Add("float-sum", 0, [SaveExec], Select(2, 1, 0), Rows(0x03, 2, 3), [RestoreExec], ReadLane(0, 2, 31), ReadLane(1, 2, 63));
        return shapes;
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void OnlyAScanNothingElseReads_IsReduced(string name, uint[] words, int reductions)
    {
        var reduced = Compile(words, reduce: true, 64);
        var written = Compile(words, reduce: false, 64);
        Assert.Equal((name, reductions), (name, Reductions(reduced.Source)));
        Assert.Equal(0, Reductions(written.Source));
        if (!RunsOnDevice())
        {
            return;
        }

        foreach (var (mask, data) in Inputs(64, new Random(7)))
        {
            Assert.Equal(Execute(written, data, mask, 64), Execute(reduced, data, mask, 64));
        }
    }

    [Fact]
    public void TwoReductionsShareOneBarrier()
    {
        var (_, words, _) = Shapes().Select(static row => ((string)row[0], (uint[])row[1], (int)row[2])).Single(static row => row.Item1 == "two-scans");
        var one = Translate(Program(64, false, ExactScan(Op("VMinF32"))), reduce: true);
        Assert.Equal(Count(one, "threadgroup_barrier"), Count(Translate(words, reduce: true), "threadgroup_barrier"));
    }

    // In IEEE mode a signalling NaN is quieted and wins, so the order of the steps shows; integers do not care.
    [Fact]
    public void AFloatScanInIeeeMode_StaysAScan()
    {
        Assert.Equal(0, Reductions(Translate(Program(64, false, ExactScan(Op("VMinF32"))), reduce: true, ieeeMode: true)));
        Assert.Equal(1, Reductions(Translate(Program(64, false, ExactScan(Op("VMinU32"))), reduce: true, ieeeMode: true)));
    }

    // The last wave of the group has no upper half, whose first scan a reduction would stand for.
    [Fact]
    public void AGroupThatIsNotWholeWaves_KeepsTheScan()
    {
        var words = Program(96, false, ExactScan(Op("VMinF32"), false));
        Assert.Equal(Translate(words, reduce: false, threads: 96), Translate(words, reduce: true, threads: 96));
    }

    [Fact]
    public void AWave32Program_IsLeftAsItIs()
    {
        var words = Program(64, false, ExactScan(Op("VMinU32")));
        Assert.Equal(Translate(words, reduce: false, waveSize: 32), Translate(words, reduce: true, waveSize: 32));
    }

    // The dispatch may end inside the group, so lanes are off at the start and the first write of v2 does not reach them.
    // With every lane on at the end they show what the scan left there.
    [Theory]
    [InlineData(ShaderCompileRequest.UnboundedThreadCount, 1)]
    [InlineData(40u, 0)]
    public void ALaneTheDispatchDidNotLaunch_KeepsTheScan(uint threadCount, int reductions)
    {
        uint[] words =
        [
            0x34080082, 0xE0301000, 0x80020104, 0xBF8C0000,
            SaveExec, .. Select(2, 1, 0x7F800000), .. Rows(0x0F, 2, 3), RestoreExec, .. ReadLane(0, 2, 31), .. ReadLane(1, 2, 63),
            0x7E040280,                     // v_mov_b32 v2, 0
            AllLanes,
            0xE0701000 | 512, 0x80020204,   // buffer_store_dword v2, v4, s[8:11], 0 offen offset:512
            0xBF810000,
        ];
        Assert.Equal(reductions, Reductions(Translate(words, reduce: true, threadCount: threadCount)));
    }

    // ---- lane by lane on the device ----

    public static TheoryData<string, uint, uint, bool> Runs()
    {
        var runs = new TheoryData<string, uint, uint, bool>();
        foreach (var operation in Operations)
        {
            foreach (var swapped in new[] { false, true })
            {
                runs.Add(operation.Name, 64, ShaderCompileRequest.UnboundedThreadCount, swapped);
            }

            runs.Add(operation.Name, 64, 41, false);        // the dispatch ends inside the wave
            runs.Add(operation.Name, 256, ShaderCompileRequest.UnboundedThreadCount, false);
            runs.Add(operation.Name, 256, 213, false);      // the last of four waves is not full
        }

        return runs;
    }

    [Theory]
    [MemberData(nameof(Runs))]
    public void EveryLaneReadsWhatTheScanLeaves(string name, uint threads, uint threadCount, bool swapped)
    {
        var operation = Op(name);
        // The lanes a cut-off group did not launch have no address of their own: in a group of several waves they would all
        // store over thread 0's words.
        foreach (var storeEveryLane in threads > 64 && threadCount < threads ? new[] { false } : [false, true])
        {
            foreach (var floatMode in operation.IsFloat ? new[] { FlushDenormals, KeepDenormals } : [FlushDenormals])
            {
                var words = Program(threads, storeEveryLane, ExactScan(operation, swapped));
                var reduced = Compile(words, reduce: true, threads, threadCount, floatMode);
                var written = Compile(words, reduce: false, threads, threadCount, floatMode);
                Assert.Equal(1, Reductions(reduced.Source));
                if (!RunsOnDevice())
                {
                    continue;
                }

                var index = 0;
                foreach (var (mask, data) in Inputs(threads, new Random((int)operation.Opcode)))
                {
                    var actual = Execute(reduced, data, mask, threads);
                    var scanned = Execute(written, data, mask, threads);
                    for (var thread = 0u; thread < threads; thread++)
                    {
                        var on = mask[thread] != 0 && thread < threadCount;
                        var stores = on || (storeEveryLane && thread < threadCount);
                        for (var half = 0u; half < 2; half++)
                        {
                            var at = (int)(threads * (2 + half) + thread);
                            var expected = stores ? Expected(operation, data, mask, threadCount, thread & ~63u, half, floatMode == KeepDenormals, swapped) : 0xCDCDCDCD;
                            Assert.True(!stores && thread >= threadCount || expected == actual[at], string.Create(CultureInfo.InvariantCulture,
                                $"{name} input {index} mode {floatMode:X} thread {thread} lane {31 + (32 * half)}: {actual[at]:X8}, expected {expected:X8}, the scan {scanned[at]:X8}"));
                        }
                    }

                    Assert.Equal(scanned, actual);
                    index++;
                }
            }
        }
    }

    // The scan of one half, step by step, as each lane runs it.
    private static uint Expected(Operation operation, uint[] data, uint[] mask, uint threadCount, uint wave, uint half, bool keepDenormals, bool swapped)
    {
        var lanes = new uint[32];
        for (var lane = 0u; lane < 32; lane++)
        {
            var thread = wave + (half * 32) + lane;
            lanes[lane] = thread < threadCount && mask[thread] != 0 ? data[thread] : operation.Identity;
        }

        foreach (var shift in new[] { 1, 2, 4, 8 })
        {
            lanes = [.. lanes.Select((own, lane) => (lane & 15) < shift ? own : operation.Combine(lanes[lane - shift], own, keepDenormals))];
        }

        return swapped ? operation.Combine(lanes[15], lanes[31], keepDenormals) : operation.Combine(lanes[31], lanes[15], keepDenormals);
    }

    private static readonly uint[] SpecialFloats =
    [
        0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000, 0x3F800000, 0xBF800000,
        0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001, 0x7FFFFFFF, 0xFFFFFFFF,
    ];

    private static IEnumerable<(uint[] Mask, uint[] Data)> Inputs(uint threads, Random random)
    {
        uint[] Fill(Func<uint, uint> word) => [.. Enumerable.Range(0, (int)threads).Select(thread => word((uint)thread))];
        uint Any() => (uint)random.NextInt64(1L << 32);
        uint Special() => SpecialFloats[random.Next(SpecialFloats.Length)];
        uint NaN() => (Any() & 0x803FFFFF) | 0x7F800001 | (Any() & 0x00400000);

        uint[][] masks =
        [
            Fill(static _ => 1u), Fill(static _ => 0u), Fill(static thread => thread & 1), Fill(static thread => (thread & 32) == 0 ? 1u : 0u),
            Fill(static thread => (thread & 32) != 0 ? 1u : 0u), Fill(static thread => (thread & 63) == 37 ? 1u : 0u), Fill(_ => Any() & 1),
        ];
        uint[][] values =
        [
            Fill(_ => Any()),
            Fill(_ => BitConverter.SingleToUInt32Bits((float)((random.NextDouble() - 0.5) * 1000))),
            Fill(_ => Special()),
            Fill(_ => (Any() & 0x807FFFFF)),                    // denormals and zeros
            Fill(_ => Any() & 0x80000000),                      // -0 and +0
            Fill(_ => NaN()),                                   // nothing but NaNs, each its own
            Fill(thread => (thread & 31) == 20 ? 0xC2280000 : NaN()),
            Fill(thread => 1u << (int)(thread & 31)),
            Fill(thread => ~(1u << (int)(thread & 31))),
        ];
        foreach (var data in values)
        {
            foreach (var mask in masks)
            {
                yield return (mask, data);
            }
        }
    }

    private static bool RunsOnDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return false;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        return true;
    }

    private static readonly Dictionary<string, nint> Libraries = [];

    private static uint[] Execute(Gen5MslShader shader, uint[] data, uint[] mask, uint threads)
    {
        string error;
        if (!Libraries.TryGetValue(shader.Source, out var library))
        {
            Assert.True(MetalNative.TryCompileLibrary(shader.Source, out library, out error), $"{error}\n{shader.Source}");
            Libraries.Add(shader.Source, library);
        }

        var bytes = Enumerable.Repeat((byte)0xCD, (int)threads * 16).ToArray();
        Buffer.BlockCopy(data, 0, bytes, 0, data.Length * 4);
        Buffer.BlockCopy(mask, 0, bytes, data.Length * 4, mask.Length * 4);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bytes, new byte[Resources.PushData.ByteSize],
            shader.ArgumentLayout!, threads, out var result, out error), error);
        var words = new uint[result.Length / 4];
        Buffer.BlockCopy(result, 0, words, 0, result.Length);
        return words;
    }
}
