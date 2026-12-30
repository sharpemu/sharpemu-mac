// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using SharpEmu.ShaderCompiler.Ir;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Tests;

// Gen5UnsignedRangeAnalysis: each rule that bounds an address, the programs it must not bound, and random programs run on a
// lane-level simulator, where every address a running lane reads has to lie in the range given for it.
public sealed class Gen5UnsignedRangeAnalysisTests(ITestOutputHelper output)
{
    private const uint Exec = 126;
    private const uint Vcc = 106;
    private const uint WholeDword = 6;

    private static Gen5Operand S(uint register) => Gen5Operand.Scalar(register);

    private static Gen5Operand V(uint register) => Gen5Operand.Vector(register);

    private static Gen5Operand C(uint value) => new(Gen5OperandKind.LiteralConstant, value);

    // -1 as a 64-bit scalar operand.
    private static readonly Gen5Operand AllLanes = new(Gen5OperandKind.EncodedConstant, 193);

    /// <summary>Builds a program of one-dword instructions; a branch names a label.</summary>
    private sealed class Code
    {
        private readonly List<(Gen5ShaderInstruction Instruction, string? Target)> _instructions = [];
        private readonly Dictionary<string, int> _labels = [];

        public Code Label(string name)
        {
            _labels.Add(name, _instructions.Count);
            return this;
        }

        public Code Op(string opcode, Gen5Operand destination, params Gen5Operand[] sources) => Add(opcode, [destination], sources, null);

        public Code With(Gen5InstructionControl control, string opcode, Gen5Operand destination, params Gen5Operand[] sources) =>
            Add(opcode, [destination], sources, control);

        public Code Compare(string opcode, Gen5Operand left, Gen5Operand right, uint? mask = null) =>
            Add(opcode, [], [left, right], mask is null ? null : new Gen5Vop3Control(0, 0, 0, false, 0, mask));

        public Code Branch(string opcode, string target) => Add(opcode, [], [], null, target);

        /// <summary>A read of LDS at a VGPR: the operand whose range is wanted.</summary>
        public Code Probe(uint address, uint destination = 200) =>
            Add("DsReadB32", [V(destination)], [V(address)], new Gen5DataShareControl(0, 0, false));

        public Code Add(string opcode, Gen5Operand[] destinations, Gen5Operand[] sources, Gen5InstructionControl? control, string? target = null)
        {
            var encoding = opcode switch
            {
                _ when opcode.StartsWith("Ds", StringComparison.Ordinal) => Gen5ShaderEncoding.Ds,
                _ when opcode.StartsWith("Global", StringComparison.Ordinal) => Gen5ShaderEncoding.Flat,
                _ when opcode.StartsWith("SCmpk", StringComparison.Ordinal) || opcode.EndsWith("kI32", StringComparison.Ordinal) => Gen5ShaderEncoding.Sopk,
                _ when opcode.StartsWith("SCmp", StringComparison.Ordinal) => Gen5ShaderEncoding.Sopc,
                _ when opcode.StartsWith("SCbranch", StringComparison.Ordinal) || opcode is "SBranch" or "SEndpgm" => Gen5ShaderEncoding.Sopp,
                _ when opcode.StartsWith("SLoad", StringComparison.Ordinal) => Gen5ShaderEncoding.Smem,
                _ when opcode.StartsWith('S') => sources.Length == 1 ? Gen5ShaderEncoding.Sop1 : Gen5ShaderEncoding.Sop2,
                _ when opcode.StartsWith("VCmp", StringComparison.Ordinal) => Gen5ShaderEncoding.Vopc,
                _ => sources.Length == 1 ? Gen5ShaderEncoding.Vop1 : sources.Length == 2 ? Gen5ShaderEncoding.Vop2 : Gen5ShaderEncoding.Vop3,
            };
            // SOPK takes its constant from the instruction word.
            var word = encoding == Gen5ShaderEncoding.Sopk ? sources[0].Value & 0xFFFF : 0;
            _instructions.Add((new Gen5ShaderInstruction((uint)_instructions.Count * 4, encoding, opcode, [word],
                encoding == Gen5ShaderEncoding.Sopk ? [] : sources, destinations, control), target));
            return this;
        }

        public Gen5ShaderProgram Program()
        {
            var end = new Gen5ShaderInstruction((uint)_instructions.Count * 4, Gen5ShaderEncoding.Sopp, "SEndpgm", [0], [], [], null);
            return new Gen5ShaderProgram(0, [.. _instructions.Select((entry, index) => entry.Target is null ? entry.Instruction
                : entry.Instruction with { Words = [(uint)(_labels[entry.Target] - index - 1) & 0xFFFF] }), end]);
        }
    }

    private static readonly Gen5UnsignedRangeEntry Entry = new((8, 8, 1), Wave32: false, AllLanesLaunch: true);

    private static Gen5Operand? Address(Gen5ShaderInstruction instruction) =>
        instruction.Opcode == "DsReadB32" ? instruction.Sources[0] : null;

    // The highest address of the program's one probe; null when its top bit may be set, which bounds nothing.
    private static uint? High(Code code, Gen5UnsignedRangeEntry? entry = null)
    {
        var program = code.Program();
        var probe = Assert.Single(program.Instructions, static instruction => instruction.Opcode == "DsReadB32");
        return Gen5UnsignedRangeAnalysis.Analyze(program, entry ?? Entry, Address).TryGetValue((probe.Pc, probe.Sources[0]), out var range) &&
            range.High <= int.MaxValue ? range.High : null;
    }

    // A load replaces its one run of registers and nothing behind it.
    [Theory]
    [InlineData("DsRead2B32", 2)]
    [InlineData("DsReadB64", 2)]
    [InlineData("DsReadB96", 3)]
    [InlineData("DsRead2B64", 4)]
    [InlineData("GlobalLoadDwordx2", 2)]
    [InlineData("GlobalLoadDwordx4", 4)]
    public void ALoadReplacesOnlyItsOwnRegisters(string opcode, int dwords)
    {
        for (uint behind = 0; behind <= dwords; behind++)
        {
            var code = new Code().Op("VMovB32", V(20 + behind), C(4))
                .Add(opcode, [.. Enumerable.Range(20, dwords).Select(static register => V((uint)register))], [V(9)],
                    opcode.StartsWith("Ds", StringComparison.Ordinal)
                        ? new Gen5DataShareControl(0, 1, false)
                        : new Gen5GlobalMemoryControl((uint)dwords, 9, 0, 20, 40, 0, Glc: false, Slc: false))
                .Probe(20 + behind);
            var program = code.Program();
            var probe = program.Instructions.Single(static instruction => instruction.Opcode == "DsReadB32");
            var found = Gen5UnsignedRangeAnalysis.Analyze(program, Entry, Address);
            Assert.Equal(behind == dwords, found.ContainsKey((probe.Pc, probe.Sources[0])));
        }
    }

    // Only a known width gives a field a lower bound: this one may be of no bits.
    [Fact]
    public void AFieldOfUnknownWidthMayBeZero()
    {
        Assert.Equal(8u, High(new Code().Op("VBfeU32", V(3), C(7), C(0), S(9)).Op("VSubU32", V(3), C(8), V(3)).Probe(3)));
        Assert.Equal(1u, High(new Code().Op("VBfeU32", V(3), C(7), C(0), C(3)).Op("VSubU32", V(3), C(8), V(3)).Probe(3)));
    }

    [Fact]
    public void TheThreadsPlaceInItsGroupIsBounded()
    {
        // v3 = (y * 8 + x) * 4 of an 8x8 group.
        var code = new Code().Op("VLshlAddU32", V(3), V(1), C(3), V(0)).Op("VLshlrevB32", V(3), C(2), V(3)).Probe(3);
        Assert.Equal(252u, High(code));
        Assert.Equal(1020u, High(code, Entry with { GroupSize = (8, 32, 1) }));
        Assert.Null(High(code, Entry with { GroupSize = null }));
    }

    public static TheoryData<string, uint?> Rules() => new()
    {
        { "and", 0xFC }, { "shift right", 0xFF }, { "field", 31 }, { "scalar field", 63 }, { "min", 100 }, { "signed min", null },
        { "signed clamp", 100 }, { "signed median", 100 }, { "add", 107 }, { "add that may wrap", null }, { "subtract", null },
        { "subtract below", 14 }, { "multiply", 84 }, { "or of apart bits", 0x37 }, { "select", 9 }, { "count below", 63 },
        { "first lane", 7 }, { "arithmetic shift", null }, { "unknown", null }, { "clamped add", null }, { "negated", null },
        { "sdwa byte", null }, { "neighbour lane", null }, { "written lane", null }, { "relative write", null }, { "scalar chain", 44 },
        { "constant in a k form", 35 },
    };

    [Theory]
    [MemberData(nameof(Rules))]
    public void ARuleBoundsWhatItProves(string rule, uint? high)
    {
        // v9 and s9 are unknown, v0 and v1 lie in 0..7.
        var plain = new Gen5Vop3Control(0, 0, 0, false, 0, null);
        var code = new Code();
        _ = rule switch
        {
            "and" => code.Op("VAndB32", V(3), C(0xFC), V(9)),
            "shift right" => code.Op("VLshrrevB32", V(3), C(24), V(9)),
            "field" => code.Op("VBfeU32", V(3), V(9), C(4), C(5)),
            "scalar field" => code.Op("SBfeU32", S(3), S(9), C(4 | (6 << 16))).Op("VMovB32", V(3), S(3)),
            "min" => code.Op("VMinU32", V(3), C(100), V(9)),
            // A negative number is the smaller one, and a large unsigned one.
            "signed min" => code.Op("VMinI32", V(3), C(100), V(9)),
            "signed clamp" => code.Op("VMaxI32", V(3), C(0), V(9)).Op("VMinI32", V(3), C(100), V(3)),
            "signed median" => code.Op("VMed3I32", V(3), V(9), C(0), C(100)),
            "add" => code.Op("VAddI32", V(3), C(100), V(0)),
            "add that may wrap" => code.Op("VAddI32", V(3), C(uint.MaxValue), V(0)),
            "subtract" => code.Op("VSubI32", V(3), V(0), C(1)),
            "subtract below" => code.Op("VAddI32", V(3), C(8), V(0)).Op("VSubI32", V(3), V(3), C(1)),
            "multiply" => code.Op("VMulU32U24", V(3), C(12), V(0)),
            "or of apart bits" => code.Op("VLshlOrU32", V(3), V(0), C(3), V(1)).Op("VAndB32", V(3), C(0x37), V(3)),
            "select" => code.Op("VCndmaskB32", V(3), V(0), C(9)),
            "count below" => code.Op("VMbcntLoU32B32", V(3), S(9), C(0)).Op("VMbcntHiU32B32", V(3), S(10), V(3)),
            "first lane" => code.Op("VReadfirstlaneB32", S(3), V(0)).Op("VMovB32", V(3), S(3)),
            "arithmetic shift" => code.Op("VAshrrevI32", V(3), C(24), V(9)),
            "unknown" => code.Op("VMovB32", V(3), V(9)),
            "clamped add" => code.With(plain with { Clamp = true }, "VAddI32", V(3), C(1), V(0)),
            "negated" => code.With(plain with { NegateMask = 1 }, "VMovB32", V(3), V(0)),
            "sdwa byte" => code.With(new Gen5SdwaControl(WholeDword, 0, 0, WholeDword, false, false, 0, 0, 0, false, null), "VMovB32", V(3), V(0)),
            "neighbour lane" => code.With(new Gen5DppControl(1, false, false, 0, 0, 15, 15), "VMovB32", V(3), V(0)),
            "written lane" => code.Op("VMovB32", V(3), V(0)).Op("VWritelaneB32", V(3), S(9), C(0)),
            "relative write" => code.Op("VMovB32", V(3), V(0)).Op("VMovreldB32", V(20), V(9)),
            "scalar chain" => code.Op("SAndB32", S(3), S(9), C(3)).Op("SMulI32", S(3), S(3), C(12)).Op("SAddU32", S(3), S(3), C(8)).Op("VMovB32", V(3), S(3)),
            _ => code.Op("SMovkI32", S(3), C(40)).Op("SAddkI32", S(3), C(0xFFFB)).Op("VMovB32", V(3), S(3)),
        };
        Assert.Equal(high, High(code.Probe(3)));
    }

    [Fact]
    public void AScalarComparisonBoundsTheWayItLeadsTo()
    {
        Code Guarded(string compare, string branch) => new Code().Op("SLoadDword", S(3), S(20))
            .Compare(compare, S(3), C(16)).Branch(branch, "past").Op("VMovB32", V(3), S(3)).Probe(3).Label("past");
        Assert.Equal(15u, High(Guarded("SCmpLtU32", "SCbranchScc0")));
        Assert.Equal(15u, High(Guarded("SCmpGeU32", "SCbranchScc1")));
        Assert.Equal(16u, High(Guarded("SCmpEqU32", "SCbranchScc0")));
        // The other way, and a comparison a negative number passes.
        Assert.Null(High(Guarded("SCmpLtU32", "SCbranchScc1")));
        Assert.Null(High(Guarded("SCmpLtI32", "SCbranchScc0")));
    }

    [Fact]
    public void AComparisonSaysNothingOfARegisterWrittenAfterIt()
    {
        var code = new Code().Compare("SCmpLtU32", S(3), C(16)).Op("SMovB32", S(3), S(9)).Branch("SCbranchScc0", "past")
            .Op("VMovB32", V(3), S(3)).Probe(3).Label("past");
        Assert.Null(High(code));
        // Nor one whose SCC another instruction replaced.
        code = new Code().Compare("SCmpLtU32", S(3), C(16)).Op("SAndB32", S(5), S(9), C(1)).Branch("SCbranchScc0", "past")
            .Op("VMovB32", V(3), S(3)).Probe(3).Label("past");
        Assert.Null(High(code));
        // Nor of the register its own mask overwrites: s3 holds half of the mask here.
        code = new Code().Compare("VCmpGtU32", C(16), S(3), mask: 2).Op("SAndSaveexecB64", S(20), S(2)).Op("VMovB32", V(3), S(3)).Probe(3);
        Assert.Null(High(code));
    }

    [Fact]
    public void ALaneMaskBoundsTheLanesItLeavesOn()
    {
        Assert.Equal(15u, High(new Code().Compare("VCmpxGtU32", C(16), V(9)).Probe(9)));
        Assert.Equal(15u, High(new Code().Compare("VCmpGtU32", C(16), V(9)).Op("SAndSaveexecB64", S(20), S(Vcc)).Probe(9)));
        Assert.Equal(15u, High(new Code().Compare("VCmpGtU32", C(16), V(9), mask: 30).Op("SAndB64", S(30), S(30), S(32))
            .Op("SMovB64", S(Exec), S(30)).Probe(9)));
        // The lanes that failed.
        Assert.Equal(15u, High(new Code().Compare("VCmpLeU32", C(16), V(9)).Op("SAndn2B64", S(Exec), S(Exec), S(Vcc)).Probe(9)));
        Assert.Equal(15u, High(new Code().Compare("VCmpLeU32", C(16), V(9)).Branch("SCbranchVccnz", "past").Probe(9).Label("past")));
        // After the lanes came back, and through a mask that holds others too.
        Assert.Null(High(new Code().Compare("VCmpGtU32", C(16), V(9)).Op("SAndSaveexecB64", S(20), S(Vcc)).Op("SMovB64", S(Exec), S(20)).Probe(9)));
        Assert.Null(High(new Code().Compare("VCmpGtU32", C(16), V(9), mask: 30).Op("SOrB64", S(30), S(30), S(32))
            .Op("SMovB64", S(Exec), S(30)).Probe(9)));
        Assert.Null(High(new Code().Compare("VCmpLeU32", C(16), V(9)).Branch("SCbranchVccz", "past").Probe(9).Label("past")));
    }

    // "The mask's off lanes failed" is about the lanes that ran the comparison. One that was off then has its bit clear too.
    [Fact]
    public void AComparisonDidNotFailInALaneThatWasOff()
    {
        var code = new Code().Op("SMovB64", S(20), S(Exec)).Compare("VCmpxGtU32", C(4), V(8)).Compare("VCmpLeU32", C(16), V(9))
            .Op("SMovB64", S(Exec), S(20)).Op("SAndn2B64", S(Exec), S(Exec), S(Vcc)).Probe(9);
        Assert.Null(High(code));
    }

    // No lane may be left: then what the mask says of an SGPR says nothing.
    [Fact]
    public void ALaneMaskDoesNotBoundAScalarRegister()
    {
        var code = new Code().Compare("VCmpxGtU32", C(16), S(9)).Op("SMovB64", S(Exec), AllLanes).Op("VMovB32", V(3), S(9)).Probe(3);
        Assert.Null(High(code));
    }

    [Fact]
    public void AWriteReachesOnlyTheRunningLanes()
    {
        // v3 = 4 where v9 < 16, still unknown elsewhere.
        Code If() => new Code().Compare("VCmpGtU32", C(16), V(9)).Op("SAndSaveexecB64", S(20), S(Vcc)).Op("VMovB32", V(3), C(4));
        Assert.Equal(4u, High(If().Probe(3)));
        Assert.Null(High(If().Op("SOrB64", S(Exec), S(Exec), S(20)).Probe(3)));
        Assert.Equal(7u, High(new Code().Op("VMovB32", V(3), V(0)).Compare("VCmpGtU32", C(16), V(9)).Op("SAndSaveexecB64", S(20), S(Vcc))
            .Op("VMovB32", V(3), C(4)).Op("SOrB64", S(Exec), S(Exec), S(20)).Probe(3)));
        // Written again once every lane runs, it does not remember what it held before the if.
        Assert.Equal(7u, High(new Code().Compare("VCmpGtU32", C(16), V(9)).Op("SAndSaveexecB64", S(20), S(Vcc)).Op("SMovB64", S(Exec), S(20))
            .Op("VMovB32", V(3), V(0)).Compare("VCmpGtU32", C(16), V(9)).Op("SAndSaveexecB64", S(20), S(Vcc)).Op("SMovB64", S(Exec), S(20)).Probe(3)));
    }

    // A lane the launch left off never saw the write, and may be turned on.
    [Fact]
    public void ALaneThatDidNotLaunchKeepsWhatItHad()
    {
        var code = new Code().Op("VMovB32", V(3), C(4)).Op("SMovB64", S(Exec), AllLanes).Probe(3);
        Assert.Equal(4u, High(code));
        Assert.Null(High(code, Entry with { AllLanesLaunch = false }));
    }

    // S_MOVK and S_ADDK are no comparisons, but may write EXEC all the same.
    [Fact]
    public void AScalarImmediateCanTurnLanesOn()
    {
        static Code Narrowed() => new Code().Op("SMovB64", S(20), S(Exec)).Compare("VCmpxGtU32", C(4), V(8)).Op("VMovB32", V(3), C(4));
        Assert.Equal(4u, High(Narrowed().Op("SMovkI32", S(21), C(15)).Probe(3)));
        Assert.Null(High(Narrowed().Op("SMovkI32", S(Exec), C(15)).Probe(3)));
        Assert.Null(High(Narrowed().Op("SAddkI32", S(Exec), C(1)).Probe(3)));
    }

    [Fact]
    public void ALoopsCounterIsBoundedByTheTestThatEndsIt()
    {
        // for (s3 = 0; s3 < 32; s3++) probe(s3 * 4)
        Code Loop(string compare, string step, uint stop = 32) => new Code().Op("SMovB32", S(3), C(0)).Label("head")
            .Compare(compare, S(3), C(stop)).Branch("SCbranchScc0", "done")
            .Op("SLshlB32", S(4), S(3), C(2)).Op("VMovB32", V(3), S(4)).Probe(3)
            .Op(step, S(3), S(3), C(1)).Branch("SBranch", "head").Label("done");
        Assert.Equal(124u, High(Loop("SCmpLtU32", "SAddU32")));
        Assert.Equal(124u, High(Loop("SCmpLtI32", "SAddU32")));
        // "Not equal" lets a counter that stepped over the end run on, and a counter that falls passes zero.
        Assert.Null(High(Loop("SCmpLgU32", "SAddU32")));
        Assert.Equal(124u, High(Loop("SCmpLtU32", "SSubU32")));
        Assert.Null(High(Loop("SCmpGeU32", "SSubU32", 0)));
    }

    [Fact]
    public void ALoopThatTestsAtItsEndIsBoundedToo()
    {
        Code Loop(Gen5Operand stop) => new Code().Op("SMovB32", S(3), C(0)).Label("head").Op("VMovB32", V(3), S(3)).Probe(3)
            .Op("SAddU32", S(3), S(3), C(4)).Compare("SCmpLtU32", S(3), stop).Branch("SCbranchScc1", "head");
        Assert.Equal(63u, High(Loop(C(64))));
        // The number of rounds is not known.
        Assert.Null(High(Loop(S(9))));
    }

    [Fact]
    public void ALoopWithoutATestOfItsCounterHasNoBound()
    {
        var code = new Code().Op("SMovB32", S(3), C(0)).Label("head").Op("VMovB32", V(3), S(3)).Probe(3)
            .Op("SAddU32", S(3), S(3), C(4)).Compare("SCmpLtU32", S(5), C(64)).Branch("SCbranchScc1", "head");
        Assert.Null(High(code));
        // Masked every round it has one.
        code = new Code().Op("SMovB32", S(3), C(0)).Label("head").Op("VMovB32", V(3), S(3)).Probe(3)
            .Op("SAddU32", S(3), S(3), C(4)).Op("SAndB32", S(3), S(3), C(0x7C)).Compare("SCmpLtU32", S(5), C(64)).Branch("SCbranchScc1", "head");
        Assert.Equal(0x7Cu, High(code));
    }

    [Fact]
    public void ALanesLoopIsBoundedByTheLanesThatStay()
    {
        // v3 = 0; do { exec &= v3 < 60; probe(v3); v3 += 4 } while (exec)
        var code = new Code().Op("VMovB32", V(3), C(0)).Label("head").Compare("VCmpxGtU32", C(60), V(3)).Branch("SCbranchExecz", "done")
            .Probe(3).Op("VAddI32", V(3), C(4), V(3)).Branch("SBranch", "head").Label("done");
        Assert.Equal(59u, High(code));
    }

    [Fact]
    public void AProgramWithAComputedJumpHasNoBounds() =>
        Assert.Null(High(new Code().Op("VMovB32", V(3), V(0)).Probe(3).Add("SSetpcB64", [], [S(30)], null)));

    // ---- random programs on a simulator ----

    private const int Lanes = 6;
    private const ulong AllMask = (1ul << Lanes) - 1;

    private static readonly Dictionary<string, (int Sources, Func<uint, uint, uint, uint> Apply)> Vector = new()
    {
        ["VMovB32"] = (1, static (a, _, _) => a),
        ["VNotB32"] = (1, static (a, _, _) => ~a),
        ["VFfblB32"] = (1, static (a, _, _) => a == 0 ? uint.MaxValue : (uint)BitOperations.TrailingZeroCount(a)),
        ["VAddI32"] = (2, static (a, b, _) => a + b),
        ["VSubI32"] = (2, static (a, b, _) => a - b),
        ["VSubrevI32"] = (2, static (a, b, _) => b - a),
        ["VMulLoU32"] = (2, static (a, b, _) => a * b),
        ["VMulU32U24"] = (2, static (a, b, _) => (a & 0xFFFFFF) * (b & 0xFFFFFF)),
        ["VMulI32I24"] = (2, static (a, b, _) => (uint)(((int)(a << 8) >> 8) * ((int)(b << 8) >> 8))),
        ["VMulHiU32"] = (2, static (a, b, _) => (uint)(((ulong)a * b) >> 32)),
        ["VAndB32"] = (2, static (a, b, _) => a & b),
        ["VOrB32"] = (2, static (a, b, _) => a | b),
        ["VXorB32"] = (2, static (a, b, _) => a ^ b),
        ["VLshlrevB32"] = (2, static (a, b, _) => b << (int)(a & 31)),
        ["VLshrrevB32"] = (2, static (a, b, _) => b >> (int)(a & 31)),
        ["VAshrrevI32"] = (2, static (a, b, _) => (uint)((int)b >> (int)(a & 31))),
        ["VMinU32"] = (2, static (a, b, _) => Math.Min(a, b)),
        ["VMaxU32"] = (2, static (a, b, _) => Math.Max(a, b)),
        ["VMinI32"] = (2, static (a, b, _) => (uint)Math.Min((int)a, (int)b)),
        ["VMaxI32"] = (2, static (a, b, _) => (uint)Math.Max((int)a, (int)b)),
        ["VBfmB32"] = (2, static (a, b, _) => ((1u << (int)(a & 31)) - 1) << (int)(b & 31)),
        ["VBcntU32B32"] = (2, static (a, b, _) => (uint)BitOperations.PopCount(a) + b),
        ["VAdd3U32"] = (3, static (a, b, c) => a + b + c),
        ["VMadU32U24"] = (3, static (a, b, c) => ((a & 0xFFFFFF) * (b & 0xFFFFFF)) + c),
        ["VMadI32I24"] = (3, static (a, b, c) => (uint)(((int)(a << 8) >> 8) * ((int)(b << 8) >> 8)) + c),
        ["VLshlAddU32"] = (3, static (a, b, c) => (a << (int)(b & 31)) + c),
        ["VAddLshlU32"] = (3, static (a, b, c) => (a + b) << (int)(c & 31)),
        ["VLshlOrU32"] = (3, static (a, b, c) => (a << (int)(b & 31)) | c),
        ["VAndOrB32"] = (3, static (a, b, c) => (a & b) | c),
        ["VOr3U32"] = (3, static (a, b, c) => a | b | c),
        ["VXor3B32"] = (3, static (a, b, c) => a ^ b ^ c),
        ["VXadU32"] = (3, static (a, b, c) => (a ^ b) + c),
        ["VBfiB32"] = (3, static (a, b, c) => (a & b) | (~a & c)),
        ["VBfeU32"] = (3, static (a, b, c) => (a >> (int)(b & 31)) & ((1u << (int)(c & 31)) - 1)),
        ["VMin3U32"] = (3, static (a, b, c) => Math.Min(Math.Min(a, b), c)),
        ["VMax3U32"] = (3, static (a, b, c) => Math.Max(Math.Max(a, b), c)),
        ["VMed3U32"] = (3, static (a, b, c) => new[] { a, b, c }.Order().ElementAt(1)),
        ["VMin3I32"] = (3, static (a, b, c) => (uint)Math.Min(Math.Min((int)a, (int)b), (int)c)),
        ["VMax3I32"] = (3, static (a, b, c) => (uint)Math.Max(Math.Max((int)a, (int)b), (int)c)),
        ["VMed3I32"] = (3, static (a, b, c) => (uint)new[] { (int)a, (int)b, (int)c }.Order().ElementAt(1)),
    };

    private static readonly Dictionary<string, Func<uint, uint, uint>> Scalar = new()
    {
        ["SAddU32"] = static (a, b) => a + b,
        ["SSubI32"] = static (a, b) => a - b,
        ["SMulI32"] = static (a, b) => a * b,
        ["SMulHiU32"] = static (a, b) => (uint)(((ulong)a * b) >> 32),
        ["SAndB32"] = static (a, b) => a & b,
        ["SAndn2B32"] = static (a, b) => a & ~b,
        ["SOrB32"] = static (a, b) => a | b,
        ["SXorB32"] = static (a, b) => a ^ b,
        ["SLshlB32"] = static (a, b) => a << (int)(b & 31),
        ["SLshrB32"] = static (a, b) => a >> (int)(b & 31),
        ["SAshrI32"] = static (a, b) => (uint)((int)a >> (int)(b & 31)),
        ["SBfmB32"] = static (a, b) => ((1u << (int)(a & 31)) - 1) << (int)(b & 31),
        ["SBfeU32"] = static (a, b) =>
        {
            var offset = (int)(b & 31);
            var width = Math.Min((int)((b >> 16) & 0x7F), 32 - offset);
            return (uint)(((ulong)a >> offset) & ((1ul << width) - 1));
        },
        ["SMinU32"] = Math.Min,
        ["SMaxU32"] = Math.Max,
        ["SMinI32"] = static (a, b) => (uint)Math.Min((int)a, (int)b),
        ["SMaxI32"] = static (a, b) => (uint)Math.Max((int)a, (int)b),
        ["SLshl2AddU32"] = static (a, b) => (a << 2) + b,
        ["SPackLlB32B16"] = static (a, b) => (a & 0xFFFF) | (b << 16),
    };

    private static readonly string[] Relations = ["Lt", "Le", "Eq", "Ne", "Ge", "Gt"];

    private static bool Holds(string opcode, uint a, uint b)
    {
        var order = opcode.EndsWith("I32", StringComparison.Ordinal) ? ((int)a).CompareTo((int)b) : a.CompareTo(b);
        return opcode[^5..^3] switch
        {
            "Lt" => order < 0,
            "Le" => order <= 0,
            "Eq" => order == 0,
            "Ne" or "Lg" => order != 0,
            "Ge" => order >= 0,
            _ => order > 0,
        };
    }

    // Registers in play: s3..s8 and v0..v8 numbers, s20..s31 lane masks; s40 up counts the loops' rounds.
    private sealed class Generator(Random random)
    {
        public readonly Code Code = new();
        private int _labels;

        private Gen5Operand Number()
        {
            uint[] constants = [0, 1, 2, 3, 4, 7, 8, 12, 15, 16, 31, 60, 63, 64, 100, 0xFF, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFC0, uint.MaxValue];
            return C(constants[random.Next(random.Next(3) == 0 ? constants.Length : 14)]);
        }

        private Gen5Operand ScalarSource() => random.Next(2) == 0 ? Number() : S((uint)random.Next(3, 9));

        private Gen5Operand Source() => random.Next(5) switch
        {
            0 => ScalarSource(),
            1 or 2 => Number(),
            _ => V((uint)random.Next(9)),
        };

        private uint Mask() => random.Next(4) == 0 ? Vcc : (uint)random.Next(10, 16) * 2;

        private string Label() => $"l{_labels++}";

        public void Block(int depth, int length)
        {
            for (var count = 0; count < length; count++)
            {
                Statement(depth);
            }
        }

        private void Compare(bool exec)
        {
            var opcode = (exec ? "VCmpx" : "VCmp") + Relations[random.Next(6)] + (random.Next(3) == 0 ? "I32" : "U32");
            var (left, right) = (Source(), V((uint)random.Next(9)));
            Code.Compare(opcode, random.Next(2) == 0 ? right : left, random.Next(2) == 0 ? right : left, exec ? null : Mask() is var mask && mask == Vcc ? null : mask);
        }

        private void Statement(int depth)
        {
            switch (random.Next(depth > 0 ? 34 : 26))
            {
                case < 11:
                {
                    var (opcode, (sources, _)) = Vector.ElementAt(random.Next(Vector.Count));
                    Code.Op(opcode, V((uint)random.Next(9)), [.. Enumerable.Range(0, sources).Select(_ => Source())]);
                    break;
                }
                case < 14:
                    Code.Op(Scalar.ElementAt(random.Next(Scalar.Count)).Key, S((uint)random.Next(3, 9)), ScalarSource(), ScalarSource());
                    break;
                case 14:
                    Code.Op("SLoadDword", S((uint)random.Next(3, 9)), S(50));
                    break;
                case 15:
                    Compare(exec: false);
                    break;
                case 16:
                    Compare(exec: random.Next(3) != 0);
                    break;
                case 17:
                    Code.Op(random.Next(3) switch { 0 => "SAndB64", 1 => "SOrB64", _ => "SAndn2B64" }, S(Mask()), S(random.Next(4) == 0 ? Exec : Mask()), S(random.Next(4) == 0 ? Exec : Mask()));
                    break;
                case 18 when random.Next(4) == 0:
                    Code.Op("SMovkI32", S(Exec), C((uint)random.Next((int)AllMask + 1)));
                    break;
                case 18:
                    Code.Op("SMovB64", S(random.Next(3) == 0 ? Exec : Mask()), random.Next(6) == 0 ? AllLanes : S(random.Next(3) == 0 ? Exec : Mask()));
                    break;
                case 19:
                    Code.Op("VCndmaskB32", V((uint)random.Next(9)), random.Next(2) == 0 ? [Source(), Source()] : [Source(), Source(), S(Mask())]);
                    break;
                case 20:
                    Code.Op("VReadfirstlaneB32", S((uint)random.Next(3, 9)), V((uint)random.Next(9)));
                    break;
                case 21:
                    switch (random.Next(5))
                    {
                        case 0: Code.Op("VWritelaneB32", V((uint)random.Next(9)), ScalarSource(), C((uint)random.Next(Lanes))); break;
                        case 1: Code.Op("SCselectB32", S((uint)random.Next(3, 9)), ScalarSource(), ScalarSource()); break;
                        case 2: Code.Op("SMovkI32", S((uint)random.Next(3, 9)), C((uint)random.Next(65536))); break;
                        case 3: Code.Op("SAddkI32", S((uint)random.Next(3, 9)), C((uint)random.Next(-70, 70) & 0xFFFF)); break;
                        default: Code.Op(random.Next(3) switch { 0 => "SAndSaveexecB64", 1 => "SAndn2SaveexecB64", _ => "SOrSaveexecB64" }, S(Mask()), S(Mask())); break;
                    }

                    break;
                case < 26:
                    Code.Probe((uint)random.Next(9));
                    break;
                case 26 or 27:
                {
                    // if (scalar comparison)
                    var (other, end) = (Label(), Label());
                    if (random.Next(3) == 0)
                    {
                        Code.Add("SCmpk" + Relations[random.Next(6)].Replace("Ne", "Lg", StringComparison.Ordinal) + (random.Next(2) == 0 ? "I32" : "U32"),
                            [S((uint)random.Next(3, 9))], [C((uint)random.Next(-70, 70) & 0xFFFF)], null);
                    }
                    else
                    {
                        Code.Compare("SCmp" + Relations[random.Next(6)].Replace("Ne", "Lg", StringComparison.Ordinal) + (random.Next(3) == 0 ? "I32" : "U32"), ScalarSource(), ScalarSource());
                    }

                    Block(0, random.Next(2));
                    Code.Branch(random.Next(2) == 0 ? "SCbranchScc0" : "SCbranchScc1", other);
                    Block(depth - 1, random.Next(1, 5));
                    Code.Branch("SBranch", end).Label(other);
                    Block(depth - 1, random.Next(0, 4));
                    Code.Label(end);
                    break;
                }
                case 28 or 29 or 30:
                {
                    // if (lane comparison), with an else at times
                    var saved = (uint)random.Next(10, 16) * 2;
                    var end = Label();
                    Compare(exec: false);
                    Code.Op("SAndSaveexecB64", S(saved), S(Mask()));
                    Block(depth - 1, random.Next(1, 5));
                    if (random.Next(2) == 0)
                    {
                        Code.Op("SAndn2B64", S(Exec), S(saved), S(Exec)).Branch(random.Next(2) == 0 ? "SCbranchExecz" : "SCbranchVccz", end);
                        Block(depth - 1, random.Next(1, 4));
                        Code.Label(end);
                    }

                    _ = random.Next(2) == 0 ? Code.Op("SMovB64", S(Exec), S(saved)) : Code.Op("SOrB64", S(Exec), S(Exec), S(saved));
                    break;
                }
                default:
                {
                    // A loop on a counter, tested at its head or at its end.
                    var (head, end) = (Label(), Label());
                    var counter = (uint)random.Next(3, 9);
                    var lanes = random.Next(3) == 0;
                    var step = C(new uint[] { 1, 4, 8, uint.MaxValue }[random.Next(8) / 2]);
                    var stop = C(new uint[] { 3, 16, 32, 100 }[random.Next(4)]);
                    var relation = random.Next(4) == 0 ? Relations[random.Next(6)] : "Lt";
                    Code.Op(lanes ? "VMovB32" : "SMovB32", lanes ? V(counter) : S(counter), C(0)).Label(head);
                    if (lanes)
                    {
                        Code.Compare("VCmpx" + relation + "U32", V(counter), stop).Branch("SCbranchExecz", end);
                        Block(depth - 1, random.Next(1, 4));
                        Code.Op("VAddI32", V(counter), step, V(counter)).Branch("SBranch", head).Label(end);
                        break;
                    }

                    var compare = "SCmp" + relation.Replace("Ne", "Lg", StringComparison.Ordinal) + (random.Next(3) == 0 ? "I32" : "U32");
                    var early = random.Next(2) == 0;
                    if (early)
                    {
                        Code.Compare(compare, S(counter), stop).Branch("SCbranchScc0", end);
                    }

                    Code.Op("VMovB32", V(counter), S(counter));
                    Block(depth - 1, random.Next(1, 4));
                    Code.Op("SAddU32", S(counter), S(counter), step);
                    if (early)
                    {
                        Code.Branch("SBranch", head);
                    }
                    else
                    {
                        Code.Compare(compare, S(counter), stop).Branch("SCbranchScc1", head);
                    }

                    Code.Label(end);
                    break;
                }
            }
        }
    }

    /// <summary>Runs a program lane by lane and reports every address a running lane probes.</summary>
    private static void Simulate(Gen5ShaderProgram program, Random random, bool allLaunch, Action<Gen5ShaderInstruction, uint> probed)
    {
        var instructions = program.Instructions;
        var s = new uint[128];
        var v = new uint[256, Lanes];
        uint Unknown() => random.Next(3) == 0 ? (uint)random.Next(128) : (uint)random.NextInt64(1L << 32);
        for (var register = 0; register < 128; register++)
        {
            s[register] = Unknown();
        }

        for (var lane = 0; lane < Lanes; lane++)
        {
            for (var register = 0; register < 256; register++)
            {
                v[register, lane] = register < 2 ? (uint)random.Next(8) : register == 2 ? 0 : Unknown();
            }
        }

        // A mask's lanes past the wave's do not exist.
        ulong Pair(uint register) => (s[register] | ((ulong)s[register + 1] << 32)) & AllMask;
        void SetPair(uint register, ulong value) => (s[register], s[register + 1]) = ((uint)value, (uint)(value >> 32));
        SetPair(Exec, allLaunch ? AllMask : 1 + (ulong)random.Next((int)AllMask));
        var scc = random.Next(2) == 0;
        var at = 0;
        for (var steps = 0; steps < 3000; steps++)
        {
            var instruction = instructions[at];
            var opcode = instruction.Opcode;
            var exec = Pair(Exec);
            uint Read(Gen5Operand operand, int lane) => operand.Kind switch
            {
                Gen5OperandKind.VectorRegister => v[operand.Value, lane],
                Gen5OperandKind.ScalarRegister => s[operand.Value],
                _ => operand.Value,
            };
            ulong ReadPair(Gen5Operand operand) => operand == AllLanes ? AllMask : Pair(operand.Value);
            uint A(int lane = 0) => Read(instruction.Sources[0], lane);
            uint B(int lane = 0) => Read(instruction.Sources[1], lane);
            void Write(Func<int, uint> value)
            {
                var values = Enumerable.Range(0, Lanes).Select(value).ToArray();
                for (var lane = 0; lane < Lanes; lane++)
                {
                    if ((exec >> lane & 1) != 0)
                    {
                        v[instruction.Destinations[0].Value, lane] = values[lane];
                    }
                }
            }

            var next = at + 1;
            var target = at + 1 + (short)(instruction.Words[0] & 0xFFFF);
            switch (opcode)
            {
                case "SEndpgm":
                    return;
                case "SBranch": next = target; break;
                case "SCbranchScc0": next = scc ? next : target; break;
                case "SCbranchScc1": next = scc ? target : next; break;
                case "SCbranchVccz": next = Pair(Vcc) == 0 ? target : next; break;
                case "SCbranchVccnz": next = Pair(Vcc) != 0 ? target : next; break;
                case "SCbranchExecz": next = exec == 0 ? target : next; break;
                case "DsReadB32":
                    for (var lane = 0; lane < Lanes; lane++)
                    {
                        if ((exec >> lane & 1) != 0)
                        {
                            probed(instruction, A(lane));
                        }
                    }

                    Write(_ => Unknown());
                    break;
                case "SLoadDword": s[instruction.Destinations[0].Value] = Unknown(); break;
                case "SMovB32": s[instruction.Destinations[0].Value] = A(); break;
                case "SMovkI32": s[instruction.Destinations[0].Value] = (uint)(short)instruction.Words[0]; break;
                case "SAddkI32":
                    s[instruction.Destinations[0].Value] += (uint)(short)instruction.Words[0];
                    scc = random.Next(2) == 0;
                    break;
                case "SCselectB32": s[instruction.Destinations[0].Value] = scc ? A() : B(); break;
                case "SMovB64": SetPair(instruction.Destinations[0].Value, ReadPair(instruction.Sources[0])); break;
                case "SAndB64" or "SOrB64" or "SAndn2B64":
                {
                    var (left, right) = (ReadPair(instruction.Sources[0]), ReadPair(instruction.Sources[1]));
                    var result = opcode switch { "SAndB64" => left & right, "SOrB64" => left | right, _ => left & ~right };
                    SetPair(instruction.Destinations[0].Value, result);
                    scc = result != 0;
                    break;
                }
                case "SAndSaveexecB64" or "SAndn2SaveexecB64" or "SOrSaveexecB64":
                {
                    var source = ReadPair(instruction.Sources[0]);
                    SetPair(instruction.Destinations[0].Value, exec);
                    var result = opcode switch { "SAndSaveexecB64" => source & exec, "SOrSaveexecB64" => source | exec, _ => source & ~exec };
                    SetPair(Exec, result);
                    scc = result != 0;
                    break;
                }
                case "VReadfirstlaneB32":
                    s[instruction.Destinations[0].Value] = A(exec == 0 ? 0 : BitOperations.TrailingZeroCount(exec));
                    break;
                case "VWritelaneB32": v[instruction.Destinations[0].Value, B()] = A(); break;
                case "VCndmaskB32":
                {
                    var mask = Pair(instruction.Sources.Count > 2 ? instruction.Sources[2].Value : Vcc);
                    Write(lane => (mask >> lane & 1) != 0 ? B(lane) : A(lane));
                    break;
                }
                case var _ when opcode.StartsWith("SCmpk", StringComparison.Ordinal):
                    scc = Holds(opcode, s[instruction.Destinations[0].Value],
                        opcode.EndsWith("I32", StringComparison.Ordinal) ? (uint)(short)instruction.Words[0] : instruction.Words[0]);
                    break;
                case var _ when opcode.StartsWith("SCmp", StringComparison.Ordinal):
                    scc = Holds(opcode, A(), B());
                    break;
                case var _ when opcode.StartsWith("VCmp", StringComparison.Ordinal):
                {
                    var mask = 0ul;
                    for (var lane = 0; lane < Lanes; lane++)
                    {
                        mask |= (exec >> lane & 1) != 0 && Holds(opcode, A(lane), B(lane)) ? 1ul << lane : 0;
                    }

                    SetPair(opcode.StartsWith("VCmpx", StringComparison.Ordinal) ? Exec
                        : instruction.Control is Gen5Vop3Control { ScalarDestination: { } named } ? named : Vcc, mask);
                    break;
                }
                case var _ when Vector.TryGetValue(opcode, out var vector):
                    Write(lane => vector.Apply(A(lane), vector.Sources > 1 ? B(lane) : 0, vector.Sources > 2 ? Read(instruction.Sources[2], lane) : 0));
                    break;
                case var _ when Scalar.TryGetValue(opcode, out var scalar):
                {
                    var writes = !opcode.StartsWith("SMul", StringComparison.Ordinal) && opcode is not ("SBfmB32" or "SPackLlB32B16");
                    s[instruction.Destinations[0].Value] = scalar(A(), B());
                    scc = writes ? random.Next(2) == 0 : scc;
                    break;
                }
                default:
                    throw new InvalidOperationException(opcode);
            }

            at = next;
        }
    }

    [Fact]
    public void NoRunningLaneReadsOutsideTheRangeGiven()
    {
        int probes = 0, bounded = 0, reads = 0;
        for (var seed = 0; seed < 1000; seed++)
        {
            var random = new Random(seed);
            var generator = new Generator(random);
            generator.Block(depth: 3, length: random.Next(4, 16));
            var program = generator.Code.Program();
            var allLaunch = seed % 3 != 0;
            var ranges = Gen5UnsignedRangeAnalysis.Analyze(program, Entry with { AllLanesLaunch = allLaunch }, Address);
            var probesHere = program.Instructions.Count(static instruction => instruction.Opcode == "DsReadB32");
            probes += probesHere;
            bounded += ranges.Values.Count(static range => range.High != uint.MaxValue);
            for (var run = 0; run < 6; run++)
            {
                Simulate(program, random, allLaunch, (instruction, address) =>
                {
                    reads++;
                    Assert.True(!ranges.TryGetValue((instruction.Pc, instruction.Sources[0]), out var range) || range.Contains(address),
                        $"seed {seed}: pc 0x{instruction.Pc:X} reads {address} outside {range}\n" +
                        string.Join('\n', program.Instructions.Select(static i => $"{i.Pc:X}: {i.Opcode} {string.Join(',', i.Destinations)} <- {string.Join(',', i.Sources)} {(i.Encoding is Gen5ShaderEncoding.Sopp or Gen5ShaderEncoding.Sopk ? $"[{(short)i.Words[0]}]" : "")} {(i.Control as Gen5Vop3Control)?.ScalarDestination}")));
                });
            }
        }

        output.WriteLine($"{probes} probes, {bounded} bounded, {reads} addresses read");
        // The check means something only while a good part of the probes gets a bound.
        Assert.True(bounded > probes / 5, $"{bounded} of {probes} probes bounded");
        Assert.True(reads > 50_000, $"{reads} addresses read");
    }
}
