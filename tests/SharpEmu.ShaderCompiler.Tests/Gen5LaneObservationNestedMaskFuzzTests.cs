// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Differential fuzz of Gen5LaneObservationAnalysis(nestedMasks); pins that the nested-mask rules never drop a
// guard an inactive lane depends on (written during the review of SHARPEMU_MSL_UNOBSERVED_NESTED).
// Random wave64 and wave32 programs (saves, narrowings, restores, ELSE forms, mask edits between save and restore,
// half-pair writes, non-subset selects, loops, execz skips, lane-local and implicit-LOD image reads) run on a
// lane-level simulator twice: every write guarded, and every write the plan calls unobserved done in all lanes
// (what the translator emits). Any difference in a value a lane reads (an active lane, or a quad neighbour an
// implicit-LOD sample takes derivatives from) is a counterexample.

using System.Text;
using SharpEmu.ShaderCompiler.Ir;
using Xunit;
using Xunit.Abstractions;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests;

public sealed class Gen5LaneObservationNestedMaskFuzzTests(ITestOutputHelper output)
{
    private const uint Exec = 126;
    private const uint Vcc = 106;
    private const uint ImageData = 10;
    private static readonly uint[] Pairs = [20, 22, 24, Vcc];

    // The masks of a 32-lane wave under singleWrites, neighbours among them: a compare writes VCC_LO and leaves VCC_HI.
    private static readonly uint[] SingleMasks = [20, 21, Vcc + 1, 22, Vcc];

    private enum K
    {
        VAdd, CmpxLe, CmpLeVcc, SaveMov, SaveAnd, SaveAndn2, SaveCsel, SccSet, MaskOr, MaskMov, MaskAndExec,
        Restore, Else, XorElse, Endif, AndSaveexec, Andn2SaveexecElse, XorSaveexecElse, NarrowVcc, Execnz, Execz,
        // Added: attacks on the subset/ELSE rules and the image rule.
        SaveMovLo, SetHi, CselOther, MaskNot, MaskLshl, MaskXor, OrSaveexec, Orn2Saveexec, AndExecNarrow, RestoreLo,
        ImgLocal, ImgImplicit, MaskAndn2Exec,
        // exactLanes only: loads and DPP operations whose results the translator then leaves unguarded.
        DppZero, DppKeep, DppRows, DppInactive, Dpp8, BufLoad, BufLoadHalf,
        // spilledMasks only: masks parked in the lanes of v14 and v15 (B the VGPR, C the lane), relative reads and the
        // entry of a whole-wave section, whose reductions start from an identity in the lanes it woke; EXEC made of two
        // saved masks; and first-lane reads with the waterfall loops around them.
        Identity, FirstLane, CmpxEqMask, Scc1,
        ExecAnd, ExecAndn2, AndSaveexecOf, WholeWave, Park, ParkExec, ParkZero, ParkAnyLane, Reload, ReloadAnyLane, RelRead, RelReadAny,
    }

    // The M0 values the simulator picks from, which the analysis is told for RelRead and not for RelReadAny.
    private const uint M0 = 124;
    private static readonly uint[] M0Values = [0, 2];

    private sealed record Op(K Kind, uint A = 0, uint B = 0, uint C = 0) { public int Target = -1; }

    private sealed class Gen(Random random, bool exact = false, bool spilled = false, bool oneRegister = false)
    {
        private readonly uint[] _masks = oneRegister ? SingleMasks : Pairs;
        public readonly List<Op> Ops = [];
        private int _counters;

        private uint V() => (uint)random.Next(1, 7);
        private uint P() => _masks[random.Next(_masks.Length)];

        private uint Lane() => (uint)random.Next(3) * 7;

        private void Spilled(int depth)
        {
            var parked = 14u + (uint)random.Next(2);
            switch (random.Next(depth > 0 ? 21 : 15))
            {
                case 0: Ops.Add(new Op(K.Park, P(), parked, Lane())); break;
                case 1: Ops.Add(new Op(K.Reload, P(), parked, Lane())); break;
                case 2: Ops.Add(new Op(K.ParkExec, 0, parked, Lane())); break;
                case 3: Ops.Add(new Op(random.Next(2) == 0 ? K.ParkZero : K.ParkAnyLane, P(), parked, Lane())); break;
                case 4: Ops.Add(new Op(K.ReloadAnyLane, P(), parked)); break;
                case 5: Ops.Add(new Op(random.Next(2) == 0 ? K.VAdd : K.RelRead, parked, V() % 4 + 1)); break;
                case 6: Ops.Add(new Op(K.VAdd, V(), parked)); break;
                case 7: Ops.Add(new Op(K.RelReadAny, V(), V() % 4 + 1)); break;
                case 8 or 9: Ops.Add(new Op(K.RelRead, V(), V() % 4 + 1)); break;
                case 12: Ops.Add(new Op(random.Next(2) == 0 ? K.ExecAnd : K.ExecAndn2, P(), P())); break;
                case 13 or 14: Ops.Add(new Op(K.FirstLane, P(), V())); break;
                case 15 or 16 or 17:
                {
                    // A waterfall loop over the values of a register: the lanes with the first one's run the body.
                    var (outer, rest, value, index) = (_masks[0], _masks[1], _masks[3], V());
                    Ops.Add(new Op(K.SaveMov, outer));
                    Ops.Add(new Op(K.SaveMov, rest));
                    var head = Ops.Count;
                    Ops.Add(new Op(K.FirstLane, value, index));
                    Ops.Add(new Op(K.CmpxEqMask, value, index));
                    for (var count = random.Next(1, 5); count > 0; count--)
                    {
                        Ops.Add(random.Next(6) == 0 ? new Op(K.FirstLane, value, V()) : new Op(K.VAdd, V(), V()));
                    }

                    Ops.Add(new Op(K.MaskAndn2Exec, rest, rest));
                    Ops.Add(new Op(K.Restore, rest));
                    Ops.Add(new Op(K.Scc1) { Target = head });
                    Ops.Add(new Op(K.Restore, outer));
                    break;
                }
                case 18 or 19:
                {
                    // One where a part of the lanes runs the body, and the loop goes on with the rest.
                    var (outer, saved, part) = (_masks[0], _masks[1], _masks[3]);
                    Ops.Add(new Op(K.SaveMov, outer));
                    var head = Ops.Count;
                    Ops.Add(new Op(K.CmpLeVcc, (uint)random.Next(0, 8), V()));
                    Ops.Add(new Op(K.MaskMov, part, Vcc));
                    Ops.Add(new Op(K.AndSaveexecOf, saved, part));
                    for (var count = random.Next(1, 5); count > 0; count--)
                    {
                        Ops.Add(new Op(random.Next(4) == 0 ? K.BufLoad : K.VAdd, V(), V()));
                    }

                    Ops.Add(new Op(random.Next(8) == 0 ? K.ExecAnd : K.ExecAndn2, saved, part));
                    Ops.Add(new Op(K.Execnz) { Target = head });
                    Ops.Add(new Op(K.Restore, outer));
                    break;
                }

                case 10 or 11:
                {
                    // A reduction over the whole wave; now and then its saved mask or another one changes in it.
                    var saved = P();
                    Ops.Add(new Op(K.WholeWave, saved));
                    if (random.Next(3) != 0)
                    {
                        Ops.Add(new Op(K.Identity, V(), V(), random.Next(8) == 0 ? P() : saved));
                    }

                    for (var count = random.Next(1, 5); count > 0; count--)
                    {
                        Ops.Add(random.Next(8) switch
                        {
                            0 => new Op(K.MaskMov, P(), P()),
                            1 => new Op(K.Park, P(), parked, Lane()),
                            2 => new Op(K.VAdd, 14u + (uint)random.Next(2), V()),
                            3 => new Op(K.DppZero, V(), V()),
                            4 => new Op(K.Reload, P(), parked, Lane()),
                            5 => new Op(K.VAdd, 9, V()),
                            _ => new Op(K.VAdd, V(), V()),
                        });
                    }

                    Ops.Add(new Op(K.Restore, random.Next(8) == 0 ? P() : saved));
                    break;
                }

                default:
                {
                    // An if under register pressure: the saved EXEC is parked, its SGPR reused, and reloaded for the
                    // restore, into another SGPR as a rule.
                    var saved = _masks[random.Next(3)];
                    var lane = Lane();
                    Ops.Add(new Op(K.CmpLeVcc, (uint)random.Next(0, 8), V()));
                    Ops.Add(new Op(K.AndSaveexec, saved));
                    Ops.Add(new Op(K.Park, saved, parked, lane));
                    if (random.Next(3) != 0)
                    {
                        Ops.Add(new Op(K.MaskMov, saved, P()));
                    }

                    Block(depth - 1, random.Next(1, 5));
                    var loaded = _masks[random.Next(3)];
                    Ops.Add(new Op(K.Reload, loaded, parked, lane));
                    Ops.Add(new Op(random.Next(3) switch { 0 => K.Restore, 1 => K.Endif, _ => K.Else }, loaded));
                    break;
                }
            }
        }

        public void Block(int depth, int length)
        {
            for (var i = 0; i < length; i++)
            {
                if (spilled && random.Next(3) == 0)
                {
                    Spilled(depth);
                    continue;
                }

                if (exact && random.Next(5) == 0)
                {
                    Ops.Add(new Op(K.DppZero + random.Next(7), V(), V()));
                    continue;
                }

                var roll = random.Next(depth > 0 ? 38 : 34);
                switch (roll)
                {
                    case <= 5: Ops.Add(new Op(K.VAdd, V(), V())); break;
                    case 6: Ops.Add(new Op(K.VAdd, 9, V())); break; // a read
                    case 7: Ops.Add(new Op(K.CmpxLe, (uint)random.Next(0, 8), V())); break;
                    case 8: Ops.Add(new Op(K.CmpLeVcc, (uint)random.Next(0, 8), V())); break;
                    case 9: Ops.Add(new Op(K.SaveMov, P())); break;
                    case 10: Ops.Add(new Op(K.SaveAnd, P(), P())); break;
                    case 11: Ops.Add(new Op(K.SaveAndn2, P(), P())); break;
                    case 12: Ops.Add(new Op(K.SccSet)); Ops.Add(new Op(K.SaveCsel, P())); break;
                    case 13: Ops.Add(new Op(random.Next(2) == 0 ? K.MaskOr : K.MaskMov, P(), P())); break;
                    case 14: Ops.Add(new Op(K.Restore, P())); break;
                    case 15: Ops.Add(new Op(random.Next(2) == 0 ? K.Else : K.XorElse, P())); break;
                    case 16: Ops.Add(new Op(K.Endif, P())); break;
                    case 17: Ops.Add(new Op(K.AndSaveexec, P())); break;
                    case 18: Ops.Add(new Op(random.Next(2) == 0 ? K.Andn2SaveexecElse : K.XorSaveexecElse, P(), P())); break;
                    case 19: Ops.Add(new Op(K.NarrowVcc)); break;
                    case 20: Ops.Add(new Op(K.MaskAndExec, P(), P())); break;
                    case 21: Ops.Add(new Op(K.VAdd, 9, V())); break;
                    case 22: Ops.Add(new Op(K.SaveMovLo, P())); break;
                    case 23: Ops.Add(new Op(K.SetHi, P())); break;
                    case 24: Ops.Add(new Op(K.SccSet)); Ops.Add(new Op(K.CselOther, P(), P())); break;
                    case 25: Ops.Add(new Op(random.Next(3) switch { 0 => K.MaskNot, 1 => K.MaskLshl, _ => K.MaskXor }, P(), P())); break;
                    case 26: Ops.Add(new Op(random.Next(2) == 0 ? K.OrSaveexec : K.Orn2Saveexec, P(), P())); break;
                    case 27: Ops.Add(new Op(K.AndExecNarrow, P())); break;
                    case 28: Ops.Add(new Op(K.RestoreLo, P())); break;
                    case 29: Ops.Add(new Op(K.ImgLocal, V())); break;
                    case 30: Ops.Add(new Op(K.ImgImplicit, V())); break;
                    case 31: Ops.Add(new Op(K.VAdd, V(), ImageData)); break;
                    case 32: Ops.Add(new Op(K.MaskAndn2Exec, P(), P())); break;
                    case 33: If(depth); break; // also at depth 0: a flat if
                    case 34: If(depth); break;
                    case 35: IfElse(depth); break;
                    case 36: Loop(depth); break;
                    default: Skip(depth); break;
                }
            }
        }

        private void If(int depth)
        {
            var p = P();
            switch (random.Next(4))
            {
                case 0:
                    Ops.Add(new Op(K.SaveMov, p));
                    Ops.Add(new Op(K.CmpxLe, (uint)random.Next(0, 8), V()));
                    break;
                case 1:
                    // The DS form: S_CSELECT s, EXEC, 0 then V_CMPX.
                    Ops.Add(new Op(K.SccSet));
                    Ops.Add(new Op(K.SaveCsel, p));
                    Ops.Add(new Op(K.CmpxLe, (uint)random.Next(0, 8), V()));
                    break;
                default:
                    Ops.Add(new Op(K.CmpLeVcc, (uint)random.Next(0, 8), V()));
                    p = p == Vcc ? 20 : p;
                    Ops.Add(new Op(K.AndSaveexec, p));
                    break;
            }

            Block(Math.Max(depth - 1, 0), random.Next(1, 5));
            Ops.Add(new Op(random.Next(2) == 0 ? K.Restore : K.Endif, p));
        }

        private void IfElse(int depth)
        {
            var p = _masks[random.Next(3)];
            Ops.Add(new Op(K.CmpLeVcc, (uint)random.Next(0, 8), V()));
            Ops.Add(new Op(K.AndSaveexec, p));
            Block(depth - 1, random.Next(1, 4));
            Ops.Add(new Op(random.Next(3) switch { 0 => K.Else, 1 => K.XorElse, _ => K.Andn2SaveexecElse }, p, p));
            if (Ops[^1].Kind == K.Andn2SaveexecElse)
            {
                // s[q] = exec; exec = s[p] & ~exec: the join then restores s[p].
                Ops[^1] = new Op(K.Andn2SaveexecElse, _masks[(Array.IndexOf(_masks, p) + 1) % 3], p);
            }

            Block(depth - 1, random.Next(1, 4));
            Ops.Add(new Op(random.Next(2) == 0 ? K.Endif : K.Restore, p));
        }

        private void Loop(int depth)
        {
            if (_counters >= 2)
            {
                return;
            }

            var counter = 12u + (uint)_counters++;
            var p = _masks[random.Next(3)];
            Ops.Add(new Op(K.SaveMov, p));
            var head = Ops.Count;
            Block(depth - 1, random.Next(1, 4));
            Ops.Add(new Op(K.VAdd, counter, counter));
            Ops.Add(new Op(K.CmpLeVcc, (uint)random.Next(2, 7), counter));
            Ops.Add(new Op(K.NarrowVcc));
            Ops.Add(new Op(K.Execnz) { Target = head });
            if (random.Next(3) != 0)
            {
                Ops.Add(new Op(K.Restore, p));
            }
        }

        private void Skip(int depth)
        {
            var branch = new Op(K.Execz);
            Ops.Add(branch);
            Block(depth - 1, random.Next(1, 4));
            branch.Target = Ops.Count;
        }
    }

    private static Gen5ShaderInstruction ImageOp(uint pc, string opcode, uint address) =>
        new(pc, Gen5ShaderEncoding.Mimg, opcode, [0u, 0u],
            [Gen5Operand.Vector(address), Gen5Operand.Scalar(40), Gen5Operand.Scalar(48)], [Gen5Operand.Vector(ImageData)],
            new Gen5ImageControl(1, address, [address, address + 1], ImageData, 40, 48, 1, false, Glc: false, Slc: false, A16: false, D16: false));

    private const uint RowRor1 = 0x121;
    private const uint Reverse8 = 7 | (6 << 3) | (5 << 6) | (4 << 9) | (3 << 12) | (2 << 15) | (1 << 18);

    private static Gen5ShaderInstruction DppMove(uint pc, Op o, Gen5InstructionControl control) =>
        new(pc, Gen5ShaderEncoding.Vop1, "VMovB32", [0u, 0u], [Gen5Operand.Vector(o.B)], [Gen5Operand.Vector(o.A)], control);

    private static Gen5ShaderInstruction BufferLoad(uint pc, string opcode, Op o) =>
        new(pc, Gen5ShaderEncoding.Mubuf, opcode, [0u, 0u],
            [Gen5Operand.Vector(o.B), Gen5Operand.Scalar(40)], [Gen5Operand.Vector(o.A)],
            new Gen5BufferMemoryControl(1, o.B, o.A, 40, 0, IndexEnabled: true, OffsetEnabled: false, Glc: false, Slc: false));

    private static readonly Gen5Vop3Control NoModifiers = new(0, 0, 0, false, 0, null);

    private static Gen5ShaderInstruction WriteLane(uint pc, Op o, Gen5Operand value, Gen5Operand lane) =>
        new(pc, Gen5ShaderEncoding.Vop3, "VWritelaneB32", [0u, 0u], [value, lane], [Gen5Operand.Vector(o.B)], NoModifiers);

    private static Gen5ShaderInstruction ReadLane(uint pc, Op o, Gen5Operand lane) =>
        new(pc, Gen5ShaderEncoding.Vop3, "VReadlaneB32", [0u, 0u], [Gen5Operand.Vector(o.B), lane], [Gen5Operand.Scalar(o.A)], NoModifiers);

    private static Gen5ShaderInstruction RelativeRead(uint pc, Op o) =>
        new(pc, Gen5ShaderEncoding.Vop1, "VMovrelsB32", [0u], [Gen5Operand.Vector(o.B), Gen5Operand.Scalar(M0)], [Gen5Operand.Vector(o.A)], null);

    private static Dictionary<uint, uint[]> KnownOffsets(List<Op> ops, uint[] pcs) =>
        ops.Select((op, index) => (op, index)).Where(item => item.op.Kind == K.RelRead).ToDictionary(item => pcs[item.index], _ => M0Values);

    private static (Gen5ShaderInstruction[] Code, uint[] Pcs) Build(List<Op> ops, bool wave32)
    {
        var pcs = new uint[ops.Count + 1];
        for (var i = 0; i <= ops.Count; i++)
        {
            pcs[i] = (uint)i * 8;
        }

        var w = wave32 ? "B32" : "B64";
        var exec = Gen5Operand.Scalar(Exec);
        Gen5Operand S(uint r) => Gen5Operand.Scalar(r);
        var code = new Gen5ShaderInstruction[ops.Count + 1];
        for (var i = 0; i < ops.Count; i++)
        {
            var o = ops[i];
            var pc = pcs[i];
            code[i] = o.Kind switch
            {
                K.VAdd => Vop2(pc, "VAddU32", o.A, Operand(1), Gen5Operand.Vector(o.B)),
                K.CmpxLe => Vopc(pc, "VCmpxLeU32", Operand(o.A), o.B),
                K.CmpLeVcc => Vopc(pc, "VCmpLeU32", Operand(o.A), o.B),
                K.SaveMov => Sop1(pc, "SMov" + w, o.A, exec),
                K.SaveAnd => Sop2(pc, "SAnd" + w, o.A, exec, S(o.B)),
                K.SaveAndn2 => Sop2(pc, "SAndn2" + w, o.A, exec, S(o.B)),
                K.SaveCsel => Sop2(pc, "SCselect" + w, o.A, exec, new Gen5Operand(Gen5OperandKind.EncodedConstant, 128)),
                K.SccSet => Sopc(pc, "SCmpLgU32", S(30), Operand(0)),
                K.MaskOr => Sop2(pc, "SOr" + w, o.A, S(o.A), S(o.B)),
                K.MaskMov => Sop1(pc, "SMov" + w, o.A, S(o.B)),
                K.MaskAndExec => Sop2(pc, "SAnd" + w, o.A, S(o.B), exec),
                K.Restore => Sop1(pc, "SMov" + w, Exec, S(o.A)),
                K.Else => Sop2(pc, "SAndn2" + w, Exec, S(o.A), exec),
                K.XorElse => Sop2(pc, "SXor" + w, Exec, S(o.A), exec),
                K.Endif => Sop2(pc, "SOr" + w, Exec, exec, S(o.A)),
                K.AndSaveexec => Sop1(pc, "SAndSaveexec" + w, o.A, S(Vcc)),
                K.Andn2SaveexecElse => Sop1(pc, "SAndn2Saveexec" + w, o.A, S(o.B)),
                K.XorSaveexecElse => Sop1(pc, "SXorSaveexec" + w, o.A, S(o.B)),
                K.NarrowVcc => Sop2(pc, "SAndn2" + w, Exec, exec, S(Vcc)),
                K.Execnz => Branch(pc, "SCbranchExecnz", checked((short)(((long)pcs[o.Target] - (pc + 4)) / 4))),
                K.Execz => Branch(pc, "SCbranchExecz", checked((short)(((long)pcs[o.Target] - (pc + 4)) / 4))),
                K.SaveMovLo => Sop1(pc, "SMovB32", o.A, exec),
                K.SetHi => Sop1(pc, "SMovB32", o.A + 1, Gen5Operand.Source(193)),
                K.CselOther => Sop2(pc, "SCselect" + w, o.A, exec, S(o.B)),
                K.MaskNot => Sop1(pc, "SNot" + w, o.A, S(o.A)),
                K.MaskLshl => Sop2(pc, "SLshl" + w, o.A, S(o.A), Operand(1)),
                K.MaskXor => Sop2(pc, "SXor" + w, o.A, S(o.A), S(o.B)),
                K.OrSaveexec => Sop1(pc, "SOrSaveexec" + w, o.A, S(o.B)),
                K.Orn2Saveexec => Sop1(pc, "SOrn2Saveexec" + w, o.A, S(o.B)),
                K.AndExecNarrow => Sop2(pc, "SAnd" + w, Exec, exec, S(o.A)),
                K.RestoreLo => Sop1(pc, "SMovB32", Exec, S(o.A)),
                K.ImgLocal => ImageOp(pc, "ImageSampleLz", o.A),
                K.ImgImplicit => ImageOp(pc, "ImageSample", o.A),
                K.MaskAndn2Exec => Sop2(pc, "SAndn2" + w, o.A, S(o.B), exec),
                K.DppZero => DppMove(pc, o, new Gen5DppControl(RowRor1, false, true, 0, 0, 0xF, 0xF)),
                K.DppKeep => DppMove(pc, o, new Gen5DppControl(RowRor1, false, false, 0, 0, 0xF, 0xF)),
                K.DppRows => DppMove(pc, o, new Gen5DppControl(RowRor1, false, true, 0, 0, 0xF, 0x1)),
                K.DppInactive => DppMove(pc, o, new Gen5DppControl(RowRor1, true, true, 0, 0, 0xF, 0xF)),
                K.Dpp8 => DppMove(pc, o, new Gen5Dpp8Control(Reverse8, false)),
                K.BufLoad => BufferLoad(pc, "BufferLoadDword", o),
                K.BufLoadHalf => BufferLoad(pc, "BufferLoadShortD16", o),
                K.ExecAnd => Sop2(pc, "SAnd" + w, Exec, S(o.A), S(o.B)),
                K.ExecAndn2 => Sop2(pc, "SAndn2" + w, Exec, S(o.A), S(o.B)),
                K.AndSaveexecOf => Sop1(pc, "SAndSaveexec" + w, o.A, S(o.B)),
                K.Identity => new(pc, Gen5ShaderEncoding.Vop3, "VCndmaskB32", [0u, 0u], [Operand(0), Gen5Operand.Vector(o.B), S(o.C)], [Gen5Operand.Vector(o.A)], NoModifiers),
                K.FirstLane => new(pc, Gen5ShaderEncoding.Vop1, "VReadfirstlaneB32", [0u], [Gen5Operand.Vector(o.B)], [S(o.A)], null),
                K.CmpxEqMask => Vopc(pc, "VCmpxEqU32", S(o.A), o.B),
                K.Scc1 => Branch(pc, "SCbranchScc1", checked((short)(((long)pcs[o.Target] - (pc + 4)) / 4))),
                K.WholeWave => Sop1(pc, "SOrn2Saveexec" + w, o.A, exec),
                K.Park => WriteLane(pc, o, S(o.A), Operand(o.C)),
                K.ParkExec => WriteLane(pc, o, exec, Operand(o.C)),
                K.ParkZero => WriteLane(pc, o, Operand(0), Operand(o.C)),
                K.ParkAnyLane => WriteLane(pc, o, S(o.A), S(30)),
                K.Reload => ReadLane(pc, o, Operand(o.C)),
                K.ReloadAnyLane => ReadLane(pc, o, S(30)),
                K.RelRead or K.RelReadAny => RelativeRead(pc, o),
                _ => throw new InvalidOperationException(),
            };
        }

        code[^1] = EndProgram(pcs[^1]);
        return (code, pcs);
    }

    private sealed class Machine(ulong full)
    {
        public ulong ExecMask = full;
        public readonly Dictionary<uint, ulong> S = [];
        public readonly uint[,] V = new uint[32, 64];
        public bool Scc;
    }

    // Returns the trace of every vector value a lane reads, or null when the step budget runs out.
    private static List<(int, int, uint)>? Run(List<Op> ops, Gen5VectorObservationPlan? plan, uint[] pcs, int seed, bool wave32, bool exact = false)
    {
        // What an unguarded write leaves in a lane that is off: nothing any lane may ever read.
        const uint Junk = 0xDEAD_0000;
        var lanes = wave32 ? 32 : 64;
        var full = wave32 ? 0xFFFF_FFFFul : ulong.MaxValue;
        var random = new Random(seed);
        var m = new Machine(full);
        for (var r = 0; r < 32; r++)
        {
            for (var lane = 0; lane < 64; lane++)
            {
                m.V[r, lane] = (uint)random.Next(0, 8);
            }
        }

        for (var r = 12; r <= 13; r++)
        {
            for (var lane = 0; lane < 64; lane++)
            {
                m.V[r, lane] = (uint)random.Next(0, 4);
            }
        }

        foreach (var p in Pairs)
        {
            m.S[p] = (((ulong)(uint)random.Next() << 32) | (uint)random.Next()) & full;
        }

        var s30 = (uint)random.Next(0, 2);
        var m0 = M0Values[seed & 1];
        foreach (var p in SingleMasks.Except(Pairs))
        {
            m.S[p] = (uint)random.Next() & full;
        }

        var trace = new List<(int, int, uint)>();
        var steps = 0;
        void Set(uint p, ulong value) => m.S[p] = value & full;
        for (var i = 0; i < ops.Count;)
        {
            if (++steps > 4000)
            {
                return null;
            }

            var o = ops[i];
            var e = m.ExecMask;
            var next = i + 1;
            switch (o.Kind)
            {
                case K.VAdd:
                {
                    var all = plan is not null && plan.UnobservedWrites(pcs[i]).Contains(o.A);
                    var values = new uint[64];
                    for (var lane = 0; lane < lanes; lane++)
                    {
                        values[lane] = m.V[o.B, lane] + 1;
                        if (((e >> lane) & 1) != 0)
                        {
                            trace.Add((i, lane, m.V[o.B, lane]));
                        }
                    }

                    for (var lane = 0; lane < lanes; lane++)
                    {
                        if (((e >> lane) & 1) != 0 || (all && !exact))
                        {
                            m.V[o.A, lane] = values[lane];
                        }
                        else if (all)
                        {
                            m.V[o.A, lane] = Junk + (uint)lane;
                        }
                    }

                    break;
                }
                case K.ImgLocal:
                case K.ImgImplicit:
                {
                    // Guarded result (image writes are never planned). An implicit-LOD sample reads the
                    // addresses of the whole quad, inactive lanes included.
                    var values = new uint[64];
                    for (var lane = 0; lane < lanes; lane++)
                    {
                        if (((e >> lane) & 1) == 0)
                        {
                            continue;
                        }

                        var first = o.Kind == K.ImgImplicit ? lane & ~3 : lane;
                        var last = o.Kind == K.ImgImplicit ? first + 3 : lane;
                        uint sum = 0;
                        for (var source = first; source <= last; source++)
                        {
                            for (var component = 0u; component < 2; component++)
                            {
                                var value = m.V[o.A + component, source];
                                trace.Add((i, lane * 1000 + source * 10 + (int)component, value));
                                sum = sum * 7 + value;
                            }
                        }

                        values[lane] = sum;
                    }

                    var unguarded = exact && plan is not null && plan.UnobservedWrites(pcs[i]).Contains(ImageData);
                    for (var lane = 0; lane < lanes; lane++)
                    {
                        if (((e >> lane) & 1) != 0)
                        {
                            m.V[ImageData, lane] = values[lane];
                        }
                        else if (unguarded)
                        {
                            m.V[ImageData, lane] = Junk + (uint)lane;
                        }
                    }

                    break;
                }
                case K.DppZero:
                case K.DppKeep:
                case K.DppRows:
                case K.DppInactive:
                case K.Dpp8:
                case K.BufLoad:
                case K.BufLoadHalf:
                {
                    var unguarded = plan is not null && plan.UnobservedWrites(pcs[i]).Contains(o.A);
                    var values = new uint[64];
                    for (var lane = 0; lane < lanes; lane++)
                    {
                        if (((e >> lane) & 1) == 0)
                        {
                            continue;
                        }

                        uint Reading(uint register, int at)
                        {
                            trace.Add((i, lane * 1000 + at, m.V[register, at]));
                            return m.V[register, at];
                        }

                        var from = o.Kind == K.Dpp8 ? lane ^ 7 : (lane & ~15) | ((lane + 15) & 15);
                        var on = ((e >> from) & 1) != 0;
                        values[lane] = o.Kind switch
                        {
                            K.BufLoad => Reading(o.B, lane) * 5 % 8,
                            // The high half stays.
                            K.BufLoadHalf => (Reading(o.A, lane) & 0xFFFF_0000) | (Reading(o.B, lane) * 3 % 8),
                            K.DppRows when lane >> 4 != 0 => Reading(o.A, lane),
                            K.DppKeep when !on => Reading(o.A, lane),
                            K.DppInactive => Reading(o.B, from),
                            _ => on ? Reading(o.B, from) : 0,
                        };
                    }

                    for (var lane = 0; lane < lanes; lane++)
                    {
                        if (((e >> lane) & 1) != 0)
                        {
                            m.V[o.A, lane] = values[lane];
                        }
                        else if (unguarded)
                        {
                            m.V[o.A, lane] = Junk + (uint)lane;
                        }
                    }

                    break;
                }
                case K.RelRead:
                case K.RelReadAny:
                {
                    var unguarded = plan is not null && plan.UnobservedWrites(pcs[i]).Contains(o.A);
                    for (var lane = 0; lane < lanes; lane++)
                    {
                        if (((e >> lane) & 1) != 0)
                        {
                            trace.Add((i, lane, m.V[o.B + m0, lane]));
                            m.V[o.A, lane] = m.V[o.B + m0, lane];
                        }
                        else if (unguarded)
                        {
                            m.V[o.A, lane] = Junk + (uint)lane;
                        }
                    }

                    break;
                }
                case K.ExecAnd: m.ExecMask = m.S[o.A] & m.S[o.B]; break;
                case K.ExecAndn2: m.ExecMask = m.S[o.A] & ~m.S[o.B] & full; break;
                case K.AndSaveexecOf: { var part = m.S[o.B]; Set(o.A, e); m.ExecMask = part & e; break; }
                case K.Identity:
                {
                    var unguarded = plan is not null && plan.UnobservedWrites(pcs[i]).Contains(o.A);
                    var mask = m.S[o.C];
                    for (var lane = 0; lane < lanes; lane++)
                    {
                        if (((e >> lane) & 1) == 0)
                        {
                            m.V[o.A, lane] = unguarded ? Junk + (uint)lane : m.V[o.A, lane];
                            continue;
                        }

                        // The value a lane does not select plays no part.
                        var selected = ((mask >> lane) & 1) != 0;
                        if (selected)
                        {
                            trace.Add((i, lane, m.V[o.B, lane]));
                        }

                        m.V[o.A, lane] = selected ? m.V[o.B, lane] : 0;
                    }

                    break;
                }
                case K.FirstLane:
                {
                    // Lane 0 when none is on.
                    var lane = e == 0 ? 0 : System.Numerics.BitOperations.TrailingZeroCount(e);
                    trace.Add((i, lane, m.V[o.B, lane]));
                    Set(o.A, (m.S[o.A] & ~0xFFFF_FFFFul) | m.V[o.B, lane]);
                    break;
                }
                case K.CmpxEqMask:
                {
                    ulong equal = 0;
                    for (var lane = 0; lane < lanes; lane++)
                    {
                        if (((e >> lane) & 1) != 0)
                        {
                            trace.Add((i, lane, m.V[o.B, lane]));
                            equal |= m.V[o.B, lane] == (uint)m.S[o.A] ? 1ul << lane : 0;
                        }
                    }

                    m.ExecMask = equal;
                    break;
                }
                case K.Scc1: if (m.Scc) next = o.Target; break;
                case K.WholeWave: Set(o.A, e); m.ExecMask = full; break;
                case K.Park: m.V[o.B, o.C] = (uint)m.S[o.A]; break;
                case K.ParkExec: m.V[o.B, o.C] = (uint)e; break;
                case K.ParkZero: m.V[o.B, o.C] = 0; break;
                case K.ParkAnyLane: m.V[o.B, s30] = (uint)m.S[o.A]; break;
                case K.Reload:
                case K.ReloadAnyLane:
                {
                    // One lane, whether it runs or not; the low half of a wave64 mask.
                    var lane = o.Kind == K.Reload ? o.C : s30;
                    trace.Add((i, (int)lane, m.V[o.B, lane]));
                    Set(o.A, (m.S[o.A] & ~0xFFFF_FFFFul) | m.V[o.B, lane]);
                    break;
                }
                case K.CmpxLe:
                case K.CmpLeVcc:
                {
                    ulong result = 0;
                    for (var lane = 0; lane < lanes; lane++)
                    {
                        if (((e >> lane) & 1) != 0)
                        {
                            trace.Add((i, lane, m.V[o.B, lane]));
                            if (o.A <= m.V[o.B, lane])
                            {
                                result |= 1ul << lane;
                            }
                        }
                    }

                    if (o.Kind == K.CmpxLe) m.ExecMask = result; else Set(Vcc, result);
                    break;
                }
                case K.SaveMov: Set(o.A, e); break;
                case K.SaveAnd: Set(o.A, e & m.S[o.B]); break;
                case K.SaveAndn2: Set(o.A, e & ~m.S[o.B]); break;
                case K.SaveCsel: Set(o.A, m.Scc ? e : 0); break;
                case K.SccSet: m.Scc = s30 != 0; break;
                case K.MaskOr: Set(o.A, m.S[o.A] | m.S[o.B]); break;
                case K.MaskMov: Set(o.A, m.S[o.B]); break;
                case K.MaskAndExec: Set(o.A, m.S[o.B] & e); break;
                case K.Restore: m.ExecMask = m.S[o.A]; break;
                case K.Else: m.ExecMask = m.S[o.A] & ~e & full; break;
                case K.XorElse: m.ExecMask = (m.S[o.A] ^ e) & full; break;
                case K.Endif: m.ExecMask = e | m.S[o.A]; break;
                case K.AndSaveexec: { var vcc = m.S[Vcc]; Set(o.A, e); m.ExecMask = vcc & e; break; }
                case K.Andn2SaveexecElse: { var src = m.S[o.B]; Set(o.A, e); m.ExecMask = src & ~e & full; break; }
                case K.XorSaveexecElse: { var src = m.S[o.B]; Set(o.A, e); m.ExecMask = (src ^ e) & full; break; }
                case K.NarrowVcc: m.ExecMask = e & ~m.S[Vcc]; break;
                case K.Execnz: if (e != 0) next = o.Target; break;
                case K.Execz: if (e == 0) next = o.Target; break;
                case K.SaveMovLo:
                    // S_MOV_B32 s[p], EXEC_LO: in wave32 the whole mask; in wave64 the low half only.
                    Set(o.A, (m.S[o.A] & ~0xFFFF_FFFFul) | (e & 0xFFFF_FFFFul));
                    break;
                case K.SetHi:
                    // S_MOV_B32 s[p+1], -1: the high half of a wave64 mask; not part of a wave32 mask.
                    // In wave32 it is the next register, another mask under singleWrites.
                    if (wave32)
                    {
                        Set(o.A + 1, full);
                    }

                    Set(o.A, m.S[o.A] | 0xFFFF_FFFF_0000_0000ul);
                    break;
                case K.CselOther: Set(o.A, m.Scc ? e : m.S[o.B]); break;
                case K.MaskNot: Set(o.A, ~m.S[o.A]); break;
                case K.MaskLshl: Set(o.A, m.S[o.A] << 1); break;
                case K.MaskXor: Set(o.A, m.S[o.A] ^ m.S[o.B]); break;
                case K.OrSaveexec: { var src = m.S[o.B]; Set(o.A, e); m.ExecMask = (src | e) & full; break; }
                case K.Orn2Saveexec: { var src = m.S[o.B]; Set(o.A, e); m.ExecMask = (src | ~e) & full; break; }
                case K.MaskAndn2Exec: Set(o.A, m.S[o.B] & ~e); m.Scc = m.S[o.A] != 0; break;
                case K.AndExecNarrow: m.ExecMask = e & m.S[o.A]; break;
                case K.RestoreLo:
                    // S_MOV_B32 EXEC_LO, s[p]: wave64 keeps EXEC_HI.
                    m.ExecMask = ((e & ~0xFFFF_FFFFul) | (m.S[o.A] & 0xFFFF_FFFFul)) & full;
                    break;
            }

            i = next;
        }

        return trace;
    }

    // Each seed is a program of its own, so the seeds share out over the processors.
    private static (int Checked, long Planned, long Baseline) OverSeeds(int first, int last, Func<int, (int Checked, long Planned, long Baseline)> check)
    {
        var gate = new object();
        var total = (Checked: 0, Planned: 0L, Baseline: 0L);
        Parallel.For(first, last + 1, () => (Checked: 0, Planned: 0L, Baseline: 0L),
            (seed, _, sum) =>
            {
                var one = check(seed);
                return (sum.Checked + one.Checked, sum.Planned + one.Planned, sum.Baseline + one.Baseline);
            },
            sum =>
            {
                lock (gate)
                {
                    total = (total.Checked + sum.Checked, total.Planned + sum.Planned, total.Baseline + sum.Baseline);
                }
            });
        return total;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RandomProgramsNeverReadAClobberedValue(bool wave32)
    {
        var (checkedPrograms, planned, baselinePlanned) = OverSeeds(1, 40000, seed =>
        {
            var checkedPrograms = 0;
            var random = new Random(seed);
            var gen = new Gen(random);
            if (random.Next(3) != 0)
            {
                gen.Ops.Add(new Op(K.CmpxLe, (uint)random.Next(0, 4), 1));
            }

            gen.Block(3, random.Next(3, 14));
            var (code, pcs) = Build(gen.Ops, wave32);
            var plan = Gen5LaneObservationAnalysis.Analyze(Program(code), wave32, trackLaneSpills: true,
                trackWholeWave: true, nestedMasks: true);
            if (plan is null)
            {
                return default;
            }

            var baseline = Gen5LaneObservationAnalysis.Analyze(Program(code), wave32, trackLaneSpills: true,
                trackWholeWave: true, nestedMasks: false);
            for (var input = 0; input < 6; input++)
            {
                var reference = Run(gen.Ops, null, pcs, seed * 31 + input, wave32);
                if (reference is null)
                {
                    break;
                }

                var test = Run(gen.Ops, plan, pcs, seed * 31 + input, wave32)!;
                if (!reference.SequenceEqual(test))
                {
                    var text = new StringBuilder();
                    for (var i = 0; i < gen.Ops.Count; i++)
                    {
                        text.AppendLine($"{pcs[i],4}: {gen.Ops[i].Kind} {gen.Ops[i].A} {gen.Ops[i].B} target={gen.Ops[i].Target} unobserved={plan.UnobservedWrites(pcs[i]).Count}");
                    }

                    var first = reference.Zip(test).Select((pair, index) => (pair, index)).FirstOrDefault(x => x.pair.First != x.pair.Second);
                    Assert.Fail($"wave32={wave32} seed {seed} input {input}: first difference at trace {first.index}: {first.pair.First} vs {first.pair.Second}\n{text}");
                }

                checkedPrograms++;
            }

            return (checkedPrograms, plan.WriteCount, baseline?.WriteCount ?? 0);
        });

        output.WriteLine($"wave32={wave32}: checked {checkedPrograms} program/input pairs, {planned} planned unobserved writes (nested off: {baselinePlanned})");
        Assert.True(checkedPrograms > 10000);
        Assert.True(planned > baselinePlanned, "the fuzz must reach writes only the nested rules elide");
    }

    // The same for exactLanes: exact register sets, masks EXEC covers and masks followed through mask operations,
    // with the results of loads, samples and DPP operations unguarded too.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RandomProgramsNeverReadAClobberedValue_WithExactLanes(bool wave32)
    {
        var (checkedPrograms, planned, nestedPlanned) = OverSeeds(1, 40000, seed =>
        {
            var checkedPrograms = 0;
            var planned = 0L;
            var nestedPlanned = 0L;
            var random = new Random(seed ^ 0x5EED0000);
            var gen = new Gen(random, exact: true);
            if (random.Next(3) != 0)
            {
                gen.Ops.Add(new Op(K.CmpxLe, (uint)random.Next(0, 4), 1));
            }

            gen.Block(3, random.Next(3, 16));
            var (code, pcs) = Build(gen.Ops, wave32);
            var plan = Gen5LaneObservationAnalysis.Analyze(Program(code), wave32, trackLaneSpills: true,
                trackWholeWave: true, nestedMasks: true, exactLanes: true);
            if (plan is null)
            {
                return default;
            }

            var nested = Gen5LaneObservationAnalysis.Analyze(Program(code), wave32, trackLaneSpills: true,
                trackWholeWave: true, nestedMasks: true);
            Assert.NotNull(nested);
            foreach (var instruction in code)
            {
                // Of the registers it writes: the plain description also counts four a load may leave alone.
                Assert.True(Gen5VectorObservationAnalysis.TryDescribeExact(instruction, out var effect));
                var before = effect.Writes.Except(effect.Writes.Except(nested.UnobservedWrites(instruction.Pc)));
                var now = plan.UnobservedWrites(instruction.Pc);
                Assert.True(before.Except(now).IsEmpty,
                    $"wave32={wave32} seed {seed}: {instruction.Opcode} at {instruction.Pc} is guarded again");
                nestedPlanned += before.Count;
                planned += now.Count;
            }

            for (var input = 0; input < 6; input++)
            {
                var reference = Run(gen.Ops, null, pcs, seed * 31 + input, wave32, exact: true);
                if (reference is null)
                {
                    break;
                }

                var test = Run(gen.Ops, plan, pcs, seed * 31 + input, wave32, exact: true);
                if (test is null || !reference.SequenceEqual(test))
                {
                    var text = new StringBuilder();
                    for (var i = 0; i < gen.Ops.Count; i++)
                    {
                        text.AppendLine($"{pcs[i],4}: {gen.Ops[i].Kind} {gen.Ops[i].A} {gen.Ops[i].B} target={gen.Ops[i].Target} unobserved={plan.UnobservedWrites(pcs[i]).Count}");
                    }

                    Assert.Fail($"wave32={wave32} seed {seed} input {input}: a lane reads another value\n{text}");
                }

                checkedPrograms++;
            }

            return (checkedPrograms, planned, nestedPlanned);
        });

        output.WriteLine($"wave32={wave32}: checked {checkedPrograms} program/input pairs, {planned} planned unobserved writes (nested rules: {nestedPlanned})");
        Assert.True(checkedPrograms > 10000);
        Assert.True(planned > nestedPlanned, "the fuzz must reach writes only the exact rules elide");
    }

    // The same for spilledMasks: masks parked in VGPR lanes, 32-lane masks taken as one SGPR, and relative reads with
    // known and unknown M0 values.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RandomProgramsNeverReadAClobberedValue_WithSpilledMasks(bool wave32)
    {
        var pairedPlanned = 0L;
        var (checkedPrograms, planned, unknownPlanned) = OverSeeds(1, 60000, seed =>
        {
            var checkedPrograms = 0;
            var random = new Random(seed ^ 0x3A5E0000);
            var gen = new Gen(random, exact: true, spilled: true, oneRegister: wave32);
            if (random.Next(3) != 0)
            {
                gen.Ops.Add(new Op(K.CmpxLe, (uint)random.Next(0, 4), 1));
            }

            gen.Block(3, random.Next(3, 16));
            var (code, pcs) = Build(gen.Ops, wave32);
            Gen5VectorObservationPlan? Plan(Dictionary<uint, uint[]>? offsets, bool singleWrites = true) => Gen5LaneObservationAnalysis.Analyze(
                Program(code), wave32, trackLaneSpills: true, trackWholeWave: true, nestedMasks: true, exactLanes: true,
                spilledMasks: true, relativeOffsets: offsets, singleWrites: singleWrites);

            var plan = Plan(KnownOffsets(gen.Ops, pcs));
            var unknown = Plan(null);
            var paired = Plan(KnownOffsets(gen.Ops, pcs), singleWrites: false);
            Assert.NotNull(plan);
            Assert.NotNull(unknown);
            Assert.NotNull(paired);
            Interlocked.Add(ref pairedPlanned, paired.WriteCount);
            foreach (var pc in pcs)
            {
                Assert.True(unknown.UnobservedWrites(pc).Except(plan.UnobservedWrites(pc)).IsEmpty, $"seed {seed}: known offsets add a guard at {pc}");
                Assert.True(paired.UnobservedWrites(pc).Except(plan.UnobservedWrites(pc)).IsEmpty, $"seed {seed}: single writes add a guard at {pc}");
            }

            for (var input = 0; input < 6; input++)
            {
                var reference = Run(gen.Ops, null, pcs, seed * 31 + input, wave32, exact: true);
                if (reference is null)
                {
                    break;
                }

                var test = Run(gen.Ops, plan, pcs, seed * 31 + input, wave32, exact: true);
                if (test is null || !reference.SequenceEqual(test))
                {
                    var text = new StringBuilder();
                    for (var i = 0; i < gen.Ops.Count; i++)
                    {
                        text.AppendLine($"{pcs[i],4}: {gen.Ops[i].Kind} {gen.Ops[i].A} {gen.Ops[i].B} {gen.Ops[i].C} target={gen.Ops[i].Target} unobserved={plan.UnobservedWrites(pcs[i]).Count}");
                    }

                    Assert.Fail($"wave32={wave32} seed {seed} input {input}: a lane reads another value\n{text}");
                }

                checkedPrograms++;
            }

            return (checkedPrograms, plan.WriteCount, unknown.WriteCount);
        });

        output.WriteLine($"wave32={wave32}: checked {checkedPrograms} program/input pairs, {planned} planned unobserved writes (M0 unknown: {unknownPlanned}, mask writes as pairs: {pairedPlanned})");
        Assert.True(checkedPrograms > 10000);
        Assert.True(planned > unknownPlanned, "the fuzz must reach writes only a bounded M0 frees");
        Assert.True(wave32 ? planned > pairedPlanned : planned == pairedPlanned, "single writes free some, and only in a 32-lane wave");
    }

    // Rule 3's opcode parse agrees with the decoder's flag table for every MIMG opcode: only a sample or gather
    // without an explicit LOD (L, LZ) or explicit derivatives (D, CD), and GET_LOD, read their neighbours.
    [Fact]
    public void ImageNeighbourClassificationMatchesTheOpcodeFlags()
    {
        foreach (var (_, name, flags) in Gen5ImageOpcodes.All)
        {
            var sampling = (flags & (Gen5ImageOp.Sample | Gen5ImageOp.Gather)) != 0;
            var explicitLevel = (flags & (Gen5ImageOp.Lod | Gen5ImageOp.LodZero | Gen5ImageOp.Derivatives)) != 0;
            var laneLocalKind = (flags & (Gen5ImageOp.Load | Gen5ImageOp.Store | Gen5ImageOp.Atomic | Gen5ImageOp.GetResinfo)) != 0;
            var expected = (flags & Gen5ImageOp.GetLod) != 0 || (sampling && !explicitLevel) || (!sampling && !laneLocalKind);
            Assert.True(expected == Gen5VectorObservationAnalysis.ReadsNeighbourAddresses(name), $"{name} ({flags})");
        }
    }
}
