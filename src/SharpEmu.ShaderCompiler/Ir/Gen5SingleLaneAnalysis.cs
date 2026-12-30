// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>What a backend needs to run a pixel program one lane at a time (<see cref="Gen5SingleLaneAnalysis"/>).</summary>
/// <param name="LaneScc">The PCs of the instructions whose SCC asks whether any lane of the mask they made is set: a lane on
/// its own asks for its own bit.</param>
/// <param name="LaneVccBranches">The PCs of the S_CBRANCH_VCCZ/VCCNZ that test a lane mask, not data parked in VCC.</param>
/// <param name="LaneBranches">The PCs of the branches lanes may take differently: they test a lane mask the running lanes need
/// not agree in.</param>
/// <param name="WaveBranches">The PCs of the branches on such a mask that the whole wave takes, for the lane whose bit is set:
/// something behind them needs the other lanes. Only with <see cref="Gen5SingleLaneAnalysis.MaskLayout.CrossLanes"/>.</param>
/// <param name="QuadMasks">The PCs of the S_WQM whose mask the lanes of a quad need not agree in. Only with CrossLanes.</param>
/// <param name="MaskNumbers">By PC, what a scalar instruction reads as a number of the wave and holds a lane's bit: the registers to
/// ballot for it, and SCC (128), which asks whether any lane is set. Only with CrossLanes.</param>
/// <param name="AbsentBranches">Those of the WaveBranches on a VCC with bits of lanes that do not run: such a VCC is not 0 for the
/// wave even when no running lane is set in it.</param>
public sealed record Gen5SingleLanePlan(
    IReadOnlySet<uint> LaneScc,
    IReadOnlySet<uint> LaneVccBranches,
    IReadOnlySet<uint> LaneBranches,
    IReadOnlySet<uint> WaveBranches,
    IReadOnlySet<uint> QuadMasks,
    IReadOnlyDictionary<uint, IReadOnlyList<Gen5MaskNumber>> MaskNumbers,
    IReadOnlySet<uint> AbsentBranches)
{
    /// <summary>By PC, the numbers the instruction reads as lane masks: it needs the lane's own bit of them. Only for compute,
    /// as the rest.</summary>
    public IReadOnlyDictionary<uint, IReadOnlyList<Gen5MaskNumber>> NumberMasks { get; init; } =
        new Dictionary<uint, IReadOnlyList<Gen5MaskNumber>>();

    /// <summary>The PCs of the V_WRITELANE nothing but copies of the parked scalar reads back.</summary>
    public IReadOnlySet<uint> CopyOnlyWrites { get; init; } = new HashSet<uint>();

    /// <summary>The PCs of the V_WRITELANE that park a lane mask in a lane something else may read: that takes its ballot.</summary>
    public IReadOnlySet<uint> ParkedMasks { get; init; } = new HashSet<uint>();

    /// <summary>With CrossLanes, by PC of a branch lanes take on their own, the PCs of what may run without some of them until they
    /// meet again, the rounds of a loop some have left included. In compute it is what runs without the lanes the branch turned away:
    /// all of it that asks for other lanes asks only for those that are on. In a pixel program it is both ways of the branch, and
    /// nothing on them asks for another lane.</summary>
    public IReadOnlyDictionary<uint, IReadOnlySet<uint>> Regions { get; init; } = new Dictionary<uint, IReadOnlySet<uint>>();

    /// <summary>Whether every lane that has not left the program is at the instruction, whatever branches lanes take on their own.
    /// None leaves it before an instruction this holds for, as such a branch meets at the end of the program.</summary>
    public bool LanesAreTogether(uint pc) =>
        LaneBranches.All(branch => Regions.TryGetValue(branch, out var region) && !region.Contains(pc));

    /// <summary>Whether what an instruction asks of the other lanes is only what those that are on have: V_READFIRSTLANE, a
    /// ballot of a lane mask. Lanes that are off may be elsewhere (<see cref="Regions"/>).</summary>
    public bool AsksLanesThatAreOn(Gen5ShaderInstruction instruction) =>
        instruction.Opcode.StartsWith("VReadfirstlane", StringComparison.Ordinal) ||
        (MaskNumbers.ContainsKey(instruction.Pc) && instruction.Control is not (Gen5DppControl or Gen5Dpp8Control));
}

/// <summary>A register one instruction needs in the other form: the wave's mask where it holds a lane's bit, or the lane's bit
/// where it holds a number of the wave.</summary>
/// <param name="Register">The SGPR, or 128 for SCC.</param>
/// <param name="IsOverwritten">What it held is not needed again: the instruction writes it too, or, for SCC in compute, the
/// number serves whoever reads it next.</param>
public readonly record struct Gen5MaskNumber(int Register, bool IsOverwritten);

/// <summary>
/// Proves that every lane of a pixel wave computes the same on its own as it does in the wave, so that a mask register can
/// hold the lane's bit alone and no lane has to know what the others have.
/// <para>
/// Two things are followed. First, what each SGPR, VCC, EXEC and SCC holds at every instruction: the same number in both forms
/// (data), a lane mask, whose bit 0 on its own is the lane's bit in the wave, or something that is neither. A mask read as a
/// number (a bit count, a compare, an address, a broadcast to the VGPRs), a number read as a mask, S_WQM of a mask that is not
/// known to be full and every read or write of another lane refuse the program. What nothing ever asks for refuses nothing, and
/// scalars parked in the lanes of a VGPR are followed there (Gen5SingleLaneAnalysis.Spills.cs).
/// </para>
/// <para>
/// Second, the branches on a mask the lanes need not agree in. The wave skips a body when none of its lanes needs it, a lane on its own when it does not
/// need it itself. A lane whose bit is set goes where the wave goes. For one whose bit is clear the way the wave may take is
/// run symbolically next to the lane's own, up to where they meet: along both the lane has to be off in EXEC before any vector
/// instruction, export or memory access, and every scalar still read behind the meeting point has to hold the same. No
/// implicit derivative may lie on either way, since the four lanes of a quad would not be there together.
/// </para>
/// <para>
/// With <see cref="MaskLayout.CrossLanes"/> the program keeps real lanes and only its masks hold a lane's bit alone. Reads of
/// other lanes are then allowed, S_WQM asks the quad, and a branch that fails the second proof is taken by the whole wave, as
/// it was: by whether any lane has its bit set, which needs a mask without bits of lanes that do not run.
/// </para>
/// <para>
/// A wave32 compute program (<see cref="MaskLayout.Compute"/>) is taken the same way. A mask one of its instructions reads as a
/// number is balloted there, and a number read as a mask gives the lane its bit, so one such read does not refuse the program;
/// the ballot counts as a use of the other lanes. A scalar parked in a VGPR lane that is only ever read back as its copy
/// (<see cref="Gen5LaneSpillPlan"/>) stays what it is. EXEC keeps what is written to it, as nothing limits it to the running lanes.
/// </para>
/// </summary>
public static partial class Gen5SingleLaneAnalysis
{
    private const int VccLo = 106;
    private const int VccHi = 107;
    private const int M0 = 124;
    private const int Null = 125;
    private const int ExecLo = 126;
    private const int ExecHi = 127;
    private const int Scc = 128;
    // Whether the pixel is kept: EXP.VM sets it to the lane's EXEC bit.
    private const int Valid = 129;
    // The copies of the scalars parked in lanes follow, then the VGPRs they are parked in (Gen5SingleLaneAnalysis.Spills.cs).
    private const int FirstCopy = 130;

    /// <summary>How the translation the plan is for treats the masks of the program.</summary>
    /// <param name="SingleMasks">A mask a vector instruction writes to an SGPR is that one register; the next is left alone.</param>
    /// <param name="VccIsLowHalf">The same for VCC, whose high half is then an ordinary SGPR and no part of VCCZ.</param>
    /// <param name="EntryExecIsFull">Every running lane, helpers included, starts with its EXEC bit set.</param>
    /// <param name="CrossLanes">The lanes stay real: an instruction may read another one.</param>
    /// <param name="FollowsSpills">Scalars parked in the lanes of a VGPR are followed.</param>
    /// <param name="SkipsUnread">An instruction whose results nothing reads may have read anything.</param>
    /// <param name="BallotsNumbers">With CrossLanes, a mask read as a number is balloted for its reader.</param>
    /// <param name="Compute">A wave32 compute program, with CrossLanes: its LDS is the group's, EXEC_HI is a register like any
    /// other, EXEC is not limited to the running lanes, and masks and numbers are converted where one is read as the other.</param>
    /// <param name="AllLanesRun">With Compute: every wave has all of its lanes, so no mask has a bit of one that does not run.</param>
    public readonly record struct MaskLayout(
        bool SingleMasks, bool VccIsLowHalf, bool EntryExecIsFull, bool CrossLanes = false,
        bool FollowsSpills = false, bool SkipsUnread = false, bool BallotsNumbers = false, bool Compute = false, bool AllLanesRun = false);

    /// <summary>What a slot holds. <see cref="Zero"/>, <see cref="Ones"/> and <see cref="Splat"/> are data every bit of
    /// which is the same, so they serve as masks too. The other masks: <see cref="Mask"/> is any; <see cref="Clean"/> has no bit
    /// set that is no running lane; the running lanes all have the
    /// same bit in <see cref="Agree"/>, and <see cref="Even"/> has no other bit set either, so that it is 0 for the wave when it
    /// is for the lane; every running lane is set in <see cref="Full"/>, and nothing else in <see cref="Running"/>.</summary>
    private enum Holds : byte
    {
        Unreached,
        Zero,
        Ones,
        Splat,
        Data,
        Mask,
        Clean,
        Agree,
        Even,
        Full,
        Running,
        Neither,
    }

    // A mask by what is known of it: the running lanes agree, all are set, no bit is set that is no running lane.
    private readonly record struct Shape(bool Agrees, bool IsFull, bool IsClean)
    {
        public static Shape Of(Holds holds) => holds switch
        {
            Holds.Zero => new(true, false, true),
            Holds.Ones or Holds.Full => new(true, true, false),
            Holds.Splat or Holds.Agree => new(true, false, false),
            Holds.Even => new(true, false, true),
            Holds.Running => new(true, true, true),
            Holds.Clean => new(false, false, true),
            _ => default,
        };

        public Holds Holds => this switch
        {
            { Agrees: false } => IsClean ? Holds.Clean : Holds.Mask,
            { IsFull: true, IsClean: true } => Holds.Running,
            { IsFull: true } => Holds.Full,
            { IsClean: true } => Holds.Even,
            _ => Holds.Agree,
        };
    }

    private enum Logic : byte
    {
        None,
        Move,
        ConditionalMove,
        Not,
        And,
        Or,
        Xor,
        Nand,
        Nor,
        Xnor,
        AndNot1,
        AndNot2,
        OrNot1,
        OrNot2,
        Select,
        WholeQuad,
    }

    // The lane's bit of a slot while a lane that is off is followed: a known bit, or the bit slot n had at the branch.
    private const int UnknownBit = -1;
    private const int ClearBit = -2;
    private const int SetBit = -3;

    private readonly record struct MaskOperation(Logic Logic, bool Wide, bool SavesExec, bool WritesExecToo)
    {
        public bool WritesScc => Logic is not (Logic.Move or Logic.ConditionalMove or Logic.Select);
    }

    private struct SlotSet
    {
        public const int Capacity = 384;

        private UInt128 _registers;
        private UInt128 _middle;
        private UInt128 _last;

        public readonly bool Contains(int slot) =>
            (((slot < 128 ? _registers : slot < 256 ? _middle : _last) >> (slot & 127)) & 1) != 0;

        public void Add(int slot)
        {
            var bit = UInt128.One << (slot & 127);
            if (slot < 128)
            {
                _registers |= bit;
            }
            else if (slot < 256)
            {
                _middle |= bit;
            }
            else
            {
                _last |= bit;
            }
        }

        public bool UnionWith(in SlotSet other)
        {
            var before = this;
            _registers |= other._registers;
            _middle |= other._middle;
            _last |= other._last;
            return before._registers != _registers || before._middle != _middle || before._last != _last;
        }

        public readonly SlotSet Except(in SlotSet other) =>
            new() { _registers = _registers & ~other._registers, _middle = _middle & ~other._middle, _last = _last & ~other._last };

        public readonly bool Overlaps(in SlotSet other) =>
            ((_registers & other._registers) | (_middle & other._middle) | (_last & other._last)) != 0;
    }

    private sealed class Block
    {
        public int Start;
        public int End;
        public List<int> Successors = [];
        // Of a conditional branch: where it goes taken and not taken.
        public int Taken = -1;
        public int Fallen = -1;
        public SlotSet LiveIn;
    }

    private sealed class RefusedException(string reason) : Exception(reason);

    /// <summary>The plan, or null and why the program has to run as a wave.</summary>
    /// <param name="waveBranches">With CrossLanes, the PCs of branches the wave has to take whatever the proof says: the
    /// backend found that the lanes must stay together there.</param>
    /// <param name="spills">With FollowsSpills or Compute, the copies of parked scalars the backend keeps
    /// (<see cref="Gen5LaneSpillAnalysis"/>).</param>
    /// <param name="relativeOffsets">With FollowsSpills, the M0 values of the relative moves where they are known
    /// (<see cref="Gen5MoveRelativeOffsets"/>); asked only when a program with parked scalars has such a move.</param>
    public static Gen5SingleLanePlan? Analyze(
        Gen5ShaderProgram program, MaskLayout layout, out string reason, IReadOnlySet<uint>? waveBranches = null,
        Gen5LaneSpillPlan? spills = null, Func<IReadOnlyDictionary<uint, uint[]>>? relativeOffsets = null)
    {
        reason = string.Empty;
        if (program.Instructions.Count == 0)
        {
            reason = "no instructions";
            return null;
        }

        try
        {
            return new Analysis(program.Instructions, layout, waveBranches, spills, relativeOffsets).Run();
        }
        catch (RefusedException refused)
        {
            reason = refused.Message;
            return null;
        }
    }

    /// <summary>Whether an image instruction takes its level of detail from the quad's derivatives.</summary>
    public static bool UsesImplicitDerivatives(string opcode)
    {
        if (opcode == "ImageGetLod")
        {
            return true;
        }

        var sample = opcode.StartsWith("ImageSample", StringComparison.Ordinal);
        if (!sample && !opcode.StartsWith("ImageGather", StringComparison.Ordinal))
        {
            return false;
        }

        // The modifiers follow in the order C, D | L | B | LZ, CL, O: only _D, _CD, _L and _LZ name the level themselves.
        var modifiers = opcode.AsSpan(sample ? "ImageSample".Length : "ImageGather".Length).TrimStart("4H8");
        if (modifiers.StartsWith("Cd", StringComparison.Ordinal) || modifiers.StartsWith("CCd", StringComparison.Ordinal))
        {
            return false;
        }

        if (modifiers.StartsWith("C", StringComparison.Ordinal) && !modifiers.StartsWith("Cl", StringComparison.Ordinal))
        {
            modifiers = modifiers[1..];
        }

        return !modifiers.StartsWith("D", StringComparison.Ordinal) && !modifiers.StartsWith("L", StringComparison.Ordinal);
    }

    private sealed partial class Analysis(
        IReadOnlyList<Gen5ShaderInstruction> instructions, MaskLayout layout, IReadOnlySet<uint>? namedWaveBranches, Gen5LaneSpillPlan? spills,
        Func<IReadOnlyDictionary<uint, uint[]>>? relativeOffsets)
    {
        private readonly List<Block> _blocks = [];
        private readonly HashSet<uint> _laneScc = [];
        private readonly HashSet<uint> _laneVcc = [];
        private readonly HashSet<uint> _laneBranches = [];
        private readonly HashSet<uint> _waveBranches = [];
        private readonly HashSet<uint> _quadMasks = [];
        // The lane branches whose mask is 0 for the wave exactly when no running lane is set in it.
        private readonly HashSet<uint> _cleanBranches = [];
        private readonly bool _exportsValidMask =
            instructions.Any(KeepsPixel);

        private int Exit => _blocks.Count;

        public Gen5SingleLanePlan Run()
        {
            BuildBlocks();
            FindParkedRegisters();
            FindCopyOnlyWrites();
            FindLive();
            var inputs = FollowHoldings();
            CheckLaneBranches(inputs);
            _laneBranches.ExceptWith(_waveBranches);
            _absentBranches.IntersectWith(_waveBranches);
            _absentBranches.ExceptWith(_cleanBranches);
            return new Gen5SingleLanePlan(_laneScc, _laneVcc, _laneBranches, _waveBranches, _quadMasks, OrderedMaskNumbers(), _absentBranches)
            {
                NumberMasks = _numberMasks,
                CopyOnlyWrites = _copyOnlyWrites,
                ParkedMasks = _parkedMasks,
                Regions = _regions.Where(region => _laneBranches.Contains(region.Key)).ToDictionary(),
            };
        }

        private static RefusedException Refuse(Gen5ShaderInstruction instruction, string why) =>
            new($"{why} ({instruction.Opcode} at 0x{instruction.Pc:X})");

        // ---- control flow ----

        private void BuildBlocks()
        {
            var indexByPc = new Dictionary<uint, int>(instructions.Count);
            for (var index = 0; index < instructions.Count; index++)
            {
                indexByPc[instructions[index].Pc] = index;
            }

            var end = instructions[^1].Pc + (uint)(instructions[^1].Words.Count * sizeof(uint));
            var resolver = Gen5IrBranchResolver.Instance;
            var targets = new int[instructions.Count];
            var leaders = new bool[instructions.Count + 1];
            leaders[0] = true;
            for (var index = 0; index < instructions.Count; index++)
            {
                var instruction = instructions[index];
                if (!resolver.IsBranch(instruction))
                {
                    continue;
                }

                leaders[index + 1] = true;
                if (Gen5IrBranchResolver.IsTerminator(instruction))
                {
                    continue;
                }

                if (instruction.Control is not null || !resolver.TryGetBranchTarget(instruction, out var pc) ||
                    (pc < end && !indexByPc.ContainsKey(pc)))
                {
                    throw Refuse(instruction, "a branch whose target is not in the program");
                }

                targets[index] = pc >= end ? instructions.Count : indexByPc[pc];
                leaders[targets[index]] = true;
            }

            var blockAt = new int[instructions.Count + 1];
            for (var index = 0; index < instructions.Count; index++)
            {
                if (leaders[index])
                {
                    _blocks.Add(new Block { Start = index });
                }

                blockAt[index] = _blocks.Count - 1;
                _blocks[^1].End = index + 1;
            }

            blockAt[instructions.Count] = Exit;
            for (var number = 0; number < _blocks.Count; number++)
            {
                var block = _blocks[number];
                var last = instructions[block.End - 1];
                if (Gen5IrBranchResolver.IsTerminator(last))
                {
                    block.Successors.Add(Exit);
                    continue;
                }

                // The block after the last one is the exit.
                if (!resolver.IsBranch(last))
                {
                    block.Successors.Add(number + 1);
                    continue;
                }

                var target = blockAt[targets[block.End - 1]];
                block.Successors.Add(target);
                if (resolver.IsConditional(last))
                {
                    block.Taken = target;
                    block.Fallen = number + 1;
                    if (target != number + 1)
                    {
                        block.Successors.Add(number + 1);
                    }
                }
            }
        }

        // ---- what the registers hold ----

        private Holds[][] FollowHoldings()
        {
            var inputs = new Holds[_blocks.Count + 1][];
            var entry = new Holds[_slotCount];
            Array.Fill(entry, Holds.Data);
            entry[VccLo] = entry[VccHi] = entry[ExecHi] = entry[Null] = Holds.Zero;
            // The copies start as 0, and every one that is read was written.
            Array.Fill(entry, Holds.Zero, FirstCopy, _firstParked - FirstCopy);
            entry[ExecLo] = layout.EntryExecIsFull ? Holds.Running : Holds.Clean;
            inputs[0] = entry;
            var pending = new Queue<int>([0]);
            var queued = new bool[_blocks.Count + 1];
            while (pending.TryDequeue(out var number))
            {
                queued[number] = false;
                var state = (Holds[])inputs[number].Clone();
                for (var index = _blocks[number].Start; index < _blocks[number].End; index++)
                {
                    Transfer(instructions[index], state, check: false);
                }

                foreach (var successor in _blocks[number].Successors)
                {
                    if (successor == Exit)
                    {
                        continue;
                    }

                    var changed = inputs[successor] is null;
                    if (changed)
                    {
                        inputs[successor] = (Holds[])state.Clone();
                    }
                    else
                    {
                        for (var slot = 0; slot < _slotCount; slot++)
                        {
                            var met = Known(Meet(inputs[successor][slot], state[slot]));
                            changed |= met != inputs[successor][slot];
                            inputs[successor][slot] = met;
                        }
                    }

                    if (changed && !queued[successor])
                    {
                        queued[successor] = true;
                        pending.Enqueue(successor);
                    }
                }
            }

            // The reads are judged once the holdings are final.
            for (var number = 0; number < _blocks.Count; number++)
            {
                if (inputs[number] is null)
                {
                    continue;
                }

                var state = (Holds[])inputs[number].Clone();
                for (var index = _blocks[number].Start; index < _blocks[number].End; index++)
                {
                    Transfer(instructions[index], state, check: true);
                }
            }

            return inputs;
        }

        private static bool IsData(Holds holds) => holds is Holds.Zero or Holds.Ones or Holds.Splat or Holds.Data;

        private static bool IsLaneMask(Holds holds) => holds is Holds.Mask or Holds.Clean or Holds.Agree or Holds.Even or Holds.Full or Holds.Running;

        private static bool IsMask(Holds holds) => IsLaneMask(holds) || holds is Holds.Zero or Holds.Ones or Holds.Splat;

        // Whether the wave finds the mask to be 0 exactly when the lane finds its own bit clear.
        private static bool IsZeroForAll(Holds holds) => Shape.Of(holds) is { Agrees: true } shape && (shape.IsClean || shape.IsFull);

        private static Holds Meet(Holds left, Holds right)
        {
            if (left == right || right == Holds.Unreached)
            {
                return left;
            }

            if (left == Holds.Unreached)
            {
                return right;
            }

            if (IsData(left) && IsData(right))
            {
                return left == Holds.Data || right == Holds.Data ? Holds.Data : Holds.Splat;
            }

            if (!IsMask(left) || !IsMask(right))
            {
                return Holds.Neither;
            }

            var (a, b) = (Shape.Of(left), Shape.Of(right));
            return new Shape(a.Agrees && b.Agrees, a.IsFull && b.IsFull, a.IsClean && b.IsClean).Holds;
        }

        // A bitwise result where at least one side is a lane mask and both can be read as one.
        private static Holds Masks(Holds left, Holds right, Func<Shape, Shape, Shape> combine) =>
            IsMask(left) && IsMask(right) ? combine(Shape.Of(left), Shape.Of(right)).Holds : Holds.Neither;

        private static Holds Not(Holds value) => value switch
        {
            Holds.Zero => Holds.Ones,
            Holds.Ones => Holds.Zero,
            Holds.Agree or Holds.Even or Holds.Full or Holds.Running => Holds.Agree,
            Holds.Clean => Holds.Mask,
            _ => value,
        };

        private static Holds And(Holds left, Holds right) =>
            left == Holds.Neither || right == Holds.Neither ? Holds.Neither
            : left == Holds.Zero || right == Holds.Zero ? Holds.Zero
            : left == Holds.Ones ? right
            : right == Holds.Ones ? left
            : IsData(left) && IsData(right) ? Meet(left, right)
            : Masks(left, right, static (a, b) => new(a.Agrees && b.Agrees, a.IsFull && b.IsFull, a.IsClean || b.IsClean));

        private static Holds Or(Holds left, Holds right) =>
            left == Holds.Neither || right == Holds.Neither ? Holds.Neither
            : left == Holds.Ones || right == Holds.Ones ? Holds.Ones
            : left == Holds.Zero ? right
            : right == Holds.Zero ? left
            : IsData(left) && IsData(right) ? Meet(left, right)
            : Masks(left, right, static (a, b) =>
                new((a.Agrees && b.Agrees) || a.IsFull || b.IsFull, a.IsFull || b.IsFull, a.IsClean && b.IsClean));

        private static Holds Xor(Holds left, Holds right) =>
            left == Holds.Neither || right == Holds.Neither ? Holds.Neither
            : left == Holds.Zero ? right
            : right == Holds.Zero ? left
            : left == Holds.Ones ? Not(right)
            : right == Holds.Ones ? Not(left)
            : IsData(left) && IsData(right) ? Meet(left, right)
            : Masks(left, right, static (a, b) => new(a.Agrees && b.Agrees, false, a.IsClean && b.IsClean));

        private static Holds Combine(Logic logic, Holds a, Holds b) => logic switch
        {
            Logic.Move => a,
            Logic.ConditionalMove or Logic.Select => Meet(a, b),
            Logic.Not => Not(a),
            Logic.And => And(a, b),
            Logic.Or => Or(a, b),
            Logic.Xor => Xor(a, b),
            Logic.Nand => Not(And(a, b)),
            Logic.Nor => Not(Or(a, b)),
            Logic.Xnor => Not(Xor(a, b)),
            Logic.AndNot1 => And(Not(a), b),
            Logic.AndNot2 => And(a, Not(b)),
            Logic.OrNot1 => Or(Not(a), b),
            Logic.OrNot2 => Or(a, Not(b)),
            // The lanes of a quad have the bit already where all of them agree; lanes that do not run may get it.
            Logic.WholeQuad => IsData(a) ? (a == Holds.Data ? Holds.Neither : a)
                : IsLaneMask(a) && Shape.Of(a) is { Agrees: true } shape ? (shape with { IsClean = false }).Holds : Holds.Neither,
            _ => Holds.Neither,
        };

        private static (Holds Low, Holds High) Operand(Gen5Operand operand, Holds[] state) => operand.Kind switch
        {
            Gen5OperandKind.ScalarRegister => (state[operand.Value], operand.Value < ExecHi ? state[operand.Value + 1] : Holds.Neither),
            Gen5OperandKind.EncodedConstant => operand.Value switch
            {
                128 => (Holds.Zero, Holds.Zero),
                193 => (Holds.Ones, Holds.Ones),
                // VCCZ and EXECZ ask about the wave.
                251 or 252 => (Holds.Neither, Holds.Neither),
                253 => (state[Scc] == Holds.Data ? Holds.Data : Holds.Neither, Holds.Zero),
                _ => (Holds.Data, Holds.Data),
            },
            Gen5OperandKind.LiteralConstant => (operand.Value switch
            {
                0 => Holds.Zero,
                uint.MaxValue => Holds.Ones,
                _ => Holds.Data,
            }, Holds.Data),
            _ => (Holds.Neither, Holds.Neither),
        };

        private void Transfer(Gen5ShaderInstruction instruction, Holds[] state, bool check)
        {
            if (TransferUnread(instruction, state) || TransferSpill(instruction, state, check))
            {
                return;
            }

            switch (instruction.Encoding)
            {
                case Gen5ShaderEncoding.Sop1 or Gen5ShaderEncoding.Sop2:
                    if (TryDecode(instruction, out var operation))
                    {
                        TransferMaskOperation(instruction, operation, state, check);
                        return;
                    }

                    TransferData(instruction, state, check);
                    return;
                case Gen5ShaderEncoding.Sopc or Gen5ShaderEncoding.Sopk or Gen5ShaderEncoding.Smem or Gen5ShaderEncoding.Smrd:
                    TransferData(instruction, state, check);
                    return;
                case Gen5ShaderEncoding.Sopp:
                    if (check)
                    {
                        CheckProgramControl(instruction, state);
                    }

                    return;
            }

            if (layout.Compute)
            {
                // Before the instruction, as SCC is the number from here on.
                foreach (var slot in DataReads(instruction))
                {
                    BallotsNumber(instruction, slot, state, check);
                }
            }

            if (check)
            {
                CheckVector(instruction, state);
                CheckParked(instruction, state);
            }

            ReplaceParked(instruction, state);

            if (MaskWritten(instruction) is { } mask)
            {
                state[mask] = IsUniformCompare(instruction, state) ? Holds.Even : Holds.Clean;
                if (ClearsNext(mask))
                {
                    state[mask + 1] = Holds.Zero;
                }
            }

            // The same number for every lane, and in both forms: both read the VGPR of the same lane.
            if (LaneRead(instruction) is { } read)
            {
                Write(instruction, read, Holds.Data, state, check);
            }
        }

        private void TransferMaskOperation(Gen5ShaderInstruction instruction, MaskOperation operation, Holds[] state, bool check)
        {
            var destination = (int)instruction.Destinations[0].Value;
            var (aLow, aHigh) = Operand(instruction.Sources[0], state);
            var (bLow, bHigh) = operation.SavesExec || operation.WritesExecToo ? (state[ExecLo], state[ExecHi])
                : operation.Logic == Logic.ConditionalMove ? (state[destination], operation.Wide ? state[destination + 1] : Holds.Zero)
                : instruction.Sources.Count > 1 ? Operand(instruction.Sources[1], state)
                : (Holds.Zero, Holds.Zero);
            if (layout.Compute)
            {
                Reconcile(instruction, operation, ref aLow, ref bLow, check);
            }

            var low = Known(Combine(operation.Logic, aLow, bLow));
            if (operation.Logic == Logic.WholeQuad && layout.CrossLanes && low == Holds.Neither && IsLaneMask(aLow))
            {
                // The quad is asked. A lane of it that does not run may get its bit.
                low = Holds.Mask;
                if (check)
                {
                    _quadMasks.Add(instruction.Pc);
                }
            }

            var high = operation.Wide ? Combine(operation.Logic, aHigh, bHigh) : Holds.Zero;
            if (operation.Logic is Logic.Select or Logic.ConditionalMove && state[Scc] != Holds.Data &&
                !BallotsNumber(instruction, Scc, state, check))
            {
                low = high = Holds.Neither;
                if (check && !layout.SkipsUnread)
                {
                    throw Refuse(instruction, "a choice by whether any lane is set");
                }
            }
            else if (low == Holds.Neither && MixesNumbers(instruction, operation, aLow, bLow, state, check))
            {
                low = Holds.Data;
            }

            // Whoever reads a result that is neither refuses it; only EXEC and SCC's own readers are not asked.
            var isWritten = !layout.SkipsUnread || operation.SavesExec || operation.WritesExecToo || destination == ExecLo;
            if (check && isWritten && (low == Holds.Neither || high == Holds.Neither))
            {
                throw Refuse(instruction, operation.Logic == Logic.WholeQuad ? "whole-quad mode of a mask that may not be full"
                    : "a lane mask mixed with a number");
            }

            var writesExec = operation.SavesExec || operation.WritesExecToo || destination == ExecLo;
            var exec = low;
            if (writesExec)
            {
                // EXEC keeps the bits of the running lanes only.
                exec = low == Holds.Zero || !IsMask(low) || layout.Compute ? low : (Shape.Of(low) with { IsClean = true }).Holds;
                if (check && exec == Holds.Data)
                {
                    throw Refuse(instruction, "EXEC set from a number");
                }
            }

            if (operation.WritesScc)
            {
                var (tested, above) = operation.SavesExec || operation.WritesExecToo ? (exec, Holds.Zero) : (low, high);
                // SCC of a mask is a number, the same for all, when no lane can find it otherwise than the wave.
                state[Scc] = !IsData(above) || !(IsData(tested) || IsMask(tested)) ? Holds.Neither
                    : IsData(tested) || (above == Holds.Zero && IsZeroForAll(tested)) ? Holds.Data
                    : above == Holds.Zero && Shape.Of(tested).IsClean ? Holds.Clean
                    : Holds.Mask;
                if (check && IsLaneMask(tested))
                {
                    _laneScc.Add(instruction.Pc);
                }
            }

            if (operation.SavesExec)
            {
                // The old mask is saved before the new one is set; both halves of a 32-bit form's EXEC are written.
                (low, high) = (state[ExecLo], state[ExecHi]);
            }
            else if (operation.WritesExecToo)
            {
                (low, high) = (exec, Holds.Zero);
            }

            Write(instruction, destination, destination == ExecLo ? exec : low, state, check);
            if (operation.Wide)
            {
                Write(instruction, destination + 1, high, state, check);
            }

            if (operation.SavesExec || operation.WritesExecToo)
            {
                state[ExecLo] = Known(exec);
                state[ExecHi] = Holds.Zero;
            }
        }

        private void Write(Gen5ShaderInstruction instruction, int slot, Holds value, Holds[] state, bool check)
        {
            if (slot >= Scc)
            {
                throw Refuse(instruction, "a scalar destination past the register file");
            }

            if (check && slot == ExecLo && !IsMask(value))
            {
                throw Refuse(instruction, "EXEC set from a number");
            }

            // No lane of a pixel wave is in the high half, and NULL reads as zero: a write leaves them clear.
            state[slot] = slot == Null || (slot == ExecHi && !layout.Compute) ? Holds.Zero : Known(value);
        }

        // A scalar instruction that is no mask operation: numbers in, numbers out.
        private void TransferData(Gen5ShaderInstruction instruction, Holds[] state, bool check)
        {
            if (check)
            {
                if (!IsDescribed(instruction))
                {
                    throw Refuse(instruction, "a scalar instruction the analysis does not describe");
                }
            }

            var result = Holds.Data;
            foreach (var slot in Reads(instruction))
            {
                if (IsData(state[slot]) || BallotsNumber(instruction, slot, state, check))
                {
                    continue;
                }

                result = Holds.Neither;
                if (check && !(layout.SkipsUnread && IsScalarAlu(instruction)))
                {
                    throw Refuse(instruction, slot == Scc ? "SCC of a lane mask as a number" : "a lane mask as a number");
                }
            }

            if (check)
            {
                CheckConstants(instruction, state);
            }

            foreach (var slot in DataWrites(instruction))
            {
                Write(instruction, slot, result, state, check);
            }

            if (WritesScc(instruction))
            {
                state[Scc] = result;
            }
        }

        private bool IsDescribed(Gen5ShaderInstruction instruction)
        {
            var opcode = instruction.Opcode;
            var allowed = instruction.Encoding switch
            {
                Gen5ShaderEncoding.Smem or Gen5ShaderEncoding.Smrd =>
                    opcode.StartsWith("SLoad", StringComparison.Ordinal) || opcode.StartsWith("SBufferLoad", StringComparison.Ordinal),
                Gen5ShaderEncoding.Sopk => (layout.Compute || !opcode.StartsWith("SSetreg", StringComparison.Ordinal)) &&
                    !opcode.StartsWith("SGetreg", StringComparison.Ordinal) && !opcode.StartsWith("SCall", StringComparison.Ordinal) &&
                    !opcode.StartsWith("SSubvector", StringComparison.Ordinal) && !opcode.StartsWith("SCbranch", StringComparison.Ordinal),
                _ => !opcode.StartsWith("SMovrel", StringComparison.Ordinal) && !opcode.StartsWith("SSetpc", StringComparison.Ordinal) &&
                    !opcode.StartsWith("SSwappc", StringComparison.Ordinal) && !opcode.StartsWith("SRfe", StringComparison.Ordinal) &&
                    !opcode.StartsWith("SCbranch", StringComparison.Ordinal),
            };
            // The mask operations that name EXEC are described on their own.
            return allowed && !opcode.Contains("Raw", StringComparison.Ordinal) &&
                (!opcode.Contains("exec", StringComparison.OrdinalIgnoreCase) || TryDecode(instruction, out _));
        }

        private void CheckConstants(Gen5ShaderInstruction instruction, Holds[] state)
        {
            for (var index = 0; index < instruction.Sources.Count; index++)
            {
                // The constant of an SOPK instruction is a number, no source code.
                if (instruction.Sources[index].Kind == Gen5OperandKind.EncodedConstant &&
                    !(layout.Compute && instruction.Encoding == Gen5ShaderEncoding.Sopk) &&
                    Gen5SourceOperands.Width(instruction, index) != 0 &&
                    Operand(instruction.Sources[index], state).Low == Holds.Neither)
                {
                    throw Refuse(instruction, "a status bit of the wave as a number");
                }
            }
        }

        private void CheckProgramControl(Gen5ShaderInstruction instruction, Holds[] state)
        {
            switch (instruction.Opcode)
            {
                case "SCbranchExecz" or "SCbranchExecnz":
                    // When all lanes agree each goes where the wave goes.
                    if (!IsZeroForAll(state[ExecLo]))
                    {
                        NoteLaneBranch(instruction, isClean: Shape.Of(state[ExecLo]).IsClean);
                    }

                    return;
                case "SCbranchVccz" or "SCbranchVccnz":
                    if (!layout.VccIsLowHalf && !IsData(state[VccHi]))
                    {
                        throw Refuse(instruction, "a mask in the high half of VCC");
                    }

                    if (IsLaneMask(state[VccLo]))
                    {
                        _laneVcc.Add(instruction.Pc);
                        if (!IsZeroForAll(state[VccLo]) || (!layout.VccIsLowHalf && state[VccHi] != Holds.Zero))
                        {
                            NoteAbsentLanes(instruction);
                            NoteLaneBranch(
                                instruction, Shape.Of(state[VccLo]).IsClean && (layout.VccIsLowHalf || state[VccHi] == Holds.Zero));
                        }
                    }
                    else if (!IsData(state[VccLo]))
                    {
                        throw Refuse(instruction, "a branch on what may be a mask or a number");
                    }

                    return;
                case "SCbranchScc0" or "SCbranchScc1":
                    if (IsLaneMask(state[Scc]))
                    {
                        NoteLaneBranch(instruction, isClean: state[Scc] == Holds.Clean);
                    }
                    else if (state[Scc] != Holds.Data)
                    {
                        throw Refuse(instruction, "a branch on what may be a mask or a number");
                    }

                    return;
                case "SBranch" or "SEndpgm" or "SNop" or "SClause" or "SInstPrefetch" or "SWaitcnt" or "SWaitcntDepctr" or
                    "SCodeEnd" or "SSleep" or "SWaitIdle" or "SIcacheInv" or "STtraceData" or "STtraceDataImm":
                    return;
                case "SBarrier" or "STrap" or "SSetprio" or "SDenormMode" or "SRoundMode" when layout.Compute:
                    return;
                default:
                    throw Refuse(instruction, "a program control instruction the analysis does not describe");
            }
        }

        private void NoteLaneBranch(Gen5ShaderInstruction instruction, bool isClean)
        {
            _laneBranches.Add(instruction.Pc);
            if (isClean)
            {
                _cleanBranches.Add(instruction.Pc);
            }
        }

        /// <summary>Whether the instruction reads the VGPRs of another lane.</summary>
        private bool ReadsOtherLane(Gen5ShaderInstruction instruction) =>
            instruction.Control is Gen5DppControl or Gen5Dpp8Control ||
            (instruction.Opcode.StartsWith("VReadlane", StringComparison.Ordinal) && SpillRead(instruction) is null) ||
            instruction.Opcode.StartsWith("VReadfirstlane", StringComparison.Ordinal) ||
            instruction.Opcode.StartsWith("VPermlane", StringComparison.Ordinal);

        /// <summary>The scalar register V_READLANE and V_READFIRSTLANE write.</summary>
        private static int? LaneRead(Gen5ShaderInstruction instruction) =>
            instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: < Scc } destination, ..] &&
            (instruction.Opcode.StartsWith("VReadlane", StringComparison.Ordinal) ||
             instruction.Opcode.StartsWith("VReadfirstlane", StringComparison.Ordinal))
                ? (int)destination.Value
                : null;

        // LDS of a pixel program is the lane's own; ADDTID only adds the lane's number to the address.
        private static bool AddsLaneNumber(Gen5ShaderInstruction instruction) =>
            instruction.Opcode is "DsWriteAddtidB32" or "DsReadAddtidB32" ||
            instruction.Control is Gen5GlobalMemoryControl { AddThreadId: true };

        private void CheckVector(Gen5ShaderInstruction instruction, Holds[] state)
        {
            var opcode = instruction.Opcode;
            if (!layout.CrossLanes && instruction.Control is (Gen5DppControl or Gen5Dpp8Control))
            {
                throw Refuse(instruction, "DPP");
            }

            if ((!FollowsCopies && IsWritelane(instruction)) ||
                (!layout.CrossLanes && (ReadsOtherLane(instruction) || opcode.StartsWith("VMbcnt", StringComparison.Ordinal))))
            {
                throw Refuse(instruction, "a read or write of another lane");
            }

            if (!(layout.CrossLanes && AddsLaneNumber(instruction)) && !(layout.Compute && instruction.Encoding == Gen5ShaderEncoding.Ds) && (instruction.Encoding is not (Gen5ShaderEncoding.Vop1 or Gen5ShaderEncoding.Vop2 or Gen5ShaderEncoding.Vop3 or
                    Gen5ShaderEncoding.Vop3p or Gen5ShaderEncoding.Vopc or Gen5ShaderEncoding.Vintrp or Gen5ShaderEncoding.Mubuf or
                    Gen5ShaderEncoding.Mtbuf or Gen5ShaderEncoding.Mimg or Gen5ShaderEncoding.Flat or Gen5ShaderEncoding.Exp) ||
                instruction.Control is Gen5GlobalMemoryControl { AddThreadId: true } || opcode.Contains("Raw", StringComparison.Ordinal)))
            {
                throw Refuse(instruction, "a vector instruction the analysis does not describe");
            }

            if (MaskRead(instruction) is { } selected && !IsMask(state[selected]))
            {
                if (!layout.Compute || state[selected] != Holds.Data)
                {
                    throw Refuse(instruction, "a number as a lane mask");
                }

                AddNumber(_numberMasks, instruction, selected);
            }

            foreach (var slot in DataReads(instruction))
            {
                if (!IsData(state[slot]) && !BallotsNumber(instruction, slot, state, check: true))
                {
                    throw Refuse(instruction, "a lane mask as a number");
                }
            }

            CheckConstants(instruction, state);
        }

        /// <summary>A compare of numbers alone gives every lane that is on the same bit, so the lanes agree if they are all on
        /// or all off.</summary>
        private static bool IsUniformCompare(Gen5ShaderInstruction instruction, Holds[] state)
        {
            if (!instruction.Opcode.StartsWith("VCmp", StringComparison.Ordinal) || !(IsZeroForAll(state[ExecLo])))
            {
                return false;
            }

            for (var index = 0; index < instruction.Sources.Count; index++)
            {
                if (instruction.Sources[index].Kind == Gen5OperandKind.VectorRegister && Gen5SourceOperands.Width(instruction, index) != 0)
                {
                    return false;
                }
            }

            return true;
        }

        // ---- reads and writes ----

        /// <summary>The lane mask a vector instruction selects by, VCC when it names none.</summary>
        private static int? MaskRead(Gen5ShaderInstruction instruction)
        {
            if (instruction.Opcode.StartsWith("VDivFmas", StringComparison.Ordinal))
            {
                return VccLo;
            }

            if (!SelectsByMask(instruction.Opcode))
            {
                return null;
            }

            if (instruction.Sources.Count < 3)
            {
                return VccLo;
            }

            return instruction.Sources[2].Kind == Gen5OperandKind.ScalarRegister
                ? (int)instruction.Sources[2].Value
                : throw Refuse(instruction, "a lane mask that is no register");
        }

        private static bool SelectsByMask(string opcode) => opcode is "VCndmaskB32" or
            "VAddCoCiU32" or "VSubCoCiU32" or "VSubrevCoCiU32" or "VAddcU32" or "VSubbU32" or "VSubbrevU32";

        /// <summary>The first register of the lane mask a vector instruction writes, EXEC for V_CMPX.</summary>
        private static int? MaskWritten(Gen5ShaderInstruction instruction)
        {
            var opcode = instruction.Opcode;
            if (opcode.StartsWith("VCmpx", StringComparison.Ordinal))
            {
                return ExecLo;
            }

            uint? register = null;
            if (opcode.StartsWith("VCmp", StringComparison.Ordinal))
            {
                register = instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister } named, ..] ? named.Value
                    : instruction.Control is Gen5SdwaControl { ScalarDestination: { } sdwa } ? sdwa : VccLo;
            }
            else if (instruction.Control is Gen5Vop3Control { ScalarDestination: { } carry })
            {
                register = carry;
            }
            else if (Gen5SourceOperands.WritesVccUnnamed(instruction) || instruction.Control is Gen5SdwaControl { ScalarDestination: not null })
            {
                register = VccLo;
            }

            return register switch
            {
                null or Null => null,
                < Scc => (int)register,
                _ => throw Refuse(instruction, "a lane mask past the register file"),
            };
        }

        /// <summary>Whether the register after a mask a vector instruction writes is cleared as its high half.</summary>
        private bool ClearsNext(int mask) => mask switch
        {
            VccLo => !layout.VccIsLowHalf,
            ExecLo => true,
            _ => !layout.SingleMasks && mask < ExecHi,
        };

        /// <summary>The registers a scalar instruction that is no mask operation reads, and SCC.</summary>
        private List<int> Reads(Gen5ShaderInstruction instruction)
        {
            var slots = DataReads(instruction);
            var opcode = instruction.Opcode;
            // S_ADDK, S_MULK, S_CMPK and S_CMOVK take their destination as an operand, S_BITSET keeps the rest of it.
            if ((instruction.Encoding == Gen5ShaderEncoding.Sopk && opcode is not "SMovkI32") ||
                opcode.StartsWith("SBitset", StringComparison.Ordinal))
            {
                foreach (var destination in instruction.Destinations)
                {
                    AddRange(slots, destination, instruction.DestinationWidth);
                }
            }

            if (opcode is "SAddcU32" or "SSubbU32" or "SCmovkI32")
            {
                slots.Add(Scc);
            }

            return slots;
        }

        /// <summary>The registers an instruction reads as numbers through its operands and implicitly.</summary>
        private List<int> DataReads(Gen5ShaderInstruction instruction)
        {
            var slots = new List<int>();
            for (var index = 0; index < instruction.Sources.Count; index++)
            {
                if (index == 2 && SelectsByMask(instruction.Opcode))
                {
                    continue;
                }

                if (instruction.Sources[index] is { Kind: Gen5OperandKind.EncodedConstant, Value: 253 })
                {
                    slots.Add(Scc);
                }

                // A global access without a base register names NULL for it, and the pair does not go on into EXEC.
                if (instruction.Control is Gen5GlobalMemoryControl &&
                    instruction.Sources[index] is { Kind: Gen5OperandKind.ScalarRegister, Value: Null })
                {
                    continue;
                }

                if (layout.SkipsUnread && IsSamplerField(instruction, index))
                {
                    AddRange(slots, instruction.Sources[index], SamplerWordsRead);
                    continue;
                }

                // The one scalar a data share instruction names is M0.
                var width = instruction.Encoding == Gen5ShaderEncoding.Ds ? 1u : Gen5SourceOperands.Width(instruction, index);
                AddRange(slots, instruction.Sources[index], width);
            }

            if (instruction.Control is Gen5GlobalMemoryControl global)
            {
                if (global.ScalarAddress < Null)
                {
                    AddRange(slots, Gen5Operand.Scalar(global.ScalarAddress), 2);
                }

                if (global.DynamicOffsetRegister is { } offset)
                {
                    AddRange(slots, Gen5Operand.Scalar(offset), 1);
                }
            }

            if (instruction.Control is Gen5ScalarMemoryControl { DynamicOffsetRegister: { } dynamicOffset })
            {
                AddRange(slots, Gen5Operand.Scalar(dynamicOffset), 1);
            }

            if (instruction.Encoding == Gen5ShaderEncoding.Vintrp || instruction.Opcode.StartsWith("VInterp", StringComparison.Ordinal) ||
                instruction.Opcode.StartsWith("VMovrel", StringComparison.Ordinal) || instruction.Opcode.StartsWith("VSwaprel", StringComparison.Ordinal))
            {
                slots.Add(M0);
            }

            return slots;
        }

        private static void AddRange(List<int> slots, Gen5Operand operand, uint width)
        {
            if (operand.Kind != Gen5OperandKind.ScalarRegister)
            {
                return;
            }

            for (var register = operand.Value; register < operand.Value + width && register < Scc; register++)
            {
                // NULL reads as zero.
                if (register != Null)
                {
                    slots.Add((int)register);
                }
            }
        }

        private static List<int> DataWrites(Gen5ShaderInstruction instruction)
        {
            var slots = new List<int>();
            if (instruction.Encoding == Gen5ShaderEncoding.Sopc || instruction.Opcode.StartsWith("SCmpk", StringComparison.Ordinal))
            {
                return slots;
            }

            foreach (var destination in instruction.Destinations)
            {
                AddRange(slots, destination, instruction.DestinationWidth);
            }

            if (instruction.Control is Gen5ScalarMemoryControl memory && instruction.Destinations.Count > 0)
            {
                AddRange(slots, instruction.Destinations[0], memory.DestinationCount);
            }

            return slots;
        }

        private static bool WritesScc(Gen5ShaderInstruction instruction) =>
            instruction.Encoding is Gen5ShaderEncoding.Sop1 or Gen5ShaderEncoding.Sop2 or Gen5ShaderEncoding.Sopc or Gen5ShaderEncoding.Sopk &&
            (Gen5WaveLaneLocalAnalysis.WritesScc(instruction.Opcode) || instruction.Opcode.StartsWith("SQuadmask", StringComparison.Ordinal));

        private static bool TryDecode(Gen5ShaderInstruction instruction, out MaskOperation operation)
        {
            operation = default;
            var name = instruction.Opcode.AsSpan();
            var wide = name.EndsWith("B64", StringComparison.Ordinal);
            if (name.Length < 5 || name[0] != 'S' || (!wide && !name.EndsWith("B32", StringComparison.Ordinal)) ||
                instruction.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister, Value: < Scc }, ..] || instruction.Sources.Count == 0)
            {
                return false;
            }

            name = name[1..^3];
            var saves = name.EndsWith("Saveexec", StringComparison.Ordinal);
            var writes = name.EndsWith("Wrexec", StringComparison.Ordinal);
            if (saves || writes)
            {
                name = name[..^(saves ? "Saveexec" : "Wrexec").Length];
            }

            var logic = name switch
            {
                "Mov" => Logic.Move,
                "Cmov" => Logic.ConditionalMove,
                "Not" => Logic.Not,
                "Wqm" => Logic.WholeQuad,
                "And" => Logic.And,
                "Or" => Logic.Or,
                "Xor" => Logic.Xor,
                "Nand" => Logic.Nand,
                "Nor" => Logic.Nor,
                "Xnor" => Logic.Xnor,
                "Andn1" => Logic.AndNot1,
                "Andn2" => Logic.AndNot2,
                "Orn1" => Logic.OrNot1,
                "Orn2" => Logic.OrNot2,
                "Cselect" => Logic.Select,
                _ => Logic.None,
            };
            if (logic == Logic.None || ((saves || writes) && logic < Logic.And))
            {
                return false;
            }

            operation = new MaskOperation(logic, wide, saves, writes);
            return saves || writes || logic is Logic.Move or Logic.ConditionalMove or Logic.Not or Logic.WholeQuad || instruction.Sources.Count > 1;
        }

        // Everything but the scalar units leaves a lane that is off alone and reads EXEC.
        private static bool IsScalar(Gen5ShaderInstruction instruction) => instruction.Encoding is Gen5ShaderEncoding.Sop1 or
            Gen5ShaderEncoding.Sop2 or Gen5ShaderEncoding.Sopc or Gen5ShaderEncoding.Sopk or Gen5ShaderEncoding.Sopp or
            Gen5ShaderEncoding.Smem or Gen5ShaderEncoding.Smrd;

        /// <summary>The slots an instruction reads and surely writes, for liveness.</summary>
        private void Access(Gen5ShaderInstruction instruction, out SlotSet reads, out SlotSet writes)
        {
            reads = default;
            writes = default;
            if (AccessSpill(instruction, ref reads, ref writes))
            {
                return;
            }

            if (!IsScalar(instruction))
            {
                reads.Add(ExecLo);
                ReadParked(instruction, ref reads);
                foreach (var slot in DataReads(instruction))
                {
                    reads.Add(slot);
                }

                if (MaskRead(instruction) is { } selected)
                {
                    reads.Add(selected);
                }

                if (MaskWritten(instruction) is { } mask)
                {
                    writes.Add(mask);
                    if (ClearsNext(mask))
                    {
                        writes.Add(mask + 1);
                    }
                }

                if (LaneRead(instruction) is { } read)
                {
                    writes.Add(read);
                }

                if (KeepsPixel(instruction))
                {
                    writes.Add(Valid);
                }

                return;
            }

            if (instruction.Encoding == Gen5ShaderEncoding.Sopp)
            {
                switch (instruction.Opcode)
                {
                    case "SCbranchExecz" or "SCbranchExecnz":
                        reads.Add(ExecLo);
                        break;
                    case "SCbranchVccz" or "SCbranchVccnz":
                        reads.Add(VccLo);
                        if (!layout.VccIsLowHalf)
                        {
                            reads.Add(VccHi);
                        }

                        break;
                    case "SCbranchScc0" or "SCbranchScc1":
                        reads.Add(Scc);
                        break;
                }

                return;
            }

            if (instruction.Encoding is Gen5ShaderEncoding.Sop1 or Gen5ShaderEncoding.Sop2 && TryDecode(instruction, out var operation))
            {
                foreach (var slot in DataReads(instruction))
                {
                    reads.Add(slot);
                }

                var destination = (int)instruction.Destinations[0].Value;
                writes.Add(destination);
                if (operation.Wide)
                {
                    writes.Add(destination + 1);
                }

                if (operation.SavesExec || operation.WritesExecToo)
                {
                    reads.Add(ExecLo);
                    reads.Add(ExecHi);
                    writes.Add(ExecLo);
                    writes.Add(ExecHi);
                }

                if (operation.Logic is Logic.Select or Logic.ConditionalMove)
                {
                    reads.Add(Scc);
                }

                if (operation.Logic == Logic.ConditionalMove)
                {
                    reads.Add(destination);
                    reads.Add(Math.Min(destination + 1, ExecHi));
                }

                if (operation.WritesScc)
                {
                    writes.Add(Scc);
                }

                return;
            }

            foreach (var slot in Reads(instruction))
            {
                reads.Add(slot);
            }

            foreach (var slot in DataWrites(instruction))
            {
                writes.Add(slot);
            }

            if (WritesScc(instruction))
            {
                writes.Add(Scc);
            }
        }

        private static bool KeepsPixel(Gen5ShaderInstruction instruction) => instruction.Control is Gen5ExportControl { ValidMask: true };

        // The pixel is kept by its valid mask, and by the EXEC it ends with in a program that exports none.
        private SlotSet LiveAtExit()
        {
            SlotSet live = default;
            if (!layout.Compute)
            {
                live.Add(_exportsValidMask ? Valid : ExecLo);
            }

            return live;
        }

        // ---- branches lanes take on their own ----

        private void CheckLaneBranches(Holds[][] inputs)
        {
            if (_laneBranches.Count == 0)
            {
                return;
            }

            var after = PostDominators();
            var behind = Array.ConvertAll(after, static blocks => blocks.Count(static passed => passed));
            // A branch the wave takes needs all of it, so the branches around it are the wave's too.
            for (var changed = true; changed;)
            {
                changed = false;
                for (var number = 0; number < _blocks.Count; number++)
                {
                    var block = _blocks[number];
                    var branch = instructions[block.End - 1];
                    if (inputs[number] is null || !_laneBranches.Contains(branch.Pc) || _waveBranches.Contains(branch.Pc) ||
                        block.Taken == block.Fallen)
                    {
                        continue;
                    }

                    try
                    {
                        if (namedWaveBranches?.Contains(branch.Pc) == true)
                        {
                            throw Refuse(branch, "a branch the wave has to take");
                        }

                        CheckLaneBranch(number, branch, after, behind, inputs);
                    }
                    catch (RefusedException) when (layout.CrossLanes)
                    {
                        if (!_cleanBranches.Contains(branch.Pc) && !_absentBranches.Contains(branch.Pc))
                        {
                            throw Refuse(branch, "a branch of the wave on a mask with bits of lanes that do not run");
                        }

                        _waveBranches.Add(branch.Pc);
                        changed = true;
                    }
                }
            }
        }

        private void CheckLaneBranch(int number, Gen5ShaderInstruction branch, bool[][] after, int[] behind, Holds[][] inputs)
        {
            var block = _blocks[number];
            var takenWhenClear = branch.Opcode is "SCbranchExecz" or "SCbranchVccz" or "SCbranchScc0";
            var laneWay = takenWhenClear ? block.Taken : block.Fallen;
            var waveWay = takenWhenClear ? block.Fallen : block.Taken;
            // The blocks every way passes come one after the other: the first has all of them behind it but this one.
            var meeting = Enumerable.Range(0, Exit + 1).FirstOrDefault(
                candidate => candidate != number && after[number][candidate] && behind[candidate] == behind[number] - 1, -1);
            if (meeting < 0)
            {
                throw Refuse(branch, "a lane branch with no way out");
            }

            if (layout.CrossLanes && !_cleanBranches.Contains(branch.Pc))
            {
                throw Refuse(branch, "a lane branch on a mask with bits of lanes that do not run");
            }

            var clear = ClearAt(block, branch);
            var clean = layout.CrossLanes ? CleanAt(block, inputs[number]) : default;
            _region = layout.CrossLanes ? [] : null;
            var lane = FollowOff(laneWay, meeting, clear, clean, branch, alone: true, out var laneWrites);
            var wave = FollowOff(waveWay, meeting, clear, clean, branch, alone: false, out var waveWrites);
            if (_region is { } region)
            {
                _regions[branch.Pc] = region;
            }

            var live = meeting == Exit ? LiveAtExit() : _blocks[meeting].LiveIn;
            for (var slot = 0; slot < _slotCount; slot++)
            {
                // EXEC_HI is 0 in a pixel wave, whoever wrote it.
                if ((slot == ExecHi && !layout.Compute) || !live.Contains(slot) || (!laneWrites.Contains(slot) && !waveWrites.Contains(slot)))
                {
                    continue;
                }

                // A number has to be the same whole, a mask only in the lane's bit.
                var isMask = slot is ExecLo or Valid || (meeting != Exit && inputs[meeting] is { } holds && IsLaneMask(holds[slot]));
                if (!isMask || lane[slot] == UnknownBit || lane[slot] != wave[slot])
                {
                    throw Refuse(branch, $"{Name(slot)} depends on the other lanes behind a lane branch");
                }
            }
        }

        private static string Name(int slot) => slot switch
        {
            Scc => "scc",
            Valid => "the valid mask",
            VccLo => "vcc_lo",
            VccHi => "vcc_hi",
            M0 => "m0",
            ExecLo => "exec_lo",
            ExecHi => "exec_hi",
            < Scc => $"s{slot}",
            _ => "a scalar parked in a lane",
        };

        /// <summary>For each block, the exit included, the blocks every way from it to the exit passes.</summary>
        private bool[][] PostDominators()
        {
            var count = Exit + 1;
            var after = new bool[count][];
            for (var number = 0; number < count; number++)
            {
                after[number] = new bool[count];
                Array.Fill(after[number], number != Exit);
            }

            after[Exit][Exit] = true;
            for (var changed = true; changed;)
            {
                changed = false;
                for (var number = Exit - 1; number >= 0; number--)
                {
                    for (var other = 0; other < count; other++)
                    {
                        if (after[number][other] && other != number &&
                            _blocks[number].Successors.Any(successor => !after[successor][other]))
                        {
                            after[number][other] = false;
                            changed = true;
                        }
                    }
                }
            }

            return after;
        }

        /// <summary>The slots whose lane bit is clear when the lane branch's condition is: what the condition was made from in
        /// its own block, and every mask made inside one of those.</summary>
        private SlotSet ClearAt(Block block, Gen5ShaderInstruction branch)
        {
            // Every write gives a slot a new number, a copy the number it copies; inside[n] are the numbers n is a part of.
            var numbers = new int[_slotCount];
            var inside = new List<List<int>>(_slotCount);
            for (var slot = 0; slot < _slotCount; slot++)
            {
                numbers[slot] = slot;
                inside.Add([]);
            }

            int Fresh(params ReadOnlySpan<int> parts)
            {
                inside.Add([.. parts]);
                return inside.Count - 1;
            }

            for (var index = block.Start; index < block.End - 1; index++)
            {
                var instruction = instructions[index];
                if (SpillWrite(instruction) is { } parked)
                {
                    numbers[parked] = instruction.Sources[0] is { Kind: Gen5OperandKind.ScalarRegister } source ? numbers[source.Value] : Fresh();
                    continue;
                }

                if (SpillRead(instruction) is { } copy)
                {
                    numbers[(int)instruction.Destinations[0].Value] = numbers[copy];
                    continue;
                }

                if (!IsScalar(instruction))
                {
                    if (MaskWritten(instruction) is { } mask)
                    {
                        numbers[mask] = Fresh(numbers[ExecLo]);
                        if (ClearsNext(mask))
                        {
                            numbers[mask + 1] = Fresh();
                        }
                    }

                    if (LaneRead(instruction) is { } read)
                    {
                        numbers[read] = Fresh();
                    }

                    continue;
                }

                if (instruction.Encoding is Gen5ShaderEncoding.Sop1 or Gen5ShaderEncoding.Sop2 && TryDecode(instruction, out var operation))
                {
                    int Number(int source) => source < instruction.Sources.Count &&
                        instruction.Sources[source] is { Kind: Gen5OperandKind.ScalarRegister } operand ? numbers[operand.Value] : Fresh();
                    var a = Number(0);
                    var b = operation.SavesExec || operation.WritesExecToo ? numbers[ExecLo] : Number(1);
                    var result = operation.Logic switch
                    {
                        Logic.Move => a,
                        Logic.And => Fresh(a, b),
                        Logic.AndNot1 => Fresh(b),
                        Logic.AndNot2 => Fresh(a),
                        _ => Fresh(),
                    };
                    var destination = (int)instruction.Destinations[0].Value;
                    if (operation.WritesScc)
                    {
                        numbers[Scc] = result;
                    }

                    numbers[destination] = operation.SavesExec ? numbers[ExecLo] : result;
                    if (operation.Wide)
                    {
                        numbers[destination + 1] = Fresh();
                    }

                    if (operation.SavesExec || operation.WritesExecToo)
                    {
                        numbers[ExecLo] = result;
                        numbers[ExecHi] = Fresh();
                    }

                    continue;
                }

                foreach (var slot in DataWrites(instruction))
                {
                    numbers[slot] = Fresh();
                }

                if (WritesScc(instruction))
                {
                    numbers[Scc] = Fresh();
                }
            }

            var condition = numbers[branch.Opcode switch
            {
                "SCbranchExecz" or "SCbranchExecnz" => ExecLo,
                "SCbranchVccz" or "SCbranchVccnz" => VccLo,
                _ => Scc,
            }];
            bool IsClear(int number) => number == condition || inside[number].Any(IsClear);
            SlotSet clear = default;
            for (var slot = 0; slot < _slotCount; slot++)
            {
                if (IsClear(numbers[slot]))
                {
                    clear.Add(slot);
                }
            }

            return clear;
        }

        /// <summary>The masks at the end of a block without bits of lanes that do not run.</summary>
        private SlotSet CleanAt(Block block, Holds[] input)
        {
            var state = (Holds[])input.Clone();
            for (var index = block.Start; index < block.End; index++)
            {
                Transfer(instructions[index], state, check: false);
            }

            SlotSet clean = default;
            for (var slot = 0; slot < _slotCount; slot++)
            {
                if (Shape.Of(state[slot]).IsClean)
                {
                    clean.Add(slot);
                }
            }

            return clean;
        }

        /// <summary>Runs a lane whose bit of the branch condition is clear from <paramref name="start"/> to
        /// <paramref name="meeting"/> over every way the program has, and returns its bit of each slot there.</summary>
        private int[] FollowOff(
            int start, int meeting, in SlotSet clear, SlotSet clean, Gen5ShaderInstruction branch, bool alone, out SlotSet writes)
        {
            writes = default;
            var entry = new int[_slotCount];
            for (var slot = 0; slot < _slotCount; slot++)
            {
                entry[slot] = clear.Contains(slot) ? ClearBit : slot;
            }

            var inputs = new int[Exit + 1][];
            inputs[start] = entry;
            var pending = new Queue<int>();
            if (start != meeting)
            {
                pending.Enqueue(start);
            }

            while (pending.TryDequeue(out var number))
            {
                var bits = (int[])inputs[number].Clone();
                for (var index = _blocks[number].Start; index < _blocks[number].End; index++)
                {
                    FollowOff(instructions[index], bits, clean, branch, alone, ref writes);
                }

                foreach (var successor in _blocks[number].Successors)
                {
                    if (alone && successor <= number && successor != meeting)
                    {
                        // The wave's own loops end; this one would run on what the lane has after it left the wave.
                        throw Refuse(branch, "a loop on the way a lane takes alone");
                    }

                    var changed = inputs[successor] is null;
                    if (changed)
                    {
                        inputs[successor] = (int[])bits.Clone();
                    }
                    else
                    {
                        for (var slot = 0; slot < _slotCount; slot++)
                        {
                            if (inputs[successor][slot] != bits[slot] && inputs[successor][slot] != UnknownBit)
                            {
                                inputs[successor][slot] = UnknownBit;
                                changed = true;
                            }
                        }
                    }

                    if (changed && successor != meeting)
                    {
                        pending.Enqueue(successor);
                    }
                }
            }

            // A way that never gets there says nothing about what the registers hold behind it.
            return inputs[meeting] ?? throw Refuse(branch, "a lane branch with no way out");
        }

        private void FollowOff(
            Gen5ShaderInstruction instruction, int[] bits, SlotSet clean, Gen5ShaderInstruction branch, bool alone, ref SlotSet writes)
        {
            if (!alone || !layout.Compute)
            {
                _region?.Add(instruction.Pc);
            }

            if (layout.Compute)
            {
                CheckAsked(instruction, bits, branch, alone, ref writes);
            }

            if (FollowSpillOff(instruction, bits, clean, ref writes))
            {
                return;
            }

            if (!layout.Compute && (_waveBranches.Contains(instruction.Pc) || _quadMasks.Contains(instruction.Pc) ||
                _maskNumbers.ContainsKey(instruction.Pc) || ReadsOtherLane(instruction)))
            {
                throw Refuse(branch, "a use of the other lanes behind a lane branch");
            }

            if (!IsScalar(instruction))
            {
                if (UsesImplicitDerivatives(instruction.Opcode))
                {
                    throw Refuse(branch, "an implicit derivative behind a lane branch");
                }

                if (bits[ExecLo] != ClearBit)
                {
                    throw Refuse(branch, $"a lane that is off may run {instruction.Opcode} behind a lane branch");
                }

                if (KeepsPixel(instruction))
                {
                    bits[Valid] = ClearBit;
                    writes.Add(Valid);
                }

                if (MaskWritten(instruction) is { } mask)
                {
                    bits[mask] = ClearBit;
                    writes.Add(mask);
                    if (ClearsNext(mask))
                    {
                        bits[mask + 1] = ClearBit;
                        writes.Add(mask + 1);
                    }
                }

                if (LaneRead(instruction) is { } read)
                {
                    bits[read] = UnknownBit;
                    writes.Add(read);
                }

                return;
            }

            if (instruction.Encoding is Gen5ShaderEncoding.Sop1 or Gen5ShaderEncoding.Sop2 && TryDecode(instruction, out var operation))
            {
                var destination = (int)instruction.Destinations[0].Value;
                var exec = operation.SavesExec || operation.WritesExecToo;
                var low = CombineBits(operation.Logic, Bit(instruction, 0, 0, bits), exec ? bits[ExecLo] : Bit(instruction, 1, 0, bits));
                var high = CombineBits(operation.Logic, Bit(instruction, 0, 1, bits), exec ? bits[ExecHi] : Bit(instruction, 1, 1, bits));
                void Set(int slot, int bit, ref SlotSet written)
                {
                    // With real lanes the bit of a lane that never ran is followed too, as whole-wave code turns such lanes on.
                    // EXEC never has it, so only a mask that has not either reads back as it was.
                    var isWhole = !layout.CrossLanes || bit == ClearBit || (bit >= 0 && clean.Contains(bit));
                    bits[slot] = slot == ExecHi && !layout.Compute ? ClearBit : slot == ExecLo && !isWhole ? UnknownBit : bit;
                    written.Add(slot);
                }

                var saved = (Low: bits[ExecLo], High: bits[ExecHi]);
                if (operation.WritesScc)
                {
                    Set(Scc, low, ref writes);
                }

                Set(destination, operation.SavesExec ? saved.Low : low, ref writes);
                if (operation.Wide)
                {
                    Set(destination + 1, operation.SavesExec ? saved.High : high, ref writes);
                }

                if (exec)
                {
                    Set(ExecLo, low, ref writes);
                    Set(ExecHi, ClearBit, ref writes);
                }

                return;
            }

            foreach (var slot in DataWrites(instruction))
            {
                bits[slot] = UnknownBit;
                writes.Add(slot);
            }

            if (WritesScc(instruction))
            {
                bits[Scc] = UnknownBit;
                writes.Add(Scc);
            }
        }

        private static int Bit(Gen5ShaderInstruction instruction, int source, int half, int[] bits)
        {
            if (source >= instruction.Sources.Count)
            {
                return UnknownBit;
            }

            var operand = instruction.Sources[source];
            return operand.Kind switch
            {
                Gen5OperandKind.ScalarRegister when operand.Value + half < Scc => bits[operand.Value + half],
                Gen5OperandKind.EncodedConstant when operand.Value == 128 => ClearBit,
                Gen5OperandKind.EncodedConstant when operand.Value == 193 => SetBit,
                _ => UnknownBit,
            };
        }

        private static int NotBit(int bit) => bit switch
        {
            ClearBit => SetBit,
            SetBit => ClearBit,
            _ => UnknownBit,
        };

        private static int AndBit(int left, int right) =>
            left == ClearBit || right == ClearBit ? ClearBit
            : left == SetBit ? right
            : right == SetBit ? left
            : left == right ? left
            : UnknownBit;

        private static int OrBit(int left, int right) =>
            left == SetBit || right == SetBit ? SetBit
            : left == ClearBit ? right
            : right == ClearBit ? left
            : left == right ? left
            : UnknownBit;

        private static int XorBit(int left, int right) =>
            left == ClearBit ? right
            : right == ClearBit ? left
            : left == SetBit ? NotBit(right)
            : right == SetBit ? NotBit(left)
            : UnknownBit;

        private static int CombineBits(Logic logic, int a, int b) => logic switch
        {
            Logic.Move => a,
            Logic.Not => NotBit(a),
            Logic.Select => a == b ? a : UnknownBit,
            Logic.And => AndBit(a, b),
            Logic.Or => OrBit(a, b),
            Logic.Xor => XorBit(a, b),
            Logic.Nand => NotBit(AndBit(a, b)),
            Logic.Nor => NotBit(OrBit(a, b)),
            Logic.Xnor => NotBit(XorBit(a, b)),
            Logic.AndNot1 => AndBit(NotBit(a), b),
            Logic.AndNot2 => AndBit(a, NotBit(b)),
            Logic.OrNot1 => OrBit(NotBit(a), b),
            Logic.OrNot2 => OrBit(a, NotBit(b)),
            // A lane that is off can be turned on by its quad.
            _ => UnknownBit,
        };
    }
}
