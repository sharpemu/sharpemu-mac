// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// Translates the code reachable from one entry point through direct jumps into one piece of ARM64 code.
/// </summary>
/// <remarks>
/// <para>Host registers: x0-x15 are the guest registers in x86 encoding order, x28 is the
/// <see cref="GuestState"/>, x26 and x27 carry PF and AF, x16, x17 and x19-x24 are temporaries, and NZCV
/// holds ZF, SF, OF and the inverted CF. x18 belongs to macOS and is never touched.</para>
/// <para>v0-v15 and v24-v31 hold the vector registers; RegionTranslator.Vector.cs says how.</para>
/// <para>A direct jump or call out of the region is a <see cref="RegionLink"/>: one branch that first goes to
/// a stub for the dispatcher and is patched once its target is translated. Indirect ones go through the
/// dispatcher with the guest target in x17. Calls also push the guest and the host return address on the
/// return stack (x25), so that a matching return is a plain host return, which the CPU predicts.</para>
/// <para>A region ends where other regions already have the code that follows, and links to it. Otherwise each case of
/// a switch, which only an indirect jump leads to, would come with a copy of the rest of its function. That can be
/// at any joint: an entry or the target of a direct jump.</para>
/// <para>Every joint begins with a nop. When the guest code has changed, it becomes a branch to the region's last few
/// instructions, which leave with <see cref="GuestExit.Stale"/>.</para>
/// <para>The code refers to nothing by host address, so it can be placed anywhere.</para>
/// </remarks>
internal sealed partial class RegionTranslator(
    GuestCodeReader reader,
    MemoryOrdering ordering,
    GuestRange stops,
    bool alternateFloat,
    MovedRange moved,
    SiteNotes notes,
    AddressSet? joints = null)
{
    private static readonly IReadOnlySet<ulong> NoFunctions = new HashSet<ulong>();

    private const int LinkRegister = 30;
    private const int MaxInstructions = 4096;
    private const long MaxDistance = 1 << 18;
    private const RflagsBits Tracked =
        RflagsBits.CF | RflagsBits.PF | RflagsBits.AF | RflagsBits.ZF | RflagsBits.SF | RflagsBits.OF;
    private const RflagsBits HostFlags = RflagsBits.CF | RflagsBits.ZF | RflagsBits.SF | RflagsBits.OF;

    private readonly GuestDecoder _decoder = new(reader, stops);
    private readonly RegionReader _region = new(reader);
    private readonly Dictionary<ulong, Instruction> _instructions = [];
    private readonly SortedSet<ulong> _leaders = [];
    private readonly Dictionary<ulong, Label> _labels = [];
    private readonly SortedSet<ulong> _entries = [];
    private readonly HashSet<ulong> _jumpTargets = [];
    private readonly Dictionary<ulong, RflagsBits> _liveIn = [];
    private readonly List<(Label Label, ulong Rip, GuestExit Exit, int Value)> _sideExits = [];
    private readonly List<(Label Label, ulong Target, ulong From)> _farJumps = [];
    private readonly List<(int Word, ulong Target)> _links = [];
    private readonly List<GuestSite> _sites = [];
    private readonly Dictionary<ulong, Label> _linkStubs = [];
    private readonly List<Label> _returnMisses = [];
    private IReadOnlySet<ulong> _functions = NoFunctions;
    private ulong _nextLeader;
    private int _limit;
    private readonly Arm64Emitter _code = new();

    // Kept from region to region, because a game's code is tens of thousands of them.
    private readonly List<Label> _labelPool = [];
    private readonly Stack<ulong> _undecoded = [];
    private readonly List<Block> _blocks = [];
    private readonly List<Instruction> _block = [];
    private RflagsBits[] _after = new RflagsBits[64];
    private int _labelsUsed;

    /// <summary>How many guest instructions the last region held.</summary>
    public int InstructionCount => _instructions.Count;

    /// <summary>
    /// Translates from <paramref name="entry"/>. Returns null when there is no readable code there.
    /// </summary>
    /// <remarks>
    /// The result can be entered at several guest addresses: the entry and every return address behind a
    /// call. Without the latter, each call site would get its own copy of the rest of its function.
    /// </remarks>
    /// <param name="entry">Where to begin.</param>
    /// <param name="functions">Known starts of functions. A region does not continue into another one, or functions
    /// that end in a jump to another would hold a copy of it.</param>
    public TranslatedRegion? Translate(ulong entry, IReadOnlySet<ulong>? functions = null)
    {
        _functions = functions ?? NoFunctions;
        for (_limit = MaxInstructions; ; _limit /= 2)
        {
            // Most instructions become a few words, but a region full of the longest ones outgrows the 1 MiB that a
            // conditional branch can cross. A smaller one ends with links to the rest.
            var region = TranslateRegion(entry);
            if (!_code.IsOutOfReach)
            {
                return region;
            }
        }
    }

    /// <summary>One attempt with at most about <see cref="_limit"/> instructions. Unusable if a branch did not reach.</summary>
    private TranslatedRegion? TranslateRegion(ulong entry)
    {
        var notesSeen = notes.Count;
        _instructions.Clear();
        _leaders.Clear();
        _labels.Clear();
        _entries.Clear();
        _jumpTargets.Clear();
        _liveIn.Clear();
        _sideExits.Clear();
        _farJumps.Clear();
        _links.Clear();
        _sites.Clear();
        _linkStubs.Clear();
        _returnMisses.Clear();
        _supported.Clear();
        _region.Reset();
        _code.Clear();
        _labelsUsed = 0;

        Discover(entry);
        if (!_leaders.Contains(entry))
        {
            return null;
        }

        _entries.Add(entry);
        _entries.IntersectWith(_leaders);
        FindMovedAccesses();
        SolveFlagLiveness();
        foreach (var leader in _leaders)
        {
            _labels[leader] = NewLabel();
        }

        var spans = new List<(ulong Start, ulong End)>();
        var order = _leaders.ToArray();
        for (var i = 0; i < order.Length; i++)
        {
            _nextLeader = i + 1 < order.Length ? order[i + 1] : 0;
            var end = EmitBlock(order[i]);
            if (spans.Count != 0 && order[i] <= spans[^1].End)
            {
                spans[^1] = (spans[^1].Start, Math.Max(spans[^1].End, end));
            }
            else
            {
                spans.Add((order[i], end));
            }
        }

        _nextLeader = 0;
        foreach (var (label, target, from) in _farJumps)
        {
            _code.Bind(label);
            EmitJump(target, from);
        }

        foreach (var (label, rip, exit, value) in _sideExits)
        {
            _code.Bind(label);
            if (value != Zr)
            {
                _code.LoadStore(false, 3, value, StateRegister, GuestState.DivisorOffset);
            }

            EmitExit(rip, exit);
        }

        foreach (var miss in _returnMisses)
        {
            _code.Bind(miss);
        }

        if (_returnMisses.Count != 0)
        {
            _code.LoadStore(true, 3, T0, StateRegister, GuestState.ReturnMissStubOffset);
            _code.Br(T0);
        }

        foreach (var (target, stub) in _linkStubs)
        {
            _code.Bind(stub);
            _code.MovImmediate(T1, target);
            EmitDispatch();
        }

        // "bl" from a stale entry leaves its own address plus 4 in the link register.
        var stale = _code.Count;
        _code.AddSubImmediate(true, true, T1, LinkRegister, 4);
        _code.MovImmediate(T0, (uint)GuestExit.Stale);
        _code.LoadStore(true, 3, T2, StateRegister, GuestState.ExitStubOffset);
        _code.Br(T2);

        _code.PlaceConstants();
        return _code.IsOutOfReach ? null : new TranslatedRegion(
            _code.ToArray(),
            [.. _entries.Select(e => (e, _labels[e].Position))],
            [.. _links.Select(link => new RegionLink(link.Word, link.Target, _linkStubs[link.Target].Position))],
            SiteMap.Encode(_sites),
            [.. spans],
            stale,
            notesSeen);
    }

    /// <summary>Whether the translator implements <paramref name="instruction"/>; for coverage reports.</summary>
    internal static bool Supports(in Instruction instruction)
    {
        if (!IsTerminator(instruction))
        {
            return new RegionTranslator(static (_, _) => 0, MemoryOrdering.Hardware, default, true, default, new()).Accepts(instruction);
        }

        return instruction.Mnemonic == Mnemonic.Syscall || instruction.FlowControl switch
        {
            FlowControl.ConditionalBranch => instruction.IsJccShortOrNear || CountsInRcx(instruction),
            FlowControl.UnconditionalBranch or FlowControl.Interrupt => true,
            FlowControl.Return => IsNearReturn(instruction),
            FlowControl.Call => instruction.Op0Kind == OpKind.NearBranch64,
            FlowControl.IndirectCall => instruction.Code == Code.Call_rm64,
            FlowControl.IndirectBranch => instruction.Code == Code.Jmp_rm64,
            _ => IsUndefined(instruction) || IsSystem(instruction.Mnemonic) || ManagedCode.Supports(instruction),
        };
    }

    /// <summary>The instructions that exist to be invalid. Clang ends functions with ud2 and marks failed checks with ud1.</summary>
    private static bool IsUndefined(in Instruction instruction) => instruction.Mnemonic is Mnemonic.Ud0 or Mnemonic.Ud1 or Mnemonic.Ud2;

    /// <summary>Not "ret" with an operand-size prefix, which pops 16 bits.</summary>
    private static bool IsNearReturn(in Instruction instruction) => instruction.Code is Code.Retnq or Code.Retnq_imm16;

    /// <summary>loop, loope, loopne, jecxz and jrcxz.</summary>
    private static bool CountsInRcx(in Instruction instruction) => instruction.Code is Code.Loop_rel8_64_RCX or
        Code.Loope_rel8_64_RCX or Code.Loopne_rel8_64_RCX or Code.Jrcxz_rel8_64 || CountsInEcx(instruction);

    private static bool CountsInEcx(in Instruction instruction) => instruction.Code is Code.Loop_rel8_64_ECX or
        Code.Loope_rel8_64_ECX or Code.Loopne_rel8_64_ECX or Code.Jecxz_rel8_64;

    /// <summary>See <see cref="GuestExit.System"/>.</summary>
    internal static bool IsSystem(Mnemonic mnemonic) => mnemonic is Mnemonic.Cpuid or Mnemonic.Xgetbv or
        Mnemonic.Rdtsc or Mnemonic.Rdtscp or Mnemonic.Rdrand or Mnemonic.Rdseed or Mnemonic.Rdpid or Mnemonic.Rdpru;

    private static bool AlwaysExits(in Instruction instruction) => instruction.IsInvalid ||
        instruction.FlowControl is FlowControl.Interrupt or FlowControl.Exception ||
        instruction.Mnemonic == Mnemonic.Syscall || IsSystem(instruction.Mnemonic) || ManagedCode.Supports(instruction);

    private static bool IsTerminator(in Instruction instruction) =>
        instruction.IsInvalid || instruction.FlowControl is not FlowControl.Next || instruction.Mnemonic is Mnemonic.Syscall ||
        IsSystem(instruction.Mnemonic) || ManagedCode.Supports(instruction);

    private void Discover(ulong entry)
    {
        var pending = _undecoded;
        pending.Push(entry);
        while (pending.TryPop(out var start))
        {
            if (_instructions.ContainsKey(start))
            {
                // Inside a block that has been followed to its end: this only splits it.
                _leaders.Add(start);
                continue;
            }

            if (stops.Contains(start) || !TryDecode(start))
            {
                continue;
            }

            _leaders.Add(start);
            for (var at = start; ;)
            {
                var instruction = _instructions[at];
                if (IsTerminator(instruction))
                {
                    if (instruction.FlowControl is FlowControl.ConditionalBranch or FlowControl.UnconditionalBranch &&
                        IsInside(entry, instruction.NearBranchTarget))
                    {
                        pending.Push(instruction.NearBranchTarget);
                        _jumpTargets.Add(instruction.NearBranchTarget);
                    }

                    // The host comes back behind these.
                    var resumes = instruction.FlowControl is FlowControl.Call or FlowControl.IndirectCall ||
                        instruction.Mnemonic == Mnemonic.Syscall || IsSystem(instruction.Mnemonic);
                    if ((resumes || instruction.FlowControl is FlowControl.ConditionalBranch) &&
                        IsInside(entry, instruction.NextIP))
                    {
                        pending.Push(instruction.NextIP);
                        if (resumes)
                        {
                            _entries.Add(instruction.NextIP);
                        }
                    }

                    if (ManagedCode.Supports(instruction) && _decoder.ManagedRunAt(at)[^1].NextIP is var behind && IsInside(entry, behind))
                    {
                        // The runner does all of them at once.
                        pending.Push(behind);
                        _entries.Add(behind);
                    }

                    break;
                }

                // Running into code another block or region already covers, a stop or unreadable memory ends this
                // block with a jump there. Unless it is one of this region's own blocks, that leaves the region.
                at = instruction.NextIP;
                var returns = instruction.Mnemonic is Mnemonic.Div or Mnemonic.Idiv or Mnemonic.Pause && IsInside(entry, at);
                if (returns)
                {
                    // The runner finishes a wide division and comes back behind it, as it does behind a long wait.
                    _entries.Add(at);
                }

                if (returns || _instructions.ContainsKey(at))
                {
                    pending.Push(at);
                    break;
                }

                if (_instructions.Count >= _limit || stops.Contains(at) || _functions.Contains(at) || IsJoint(at) || !TryDecode(at))
                {
                    break;
                }
            }
        }
    }

    private bool TryDecode(ulong address)
    {
        if (!_region.TryRead(address, out var instruction))
        {
            return false;
        }

        _instructions[address] = instruction;
        return true;
    }

    private bool IsInside(ulong entry, ulong target) => _instructions.Count < _limit &&
        Math.Abs((long)(target - entry)) < MaxDistance && (target == entry || !_functions.Contains(target) && !IsJoint(target));

    /// <summary>Whether another region can be entered there. It may be gone by the time this one is used.</summary>
    private bool IsJoint(ulong address) => joints is not null && joints.Contains(address);

    // Flag liveness. Leaving the region counts as reading every flag, with one exception: a loop that is
    // left because of ExitRequested reports flags that the resumed code overwrites before reading as they
    // happen to be. Keeping those right would cost every iteration of every loop.

    private void SolveFlagLiveness()
    {
        _blocks.Clear();
        foreach (var leader in _leaders)
        {
            var block = BlockAt(leader);
            var read = Walk(block, 0, false);
            _blocks.Add(new Block(leader, read, Walk(block, Tracked, false) & ~read, Successors(block[^1])));
            _liveIn[leader] = read;
        }

        // From the last block to the first, most of what follows a block is known; only loops take more rounds.
        for (var changed = true; changed;)
        {
            changed = false;
            for (var i = _blocks.Count - 1; i >= 0; i--)
            {
                var block = _blocks[i];
                var live = block.Read | (LiveAfter(block.Next) & block.Passed);
                if (live != _liveIn[block.Leader])
                {
                    _liveIn[block.Leader] = live;
                    changed = true;
                }
            }
        }
    }

    /// <param name="Leader">Its address.</param>
    /// <param name="Read">The flags it reads from before.</param>
    /// <param name="Passed">Those it neither reads nor sets.</param>
    /// <param name="Next">What follows.</param>
    private readonly record struct Block(ulong Leader, RflagsBits Read, RflagsBits Passed, Successor Next);

    /// <summary>The blocks that can follow one, 0 for none, and whether the region can also be left there.</summary>
    private readonly record struct Successor(ulong Taken, ulong Behind, bool Leaves);

    private RflagsBits LiveAfter(in Successor next) => (next.Leaves ? Tracked : 0) |
        (next.Taken != 0 ? _liveIn[next.Taken] : 0) | (next.Behind != 0 ? _liveIn[next.Behind] : 0);

    private Successor Successors(in Instruction last)
    {
        if (last.IsInvalid)
        {
            return new Successor(0, 0, true);
        }

        var jumps = last.FlowControl is FlowControl.ConditionalBranch or FlowControl.UnconditionalBranch;
        var goesOn = !IsTerminator(last) || last.FlowControl == FlowControl.ConditionalBranch;
        var taken = jumps && _leaders.Contains(last.NearBranchTarget) ? last.NearBranchTarget : 0;
        var behind = goesOn && _leaders.Contains(last.NextIP) ? last.NextIP : 0;
        return new Successor(taken, behind, (!jumps && !goesOn) || (jumps && taken == 0) || (goesOn && behind == 0));
    }

    private Label NewLabel()
    {
        if (_labelsUsed == _labelPool.Count)
        {
            _labelPool.Add(new Label());
        }

        var label = _labelPool[_labelsUsed++];
        label.Clear();
        return label;
    }

    /// <summary>The instructions of a block, until the next call.</summary>
    private List<Instruction> BlockAt(ulong leader)
    {
        var block = _block;
        block.Clear();
        for (var at = leader; _instructions.TryGetValue(at, out var instruction); at = instruction.NextIP)
        {
            if (at != leader && _leaders.Contains(at))
            {
                break;
            }

            block.Add(instruction);
            if (IsTerminator(instruction))
            {
                break;
            }
        }

        return block;
    }

    /// <summary>
    /// Walks a block backwards from the flags live at its end and returns those live at its start.
    /// With <paramref name="keep"/>, <see cref="_after"/> receives the flags live after each instruction.
    /// </summary>
    private RflagsBits Walk(List<Instruction> block, RflagsBits live, bool keep)
    {
        for (var i = block.Count - 1; i >= 0; i--)
        {
            if (keep)
            {
                _after[i] = live;
            }

            var instruction = block[i];
            if (instruction.Mnemonic is Mnemonic.Div or Mnemonic.Idiv or Mnemonic.Ldmxcsr or Mnemonic.Vldmxcsr or
                    Mnemonic.Popfq or Mnemonic.Pause || AlwaysExits(instruction) || !Supported(instruction))
            {
                // These can leave the region at their own address or, for a pause, behind it. Every flag must be right there.
                live = Tracked;
                continue;
            }

            if (!KeepsFlagsSometimes(instruction))
            {
                live &= ~instruction.RflagsModified;
            }

            live |= instruction.RflagsRead & Tracked;
        }

        return live;
    }

    private readonly Dictionary<ulong, bool> _supported = [];
    private RegionTranslator? _probe;

    /// <summary>Asks a second emitter, whose output is thrown away, so that "supported" has one definition.</summary>
    private bool Supported(in Instruction instruction)
    {
        if (!_supported.TryGetValue(instruction.IP, out var supported))
        {
            supported = IsTerminator(instruction) ? Supports(instruction) : (_probe ??= new RegionTranslator(reader, ordering, stops, alternateFloat, moved, notes)).Accepts(instruction);
            _supported[instruction.IP] = supported;
        }

        return supported;
    }

    private bool Accepts(in Instruction instruction)
    {
        _code.Clear();
        _labelsUsed = 0;
        _sideExits.Clear();
        return TryEmit(instruction, Tracked);
    }

    /// <summary>
    /// A shift or rotate by cl leaves every flag alone when the count is zero, and so does a repeated scas or cmps.
    /// </summary>
    private static bool KeepsFlagsSometimes(in Instruction instruction) =>
        instruction.IsStringInstruction && (instruction.HasRepPrefix || instruction.HasRepnePrefix) ||
        instruction.OpCount > 0 && instruction.GetOpKind(instruction.OpCount - 1) == OpKind.Register &&
        instruction.GetOpRegister(instruction.OpCount - 1) == Register.CL &&
        instruction.Mnemonic is Mnemonic.Shl or Mnemonic.Sal or Mnemonic.Shr or Mnemonic.Sar or Mnemonic.Rol or
            Mnemonic.Ror or Mnemonic.Rcl or Mnemonic.Rcr or Mnemonic.Shld or Mnemonic.Shrd;

    // Blocks and exits

    /// <summary>Emits a block and returns the guest address behind its last instruction.</summary>
    private ulong EmitBlock(ulong leader)
    {
        _code.Bind(_labels[leader]);
        _upperIsZero = 0;
        var block = BlockAt(leader);
        if (_after.Length < block.Count)
        {
            _after = new RflagsBits[Math.Max(block.Count, 2 * _after.Length)];
        }

        Walk(block, LiveAfter(Successors(block[^1])), true);
        for (var i = 0; i < block.Count; i++)
        {
            var instruction = block[i];
            _looks = HasToLook(instruction);
            _splits = notes.Has(instruction.IP, SiteNeed.Barriers) || instruction.IsIPRelativeMemoryOperand &&
                Crosses(instruction.IPRelativeMemoryAddress, instruction.MemorySize.GetSize());
            _sites.Add(new GuestSite(_code.Count, instruction.IP));
            if (i == 0 && (_entries.Contains(leader) || _jumpTargets.Contains(leader)))
            {
                _code.Nop();
            }

            if (IsTerminator(instruction))
            {
                EmitTerminator(instruction);
                return instruction.NextIP;
            }

            var start = _code.Count;
            var exits = _sideExits.Count;
            if (!TryEmit(instruction, _after[i]))
            {
                if (_code.Count != start || _sideExits.Count != exits)
                {
                    throw new InvalidOperationException($"{instruction} was refused after code was emitted for it.");
                }

                EmitExit(instruction.IP, GuestExit.Unsupported);
                return instruction.NextIP;
            }
        }

        EmitJump(block[^1].NextIP, block[^1].IP);
        return block[^1].NextIP;
    }

    private void EmitTerminator(in Instruction instruction)
    {
        if (instruction.IsInvalid)
        {
            EmitExit(instruction.IP, GuestExit.InvalidOpcode);
            return;
        }

        var from = instruction.IP;
        switch (instruction.FlowControl)
        {
            case FlowControl.UnconditionalBranch:
                EmitJump(instruction.NearBranchTarget, instruction.IP);
                return;
            case FlowControl.ConditionalBranch when instruction.IsJccShortOrNear || CountsInRcx(instruction):
                EmitConditionalBranch(instruction);
                return;
            case FlowControl.Return when IsNearReturn(instruction):
                Load(3, T1, GuestRsp, 0);
                _code.AddSubImmediate(true, false, GuestRsp, GuestRsp, 8);
                if (instruction.OpCount == 1)
                {
                    AddConstant(GuestRsp, GuestRsp, instruction.Immediate16);
                }

                EmitReturn();
                return;
            case FlowControl.Call when instruction.Op0Kind == OpKind.NearBranch64:
            {
                var target = instruction.NearBranchTarget;
                EmitCall(instruction, () =>
                {
                    if (target <= from)
                    {
                        EmitRequestCheck(target);
                    }

                    EmitLink(target, true);
                });
                return;
            }

            case FlowControl.IndirectCall when instruction.Code is Code.Call_rm64:
                _code.Mov(true, T5, ReadOperand(instruction, 0, T5));
                EmitCall(instruction, () =>
                {
                    _code.Mov(true, T1, T5);
                    _code.LoadStore(true, 3, T0, StateRegister, GuestState.DispatchStubOffset);
                    _code.Blr(T0);
                });
                return;
            case FlowControl.IndirectBranch when instruction.Code is Code.Jmp_rm64:
                _code.Mov(true, T1, ReadOperand(instruction, 0, T1));
                EmitDispatch();
                return;
            case FlowControl.Interrupt when instruction.Mnemonic == Mnemonic.Int3:
                EmitExit(instruction.IP, GuestExit.Breakpoint);
                return;
            case FlowControl.Exception when IsUndefined(instruction):
                EmitExit(instruction.IP, GuestExit.InvalidOpcode);
                return;
            default:
                EmitExit(instruction.IP, instruction.Mnemonic == Mnemonic.Syscall ? GuestExit.Syscall :
                    IsSystem(instruction.Mnemonic) ? GuestExit.System :
                    ManagedCode.Supports(instruction) ? GuestExit.Managed : GuestExit.Unsupported);
                return;
        }
    }

    private void EmitConditionalBranch(in Instruction instruction)
    {
        var target = instruction.NearBranchTarget;
        var taken = NewLabel();
        if (CountsInRcx(instruction))
        {
            var is64 = !CountsInEcx(instruction);
            if (instruction.Mnemonic is Mnemonic.Jrcxz or Mnemonic.Jecxz)
            {
                _code.Cbz(is64, GuestRcx, taken);
            }
            else
            {
                var ends = NewLabel();
                _code.AddSubImmediate(is64, true, GuestRcx, GuestRcx, 1);
                if (instruction.Mnemonic != Mnemonic.Loop)
                {
                    _code.B(instruction.Mnemonic == Mnemonic.Loope ? Cond.Ne : Cond.Eq, ends);
                }

                _code.Cbnz(is64, GuestRcx, taken);
                _code.Bind(ends);
            }
        }
        else if (instruction.ConditionCode is ConditionCode.p or ConditionCode.np)
        {
            // cbz reaches as far as b.cond; tbz would not span a large region.
            EmitOddParity(T0);
            _code.Ubfx(false, T0, T0, 0, 1);
            if (instruction.ConditionCode == ConditionCode.p)
            {
                _code.Cbz(false, T0, taken);
            }
            else
            {
                _code.Cbnz(false, T0, taken);
            }
        }
        else if (target > instruction.IP && _labels.TryGetValue(target, out var direct))
        {
            _code.B(HostCondition(instruction.ConditionCode), direct);
            EmitJump(instruction.NextIP, instruction.IP);
            return;
        }
        else
        {
            _code.B(HostCondition(instruction.ConditionCode), taken);
        }

        // The taken path sits behind the region, so the common fall-through needs no branch.
        _farJumps.Add((taken, target, instruction.IP));
        EmitJump(instruction.NextIP, instruction.IP);
    }

    /// <summary>Goes to a known guest address: directly inside the region, through a link outside it.</summary>
    private void EmitJump(ulong target, ulong from)
    {
        var inside = _labels.TryGetValue(target, out var label);
        if (inside && target == _nextLeader && target > from)
        {
            return;
        }

        if (target <= from)
        {
            EmitRequestCheck(target);
        }

        if (inside)
        {
            _code.B(label!);
        }
        else
        {
            EmitLink(target, false);
        }
    }

    /// <summary>
    /// Lets another thread bring this one out. Every loop goes backwards somewhere: through a jump or a call,
    /// which check here, or through the dispatcher, which checks as well. A return needs no check, because
    /// it goes to just behind its call.
    /// </summary>
    private void EmitRequestCheck(ulong target)
    {
        _code.LoadStore(true, 2, T0, StateRegister, GuestState.ExitRequestedOffset);
        _code.Cbnz(false, T0, SideExit(target, GuestExit.Requested));
    }

    /// <summary>One branch to a guest address. A function that calls itself needs no link.</summary>
    private void EmitLink(ulong target, bool call)
    {
        if (!_labels.TryGetValue(target, out var stub))
        {
            if (!_linkStubs.TryGetValue(target, out stub))
            {
                _linkStubs[target] = stub = NewLabel();
            }

            _links.Add((_code.Count, target));
        }

        if (call)
        {
            _code.Bl(stub);
        }
        else
        {
            _code.B(stub);
        }
    }

    /// <summary>
    /// Pushes the return address on the guest's stack and the return stack, and branches with link.
    /// </summary>
    private void EmitCall(in Instruction instruction, Action branch)
    {
        var back = NewLabel();
        PushConstant(instruction.NextIP);
        _code.Adr(T3, back);
        _code.AddSubImmediate(true, true, T0, ReturnStackRegister, ReturnStack.EntryBytes);
        _code.Bfi(true, ReturnStackRegister, T0, 0, ReturnStack.Log2Bytes);
        _code.StorePair(T2, T3, ReturnStackRegister, 0);
        branch();
        _code.Bind(back);
        EmitJump(instruction.NextIP, instruction.IP);
    }

    /// <summary>Continues at the guest address in x17, which should be the newest one on the return stack.</summary>
    private void EmitReturn()
    {
        var miss = NewLabel();
        _returnMisses.Add(miss);
        _code.LoadPair(T2, LinkRegister, ReturnStackRegister, 0);
        _code.Sub(true, T2, T2, T1);
        _code.Cbnz(true, T2, miss);
        _code.AddSubImmediate(true, false, T0, ReturnStackRegister, ReturnStack.EntryBytes);
        _code.Bfi(true, ReturnStackRegister, T0, 0, ReturnStack.Log2Bytes);
        _code.Ret();
    }

    /// <summary>An exit emitted behind the region. <paramref name="value"/> is a register to hand over as the divisor.</summary>
    private Label SideExit(ulong rip, GuestExit exit, int value = Zr)
    {
        var label = NewLabel();
        _sideExits.Add((label, rip, exit, value));
        return label;
    }

    /// <summary>Continues at the guest address in x17.</summary>
    private void EmitDispatch()
    {
        _code.LoadStore(true, 3, T0, StateRegister, GuestState.DispatchStubOffset);
        _code.Br(T0);
    }

    private void EmitExit(ulong rip, GuestExit exit)
    {
        _code.MovImmediate(T1, rip);
        _code.MovImmediate(T0, (uint)exit);
        _code.LoadStore(true, 3, T2, StateRegister, GuestState.ExitStubOffset);
        _code.Br(T2);
    }
}

/// <summary>Finished ARM64 code, not yet in executable memory.</summary>
/// <param name="Code">The instructions.</param>
/// <param name="Entries">Where it is likely to be entered: guest address and word offset. It can be at every joint.</param>
/// <param name="Links">Its branches to other regions.</param>
/// <param name="Sites">The guest instruction of each word, for <see cref="SiteMap"/>.</param>
/// <param name="Spans">The guest code it stands for, in ascending order.</param>
/// <param name="StaleWord">Where a joint goes once that code has changed.</param>
/// <param name="NotesSeen">How many of the <see cref="SiteNotes"/> were there before it was made.</param>
internal sealed record TranslatedRegion(
    uint[] Code,
    (ulong Guest, int Word)[] Entries,
    RegionLink[] Links,
    byte[] Sites,
    (ulong Start, ulong End)[] Spans,
    int StaleWord,
    int NotesSeen);

/// <summary>
/// A branch instruction at a word offset that may go straight to the translation of a guest address. Until then, it
/// goes to a stub at another word offset.
/// </summary>
internal readonly record struct RegionLink(int Word, ulong Target, int StubWord);
