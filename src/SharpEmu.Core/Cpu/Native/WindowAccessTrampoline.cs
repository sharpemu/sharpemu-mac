// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;

namespace SharpEmu.Core.Cpu.Native;

/// <summary>
/// The code that performs one guest instruction whose memory operand may lie in the window the host blocks
/// (<see cref="GuestAddressWindow"/>): the same instruction at the address's twin, or at the address itself when it
/// is anywhere else.
/// </summary>
/// <remarks>
/// <para>
/// A site can see both kinds of address in turn, so the address is looked up on every pass: a byte table indexed by
/// the address's 2 GiB granule holds 1 for the window's granules and 0 for all others, and that bit, moved to
/// <see cref="GuestAddressWindow.TwinBit"/>, is what the access adds. The lookup neither branches nor touches the
/// flags (LEA, RORX, MOVZX, MOV), so nothing has to be saved but the two registers it uses, and those only when the
/// guest still needs them. Measured under Rosetta it costs what the jump to the trampoline costs; saving the flags
/// instead would be 5 to 8 times slower.
/// </para>
/// <para>
/// The access is one instruction, unchanged but for its address, so an atomic one stays atomic, and a page fault in
/// it (page watches, lazily committed memory) resumes like any other. Registers that must survive are saved below
/// the red zone with RSP moved past them: a signal may arrive in between.
/// </para>
/// </remarks>
internal static class WindowAccessTrampoline
{
    private const int RedZone = 128;

    /// <summary>What is left of a rotation that moves bit 0 to the twin bit.</summary>
    private const byte TwinRotate = 64 - GuestAddressWindow.TwinBit;

    /// <summary>
    /// A pointer register of a string instruction and the register that holds the complement of what was added to it,
    /// so a string that runs over an edge of the window can be put back and started again where it stopped.
    /// </summary>
    internal readonly record struct TranslatedPointer(Register Pointer, Register Complement);

    internal sealed class Body
    {
        public List<Instruction> Code { get; } = [];

        /// <summary>For string instructions: the index in <see cref="Code"/> of the first lookup.</summary>
        public int RestartIndex { get; set; } = -1;

        /// <summary>The index in <see cref="Code"/> of the guest's instruction itself; of the last part where it takes several.</summary>
        public int AccessIndex { get; set; } = -1;

        public List<TranslatedPointer> Pointers { get; } = [];

        /// <summary>At the guest's instruction: how far RSP is below the guest's, and whose guest values stand at it, in order.</summary>
        public int Frame { get; set; }
        public List<Register> Slots { get; } = [];

        /// <summary>The registers (bit n = GPR n) whose guest values are gone at the guest's instruction.</summary>
        public ushort Lost { get; set; }

        /// <summary>The same of vector registers: a gather computes its addresses in them.</summary>
        public bool LosesVectors { get; set; }
    }

    private static nint _table;
    private static readonly object TableGate = new();

    /// <summary>The granule table, one byte per 2 GiB of the 47-bit address space.</summary>
    internal static unsafe ulong Table
    {
        get
        {
            if (Volatile.Read(ref _table) is var published && published != 0)
            {
                return (ulong)published;
            }

            lock (TableGate)
            {
                if (_table == 0)
                {
                    var table = (byte*)HostMemory.Alloc(null, 0x10000, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE);
                    if (table == null)
                    {
                        throw new OutOfMemoryException("No memory for the blocked-window granule table.");
                    }

                    new Span<byte>(table, 0x10000).Clear();
                    for (var granule = GuestAddressWindow.Start >> GuestAddressWindow.GranuleShift;
                         granule < GuestAddressWindow.End >> GuestAddressWindow.GranuleShift;
                         granule++)
                    {
                        table[granule] = 1;
                    }

                    Volatile.Write(ref _table, (nint)table);
                }

                return (ulong)_table;
            }
        }
    }

    /// <summary>
    /// Builds the trampoline of <paramref name="instruction"/>, ending in the jump to the instruction behind it.
    /// <paramref name="deadRegisters"/> (bit n = GPR n) are overwritten by the code behind the instruction before that
    /// code reads them, so their values are not kept unless <paramref name="keepAll"/> says that somebody may look at them
    /// all the same: the guest's own handler of a fault at the instruction. Refuses, with the reason, a form it does not model.
    /// </summary>
    internal static bool TryBuild(in Instruction instruction, ulong table, ushort deadRegisters, out Body body, out string refusal, bool keepAll = false)
    {
        body = new Body();
        refusal = string.Empty;
        if (instruction.SegmentPrefix is Register.FS or Register.GS)
        {
            refusal = "segment-relative address";
            return false;
        }

        var builder = new Builder(instruction, table, deadRegisters, body, keepAll);
        var pointers = StringPointers(in instruction, out var narrow);
        if (narrow || instruction.MemoryBase.IsGPR32() || instruction.MemoryIndex.IsGPR32())
        {
            refusal = "32-bit address size";
            return false;
        }

        if (pointers != 0)
        {
            builder.String(pointers);
            return true;
        }

        if (CountMemoryOperands(in instruction) != 1)
        {
            refusal = "no single memory operand";
            return false;
        }

        if (instruction.MemoryIndex.IsVectorRegister())
        {
            if (GatherForm.Of(instruction.Code) is not { } form)
            {
                refusal = "vector-indexed addresses";
                return false;
            }

            builder.Gather(form);
            return true;
        }

        if (instruction.IsIPRelativeMemoryOperand)
        {
            refusal = "instruction-relative address";
            return false;
        }

        switch (instruction.Code)
        {
            case Code.Push_rm64:
                builder.Push();
                return true;
            case Code.Pop_rm64:
                builder.Pop();
                return true;
            case Code.Call_rm64:
                builder.Call();
                return true;
            case Code.Jmp_rm64:
                builder.Jump();
                return true;
        }

        // Everything else that moves RSP by itself, and the forms whose address is not what the operand says.
        if (instruction.IsStackInstruction || instruction.FlowControl != FlowControl.Next ||
            instruction.Mnemonic is Mnemonic.Xlatb or Mnemonic.Bndldx or Mnemonic.Bndstx or Mnemonic.Clzero or Mnemonic.Monitor or Mnemonic.Monitorx)
        {
            refusal = "unsupported form";
            return false;
        }

        for (var operand = 0; operand < instruction.OpCount; operand++)
        {
            if (instruction.GetOpKind(operand) == OpKind.Register &&
                instruction.GetOpRegister(operand) is Register.ESP or Register.SP or Register.SPL)
            {
                refusal = "partial stack pointer operand";
                return false;
            }
        }

        // BT and its kin with a register bit index reach past the operand by the index. The operand's address decides:
        // one that is a granule away from its operand faults again and is reported.
        builder.Access();
        return true;
    }

    /// <summary>
    /// An instruction that is no access of the window itself, to run elsewhere: what stands there afterwards is the jump
    /// of an access beside it. A call leaves the return address it always left. Refuses what depends on where it stands
    /// or what the host or the emulator may have to handle by its address.
    /// </summary>
    internal static bool TryBuildCopy(in Instruction instruction, out Body body)
    {
        body = new Body();
        if (instruction.IsInvalid || instruction.SegmentPrefix is Register.FS or Register.GS || instruction.IsPrivileged || instruction.Mnemonic == Mnemonic.Pause)
        {
            return false;
        }

        foreach (var feature in instruction.CpuidFeatures)
        {
            if (Array.IndexOf(CopiedFeatures, feature) < 0)
            {
                return false;
            }
        }

        switch (instruction.FlowControl)
        {
            case FlowControl.Next:
                // A pointer other than RSP may point into the window: such an access gets a trampoline that looks.
                if (AccessesMemory(in instruction) && !instruction.IsIPRelativeMemoryOperand && instruction.MemoryBase != Register.RSP)
                {
                    return false;
                }

                body.Code.Add(instruction);
                body.Code.Add(Instruction.CreateBranch(Code.Jmp_rel32_64, instruction.NextIP));
                return true;
            case FlowControl.ConditionalBranch when instruction.IsJccShortOrNear:
                body.Code.Add(instruction);
                body.Code.Add(Instruction.CreateBranch(Code.Jmp_rel32_64, instruction.NextIP));
                return true;
            case FlowControl.UnconditionalBranch when instruction.IsJmpShortOrNear:
            case FlowControl.Return when instruction.Code is Code.Retnq or Code.Retnq_imm16:
            case FlowControl.IndirectBranch when instruction.Code == Code.Jmp_rm64 && instruction.Op0Kind == OpKind.Register:
                body.Code.Add(instruction);
                return true;
            case FlowControl.Call when instruction.IsCallNear:
            case FlowControl.IndirectCall when instruction.Code == Code.Call_rm64 && instruction.Op0Kind == OpKind.Register && instruction.Op0Register != Register.RSP:
                // The return address stands behind the jump; an instruction's address in the list is only its name there.
                const ulong ReturnAddress = 1;
                body.Code.Add(Instruction.Create(Code.Push_rm64, new MemoryOperand(Register.RIP, (long)ReturnAddress)));
                body.Code.Add(instruction.FlowControl == FlowControl.Call
                    ? Instruction.CreateBranch(Code.Jmp_rel32_64, instruction.NearBranchTarget)
                    : Instruction.Create(Code.Jmp_rm64, instruction.Op0Register));
                var data = Instruction.CreateDeclareQword(instruction.NextIP);
                data.IP = ReturnAddress;
                body.Code.Add(data);
                return true;
            default:
                return false;
        }
    }

    // What Rosetta runs natively and nothing here rewrites by its address: no TSC, CPUID, SSE4a, ADX or system instructions.
    private static readonly CpuidFeature[] CopiedFeatures =
    [
        CpuidFeature.INTEL8086, CpuidFeature.INTEL186, CpuidFeature.INTEL286, CpuidFeature.INTEL386, CpuidFeature.INTEL486, CpuidFeature.X64,
        CpuidFeature.CMOV, CpuidFeature.MULTIBYTENOP, CpuidFeature.SSE, CpuidFeature.SSE2, CpuidFeature.SSE3, CpuidFeature.SSSE3, CpuidFeature.SSE4_1,
        CpuidFeature.SSE4_2, CpuidFeature.POPCNT, CpuidFeature.LZCNT, CpuidFeature.BMI1, CpuidFeature.BMI2, CpuidFeature.AVX, CpuidFeature.AVX2,
        CpuidFeature.FMA, CpuidFeature.F16C,
    ];

    /// <summary>Whether it reads or writes memory through an operand: LEA, NOP and the prefetches only name an address.</summary>
    internal static bool AccessesMemory(in Instruction instruction)
    {
        foreach (var used in new InstructionInfoFactory().GetInfo(instruction).GetUsedMemory())
        {
            // PUSH, POP and their kin use the stack without an operand that says so.
            var isOperand = instruction.MemoryBase != Register.None || instruction.MemoryIndex != Register.None || used.Base != Register.RSP;
            if (isOperand && used.Access != OpAccess.NoMemAccess)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// The registers whose values the code at <paramref name="ip"/> overwrites before it reads them, as far as straight
    /// line code shows it. A branch, a call or an undecodable byte ends the scan; what is not known dead is live.
    /// </summary>
    internal static ushort FindDeadRegisters(ReadOnlySpan<byte> code, ulong ip)
    {
        var decoder = Decoder.Create(64, new ByteArrayCodeReader(code.ToArray()), ip);
        var factory = new InstructionInfoFactory();
        ushort read = 0, dead = 0;
        while (decoder.IP - ip < (ulong)code.Length)
        {
            decoder.Decode(out var instruction);
            if (instruction.IsInvalid)
            {
                break;
            }

            Classify(factory, in instruction, out var reads, out var writes);
            read |= (ushort)(reads & ~dead);
            dead |= (ushort)(writes & ~read);
            if (instruction.FlowControl != FlowControl.Next)
            {
                break;
            }
        }

        return dead;
    }

    /// <summary>GPRs the instruction reads or changes in part, and GPRs it overwrites whole without reading them.</summary>
    private static void Classify(InstructionInfoFactory factory, in Instruction instruction, out ushort reads, out ushort writes)
    {
        reads = 0;
        writes = 0;
        // The destination of a zero input is left as it was.
        var keepsDestination = instruction.Mnemonic is Mnemonic.Bsf or Mnemonic.Bsr;
        foreach (var used in factory.GetInfo(instruction).GetUsedRegisters())
        {
            if (!used.Register.IsGPR())
            {
                continue;
            }

            var bit = Bit(used.Register);
            if (used.Access == OpAccess.Write && !keepsDestination && (used.Register.IsGPR64() || used.Register.IsGPR32()))
            {
                writes |= bit;
            }
            else if (used.Access is not (OpAccess.None or OpAccess.NoMemAccess))
            {
                reads |= bit;
            }
        }

        writes &= (ushort)~reads;
    }

    private static ushort Bit(Register register) => (ushort)(1 << (register.GetFullRegister() - Register.RAX));

    private const int SourcePointer = 1, DestinationPointer = 2;

    private static int StringPointers(in Instruction instruction, out bool narrow)
    {
        var pointers = 0;
        narrow = false;
        for (var operand = 0; operand < instruction.OpCount; operand++)
        {
            switch (instruction.GetOpKind(operand))
            {
                case OpKind.MemorySegRSI:
                    pointers |= SourcePointer;
                    break;
                case OpKind.MemorySegRDI or OpKind.MemoryESRDI:
                    pointers |= DestinationPointer;
                    break;
                case OpKind.MemorySegESI or OpKind.MemorySegSI or OpKind.MemorySegEDI or OpKind.MemorySegDI or
                    OpKind.MemoryESEDI or OpKind.MemoryESDI:
                    narrow = true;
                    break;
            }
        }

        return pointers;
    }

    private static int CountMemoryOperands(in Instruction instruction)
    {
        var count = 0;
        for (var operand = 0; operand < instruction.OpCount; operand++)
        {
            if (instruction.GetOpKind(operand) == OpKind.Memory)
            {
                count++;
            }
        }

        return count;
    }

    private static int DisplacementSize(long displacement) =>
        displacement == 0 ? 0 : displacement is >= sbyte.MinValue and <= sbyte.MaxValue ? 1 : 8;

    // Registers that need no REX prefix first. An access of AH, BH, CH or DH cannot have one: it gets no others.
    private static readonly Register[] ScratchOrder =
    [
        Register.RCX, Register.RDX, Register.RAX, Register.RSI, Register.RDI, Register.RBX, Register.RBP, Register.R8,
        Register.R9, Register.R10, Register.R11, Register.R12, Register.R13, Register.R14, Register.R15,
    ];

    /// <summary>
    /// A gather: how many elements it loads, whether their indices are quadwords, and the gather that takes a vector of
    /// up to four whole addresses for them and writes elements of the same kind.
    /// </summary>
    private readonly record struct GatherForm(int Elements, bool QuadIndex, Code Wide, Code Narrow)
    {
        public static GatherForm? Of(Code code) => code switch
        {
            Code.VEX_Vgatherdps_xmm_vm32x_xmm => new(4, false, Code.VEX_Vgatherqps_xmm_vm64y_xmm, Code.INVALID),
            Code.VEX_Vgatherdps_ymm_vm32y_ymm => new(8, false, Code.VEX_Vgatherqps_xmm_vm64y_xmm, Code.INVALID),
            Code.VEX_Vgatherqps_xmm_vm64x_xmm => new(2, true, Code.INVALID, Code.VEX_Vgatherqps_xmm_vm64x_xmm),
            Code.VEX_Vgatherqps_xmm_vm64y_xmm => new(4, true, Code.VEX_Vgatherqps_xmm_vm64y_xmm, Code.INVALID),
            Code.VEX_Vgatherdpd_xmm_vm32x_xmm => new(2, false, Code.INVALID, Code.VEX_Vgatherqpd_xmm_vm64x_xmm),
            Code.VEX_Vgatherdpd_ymm_vm32x_ymm => new(4, false, Code.VEX_Vgatherqpd_ymm_vm64y_ymm, Code.INVALID),
            Code.VEX_Vgatherqpd_xmm_vm64x_xmm => new(2, true, Code.INVALID, Code.VEX_Vgatherqpd_xmm_vm64x_xmm),
            Code.VEX_Vgatherqpd_ymm_vm64y_ymm => new(4, true, Code.VEX_Vgatherqpd_ymm_vm64y_ymm, Code.INVALID),
            Code.VEX_Vpgatherdd_xmm_vm32x_xmm => new(4, false, Code.VEX_Vpgatherqd_xmm_vm64y_xmm, Code.INVALID),
            Code.VEX_Vpgatherdd_ymm_vm32y_ymm => new(8, false, Code.VEX_Vpgatherqd_xmm_vm64y_xmm, Code.INVALID),
            Code.VEX_Vpgatherqd_xmm_vm64x_xmm => new(2, true, Code.INVALID, Code.VEX_Vpgatherqd_xmm_vm64x_xmm),
            Code.VEX_Vpgatherqd_xmm_vm64y_xmm => new(4, true, Code.VEX_Vpgatherqd_xmm_vm64y_xmm, Code.INVALID),
            Code.VEX_Vpgatherdq_xmm_vm32x_xmm => new(2, false, Code.INVALID, Code.VEX_Vpgatherqq_xmm_vm64x_xmm),
            Code.VEX_Vpgatherdq_ymm_vm32x_ymm => new(4, false, Code.VEX_Vpgatherqq_ymm_vm64y_ymm, Code.INVALID),
            Code.VEX_Vpgatherqq_xmm_vm64x_xmm => new(2, true, Code.INVALID, Code.VEX_Vpgatherqq_xmm_vm64x_xmm),
            Code.VEX_Vpgatherqq_ymm_vm64y_ymm => new(4, true, Code.VEX_Vpgatherqq_ymm_vm64y_ymm, Code.INVALID),
            _ => null,
        };
    }

    private sealed class Builder
    {
        private readonly Instruction _instruction;
        private readonly ulong _table;
        private readonly Body _body;
        private readonly ushort _reads;
        private readonly ushort _writes;
        private readonly ushort _free;
        private readonly bool _withoutRex;
        private readonly bool _keepAll;
        private readonly List<Register> _saved = [];

        // Stored like the saved ones but not loaded again: the guest's code does not need them.
        private readonly List<Register> _kept = [];
        private ushort _taken;
        private int _frame;

        public Builder(in Instruction instruction, ulong table, ushort deadRegisters, Body body, bool keepAll)
        {
            _instruction = instruction;
            _keepAll = keepAll;
            _table = table;
            _body = body;
            Classify(new InstructionInfoFactory(), in instruction, out _reads, out _writes);
            // A call or a jump goes elsewhere before the code behind it runs, and there every register may be read: the
            // arguments of a call look unused where the caller sets them anew for the next one.
            var dead = instruction.FlowControl == FlowControl.Next ? deadRegisters : (ushort)0;
            // A register the instruction itself overwrites is free until it does.
            _free = (ushort)((dead | _writes) & ~_reads & ~Bit(Register.RSP));
            for (var operand = 0; operand < instruction.OpCount; operand++)
            {
                _withoutRex |= instruction.GetOpKind(operand) == OpKind.Register &&
                    instruction.GetOpRegister(operand) is Register.AH or Register.BH or Register.CH or Register.DH;
            }
        }

        private void Emit(Instruction instruction) => _body.Code.Add(instruction);

        // Scratch registers, those the guest does not need any more first.
        private Register Take()
        {
            foreach (var free in new[] { true, false })
            {
                foreach (var candidate in ScratchOrder)
                {
                    var bit = Bit(candidate);
                    if ((_taken & bit) != 0 || (_reads & bit) != 0 || ((_free & bit) != 0) != free || (_withoutRex && candidate >= Register.R8))
                    {
                        continue;
                    }

                    _taken |= bit;
                    if (!free)
                    {
                        _saved.Add(candidate);
                    }
                    else if (_keepAll)
                    {
                        _kept.Add(candidate);
                    }
                    else
                    {
                        _body.Lost |= bit;
                    }

                    return candidate;
                }
            }

            throw new InvalidOperationException("An instruction cannot use every register.");
        }

        private static MemoryOperand Stack(long displacement) => new(Register.RSP, displacement, DisplacementSize(displacement));

        // Every scratch register is taken before this. valueSlots are extra quadwords above the saved registers.
        private void Enter(int valueSlots = 0)
        {
            _body.Slots.AddRange(_saved);
            _body.Slots.AddRange(_kept);
            var slots = _body.Slots.Count + valueSlots;
            _frame = slots == 0 ? 0 : RedZone + 8 * slots;
            _body.Frame = _frame;
            if (_frame == 0)
            {
                return;
            }

            Emit(Instruction.Create(Code.Lea_r64_m, Register.RSP, Stack(-_frame)));
            for (var index = 0; index < _body.Slots.Count; index++)
            {
                Emit(Instruction.Create(Code.Mov_rm64_r64, Stack(8 * index), _body.Slots[index]));
            }
        }

        private long ValueSlot => 8 * _body.Slots.Count;

        private void RestoreSaved()
        {
            for (var index = 0; index < _saved.Count; index++)
            {
                Emit(Instruction.Create(Code.Mov_r64_rm64, _saved[index], Stack(8 * index)));
            }
        }

        // RSP ends at offset from where the guest had it.
        private void Leave(long offset = 0)
        {
            RestoreSaved();
            if (_frame + offset != 0)
            {
                Emit(Instruction.Create(Code.Lea_r64_m, Register.RSP, Stack(_frame + offset)));
            }
        }

        private void Return() => Emit(Instruction.CreateBranch(Code.Jmp_rel32_64, _instruction.NextIP));

        // The guest's operand as this code sees it: RSP has moved down by the frame.
        private MemoryOperand GuestOperand(long extra = 0)
        {
            var displacement = unchecked((long)_instruction.MemoryDisplacement64) +
                (_instruction.MemoryBase == Register.RSP ? _frame + extra : 0);
            return new MemoryOperand(_instruction.MemoryBase, _instruction.MemoryIndex, _instruction.MemoryIndexScale, displacement,
                _instruction.MemoryBase == Register.None ? 8 : DisplacementSize(displacement));
        }

        // 64-bit absolute (the A0-A3 moves), which only those moves can encode.
        private bool IsAbsolute64 => _instruction.MemoryBase == Register.None && _instruction.MemoryIndex == Register.None;

        private void LoadAddress(Register target, long extra)
        {
            Emit(IsAbsolute64
                ? Instruction.Create(Code.Mov_r64_imm64, target, _instruction.MemoryDisplacement64)
                : Instruction.Create(Code.Lea_r64_m, target, GuestOperand(extra)));
        }

        // delta = what to add to the address in source. The table's address goes through scratch.
        private void LookUp(Register delta, Register source, Register scratch)
        {
            var delta32 = Register.EAX + (delta - Register.RAX);
            var delta16 = Register.AX + (delta - Register.RAX);
            Emit(Instruction.Create(Code.VEX_Rorx_r64_rm64_imm8, delta, source, GuestAddressWindow.GranuleShift));
            Emit(Instruction.Create(Code.Movzx_r32_rm16, delta32, delta16));
            Emit(Instruction.Create(Code.Mov_r64_imm64, scratch, _table));
            Emit(Instruction.Create(Code.Movzx_r32_rm8, delta32, new MemoryOperand(scratch, delta, 1)));
            Emit(Instruction.Create(Code.VEX_Rorx_r64_rm64_imm8, delta, delta, TwinRotate));
        }

        // Leaves the operand of the access that stands for the guest's.
        private MemoryOperand Translate(Register first, Register second, long extra = 0)
        {
            var hasIndex = _instruction.MemoryIndex != Register.None;
            var displacement = unchecked((long)_instruction.MemoryDisplacement64);
            if (!hasIndex && !IsAbsolute64 && displacement == 0 && _instruction.MemoryBase != Register.RSP)
            {
                LookUp(second, _instruction.MemoryBase, first);
                return new MemoryOperand(_instruction.MemoryBase, second, 1);
            }

            LoadAddress(second, extra);
            LookUp(second, second, first);
            if (!hasIndex && !IsAbsolute64)
            {
                var moved = GuestOperand(extra);
                return new MemoryOperand(moved.Base, second, 1, moved.Displacement, DisplacementSize(moved.Displacement));
            }

            LoadAddress(first, extra);
            return new MemoryOperand(first, second, 1);
        }

        private Instruction At(MemoryOperand operand)
        {
            var access = _instruction;
            access.IP = 0;
            access.SegmentPrefix = Register.None;
            access.Code = WithoutAbsoluteAddress(access.Code);
            access.MemoryBase = operand.Base;
            access.MemoryIndex = operand.Index;
            access.MemoryIndexScale = operand.Scale;
            access.MemoryDisplacement64 = unchecked((ulong)operand.Displacement);
            access.MemoryDisplSize = operand.DisplSize;
            return access;
        }

        private static Code WithoutAbsoluteAddress(Code code) => code switch
        {
            Code.Mov_AL_moffs8 => Code.Mov_r8_rm8,
            Code.Mov_AX_moffs16 => Code.Mov_r16_rm16,
            Code.Mov_EAX_moffs32 => Code.Mov_r32_rm32,
            Code.Mov_RAX_moffs64 => Code.Mov_r64_rm64,
            Code.Mov_moffs8_AL => Code.Mov_rm8_r8,
            Code.Mov_moffs16_AX => Code.Mov_rm16_r16,
            Code.Mov_moffs32_EAX => Code.Mov_rm32_r32,
            Code.Mov_moffs64_RAX => Code.Mov_rm64_r64,
            _ => code,
        };

        private bool IsStackOperand(int operand) =>
            _instruction.GetOpKind(operand) == OpKind.Register && _instruction.GetOpRegister(operand) == Register.RSP;

        public void Access()
        {
            var first = Take();
            var second = Take();
            var namesStack = false;
            for (var operand = 0; operand < _instruction.OpCount; operand++)
            {
                namesStack |= IsStackOperand(operand);
            }

            if (!namesStack)
            {
                Enter();
                var plain = At(Translate(first, second));
                _body.AccessIndex = _body.Code.Count;
                Emit(plain);
                Leave();
                Return();
                return;
            }

            // A context switch storing or loading RSP: it goes through a register that holds the guest's value, and not
            // through one the instruction has another result for.
            _taken |= _writes;
            var stack = Take();
            Enter(valueSlots: 1);
            Emit(Instruction.Create(Code.Lea_r64_m, stack, Stack(_frame)));
            var access = At(Translate(first, second));
            for (var operand = 0; operand < _instruction.OpCount; operand++)
            {
                if (IsStackOperand(operand))
                {
                    access.SetOpRegister(operand, stack);
                }
            }

            _body.AccessIndex = _body.Code.Count;
            Emit(access);
            Emit(Instruction.Create(Code.Mov_rm64_r64, Stack(ValueSlot), stack));
            RestoreSaved();
            Emit(Instruction.Create(Code.Mov_r64_rm64, Register.RSP, Stack(ValueSlot)));
            Return();
        }

        public void Push()
        {
            var first = Take();
            var second = Take();
            Enter(valueSlots: 1);
            var source = Translate(first, second);
            _body.AccessIndex = _body.Code.Count;
            Emit(Instruction.Create(Code.Mov_r64_rm64, first, source));
            Emit(Instruction.Create(Code.Mov_rm64_r64, Stack(_frame - 8), first));
            Leave(-8);
            Return();
        }

        public void Pop()
        {
            var first = Take();
            var second = Take();
            var value = Take();
            Enter(valueSlots: 1);
            Emit(Instruction.Create(Code.Mov_r64_rm64, value, Stack(_frame)));
            // POP computes an address from RSP after it has moved it.
            var target = Translate(first, second, extra: 8);
            _body.AccessIndex = _body.Code.Count;
            Emit(Instruction.Create(Code.Mov_rm64_r64, target, value));
            Leave(8);
            Return();
        }

        public void Call()
        {
            var first = Take();
            var second = Take();
            Enter(valueSlots: 1);
            var source = Translate(first, second);
            _body.AccessIndex = _body.Code.Count;
            Emit(Instruction.Create(Code.Mov_r64_rm64, first, source));
            // The callee's frame starts at the return address; what is below it was the caller's red zone, which
            // no caller keeps across a call.
            Emit(Instruction.Create(Code.Mov_rm64_r64, Stack(_frame - 16), first));
            Emit(Instruction.Create(Code.Mov_r64_imm64, first, _instruction.NextIP));
            Emit(Instruction.Create(Code.Mov_rm64_r64, Stack(_frame - 8), first));
            Leave(-8);
            Emit(Instruction.Create(Code.Jmp_rm64, Stack(-8)));
        }

        public void Jump()
        {
            var first = Take();
            var second = Take();
            Enter(valueSlots: 1);
            var source = Translate(first, second);
            _body.AccessIndex = _body.Code.Count;
            Emit(Instruction.Create(Code.Mov_r64_rm64, first, source));
            // The red zone may be live across a jump, so the target goes below it and RET steps back over both.
            Emit(Instruction.Create(Code.Mov_rm64_r64, Stack(ValueSlot), first));
            Leave(-(RedZone + 8));
            Emit(Instruction.Create(Code.Retnq_imm16, RedZone));
        }

        /// <summary>
        /// A gather has an address for each element. They are computed here as the instruction would, moved to their
        /// twins where they lie in the window, and handed to the gather that takes whole addresses. That one merges the
        /// destination, clears the mask and raises faults as the guest's own does. Nothing in this touches the flags.
        /// </summary>
        public void Gather(GatherForm form)
        {
            var scratch = new List<Register>();
            for (var number = 0; scratch.Count < 5; number++)
            {
                var candidate = Register.YMM0 + number;
                if (candidate != Wide(_instruction.Op0Register) && candidate != Wide(_instruction.MemoryIndex) && candidate != Wide(_instruction.Op2Register))
                {
                    scratch.Add(candidate);
                }
            }

            _body.LosesVectors = true;
            var address = Take();
            var constant = Take();
            Enter(valueSlots: 4 * scratch.Count);
            for (var index = 0; index < scratch.Count; index++)
            {
                Emit(Instruction.Create(Code.VEX_Vmovdqu_ymmm256_ymm, Stack(ValueSlot + 32 * index), scratch[index]));
            }

            // The part of the address the elements share.
            var displacement = unchecked((long)_instruction.MemoryDisplacement64) + (_instruction.MemoryBase == Register.RSP ? _frame : 0);
            Emit(_instruction.MemoryBase == Register.None
                ? Instruction.Create(Code.Mov_r64_imm64, address, unchecked((ulong)displacement))
                : Instruction.Create(Code.Lea_r64_m, address, new MemoryOperand(_instruction.MemoryBase, displacement, DisplacementSize(displacement))));

            var (destination, mask) = (_instruction.Op0Register, _instruction.Op2Register);
            if (form.Elements == 8)
            {
                // The upper four into a register of their own: the lower gather clears the upper halves.
                var (upper, upperMask) = (Narrow(scratch[4]), Narrow(scratch[1]));
                ElementAddresses(form, upperHalf: true, address, constant, scratch);
                Emit(Instruction.Create(Code.VEX_Vextracti128_xmmm128_ymm_imm8, upper, Wide(destination), 1));
                Emit(Instruction.Create(Code.VEX_Vextracti128_xmmm128_ymm_imm8, upperMask, Wide(mask), 1));
                Emit(GatherAt(form.Wide, upper, scratch[0], upperMask));
                ElementAddresses(form, upperHalf: false, address, constant, scratch);
                _body.AccessIndex = _body.Code.Count;
                Emit(GatherAt(form.Wide, Narrow(destination), scratch[0], Narrow(mask)));
                Emit(Instruction.Create(Code.VEX_Vinserti128_ymm_ymm_xmmm128_imm8, Wide(destination), Wide(destination), upper, 1));
            }
            else
            {
                ElementAddresses(form, upperHalf: false, address, constant, scratch);
                _body.AccessIndex = _body.Code.Count;
                Emit(form.Elements == 4 ? GatherAt(form.Wide, destination, scratch[0], mask) : GatherAt(form.Narrow, destination, Narrow(scratch[0]), mask));
            }

            for (var index = 0; index < scratch.Count; index++)
            {
                Emit(Instruction.Create(Code.VEX_Vmovdqu_ymm_ymmm256, scratch[index], Stack(ValueSlot + 32 * index)));
            }

            Leave();
            Return();
        }

        // Up to four addresses, as quadwords, into scratch[0]; scratch[1] to [3] are used up.
        private void ElementAddresses(GatherForm form, bool upperHalf, Register address, Register constant, List<Register> scratch)
        {
            var (addresses, granules, bound, inside) = (scratch[0], scratch[1], scratch[2], scratch[3]);
            var index = _instruction.MemoryIndex;
            if (form.QuadIndex)
            {
                Emit(Instruction.Create(Code.VEX_Vmovdqa_ymm_ymmm256, addresses, Wide(index)));
            }
            else
            {
                if (upperHalf)
                {
                    Emit(Instruction.Create(Code.VEX_Vextracti128_xmmm128_ymm_imm8, Narrow(addresses), Wide(index), 1));
                }

                Emit(Instruction.Create(Code.VEX_Vpmovsxdq_ymm_xmmm128, addresses, upperHalf ? Narrow(addresses) : Narrow(index)));
            }

            if (_instruction.MemoryIndexScale != 1)
            {
                Emit(Instruction.Create(Code.VEX_Vpsllq_ymm_ymm_imm8, addresses, addresses, System.Numerics.BitOperations.Log2((uint)_instruction.MemoryIndexScale)));
            }

            Spread(bound, address);
            Emit(Instruction.Create(Code.VEX_Vpaddq_ymm_ymm_ymmm256, addresses, addresses, bound));

            // Inside the window: its first granule - 1 < granule < its end granule. The comparisons are signed, and a
            // granule has 33 bits.
            Emit(Instruction.Create(Code.VEX_Vpsrlq_ymm_ymm_imm8, granules, addresses, GuestAddressWindow.GranuleShift));
            Emit(Instruction.Create(Code.Mov_r64_imm64, constant, (GuestAddressWindow.Start >> GuestAddressWindow.GranuleShift) - 1));
            Spread(bound, constant);
            Emit(Instruction.Create(Code.VEX_Vpcmpgtq_ymm_ymm_ymmm256, inside, granules, bound));
            Emit(Instruction.Create(Code.Mov_r64_imm64, constant, GuestAddressWindow.End >> GuestAddressWindow.GranuleShift));
            Spread(bound, constant);
            Emit(Instruction.Create(Code.VEX_Vpcmpgtq_ymm_ymm_ymmm256, bound, bound, granules));
            Emit(Instruction.Create(Code.VEX_Vpand_ymm_ymm_ymmm256, inside, inside, bound));
            Emit(Instruction.Create(Code.VEX_Vpsrlq_ymm_ymm_imm8, inside, inside, 63));
            Emit(Instruction.Create(Code.VEX_Vpsllq_ymm_ymm_imm8, inside, inside, GuestAddressWindow.TwinBit));
            Emit(Instruction.Create(Code.VEX_Vpaddq_ymm_ymm_ymmm256, addresses, addresses, inside));
        }

        private void Spread(Register vector, Register value)
        {
            Emit(Instruction.Create(Code.VEX_Vmovq_xmm_rm64, Narrow(vector), value));
            Emit(Instruction.Create(Code.VEX_Vpbroadcastq_ymm_xmmm64, vector, Narrow(vector)));
        }

        private static Instruction GatherAt(Code code, Register destination, Register addresses, Register mask) =>
            Instruction.Create(code, destination, new MemoryOperand(Register.None, addresses, 1, 0, 8), mask);

        private static Register Wide(Register vector) => Register.YMM0 + VectorNumber(vector);

        private static Register Narrow(Register vector) => Register.XMM0 + VectorNumber(vector);

        private static int VectorNumber(Register vector) => vector - (vector.IsYMM() ? Register.YMM0 : Register.XMM0);

        public void String(int pointers)
        {
            // What was added to a pointer is taken off again behind the instruction: LODS has written RAX by then.
            _taken |= _writes;
            foreach (var (pointer, mask) in new[] { (Register.RDI, DestinationPointer), (Register.RSI, SourcePointer) })
            {
                if ((pointers & mask) != 0)
                {
                    _body.Pointers.Add(new TranslatedPointer(pointer, Take()));
                }
            }

            var scratch = Take();
            Enter();
            _body.RestartIndex = _body.Code.Count;
            foreach (var (pointer, complement) in _body.Pointers)
            {
                LookUp(complement, pointer, scratch);
                Emit(Instruction.Create(Code.Lea_r64_m, pointer, new MemoryOperand(pointer, complement, 1)));
                Emit(Instruction.Create(Code.Not_rm64, complement));
            }

            _body.AccessIndex = _body.Code.Count;
            var access = _instruction;
            access.IP = 0;
            access.SegmentPrefix = Register.None;
            Emit(access);
            foreach (var (pointer, complement) in _body.Pointers)
            {
                // -x = ~x + 1, without the flags a comparing string instruction just set.
                Emit(Instruction.Create(Code.Lea_r64_m, pointer, new MemoryOperand(pointer, complement, 1, 1, 1)));
            }

            Leave();
            Return();
        }
    }
}
