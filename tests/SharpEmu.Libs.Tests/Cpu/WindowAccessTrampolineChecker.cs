// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE.GuestMemory;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// Follows a blocked-window trampoline without running it: what each register and each stack slot holds, by where it
/// comes from. The guest's instruction has to find its operands as the guest left them and an address that is the
/// guest's plus what the lookup of that very address gave; behind it every register is the guest's, the instruction's
/// result, or one nothing reads any more.
/// </summary>
internal static class WindowAccessTrampolineChecker
{
    private enum Kind
    {
        Unknown,
        Guest,          // what the guest had in Register
        Result,         // what the instruction left in Register
        Address,        // the operand's address
        Granule,        // the lookup of Of on its way: rotated, cut to 16 bits, the table's byte, and moved to the twin bit
        Index,
        TableByte,
        Delta,
        NotDelta,
        MovedGuest,     // a string pointer with its delta, before and after the instruction
        MovedResult,
        Table,
        Constant,
    }

    private readonly record struct Value(Kind Kind, Register Register = Register.None, ulong Number = 0);

    /// <summary>What is wrong with the body, or null.</summary>
    public static string? Check(in Instruction guest, WindowAccessTrampoline.Body body, ulong table, ushort dead)
    {
        var registers = new Dictionary<Register, Value>();
        for (var number = 0; number < 32; number++)
        {
            if (number < 16) registers[Register.RAX + number] = new Value(Kind.Guest, Register.RAX + number);
            registers[Register.YMM0 + number] = new Value(Kind.Guest, Register.YMM0 + number);
        }

        // A call or a jump leaves for code that may read everything.
        if (guest.FlowControl != FlowControl.Next)
        {
            dead = 0;
        }

        var factory = new InstructionInfoFactory();
        var guestReads = new HashSet<Register>();
        var guestWrites = new HashSet<Register>();
        foreach (var used in factory.GetInfo(guest).GetUsedRegisters())
        {
            var full = Full(used.Register);
            if (full != Register.None && used.Access != OpAccess.NoMemAccess)
            {
                if (used.Access is not OpAccess.Write) guestReads.Add(full);
                if (used.Access is not (OpAccess.Read or OpAccess.CondRead)) guestWrites.Add(full);
            }
        }

        var slots = new Dictionary<long, Value>();
        var stack = 0L; // RSP less the guest's
        var strings = body.Pointers.Count != 0;
        var gather = guest.MemoryIndex.IsVectorRegister();
        var lowest = 0L;
        for (var index = 0; index < body.Code.Count; index++)
        {
            var instruction = body.Code[index];
            if (instruction.RflagsModified != RflagsBits.None && index != body.AccessIndex)
            {
                return $"{instruction} changes the flags";
            }

            if (index == body.AccessIndex && !gather)
            {
                if (AccessProblem(in guest, in instruction, registers, stack, strings, guestReads) is { } problem)
                {
                    return problem;
                }

                if (guest.Mnemonic is Mnemonic.Push or Mnemonic.Pop or Mnemonic.Call or Mnemonic.Jmp)
                {
                    if (instruction.Op0Kind == OpKind.Register) registers[instruction.Op0Register] = new Value(Kind.Result);
                    continue;
                }

                // RSP as an operand goes through another register, whose result ends up in RSP.
                foreach (var register in guestWrites)
                {
                    var pointer = strings && body.Pointers.Exists(pair => pair.Pointer == register);
                    registers[register] = new Value(pointer ? Kind.MovedResult : Kind.Result, register);
                }

                for (var operand = 0; operand < guest.OpCount; operand++)
                {
                    if (guest.GetOpKind(operand) == OpKind.Register && guest.GetOpRegister(operand) == Register.RSP)
                    {
                        registers[Register.RSP] = new Value(Kind.Guest, Register.RSP);
                        registers[instruction.GetOpRegister(operand)] = guestWrites.Contains(Register.RSP)
                            ? new Value(Kind.Result, Register.RSP)
                            : new Value(Kind.Guest, Register.RSP);
                    }
                }

                continue;
            }

            if (instruction.FlowControl != FlowControl.Next)
            {
                if (index != body.Code.Count - 1)
                {
                    return $"{instruction} leaves in the middle";
                }

                break;
            }

            var onStack = instruction.MemoryBase == Register.RSP && instruction.MemoryIndex == Register.None;
            var slot = stack + unchecked((long)instruction.MemoryDisplacement64);
            var target = instruction.Op0Kind == OpKind.Register ? instruction.Op0Register : Register.None;
            switch (instruction.Code)
            {
                case Code.Lea_r64_m when target == Register.RSP && onStack:
                    stack = slot;
                    lowest = Math.Min(lowest, stack);
                    continue;
                case Code.Mov_r64_rm64 when target == Register.RSP && onStack:
                    registers[Register.RSP] = slots.GetValueOrDefault(slot);
                    if (registers[Register.RSP] is not { Register: Register.RSP, Kind: Kind.Result or Kind.Guest }) return $"{instruction} loads something else";
                    stack = 0;
                    continue;
                case Code.Mov_rm64_r64 or Code.VEX_Vmovdqu_ymmm256_ymm when onStack:
                    // Below the guest's red zone, or where the guest's own instruction stores.
                    var ownStore = guest.Mnemonic is Mnemonic.Push or Mnemonic.Call && slot is -8 or -16;
                    if (slot < stack || (slot + (instruction.Code == Code.Mov_rm64_r64 ? 8 : 32) > -128 && !ownStore)) return $"{instruction} writes at {slot} from the guest's RSP";
                    slots[slot] = registers[instruction.Op1Register];
                    continue;
                case Code.Mov_r64_rm64 or Code.VEX_Vmovdqu_ymm_ymmm256 when onStack:
                    registers[Full(target)] = slots.GetValueOrDefault(slot);
                    continue;
                case Code.Lea_r64_m:
                    registers[target] = Lea(in guest, in instruction, registers, stack);
                    continue;
                case Code.Mov_r64_imm64:
                    var number = instruction.GetImmediate(1);
                    registers[target] = number == table ? new Value(Kind.Table)
                        : guest.MemoryBase == Register.None && guest.MemoryIndex == Register.None && number == guest.MemoryDisplacement64 ? new Value(Kind.Address)
                        : new Value(Kind.Constant, Number: number);
                    continue;
                case Code.VEX_Rorx_r64_rm64_imm8:
                    var rotated = registers[instruction.Op1Register];
                    registers[target] = instruction.GetImmediate(2) == GuestAddressWindow.GranuleShift && rotated.Kind is Kind.Address or Kind.Guest ? new Value(Kind.Granule, rotated.Register)
                        : instruction.GetImmediate(2) == 64 - GuestAddressWindow.TwinBit && rotated.Kind == Kind.TableByte ? new Value(Kind.Delta, rotated.Register)
                        : default;
                    continue;
                case Code.Movzx_r32_rm16 when instruction.Op1Kind == OpKind.Register:
                    var granule = registers[Full(instruction.Op1Register)];
                    registers[Full(target)] = granule.Kind == Kind.Granule ? new Value(Kind.Index, granule.Register) : default;
                    continue;
                case Code.Movzx_r32_rm8 when instruction.Op1Kind == OpKind.Memory:
                    var entry = registers[instruction.MemoryIndex];
                    registers[Full(target)] = registers[instruction.MemoryBase].Kind == Kind.Table && entry.Kind == Kind.Index && instruction.MemoryIndexScale == 1
                        ? new Value(Kind.TableByte, entry.Register)
                        : default;
                    continue;
                case Code.Not_rm64:
                    var delta = registers[target];
                    registers[target] = delta.Kind == Kind.Delta ? new Value(Kind.NotDelta, delta.Register) : default;
                    continue;
            }

            if (!gather)
            {
                return $"{instruction} is not known to the check";
            }

            foreach (var used in factory.GetInfo(instruction).GetUsedRegisters())
            {
                if (used.Access is not (OpAccess.Read or OpAccess.CondRead or OpAccess.None or OpAccess.NoMemAccess))
                {
                    var full = Full(used.Register);
                    registers[full] = guestWrites.Contains(full) ? new Value(Kind.Result, full) : default;
                }
            }
        }

        // The red zone and what is above it stay the guest's: every frame starts below it.
        if (lowest is < 0 and > -128)
        {
            return $"RSP moves down by {-lowest} only";
        }

        var moved = guest.Mnemonic switch { Mnemonic.Push or Mnemonic.Call => -8, Mnemonic.Pop => 8, Mnemonic.Jmp when guest.Op0Kind == OpKind.Memory => -136, _ => 0 };
        if (stack != moved)
        {
            return $"RSP ends {stack} from where it was";
        }

        foreach (var (register, value) in registers)
        {
            var written = guestWrites.Contains(register) && register != Register.RSP;
            var free = register.IsGPR64() && (dead & (1 << (register - Register.RAX))) != 0;
            var right = written ? value == new Value(Kind.Result, register) : value == new Value(Kind.Guest, register) || (register == Register.RSP && value.Kind == Kind.Result);
            if (!right && !free)
            {
                return $"{register} ends as {value}";
            }
        }

        return null;
    }

    private static string? AccessProblem(in Instruction guest, in Instruction access, Dictionary<Register, Value> registers, long stack, bool strings, HashSet<Register> guestReads)
    {
        if (strings)
        {
            foreach (var register in guestReads)
            {
                var pointer = guest.GetInstructionPointers().Contains(register);
                if (registers[register] != new Value(pointer ? Kind.MovedGuest : Kind.Guest, register)) return $"{register} goes in as {registers[register]}";
            }

            return null;
        }

        // The registers it reads that are not its address.
        for (var operand = 0; operand < guest.OpCount; operand++)
        {
            if (guest.Mnemonic is Mnemonic.Push or Mnemonic.Pop or Mnemonic.Call or Mnemonic.Jmp || guest.GetOpKind(operand) != OpKind.Register) continue;
            var (was, now) = (guest.GetOpRegister(operand), access.GetOpRegister(operand));
            if (was == Register.RSP ? registers[now] != new Value(Kind.Guest, Register.RSP) : was != now) return $"operand {operand} became {now}";
        }

        foreach (var register in guestReads)
        {
            var addressOnly = register == Full(guest.MemoryBase) || register == Full(guest.MemoryIndex);
            if (!addressOnly && register != Register.RSP && registers[register] != new Value(Kind.Guest, register)) return $"{register} goes in as {registers[register]}";
        }

        var (held, delta) = (registers[access.MemoryBase], registers[access.MemoryIndex]);
        if (access.MemoryIndexScale != 1 || delta.Kind != Kind.Delta) return $"no lookup in {access}";
        if (held.Kind == Kind.Address) return delta.Register == Register.None && access.MemoryDisplacement64 == 0 ? null : $"the address of {access}";
        var extra = guest.MemoryBase == Register.RSP ? -stack + (guest.Mnemonic == Mnemonic.Pop ? 8 : 0) : 0;
        var whole = guest.MemoryIndex == Register.None && held == new Value(Kind.Guest, guest.MemoryBase) &&
            unchecked((long)access.MemoryDisplacement64) == unchecked((long)guest.MemoryDisplacement64) + extra;
        return whole && (delta.Register == Register.None || (delta.Register == guest.MemoryBase && guest.MemoryDisplacement64 == 0)) ? null : $"the address of {access}";
    }

    private static Value Lea(in Instruction guest, in Instruction lea, Dictionary<Register, Value> registers, long stack)
    {
        var (held, index) = (registers[lea.MemoryBase == Register.None ? lea.MemoryIndex : lea.MemoryBase], lea.MemoryIndex == Register.None ? default : registers[lea.MemoryIndex]);
        if (lea.Op0Register == lea.MemoryBase && index.Kind == Kind.Delta && held.Kind == Kind.Guest && index.Register == held.Register && lea is { MemoryIndexScale: 1, MemoryDisplacement64: 0 })
        {
            return new Value(Kind.MovedGuest, held.Register);
        }

        if (index.Kind == Kind.NotDelta && held.Kind is Kind.MovedResult or Kind.MovedGuest && index.Register == held.Register && lea is { MemoryIndexScale: 1, MemoryDisplacement64: 1 })
        {
            return new Value(held.Kind == Kind.MovedResult ? Kind.Result : Kind.Guest, held.Register);
        }

        // The guest's RSP itself, as an operand or as the address of [rsp].
        if (lea.MemoryBase == Register.RSP && lea.MemoryIndex == Register.None && stack + unchecked((long)lea.MemoryDisplacement64) == 0)
        {
            return new Value(Kind.Guest, Register.RSP);
        }

        var extra = guest.MemoryBase == Register.RSP ? -stack + (guest.Mnemonic == Mnemonic.Pop ? 8 : 0) : 0;
        var same = lea.MemoryBase == guest.MemoryBase && lea.MemoryIndex == guest.MemoryIndex && (lea.MemoryIndex == Register.None || lea.MemoryIndexScale == guest.MemoryIndexScale) &&
            unchecked((long)lea.MemoryDisplacement64) == unchecked((long)guest.MemoryDisplacement64) + extra &&
            (lea.MemoryBase is Register.None or Register.RSP || held == new Value(Kind.Guest, lea.MemoryBase)) &&
            (lea.MemoryIndex == Register.None || registers[lea.MemoryIndex] == new Value(Kind.Guest, lea.MemoryIndex));
        return same ? new Value(Kind.Address) : default;
    }

    private static HashSet<Register> GetInstructionPointers(this in Instruction guest)
    {
        var pointers = new HashSet<Register>();
        for (var operand = 0; operand < guest.OpCount; operand++)
        {
            switch (guest.GetOpKind(operand))
            {
                case OpKind.MemorySegRSI: pointers.Add(Register.RSI); break;
                case OpKind.MemorySegRDI or OpKind.MemoryESRDI: pointers.Add(Register.RDI); break;
            }
        }

        return pointers;
    }

    private static Register Full(Register register) =>
        register.IsGPR() ? register.GetFullRegister()
        : register.IsXMM() ? Register.YMM0 + (register - Register.XMM0)
        : register.IsYMM() ? register
        : register.IsZMM() ? Register.YMM0 + (register - Register.ZMM0) // the upper half a 128-bit result clears
        : Register.None;
}
