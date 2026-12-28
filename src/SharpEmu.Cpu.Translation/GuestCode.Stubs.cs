// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Cpu.Translation;

/// <summary>The hand-written code between translations and their caller.</summary>
public sealed unsafe partial class GuestCode
{
    /// <summary>The stack frame of "enter": x19-x30 and d8-d15.</summary>
    private const int FrameBytes = 160;

    /// <summary>Loads the guest registers and jumps: void enter(GuestState* state, void* code).</summary>
    private static uint[] BuildEnter()
    {
        var code = new Arm64Emitter();
        const int state = RegionTranslator.StateRegister;
        code.StorePairPreIndex(29, 30, Arm64Emitter.Sp, -FrameBytes);
        code.AddSubImmediate(true, false, 29, Arm64Emitter.Sp, 0);
        for (var i = 0; i < 5; i++)
        {
            code.StorePair(19 + (i * 2), 20 + (i * 2), Arm64Emitter.Sp, 16 + (i * 16));
        }

        for (var i = 0; i < 4; i++)
        {
            code.LoadStoreDoublePair(false, 8 + (i * 2), 9 + (i * 2), Arm64Emitter.Sp, 96 + (i * 16));
        }

        code.Mov(true, state, 0);
        code.Mov(true, 16, 1);
        code.MrsFpcr(17);
        code.LoadStore(false, 3, 17, state, GuestState.HostFpcrOffset);
        code.LoadPair(17, 19, state, GuestState.FpcrOffset);
        code.MsrFpcr(17);
        code.MsrFpsr(19);
        MoveVectors(code, true);
        code.LoadStore(true, 3, 17, state, GuestState.NzcvOffset);
        code.MsrNzcv(17);
        code.LoadPair(RegionTranslator.ParityRegister, RegionTranslator.AuxiliaryRegister, state, GuestState.ParityOffset);
        code.LoadStore(true, 3, RegionTranslator.ReturnStackRegister, state, GuestState.ReturnStackOffset);
        for (var i = 0; i < 16; i += 2)
        {
            code.LoadPair(i, i + 1, state, i * 8);
        }

        code.Br(16);
        return code.ToArray();
    }

    /// <summary>Stores the guest registers and returns from "enter". x17 = guest address, w16 = reason.</summary>
    private static uint[] BuildExit()
    {
        var code = new Arm64Emitter();
        const int state = RegionTranslator.StateRegister;
        code.LoadStore(false, 3, 17, state, GuestState.RipOffset);
        code.LoadStore(false, 2, 16, state, GuestState.ExitOffset);
        code.MrsNzcv(17);
        code.LoadStore(false, 3, 17, state, GuestState.NzcvOffset);
        code.StorePair(RegionTranslator.ParityRegister, RegionTranslator.AuxiliaryRegister, state, GuestState.ParityOffset);
        code.LoadStore(false, 3, RegionTranslator.ReturnStackRegister, state, GuestState.ReturnStackOffset);
        for (var i = 0; i < 16; i += 2)
        {
            code.StorePair(i, i + 1, state, i * 8);
        }

        MoveVectors(code, false);
        code.MrsFpcr(17);
        code.MrsFpsr(19);
        code.StorePair(17, 19, state, GuestState.FpcrOffset);
        code.LoadStore(true, 3, 17, state, GuestState.HostFpcrOffset);
        code.MsrFpcr(17);
        for (var i = 0; i < 4; i++)
        {
            code.LoadStoreDoublePair(true, 8 + (i * 2), 9 + (i * 2), Arm64Emitter.Sp, 96 + (i * 16));
        }

        for (var i = 0; i < 5; i++)
        {
            code.LoadPair(19 + (i * 2), 20 + (i * 2), Arm64Emitter.Sp, 16 + (i * 16));
        }

        code.LoadPairPostIndex(29, 30, Arm64Emitter.Sp, FrameBytes);
        code.Ret();
        return code.ToArray();
    }

    private static void MoveVectors(Arm64Emitter code, bool load)
    {
        for (var i = 0; i < 16; i += 2)
        {
            code.LoadStoreVectorPair(load, i, i + 1, RegionTranslator.StateRegister, GuestState.LowerOffset + (i * 16));
        }

        for (var i = 0; i < 8; i += 2)
        {
            code.LoadStoreVectorPair(load, 24 + i, 25 + i, RegionTranslator.StateRegister, GuestState.UpperOffset + (i * 16));
        }
    }

    /// <summary>Sets FPCR, reads it back and restores it: ulong probe(ulong value).</summary>
    private static uint[] BuildFloatProbe()
    {
        var code = new Arm64Emitter();
        code.MrsFpcr(1);
        code.MsrFpcr(0);
        code.MrsFpcr(0);
        code.MsrFpcr(1);
        code.Ret();
        return code.ToArray();
    }

    /// <summary>
    /// A return whose guest address (x17) is not the newest one: looks through a few older entries, for a guest
    /// that unwound or whose callee the host ran, and otherwise leaves the stack alone and dispatches.
    /// </summary>
    private static uint[] BuildReturnMiss()
    {
        var code = new Arm64Emitter();
        const int state = RegionTranslator.StateRegister;
        const int stack = RegionTranslator.ReturnStackRegister;
        var next = new Label();
        var found = new Label();
        code.Mov(true, 19, stack);
        code.MovImmediate(20, ReturnStack.SearchDepth);
        code.Bind(next);
        code.AddSubImmediate(true, false, 21, 19, ReturnStack.EntryBytes);
        code.Bfi(true, 19, 21, 0, ReturnStack.Log2Bytes);
        code.LoadPair(21, 30, 19, 0);
        code.Sub(true, 21, 21, 17);
        code.Cbz(true, 21, found);
        code.AddSubImmediate(false, true, 20, 20, 1);
        code.Cbnz(false, 20, next);
        code.LoadStore(true, 3, 19, state, GuestState.DispatchStubOffset);
        code.Br(19);
        code.Bind(found);
        code.AddSubImmediate(true, false, 21, 19, ReturnStack.EntryBytes);
        code.Bfi(true, 19, 21, 0, ReturnStack.Log2Bytes);
        code.Mov(true, stack, 19);
        code.Ret();
        return code.ToArray();
    }

    /// <summary>Jumps to the translation of the guest address in x17, or exits for one.</summary>
    private static uint[] BuildDispatch()
    {
        var code = new Arm64Emitter();
        const int state = RegionTranslator.StateRegister;
        var requested = new Label();
        var leave = new Label();
        code.LoadStore(true, 2, 16, state, GuestState.ExitRequestedOffset);
        code.Cbnz(false, 16, requested);
        code.LoadStore(true, 3, 19, state, GuestState.DispatchTableOffset);
        code.Eor(true, 20, 17, 17, Shift.Lsr, TableHashShift);
        code.MaskToTable(20, 20, TableSets);
        code.Add(true, 19, 19, 20, Shift.Lsl, 6);
        for (var way = 0; way < TableWays; way++)
        {
            // One load, so that the two belong together even while another thread writes the entry.
            var next = new Label();
            code.LoadPair(20, 21, 19, way * 16);
            code.Sub(true, 20, 20, 17);
            code.Cbnz(true, 20, next);
            code.Br(21);
            code.Bind(next);
        }

        code.MovImmediate(16, (uint)GuestExit.NeedsTranslation);
        code.B(leave);
        code.Bind(requested);
        code.MovImmediate(16, (uint)GuestExit.Requested);
        code.Bind(leave);
        code.LoadStore(true, 3, 19, state, GuestState.ExitStubOffset);
        code.Br(19);
        return code.ToArray();
    }
}
