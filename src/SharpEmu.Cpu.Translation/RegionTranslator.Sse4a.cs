// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// extrq and insertq, which only AMD has. AMD leaves the upper quadword undefined, and the whole result when
/// the field passes bit 63; here the quadword is cleared and the field is cut, as in SharpEmu's x64 backend.
/// </summary>
internal sealed partial class RegionTranslator
{
    private bool EmitBitField(in Instruction i)
    {
        for (var n = 0; n < i.OpCount; n++)
        {
            if (i.GetOpKind(n) == OpKind.Register && !i.GetOpRegister(n).IsXMM())
            {
                return false;
            }
        }

        var insert = i.Mnemonic == Mnemonic.Insertq;
        var target = VectorAt(i, 0);

        // T3 = as many ones as the field has bits, T4 = where it starts. A length of 0 means 64.
        if (i.OpCount == (insert ? 4 : 3))
        {
            var length = (int)i.GetImmediate(insert ? 2 : 1) & 63;
            _code.MovImmediate(T3, ulong.MaxValue >> (-length & 63));
            _code.MovImmediate(T4, i.GetImmediate(insert ? 3 : 2) & 63);
        }
        else
        {
            _code.MoveToGeneral(3, T5, VectorAt(i, 1), insert ? 1 : 0);
            _code.Sub(true, T3, Zr, T5);
            _code.Mvn(true, T4, Zr);
            _code.ShiftVariable(true, Shift.Lsr, T3, T4, T3);
            _code.Ubfx(true, T4, T5, 8, 6);
        }

        _code.ScalarToGeneral(true, T2, target);
        if (insert)
        {
            _code.ScalarToGeneral(true, T5, VectorAt(i, 1));
            _code.And(true, T5, T5, T3);
            _code.ShiftVariable(true, Shift.Lsl, T5, T5, T4);
            _code.ShiftVariable(true, Shift.Lsl, T3, T3, T4);
            _code.Bic(true, T2, T2, T3);
            _code.Orr(true, T2, T2, T5);
        }
        else
        {
            _code.ShiftVariable(true, Shift.Lsr, T2, T2, T4);
            _code.And(true, T2, T2, T3);
        }

        _code.GeneralToScalar(true, target, T2);
        return true;
    }
}
