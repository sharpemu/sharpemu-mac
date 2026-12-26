// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>Memory accesses by element: the gathers and maskmovdqu.</summary>
internal sealed partial class RegionTranslator
{
    /// <summary>
    /// Loads the elements whose mask has its sign bit set, each from an address of its own. If one faults, nothing
    /// has changed yet; x86 would keep the elements before it and clear their masks, so that both can run again.
    /// </summary>
    private bool EmitGather(in Instruction i)
    {
        var size = i.Mnemonic is Mnemonic.Vgatherdps or Mnemonic.Vgatherqps or Mnemonic.Vpgatherdd or Mnemonic.Vpgatherqd ? 2 : 3;
        var indexSize = i.Mnemonic is Mnemonic.Vgatherdps or Mnemonic.Vgatherdpd or Mnemonic.Vpgatherdd or Mnemonic.Vpgatherdq ? 2 : 3;
        var target = VectorAt(i, 0);
        var mask = VectorAt(i, 2);
        var index = VectorIndex(i.MemoryIndex);
        if (target == mask || target == index || mask == index || i.MemoryBase.IsGPR32() || i.MemoryDisplSize == 4)
        {
            // Two of them being the same is an invalid opcode. The others are 32-bit addresses.
            return false;
        }

        var wide = i.Op0Register.IsYMM();
        var perHalf = 16 >> size;
        var perIndexHalf = 16 >> indexSize;
        var count = Math.Min(wide ? perHalf * 2 : perHalf, i.MemoryIndex.IsYMM() ? perIndexHalf * 2 : perIndexHalf);

        var plain = i;
        plain.MemoryIndex = Register.None;
        plain.MemoryIndexScale = 1;
        var (start, offset) = AddressOf(plain, 0);
        AddConstant(T5, start, offset);
        var maskHigh = count > perHalf ? ReadUpper(mask, V6) : 0;
        var indexHigh = count > perIndexHalf ? ReadUpper(index, V7) : 0;
        _code.MoveVector(V4, target);
        if (wide)
        {
            _code.MoveVector(V5, ReadUpper(target, V5));
        }

        for (var n = 0; n < count; n++)
        {
            var skip = NewLabel();
            var element = n % perHalf;
            _code.MoveToGeneral(size, T2, n < perHalf ? mask : maskHigh, element);
            _code.Tbz(T2, (8 << size) - 1, skip);
            _code.MoveToGeneral(indexSize, T3, n < perIndexHalf ? index : indexHigh, n % perIndexHalf);
            if (indexSize == 2)
            {
                _code.Sbfx(true, T3, T3, 0, 32);
            }

            _code.Add(true, AddressRegister, T5, T3, Shift.Lsl, Log2(i.MemoryIndexScale));
            LookUp(AddressRegister);
            _code.LoadStoreElement(true, size, n < perHalf ? V4 : V5, element, AddressRegister);
            _code.Bind(skip);
        }

        LoadBarrier();
        _code.ZeroVector(mask);
        ZeroUpper(mask);
        if (count < perHalf)
        {
            // Two singles by 64-bit indices; the other half becomes zero.
            _code.Permute(NeonPermute.ZipLow, 3, target, V4, mask);
        }
        else
        {
            _code.MoveVector(target, V4);
        }

        if (wide)
        {
            WriteUpper(target, V5);
        }
        else
        {
            ZeroUpper(target);
        }

        return true;
    }

    /// <summary>maskmovdqu: stores the bytes of operand 1 whose mask in operand 2 has its sign bit set, at rdi.</summary>
    private bool EmitMaskedBytes(in Instruction i)
    {
        _code.Mov(i.Op0Kind == OpKind.MemorySegRDI, AddressRegister, GuestRdi);
        AddSegmentBase(i);
        LookUp(AddressRegister);
        StoreBarrier();
        for (var n = 0; n < 16; n++)
        {
            if (n % 8 == 0)
            {
                _code.MoveToGeneral(3, T2, VectorAt(i, 2), n / 8);
            }

            var skip = NewLabel();
            _code.Tbz(T2, ((n % 8) * 8) + 7, skip);
            _code.LoadStoreElement(false, 0, VectorAt(i, 1), n, AddressRegister);
            _code.Bind(skip);
            _code.AddSubImmediate(true, false, AddressRegister, AddressRegister, 1);
        }

        return true;
    }
}
