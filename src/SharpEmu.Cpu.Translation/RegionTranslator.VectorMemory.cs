// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>Memory operands of vector instructions, and the x86 order of their accesses.</summary>
/// <remarks>
/// <para>ARM64 has loads and stores with an order of their own for up to 8 bytes only (Apple CPUs lack FEAT_LRCPC3). A
/// barrier would do for more, but one in front of a store can hold up a performance core until all earlier stores have
/// left it: 15 to 30 ns, on an M4, where the accesses here take half of one.</para>
/// <para>A load is one plain access and then an ordered one of each 8 bytes, whose results nobody uses. What comes
/// later comes after those, and none of them can have seen older bytes than the first access did. So its bytes were all
/// there at one moment before everything that follows, as if it were ordered itself.</para>
/// <para>For a store see <see cref="WideStore"/>.</para>
/// </remarks>
internal sealed partial class RegionTranslator
{
    /// <summary>What x86 says about a store of 16 or 32 bytes.</summary>
    private enum WideStore
    {
        /// <summary>
        /// It comes after all earlier accesses. Others may see part of it, 8 bytes at a time. That is Intel's rule for the
        /// instructions that take any address; AMD makes no exception for them where the address is a multiple of 16.
        /// </summary>
        Ordered,

        /// <summary>The same, but nobody sees part of its 16 bytes: the instructions that only take aligned addresses.</summary>
        Whole,

        /// <summary>A non-temporal store. Others may come before it until the next sfence.</summary>
        Unordered,
    }

    /// <summary>Whether an access goes by way of a general register, whose accesses order themselves.</summary>
    private bool GoesByGeneral(int log2) => log2 <= 3 && OrdersItself;

    private static int Log2Vector(int size) => size switch { 1 => 0, 2 => 1, 4 => 2, 8 => 3, 16 => 4, _ => Log2Pair };

    private static int WideBytes(int log2) => log2 == Log2Pair ? 32 : 16;

    private void LoadBarrier()
    {
        if (ordering == MemoryOrdering.Barriers)
        {
            _code.DmbIshld();
        }
    }

    private void StoreBarrier()
    {
        if (ordering == MemoryOrdering.Barriers)
        {
            _code.DmbIsh();
        }
    }

    /// <summary>Loads a memory operand of any size up to 32 bytes; what it does not fill becomes zero.</summary>
    private void LoadMemory(in Instruction i, int low, int high)
    {
        var log2 = Log2Vector(i.MemorySize.GetSize());
        if (GoesByGeneral(log2))
        {
            var (register, offset) = EmitAddress(i, log2, true);
            Load(log2, T0, register, offset);
            _code.MoveFromGeneral(log2, low, T0);
            return;
        }

        var (from, at) = log2 >= 4 ? EmitWideAddress(i, log2) : EmitAddress(i, log2);
        LoadStoreWhole(true, log2, low, high, from, at);
        if (ordering != MemoryOrdering.Barriers)
        {
            return;
        }

        if (log2 < 4)
        {
            LoadBarrier();
        }
        else if (OrdersItself)
        {
            ReadAgain(log2, 3, from, at);
        }
        else
        {
            AddConstantTo(LinkRegister, (from, at));
            ByAlignment(false, () => ReadAgain(log2, 3, from, at), () => ReadAgain(log2, 2, from, at), LoadBarrier);
        }
    }

    private void StoreMemory(in Instruction i, int low, int high, WideStore kind = WideStore.Ordered)
    {
        var log2 = Log2Vector(i.MemorySize.GetSize());
        if (GoesByGeneral(log2))
        {
            var (register, offset) = EmitAddress(i, log2, true);
            _code.MoveToGeneral(log2, T0, low, 0);
            Store(log2, T0, register, offset);
            return;
        }

        var (to, at) = log2 >= 4 ? EmitWideAddress(i, log2) : EmitAddress(i, log2);
        if (ordering != MemoryOrdering.Barriers || kind == WideStore.Unordered)
        {
            LoadStoreWhole(false, log2, low, high, to, at);
        }
        else if (log2 < 4)
        {
            WithBarrier();
        }
        else if (!OrdersItself)
        {
            AddConstantTo(LinkRegister, (to, at));
            ByAlignment(false, () => StoreParts(log2, 3, low, high, to, at), () => StoreParts(log2, 2, low, high, to, at), WithBarrier);
        }
        else if (kind == WideStore.Whole && log2 == 4)
        {
            StoreAtomically(low, to, at);
        }
        else
        {
            StoreParts(log2, 3, low, high, to, at);
        }

        void WithBarrier()
        {
            StoreBarrier();
            LoadStoreWhole(false, log2, low, high, to, at);
        }
    }

    /// <summary>A base and an offset for the whole access as well as for each of its parts.</summary>
    private (int Register, long Offset) EmitWideAddress(in Instruction i, int log2)
    {
        var address = EmitAddress(i, log2);
        if (ordering != MemoryOrdering.Barriers ||
            Arm64Emitter.IsUnscaledOffset(address.Offset) && Arm64Emitter.IsUnscaledOffset(address.Offset + WideBytes(log2) - 4))
        {
            return address;
        }

        AddConstantTo(AddressRegister, address);
        return _address = (AddressRegister, 0);
    }

    private void LoadStoreWhole(bool load, int log2, int low, int high, int register, long offset)
    {
        if (log2 == Log2Pair)
        {
            _code.LoadStoreVectorPair(load, low, high, register, offset);
        }
        else
        {
            _code.LoadStoreVector(load, log2, low, register, offset);
        }
    }

    private void ReadAgain(int log2, int log2Part, int register, long offset)
    {
        for (var at = 0; at < WideBytes(log2); at += 1 << log2Part)
        {
            _code.LoadAcquire(log2Part, T0, register, offset + at);
        }
    }

    private void StoreParts(int log2, int log2Part, int low, int high, int register, long offset)
    {
        for (var at = 0; at < WideBytes(log2); at += 1 << log2Part)
        {
            _code.MoveToGeneral(log2Part, T0, at < 16 ? low : high, (at & 15) >> log2Part);
            _code.StoreRelease(log2Part, T0, register, offset + at);
        }
    }

    /// <summary>
    /// One store of 16 bytes behind all earlier accesses. Whether somebody else has written there in between does not
    /// matter, but only an exclusive pair has the order. An address that is not a multiple of 16 faults.
    /// </summary>
    private void StoreAtomically(int source, int register, long offset)
    {
        var again = NewLabel();
        if (offset != 0)
        {
            AddConstantTo(AddressRegister, (register, offset));
            register = AddressRegister;
        }

        _code.MoveToGeneral(3, T0, source, 0);
        _code.MoveToGeneral(3, T1, source, 1);
        _code.Bind(again);
        _code.LoadExclusivePair(Zr, T2, register);
        _code.StoreExclusivePairRelease(T3, T0, T1, register);
        _code.Cbnz(false, T3, again);
    }
}
