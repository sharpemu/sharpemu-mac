// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;

namespace SharpEmu.Cpu.Translation;

/// <summary>ARM64 condition codes.</summary>
internal enum Cond
{
    Eq = 0, Ne = 1, Cs = 2, Cc = 3, Mi = 4, Pl = 5, Vs = 6, Vc = 7, Hi = 8, Ls = 9, Ge = 10, Lt = 11, Gt = 12, Le = 13,
}

internal enum Shift
{
    Lsl = 0, Lsr = 1, Asr = 2, Ror = 3,
}

/// <summary>What an atomic does with the value in memory.</summary>
internal enum AtomicOperation : uint
{
    Add = 0x0000,

    /// <summary>Clears the bits that are set in the operand.</summary>
    Clear = 0x1000,
    Xor = 0x2000,
    Set = 0x3000,
    Swap = 0x8000,
}

/// <summary>A branch target inside one emitted buffer.</summary>
internal sealed class Label
{
    internal int Position = -1;
    internal readonly List<int> Uses = [];

    internal void Clear()
    {
        Position = -1;
        Uses.Clear();
    }
}

/// <summary>
/// Writes ARM64 instruction words. Registers are plain numbers 0-31; 31 is the zero register except
/// where a method says it is the stack pointer. <c>is64</c> selects the X or W form.
/// </summary>
internal sealed partial class Arm64Emitter
{
    public const int Zr = 31;
    public const int Sp = 31;

    private readonly List<uint> _words = [];

    /// <summary>Starts over. Labels of the old code mean nothing in the new.</summary>
    public void Clear()
    {
        _words.Clear();
        _literals.Clear();
        IsOutOfReach = false;
    }

    public int Count => _words.Count;

    /// <summary>Whether a branch or a load of a constant is too far from where it goes. The code is then unusable.</summary>
    public bool IsOutOfReach { get; private set; }

    public uint[] ToArray() =>
        IsOutOfReach ? throw new InvalidOperationException("A branch does not reach its target.") : [.. _words];

    public void Word(uint word) => _words.Add(word);

    private static uint Sf(bool is64) => is64 ? 1u << 31 : 0;

    private static uint R(int register, int position) => (uint)register << position;

    // Labels and branches

    public void Bind(Label label)
    {
        if (label.Position >= 0)
        {
            throw new InvalidOperationException("A label is bound once.");
        }

        label.Position = Count;
        foreach (var use in label.Uses)
        {
            Patch(use, label.Position);
        }

        label.Uses.Clear();
    }

    private void Branch(uint word, Label label)
    {
        var at = Count;
        Word(word);
        if (label.Position >= 0)
        {
            Patch(at, label.Position);
        }
        else
        {
            label.Uses.Add(at);
        }
    }

    private void Patch(int at, int target)
    {
        var word = _words[at];
        var offset = target - at;
        if ((word & 0x7C00_0000) == 0x1400_0000)
        {
            _words[at] = word | Field(offset, 26, 0);
        }
        else if ((word & 0x9F00_0000) == 0x1000_0000)
        {
            // adr counts bytes, with the lowest two bits elsewhere; they are zero here.
            _words[at] = word | Field(offset, 19, 5);
        }
        else if ((word & 0x7E00_0000) == 0x3600_0000)
        {
            _words[at] = word | Field(offset, 14, 5);
        }
        else
        {
            _words[at] = word | Field(offset, 19, 5);
        }
    }

    private uint Field(int value, int bits, int position)
    {
        var limit = 1 << (bits - 1);
        IsOutOfReach |= value < -limit || value >= limit;
        return ((uint)value & ((1u << bits) - 1)) << position;
    }

    public void B(Label label) => Branch(BranchWord, label);

    /// <summary>b to itself.</summary>
    public const uint BranchWord = 0x1400_0000;

    /// <summary>Calls: x30 receives the address of the next instruction.</summary>
    public void Bl(Label label) => Branch(0x9400_0000, label);

    public void Adr(int rd, Label label) => Branch(0x1000_0000 | R(rd, 0), label);

    public void B(Cond condition, Label label) => Branch(0x5400_0000 | (uint)condition, label);

    public void Cbz(bool is64, int rt, Label label) => Branch(Sf(is64) | 0x3400_0000 | R(rt, 0), label);

    public void Cbnz(bool is64, int rt, Label label) => Branch(Sf(is64) | 0x3500_0000 | R(rt, 0), label);

    public void Tbz(int rt, int bit, Label label) => Branch(0x3600_0000 | TestBit(bit) | R(rt, 0), label);

    public void Tbnz(int rt, int bit, Label label) => Branch(0x3700_0000 | TestBit(bit) | R(rt, 0), label);

    private static uint TestBit(int bit) => ((uint)bit >> 5 << 31) | (((uint)bit & 31) << 19);

    public void Br(int rn) => Word(0xD61F_0000 | R(rn, 5));

    public void Blr(int rn) => Word(0xD63F_0000 | R(rn, 5));

    public void Ret() => Word(0xD65F_03C0);

    // Arithmetic

    private void AddSub(bool is64, bool subtract, bool flags, int rd, int rn, int rm, Shift shift, int amount) =>
        Word(Sf(is64) | (subtract ? 1u << 30 : 0) | (flags ? 1u << 29 : 0) | 0x0B00_0000 | ((uint)shift << 22) |
             R(rm, 16) | ((uint)amount << 10) | R(rn, 5) | R(rd, 0));

    public void Add(bool is64, int rd, int rn, int rm, Shift shift = Shift.Lsl, int amount = 0, bool flags = false) =>
        AddSub(is64, false, flags, rd, rn, rm, shift, amount);

    public void Sub(bool is64, int rd, int rn, int rm, Shift shift = Shift.Lsl, int amount = 0, bool flags = false) =>
        AddSub(is64, true, flags, rd, rn, rm, shift, amount);

    /// <summary>Compares X<paramref name="rn"/> with the sign-extended W<paramref name="rm"/>.</summary>
    public void CmpSxtw(int rn, int rm) => Word(0xEB20_C000 | R(rm, 16) | R(rn, 5) | Zr);

    /// <summary>Whether <paramref name="value"/> is a 12-bit immediate, plain or shifted left by 12.</summary>
    public static bool IsAddImmediate(ulong value) => value < 0x1000 || (value & ~0xFFF000ul) == 0;

    /// <summary>Register 31 is the stack pointer here, except as the destination of the flag-setting form.</summary>
    public void AddSubImmediate(bool is64, bool subtract, int rd, int rn, ulong value, bool flags = false)
    {
        if (!IsAddImmediate(value))
        {
            throw new ArgumentOutOfRangeException(nameof(value));
        }

        var shifted = value >= 0x1000;
        Word(Sf(is64) | (subtract ? 1u << 30 : 0) | (flags ? 1u << 29 : 0) | 0x1100_0000 | (shifted ? 1u << 22 : 0) |
             ((uint)(shifted ? value >> 12 : value) << 10) | R(rn, 5) | R(rd, 0));
    }

    public void Adc(bool is64, int rd, int rn, int rm) => Word(Sf(is64) | 0x1A00_0000 | R(rm, 16) | R(rn, 5) | R(rd, 0));

    public void Sbc(bool is64, int rd, int rn, int rm) => Word(Sf(is64) | 0x5A00_0000 | R(rm, 16) | R(rn, 5) | R(rd, 0));

    public void Adcs(bool is64, int rd, int rn, int rm) => Word(Sf(is64) | 0x3A00_0000 | R(rm, 16) | R(rn, 5) | R(rd, 0));

    public void Sbcs(bool is64, int rd, int rn, int rm) => Word(Sf(is64) | 0x7A00_0000 | R(rm, 16) | R(rn, 5) | R(rd, 0));

    public void Madd(bool is64, int rd, int rn, int rm, int ra) =>
        Word(Sf(is64) | 0x1B00_0000 | R(rm, 16) | R(ra, 10) | R(rn, 5) | R(rd, 0));

    public void Msub(bool is64, int rd, int rn, int rm, int ra) =>
        Word(Sf(is64) | 0x1B00_8000 | R(rm, 16) | R(ra, 10) | R(rn, 5) | R(rd, 0));

    public void Smull(int rd, int rn, int rm) => Word(0x9B20_7C00 | R(rm, 16) | R(rn, 5) | R(rd, 0));

    public void Umull(int rd, int rn, int rm) => Word(0x9BA0_7C00 | R(rm, 16) | R(rn, 5) | R(rd, 0));

    public void Smulh(int rd, int rn, int rm) => Word(0x9B40_7C00 | R(rm, 16) | R(rn, 5) | R(rd, 0));

    public void Umulh(int rd, int rn, int rm) => Word(0x9BC0_7C00 | R(rm, 16) | R(rn, 5) | R(rd, 0));

    public void Udiv(bool is64, int rd, int rn, int rm) => TwoSource(is64, 0x0800, rd, rn, rm);

    public void Sdiv(bool is64, int rd, int rn, int rm) => TwoSource(is64, 0x0C00, rd, rn, rm);

    public void ShiftVariable(bool is64, Shift shift, int rd, int rn, int rm) =>
        TwoSource(is64, 0x2000u + ((uint)shift << 10), rd, rn, rm);

    private void TwoSource(bool is64, uint opcode, int rd, int rn, int rm) =>
        Word(Sf(is64) | 0x1AC0_0000 | opcode | R(rm, 16) | R(rn, 5) | R(rd, 0));

    /// <summary>The CRC-32C of 1 to 8 more bytes, without the inversions around it (FEAT_CRC32).</summary>
    public void Crc32c(int log2, int rd, int rn, int rm) => TwoSource(log2 == 3, 0x5000u + ((uint)log2 << 10), rd, rn, rm);

    // Logic, moves and bit fields

    private void Logic(bool is64, uint opcode, bool invert, int rd, int rn, int rm, Shift shift, int amount) =>
        Word(Sf(is64) | (opcode << 29) | 0x0A00_0000 | ((uint)shift << 22) | (invert ? 1u << 21 : 0) | R(rm, 16) |
             ((uint)amount << 10) | R(rn, 5) | R(rd, 0));

    public void And(bool is64, int rd, int rn, int rm, Shift shift = Shift.Lsl, int amount = 0) =>
        Logic(is64, 0, false, rd, rn, rm, shift, amount);

    public void Bic(bool is64, int rd, int rn, int rm) => Logic(is64, 0, true, rd, rn, rm, Shift.Lsl, 0);

    public void Orr(bool is64, int rd, int rn, int rm, Shift shift = Shift.Lsl, int amount = 0) =>
        Logic(is64, 1, false, rd, rn, rm, shift, amount);

    public void Eor(bool is64, int rd, int rn, int rm, Shift shift = Shift.Lsl, int amount = 0) =>
        Logic(is64, 2, false, rd, rn, rm, shift, amount);

    public void Ands(bool is64, int rd, int rn, int rm) => Logic(is64, 3, false, rd, rn, rm, Shift.Lsl, 0);

    public void Mvn(bool is64, int rd, int rm) => Logic(is64, 1, true, rd, Zr, rm, Shift.Lsl, 0);

    public void Mov(bool is64, int rd, int rm) => Orr(is64, rd, Zr, rm);

    /// <summary>AND with the low <paramref name="bits"/> bits set; no flags.</summary>
    public void AndLowBits(bool is64, int rd, int rn, int bits) => Ubfx(is64, rd, rn, 0, bits);

    /// <summary>EOR with 1.</summary>
    public void FlipBit0(int rd, int rn) => Word(0x5200_0000 | R(rn, 5) | R(rd, 0));

    public void MovImmediate(int rd, ulong value)
    {
        var zeroes = 0;
        var ones = 0;
        for (var i = 0; i < 4; i++)
        {
            var part = (ushort)(value >> (i * 16));
            zeroes += part == 0 ? 1 : 0;
            ones += part == 0xFFFF ? 1 : 0;
        }

        var inverted = ones > zeroes;
        var skip = inverted ? (ushort)0xFFFF : (ushort)0;
        var first = true;
        for (var i = 0; i < 4; i++)
        {
            var part = (ushort)(value >> (i * 16));
            if (part == skip)
            {
                continue;
            }

            var opcode = !first ? 0xF280_0000 : inverted ? 0x9280_0000 : 0xD280_0000;
            var payload = first && inverted ? (ushort)~part : part;
            Word(opcode | ((uint)i << 21) | ((uint)payload << 5) | R(rd, 0));
            first = false;
        }

        if (first)
        {
            Word((inverted ? 0x9280_0000 : 0xD280_0000) | R(rd, 0));
        }
    }

    private void Bitfield(bool is64, uint opcode, int rd, int rn, int immr, int imms) =>
        Word(Sf(is64) | opcode | (is64 ? 1u << 22 : 0) | ((uint)immr << 16) | ((uint)imms << 10) | R(rn, 5) | R(rd, 0));

    public void Ubfx(bool is64, int rd, int rn, int lsb, int width) => Bitfield(is64, 0x5300_0000, rd, rn, lsb, lsb + width - 1);

    public void Sbfx(bool is64, int rd, int rn, int lsb, int width) => Bitfield(is64, 0x1300_0000, rd, rn, lsb, lsb + width - 1);

    public void Bfi(bool is64, int rd, int rn, int lsb, int width) =>
        Bitfield(is64, 0x3300_0000, rd, rn, -lsb & (is64 ? 63 : 31), width - 1);

    public void LslImmediate(bool is64, int rd, int rn, int amount)
    {
        var last = is64 ? 63 : 31;
        Bitfield(is64, 0x5300_0000, rd, rn, -amount & last, last - amount);
    }

    public void LsrImmediate(bool is64, int rd, int rn, int amount) => Bitfield(is64, 0x5300_0000, rd, rn, amount, is64 ? 63 : 31);

    public void AsrImmediate(bool is64, int rd, int rn, int amount) => Bitfield(is64, 0x1300_0000, rd, rn, amount, is64 ? 63 : 31);

    public void RorImmediate(bool is64, int rd, int rn, int amount) => Extr(is64, rd, rn, rn, amount);

    public void Extr(bool is64, int rd, int rn, int rm, int lsb) =>
        Word(Sf(is64) | 0x1380_0000 | (is64 ? 1u << 22 : 0) | R(rm, 16) | ((uint)lsb << 10) | R(rn, 5) | R(rd, 0));

    public void Csel(bool is64, int rd, int rn, int rm, Cond condition) =>
        Word(Sf(is64) | 0x1A80_0000 | R(rm, 16) | ((uint)condition << 12) | R(rn, 5) | R(rd, 0));

    public void Cset(int rd, Cond condition) =>
        Word(0x1A80_0400 | R(Zr, 16) | (((uint)condition ^ 1) << 12) | R(Zr, 5) | R(rd, 0));

    public void Clz(bool is64, int rd, int rn) => Word(Sf(is64) | 0x5AC0_1000 | R(rn, 5) | R(rd, 0));

    public void Rbit(bool is64, int rd, int rn) => Word(Sf(is64) | 0x5AC0_0000 | R(rn, 5) | R(rd, 0));

    public void Rev(bool is64, int rd, int rn) => Word((is64 ? 0xDAC0_0C00 : 0x5AC0_0800) | R(rn, 5) | R(rd, 0));

    /// <summary>Counts set bits of X<paramref name="rn"/> through SIMD register <paramref name="scratch"/>.</summary>
    public void PopCount(int rd, int rn, int scratch)
    {
        Word(0x9E67_0000 | R(rn, 5) | R(scratch, 0));
        Word(0x0E20_5800 | R(scratch, 5) | R(scratch, 0));
        Word(0x0E31_B800 | R(scratch, 5) | R(scratch, 0));
        Word(0x1E26_0000 | R(scratch, 5) | R(rd, 0));
    }

    // Flags and barriers

    /// <summary>The virtual counter, in ticks of CNTFRQ_EL0.</summary>
    public void MrsCounter(int rt) => Word(0xD53B_E040 | R(rt, 0));

    public void MrsNzcv(int rt) => Word(0xD53B_4200 | R(rt, 0));

    public void MsrNzcv(int rt) => Word(0xD51B_4200 | R(rt, 0));

    /// <summary>Inverts the carry flag (FEAT_FlagM, every Apple silicon Mac).</summary>
    public void Cfinv() => Word(0xD500_401F);

    /// <summary>Copies one bit of X<paramref name="rn"/> into C, leaving N, Z and V alone.</summary>
    public void BitToCarry(int rn, int bit) => Rmif(rn, (bit - 1) & 63, 0b0010);

    /// <summary>Copies one bit of X<paramref name="rn"/> into V, leaving N, Z and C alone.</summary>
    public void BitToOverflow(int rn, int bit) => Rmif(rn, bit, 0b0001);

    /// <summary>Z = the bit; the other flags stay.</summary>
    public void BitToZero(int rn, int bit) => Rmif(rn, (bit - 2) & 63, 0b0100);

    /// <summary>N = the bit; the other flags stay.</summary>
    public void BitToNegative(int rn, int bit) => Rmif(rn, (bit - 3) & 63, 0b1000);

    private void Rmif(int rn, int rotate, uint mask) => Word(0xBA00_0400 | ((uint)rotate << 15) | R(rn, 5) | mask);

    public void DmbIsh() => Word(DmbIshWord);

    private const uint DmbIshWord = 0xD503_3BBF;

    public const uint NopWord = 0xD503_201F;

    public void Nop() => Word(NopWord);

    // Atomics (FEAT_LSE) with acquire and release. rn is the address. The old value is zero-extended.

    /// <summary>rt = [rn], and [rn] = [rn] operation rs.</summary>
    public void Atomic(AtomicOperation operation, int log2, int rs, int rt, int rn) =>
        Word(0x38E0_0000 | ((uint)log2 << 30) | (uint)operation | R(rs, 16) | R(rn, 5) | R(rt, 0));

    /// <summary>Stores rt if [rn] equals rs; rs receives the old value either way.</summary>
    public void CompareSwap(int log2, int rs, int rt, int rn) =>
        Word(0x08E0_FC00 | ((uint)log2 << 30) | R(rs, 16) | R(rn, 5) | R(rt, 0));

    /// <summary>The same with the register pairs that start at the even numbers rs and rt.</summary>
    public void CompareSwapPair(bool is64, int rs, int rt, int rn) =>
        Word(0x0860_FC00 | (is64 ? 1u << 30 : 0) | R(rs, 16) | R(rn, 5) | R(rt, 0));

    public void DmbIshld() => Word(DmbIshldWord);

    private const uint DmbIshldWord = 0xD503_39BF;

    // Memory. log2 is the access size: 0 byte, 1 half, 2 word, 3 double word. Loads zero-extend.

    public static bool IsScaledOffset(long offset, int log2) =>
        offset >= 0 && (offset & ((1L << log2) - 1)) == 0 && offset >> log2 < 0x1000;

    public static bool IsUnscaledOffset(long offset) => offset is >= -256 and < 256;

    /// <summary>Loads or stores at base plus an offset one of the two tests above accepts.</summary>
    public void LoadStore(bool load, int log2, int rt, int rn, long offset = 0)
    {
        var word = ((uint)log2 << 30) | (load ? 1u << 22 : 0) | R(rn, 5) | R(rt, 0);
        if (IsScaledOffset(offset, log2))
        {
            Word(word | 0x3900_0000 | ((uint)(offset >> log2) << 10));
        }
        else if (IsUnscaledOffset(offset))
        {
            Word(word | 0x3800_0000 | (((uint)offset & 0x1FF) << 12));
        }
        else
        {
            throw new ArgumentOutOfRangeException(nameof(offset));
        }
    }

    /// <summary>ldapur: a load that all later accesses come after. A store before it may still wait. The offset is unscaled.</summary>
    public void LoadAcquire(int log2, int rt, int rn, long offset) => Ordered(0x1940_0000, log2, rt, rn, offset);

    /// <summary>stlur: a store that comes after all earlier accesses. The offset is unscaled.</summary>
    public void StoreRelease(int log2, int rt, int rn, long offset) => Ordered(0x1900_0000, log2, rt, rn, offset);

    /// <summary>
    /// What does the same as a <see cref="LoadAcquire"/> or <see cref="StoreRelease"/> at any address: the access
    /// without an order of its own and the barrier.
    /// </summary>
    public static bool TryWithBarrier(uint ordered, out uint first, out uint second)
    {
        // ldur and stur differ from ldapur and stlur in these bits alone.
        var plain = ordered ^ 0x2100_0000;
        (first, second) = (ordered & 0x3FE0_0C00) switch
        {
            0x1940_0000 => (plain, DmbIshldWord),
            0x1900_0000 => (DmbIshWord, plain),
            _ => (0u, 0u),
        };
        return first != 0;
    }

    private void Ordered(uint opcode, int log2, int rt, int rn, long offset)
    {
        if (!IsUnscaledOffset(offset))
        {
            throw new ArgumentOutOfRangeException(nameof(offset));
        }

        Word(opcode | ((uint)log2 << 30) | (((uint)offset & 0x1FF) << 12) | R(rn, 5) | R(rt, 0));
    }

    /// <summary>ldxp: 16 bytes and the claim on them that <see cref="StoreExclusivePairRelease"/> needs.</summary>
    public void LoadExclusivePair(int rt, int rt2, int rn) => Word(0xC87F_0000 | R(rt2, 10) | R(rn, 5) | R(rt, 0));

    /// <summary>
    /// stlxp: stores 16 bytes after all earlier accesses, unless somebody else has written there since the load. Then
    /// <paramref name="failed"/> is 1.
    /// </summary>
    public void StoreExclusivePairRelease(int failed, int rt, int rt2, int rn) =>
        Word(0xC820_8000 | R(failed, 16) | R(rt2, 10) | R(rn, 5) | R(rt, 0));

    /// <summary>str Xt, [Xn, #offset]!  The base is unchanged if the store faults.</summary>
    public void StorePreIndex(int log2, int rt, int rn, int offset) =>
        Word(((uint)log2 << 30) | 0x3800_0C00 | (((uint)offset & 0x1FF) << 12) | R(rn, 5) | R(rt, 0));

    /// <summary>ldr Xt, [Xn], #offset.  The base is unchanged if the load faults.</summary>
    public void LoadPostIndex(int log2, int rt, int rn, int offset) =>
        Word(((uint)log2 << 30) | 0x3840_0400 | (((uint)offset & 0x1FF) << 12) | R(rn, 5) | R(rt, 0));

    public void LoadPair(int rt, int rt2, int rn, int offset) => Pair(0xA940_0000, rt, rt2, rn, offset);

    public void StorePair(int rt, int rt2, int rn, int offset) => Pair(0xA900_0000, rt, rt2, rn, offset);

    public void StorePairPreIndex(int rt, int rt2, int rn, int offset) => Pair(0xA980_0000, rt, rt2, rn, offset);

    public void LoadPairPostIndex(int rt, int rt2, int rn, int offset) => Pair(0xA8C0_0000, rt, rt2, rn, offset);

    private void Pair(uint opcode, int rt, int rt2, int rn, int offset)
    {
        if ((offset & 7) != 0 || offset is < -512 or > 504)
        {
            throw new ArgumentOutOfRangeException(nameof(offset));
        }

        Word(opcode | (((uint)(offset >> 3) & 0x7F) << 15) | R(rt2, 10) | R(rn, 5) | R(rt, 0));
    }

    /// <summary>ANDs with a mask of the low <c>log2(size)</c> bits, for power-of-two table sizes.</summary>
    public void MaskToTable(int rd, int rn, int tableSize) => Ubfx(true, rd, rn, 0, BitOperations.Log2((uint)tableSize));
}
