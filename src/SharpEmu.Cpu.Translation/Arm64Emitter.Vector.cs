// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Cpu.Translation;

/// <summary>Three-register NEON operations: bits 29 (U) and 23-22 (size) and 15-11 (opcode) of the encoding.</summary>
/// <remarks>Integer operations take an element size on top; the others have it in the value.</remarks>
internal enum Neon3 : uint
{
    // Integer, element size added by the caller.
    Add = 0x0E20_8400,
    Sub = 0x2E20_8400,
    AddPairwise = 0x0E20_BC00,
    AddSaturateSigned = 0x0E20_0C00,
    AddSaturateUnsigned = 0x2E20_0C00,
    SubSaturateSigned = 0x0E20_2C00,
    SubSaturateUnsigned = 0x2E20_2C00,
    Multiply = 0x0E20_9C00,
    Equal = 0x2E20_8C00,
    GreaterSigned = 0x0E20_3400,
    GreaterUnsigned = 0x2E20_3400,
    GreaterEqualUnsigned = 0x2E20_3C00,
    MaxSigned = 0x0E20_6400,
    MaxUnsigned = 0x2E20_6400,
    MinSigned = 0x0E20_6C00,
    MinUnsigned = 0x2E20_6C00,
    AverageUnsigned = 0x2E20_1400,
    ShiftSigned = 0x0E20_4400,
    ShiftUnsigned = 0x2E20_4400,
    AbsoluteDifferenceUnsigned = 0x2E20_7400,
    MaxUnsignedPairwise = 0x2E20_A400,

    // Bitwise.
    And = 0x0E20_1C00,
    AndNot = 0x0E60_1C00,
    Or = 0x0EA0_1C00,
    OrNot = 0x0EE0_1C00,
    Xor = 0x2E20_1C00,

    /// <summary>rd = (rn and rd) or (rm and not rd)</summary>
    Select = 0x2E60_1C00,

    /// <summary>rd = (rn and rm) or (rd and not rm)</summary>
    InsertTrue = 0x2EA0_1C00,

    // Floating point: size 0 is single, size 1 is double precision.
    FloatAdd = 0x0E20_D400,
    FloatSub = 0x0EA0_D400,
    FloatMultiply = 0x2E20_DC00,
    FloatDivide = 0x2E20_FC00,
    FloatMax = 0x0E20_F400,
    FloatMin = 0x0EA0_F400,
    FloatAddPairwise = 0x2E20_D400,
    FloatEqual = 0x0E20_E400,
    FloatGreaterEqual = 0x2E20_E400,
    FloatGreater = 0x2EA0_E400,
    FloatMultiplyAdd = 0x0E20_CC00,
    FloatMultiplySubtract = 0x0EA0_CC00,
}

/// <summary>Two-register NEON operations; the element size is added by the caller where there is one.</summary>
internal enum Neon2 : uint
{
    Reverse64 = 0x0E20_0800,
    Reverse32 = 0x2E20_0800,
    Reverse16 = 0x0E20_1800,
    PairLongSigned = 0x0E20_2800,
    PairLongUnsigned = 0x2E20_2800,
    LessThanZero = 0x0E20_A800,
    GreaterThanZero = 0x0E20_8800,
    EqualZero = 0x0E20_9800,
    Absolute = 0x0E20_B800,
    Negate = 0x2E20_B800,
    Not = 0x2E20_5800,
    Narrow = 0x0E21_2800,
    NarrowSaturateSigned = 0x0E21_4800,
    NarrowSaturateUnsigned = 0x2E21_4800,
    NarrowSaturateToUnsigned = 0x2E21_2800,
    ShiftLeftLongBySize = 0x2E21_3800,

    FloatSquareRoot = 0x2EA1_F800,
    FloatNegate = 0x2EA0_F800,
    RoundNearest = 0x0E21_8800,
    RoundDown = 0x0E21_9800,
    RoundUp = 0x0EA1_8800,
    RoundToZero = 0x0EA1_9800,
    RoundCurrentExact = 0x2E21_9800,
    RoundCurrent = 0x2EA1_9800,

    /// <summary>To a whole number that fits int32; anything else becomes -2^31, as on x86.</summary>
    RoundToInt32TowardZero = 0x0E21_E800,
    RoundToInt32Current = 0x2E21_E800,
    FloatToSigned = 0x0EA1_B800,
    SignedToFloat = 0x0E21_D800,
    FloatWiden = 0x0E21_7800,
    FloatNarrow = 0x0E21_6800,
}

/// <summary>NEON operations with two narrow sources and a wide result.</summary>
internal enum NeonLong : uint
{
    MultiplySigned = 0x0E20_C000,
    MultiplyUnsigned = 0x2E20_C000,
    MultiplyPolynomial = 0x0E20_E000,
    AbsoluteDifference = 0x2E20_7000,
    AbsoluteDifferenceAccumulate = 0x2E20_5000,
}

/// <summary>The three functions of SHA-1's rounds.</summary>
internal enum Sha1Function : uint
{
    Choose = 0x5E00_0000,
    Parity = 0x5E00_1000,
    Majority = 0x5E00_2000,
}

/// <summary>NEON shifts by a constant.</summary>
internal enum NeonShift : uint
{
    RightSigned = 0x0F00_0400,
    RightUnsigned = 0x2F00_0400,
    RightUnsignedAccumulate = 0x2F00_1400,
    Left = 0x0F00_5400,
    LeftLongSigned = 0x0F00_A400,
    LeftLongUnsigned = 0x2F00_A400,
    RightNarrow = 0x0F00_8400,
    RightNarrowRounded = 0x0F00_8C00,
}

internal enum NeonPermute : uint
{
    UnzipEven = 0x0E00_1800,
    TransposeEven = 0x0E00_2800,
    ZipLow = 0x0E00_3800,
    UnzipOdd = 0x0E00_5800,
    TransposeOdd = 0x0E00_6800,
    ZipHigh = 0x0E00_7800,
}

/// <summary>Scalar floating point with two sources.</summary>
internal enum Scalar2 : uint
{
    Multiply = 0x1E20_0800,
    Divide = 0x1E20_1800,
    Add = 0x1E20_2800,
    Sub = 0x1E20_3800,
    Max = 0x1E20_4800,
    Min = 0x1E20_5800,
}

/// <summary>Scalar floating point with one source.</summary>
internal enum Scalar1 : uint
{
    Move = 0x1E20_4000,
    Negate = 0x1E21_4000,
    SquareRoot = 0x1E21_C000,
    ToSingle = 0x1E22_4000,
    ToDouble = 0x1E22_C000,
    RoundNearest = 0x1E24_4000,
    RoundUp = 0x1E24_C000,
    RoundDown = 0x1E25_4000,
    RoundToZero = 0x1E25_C000,
    RoundCurrentExact = 0x1E27_4000,
    RoundCurrent = 0x1E27_C000,
    RoundToInt32TowardZero = 0x1E28_4000,
    RoundToInt32Current = 0x1E28_C000,
    RoundToInt64TowardZero = 0x1E29_4000,
    RoundToInt64Current = 0x1E29_C000,
}

/// <summary>The NEON part. All vector operations here work on 16 bytes unless they say otherwise.</summary>
internal sealed partial class Arm64Emitter
{
    private const uint Q = 1u << 30;

    private readonly List<(Label Label, UInt128 Value)> _literals = [];

    public void Vector(Neon3 operation, int size, int rd, int rn, int rm) =>
        Word((uint)operation | Q | ((uint)size << 22) | R(rm, 16) | R(rn, 5) | R(rd, 0));

    public void Bitwise(Neon3 operation, int rd, int rn, int rm) => Vector(operation, 0, rd, rn, rm);

    public void Vector(Neon2 operation, int size, int rd, int rn) =>
        Word((uint)operation | Q | ((uint)size << 22) | R(rn, 5) | R(rd, 0));

    /// <summary>
    /// A narrowing or widening operation. <paramref name="high"/> uses the upper half of the narrow side;
    /// a narrowing one without it clears that half.
    /// </summary>
    public void Resize(Neon2 operation, bool high, int size, int rd, int rn) =>
        Word((uint)operation | (high ? Q : 0) | ((uint)size << 22) | R(rn, 5) | R(rd, 0));

    /// <summary>Multiplies the lower or upper halves; <paramref name="size"/> is that of the sources.</summary>
    public void Long(NeonLong operation, bool high, int size, int rd, int rn, int rm) =>
        Word((uint)operation | (high ? Q : 0) | ((uint)size << 22) | R(rm, 16) | R(rn, 5) | R(rd, 0));

    public void Permute(NeonPermute operation, int size, int rd, int rn, int rm) =>
        Word((uint)operation | Q | ((uint)size << 22) | R(rm, 16) | R(rn, 5) | R(rd, 0));

    /// <summary>Shifts every element right by 1 to its width.</summary>
    public void ShiftRight(NeonShift operation, int size, int rd, int rn, int amount) =>
        Word((uint)operation | Q | ((uint)((16 << size) - amount) << 16) | R(rn, 5) | R(rd, 0));

    /// <summary>Shifts every element left by 0 to its width less one.</summary>
    public void ShiftLeft(int size, int rd, int rn, int amount) =>
        Word((uint)NeonShift.Left | Q | ((uint)((8 << size) + amount) << 16) | R(rn, 5) | R(rd, 0));

    /// <summary>Widens the lower or upper half; <paramref name="size"/> is that of the source.</summary>
    public void Extend(bool signed, bool high, int size, int rd, int rn) =>
        Word((uint)(signed ? NeonShift.LeftLongSigned : NeonShift.LeftLongUnsigned) | (high ? Q : 0) |
             ((uint)(8 << size) << 16) | R(rn, 5) | R(rd, 0));

    /// <summary>Shifts right and keeps the lower half; <paramref name="size"/> is that of the result.</summary>
    public void ShiftRightNarrow(bool rounded, bool high, int size, int rd, int rn, int amount) =>
        Word((uint)(rounded ? NeonShift.RightNarrowRounded : NeonShift.RightNarrow) | (high ? Q : 0) |
             ((uint)((16 << size) - amount) << 16) | R(rn, 5) | R(rd, 0));

    /// <summary>Bytes <paramref name="first"/> to first+15 of rn followed by rm.</summary>
    public void ExtractBytes(int rd, int rn, int rm, int first) =>
        Word(0x6E00_0000 | R(rm, 16) | ((uint)first << 11) | R(rn, 5) | R(rd, 0));

    /// <summary>Looks bytes up in one register or in rn and the one behind it; others become zero.</summary>
    public void TableLookup(bool two, int rd, int rn, int rm) =>
        Word(0x4E00_0000 | R(rm, 16) | (two ? 1u << 13 : 0) | R(rn, 5) | R(rd, 0));

    private static uint Element(int size, int index) => ((uint)(index << (size + 1)) | (1u << size)) << 16;

    public void DuplicateElement(int size, int rd, int rn, int index) =>
        Word(0x4E00_0400 | Element(size, index) | R(rn, 5) | R(rd, 0));

    public void DuplicateGeneral(int size, int rd, int rn) => Word(0x4E00_0C00 | Element(size, 0) | R(rn, 5) | R(rd, 0));

    /// <summary>fmov: a double word, or a word and what it has been extended from, into a vector register, whose other bits become zero.</summary>
    public void MoveFromGeneral(int log2, int rd, int rn) => Word((log2 == 3 ? 0x9E67_0000u : 0x1E27_0000) | R(rn, 5) | R(rd, 0));

    /// <summary>Zero-extends an element into a general register.</summary>
    public void MoveToGeneral(int size, int rd, int rn, int index) =>
        Word(0x0E00_3C00 | (size == 3 ? Q : 0) | Element(size, index) | R(rn, 5) | R(rd, 0));

    public void InsertGeneral(int size, int rd, int index, int rn) =>
        Word(0x4E00_1C00 | Element(size, index) | R(rn, 5) | R(rd, 0));

    public void InsertElement(int size, int rd, int index, int rn, int from) =>
        Word(0x6E00_0400 | Element(size, index) | ((uint)(from << size) << 11) | R(rn, 5) | R(rd, 0));

    public void MoveVector(int rd, int rn) => Bitwise(Neon3.Or, rd, rn, rn);

    public void ZeroVector(int rd) => Word(0x6F00_E400 | R(rd, 0));

    /// <summary>Every element of 1, 2 or 4 bytes gets the 8-bit value.</summary>
    public void MoveVectorImmediate(int size, int rd, int value)
    {
        var mode = size switch { 0 => 0xE400u, 1 => 0x8400u, 2 => 0x0400u, _ => throw new ArgumentOutOfRangeException(nameof(size)) };
        Word(0x4F00_0000 | mode | ((uint)value >> 5 << 16) | (((uint)value & 31) << 5) | R(rd, 0));
    }

    /// <summary>1.0 in every element.</summary>
    public void OneVector(bool isDouble, int rd) => Word((isDouble ? 0x6F03_F600u : 0x4F03_F600u) | R(rd, 0));

    public void SumWords(int rd, int rn) => Word(0x4EB1_B800 | R(rn, 5) | R(rd, 0));

    public void MinAcrossWords(int rd, int rn) => Word(0x6EB1_A800 | R(rn, 5) | R(rd, 0));

    public void MaxAcrossWords(int rd, int rn) => Word(0x6EB0_A800 | R(rn, 5) | R(rd, 0));

    // Scalar floating point.

    private static uint Precision(bool isDouble) => isDouble ? 1u << 22 : 0;

    public void Scalar(Scalar2 operation, bool isDouble, int rd, int rn, int rm) =>
        Word((uint)operation | Precision(isDouble) | R(rm, 16) | R(rn, 5) | R(rd, 0));

    /// <param name="operation">What to do.</param>
    /// <param name="isDouble">The precision of the source.</param>
    /// <param name="rd">The result.</param>
    /// <param name="rn">The source.</param>
    public void Scalar(Scalar1 operation, bool isDouble, int rd, int rn) =>
        Word((uint)operation | Precision(isDouble) | R(rn, 5) | R(rd, 0));

    /// <summary>rd = (negateSum ? -1 : 1) * (ra + (negateProduct ? -1 : 1) * rn * rm) in the encoding's terms.</summary>
    public void MultiplyAdd(bool isDouble, bool o1, bool o0, int rd, int rn, int rm, int ra) =>
        Word(0x1F00_0000 | Precision(isDouble) | (o1 ? 1u << 21 : 0) | (o0 ? 1u << 15 : 0) | R(rm, 16) | R(ra, 10) | R(rn, 5) | R(rd, 0));

    /// <summary><paramref name="signaling"/> also raises the invalid flag for quiet NaNs.</summary>
    public void CompareScalar(bool isDouble, bool signaling, int rn, int rm) =>
        Word(0x1E20_2000 | Precision(isDouble) | (signaling ? 0x10u : 0) | R(rm, 16) | R(rn, 5));

    /// <summary>Turns the flags of a floating-point compare into x86's, with CF inverted as everywhere here.</summary>
    public void AxFlag() => Word(0xD500_405F);

    public void SignedToScalar(bool from64, bool isDouble, int rd, int rn) =>
        Word(Sf(from64) | 0x1E22_0000 | Precision(isDouble) | R(rn, 5) | R(rd, 0));

    public void ScalarToSigned(bool to64, bool isDouble, int rd, int rn) =>
        Word(Sf(to64) | 0x1E38_0000 | Precision(isDouble) | R(rn, 5) | R(rd, 0));

    /// <summary>Copies the general register into the lowest 4 or 8 bytes and clears the rest.</summary>
    public void GeneralToScalar(bool is64, int rd, int rn) =>
        Word((is64 ? 0x9E67_0000u : 0x1E27_0000u) | R(rn, 5) | R(rd, 0));

    public void ScalarToGeneral(bool is64, int rd, int rn) =>
        Word((is64 ? 0x9E66_0000u : 0x1E26_0000u) | R(rn, 5) | R(rd, 0));

    public void MrsFpcr(int rt) => Word(0xD53B_4400 | R(rt, 0));

    public void MsrFpcr(int rt) => Word(0xD51B_4400 | R(rt, 0));

    public void MrsFpsr(int rt) => Word(0xD53B_4420 | R(rt, 0));

    public void MsrFpsr(int rt) => Word(0xD51B_4420 | R(rt, 0));

    // Cryptography.

    public void AesEncrypt(int rd, int rn) => Word(0x4E28_4800 | R(rn, 5) | R(rd, 0));

    public void AesDecrypt(int rd, int rn) => Word(0x4E28_5800 | R(rn, 5) | R(rd, 0));

    public void AesMixColumns(int rd, int rn) => Word(0x4E28_6800 | R(rn, 5) | R(rd, 0));

    public void AesInverseMixColumns(int rd, int rn) => Word(0x4E28_7800 | R(rn, 5) | R(rd, 0));

    /// <summary>Four rounds: rd holds A to D from the lowest element up, rn holds E and rm words plus constants.</summary>
    public void Sha1Rounds(Sha1Function function, int rd, int rn, int rm) => Word((uint)function | R(rm, 16) | R(rn, 5) | R(rd, 0));

    public void Sha256Schedule0(int rd, int rn) => Word(0x5E28_2800 | R(rn, 5) | R(rd, 0));

    public void Sha256Schedule1(int rd, int rn, int rm) => Word(0x5E00_6000 | R(rm, 16) | R(rn, 5) | R(rd, 0));

    // Vector memory. log2 is 0 to 4 for 1 to 16 bytes; loads clear the rest of the register.

    public void LoadStoreVector(bool load, int log2, int rt, int rn, long offset = 0)
    {
        var word = 0x3C00_0000 | ((uint)(log2 & 3) << 30) | (log2 == 4 ? 1u << 23 : 0) | (load ? 1u << 22 : 0) | R(rn, 5) | R(rt, 0);
        if (IsScaledOffset(offset, log2))
        {
            Word(word | 0x0100_0000 | ((uint)(offset >> log2) << 10));
        }
        else if (IsUnscaledOffset(offset))
        {
            Word(word | (((uint)offset & 0x1FF) << 12));
        }
        else
        {
            throw new ArgumentOutOfRangeException(nameof(offset));
        }
    }

    public static bool IsVectorPairOffset(long offset) => (offset & 15) == 0 && offset is >= -1024 and <= 1008;

    /// <summary>Loads or stores two whole vector registers.</summary>
    public void LoadStoreVectorPair(bool load, int rt, int rt2, int rn, long offset = 0)
    {
        if (!IsVectorPairOffset(offset))
        {
            throw new ArgumentOutOfRangeException(nameof(offset));
        }

        Word(0xAD00_0000 | (load ? 1u << 22 : 0) | (((uint)(offset >> 4) & 0x7F) << 15) | R(rt2, 10) | R(rn, 5) | R(rt, 0));
    }

    /// <summary>Loads or stores the low halves of two vector registers.</summary>
    public void LoadStoreDoublePair(bool load, int rt, int rt2, int rn, int offset)
    {
        if ((offset & 7) != 0 || offset is < -512 or > 504)
        {
            throw new ArgumentOutOfRangeException(nameof(offset));
        }

        Word(0x6D00_0000 | (load ? 1u << 22 : 0) | (((uint)(offset >> 3) & 0x7F) << 15) | R(rt2, 10) | R(rn, 5) | R(rt, 0));
    }

    /// <summary>Loads or stores one element; a load keeps the other ones.</summary>
    public void LoadStoreElement(bool load, int size, int rt, int index, int rn)
    {
        var position = index << size;
        var opcode = size switch { 0 => 0u, 1 => 2u, _ => 4u };
        var low = size == 3 ? 1u : (uint)position & 3;
        var select = size == 3 ? 0 : ((uint)position >> 2) & 1;
        Word(0x0D00_0000 | (load ? 1u << 22 : 0) | ((uint)position >> 3 << 30) | (opcode << 13) | (select << 12) | (low << 10) |
             R(rn, 5) | R(rt, 0));
    }

    /// <summary>Loads one element into all of them.</summary>
    public void LoadAndDuplicate(int size, int rt, int rn) => Word(0x4D40_C000 | ((uint)size << 10) | R(rn, 5) | R(rt, 0));

    /// <summary>Loads a 16-byte constant that is placed behind the code.</summary>
    public void LoadConstant(int rt, UInt128 value)
    {
        var known = _literals.FindIndex(l => l.Value == value);
        if (known < 0)
        {
            known = _literals.Count;
            _literals.Add((new Label(), value));
        }

        Branch(0x9C00_0000 | R(rt, 0), _literals[known].Label);
    }

    /// <summary>Emits the constants. Call once, behind the last instruction.</summary>
    public void PlaceConstants()
    {
        foreach (var (label, value) in _literals)
        {
            Bind(label);
            for (var i = 0; i < 4; i++)
            {
                Word((uint)(value >> (i * 32)));
            }
        }

        _literals.Clear();
    }
}
