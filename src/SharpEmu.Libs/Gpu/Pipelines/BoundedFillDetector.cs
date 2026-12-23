// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;

namespace SharpEmu.Libs.Gpu.Pipelines;

public enum FillWordSource
{
    UserData,
    BufferResource,
    Pointer,
    IndirectPointer,
}

public readonly record struct FillWord(FillWordSource Source, uint Register, int PointerOffset, int Offset);

public sealed record BoundedFill(
    uint GroupScalarRegister,
    FillWord Count,
    FillWord? Start,
    uint? ConstantValue,
    FillWord? Value,
    FillWord[] Destination,
    bool Formatted,
    FillWord[]? Pattern = null,
    FillWord? PatternLength = null);

/// <summary>
/// A dispatch that stores <c>dst[i] = src[f(i)]</c> for every global thread index <c>i</c>
/// below <see cref="Count"/>: <c>f(i) = i % Modulus</c>, or <c>i &amp; Modulus</c> when
/// <see cref="MaskIndex"/> is set (the word then holds the mask).
/// </summary>
public sealed record BoundedCopy(
    uint GroupScalarRegister,
    FillWord Count,
    FillWord Modulus,
    FillWord[] Source,
    FillWord[] Destination,
    bool MaskIndex = false);

public static class BoundedFillDetector
{
    private static readonly string[] ModuloCopyOpcodes =
    [
        "VLshlAddU32", "SBufferLoadDword", "VCmpxGtU32", "SCbranchExecz", "SBufferLoadDword",
        "VCvtF32U32", "SCmpLgU32", "SCselectB64", "VRcpIflagF32", "VMulF32", "VCvtU32F32", "VMadU64U32", "VCmpNeU32", "VSubI32",
        "VCndmaskB32", "VMulHiU32", "VSubI32", "VAddI32", "VCndmaskB32", "VMulHiU32", "VMulLoU32", "VSubI32", "VCmpGeU32",
        "VCmpLeU32", "SAndB64", "VAddcU32", "VAddCoCiU32", "VCndmaskB32", "VMulLoU32", "VSubI32",
        "BufferLoadFormatX", "BufferStoreFormatX", "SEndpgm",
    ];

    private const ulong DemonsSoulsPatternCopyShader = 0xEB7456322124ECC7UL;
    private const uint PatternCopyGroupRegister = 12;
    private const uint PatternCopyParameters = 8;

    // The structural matchers run first; upstream's hash-keyed Demon's Souls pattern copy only
    // answers for a program neither of them recognizes.
    public static BoundedCopy? DetectCopy(Gen5ShaderProgram program, ulong hash = 0) =>
        DetectCopy(program, hash, ReciprocalRemainderEnabled);

    internal static BoundedCopy? DetectCopy(Gen5ShaderProgram program, ulong hash, bool reciprocalRemainder) =>
        DetectModuloCopy(program) ?? DetectIndexedCopy(program, hash, reciprocalRemainder) ?? DetectPatternCopy(hash);

    // SHARPEMU_BOUNDED_COPY_RECIPROCAL_REMAINDER=0 stops recognising a copy whose source index
    // is the global thread index modulo a scalar computed with the reciprocal expansion
    // (MatchReciprocalRemainder); such a kernel then runs as the dispatch it is.
    private static readonly bool ReciprocalRemainderEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_BOUNDED_COPY_RECIPROCAL_REMAINDER") != "0";

    private static BoundedCopy? DetectPatternCopy(ulong hash)
    {
        if (hash != DemonsSoulsPatternCopyShader)
        {
            return null;
        }

        static FillWord UserWord(uint register) => new(FillWordSource.UserData, register, 0, 0);
        return new BoundedCopy(
            PatternCopyGroupRegister,
            new FillWord(FillWordSource.BufferResource, PatternCopyParameters, 0, 0),
            new FillWord(FillWordSource.BufferResource, PatternCopyParameters, 0, sizeof(uint)),
            [.. Enumerable.Range(0, 4).Select(word => UserWord((uint)word))],
            [.. Enumerable.Range(4, 4).Select(word => UserWord((uint)word))]);
    }

    private static BoundedCopy? DetectModuloCopy(Gen5ShaderProgram program)
    {
        var instructions = ShaderOpcodePattern.Match(program.Instructions, ModuloCopyOpcodes, ignoreMarkers: true);
        if (instructions is null)
        {
            return null;
        }

        var countLoad = instructions[1];
        var modulusLoad = instructions[4];
        if (instructions[0].Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } index] ||
            instructions[0].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } group, { Kind: Gen5OperandKind.EncodedConstant, Value: Shift64 },
                { Kind: Gen5OperandKind.VectorRegister, Value: ThreadIndexRegister }] ||
            countLoad.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } count] ||
            modulusLoad.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } modulus] ||
            countLoad.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } constants, _] ||
            modulusLoad.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } modulusConstants, _] ||
            modulusConstants.Value != constants.Value ||
            instructions[2].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } limit, { Kind: Gen5OperandKind.VectorRegister } compared] ||
            limit.Value != count.Value || compared.Value != index.Value ||
            instructions[5].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } converted] || converted.Value != modulus.Value ||
            instructions[6].Sources is not [{ Kind: Gen5OperandKind.EncodedConstant, Value: ZeroConstant }, { Kind: Gen5OperandKind.ScalarRegister } tested] ||
            tested.Value != modulus.Value)
        {
            return null;
        }

        foreach (var at in new[] { 11, 20, 23, 28 })
        {
            if (instructions[at].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } multiplier, ..] || multiplier.Value != modulus.Value)
            {
                return null;
            }
        }

        var load = instructions[30];
        var store = instructions[31];
        if (instructions[29].Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } remainder] ||
            instructions[29].Sources is not [{ Kind: Gen5OperandKind.VectorRegister } dividend, { Kind: Gen5OperandKind.VectorRegister }] ||
            dividend.Value != index.Value ||
            load.Control is not Gen5BufferMemoryControl { DwordCount: 1, OffsetBytes: 0, IndexEnabled: true, OffsetEnabled: false, Typed: false } loadControl ||
            store.Control is not Gen5BufferMemoryControl { DwordCount: 1, OffsetBytes: 0, IndexEnabled: true, OffsetEnabled: false, Typed: false } storeControl ||
            load.Sources is not [_, _, { Kind: Gen5OperandKind.EncodedConstant, Value: ZeroConstant }] ||
            store.Sources is not [_, _, { Kind: Gen5OperandKind.EncodedConstant, Value: ZeroConstant }] ||
            loadControl.VectorAddress != remainder.Value || storeControl.VectorAddress != index.Value ||
            storeControl.VectorData != loadControl.VectorData)
        {
            return null;
        }

        var branch = instructions[3];
        if (branch.Pc + sizeof(uint) + (uint)((short)(branch.Words[0] & 0xFFFF) * sizeof(uint)) != instructions[^1].Pc)
        {
            return null;
        }

        var resourceRegisters = Enumerable.Range(0, 4)
            .SelectMany(word => new[] { loadControl.ScalarResource + (uint)word, storeControl.ScalarResource + (uint)word });
        var constantRegisters = Enumerable.Range(0, 4).Select(word => constants.Value + (uint)word);
        if (resourceRegisters.Any(WrittenScalars(instructions, instructions.Length).Contains) ||
            constantRegisters.Any(WrittenScalars(instructions, 4).Contains) ||
            WrittenScalars(instructions[5..29], 24).Contains(modulus.Value) ||
            countLoad.Control is not Gen5ScalarMemoryControl { DynamicOffsetRegister: null, ImmediateOffsetBytes: >= 0 } countControl ||
            modulusLoad.Control is not Gen5ScalarMemoryControl { DynamicOffsetRegister: null, ImmediateOffsetBytes: >= 0 } modulusControl)
        {
            return null;
        }

        FillWord User(uint register) => new(FillWordSource.UserData, register, 0, 0);
        return new BoundedCopy(
            group.Value,
            new FillWord(FillWordSource.BufferResource, constants.Value, 0, countControl.ImmediateOffsetBytes),
            new FillWord(FillWordSource.BufferResource, constants.Value, 0, modulusControl.ImmediateOffsetBytes),
            [.. Enumerable.Range(0, 4).Select(word => User(loadControl.ScalarResource + (uint)word))],
            [.. Enumerable.Range(0, 4).Select(word => User(storeControl.ScalarResource + (uint)word))]);
    }

    // A copy whose source index is the global thread index ANDed with a scalar (Demon's Souls
    // copies and fills render-target memory with it, 0xDC18751CB6791EF9), or taken modulo a
    // scalar through the reciprocal expansion of an unsigned remainder (MatchReciprocalRemainder;
    // Demon's Souls v01.005 0x81BB2B1B9C751ECA rewrites a table of buffer descriptors with it).
    // The match follows the data rather than an opcode list, and proves the kernel's only
    // memory side effect is one store, at the global thread index, of the one value loaded at
    // the masked or reduced index, under an exec mask of index < count that branches straight
    // to the end.
    private static BoundedCopy? DetectIndexedCopy(Gen5ShaderProgram program, ulong hash, bool reciprocalRemainder)
    {
        var instructions = program.Instructions;
        if (instructions.Count == 0 || instructions[^1].Opcode != "SEndpgm")
        {
            return null;
        }

        var scalars = new Dictionary<uint, FillWord?>();
        var vectors = new Dictionary<uint, VectorValue>();
        uint? group = null;
        FillWord? count = null;
        FillWord? mask = null;
        FillWord? sourceIndex = null;
        var maskIndex = false;
        FillWord[]? source = null;
        string? loadOpcode = null;
        BoundedCopy? copy = null;
        var endPc = instructions[^1].Pc;
        for (var index = 0; index < instructions.Count - 1; index++)
        {
            var instruction = instructions[index];
            switch (instruction.Opcode)
            {
                case "SWaitcnt" or "STtraceData" or "SInstPrefetch":
                    break;
                case "SMovB32" when instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: MarkerRegister }]:
                    break;
                case "VLshlAddU32":
                    if (group is not null ||
                        instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } shifted] ||
                        instruction.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } groupRegister,
                            { Kind: Gen5OperandKind.EncodedConstant, Value: Shift64 }, { Kind: Gen5OperandKind.VectorRegister, Value: ThreadIndexRegister }] ||
                        scalars.ContainsKey(groupRegister.Value) || vectors.ContainsKey(ThreadIndexRegister))
                    {
                        return null;
                    }

                    group = groupRegister.Value;
                    // The workgroup id is not a user-data word: a bound, mask or divisor read
                    // from it before a load replaces it is not one the executor can resolve.
                    scalars[groupRegister.Value] = null;
                    vectors[shifted.Value] = new VectorValue(VectorKind.GlobalIndex);
                    break;
                case "SBufferLoadDword" or "SLoadDword" or "SLoadDwordx2" or "SLoadDwordx4":
                    if (!TryLoad(instruction, scalars))
                    {
                        return null;
                    }

                    break;
                case "VCmpxGtU32":
                    // The exec mask must be index < count before anything touches memory,
                    // and its empty case must skip to the end.
                    if (count is not null || source is not null ||
                        instruction.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } limit, { Kind: Gen5OperandKind.VectorRegister } compared] ||
                        !vectors.TryGetValue(compared.Value, out var comparedValue) || comparedValue.Kind != VectorKind.GlobalIndex ||
                        ReadScalar(scalars, limit.Value) is not { } limitWord ||
                        index + 1 >= instructions.Count || instructions[index + 1].Opcode != "SCbranchExecz")
                    {
                        return null;
                    }

                    var branch = instructions[index + 1];
                    if (branch.Pc + sizeof(uint) + (uint)((short)(branch.Words[0] & 0xFFFF) * sizeof(uint)) != endPc)
                    {
                        return null;
                    }

                    count = limitWord;
                    index++;
                    break;
                case "VAndB32":
                    if (mask is not null ||
                        instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } masked] ||
                        instruction.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } maskRegister, { Kind: Gen5OperandKind.VectorRegister } maskedIndex] ||
                        !vectors.TryGetValue(maskedIndex.Value, out var maskedValue) || maskedValue.Kind != VectorKind.GlobalIndex ||
                        ReadScalar(scalars, maskRegister.Value) is not { } maskWord)
                    {
                        return null;
                    }

                    mask = maskWord;
                    vectors[masked.Value] = new VectorValue(VectorKind.MaskedIndex, Word: maskWord);
                    break;
                case "VCvtF32U32" when reciprocalRemainder && count is not null && source is null:
                {
                    var refusal = MatchReciprocalRemainder(instructions, index, scalars, vectors, out var next);
                    if (refusal is not null)
                    {
                        Diagnostics.DccWriterTrace.Refuse(hash, $"copy remainder at pc=0x{instruction.Pc:X}: {refusal}");
                        return null;
                    }

                    index = next - 1;
                    break;
                }
                case "BufferLoadFormatX" or "BufferLoadDword":
                    if (source is not null || count is null ||
                        instruction.Control is not Gen5BufferMemoryControl { DwordCount: 1, OffsetBytes: 0, IndexEnabled: true, OffsetEnabled: false, Typed: false } load ||
                        instruction.Sources is not [_, _, { Kind: Gen5OperandKind.EncodedConstant, Value: ZeroConstant }] ||
                        !vectors.TryGetValue(load.VectorAddress, out var loadAddress) ||
                        loadAddress.Kind is not (VectorKind.MaskedIndex or VectorKind.RemainderIndex) ||
                        !TryReadDescriptor(scalars, load.ScalarResource, out var loadResource))
                    {
                        return null;
                    }

                    source = loadResource;
                    sourceIndex = loadAddress.Word;
                    maskIndex = loadAddress.Kind == VectorKind.MaskedIndex;
                    loadOpcode = instruction.Opcode;
                    vectors[load.VectorData] = new VectorValue(VectorKind.Loaded);
                    break;
                case "BufferStoreFormatX" or "BufferStoreDword":
                    if (copy is not null || source is null || count is not { } limitCount || group is not { } groupValue || sourceIndex is not { } indexWord ||
                        instruction.Opcode != (loadOpcode == "BufferLoadFormatX" ? "BufferStoreFormatX" : "BufferStoreDword") ||
                        instruction.Control is not Gen5BufferMemoryControl { DwordCount: 1, OffsetBytes: 0, IndexEnabled: true, OffsetEnabled: false, Typed: false } store ||
                        instruction.Sources is not [_, _, { Kind: Gen5OperandKind.EncodedConstant, Value: ZeroConstant }] ||
                        !vectors.TryGetValue(store.VectorAddress, out var storeAddress) || storeAddress.Kind != VectorKind.GlobalIndex ||
                        !vectors.TryGetValue(store.VectorData, out var data) || data.Kind != VectorKind.Loaded ||
                        !TryReadDescriptor(scalars, store.ScalarResource, out var destination))
                    {
                        return null;
                    }

                    copy = new BoundedCopy(groupValue, limitCount, indexWord, source, destination, maskIndex);
                    break;
                default:
                    return null;
            }
        }

        return copy;
    }

    // 0x4F7FFFFE as a float: 4294966784.0, the largest float below 2^32. Scaling the
    // reciprocal by it keeps the first estimate of 2^32 / n at or below the true value.
    private const uint ReciprocalScale = 0x4F7FFFFE;
    private const uint VccLow = 106;
    private const uint VccHigh = 107;
    private const int ReciprocalRemainderLength = 18;

    /// <summary>
    /// Proves that the instructions from <paramref name="start"/> compute <c>i % n</c> for a
    /// global thread index <c>i</c> and a known scalar word <c>n</c>, the expansion LLVM's AMDGPU
    /// backend emits for a 32-bit unsigned remainder by a uniform divisor
    /// (AMDGPULegalizerInfo::legalizeUnsignedDIV_REM32Impl):
    /// <code>
    /// z = cvt_u32(rcp_iflag(cvt_f32(n)) * 0x4F7FFFFE)   first estimate of 2^32 / n, never above it
    /// z = z + mulhi(z, (0 - n) * z)                     one Newton-Raphson step (z read back with readfirstlane)
    /// r = i - mulhi(i, z) * n                           remainder estimate, below 3n
    /// if (r >= n) r = r - n;  if (r >= n) r = r - n     two corrections
    /// </code>
    /// which is exact for every 32-bit <c>i</c> and every <c>n != 0</c> (the executor refuses a
    /// modulus of 0) when the float steps round to nearest, the mode the expansion is generated
    /// for and the only one the translators emit: the program's float mode is not inspected here,
    /// and a reciprocal rounded upward (one ulp above) would make the estimate exceed 2^32 / n and
    /// the remainder wrong, on the emulated GPU and in the read-through alike. Each step is checked operand by operand: the divisor in the remainder,
    /// the corrections and the reciprocal is the one scalar, it is not written in between,
    /// the index is not written, the reciprocal scale is the constant above, the read-back lane
    /// holds a value computed from the divisor alone, and no instruction carries a modifier,
    /// SDWA or DPP word. On success the remainder register is marked
    /// <see cref="VectorKind.RemainderIndex"/> and every other register the sequence wrote is
    /// forgotten. Returns null on success, otherwise the step that was not proven.
    /// </summary>
    private static string? MatchReciprocalRemainder(
        IReadOnlyList<Gen5ShaderInstruction> instructions,
        int start,
        Dictionary<uint, FillWord?> scalars,
        Dictionary<uint, VectorValue> vectors,
        out int next)
    {
        next = start;
        var steps = new Gen5ShaderInstruction[ReciprocalRemainderLength];
        var taken = 0;
        var position = start;
        for (; position < instructions.Count && taken < steps.Length; position++)
        {
            if (instructions[position].Opcode != "SWaitcnt")
            {
                steps[taken++] = instructions[position];
            }
        }

        if (taken != steps.Length)
        {
            return "sequence too short";
        }

        string? Expect(int step, string opcode, Gen5ShaderEncoding encoding, int words) =>
            steps[step].Opcode != opcode ? $"step {step} is {steps[step].Opcode}, not {opcode}"
            : steps[step].Encoding != encoding ? $"step {step} {opcode} has encoding {steps[step].Encoding}"
            : steps[step].Words.Count != words ? $"step {step} {opcode} has {steps[step].Words.Count} words"
            : steps[step].Encoding == Gen5ShaderEncoding.Vop3 &&
              steps[step].Control is not Gen5Vop3Control { AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false, OperandSelect: 0 }
                ? $"step {step} {opcode} has modifiers"
            : null;

        static bool Scalar(Gen5Operand operand, uint register) => operand is { Kind: Gen5OperandKind.ScalarRegister } && operand.Value == register;
        static bool Vector(Gen5Operand operand, uint register) => operand is { Kind: Gen5OperandKind.VectorRegister } && operand.Value == register;
        static bool Pair(IReadOnlyList<Gen5Operand> sources, Func<Gen5Operand, bool> first, Func<Gen5Operand, bool> second) =>
            sources.Count >= 2 && ((first(sources[0]) && second(sources[1])) || (first(sources[1]) && second(sources[0])));

        // z = cvt_u32(rcp_iflag(cvt_f32(n)) * scale), all in one register.
        if (Expect(0, "VCvtF32U32", Gen5ShaderEncoding.Vop1, 1) is { } refusal0)
        {
            return refusal0;
        }

        if (steps[0].Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } estimate] ||
            steps[0].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } divisorOperand])
        {
            return "the reciprocal is not of a scalar";
        }

        var divisor = divisorOperand.Value;
        if (divisor is VccLow or VccHigh || ReadScalar(scalars, divisor) is not { } divisorWord)
        {
            return $"divisor s{divisor} is not a known word";
        }

        if (Expect(1, "SSubI32", Gen5ShaderEncoding.Sop2, 1) is { } refusal1)
        {
            return refusal1;
        }

        if (steps[1].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } negated] ||
            steps[1].Sources is not [{ Kind: Gen5OperandKind.EncodedConstant, Value: ZeroConstant }, var negatedSource] ||
            !Scalar(negatedSource, divisor))
        {
            return "the negated divisor is not 0 - n";
        }

        if ((Expect(2, "VRcpIflagF32", Gen5ShaderEncoding.Vop1, 1) ?? Expect(3, "VMulF32", Gen5ShaderEncoding.Vop2, 2) ??
            Expect(4, "VCvtU32F32", Gen5ShaderEncoding.Vop1, 1)) is { } refusal2)
        {
            return refusal2;
        }

        if (steps[2].Destinations is not [var rcpDestination] || !Vector(rcpDestination, estimate.Value) ||
            steps[2].Sources is not [var rcpSource] || !Vector(rcpSource, estimate.Value) ||
            steps[3].Destinations is not [var scaledDestination] || !Vector(scaledDestination, estimate.Value) ||
            (steps[3].Words[0] & 0x1FF) != 255 ||
            steps[3].Sources is not [{ Kind: Gen5OperandKind.LiteralConstant, Value: ReciprocalScale }, var scaledSource] ||
            !Vector(scaledSource, estimate.Value) ||
            steps[4].Destinations is not [var convertedDestination] || !Vector(convertedDestination, estimate.Value) ||
            steps[4].Sources is not [var convertedSource] || !Vector(convertedSource, estimate.Value))
        {
            return "the estimate is not cvt_u32(rcp(cvt_f32(n)) * 0x4F7FFFFE) in one register";
        }

        // The estimate depends on n alone, so every active lane holds it and readfirstlane
        // reads it; the exec mask is not empty here (the execz branch skipped to the end).
        if ((Expect(5, "VReadfirstlaneB32", Gen5ShaderEncoding.Vop1, 1) ?? Expect(6, "SMulI32", Gen5ShaderEncoding.Sop2, 1) ??
            Expect(7, "SMulHiU32", Gen5ShaderEncoding.Sop2, 1) ?? Expect(8, "VAddI32", Gen5ShaderEncoding.Vop2, 1)) is { } refusal3)
        {
            return refusal3;
        }

        if (steps[5].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } uniform] ||
            steps[5].Sources is not [var readSource] || !Vector(readSource, estimate.Value) ||
            uniform.Value == divisor || uniform.Value == negated.Value)
        {
            return "the estimate is not read back into its own scalar";
        }

        if (steps[6].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } product] ||
            !Pair(steps[6].Sources, operand => Scalar(operand, negated.Value), operand => Scalar(operand, uniform.Value)) ||
            product.Value == uniform.Value || product.Value == divisor ||
            steps[7].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } correction] ||
            !Pair(steps[7].Sources, operand => Scalar(operand, product.Value), operand => Scalar(operand, uniform.Value)) ||
            correction.Value == divisor ||
            steps[8].Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } refined] ||
            steps[8].Sources is not [var addScalar, var addVector] ||
            !Scalar(addScalar, correction.Value) || !Vector(addVector, estimate.Value))
        {
            return "the Newton-Raphson step is not z + mulhi(z, (0 - n) * z)";
        }

        // q = mulhi(i, z); r = i - q * n.
        if ((Expect(9, "VMulHiU32", Gen5ShaderEncoding.Vop3, 2) ?? Expect(10, "VMulLoU32", Gen5ShaderEncoding.Vop3, 2) ??
            Expect(11, "VSubI32", Gen5ShaderEncoding.Vop2, 1)) is { } refusal4)
        {
            return refusal4;
        }

        if (steps[9].Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } quotient] ||
            steps[9].Sources is not [var quotientLeft, var quotientRight, ..] ||
            !Pair([quotientLeft, quotientRight], operand => Vector(operand, refined.Value), operand => operand.Kind == Gen5OperandKind.VectorRegister))
        {
            return "the quotient is not mulhi(i, z)";
        }

        var dividend = Vector(quotientLeft, refined.Value) && !Vector(quotientRight, refined.Value) ? quotientRight.Value
            : Vector(quotientRight, refined.Value) && !Vector(quotientLeft, refined.Value) ? quotientLeft.Value
            : uint.MaxValue;
        if (dividend == uint.MaxValue || !vectors.TryGetValue(dividend, out var dividendValue) || dividendValue.Kind != VectorKind.GlobalIndex)
        {
            return "the dividend is not the global thread index";
        }

        if (steps[10].Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } multiple] ||
            steps[10].Sources is not [var multipleLeft, var multipleRight, ..] ||
            !Pair([multipleLeft, multipleRight], operand => Scalar(operand, divisor), operand => Vector(operand, quotient.Value)) ||
            steps[11].Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } remainder] ||
            steps[11].Sources is not [var minuend, var subtrahend] ||
            !Vector(minuend, dividend) || !Vector(subtrahend, multiple.Value))
        {
            return "the remainder estimate is not i - q * n";
        }

        // Two corrections: vcc = n <= r; t = r - n; r = vcc ? t : r.
        var current = remainder.Value;
        for (var round = 0; round < 2; round++)
        {
            var at = 12 + round * 3;
            if ((Expect(at, "VCmpLeU32", Gen5ShaderEncoding.Vopc, 1) ?? Expect(at + 1, "VSubrevI32", Gen5ShaderEncoding.Vop2, 1) ??
                Expect(at + 2, "VCndmaskB32", Gen5ShaderEncoding.Vop2, 1)) is { } refusal5)
            {
                return refusal5;
            }

            if (steps[at].Destinations.Count != 0 ||
                steps[at].Sources is not [var limit, var tested] || !Scalar(limit, divisor) || !Vector(tested, current) ||
                steps[at + 1].Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } reduced] || reduced.Value == current ||
                steps[at + 1].Sources is not [var reducedBy, var reducedFrom] || !Scalar(reducedBy, divisor) || !Vector(reducedFrom, current) ||
                steps[at + 2].Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } selected] ||
                steps[at + 2].Sources is not [var kept, var taken2] || !Vector(kept, current) || !Vector(taken2, reduced.Value))
            {
                return $"correction {round + 1} is not r = n <= r ? r - n : r";
            }

            current = selected.Value;
        }

        // Neither the index nor the divisor may change while the sequence still reads them.
        for (var step = 0; step < steps.Length; step++)
        {
            foreach (var destination in steps[step].Destinations)
            {
                if ((destination.Kind == Gen5OperandKind.VectorRegister && destination.Value == dividend && step < 11) ||
                    (destination.Kind == Gen5OperandKind.ScalarRegister && destination.Value == divisor) ||
                    (destination.Kind == Gen5OperandKind.ScalarRegister && destination.Value is ExecRegister or ExecRegister + 1 or MarkerRegister))
                {
                    return $"step {step} writes {destination}, which the remainder still needs";
                }
            }
        }

        for (var step = 0; step < steps.Length; step++)
        {
            foreach (var destination in steps[step].Destinations)
            {
                if (destination.Kind == Gen5OperandKind.ScalarRegister)
                {
                    scalars[destination.Value] = null;
                }
                else if (destination.Kind == Gen5OperandKind.VectorRegister)
                {
                    vectors.Remove(destination.Value);
                }
            }

            if (steps[step].Encoding == Gen5ShaderEncoding.Vopc)
            {
                scalars[VccLow] = null;
                scalars[VccHigh] = null;
            }
        }

        vectors[current] = new VectorValue(VectorKind.RemainderIndex, Word: divisorWord);
        next = position;
        return null;
    }

    private const uint Shift64 = 134;
    private const uint ZeroConstant = 128;
    private const uint NullScalar = 125;
    internal const uint MarkerRegister = 124;
    // VCC and every register past it: named registers a dispatch's user data and group ids never reach.
    internal const uint FirstNamedScalar = 106;
    private const uint ThreadIndexRegister = 0;

    private enum VectorKind { GlobalIndex, OffsetIndex, Constant, Word, MaskedIndex, RemainderIndex, Loaded }

    private readonly record struct VectorValue(VectorKind Kind, uint Constant = 0, FillWord Word = default);

    private static readonly string[] PatternFillOpcodes =
    [
        "VLshlAddU32", "VCmpxGtU32", "SCbranchExecz",
        "VCvtF32U32", "SCmpLgU32", "SCselectB64", "VRcpIflagF32", "VMulF32", "VCvtU32F32", "VMadU64U32", "VCmpNeU32", "VSubI32",
        "VCndmaskB32", "VMulHiU32", "VSubI32", "VAddI32", "VCndmaskB32", "VMulHiU32", "VMulLoU32", "VSubI32", "VCmpLeU32", "VCmpGeU32",
        "SAndB64", "VAddcU32", "VAddCoCiU32", "VCndmaskB32", "VMulLoU32", "VSubI32",
        "VCmpNeI32", "SAndSaveexecB64", "SCbranchExecz", "VCmpNeI32", "SAndSaveexecB64", "SCbranchExecz", "VCmpNeI32", "SAndSaveexecB64", "SCbranchExecz",
        "VMovB32", "BufferStoreFormatX", "SAndn2B64", "SCbranchExecz",
        "VMovB32", "BufferStoreFormatX", "SMovB64", "SAndn2B64", "SCbranchExecz",
        "VMovB32", "BufferStoreFormatX", "SMovB64", "SAndn2B64", "SCbranchExecz",
        "VMovB32", "BufferStoreFormatX", "SEndpgm",
    ];

    public static BoundedFill? Detect(Gen5ShaderProgram program) => DetectRange(program) ?? DetectPattern(program) ?? DetectIndexedPattern(program);

    private const uint ExecRegister = 126;
    private const uint IndexedPatternLength = 4;

    private static readonly string[] IndexedPatternOpcodes =
    [
        "VLshlAddU32", "VMovB32", "VMovB32", "VMovB32", "VMovB32", "VCmpxGtU32", "SCbranchExecz",
        "VAndB32", "SMovB64", "SMovB64",
        "VReadfirstlaneB32", "VCmpxEqU32", "SMovB32", "VMovrelsB32", "SAndn2B64", "SMovB64", "SCbranchScc1",
        "SMovB64", "BufferStoreFormatX", "SEndpgm",
    ];

    private static BoundedFill? DetectIndexedPattern(Gen5ShaderProgram program)
    {
        var filtered = program.Instructions.Where(static instruction => instruction.Opcode is not ("STtraceData" or "SInstPrefetch")).ToArray();
        var instructions = ShaderOpcodePattern.Match(filtered, IndexedPatternOpcodes, ignoreMarkers: false);
        if (instructions is null ||
            instructions[0].Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } index] ||
            instructions[0].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } group, { Kind: Gen5OperandKind.EncodedConstant, Value: Shift64 },
                { Kind: Gen5OperandKind.VectorRegister, Value: ThreadIndexRegister }])
        {
            return null;
        }

        var patternRegisters = new uint[IndexedPatternLength];
        uint? patternBase = null;
        for (var position = 0; position < IndexedPatternLength; position++)
        {
            var move = instructions[1 + position];
            if (move.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } moved] ||
                move.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } pattern] ||
                moved.Value == index.Value ||
                (patternBase ??= moved.Value) + (uint)position != moved.Value ||
                WrittenScalars(instructions, 1 + position).Contains(pattern.Value))
            {
                return null;
            }

            patternRegisters[position] = pattern.Value;
        }

        var lane = instructions[7];
        var readLane = instructions[10];
        var select = instructions[13];
        var store = instructions[18];
        if (instructions[5].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } count, { Kind: Gen5OperandKind.VectorRegister } compared] ||
            compared.Value != index.Value || WrittenScalars(instructions, 5).Contains(count.Value) ||
            lane.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } laneIndex] ||
            lane.Sources is not [{ Kind: Gen5OperandKind.EncodedConstant, Value: ZeroConstant + IndexedPatternLength - 1 },
                { Kind: Gen5OperandKind.VectorRegister } masked] ||
            masked.Value != index.Value ||
            instructions[8].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } saved] ||
            instructions[8].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecRegister }] ||
            instructions[9].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } remaining] ||
            instructions[9].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecRegister }] ||
            readLane.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } uniform] ||
            readLane.Sources is not [{ Kind: Gen5OperandKind.VectorRegister } readSource] || readSource.Value != laneIndex.Value ||
            instructions[11].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } equalScalar, { Kind: Gen5OperandKind.VectorRegister } equalVector] ||
            equalScalar.Value != uniform.Value || equalVector.Value != laneIndex.Value ||
            instructions[12].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister, Value: MarkerRegister }] ||
            instructions[12].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } relative] || relative.Value != uniform.Value ||
            select.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } data] ||
            select.Sources is not [{ Kind: Gen5OperandKind.VectorRegister } selectBase, { Kind: Gen5OperandKind.ScalarRegister, Value: MarkerRegister }] ||
            selectBase.Value != patternBase ||
            instructions[14].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } cleared] || cleared.Value != remaining.Value ||
            instructions[14].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } clearedSource, { Kind: Gen5OperandKind.ScalarRegister, Value: ExecRegister }] ||
            clearedSource.Value != remaining.Value ||
            instructions[15].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecRegister }] ||
            instructions[15].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } nextExec] || nextExec.Value != remaining.Value ||
            instructions[17].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecRegister }] ||
            instructions[17].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } restored] || restored.Value != saved.Value ||
            store.Control is not Gen5BufferMemoryControl { DwordCount: 1, OffsetBytes: 0, IndexEnabled: true, OffsetEnabled: false, Typed: false } control ||
            store.Sources is not [_, _, { Kind: Gen5OperandKind.EncodedConstant, Value: ZeroConstant }] ||
            control.VectorAddress != index.Value || control.VectorData != data.Value ||
            data.Value == index.Value || laneIndex.Value == index.Value)
        {
            return null;
        }

        if (BranchTarget(instructions[6]) != instructions[^1].Pc || BranchTarget(instructions[16]) != readLane.Pc ||
            WrittenScalars(instructions[9..17], 8).Contains(saved.Value) ||
            Enumerable.Range(0, 4).Select(word => control.ScalarResource + (uint)word).Any(WrittenScalars(instructions, instructions.Length).Contains))
        {
            return null;
        }

        FillWord User(uint register) => new(FillWordSource.UserData, register, 0, 0);
        return new BoundedFill(
            group.Value,
            User(count.Value),
            null,
            null,
            User(patternRegisters[0]),
            [.. Enumerable.Range(0, 4).Select(word => User(control.ScalarResource + (uint)word))],
            true,
            [.. patternRegisters.Select(User)]);
    }

    private static uint BranchTarget(Gen5ShaderInstruction branch) =>
        branch.Pc + sizeof(uint) + (uint)((short)(branch.Words[0] & 0xFFFF) * sizeof(uint));

    private static BoundedFill? DetectPattern(Gen5ShaderProgram program)
    {
        var instructions = ShaderOpcodePattern.Match(program.Instructions, PatternFillOpcodes, ignoreMarkers: true);
        if (instructions is null)
        {
            return null;
        }

        if (instructions[0].Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } index] ||
            instructions[0].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } group, { Kind: Gen5OperandKind.EncodedConstant, Value: Shift64 },
                { Kind: Gen5OperandKind.VectorRegister, Value: ThreadIndexRegister }] ||
            instructions[1].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } count, { Kind: Gen5OperandKind.VectorRegister } compared] ||
            compared.Value != index.Value ||
            instructions[3].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } length] ||
            instructions[4].Sources is not [{ Kind: Gen5OperandKind.EncodedConstant, Value: ZeroConstant }, { Kind: Gen5OperandKind.ScalarRegister } lengthTest] ||
            lengthTest.Value != length.Value)
        {
            return null;
        }

        foreach (var at in new[] { 9, 18, 26 })
        {
            if (instructions[at].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } multiplier, ..] || multiplier.Value != length.Value)
            {
                return null;
            }
        }

        if (instructions[20].Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } bound, _] || bound.Value != length.Value)
        {
            return null;
        }

        var stores = new[] { 38, 42, 47, 52 };
        var patternRegisters = new uint[stores.Length];
        uint? resource = null;
        for (var position = 0; position < stores.Length; position++)
        {
            var move = instructions[stores[position] - 1];
            var store = instructions[stores[position]];
            if (move.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } data] ||
                move.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } pattern] ||
                store.Control is not Gen5BufferMemoryControl { DwordCount: 1, OffsetBytes: 0, IndexEnabled: true, OffsetEnabled: false, Typed: false } control ||
                store.Sources is not [_, _, { Kind: Gen5OperandKind.EncodedConstant, Value: ZeroConstant }] ||
                control.VectorAddress != index.Value || control.VectorData != data.Value || (resource is { } previous && previous != control.ScalarResource))
            {
                return null;
            }

            resource = control.ScalarResource;
            patternRegisters[stores.Length - 1 - position] = pattern.Value;
        }

        foreach (var (branch, target) in PatternFillBranches)
        {
            var instruction = instructions[branch];
            if (instruction.Pc + sizeof(uint) + (uint)((short)(instruction.Words[0] & 0xFFFF) * sizeof(uint)) != instructions[target].Pc)
            {
                return null;
            }
        }

        const int LastLengthUse = 26;
        var resourceRegisters = Enumerable.Range(0, 4).Select(word => resource!.Value + (uint)word).ToArray();
        if (WrittenScalars(instructions, LastLengthUse).Contains(length.Value) ||
            patternRegisters.Concat(resourceRegisters).Any(WrittenScalars(instructions, instructions.Length).Contains))
        {
            return null;
        }

        FillWord User(uint register) => new(FillWordSource.UserData, register, 0, 0);
        return new BoundedFill(
            group.Value,
            User(count.Value),
            null,
            null,
            User(patternRegisters[0]),
            [.. Enumerable.Range(0, 4).Select(word => User(resource!.Value + (uint)word))],
            true,
            [.. patternRegisters.Select(User)],
            User(length.Value));
    }

    private static readonly (int Branch, int Target)[] PatternFillBranches =
        [(2, 53), (30, 49), (33, 44), (36, 39), (40, 43), (45, 48), (50, 53)];

    private static HashSet<uint> WrittenScalars(Gen5ShaderInstruction[] instructions, int count)
    {
        var written = new HashSet<uint>();
        for (var index = 0; index < count; index++)
        {
            var instruction = instructions[index];
            foreach (var destination in instruction.Destinations)
            {
                if (destination.Kind != Gen5OperandKind.ScalarRegister)
                {
                    continue;
                }

                written.Add(destination.Value);
                if (instruction.Opcode.EndsWith("B64", StringComparison.Ordinal) || instruction.Opcode.StartsWith("VCmp", StringComparison.Ordinal))
                {
                    written.Add(destination.Value + 1);
                }
            }
        }

        return written;
    }

    private static BoundedFill? DetectRange(Gen5ShaderProgram program)
    {
        var instructions = program.Instructions;
        if (instructions.Count == 0 || instructions[^1].Opcode != "SEndpgm")
        {
            return null;
        }

        var scalars = new Dictionary<uint, FillWord?>();
        var vectors = new Dictionary<uint, VectorValue>();
        uint? group = null;
        FillWord? count = null;
        BoundedFill? fill = null;
        var endPc = instructions[^1].Pc;
        for (var index = 0; index < instructions.Count - 1; index++)
        {
            var instruction = instructions[index];
            switch (instruction.Opcode)
            {
                case "SWaitcnt" or "STtraceData" or "SInstPrefetch":
                    break;
                case "SMovB32" when instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: MarkerRegister }]:
                    break;
                case "VLshlAddU32":
                    if (fill is not null || group is not null ||
                        instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } shifted] ||
                        instruction.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } groupRegister,
                            { Kind: Gen5OperandKind.EncodedConstant, Value: Shift64 }, { Kind: Gen5OperandKind.VectorRegister, Value: ThreadIndexRegister }] ||
                        scalars.ContainsKey(groupRegister.Value) || vectors.ContainsKey(ThreadIndexRegister))
                    {
                        return null;
                    }

                    group = groupRegister.Value;
                    vectors[shifted.Value] = new VectorValue(VectorKind.GlobalIndex);
                    break;
                case "SBufferLoadDword" or "SLoadDword" or "SLoadDwordx2" or "SLoadDwordx4":
                    if (!TryLoad(instruction, scalars))
                    {
                        return null;
                    }

                    break;
                case "VCmpxGtU32":
                    if (count is not null || fill is not null ||
                        instruction.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } limit, { Kind: Gen5OperandKind.VectorRegister } compared] ||
                        !vectors.TryGetValue(compared.Value, out var comparedValue) || comparedValue.Kind != VectorKind.GlobalIndex ||
                        ReadScalar(scalars, limit.Value) is not { } limitWord || limitWord.Source == FillWordSource.UserData)
                    {
                        return null;
                    }

                    count = limitWord;
                    if (index + 1 < instructions.Count && instructions[index + 1].Opcode == "SCbranchExecz")
                    {
                        var branch = instructions[index + 1];
                        var target = branch.Pc + sizeof(uint) + (uint)((short)(branch.Words[0] & 0xFFFF) * sizeof(uint));
                        if (target != endPc)
                        {
                            return null;
                        }

                        index++;
                    }

                    break;
                case "VAddI32" or "VAddU32" or "VAddNcU32":
                    if (instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } sum] ||
                        instruction.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } addend, { Kind: Gen5OperandKind.VectorRegister } indexed] ||
                        !vectors.TryGetValue(indexed.Value, out var indexedValue) || indexedValue.Kind != VectorKind.GlobalIndex ||
                        ReadScalar(scalars, addend.Value) is not { } start || start.Source == FillWordSource.UserData)
                    {
                        return null;
                    }

                    vectors[sum.Value] = new VectorValue(VectorKind.OffsetIndex, Word: start);
                    break;
                case "VMovB32":
                    if (instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } moved] || instruction.Sources is not [var source])
                    {
                        return null;
                    }

                    if (source.Kind == Gen5OperandKind.EncodedConstant && source.Value is >= ZeroConstant and <= 192)
                    {
                        vectors[moved.Value] = new VectorValue(VectorKind.Constant, source.Value - ZeroConstant);
                    }
                    else if (source.Kind == Gen5OperandKind.LiteralConstant)
                    {
                        vectors[moved.Value] = new VectorValue(VectorKind.Constant, source.Value);
                    }
                    else if (source.Kind == Gen5OperandKind.ScalarRegister && ReadScalar(scalars, source.Value) is { } word && word.Source != FillWordSource.UserData)
                    {
                        vectors[moved.Value] = new VectorValue(VectorKind.Word, Word: word);
                    }
                    else
                    {
                        return null;
                    }

                    break;
                case "BufferStoreFormatX" or "BufferStoreDword":
                    if (fill is not null || count is not { } limitCount || group is not { } groupValue ||
                        instruction.Control is not Gen5BufferMemoryControl { DwordCount: 1, OffsetBytes: 0, IndexEnabled: true, OffsetEnabled: false, Typed: false } store ||
                        instruction.Sources is not [_, _, { Kind: Gen5OperandKind.EncodedConstant, Value: ZeroConstant }] ||
                        !vectors.TryGetValue(store.VectorAddress, out var address) || address.Kind is not (VectorKind.GlobalIndex or VectorKind.OffsetIndex) ||
                        !vectors.TryGetValue(store.VectorData, out var data) || data.Kind is not (VectorKind.Constant or VectorKind.Word) ||
                        !TryReadDescriptor(scalars, store.ScalarResource, out var destination))
                    {
                        return null;
                    }

                    fill = new BoundedFill(
                        groupValue,
                        limitCount,
                        address.Kind == VectorKind.OffsetIndex ? address.Word : null,
                        data.Kind == VectorKind.Constant ? data.Constant : null,
                        data.Kind == VectorKind.Word ? data.Word : null,
                        destination,
                        instruction.Opcode == "BufferStoreFormatX");
                    break;
                default:
                    return null;
            }
        }

        return fill;
    }

    internal static FillWord? ReadScalar(Dictionary<uint, FillWord?> scalars, uint register) =>
        scalars.TryGetValue(register, out var word) ? word : new FillWord(FillWordSource.UserData, register, 0, 0);

    internal static bool TryLoad(Gen5ShaderInstruction instruction, Dictionary<uint, FillWord?> scalars)
    {
        if (instruction.Control is not Gen5ScalarMemoryControl { DynamicOffsetRegister: null } control || control.ImmediateOffsetBytes < 0 ||
            instruction.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } resource, { Kind: Gen5OperandKind.EncodedConstant, Value: NullScalar or ZeroConstant }] ||
            instruction.Destinations.Count != (int)control.DestinationCount || instruction.Destinations.Count == 0)
        {
            return false;
        }

        FillWord first;
        if (instruction.Opcode.StartsWith("SBufferLoadDword", StringComparison.Ordinal))
        {
            for (var word = 0u; word < 4; word++)
            {
                if (scalars.ContainsKey(resource.Value + word))
                {
                    return false;
                }
            }

            first = new FillWord(FillWordSource.BufferResource, resource.Value, 0, control.ImmediateOffsetBytes);
        }
        else if (!scalars.ContainsKey(resource.Value) && !scalars.ContainsKey(resource.Value + 1))
        {
            first = new FillWord(FillWordSource.Pointer, resource.Value, 0, control.ImmediateOffsetBytes);
        }
        else if (ReadScalar(scalars, resource.Value) is { Source: FillWordSource.Pointer } low &&
                 ReadScalar(scalars, resource.Value + 1) is { Source: FillWordSource.Pointer } high &&
                 high.Register == low.Register && high.Offset == low.Offset + sizeof(uint))
        {
            first = new FillWord(FillWordSource.IndirectPointer, low.Register, low.Offset, control.ImmediateOffsetBytes);
        }
        else
        {
            return false;
        }

        for (var word = 0; word < instruction.Destinations.Count; word++)
        {
            if (instruction.Destinations[word] is not { Kind: Gen5OperandKind.ScalarRegister } destination)
            {
                return false;
            }

            scalars[destination.Value] = first with { Offset = first.Offset + word * sizeof(uint) };
        }

        return true;
    }

    private static bool TryReadDescriptor(Dictionary<uint, FillWord?> scalars, uint register, out FillWord[] words)
    {
        words = new FillWord[4];
        for (var word = 0u; word < 4; word++)
        {
            if (ReadScalar(scalars, register + word) is not { } value)
            {
                return false;
            }

            words[word] = value;
        }

        var first = words[0];
        for (var word = 1; word < 4; word++)
        {
            var expected = first.Source == FillWordSource.UserData
                ? first with { Register = first.Register + (uint)word }
                : first with { Offset = first.Offset + word * sizeof(uint) };
            if (words[word] != expected)
            {
                return false;
            }
        }

        return true;
    }
}
