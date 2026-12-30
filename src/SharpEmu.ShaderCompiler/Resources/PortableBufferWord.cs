// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

/// <summary>
/// Portable buffers: a program reads each buffer's V# stride, and the format and swizzle
/// word of a formatted buffer it only reads, from its shader data at run time instead of
/// baking them in, so one translation serves every draw whatever its vertex layout - and a
/// program the game has not drawn yet can be compiled ahead of time with the same result.
/// </summary>
/// <remarks>
/// Two dwords per buffer at <see cref="BindingLayout.FirstBufferWordDword"/>: the packed stride
/// (<see cref="PackedStride"/>) and V# word 3. The specialization keeps the flags in
/// PackedStride above bit 13 (SWIZZLE_ENABLE, INDEX_STRIDE, ADD_TID_ENABLE), which change
/// the addressing code, unless the plan has the program read them too
/// (<see cref="ShaderResourcePlan.RuntimeBufferFlags"/>), and the format of a written formatted
/// buffer, which picks the store's conversion, unless the plan gave the buffer a format slot
/// (<see cref="ShaderResourcePlan.RuntimeStoreFormatInstructions"/>). A process-wide switch like ResourceMaterializer.RecordMipStatistics:
/// the backend sets it before anything is translated, and every translation of the
/// process, a draw's or a precompile's, sees the same value.
/// </remarks>
public static class PortableBufferWord
{
    public const int DwordCount = 2;
    public const uint StrideMask = 0x3FFF;

    // The packed stride above StrideMask, as its specialization and the shader data hold it.
    public const int SwizzleEnableBit = 14;
    public const int IndexStrideShift = 16;
    public const int AddThreadIdBit = 20;

    /// <summary>
    /// The specialized PackedStride of a buffer whose program reads the flags too, from the packed stride in the shader
    /// data (<see cref="ShaderResourcePlan.RuntimeBufferFlags"/>). No V# packs to it.
    /// </summary>
    public const uint RuntimeFlags = 1u << 31;

    /// <summary>
    /// Whether programs may read the flags at run time: only the words of portable buffers hold them.
    /// SHARPEMU_RUNTIME_BUFFER_FLAGS=0 has a program compiled for every pattern of its buffers' flags again.
    /// </summary>
    public static bool RuntimeFlagsEnabled => RuntimeFlagsRequested && Enabled;

    private static readonly bool RuntimeFlagsRequested = Environment.GetEnvironmentVariable("SHARPEMU_RUNTIME_BUFFER_FLAGS") != "0";

    public static bool Enabled { get; set; }

    /// <summary>
    /// Each run-time word a portable program reads also becomes a Metal function constant
    /// (<c>[[function_constant(n)]]</c>) the program takes in place of the shader-data dword
    /// when a function is made with a value for it, so the library stays layout independent
    /// and a function specialized for one layout folds the word into its addressing and
    /// format decode. A function made without values reads the shader data as before.
    /// Process-wide like <see cref="Enabled"/>, and off until the host makes specialized
    /// functions.
    /// </summary>
    public static bool ConstantsEnabled { get; set; }

    /// <summary>The first function-constant index the buffer words take; 0 is the LOD statistics switch.</summary>
    public const uint FirstConstantIndex = 1;

    /// <summary>The prefix of a buffer word constant's name; <see cref="ConstantName"/> completes it.</summary>
    public const string ConstantNamePrefix = "sharpemu_fc_bw";

    /// <summary>The function-constant index of a buffer's word: 0 is the stride, 1 word 3.</summary>
    public static uint ConstantIndex(int binding, int word) =>
        (uint)word > 1 || binding < 0
            ? throw new ArgumentOutOfRangeException(word > 1 ? nameof(word) : nameof(binding))
            : FirstConstantIndex + ((uint)binding * DwordCount) + (uint)word;

    /// <summary>The first function-constant index of the state words, the shader-data dwords from the store channel maps
    /// (BindingLayout.StorageImageSwizzlesDword) on: above the words of any number of buffers a stage can bind.</summary>
    public const uint FirstStateWordConstantIndex = 0x4000;

    /// <summary>The dwords from the first state word on that can have a constant.</summary>
    public const uint StateWordConstantCount = 0x1000;

    /// <summary>The function-constant index of the state word at <paramref name="ordinal"/>.</summary>
    public static uint StateWordConstantIndex(uint ordinal) => ordinal < StateWordConstantCount
        ? FirstStateWordConstantIndex + ordinal
        : throw new ArgumentOutOfRangeException(nameof(ordinal));

    /// <summary>
    /// The name of the constant at <paramref name="index"/>, read in place of shader-data dword
    /// <paramref name="dword"/>: both are spelled in it, so a source declares what it reads.
    /// </summary>
    public static string ConstantName(uint index, uint dword) => $"{ConstantNamePrefix}{index}_sd{dword}";

    /// <summary>
    /// Whether the module of a specialized buffer takes its format from the run-time word: always when the program only
    /// reads it, and for a written one with a format slot unless the specialization kept a format (one no store can encode,
    /// which the translation refuses by name).
    /// </summary>
    public static bool ReadsFormatAtRuntime(BufferResource buffer) => buffer.Formatted &&
        (!buffer.Written || (buffer.FormatSlot >= 0 && buffer.DescriptorFormat == DescriptorConstants.InvalidFormat));

    /// <summary>
    /// A V#'s stride (bits 0-13) with what else places its records: SWIZZLE_ENABLE (bit 14), which counts only for a nonzero
    /// stride, INDEX_STRIDE (bits 16-17), only for a swizzled buffer, and ADD_TID_ENABLE (bit 20).
    /// </summary>
    public static uint PackedStride(uint word1, uint word3)
    {
        var stride = (word1 >> 16) & StrideMask;
        var packed = stride | (((word3 >> 23) & 1) << AddThreadIdBit);
        return stride != 0 && (word1 >> 31) != 0
            ? packed | (1u << SwizzleEnableBit) | (((word3 >> 21) & 3) << IndexStrideShift)
            : packed;
    }

    /// <summary>The run-time words of one V#: the packed stride and word 3.</summary>
    public static (uint PackedStride, uint DescriptorWord3) Pack(ReadOnlySpan<uint> descriptor) =>
        descriptor.Length < 4 ? default : (PackedStride(descriptor[1], descriptor[3]), descriptor[3]);

    /// <summary>A buffer's specialization with what the program reads at run time left out.</summary>
    public static BufferSpecialization Normalize(BufferSpecialization specialization, BufferResource? buffer, bool runtimeFlags = false)
    {
        var packedStride = runtimeFlags ? RuntimeFlags : specialization.PackedStride & ~StrideMask;
        return buffer is { Formatted: true, Written: false }
            ? new BufferSpecialization(packedStride, DescriptorConstants.InvalidFormat, DescriptorConstants.IdentityDestinationSelect)
            : specialization with { PackedStride = packedStride };
    }
}
