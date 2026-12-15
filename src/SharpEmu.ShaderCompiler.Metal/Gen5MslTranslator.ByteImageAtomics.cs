// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal;

// Integer IMAGE_ATOMIC_* on an R8_UINT image (ResourceMaterializer byteAtomic, ConversionFormat Format8Uint, upstream
// #1210 Gen5SpirvTranslator.ByteImageAtomics.cs). Metal's texture atomics take 32- and 64-bit texels only, so the
// texel is read, changed and written under a lock word picked by hashing its x and y (x + 131 y): the image's ordinary
// read_write storage view carries the byte. The lock words are the slots of the pair-lock table the host binds for
// every program (Gen5MslArgumentLayout.PairLocksName, Templates/pair_atomic_prelude.msl), taken through the same
// try/unlock helpers: a lane takes and releases the lock inside one branch of one loop trip, so lanes of one
// SIMD-group contending for a slot cannot wait on each other, and a lock still held after 2^20 tries counts as a step
// cap instead of hanging the queue. The ImageAtomicLocks binding therefore has no Metal field of its own.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        private bool TryEmitByteImageAtomic(
            Gen5ShaderInstruction instruction,
            Gen5ImageControl image,
            string texture,
            MslImageClass imageClass,
            out string error)
        {
            error = string.Empty;
            var opcode = instruction.Opcode;
            if (!imageClass.IsStorage || imageClass.Multisampled || imageClass.ComponentKind != "uint")
            {
                error = $"{opcode} on an R8_UINT image needs its single-sampled uint storage view";
                return false;
            }

            var suffix = opcode["ImageAtomic".Length..];
            Func<string, string, string, string>? replacement = suffix switch
            {
                "Swap" => (_, data, _) => data,
                "Cmpswap" => (old, data, comparator) => $"{old} == {comparator} ? {data} : {old}",
                "Add" => (old, data, _) => $"{old} + {data}",
                "Sub" => (old, data, _) => $"{old} - {data}",
                "And" => (old, data, _) => $"{old} & {data}",
                "Or" => (old, data, _) => $"{old} | {data}",
                "Xor" => (old, data, _) => $"{old} ^ {data}",
                "Umin" => (old, data, _) => $"min({old}, {data})",
                "Umax" => (old, data, _) => $"max({old}, {data})",
                "Smin" => (old, data, _) => $"{SignedByte(old)} < {SignedByte(data)} ? {old} : {data}",
                "Smax" => (old, data, _) => $"{SignedByte(old)} > {SignedByte(data)} ? {old} : {data}",
                // INC wraps to zero at the limit DATA names, DEC reloads it from zero or from above it.
                "Inc" => (old, data, _) => $"{old} >= {data} ? 0u : {old} + 1u",
                "Dec" => (old, data, _) => $"({old} == 0u || {old} > {data}) ? {data} : {old} - 1u",
                _ => null,
            };
            if (replacement is null)
            {
                error = $"{opcode} has no byte read-modify-write form for an R8_UINT image";
                return false;
            }

            var (spatial, guards, coordinate, layerArgument) = ImageAtomicAddress(image, texture, imageClass);
            var data = Temp("uint", $"v[{image.VectorData}] & 255u");
            var comparator = Temp("uint",
                image.VectorData + 1 < VectorRegisterFileCount ? $"v[{image.VectorData + 1}] & 255u" : "0u");
            // Spatial x and y only, so every layer and mip view of one texel position shares a lock word.
            var hash = spatial.Length > 1 ? $"(uint){spatial[0]} + (uint){spatial[1]} * 131u" : $"(uint){spatial[0]}";
            // A helper invocation's memory accesses have no effect; it must not spin on the lock either.
            if (_stage == Gen5MslStage.Pixel)
            {
                guards.Add("!simd_is_helper_thread()");
            }

            _usesPairLocks = true;
            Line($"if ({ExecCondition(string.Join(" && ", guards))})");
            Line("{");
            _indent++;
            var lockWord = Temp("device atomic_uint*",
                $"{PairLocksExpression} + (({hash}) & {Gen5MslArgumentLayout.PairLockSlots - 1}u)");
            var sequence = Temp("uint", "0u");
            var tries = Temp("uint", "0u");
            var original = Temp("uint", "0u");
            var done = Temp("bool", "false");
            var access = $"{coordinate}{layerArgument}";
            Line($"while (!{done})");
            Line("{");
            _indent++;
            Line($"if (sharpemu_pair_try_lock({lockWord}, {sequence}, {tries}, {PairStepReportExpression}))");
            Line("{");
            _indent++;
            // The previous holder's texel write is ordered before its unlock; this read after the lock.
            Line("atomic_thread_fence(mem_flags::mem_texture, memory_order_seq_cst, thread_scope_device);");
            Line($"{original} = {texture}.read({access}).x & 255u;");
            var next = Temp("uint", $"({replacement(original, data, comparator)}) & 255u");
            Line($"{texture}.write(uint4({next}, 0u, 0u, 0u), {access});");
            Line($"{texture}.fence();");
            Line("atomic_thread_fence(mem_flags::mem_texture, memory_order_seq_cst, thread_scope_device);");
            Line($"sharpemu_pair_unlock({lockWord}, {sequence});");
            Line($"{done} = true;");
            _indent--;
            Line("}");
            _indent--;
            Line("}");
            if (image.Glc)
            {
                Line($"v[{image.VectorData}] = {original};");
            }

            _indent--;
            Line("}");
            return true;

            static string SignedByte(string value) => $"(as_type<int>({value} << 24) >> 24)";
        }
    }
}
