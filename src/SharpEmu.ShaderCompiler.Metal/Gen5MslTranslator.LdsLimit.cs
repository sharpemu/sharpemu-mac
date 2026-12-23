// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

public static partial class Gen5MslTranslator
{
    /// <summary>Metal's threadgroup memory limit on Apple GPUs (maxThreadgroupMemoryLength), the most LDS a threadgroup
    /// holds itself. A compute program that declares more keeps it in device memory (LocalDataShareSpill).</summary>
    public const uint MaxComputeSharedMemoryBytes = LdsDwordCount * sizeof(uint);

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, byte> OversizeHullLdsHashes = new();

    private sealed partial class CompilationContext
    {
        // Why the program cannot compile: its LDS fits no threadgroup and its layout binds no slot buffer.
        private string? _ldsLimitError;

        // A hull declares LDS for the patches the guest puts in a group. The host's groups hold one wave's
        // (Gen5TessellationLaunch.PatchesPerGroup), whose slots are the lowest, so it keeps 32 KB and says so.
        private void CheckThreadgroupLds(ShaderCompileRequest request)
        {
            var limit = Math.Min(request.MaxComputeSharedMemoryBytes, MaxComputeSharedMemoryBytes);
            var declared = (ulong)request.LocalDataShareDwords * sizeof(uint);
            if (declared <= limit || !ProgramUsesLds)
            {
                return;
            }

            if (request.Tessellation is null)
            {
                _ldsLimitError = $"the program declares {declared} bytes of LDS, past the {limit} bytes of Metal threadgroup memory, " +
                    "and its layout binds no LDS slot buffer";
            }
            else if (OversizeHullLdsHashes.TryAdd(request.Hash, 0))
            {
                Console.Error.WriteLine(
                    $"[MSL][WARN][LDS] hull 0x{request.Hash:X16} declares {declared} bytes of LDS, past the {limit} bytes of Metal " +
                    "threadgroup memory: an access past those is out of range.");
            }
        }
    }
}
