// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

public static partial class Gen5MslTranslator
{
    /// <summary>Metal's threadgroup memory limit on Apple GPUs (maxThreadgroupMemoryLength), the most LDS a dispatch gets.</summary>
    public const uint MaxComputeSharedMemoryBytes = LdsDwordCount * sizeof(uint);

    private static long _oversizeLdsPrograms;
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, byte> OversizeLdsHashes = new();

    /// <summary>Compute programs whose workgroup allocates more LDS than Metal's threadgroup memory holds.</summary>
    public static long OversizeLdsPrograms => Interlocked.Read(ref _oversizeLdsPrograms);

    // A gfx10 workgroup may allocate up to 64 KB of LDS (COMPUTE_PGM_RSRC2.LDS_SIZE); Metal gives a threadgroup 32 KB
    // (the host's IShaderPipelineHost.MaxComputeSharedMemoryBytes says so in the request). Upstream's SPIR-V translator
    // refuses a program past the device limit. The MSL translator keeps it, with its LDS addresses masked into the
    // 32 KB it has (exact while the program addresses less than that), and reports it: counted, logged once per hash.
    private static void NoteOversizeLds(ShaderCompileRequest request, uint declaredDwords)
    {
        var limit = Math.Min(request.MaxComputeSharedMemoryBytes, MaxComputeSharedMemoryBytes);
        if ((ulong)declaredDwords * sizeof(uint) <= limit)
        {
            return;
        }

        Interlocked.Increment(ref _oversizeLdsPrograms);
        if (OversizeLdsHashes.TryAdd(request.Hash, 0))
        {
            Console.Error.WriteLine(
                $"[MSL][WARN][LDS] 0x{request.Hash:X16} allocates {declaredDwords * sizeof(uint)} bytes of LDS, more than the " +
                $"{limit} bytes of Metal threadgroup memory: LDS addresses past that wrap into it.");
        }
    }
}
