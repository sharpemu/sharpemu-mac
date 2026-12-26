// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.Libs.Gpu.GpuCommands;

/// <summary>
/// The command stream walks a graphics submission's root buffer as it was when it was submitted:
/// the words are copied at submit (in the guest's process, and carried to the GPU process in the
/// split) and the walk serves the root's packets from that copy, packet blocks or not. A guest that
/// records into the buffer again while the worker is still behind it (sceAgcSuspendPoint lets it run
/// a frame boundary ahead) cannot change what is walked.
/// </summary>
public static class SubmitCapture
{
    /// <summary>
    /// SHARPEMU_GPU_SUBMIT_CAPTURE=0 walks the root from guest memory where it did before: the split
    /// sends no copy, multi-buffer submits copy nothing, and packet blocks read live memory.
    /// </summary>
    public static readonly bool Enabled = PerfSwitches.Enabled("SHARPEMU_GPU_SUBMIT_CAPTURE");

    /// <summary>
    /// Whether compute submissions are copied too: only under SHARPEMU_METAL_V2_CONSTANT_READS=1. Their packets lie in memory
    /// that arenas around it are bound over as writable, so the walk waited for the GPU to read them, and a host that reads
    /// the constants behind them without a wait would still wait here. The copy is what the guest submitted: no read of
    /// memory a pending store might change, and so nothing to trust or to check.
    /// </summary>
    public static bool CopiesCompute => Enabled && LiveSwitches.ConstantReads.Value == 1;

    /// <summary>The copy of a compute submission's packets for a backend in this process; null (counted) when unreadable.</summary>
    internal static object? CopyCompute(ICpuMemory memory, ulong address, uint dwordCount, ulong submissionId)
    {
        var length = checked((int)dwordCount * sizeof(uint));
        var bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(length);
        if (memory.TryRead(address, bytes.AsSpan(0, length)))
        {
            return PacketsCopy(bytes, length);
        }

        System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
        NoteRefusal($"submission {submissionId}: 0x{length:X} bytes at 0x{address:X16} could not be read to copy them");
        return null;
    }

    private const int MaxReports = 16;
    private static long _refusals;

    /// <summary>Submissions that were to be walked from a copy and are walked from guest memory instead.</summary>
    public static long Refusals => Interlocked.Read(ref _refusals);

    /// <summary>
    /// A copy could not be made or did not arrive whole: the submission is walked from guest memory, which is counted
    /// and the first ones are printed.
    /// </summary>
    public static void NoteRefusal(string reason)
    {
        var count = Interlocked.Increment(ref _refusals);
        if (count <= MaxReports)
        {
            Console.Error.WriteLine($"[GPU][ERROR] A submission is walked from guest memory, not from its submit-time copy: {reason} (refusal {count}).");
        }
    }

    /// <summary>
    /// A submission's root packet words, copied at submit into <paramref name="pooledBytes"/> (rented from
    /// <see cref="System.Buffers.ArrayPool{T}.Shared"/>; the submission returns it), as the object a backend's
    /// SubmitCommandStream takes for its geometry snapshots. Register tables are read from memory.
    /// </summary>
    public static object PacketsCopy(byte[] pooledBytes, int length) =>
        new SubmittedCommandBuffer(pooledBytes, null) { Length = length, Pooled = true, PacketsOnly = true };
}
