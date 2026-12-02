// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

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
