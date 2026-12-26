// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_METAL_V2_SLOW_SNAPSHOT=<hash>[,<hash>...] with SHARPEMU_METAL_V2_SLOW_SNAPSHOT_DIR=<dir> (diagnostic): the host waits
// for the GPU before and after each dispatch of those compute programs, and the first one that takes longer than
// SHARPEMU_METAL_V2_SLOW_SNAPSHOT_MS (500) leaves everything it could read behind: <dir>/memory.bin, all guest memory the
// device address table reaches (sparse, at the guest address less the lowest one), and <dir>/dispatch.txt, the program, its
// group counts, its user data, its descriptors and the table's ranges. A program that follows pointers through memory (a ray
// traversal) can then be run again, or its data walked, without the game.
internal sealed partial class MetalRenderHost
{
    private const int SlowSnapshotChunkBytes = 1 << 20;

    private static readonly HashSet<ulong> SlowSnapshotHashes = ParseDumpBufferHashesFrom("SHARPEMU_METAL_V2_SLOW_SNAPSHOT");

    private static readonly string? SlowSnapshotDirectory =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_SLOW_SNAPSHOT_DIR");

    private static readonly int SlowSnapshotMilliseconds =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_SLOW_SNAPSHOT_MS"), out var limit) && limit > 0 ? limit : 500;

    private (ulong Hash, uint[] UserData, uint[][] Buffers)? _slowSnapshotPending;
    private bool _slowSnapshotTaken;

    private void BeginSlowSnapshot(MetalStageBindings stage, ResourceSnapshot snapshot)
    {
        if (SlowSnapshotHashes.Count == 0 || _slowSnapshotTaken || SlowSnapshotDirectory is not { Length: > 0 } ||
            !SlowSnapshotHashes.Contains(stage.Program.Hash))
        {
            return;
        }

        FlushAndWaitForGpu(MetalWaitReason.Other);
        var buffers = new uint[snapshot.Buffers.Length][];
        for (var index = 0; index < buffers.Length; index++)
        {
            buffers[index] = snapshot.Buffers[index].ToArray();
        }

        _slowSnapshotPending = (stage.Program.Hash, snapshot.UserData.ToArray(), buffers);
    }

    private void EndSlowSnapshot(string groups)
    {
        if (_slowSnapshotPending is not { } dispatch)
        {
            return;
        }

        _slowSnapshotPending = null;
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        FlushAndWaitForGpu(MetalWaitReason.Other);
        var elapsed = System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        if (elapsed < SlowSnapshotMilliseconds)
        {
            return;
        }

        _slowSnapshotTaken = true;
        try
        {
            WriteSlowSnapshot(SlowSnapshotDirectory!, dispatch.Hash, dispatch.UserData, dispatch.Buffers, groups, elapsed);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[METAL-V2][SLOW-SNAPSHOT] failed: {error.Message}");
        }
    }

    private void WriteSlowSnapshot(string directory, ulong hash, uint[] userData, uint[][] buffers, string groups, double elapsed)
    {
        Directory.CreateDirectory(directory);
        var ranges = new List<(ulong Address, ulong Bytes)>();
        foreach (var (firstPage, pageCount, _) in _deviceAddressTableBuilder.Entries)
        {
            var address = firstPage << DeviceAddressPaging.PageBits;
            var bytes = (pageCount & MetalDeviceAddressTable.PageCountMask) << DeviceAddressPaging.PageBits;
            if (ranges.Count != 0 && ranges[^1].Address + ranges[^1].Bytes == address)
            {
                ranges[^1] = (ranges[^1].Address, ranges[^1].Bytes + bytes);
            }
            else
            {
                ranges.Add((address, bytes));
            }
        }

        static string Words(uint[] words) => string.Join(',', words.Select(static word => word.ToString("X8", CultureInfo.InvariantCulture)));
        var lowest = ranges.Count == 0 ? 0 : ranges[0].Address;
        var text = new System.Text.StringBuilder();
        text.AppendLine(CultureInfo.InvariantCulture, $"hash {hash:X16} groups {groups} ms {elapsed:F1} flip {Interlocked.Read(ref _flips)}");
        text.AppendLine($"userdata {Words(userData)}");
        for (var index = 0; index < buffers.Length; index++)
        {
            text.AppendLine($"buffer {index} {Words(buffers[index])}");
        }

        text.AppendLine($"base {lowest:X}");
        var chunk = new byte[SlowSnapshotChunkBytes];
        ulong written = 0;
        ulong unread = 0;
        using (var file = File.OpenHandle(Path.Combine(directory, "memory.bin"), FileMode.Create, FileAccess.Write))
        {
            foreach (var (address, bytes) in ranges)
            {
                text.AppendLine($"range {address:X} {bytes:X}");
                for (ulong offset = 0; offset < bytes; offset += SlowSnapshotChunkBytes)
                {
                    var part = chunk.AsSpan(0, (int)Math.Min(bytes - offset, SlowSnapshotChunkBytes));
                    if (!_memory.TryRead(address + offset, part))
                    {
                        unread += (ulong)part.Length;
                    }
                    else if (part.ContainsAnyExcept((byte)0))
                    {
                        RandomAccess.Write(file, part, (long)(address + offset - lowest));
                        written += (ulong)part.Length;
                    }
                }
            }
        }

        text.AppendLine($"unread {unread:X}");
        File.WriteAllText(Path.Combine(directory, "dispatch.txt"), text.ToString());
        Console.Error.WriteLine($"[METAL-V2][SLOW-SNAPSHOT] 0x{hash:X16} took {elapsed:F0} ms: {ranges.Count} ranges, " +
            $"{written >> 20} MB written, {unread >> 20} MB unread -> {directory}");
    }
}
