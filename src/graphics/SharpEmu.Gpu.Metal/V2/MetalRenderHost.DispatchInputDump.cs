// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_METAL_V2_DUMP_DISPATCH_INPUTS=<hash> with SHARPEMU_METAL_V2_DUMP_DISPATCH_DIR=<dir> (diagnostic): before each
// dispatch of that compute program the host waits for the GPU, so the bytes are the ones the dispatch will read, then writes
// the user data and every buffer the stage binds (its V# range, up to 256 MiB) into ring slot n % 4 of <dir>
// (<hash>-s<slot>-ud.bin, <hash>-s<slot>-buf<i>.bin) and a line to <dir>/index.txt; the dispatch's group counts follow on
// their own line. When the step cap reports the program, or one of its buffers binds as null, the ring freezes, so its newest
// slot holds the inputs of the dispatch that went wrong: one title's 0xE23B9FE882B3462A loops over a per-workgroup count it loads from its second buffer, and
// a capped invocation's probe stores never reach the host when the GPU watchdog kills the command buffer.
internal sealed partial class MetalRenderHost
{
    private const int DispatchInputRingSlots = 4;
    // SHARPEMU_METAL_V2_DUMP_DISPATCH_MAX_MB=<n>: the most of one buffer written (default 256 MiB); a small cap keeps a program
    // that runs often and binds large buffers from stalling on the writes.
    private static readonly ulong DispatchInputMaxBufferBytes =
        (ulong.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DUMP_DISPATCH_MAX_MB"), out var megabytes) && megabytes > 0
            ? megabytes
            : 256UL) << 20;

    private static readonly ulong DispatchInputDumpHash =
        ulong.TryParse(
            (Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DUMP_DISPATCH_INPUTS") ?? string.Empty)
                .Replace("0x", string.Empty, StringComparison.OrdinalIgnoreCase),
            NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var hash)
            ? hash
            : 0;

    private static readonly string? DispatchInputDumpDirectory =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DUMP_DISPATCH_DIR");

    private long _dispatchInputDumps;
    private bool _dispatchInputDumpFrozen;
    private bool _dispatchInputDumpPending;

    private void DumpDispatchInputs(MetalStageBindings stage, ResourceSnapshot snapshot)
    {
        if (DispatchInputDumpHash == 0 || stage.Program.Hash != DispatchInputDumpHash ||
            DispatchInputDumpDirectory is not { Length: > 0 } directory || _dispatchInputDumpFrozen)
        {
            return;
        }

        // The work queued ahead writes what this dispatch reads; a capped run of the previous dispatch reports now.
        FlushAndWaitForGpu(MetalWaitReason.Other);
        ReportStepCaps();
        if (_dispatchInputDumpFrozen)
        {
            return;
        }

        var seen = _dispatchInputDumps++;
        var slot = seen % DispatchInputRingSlots;
        var prefix = Path.Combine(directory, $"{DispatchInputDumpHash:X16}-s{slot}");
        try
        {
            Directory.CreateDirectory(directory);
            var userData = snapshot.UserData.ToArray();
            File.WriteAllBytes(prefix + "-ud.bin", System.Runtime.InteropServices.MemoryMarshal.AsBytes(userData.AsSpan()).ToArray());
            var buffers = new List<string>();
            for (var index = 0; index < snapshot.Buffers.Length; index++)
            {
                var words = snapshot.Buffers[index];
                if (words.Length < 4)
                {
                    buffers.Add($"b{index}=none");
                    continue;
                }

                var address = (words[0] | ((ulong)(words[1] & 0xFFFF) << 32)) & 0x0000_FFFF_FFFF_FFFFul;
                var stride = (words[1] >> 16) & 0x3FFFu;
                var size = stride == 0 ? (ulong)words[2] : (ulong)stride * words[2];
                var bytes = new byte[Math.Min(size, DispatchInputMaxBufferBytes)];
                var read = address != 0 && bytes.Length != 0 && _memory.TryRead(address, bytes);
                File.WriteAllBytes($"{prefix}-buf{index}.bin", read ? bytes : []);
                buffers.Add($"b{index}=0x{address:X}+0x{size:X}/{stride}{(read ? string.Empty : " unread")} " +
                    $"[{string.Join(',', words.ToArray().Select(static word => $"{word:X8}"))}]");
            }

            File.AppendAllText(Path.Combine(directory, "index.txt"),
                $"seen={seen} slot={slot} flip={Interlocked.Read(ref _flips)} serial={SubmissionSerial} " +
                $"ud=[{string.Join(',', userData.Select(static word => $"{word:X8}"))}] {string.Join(' ', buffers)}\n");
            _dispatchInputDumpPending = true;
            if (seen < 2)
            {
                Console.Error.WriteLine($"[METAL-V2][DISPATCH-INPUTS] hash=0x{DispatchInputDumpHash:X16} seen={seen} -> {prefix}-*");
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[METAL-V2][DISPATCH-INPUTS] dump failed: {error.Message}");
        }
    }

    // The group counts of the dispatch whose inputs were just written (an indirect one's as the GPU will read them: the work
    // ahead was waited for).
    private void NoteDispatchInputGroups(ulong hash, uint groupsX, uint groupsY, uint groupsZ, ulong indirectAddress = 0)
    {
        NoteCapCaptureGroups(groupsX, groupsY, groupsZ, indirectAddress);
        if (!_dispatchInputDumpPending || hash != DispatchInputDumpHash || DispatchInputDumpDirectory is not { } directory)
        {
            return;
        }

        _dispatchInputDumpPending = false;
        if (indirectAddress != 0)
        {
            Span<uint> groups = stackalloc uint[3];
            if (TryReadGuest(indirectAddress, System.Runtime.InteropServices.MemoryMarshal.AsBytes(groups)))
            {
                (groupsX, groupsY, groupsZ) = (groups[0], groups[1], groups[2]);
            }
        }

        File.AppendAllText(Path.Combine(directory, "index.txt"),
            $"  groups={groupsX}x{groupsY}x{groupsZ}{(indirectAddress != 0 ? $" indirect=0x{indirectAddress:X}" : string.Empty)}" +
            $" threads={(_pendingComputePipeline is { } entry ? $"{entry.ThreadsPerThreadgroup.Width}x{entry.ThreadsPerThreadgroup.Height}x{entry.ThreadsPerThreadgroup.Depth}" : "?")}\n");
    }

    // A step-cap report of the dumped program: keep the ring as it is.
    private void NoteStepCapForDispatchInputs(ulong hash, uint hits)
    {
        FreezeDispatchInputs(hash, $"step cap hit (invocations={hits})");
        CaptureCap(hash, hits);
    }

    // Something went wrong for the dumped program (a step cap, a buffer bound as null): keep the ring as it is, its newest
    // slot holding the dispatch it went wrong for.
    private void FreezeDispatchInputs(ulong hash, string reason)
    {
        if (hash != DispatchInputDumpHash || _dispatchInputDumpFrozen || DispatchInputDumpDirectory is not { } directory)
        {
            return;
        }

        _dispatchInputDumpFrozen = true;
        var last = _dispatchInputDumps - 1;
        var message = $"[METAL-V2][DISPATCH-INPUTS] 0x{hash:X16}: {reason}: ring frozen, newest " +
            $"seen={last} slot={(last < 0 ? -1 : last % DispatchInputRingSlots)}";
        Console.Error.WriteLine(message);
        try
        {
            File.AppendAllText(Path.Combine(directory, "index.txt"), message + "\n");
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
        }
    }
}

// SHARPEMU_METAL_V2_DUMP_WRITE_WATCH=<hash>[,<hash>...] (diagnostic): around each dispatch of those programs the host waits
// for the GPU, reads the first WriteWatchBytes of every buffer the dispatch writes, and after the dispatch has run reads them
// again; a change is logged with the bytes before and after. A program that writes record 0 of a buffer whose start holds
// something else (one title's BVH node buffers start at their "PSR_BVHL" header) shows up as a change there.
internal sealed partial class MetalRenderHost
{
    private const int WriteWatchBytes = 64;
    private const int MaxWriteWatchReports = 48;

    private static readonly HashSet<ulong> WriteWatchHashes = ParseDumpBufferHashesFrom("SHARPEMU_METAL_V2_DUMP_WRITE_WATCH");

    private readonly List<(ulong Hash, int Index, ulong Address, byte[] Before)> _writeWatchPending = new();
    private int _writeWatchReports;
    private long _writeWatchDispatches;

    private void BeginWriteWatch(MetalStageBindings stage, ShaderResourceInfo info, ResourceSnapshot snapshot)
    {
        if (WriteWatchHashes.Count == 0 || !WriteWatchHashes.Contains(stage.Program.Hash) || _writeWatchReports >= MaxWriteWatchReports)
        {
            return;
        }

        FlushAndWaitForGpu(MetalWaitReason.Other);
        _writeWatchPending.Clear();
        for (var index = 0; index < snapshot.Buffers.Length && index < info.Buffers.Count; index++)
        {
            var words = snapshot.Buffers[index];
            if (!info.Buffers[index].Written || words.Length < 4)
            {
                continue;
            }

            var address = (words[0] | ((ulong)(words[1] & 0xFFFF) << 32)) & 0x0000_FFFF_FFFF_FFFFul;
            var before = new byte[WriteWatchBytes];
            if (address != 0 && _memory.TryRead(address, before))
            {
                _writeWatchPending.Add((stage.Program.Hash, index, address, before));
            }
        }
    }

    private void EndWriteWatch(string groups)
    {
        if (_writeWatchPending.Count == 0)
        {
            return;
        }

        _writeWatchDispatches++;
        FlushAndWaitForGpu(MetalWaitReason.Other);
        var after = new byte[WriteWatchBytes];
        foreach (var (hash, index, address, before) in _writeWatchPending)
        {
            if (!_memory.TryRead(address, after) || after.AsSpan().SequenceEqual(before))
            {
                continue;
            }

            if (++_writeWatchReports > MaxWriteWatchReports)
            {
                break;
            }

            FreezeDispatchInputs(hash, $"write watch: buffer {index} at 0x{address:X} changed its first {WriteWatchBytes} bytes");
            Console.Error.WriteLine(
                $"[METAL-V2][WRITE-WATCH] hash=0x{hash:X16} buffer {index} at 0x{address:X} changed its first {WriteWatchBytes} bytes " +
                $"(dispatch {groups}, watched dispatches {_writeWatchDispatches}, serial {SubmissionSerial})\n" +
                $"  before {Convert.ToHexString(before)}\n  after  {Convert.ToHexString(after)}");
        }

        _writeWatchPending.Clear();
    }
}

// SHARPEMU_METAL_V2_TRACE_BUFFER_USERS=<hex address>[,<hex address>...] (diagnostic): every draw or dispatch that binds a
// buffer covering one of those guest addresses is logged ([METAL-V2][BUFFER-USER] flip, serial, program, buffer index,
// written or read, the V# range), up to MaxBufferUserLines lines. Which programs write a GPU-built list and which read
// it, frame by frame: one title's sun-mask kernel 0x70F8FD6AF197F990 runs once per frame over one tile
// category of a list some classifier builds, and the other categories' tiles stay black.
internal sealed partial class MetalRenderHost
{
    private const int MaxBufferUserLines = 4000;

    private static readonly ulong[] TracedBufferUsers =
        (Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_TRACE_BUFFER_USERS") ?? string.Empty)
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(static text => ulong.TryParse(text.Replace("0x", string.Empty, StringComparison.OrdinalIgnoreCase),
                NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var address) ? address : 0UL)
            .Where(static address => address != 0)
            .ToArray();

    private int _bufferUserLines;

    private void TraceBufferUsers(MetalStageBindings stage, ShaderResourceInfo info, ResourceSnapshot snapshot)
    {
        if (TracedBufferUsers.Length == 0 || _bufferUserLines >= MaxBufferUserLines)
        {
            return;
        }

        for (var index = 0; index < snapshot.Buffers.Length; index++)
        {
            var words = snapshot.Buffers[index];
            if (words.Length < 4)
            {
                continue;
            }

            var start = (words[0] | ((ulong)(words[1] & 0xFFFF) << 32)) & 0x0000_FFFF_FFFF_FFFFul;
            var stride = (words[1] >> 16) & 0x3FFFu;
            var size = stride == 0 ? (ulong)words[2] : (ulong)stride * words[2];
            foreach (var traced in TracedBufferUsers)
            {
                if (start == 0 || traced < start || traced >= start + Math.Max(size, 1))
                {
                    continue;
                }

                var written = index < info.Buffers.Count && info.Buffers[index].Written;
                Console.Error.WriteLine(
                    $"[METAL-V2][BUFFER-USER] flip={Interlocked.Read(ref _flips)} serial={SubmissionSerial} hash=0x{stage.Program.Hash:X16} " +
                    $"b{index} {(written ? "WRITE" : "read")} 0x{start:X}+0x{size:X}/{stride} traced=0x{traced:X} " +
                    $"ud=[{string.Join(',', snapshot.UserData.ToArray().Take(8).Select(static word => $"{word:X8}"))}]");
                if (++_bufferUserLines >= MaxBufferUserLines)
                {
                    return;
                }
            }
        }
    }
}
