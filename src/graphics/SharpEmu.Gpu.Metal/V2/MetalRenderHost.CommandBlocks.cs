// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

// Where the host tells MetalCommandBlocks what it needs to know (SHARPEMU_METAL_V2_COMMANDS_APART): the command buffers of the
// graphics queue as the stream walks them, the end of each submission, the waits a program is judged by, and when to compare.
// =verify waits as =0 does and compares every time, so it says for a title whether =1 would ever have been wrong.
//
// Only the graphics queue's: its stream is long, and one wait in it leaves the GPU with nothing. The constants of the compute
// queues' dispatches have their own way (MetalRenderHost.ConstantReads.cs).
internal sealed partial class MetalRenderHost
{
    private const int GraphicsQueue = 0;

    private readonly MetalCommandBlocks _commandBlocks;
    private readonly List<(ulong Writer, ulong Bytes, ulong Serial)> _commandWriters = [];
    private Func<ulong>? _commandBlocksSerial;

    // The submission the stream walks; its thread's alone.
    private (int Queue, ulong Submission) _walkedSubmission = (-1, 0);

    // Waits a read had to make while a write left out was still pending: what stands behind the wait that is gone.
    private long _commandWaitsBehind, _commandWaitsBehindTicks;
    private (ulong Address, ulong Size, ulong Reader, string? Stage, MetalGpuWriteOrigin Origin) _commandWaitBehind;

    /// <summary>Tests: how the blocks compared, and the proofs a program needs.</summary>
    internal MetalCommandBlocks CommandBlocks => _commandBlocks;

    private MetalCommandBlocks CreateCommandBlocks() => new((address, bytes) => _memory.TryRead(address, bytes))
    {
        // As a constant read ahead (NoteAwaited): a wait here would have left nothing pending up to this write.
        LeftOut = serial => NoteAwaited(serial, _gpuWrites.LastSequence),
    };

    // The stream begins a slice, before any of its packets are read.
    private void WalkSubmission(int queueId, ulong submissionId)
    {
        _walkedSubmission = (queueId, submissionId);
        if (queueId == GraphicsQueue && LiveSwitches.CommandsApart.Value != 0)
        {
            var (address, dwords) = CommandStream.RunningCommands;
            _commandBlocks.Enter(queueId, submissionId, address, (ulong)dwords * sizeof(uint));
        }
    }

    // A buffer the running submission calls or chains to, before its first packet is read.
    void SharpEmu.Libs.Gpu.GpuCommands.ICommandStreamHost.NoteCalledCommands(ulong address, uint dwordCount)
    {
        if (_walkedSubmission.Queue == GraphicsQueue && LiveSwitches.CommandsApart.Value != 0)
        {
            _commandBlocks.Enter(GraphicsQueue, _walkedSubmission.Submission, address, (ulong)dwordCount * sizeof(uint));
        }
    }

    // The stream has walked all of the submission. The worker may still be recording it.
    void SharpEmu.Libs.Gpu.GpuCommands.ICommandStreamHost.EndSubmission(int queueId, ulong submissionId)
    {
        if ((queueId != GraphicsQueue || _commandBlocks.Count == 0) && !Volatile.Read(ref _constantBlocksEntered) ||
            PostOrderingToWorker(() => LeaveSubmission(queueId, submissionId)))
        {
            return;
        }

        DrainDraws();
        LeaveSubmission(queueId, submissionId);
    }

    private void LeaveSubmission(int queueId, ulong submissionId)
    {
        CheckCommandBlocks();
        var serial = _commandBuffer != 0 ? _submissionSerial : _previousSerial;
        if (queueId == GraphicsQueue && _commandBlocks.Leave(queueId, submissionId, serial))
        {
            _gpuWrites.ForgetApart();
        }

        if (_constantBlocks.Leave(queueId, submissionId, serial))
        {
            _gpuWrites.ForgetApart(constants: true);
        }
    }

    // With every command buffer opened, before a submission's blocks are left, and behind a wait.
    internal void CheckCommandBlocks()
    {
        if (_commandBlocks.Check(_commandBlocksSerial ??= () => CompletedSerial) is { } refused)
        {
            _gpuWrites.ForgetApart(refused);
        }

        if (_constantBlocks.Check(_commandBlocksSerial ??= () => CompletedSerial) is { } refusedConstants)
        {
            _gpuWrites.ForgetApart(refusedConstants, constants: true);
        }
    }

    // A read is about to wait for whole bindings alone, in command memory: their programs are judged by what the wait changes.
    private bool WatchCommandWait(ulong address, ulong size)
    {
        var completed = CompletedSerial;
        if (LiveSwitches.CommandsApart.Value == 0 || size == 0 || !_commandBlocks.Holds(address, address + size) ||
            !_gpuWrites.TryListWholeBindings(address, size, completed, _commandWriters))
        {
            return false;
        }

        var watched = false;
        foreach (var write in _commandWriters)
        {
            watched |= _commandBlocks.Watch(address, address + size, write.Writer, write.Serial, completed);
        }

        return watched;
    }

    private void NoteWaitBehindApart(ulong address, ulong size, long started)
    {
        _commandWaitsBehind++;
        _commandWaitsBehindTicks += System.Diagnostics.Stopwatch.GetTimestamp() - started;
        _commandWaitBehind = (address, size, SharpEmu.ShaderCompiler.Resources.MaterializingShader.Hash,
            SharpEmu.HLE.GuestMemory.GuestReadContext.ShaderStage, _gpuWrites.LastMatch.Origin);
    }

    // The host stores into guest memory itself, on whatever thread: a compared block that differs there is no surprise. Noted
    // before it, for a comparison right behind it, and again after it, for a copy made in between that forgot the first.
    private bool StoreGuest(ulong address, ReadOnlySpan<byte> bytes)
    {
        if (bytes.IsEmpty)
        {
            return _memory.TryWrite(address, bytes);
        }

        var end = address + (ulong)bytes.Length;
        _commandBlocks.NoteWrite(address, end, 0);
        _constantBlocks.NoteWrite(address, end, 0);
        var stored = _memory.TryWrite(address, bytes);
        _commandBlocks.NoteWrite(address, end, 0);
        _constantBlocks.NoteWrite(address, end, 0);
        NoteHeapHostStore(address, end);
        return stored;
    }

    private void PrintCommandBlocks()
    {
        if (LiveSwitches.CommandsApart.Value != 0 || _commandBlocks.Count != 0)
        {
            Console.Error.WriteLine(DescribeCommandBlocks());
            _commandWaitsBehind = _commandWaitsBehindTicks = 0;
        }
    }

    internal string DescribeCommandBlocks() =>
        $"[METAL-V2][COMMANDS-APART] mode={LiveSwitches.CommandsApart.Text} {_commandBlocks.TakeCounters()} " +
        FormattableString.Invariant($"waits_behind={_commandWaitsBehind}/{_commandWaitsBehindTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency:0.0}ms ") +
        $"last=0x{_commandWaitBehind.Address:X}+0x{_commandWaitBehind.Size:X}/{_commandWaitBehind.Origin}/0x{_commandWaitBehind.Reader:X}/{_commandWaitBehind.Stage}";
}
