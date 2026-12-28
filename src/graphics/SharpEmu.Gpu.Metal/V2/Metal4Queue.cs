// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// A Metal 4 queue, with what the classic API's queue did unasked: memory for commands (<see cref="Metal4Commands"/>),
/// residency and lifetime of what they name (<see cref="Metal4Resources"/>), and small constants.
/// </summary>
internal sealed unsafe class Metal4Queue
{
    /// <summary>The bytes of one block of constants.</summary>
    internal const int ConstantBlockBytes = 256 << 10;

    // Native command buffers completed since an idle one was last used, before it goes: a busier scene left it.
    internal const long IdleUses = 1024;

    private readonly object _gate = new();
    private readonly object _commitGate = new();
    private readonly nint _device;
    private readonly nint _queue;
    private readonly List<Metal4Recording> _recordings = new();
    private readonly Stack<Metal4Recording> _idle = new();
    private readonly List<Metal4Commands> _commands = new();
    // Taken from the end, so what lies at the front is what the queue has not needed for longest.
    private readonly List<Metal4Commands> _idleCommands = new();
    private readonly List<nint> _constants = new();
    private readonly Stack<Metal4ConstantBlock> _idleConstants = new();
    private readonly nint _constantSet;
    private readonly List<nint> _residencySets = new();
    private nint _classicQueue;
    private int _running;
    private int _commandsMade;
    private long _completed;
    private bool _released;

    private Metal4Queue(nint device, nint queue)
    {
        _device = device;
        _queue = queue;
        Resources = new Metal4Resources(device);
        _constantSet = MetalResidencySets.Create(device, "constants");
        AddResidencySet(Resources.Set);
        AddResidencySet(_constantSet);
    }

    public static Metal4Queue? TryCreate(nint device)
    {
        var queue = MetalNative.Send(device, Sel.NewQueue);
        return queue == 0 ? null : new Metal4Queue(device, queue);
    }

    public nint Handle => _queue;

    public nint Device => _device;

    /// <summary>What the queue's work names.</summary>
    public Metal4Resources Resources { get; }

    /// <summary>Held while one command buffer's parts go to the queue, so that another's do not come between them.</summary>
    public object CommitGate => _commitGate;

    /// <summary>Native command buffers there are, and all there ever were (tests).</summary>
    internal (int Kept, int Made) Commands
    {
        get
        {
            lock (_gate)
            {
                return (_commands.Count, _commandsMade);
            }
        }
    }

    public void AddResidencySet(nint set)
    {
        // Its owner may let go of it before the queue does, which takes it out again at its end.
        MetalNative.SendVoid(set, Sel.Retain);
        lock (_gate)
        {
            _residencySets.Add(set);
            MetalNative.SendVoid(_queue, Sel.AddResidencySet, set);
            if (_classicQueue != 0)
            {
                MetalNative.SendVoid(_classicQueue, Sel.AddResidencySet, set);
            }
        }
    }

    /// <summary>
    /// A queue of the classic API for the few passes Metal 4 has no form of (<see cref="Metal4CommandBuffer.ClassicPart"/>).
    /// </summary>
    public nint ClassicQueue()
    {
        lock (_gate)
        {
            if (_classicQueue == 0)
            {
                _classicQueue = MetalNative.Send(_device, Sel.NewClassicQueue);
                if (_classicQueue == 0)
                {
                    throw GpuFatal.Fatal("A classic Metal queue could not be made beside the Metal 4 one.");
                }

                foreach (var set in _residencySets)
                {
                    MetalNative.SendVoid(_classicQueue, Sel.AddResidencySet, set);
                }
            }

            return _classicQueue;
        }
    }

    public Metal4CommandBuffer NewCommandBuffer()
    {
        Metal4Recording recording;
        lock (_gate)
        {
            if (_released)
            {
                throw GpuFatal.Fatal("A command buffer was asked of a released Metal 4 queue.");
            }

            _running++;
            if (!_idle.TryPop(out recording!))
            {
                recording = new Metal4Recording(this);
                _recordings.Add(recording);
            }
        }

        return new Metal4CommandBuffer(this, recording);
    }

    /// <summary>
    /// A command buffer is done with its recording: completed, or dropped without a commit. Its native ones are back already.
    /// </summary>
    public void Recycle(Metal4Recording recording)
    {
        recording.Reset();
        bool last;
        lock (_gate)
        {
            _idle.Push(recording);
            last = --_running == 0 && _released;
        }

        if (last)
        {
            Dispose();
        }
    }

    /// <summary>A native command buffer that takes commands, given back through <see cref="ReturnCommands"/>.</summary>
    public Metal4Commands TakeCommands()
    {
        Metal4Commands commands;
        lock (_gate)
        {
            if (_idleCommands.Count != 0)
            {
                commands = _idleCommands[^1];
                _idleCommands.RemoveAt(_idleCommands.Count - 1);
            }
            else
            {
                commands = new Metal4Commands(_device);
                _commands.Add(commands);
                _commandsMade++;
            }
        }

        commands.Begin();
        return commands;
    }

    /// <summary>The GPU is done with a native command buffer, or never got it.</summary>
    public void ReturnCommands(Metal4Commands commands)
    {
        var drop = commands.Reset() ? null : commands;
        lock (_gate)
        {
            _completed++;
            if (drop is null)
            {
                commands.IdleSince = _completed;
                _idleCommands.Add(commands);
                if (_completed - _idleCommands[0].IdleSince > IdleUses)
                {
                    drop = _idleCommands[0];
                    _idleCommands.RemoveAt(0);
                }
            }

            if (drop is not null)
            {
                _commands.Remove(drop);
            }
        }

        drop?.Dispose();
    }

    /// <summary>
    /// Frees what is only kept because nothing has needed its place yet: objects their owners have let go of, and command
    /// memory no recording holds. For when the device has run out.
    /// </summary>
    public void ReleaseUnused()
    {
        Metal4Commands[] idle;
        lock (_gate)
        {
            idle = [.. _idleCommands];
            _idleCommands.Clear();
            foreach (var commands in idle)
            {
                _commands.Remove(commands);
            }
        }

        foreach (var commands in idle)
        {
            commands.Dispose();
        }

        Resources.ReleaseDropped();
    }

    public Metal4ConstantBlock TakeConstantBlock()
    {
        lock (_gate)
        {
            if (_idleConstants.TryPop(out var block))
            {
                return block;
            }

            var buffer = MetalNative.SendNewBuffer(
                _device, Sel.NewBuffer, ConstantBlockBytes, Mtl.ResourceStorageModeShared | Mtl.ResourceHazardTrackingModeUntracked);
            if (buffer == 0)
            {
                throw GpuFatal.Fatal($"{ConstantBlockBytes} bytes for shader constants could not be allocated.");
            }

            _constants.Add(buffer);
            MetalNative.SendVoid(_constantSet, Sel.AddAllocation, buffer);
            MetalNative.SendVoid(_constantSet, Sel.Commit);
            return new Metal4ConstantBlock(
                (byte*)MetalNative.Send(buffer, Sel.Contents), MetalNative.SendGpuAddress(buffer, Sel.GpuAddress));
        }
    }

    public void ReturnConstantBlocks(List<Metal4ConstantBlock> blocks)
    {
        lock (_gate)
        {
            foreach (var block in blocks)
            {
                _idleConstants.Push(block);
            }
        }

        blocks.Clear();
    }

    /// <summary>The owner is done with the queue. What it committed still runs; the last of it takes the queue along.</summary>
    public void Release()
    {
        lock (_gate)
        {
            if (_released)
            {
                return;
            }

            _released = true;
            if (_running != 0)
            {
                return;
            }
        }

        Dispose();
    }

    private void Dispose()
    {
        foreach (var recording in _recordings)
        {
            recording.Dispose();
        }

        foreach (var commands in _commands)
        {
            commands.Dispose();
        }

        foreach (var set in _residencySets)
        {
            MetalNative.SendVoid(_queue, Sel.RemoveResidencySet, set);
            if (_classicQueue != 0)
            {
                MetalNative.SendVoid(_classicQueue, Sel.RemoveResidencySet, set);
            }

            MetalNative.SendVoid(set, Sel.Release);
        }

        Resources.Dispose();
        MetalNative.SendVoid(_constantSet, Sel.Release);
        foreach (var buffer in _constants)
        {
            MetalNative.SendVoid(buffer, Sel.Release);
        }

        if (_classicQueue != 0)
        {
            MetalNative.SendVoid(_classicQueue, Sel.Release);
        }

        MetalNative.SendVoid(_queue, Sel.Release);
    }

    private static class Sel
    {
        public static readonly nint NewQueue = MetalNative.Selector("newMTL4CommandQueue");
        public static readonly nint NewClassicQueue = MetalNative.Selector("newCommandQueue");
        public static readonly nint NewBuffer = MetalNative.Selector("newBufferWithLength:options:");
        public static readonly nint Contents = MetalNative.Selector("contents");
        public static readonly nint GpuAddress = MetalNative.Selector("gpuAddress");
        public static readonly nint AddAllocation = MetalNative.Selector("addAllocation:");
        public static readonly nint Commit = MetalNative.Selector("commit");
        public static readonly nint AddResidencySet = MetalNative.Selector("addResidencySet:");
        public static readonly nint RemoveResidencySet = MetalNative.Selector("removeResidencySet:");
        public static readonly nint Retain = MetalNative.Selector("retain");
        public static readonly nint Release = MetalNative.Selector("release");
    }
}

/// <summary>Memory the CPU writes shader constants to and the GPU reads them from.</summary>
internal readonly unsafe struct Metal4ConstantBlock(byte* contents, ulong address)
{
    public readonly byte* Contents = contents;
    public readonly ulong Address = address;
}
