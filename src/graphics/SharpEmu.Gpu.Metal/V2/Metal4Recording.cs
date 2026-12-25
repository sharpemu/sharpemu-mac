// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// What recording one command buffer needs, reused by one after another: argument tables, constants, and the objects its
/// work names.
/// </summary>
internal sealed unsafe class Metal4Recording
{
    /// <summary>The most Metal binds per stage.</summary>
    private const nuint TableBuffers = 31;
    private const nuint TableTextures = 128;
    private const nuint TableSamplers = 16;

    // Constants are read as anything up to a float4.
    private const int ConstantAlignment = 16;

    // One object the recording named: an open-addressed table, emptied by moving on to the next generation.
    private struct Use
    {
        public nint Handle;
        public ulong Value;
        public nuint Length;
        public int Entry;
        public uint Generation;
        public Metal4ResourceKind Kind;
    }

    // The slots of a table that hold something, a bit each.
    private struct UsedSlots
    {
        public ulong Buffers;
        public UInt128 Textures;
        public ulong Samplers;
    }

    private readonly Metal4Queue _queue;
    private readonly nint[] _tables = new nint[Enum.GetValues<MetalStage>().Length];
    private readonly UsedSlots[] _used = new UsedSlots[Enum.GetValues<MetalStage>().Length];
    private readonly List<Metal4ConstantBlock> _blocks = new();
    private Metal4ConstantBlock _block;
    private int _blockUsed = Metal4Queue.ConstantBlockBytes;
    private Use[] _uses = new Use[1024];
    private uint _generation = 1;
    private int[] _entries = new int[512];
    private int _entryCount;
    private nint _order;
    private ulong _orderValue;

    public Metal4Recording(Metal4Queue queue)
    {
        _queue = queue;
        Encoder = new Metal4Encoder(this);
    }

    /// <summary>The encoder: a command buffer has one open at a time.</summary>
    public Metal4Encoder Encoder { get; }

    /// <summary>The parts of the command buffer, in order.</summary>
    public List<Metal4Part> Parts { get; } = new();

    /// <summary>Sets the command buffer uses besides the queue's, for as long as it records.</summary>
    public List<nint> ResidencySets { get; } = new();

    /// <summary>
    /// The event that orders the parts of the command buffer which the queue's barriers do not reach, its classic parts and
    /// its tile mappings, against the rest.
    /// </summary>
    public nint Order => _order;

    /// <summary>The value the next such part waits for. The one after it is the part's to signal.</summary>
    public ulong NextOrder()
    {
        if (_order == 0)
        {
            _order = Made(MetalNative.Send(_queue.Device, Sel.NewEvent), "event");
        }

        _orderValue += 2;
        return _orderValue - 1;
    }

    /// <summary>Those of <see cref="ResidencySets"/> that parts recorded before they were named need too.</summary>
    public List<nint> LateResidencySets { get; } = new();

    private static nint Made(nint handle, string what) =>
        handle != 0 ? handle : throw GpuFatal.Fatal($"Metal 4 {what} could not be made.");

    /// <summary>
    /// The argument table of a stage. The encoder reads it at each draw or dispatch, so one table serves every encoder of
    /// the recording, and changing it later leaves what was recorded alone.
    /// </summary>
    public nint Table(MetalStage stage)
    {
        ref var table = ref _tables[(int)stage];
        if (table == 0)
        {
            table = NewTable();
        }

        return table;
    }

    public void SetAddress(MetalStage stage, ulong address, nuint index)
    {
        _used[(int)stage].Buffers |= 1UL << (int)index;
        Metal4Native.SendSetValue(Table(stage), Sel.SetAddress, address, index);
    }

    public void SetTexture(MetalStage stage, ulong id, nuint index)
    {
        _used[(int)stage].Textures |= UInt128.One << (int)index;
        Metal4Native.SendSetValue(Table(stage), Sel.SetTexture, id, index);
    }

    public void SetSampler(MetalStage stage, ulong id, nuint index)
    {
        _used[(int)stage].Samplers |= 1UL << (int)index;
        Metal4Native.SendSetValue(Table(stage), Sel.SetSampler, id, index);
    }

    // What the tables name goes with the command buffer. A shader that reads a slot nobody set is to find nothing there, as
    // in the classic API, rather than an address whose memory is gone.
    private void ClearTables()
    {
        for (var stage = 0; stage < _tables.Length; stage++)
        {
            ref var used = ref _used[stage];
            for (; used.Buffers != 0; used.Buffers &= used.Buffers - 1)
            {
                Metal4Native.SendSetValue(_tables[stage], Sel.SetAddress, 0, (nuint)BitOperations.TrailingZeroCount(used.Buffers));
            }

            for (; used.Textures != 0; used.Textures &= used.Textures - 1)
            {
                Metal4Native.SendSetValue(_tables[stage], Sel.SetTexture, 0, (nuint)UInt128.TrailingZeroCount(used.Textures));
            }

            for (; used.Samplers != 0; used.Samplers &= used.Samplers - 1)
            {
                Metal4Native.SendSetValue(_tables[stage], Sel.SetSampler, 0, (nuint)BitOperations.TrailingZeroCount(used.Samplers));
            }
        }
    }

    private nint NewTable()
    {
        var descriptor = MetalNative.Send(MetalNative.Class("MTL4ArgumentTableDescriptor"), Sel.New);
        MetalV2Native.SendVoidValue(descriptor, Sel.SetMaxBuffers, TableBuffers);
        MetalV2Native.SendVoidValue(descriptor, Sel.SetMaxTextures, TableTextures);
        MetalV2Native.SendVoidValue(descriptor, Sel.SetMaxSamplers, TableSamplers);
        nint error = 0;
        var table = MetalNative.Send(_queue.Device, Sel.NewTable, descriptor, ref error);
        MetalNative.SendVoid(descriptor, Sel.Release);
        return Made(table, "argument table");
    }

    /// <summary>Keeps an object resident and alive until the command buffer is done.</summary>
    public void Name(nint handle, Metal4ResourceKind kind) => Find(handle, kind);

    public ulong BufferAddress(nint buffer, nuint offset) =>
        buffer == 0 ? 0 : Find(buffer, Metal4ResourceKind.Buffer).Value + offset;

    /// <summary>The address, and the bytes from there to the buffer's end.</summary>
    public ulong BufferAddress(nint buffer, nuint offset, out nuint length)
    {
        ref var use = ref Find(buffer, Metal4ResourceKind.Buffer);
        length = use.Length > offset ? use.Length - offset : 0;
        return use.Value + offset;
    }

    /// <summary>The resource ID of a texture or a sampler.</summary>
    public ulong ResourceId(nint handle, Metal4ResourceKind kind) => handle == 0 ? 0 : Find(handle, kind).Value;

    private ref Use Find(nint handle, Metal4ResourceKind kind)
    {
        var mask = _uses.Length - 1;
        // Objects are 16 bytes apart at least.
        var slot = (int)(((ulong)handle >> 4) * 0x9E3779B97F4A7C15UL >> (64 - BitOperations.Log2((uint)_uses.Length)));
        while (true)
        {
            ref var use = ref _uses[slot];
            if (use.Generation != _generation)
            {
                return ref Add(slot, handle, kind);
            }

            if (use.Handle == handle)
            {
                if (use.Kind < kind && use.Kind == Metal4ResourceKind.Resident)
                {
                    _queue.Resources.Resolve(use.Entry, kind, out use.Value, out use.Length);
                    use.Kind = kind;
                }

                return ref use;
            }

            slot = (slot + 1) & mask;
        }
    }

    private ref Use Add(int slot, nint handle, Metal4ResourceKind kind)
    {
        if (_entryCount == _entries.Length)
        {
            // Half full: the table grows with the list of what is in it.
            Array.Resize(ref _entries, _entries.Length * 2);
            Grow();
            return ref Find(handle, kind);
        }

        ref var use = ref _uses[slot];
        use.Entry = _queue.Resources.Acquire(handle, kind, out use.Value, out use.Length);
        use.Handle = handle;
        use.Kind = kind;
        use.Generation = _generation;
        _entries[_entryCount++] = use.Entry;
        return ref use;
    }

    private void Grow()
    {
        var old = _uses;
        _uses = new Use[old.Length * 2];
        var mask = _uses.Length - 1;
        foreach (ref readonly var use in old.AsSpan())
        {
            if (use.Generation != _generation)
            {
                continue;
            }

            var slot = (int)(((ulong)use.Handle >> 4) * 0x9E3779B97F4A7C15UL >> (64 - BitOperations.Log2((uint)_uses.Length)));
            while (_uses[slot].Generation == _generation)
            {
                slot = (slot + 1) & mask;
            }

            _uses[slot] = use;
        }
    }

    /// <summary>Copies constants to memory the GPU reads until the command buffer is done, and returns their address.</summary>
    public ulong Constants(nint bytes, nuint length)
    {
        if (length > Metal4Queue.ConstantBlockBytes)
        {
            throw GpuFatal.Fatal($"{length} bytes of shader constants were set at once; {Metal4Queue.ConstantBlockBytes} is the most.");
        }

        var size = ((int)length + ConstantAlignment - 1) & ~(ConstantAlignment - 1);
        if (_blockUsed + size > Metal4Queue.ConstantBlockBytes)
        {
            _block = _queue.TakeConstantBlock();
            _blocks.Add(_block);
            _blockUsed = 0;
        }

        var at = _blockUsed;
        _blockUsed += size;
        new ReadOnlySpan<byte>((void*)bytes, (int)length).CopyTo(new Span<byte>(_block.Contents + at, (int)length));
        return _block.Address + (ulong)at;
    }

    /// <summary>Lets go of what the recording named, once nothing that names it runs any more.</summary>
    public void ReleaseUses()
    {
        if (_entryCount == 0)
        {
            return;
        }

        _queue.Resources.Release(_entries.AsSpan(0, _entryCount));
        _entryCount = 0;
        if (++_generation == 0)
        {
            Array.Clear(_uses);
            _generation = 1;
        }
    }

    /// <summary>Ready for the next command buffer.</summary>
    public void Reset()
    {
        ReleaseUses();
        ClearTables();
        _queue.ReturnConstantBlocks(_blocks);
        _blockUsed = Metal4Queue.ConstantBlockBytes;
        Parts.Clear();
        ResidencySets.Clear();
        LateResidencySets.Clear();
    }

    public void Dispose()
    {
        foreach (var table in _tables)
        {
            if (table != 0)
            {
                MetalNative.SendVoid(table, Sel.Release);
            }
        }

        if (_order != 0)
        {
            MetalNative.SendVoid(_order, Sel.Release);
        }
    }

    private static class Sel
    {
        public static readonly nint New = MetalNative.Selector("new");
        public static readonly nint Release = MetalNative.Selector("release");
        public static readonly nint NewEvent = MetalNative.Selector("newEvent");
        public static readonly nint NewTable = MetalNative.Selector("newArgumentTableWithDescriptor:error:");
        public static readonly nint SetAddress = MetalNative.Selector("setAddress:atIndex:");
        public static readonly nint SetTexture = MetalNative.Selector("setTexture:atIndex:");
        public static readonly nint SetSampler = MetalNative.Selector("setSamplerState:atIndex:");
        public static readonly nint SetMaxBuffers = MetalNative.Selector("setMaxBufferBindCount:");
        public static readonly nint SetMaxTextures = MetalNative.Selector("setMaxTextureBindCount:");
        public static readonly nint SetMaxSamplers = MetalNative.Selector("setMaxSamplerStateBindCount:");
    }
}
