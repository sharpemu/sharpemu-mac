// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>Runs one guest thread's code through the translator. Not safe for use by two threads at once.</summary>
public sealed unsafe partial class GuestRunner : IDisposable
{
    private readonly GuestCode _code;
    private readonly ReturnStack _returns;
    private readonly GCHandle _self;
    private readonly GuestState* _state;

    /// <summary>For <see cref="GuestExit.MemoryFault"/>: the host instruction, or 0 when managed code did the access.</summary>
    private nint _faultSite;
    private bool _faultIsMisaligned;
    private bool _disposed;

    /// <param name="code">The translations, shared with the other threads of the same guest. Must outlive this.</param>
    public GuestRunner(GuestCode code)
    {
        _code = code;
        _state = (GuestState*)NativeMemory.AlignedAlloc((nuint)sizeof(GuestState), 64);
        *_state = default;
        _state->Flags = 0;
        _state->Fpcr = code.AlternateFloat ? GuestState.AlternateFloat : 0;
        _state->Mxcsr = 0x1F80;
        _state->X87 = X87State.Initial;
        _state->Moved = code.Moved;
        _state->ExitStub = (ulong)code.ExitStub;
        _state->DispatchStub = (ulong)code.DispatchStub;
        _state->ReturnMissStub = (ulong)code.ReturnMissStub;
        _state->DispatchTable = code.Table;
        _state->Spin.Limit = long.MaxValue;
        _returns = new ReturnStack(code.DispatchStub);
        _state->ReturnStack = _returns.Start;
        _self = GCHandle.Alloc(this, GCHandleType.Weak);
    }

    public GuestCode Code => _code;

    public GuestState* State => _state;

    /// <summary>The instruction at Rip, for the caller that has to carry out what <see cref="Run"/> left to it.</summary>
    public Instruction Instruction => _code.InstructionAt(_state->Rip);

    /// <summary>
    /// Asked when guest code cannot access an address: (address, is a write). True means the access is possible now
    /// and runs again; false ends <see cref="Run"/> with <see cref="GuestExit.MemoryFault"/>. It runs on the guest's
    /// thread, inside a signal handler, but never while that thread holds a lock.
    /// </summary>
    public Func<ulong, bool, bool>? FaultResolver { get; set; }

    /// <summary>
    /// Has <see cref="Run"/> return <see cref="GuestExit.Spinning"/> when the guest has done nothing but wait for as long
    /// as <paramref name="limit"/>: it has gone round a short loop with a pause instruction, and there was never more than
    /// <paramref name="gap"/> between two of those. Without this it never does.
    /// </summary>
    public void LimitSpinning(TimeSpan limit, TimeSpan gap)
    {
        _state->Spin.Limit = TicksOf(limit);
        _state->Spin.Gap = TicksOf(gap);

        static ulong TicksOf(TimeSpan time) => (ulong)(time.TotalSeconds * HostThread.CounterFrequency);
    }

    /// <summary>Has the next pause of a waiting guest begin a new wait. A sleep of the thread does that by itself.</summary>
    public void BeginNewWait() => _state->Spin.Last = 0;

    /// <summary>
    /// For a runner that has served another guest thread: forgets what that has left behind and <see cref="State"/> does
    /// not show, the direction flag and a wait.
    /// </summary>
    public void BeginThread()
    {
        _state->Direction = 0;
        BeginNewWait();
    }

    /// <summary>
    /// Runs from <see cref="GuestState.Rip"/> until a stop address or something the translator cannot
    /// finish itself.
    /// </summary>
    public GuestExit Run()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _isRunning = true;
        var exit = RunToExit();
        _isRunning = false;
        return exit;
    }

    private GuestExit RunToExit()
    {
        if (_code.IsStop(_state->Rip))
        {
            return GuestExit.StopAddress;
        }

        // Usually the host has just done what a stop address stands for and returned to its caller.
        var host = (nint)ReturnStack.TakeIfNewest(ref _state->ReturnStack, _state->Rip);
        var missed = false;
        while (true)
        {
            if (host == 0)
            {
                if (_code.IsStop(_state->Rip))
                {
                    return GuestExit.StopAddress;
                }

                host = _code.Find(_state->Rip, missed);
                if (host == 0)
                {
                    return GuestExit.UnmappedCode;
                }
            }

            var record = GuestFaults.Current;
            GuestFaults.Attach(record, GCHandle.ToIntPtr(_self));
            record->CodeStart = _code.Memory.Start;
            record->CodeEnd = _code.Memory.End;
            ((delegate* unmanaged<GuestState*, nint, void>)_code.EnterStub)(_state, host);
            record->CodeEnd = 0;
            host = 0;
            missed = _state->Exit == GuestExit.NeedsTranslation;
            switch (_state->Exit)
            {
                case GuestExit.NeedsTranslation:
                    continue;
                case GuestExit.Requested when TakeOwnRequests():
                    continue;
                case GuestExit.Stale:
                    _state->Rip = _code.GuestAddressOf((nint)_state->Rip);
                    continue;
                case GuestExit.MemoryFault when _faultIsMisaligned && _code.Note(_state->Rip, SiteNeed.Barriers, _faultSite):
                    continue;
                case GuestExit.MemoryFault when _code.Moved.Contains(_state->FaultAddress) && _code.Note(_state->Rip, SiteNeed.LookUp, _faultSite):
                    continue;
                case GuestExit.MemoryFault when StringMove.Moves(Instruction) && StringMove.TryChunk(Instruction, _state, record):
                    continue;
                case GuestExit.WideDivide:
                    if (!TryWideDivide())
                    {
                        return GuestExit.DivideError;
                    }

                    continue;
                case GuestExit.Managed:
                    if (!TryRunManaged(record, out var failure))
                    {
                        return failure;
                    }

                    continue;
                default:
                    return _state->Exit;
            }
        }
    }

    /// <summary>
    /// Writes guest memory for something the caller does in place of the code at <see cref="GuestState.Rip"/>, on the
    /// thread that runs it. False means that this faulted: the state then says where, as after
    /// <see cref="GuestExit.MemoryFault"/>, and part of the bytes may be written.
    /// </summary>
    public bool TryWrite(ulong address, ReadOnlySpan<byte> bytes)
    {
        fixed (byte* from = bytes)
        {
            return Copy((void*)_state->Moved.ToHost(address), from, bytes.Length);
        }
    }

    /// <summary>Reads guest memory. See <see cref="TryWrite"/>.</summary>
    public bool TryRead(ulong address, Span<byte> bytes)
    {
        fixed (byte* to = bytes)
        {
            return Copy(to, (void*)_state->Moved.ToHost(address), bytes.Length);
        }
    }

    private bool Copy(void* to, void* from, int bytes)
    {
        var record = GuestFaults.Current;
        GuestFaults.Attach(record, GCHandle.ToIntPtr(_self));
        return ManagedCode.Copy(_state, record, to, from, bytes);
    }

    /// <summary>Decides about a fault in this runner's code. False means the thread is made to leave it.</summary>
    internal bool TryResolve(GuestFaults.Fault* fault)
    {
        if (fault->IsMisaligned != 0 && fault->Pc != 0 && _code.DetourAround((nint)fault->Pc, out var hasNewer) is not 0 and var detour)
        {
            if (hasNewer)
            {
                Interlocked.Or(ref _state->ExitRequested, GuestState.LeaveRegion);
            }

            fault->Pc = (ulong)detour;
            return true;
        }

        // An instruction that changes memory writes it to x86, and may read it first to ARM64.
        if (fault->IsWrite == 0 && fault->Pc != 0 && ChangesMemory(_code.InstructionAt(_code.GuestAddressOf((nint)fault->Pc))))
        {
            fault->IsWrite = 1;
        }

        if (fault->IsMisaligned == 0 && FaultResolver?.Invoke(fault->Address, fault->IsWrite != 0) == true)
        {
            return true;
        }

        if (fault->Pc != 0)
        {
            _state->FaultAddress = fault->Address;
            _state->FaultIsWrite = fault->IsWrite;
            _faultSite = (nint)fault->Pc;
            _faultIsMisaligned = fault->IsMisaligned != 0;

            // As if the code itself had jumped to the exit stub.
            fault->Registers[17] = _code.GuestAddressOf((nint)fault->Pc);
            fault->Registers[16] = (uint)GuestExit.MemoryFault;
            fault->Pc = _state->ExitStub;
        }

        return false;
    }

    /// <summary>
    /// Whether any access of an instruction is a write to x86. One with an operand that it only reads and another that it
    /// only writes, like movs, makes plain accesses, which say themselves which of the two they are.
    /// </summary>
    private static bool ChangesMemory(in Instruction instruction)
    {
        var (reads, writes) = (false, false);
        foreach (var memory in new InstructionInfoFactory().GetInfo(instruction).GetUsedMemory())
        {
            if (memory.Access is OpAccess.ReadWrite or OpAccess.ReadCondWrite)
            {
                return true;
            }

            reads |= memory.Access is OpAccess.Read or OpAccess.CondRead;
            writes |= memory.Access is OpAccess.Write or OpAccess.CondWrite;
        }

        return writes && !reads;
    }

    /// <summary>Carries out the instructions for managed code at Rip. False means that the run ends with the one then at Rip.</summary>
    private bool TryRunManaged(GuestFaults.Record* record, out GuestExit failure)
    {
        failure = default;
        foreach (var instruction in _code.ManagedRunAt(_state->Rip))
        {
            if (!ManagedCode.TryExecute(instruction, _state, record, out failure))
            {
                return false;
            }

            _state->Rip = instruction.NextIP;
        }

        return true;
    }

    /// <summary>Finishes div and idiv with a 128-bit dividend. False means the CPU would raise #DE.</summary>
    private bool TryWideDivide()
    {
        var instruction = _code.InstructionAt(_state->Rip);
        var divisor = _state->Divisor;
        if (instruction.Mnemonic == Mnemonic.Div)
        {
            var dividend = new UInt128(_state->Gpr[2], _state->Gpr[0]);
            var (quotient, remainder) = UInt128.DivRem(dividend, divisor);
            if (quotient > ulong.MaxValue)
            {
                return false;
            }

            _state->Gpr[0] = (ulong)quotient;
            _state->Gpr[2] = (ulong)remainder;
        }
        else
        {
            var dividend = new Int128(_state->Gpr[2], _state->Gpr[0]);
            if (dividend == Int128.MinValue && (long)divisor == -1)
            {
                return false;
            }

            var (quotient, remainder) = Int128.DivRem(dividend, (long)divisor);
            if (quotient > long.MaxValue || quotient < long.MinValue)
            {
                return false;
            }

            _state->Gpr[0] = (ulong)(long)quotient;
            _state->Gpr[2] = (ulong)(long)remainder;
        }

        _state->Rip = instruction.NextIP;
        return true;
    }

    public void Dispose()
    {
        // Not under a request of another thread.
        lock (_captureGate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
        }

        _returns.Dispose();
        _self.Free();
        NativeMemory.AlignedFree(_state);
        NativeMemory.AlignedFree(_captured);
    }
}
