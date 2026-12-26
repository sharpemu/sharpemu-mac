// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Diagnostics;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Core.Cpu.Native;

public sealed unsafe partial class DirectExecutionBackend
{
    /// <summary>SHARPEMU_IDLE_THREADS=0 lets guest threads that wait in a loop keep spinning.</summary>
    internal const string IdleThreadsEnvironmentVariable = "SHARPEMU_IDLE_THREADS";

    private const uint ContextAmd64ControlIntegerFloatingPoint = 0x0010000Bu;
    private const int ContextVectorsOffset = 0x1A0;
    private const int IdleCodeRangeSeconds = 5;
    private const byte CallOpcode = 0xE8;
    private const int CallInstructionBytes = 5;

    // Where a thread goes on that faults on a call TryRedirectCall is writing.
    private static readonly ConcurrentDictionary<ulong, ulong> _changedCalls = new();

    private static readonly int[] _capturedRegisterOffsets =
        [CTX_RAX, CTX_RCX, CTX_RDX, CTX_RBX, CTX_RSP, CTX_RBP, CTX_RSI, CTX_RDI, CTX_R8, CTX_R9, CTX_R10, CTX_R11, CTX_R12, CTX_R13, CTX_R14, CTX_R15];

    private IdleThreadMonitor? _idleThreadMonitor;
    private IReadOnlyList<(ulong Start, ulong End)> _idleCodeRanges = [];
    private long _idleCodeRangesTaken;

    private void StartIdleThreadMonitor()
    {
        if (_idleThreadMonitor is not null)
        {
            return;
        }

        if (Environment.GetEnvironmentVariable(IdleThreadsEnvironmentVariable) == "0")
        {
            Console.Error.WriteLine($"[LOADER][INFO] Idle guest loops keep spinning: {IdleThreadsEnvironmentVariable}=0.");
            return;
        }

        if (!IdleWaitHooks.IsSupported)
        {
            return;
        }

        if (!TryGetThreadSlotOffset(_guestTlsBaseTlsIndex, out var threadPointerSlot))
        {
            Console.Error.WriteLine("[LOADER][WARN] Idle guest loops keep spinning: no inline TLS slot for the guest thread pointer.");
            return;
        }

        _idleThreadMonitor = new IdleThreadMonitor(SnapshotRunningGuestThreads, SnapshotGuestCodeRanges, threadPointerSlot, ChangeGuestCode);
        _idleThreadMonitor.Start();
    }

    /// <summary>
    /// Where a slot from <see cref="IDirectExecutionPlatform.AllocateTlsSlot"/> is, from gs: in the first slots of the
    /// Windows thread block, or in the key array gs points at. False for a slot that one load cannot reach.
    /// </summary>
    internal static bool TryGetThreadSlotOffset(uint slot, out uint offset)
    {
        offset = 0;
        var capabilities = DirectExecutionPlatform.Current.Capabilities;
        if (slot == uint.MaxValue)
        {
            return false;
        }

        if ((capabilities & DirectExecutionCapabilities.EmittedThreadBlockTlsSlots) != 0)
        {
            offset = WindowsTebTlsSlotsOffset + slot * sizeof(ulong);
            return slot < WindowsTebTlsSlotCount;
        }

        offset = slot * sizeof(ulong);
        return (capabilities & DirectExecutionCapabilities.EmittedTlsFastPath) != 0;
    }

    private void StopIdleThreadMonitor() => Interlocked.Exchange(ref _idleThreadMonitor, null)?.Stop();

    private List<IdleThreadMonitor.GuestThread> SnapshotRunningGuestThreads()
    {
        using (LockGate("SnapshotRunningGuestThreads"))
        {
            var running = new List<IdleThreadMonitor.GuestThread>(_guestThreads.Count + _externalGuestThreads.Count);
            foreach (var thread in _guestThreads.Values)
            {
                if (Volatile.Read(ref thread.HostThreadId) is var hostThreadId and not 0)
                {
                    running.Add(new(hostThreadId, thread.Context.FsBase, thread.StackBase, thread.StackBase + thread.StackSize, thread.Name));
                }
            }

            foreach (var thread in _externalGuestThreads.Values)
            {
                if (Volatile.Read(ref thread.HostThreadId) is var hostThreadId and not 0)
                {
                    running.Add(new(hostThreadId, thread.Context.FsBase, 0, 0, thread.Name));
                }
            }

            return running;
        }
    }

    private IReadOnlyList<(ulong Start, ulong End)> SnapshotGuestCodeRanges()
    {
        if (_idleCodeRangesTaken != 0 && Stopwatch.GetElapsedTime(_idleCodeRangesTaken).TotalSeconds < IdleCodeRangeSeconds)
        {
            return _idleCodeRanges;
        }

        var ranges = new List<(ulong Start, ulong End)>();
        if (_cpuContext is not null && TryGetVirtualMemory(_cpuContext, out var memory))
        {
            ranges.AddRange(BuildTlsPatchScanRanges(memory.SnapshotRegions()).Select(static range => (range.Start, range.End)));
        }

        lock (_tlsPatchRangeGate)
        {
            ranges.AddRange(_tlsLoadSlabs.Select(static slab => ((ulong)slab, (ulong)slab + TlsLoadSlabBytes)));
        }

        _idleCodeRangesTaken = Stopwatch.GetTimestamp();
        return _idleCodeRanges = ranges;
    }

    internal static bool TryReadGuestBytes(ulong address, Span<byte> destination)
    {
        if (!IsCanonicalUserAddress(address))
        {
            return false;
        }

        fixed (byte* target = destination)
        {
            return ExecutionPlatform.TryReadHostMemory(address, target, destination.Length);
        }
    }

    internal static bool TryReadThreadCycles(HostThreadHandle thread, out ulong cycles)
    {
        if (ExecutionPlatform.TryReadThreadCycles(thread.DangerousGetHandle(), out cycles))
        {
            return true;
        }

        if (!ExecutionPlatform.TryReadThreadCpuTime(thread.DangerousGetHandle(), out var nanoseconds))
        {
            return false;
        }

        cycles = (ulong)((UInt128)nanoseconds * KernelRuntimeCompatExports.HostTscFrequency / 1_000_000_000);
        return true;
    }

    internal static bool TryCaptureGuestState(HostThreadHandle thread, GuestMachineState state)
    {
        var storage = stackalloc byte[Win64ContextSize + 15];
        var record = (void*)(((nuint)storage + 15) & ~(nuint)15);
        new Span<byte>(record, Win64ContextSize).Clear();
        WriteCtxU32(record, Win64ContextFlagsOffset, ContextAmd64ControlIntegerFloatingPoint);
        if (!TryReadThreadContext(thread.DangerousGetHandle(), record))
        {
            return false;
        }

        for (var index = 0; index < _capturedRegisterOffsets.Length; index++)
        {
            state.Registers[index] = ReadCtxU64(record, _capturedRegisterOffsets[index]);
            state.Vectors[index * GuestMachineState.LanesPerVector] = ReadCtxU64(record, ContextVectorsOffset + index * 16);
            state.Vectors[index * GuestMachineState.LanesPerVector + 1] = ReadCtxU64(record, ContextVectorsOffset + index * 16 + 8);
        }

        state.KnownVectorHalves = GuestMachineState.AllLowHalvesKnown;
        state.InstructionPointer = ReadCtxU64(record, CTX_RIP);
        state.Flags = ReadCtxU32(record, ContextEflagsOffset);
        return true;
    }

    /// <summary>
    /// Aims a call that threads may be running at another target. macOS stores the bytes of a code write one by one, so a
    /// displacement changed in place could be run half old and half new. The bytes go in as TryWriteSite orders them, and a
    /// thread that faults on the call in between goes on at <paramref name="landing"/>, which does what the new call does.
    /// </summary>
    internal static bool TryRedirectCall(ulong call, ulong target, ulong newTarget, ulong landing, Action<ulong, Action?>? changeGuestCode)
    {
        var next = call + CallInstructionBytes;
        var displacement = (long)(newTarget - next);
        if (displacement != (int)displacement)
        {
            return false;
        }

        lock (ImportStubPatchGate)
        {
            Span<byte> before = stackalloc byte[CallInstructionBytes];
            if (!TryReadGuestBytes(call, before) || before[0] != CallOpcode ||
                BinaryPrimitives.ReadInt32LittleEndian(before[1..]) != (long)(target - next))
            {
                return false;
            }

            var after = new byte[CallInstructionBytes];
            after[0] = CallOpcode;
            BinaryPrimitives.WriteInt32LittleEndian(after.AsSpan(1), (int)displacement);
            var redirected = false;
            if (changeGuestCode is null) Redirect();
            else changeGuestCode(call, Redirect);
            return redirected;

            void Redirect()
            {
                _changedCalls[call] = landing;
                redirected = TryWriteSite(call, after);
                if (!redirected && *(byte*)call == InvalidOpcodeByte)
                {
                    Console.Error.WriteLine($"[LOADER][WARN] The call at 0x{call:X} could not be written to the end; every run of it faults.");
                    redirected = true;
                }
            }
        }
    }

    /// <summary>A thread that ran a call while TryRedirectCall wrote it goes on where the new call leads.</summary>
    private static bool TryRedirectChangedCall(void* contextRecord, ulong rip)
    {
        // The write may have ended since the fault.
        if (!_changedCalls.TryGetValue(rip, out var landing) || *(byte*)rip is not (InvalidOpcodeByte or CallOpcode))
        {
            return false;
        }

        WriteCtxU64(contextRecord, CTX_RIP, landing);
        return true;
    }
}
