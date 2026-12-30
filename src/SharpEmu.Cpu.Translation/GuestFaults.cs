// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// Tells Native/guest-faults.c which code the calling thread is running, and lets its <see cref="GuestRunner"/>
/// decide about the memory faults in it.
/// </summary>
internal static unsafe partial class GuestFaults
{
    /// <summary>struct guest_fault.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct Fault
    {
        public ulong Pc;
        public ulong Address;
        public uint IsWrite;
        public uint IsMisaligned;

        /// <summary>x0-x28 of the interrupted code.</summary>
        public ulong* Registers;
    }

    /// <summary>The first fields of struct guest_thread.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct Record
    {
        public nint CodeStart;
        public nint CodeEnd;
        public delegate* unmanaged<nint, Fault*, int> Resolve;
        public nint Context;

        /// <summary>How many atomics across a 16-byte boundary were done for this thread.</summary>
        public ulong SplitAtomics;

        /// <summary>Not zero while .NET and not this class gets the thread's faults.</summary>
        public uint HostHasPort;
    }

    [ThreadStatic]
    private static Record* _current;

    /// <summary>The calling thread's record. The first use in the process installs the signal handler.</summary>
    public static Record* Current
    {
        get
        {
            var record = _current;
            if (record is null)
            {
                record = sharpemu_guest_thread_create();
                if (record is null)
                {
                    throw new InvalidOperationException("The handler for memory faults of guest code could not be installed.");
                }

                record->Resolve = &Resolve;
                _current = record;
            }

            return record;
        }
    }

    /// <summary>
    /// Has the calling thread's faults in translated code and in <see cref="TryCopy"/> brought to a runner. Its access
    /// faults become signals until one happens anywhere else; .NET then gets them back until the next call.
    /// </summary>
    public static void Attach(Record* record, nint context)
    {
        record->Context = context;
        if (record->HostHasPort != 0 && sharpemu_guest_thread_take_faults(record) == 0)
        {
            throw new InvalidOperationException("The memory faults of guest code could not be redirected.");
        }
    }

    /// <summary>
    /// Copies to or from guest memory for a guest instruction that the host carries out. A fault goes to the runner
    /// as one of translated code would; false means it stays one.
    /// </summary>
    public static bool TryCopy(Record* record, void* to, void* from, int bytes, out Fault fault)
    {
        fault = default;
        fixed (Fault* where = &fault)
        {
            return sharpemu_guest_copy(record, to, from, (nuint)bytes, where) != 0;
        }
    }

    /// <summary>Called on the faulting thread, from the signal handler. The thread was in translated code, so it holds no lock.</summary>
    [UnmanagedCallersOnly]
    private static int Resolve(nint context, Fault* fault)
    {
        try
        {
            return ((GuestRunner)GCHandle.FromIntPtr(context).Target!).TryResolve(fault) ? 1 : 0;
        }
        catch (Exception exception)
        {
            // Nothing can unwind through a signal.
            Console.Error.Flush();
            Environment.FailFast($"A memory fault of guest code at 0x{fault->Address:X} could not be handled.", exception);
            return 0;
        }
    }

    [LibraryImport("libsharpemu-translation.dylib")]
    private static partial Record* sharpemu_guest_thread_create();

    [LibraryImport("libsharpemu-translation.dylib")]
    private static partial int sharpemu_guest_thread_take_faults(Record* record);

    [LibraryImport("libsharpemu-translation.dylib")]
    private static partial int sharpemu_guest_copy(Record* record, void* to, void* from, nuint bytes, Fault* fault);
}
