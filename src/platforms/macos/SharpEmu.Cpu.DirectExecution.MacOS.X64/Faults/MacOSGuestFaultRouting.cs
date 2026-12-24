// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using Iced.Intel;
using SharpEmu.HLE;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.DirectExecution.MacOS.X64;

// On macOS the runtime receives EXC_BAD_ACCESS on each of its threads through a Mach exception
// port before the kernel raises SIGSEGV or SIGBUS. It calls any fault in the page holding RSP, or
// the page below it, a stack overflow and aborts, assuming RSP is on a stack it owns. Guest code
// runs on guest stacks, and those pages fault whenever GPU or image write tracking has protected
// them, so a thread running guest code must leave its access faults to the signal handler.
//
// Illegal instructions go the same way. For those the runtime builds a frame at RSP first and only
// then lets the signal through: the frame starts with RIP at RSP-8, in the red zone, where a guest
// leaf function keeps its locals, so each emulated instruction damaged them. The kernel's own
// signal frame starts below the red zone. Divide errors stay with the runtime: managed code raises
// them too, and only the Mach handler makes a DivideByZeroException of them.
//
// An access fault of managed code on such a thread belongs to the runtime all the same: a null
// dereference is a NullReferenceException there. The runtime has no signal handler on macOS, and
// ours is managed code, which must not be entered from managed code: that ends the process. So the
// signal's native entry asks EmitReturnToRuntime first, before any managed code runs. For managed
// code it gives the runtime its port back and returns; the instruction faults again, into the
// runtime this time, and the exception it raises takes the port away again (TakeFaultsBack).
internal static unsafe class MacOSGuestFaultRouting
{
    private const uint BadAccess = 1u << 1;

    // EXC_MASK_BAD_ACCESS and EXC_MASK_BAD_INSTRUCTION.
    private const uint GuestFaultExceptions = BadAccess | 1u << 2;
    private const int ExceptionDefault = 1;
    private const int ThreadStateNone = 13;
    private const int ExceptionTypes = 14;

    private const int SigBus = 10;
    private const int SigSegv = 11;

    // What the native entry needs of a thread, behind a pthread key whose destructor frees it.
    [StructLayout(LayoutKind.Sequential)]
    private struct RoutedThread
    {
        // Not zero while the thread runs managed code; the runtime refuses to enter a managed handler exactly then.
        // Null if the runtime's own port is not known.
        public int* RunsManagedCode;
        public uint Thread;
        public uint RuntimePort;
        public int RuntimeBehavior;
        public int RuntimeFlavor;
        public int FaultsAreTheRuntimes;
    }

    [ThreadStatic]
    private static RoutedThread* _routedThread;

    private static int _machExceptionPortWarning;

    private static readonly uint MachTaskSelf =
        (uint)Marshal.ReadInt32(NativeLibrary.GetExport(NativeLibrary.Load("libSystem.dylib"), "mach_task_self_"));

    // The key, or 0 when the runtime's thread layout is not the described one: then a fault of managed code ends the
    // process as it did, with the runtime's message.
    private static readonly Lazy<(nuint Key, int ModeOffset)> ManagedFaults = new(PrepareManagedFaults);

    internal static void RouteGuestFaultsToSignals()
    {
        var routed = _routedThread;
        if (routed != null)
        {
            TakeFaultsBack();
            return;
        }

        routed = (RoutedThread*)NativeMemory.AllocZeroed((nuint)sizeof(RoutedThread));
        routed->Thread = PthreadMachThread(PthreadSelf());
        _routedThread = routed;

        var masks = stackalloc uint[ExceptionTypes];
        var ports = stackalloc uint[ExceptionTypes];
        var behaviors = stackalloc int[ExceptionTypes];
        var flavors = stackalloc int[ExceptionTypes];
        uint count = ExceptionTypes;
        var result = ThreadSwapExceptionPorts(
            routed->Thread, GuestFaultExceptions, 0, ExceptionDefault, ThreadStateNone, masks, &count, ports, behaviors, flavors);
        if (result != 0)
        {
            Warn("Cannot hand guest faults to the signal handler", "thread_swap_exception_ports", result);
            return;
        }

        for (var index = 0; index < count; index++)
        {
            if ((masks[index] & BadAccess) != 0)
            {
                routed->RuntimePort = ports[index];
                routed->RuntimeBehavior = behaviors[index];
                routed->RuntimeFlavor = flavors[index];
            }

            // The runtime keeps its own right to the port.
            if (ports[index] != 0)
            {
                _ = MachPortDeallocate(MachTaskSelf, ports[index]);
            }
        }

        var (key, modeOffset) = ManagedFaults.Value;
        if (key == 0 || routed->RuntimePort == 0)
        {
            return;
        }

        var mode = (int*)(RuntimeThread() + modeOffset);
        if (*mode == 1 && PthreadSetSpecific(key, (nint)routed) == 0)
        {
            routed->RunsManagedCode = mode;
        }
        else
        {
            Warn("Managed faults on a guest thread will end the process", "thread mode", *mode);
        }
    }

    // After the runtime has turned a fault of managed code into an exception, the thread's faults are the guest's again.
    private static void TakeFaultsBack()
    {
        var routed = _routedThread;
        if (routed == null || routed->FaultsAreTheRuntimes == 0)
        {
            return;
        }

        var result = ThreadSetExceptionPorts(routed->Thread, BadAccess, 0, ExceptionDefault, ThreadStateNone);
        routed->FaultsAreTheRuntimes = 0;
        if (result != 0)
        {
            Warn("Cannot hand guest faults to the signal handler", "thread_set_exception_ports", result);
        }
    }

    private static void Warn(string what, string call, int result)
    {
        if (Interlocked.Exchange(ref _machExceptionPortWarning, 1) == 0)
        {
            Console.Error.WriteLine($"[LOADER][WARN] {what}: {call}={result}.");
        }
    }

    /// <summary>
    /// Emits the native part of the signal's entry: EAX is not zero if the fault, of the signal in EDI, is one of managed
    /// code and the runtime takes it when the handler returns. Called with an aligned stack; keeps the saved registers.
    /// </summary>
    /// <remarks>
    /// It asks for the thread's mode, not for the address: every thunk, stub and native copy routine runs in the other
    /// mode, wherever it lies and whenever it was made.
    /// </remarks>
    internal static void EmitReturnToRuntime(Assembler a)
    {
        var key = ManagedFaults.Value.Key;
        if (key == 0)
        {
            a.xor(eax, eax);
            return;
        }

        var libSystem = NativeLibrary.Load("libSystem.dylib");
        var no = a.CreateLabel();
        var done = a.CreateLabel();
        var access = a.CreateLabel();
        a.cmp(edi, SigBus);
        a.je(access);
        a.cmp(edi, SigSegv);
        a.jne(no);
        a.Label(ref access);
        a.mov(rdi, (ulong)key);
        a.mov(rax, (ulong)NativeLibrary.GetExport(libSystem, "pthread_getspecific"));
        a.call(rax);
        a.test(rax, rax);
        a.je(no);
        a.mov(rcx, __qword_ptr[rax + Offset(nameof(RoutedThread.RunsManagedCode))]);
        a.test(rcx, rcx);
        a.je(no);
        a.cmp(__dword_ptr[rcx], 0);
        a.je(no);

        // Given back already and here again: not a fault the runtime makes an exception of. The managed handler reports it.
        a.cmp(__dword_ptr[rax + Offset(nameof(RoutedThread.FaultsAreTheRuntimes))], 0);
        a.jne(no);
        a.push(rbx);
        a.sub(rsp, 8);
        a.mov(rbx, rax);
        a.mov(edi, __dword_ptr[rbx + Offset(nameof(RoutedThread.Thread))]);
        a.mov(esi, BadAccess);
        a.mov(edx, __dword_ptr[rbx + Offset(nameof(RoutedThread.RuntimePort))]);
        a.mov(ecx, __dword_ptr[rbx + Offset(nameof(RoutedThread.RuntimeBehavior))]);
        a.mov(r8d, __dword_ptr[rbx + Offset(nameof(RoutedThread.RuntimeFlavor))]);
        a.mov(rax, (ulong)NativeLibrary.GetExport(libSystem, "thread_set_exception_ports"));
        a.call(rax);
        a.mov(ecx, eax);
        a.xor(eax, eax);
        a.test(ecx, ecx);
        a.sete(al);
        a.mov(__dword_ptr[rbx + Offset(nameof(RoutedThread.FaultsAreTheRuntimes))], eax);
        a.add(rsp, 8);
        a.pop(rbx);
        a.jmp(done);
        a.Label(ref no);
        a.xor(eax, eax);
        a.Label(ref done);
    }

    private static int Offset(string field) => (int)Marshal.OffsetOf<RoutedThread>(field);

    // The runtime describes its layout for debuggers in an exported table. What it says is tried out before it is used:
    // the mode must read as managed from managed code and as native from a native call.
    private static (nuint Key, int ModeOffset) PrepareManagedFaults()
    {
        try
        {
            var offset = ReadModeOffset();
            var read = (delegate* unmanaged<int*, int>)CreateModeReader();
            var mode = (int*)(RuntimeThread() + offset);
            var (managed, native) = (*mode, read(mode));
            nuint key = 0;
            if (managed != 1 || native != 0)
            {
                throw new InvalidDataException($"the mode reads {managed} from managed and {native} from native code");
            }

            var free = NativeLibrary.GetExport(NativeLibrary.Load("libSystem.dylib"), "free");
            if (PthreadKeyCreate(&key, free) != 0 || key == 0)
            {
                throw new InvalidOperationException("no pthread key");
            }

            // Raised on the faulting thread before the search for a catch.
            AppDomain.CurrentDomain.FirstChanceException += static (_, _) => TakeFaultsBack();
            return (key, offset);
        }
        catch (Exception exception) when (exception is InvalidDataException or InvalidOperationException or JsonException
            or KeyNotFoundException or EntryPointNotFoundException or DllNotFoundException)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] Faults of managed code on guest threads will end the process: the runtime's thread layout is unknown ({exception.Message}).");
            return default;
        }
    }

    private static int ReadModeOffset()
    {
        const ulong magic = 0x0043_4144_4343_4e44; // "DNCCDAC"
        var descriptor = (byte*)NativeLibrary.GetExport(NativeLibrary.Load("libcoreclr.dylib", typeof(object).Assembly, null), "DotNetRuntimeContractDescriptor");
        if (*(ulong*)descriptor != magic)
        {
            throw new InvalidDataException($"descriptor magic 0x{*(ulong*)descriptor:X}");
        }

        var json = new ReadOnlySpan<byte>(*(byte**)(descriptor + 16), *(int*)(descriptor + 12));
        using var layout = JsonDocument.Parse(json.ToArray());
        return layout.RootElement.GetProperty("types").GetProperty("Thread").GetProperty("PreemptiveGCDisabled").GetInt32();
    }

    private static byte* RuntimeThread()
    {
        var field = typeof(Thread).GetField("_DONT_USE_InternalThread", BindingFlags.NonPublic | BindingFlags.Instance);
        return field?.GetValue(Thread.CurrentThread) is nint thread && thread != 0
            ? (byte*)thread
            : throw new InvalidDataException("no native thread");
    }

    private static nint CreateModeReader()
    {
        var page = (byte*)HostMemory.Alloc(null, 4096, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_EXECUTE_READWRITE);
        if (page == null)
        {
            throw new InvalidOperationException("no code page");
        }

        ReadOnlySpan<byte> code = [0x8B, 0x07, 0xC3]; // mov eax,[rdi]; ret
        code.CopyTo(new Span<byte>(page, 4096));
        return HostMemory.Protect(page, 4096, HostMemory.PAGE_EXECUTE_READ, out _) ? (nint)page : throw new InvalidOperationException("no code page");
    }

    [DllImport("libSystem.dylib", EntryPoint = "pthread_self")]
    private static extern nint PthreadSelf();

    [DllImport("libSystem.dylib", EntryPoint = "pthread_mach_thread_np")]
    private static extern uint PthreadMachThread(nint thread);

    [DllImport("libSystem.dylib", EntryPoint = "pthread_key_create")]
    private static extern int PthreadKeyCreate(nuint* key, nint destructor);

    [DllImport("libSystem.dylib", EntryPoint = "pthread_setspecific")]
    private static extern int PthreadSetSpecific(nuint key, nint value);

    [DllImport("libSystem.dylib", EntryPoint = "thread_set_exception_ports")]
    private static extern int ThreadSetExceptionPorts(uint thread, uint exceptionMask, uint newPort, int behavior, int newFlavor);

    [DllImport("libSystem.dylib", EntryPoint = "thread_swap_exception_ports")]
    private static extern int ThreadSwapExceptionPorts(uint thread, uint exceptionMask, uint newPort, int behavior, int newFlavor,
        uint* masks, uint* count, uint* oldPorts, int* oldBehaviors, int* oldFlavors);

    [DllImport("libSystem.dylib", EntryPoint = "mach_port_deallocate")]
    private static extern int MachPortDeallocate(uint task, uint name);
}
