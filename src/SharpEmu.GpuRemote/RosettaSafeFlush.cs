// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.GpuRemote;

/// <summary>
/// Keeps CoreCLR's process-wide memory barrier off Rosetta's register-rebuild path, which can freeze an x86-64
/// .NET process under Rosetta 2 in the middle of a garbage collection.
/// </summary>
/// <remarks>
/// <para>
/// Every runtime suspension (each GC) calls <c>FlushProcessWriteBuffers</c>. On macOS both copies of it in
/// libcoreclr (the PAL's and the GC's <c>GCToOSInterface</c>) call <c>task_threads</c> and then
/// <c>thread_get_register_pointer_values</c> on every thread, which in an x86-64 process is
/// <c>thread_get_state(x86_THREAD_STATE64)</c>. Rosetta 2 emulates that by parking the target in its runtime and
/// rebuilding x86 registers from the return address saved at runtime entry. When that address no longer
/// classifies as translated code, Rosetta asserts (<c>lr_abi_info.kind == AbiKind::TranslatedCode</c>,
/// ThreadContextRegisterState.cpp:443) or spins, and the thread doing the GC never returns: every other managed
/// thread then waits for that GC for good. It happens with no <c>fork</c> in the process; a <c>fork</c> adds a
/// second deadlock of its own (below).
/// </para>
/// <para>
/// Under Rosetta only, <see cref="Install"/> rebinds libcoreclr's import slot (<c>__DATA_CONST,__got</c>, bound
/// at load through chained fixups) for <c>thread_get_register_pointer_values</c> to an emitted stub that does
/// <c>thread_suspend</c> + <c>thread_resume</c> on the target (skipping the calling thread) and returns
/// <c>KERN_SUCCESS</c>. Both callers ignore the register outputs and only abort on
/// <c>KERN_INSUFFICIENT_BUFFER_SIZE</c>. xnu's <c>thread_suspend</c> returns only after <c>thread_wait</c> has
/// seen the target off-CPU, so every store the target made before is visible to the caller afterwards: the
/// barrier the GC needs from the call. A thread created after the list was taken started after the caller's
/// earlier stores. Rosetta's emulated suspend and resume never rebuild guest registers, so guest threads running
/// translated PS5 code are suspended like any other.
/// </para>
/// <para>
/// One suspend/resume pair runs at a time process-wide, under a lock: two flushers suspending each other deadlock
/// inside Rosetta's suspend emulation, which waits for the target to park at a runtime exit that a thread blocked
/// in the same emulation never reaches. A waiter spins in translated code instead, which Rosetta can suspend.
/// Threads that exit take the same lock: a pthread introspection hook, on the exiting thread, takes it and keeps it
/// until the thread is gone (the next taker sees the owner's port turn into a dead name). Rosetta cannot resume a
/// thread it suspended inside its exit ("rosetta error: ThreadContext::resume failed 268435459", then a freeze; its
/// own thread_get_state path has the same race), so the stub never suspends one: a thread past the hook already
/// left the runtime (its TLS destructors ran) and passed a locked instruction, a full barrier, and a thread before
/// the hook cannot reach its exit while suspended. A thread that is already gone fails <c>thread_suspend</c> and
/// is not resumed. The code is native because it runs on the thread that suspends the runtime (a reverse P/Invoke
/// there would wait for the suspension it is part of) and on threads that are exiting.
/// </para>
/// <para>
/// <c>fork</c> takes the same lock (the fork guard): a <c>pthread_atfork</c> prepare handler acquires it, and the
/// parent and child handlers release it, all native code in the same page (the child runs no managed code before
/// <c>exec</c>). A flusher suspending a thread while another thread is inside <c>fork</c> freezes the process for
/// good under Rosetta, with or without the stub (the suspender in <c>thread_suspend</c>, the forker in
/// <c>fork</c>, both inside Rosetta), so no suspension the stub makes overlaps a fork: a fork waits for the
/// suspend/resume pair in progress, and a flusher waits, spinning in translated code, for the fork to return in the
/// parent. Every <c>Process.Start</c> forks on macOS in .NET 10, and libraries may fork on their own, so this covers
/// callers that do not go through <see cref="HostChildProcess"/> (posix_spawn runs no atfork handlers; spawning
/// while the stub suspends threads was measured safe). Not covered: other <c>thread_suspend</c> callers, which
/// are libcoreclr's Mach exception forwarding thread (<c>SEHExceptionThread</c>) and SharpEmu's stall diagnostics
/// (<c>MacOSThreadRegisters.TryRead</c>), and a fork from a signal handler on a thread that holds the lock (a
/// flusher, or a thread past its exit hook), which would wait for good: nothing in SharpEmu forks there, but
/// .NET's createdump on a crash would.
/// </para>
/// <para>
/// <see cref="Install"/> checks that the rebinding took effect: it runs one process-wide barrier and requires the
/// stub to have been called. It rebinds every loaded runtime image that imports the call: libcoreclr and a
/// standalone GC (<c>DOTNET_GCName</c>), which has its own copy of the flush. <c>SHARPEMU_ROSETTA_SAFE_FLUSH=0</c>
/// keeps the runtime's own behaviour; <c>SHARPEMU_ROSETTA_FORK_GUARD=0</c> binds the stub without the fork guard
/// (diagnostics only: forks can then freeze the process).
/// </para>
/// </remarks>
public static unsafe class RosettaSafeFlush
{
    public const string DisableVariable = "SHARPEMU_ROSETTA_SAFE_FLUSH";

    /// <summary>Set to 0 to bind the stub without the fork guard (diagnostics: shows the fork deadlock).</summary>
    public const string ForkGuardVariable = "SHARPEMU_ROSETTA_FORK_GUARD";

    private const string ImportName = "thread_get_register_pointer_values";
    private const string CoreClrImageName = "libcoreclr.dylib";
    // Exported by every standalone GC (libclrgc.dylib, libclrgcexp.dylib, a custom DOTNET_GCName), not by libcoreclr.
    private const string StandaloneGcExport = "GC_VersionInfo";
    private const int RTLD_NOLOAD = 0x10;
    private const int RTLD_LAZY = 0x1;
    private const uint MH_MAGIC_64 = 0xFEEDFACF;
    private const uint LC_SEGMENT_64 = 0x19;
    private const uint SECTION_TYPE = 0xFF;
    private const uint S_NON_LAZY_SYMBOL_POINTERS = 0x6;
    private const uint S_LAZY_SYMBOL_POINTERS = 0x7;
    private const int PROT_READ = 0x1;
    private const int PROT_WRITE = 0x2;
    private const int PROT_EXEC = 0x4;
    private const int MAP_PRIVATE = 0x2;
    private const int MAP_ANON = 0x1000;
    private const int MAP_JIT = 0x800;
    private const int VM_REGION_BASIC_INFO_64 = 9;
    private const uint VM_REGION_BASIC_INFO_COUNT_64 = 9;
    private static readonly nint RTLD_DEFAULT = -2;

    private static readonly object Gate = new();
    private static string? s_status;
    private static long* s_flushedThreads;
    private static long* s_guardedForks;
    private static volatile bool s_bound;
    private static volatile bool s_forkGuarded;

    /// <summary>True when this process runs translated by Rosetta 2 (<c>sysctl.proc_translated</c>).</summary>
    public static bool ProcessIsTranslated => RemoteNative.ProcessTranslated() == 1;

    /// <summary>The line <see cref="Install"/> returned, or null before it ran.</summary>
    public static string? Status => s_status;

    /// <summary>
    /// True when the stub is bound in libcoreclr and a process-wide barrier went through it: the runtime's
    /// FlushProcessWriteBuffers no longer asks Rosetta for thread registers.
    /// </summary>
    public static bool IsBound => s_bound;

    /// <summary>Threads the stub has suspended and resumed so far (0 when it is not installed).</summary>
    public static long FlushedThreads => s_flushedThreads == null ? 0 : Volatile.Read(ref *s_flushedThreads);

    /// <summary>True when the fork guard's <c>pthread_atfork</c> handlers are installed.</summary>
    public static bool IsForkGuarded => s_forkGuarded;

    /// <summary>
    /// Forks that went through the guard's prepare handler (each one waited for the stub's lock) so far, in this
    /// process; a child starts with its parent's count.
    /// </summary>
    public static long GuardedForks => s_guardedForks == null ? 0 : Volatile.Read(ref *s_guardedForks);

    /// <summary>
    /// Installs the stub once per process and returns a one-line description of the barrier mechanism now in
    /// effect. Later calls return the same line without doing anything.
    /// </summary>
    public static string Install()
    {
        lock (Gate)
        {
            return s_status ??= InstallCore();
        }
    }

    private static string InstallCore()
    {
        const string Default = "FlushProcessWriteBuffers: runtime default (thread_get_register_pointer_values)";
        if (!OperatingSystem.IsMacOS())
        {
            return $"{Default}; not macOS";
        }

        if (Environment.GetEnvironmentVariable(DisableVariable) == "0")
        {
            return $"{Default}; {DisableVariable}=0";
        }

        if (RuntimeInformation.ProcessArchitecture != Architecture.X64 || !ProcessIsTranslated)
        {
            return $"{Default}; not under Rosetta";
        }

        var target = dlsym(RTLD_DEFAULT, ImportName);
        if (target == 0)
        {
            return $"{Default}; NOT BOUND: {ImportName} not found";
        }

        var images = FindRuntimeImages(target);
        if (!images.Any(image => image.Name == CoreClrImageName))
        {
            return $"{Default}; NOT BOUND: {CoreClrImageName} is not loaded";
        }

        // Every runtime image that holds the import must be rebound: one left on Rosetta's register path (a
        // standalone GC has its own flush) keeps the freeze while the line would say "bound".
        var slots = new List<nint>();
        foreach (var image in images)
        {
            if (image.Slots.Count == 0)
            {
                return $"{Default}; NOT BOUND: no {image.Name} import slot holds {ImportName}";
            }

            slots.AddRange(image.Slots);
        }

        var stub = EmitStub(out var data, out var page, out var error);
        if (stub == 0)
        {
            return $"{Default}; NOT BOUND: stub allocation failed ({error})";
        }

        // Before the stub is reachable: from here on a thread that exits holds the stub's lock until it is gone.
        var installHook = Export("pthread_introspection_hook_install");
        if (installHook == 0)
        {
            return $"{Default}; NOT BOUND: pthread_introspection_hook_install missing";
        }

        var previous = ((delegate* unmanaged<nint, nint>)installHook)(stub + ExitHookOffset);
        Volatile.Write(ref *(nint*)(data + 80), previous);

        // Also before: no suspension the stub makes may overlap a fork. The handlers cannot be removed again, and
        // that is harmless if binding fails below: they only make a fork wait for an exiting thread's lock.
        string forkGuard;
        if (Environment.GetEnvironmentVariable(ForkGuardVariable) == "0")
        {
            forkGuard = $"fork guard OFF ({ForkGuardVariable}=0): a fork can freeze this process";
        }
        else
        {
            var release = stub + ForkReleaseOffset;
            var rc = pthread_atfork(stub + ForkPrepareOffset, release, release);
            s_forkGuarded = rc == 0;
            forkGuard = rc == 0
                ? "fork guard on"
                : $"fork guard NOT installed (pthread_atfork returned {rc}): a fork can freeze this process";
        }

        var patched = new List<nint>();
        var warnings = new List<string>();
        foreach (var slot in slots)
        {
            if (!TryPatchSlot(slot, target, stub, warnings, out error))
            {
                return $"{Default}; NOT BOUND: patching import slot 0x{slot:X} failed ({error}); " +
                    RollBack(patched, stub, target, warnings);
            }

            patched.Add(slot);
        }

        // The proof that libcoreclr calls the stub: one barrier through the PAL, which suspends at least the
        // runtime's own background threads.
        var before = FlushedThreads;
        Interlocked.MemoryBarrierProcessWide();
        var suspended = FlushedThreads - before;
        if (suspended <= 0)
        {
            return $"{Default}; NOT BOUND: a process-wide barrier did not go through the stub; " +
                RollBack(patched, stub, target, warnings);
        }

        s_bound = true;
        var names = string.Join(", ", images.Select(image =>
            $"{image.Slots.Count} {image.Name} import slot{(image.Slots.Count == 1 ? "" : "s")}"));
        return "FlushProcessWriteBuffers: Rosetta-safe thread_suspend/thread_resume stub, bound " +
            $"({names}, {page}, verified on {suspended} thread{(suspended == 1 ? "" : "s")}; {forkGuard}; " +
            $"{DisableVariable}=0 to disable){string.Concat(warnings.Select(warning => "; " + warning))}";
    }

    /// <summary>
    /// Puts the runtime's own target back into every slot already patched, so a failed install leaves the runtime's
    /// barrier in effect, as the line says. A slot that cannot be restored keeps the stub (which works: it is the
    /// barrier, only unverified) and the line says so.
    /// </summary>
    internal static string RollBack(List<nint> patched, nint stub, nint target, List<string> warnings)
    {
        var failed = new List<string>();
        foreach (var slot in patched)
        {
            if (!TryPatchSlot(slot, stub, target, warnings, out var error))
            {
                failed.Add($"0x{slot:X} ({error})");
            }
        }

        var tail = string.Concat(warnings.Select(warning => "; " + warning));
        // The exit hook and the atfork handlers cannot be removed: they stay, harmless (exits and forks take a lock no
        // flusher uses), and the line says so.
        tail += "; the exit hook and fork guard stay installed";
        return failed.Count == 0
            ? $"{patched.Count} patched slot(s) rolled back{tail}"
            : $"PARTIAL: {failed.Count}/{patched.Count} patched slot(s) could not be rolled back and still call the " +
              $"stub: {string.Join(", ", failed)}{tail}";
    }

    private sealed record RuntimeImage(string Name, List<nint> Slots);

    /// <summary>
    /// The loaded runtime images (libcoreclr and any standalone GC) and their pointer slots that hold
    /// <paramref name="target"/>. With chained fixups every import is bound at load time into a symbol-pointer
    /// section (<c>__DATA_CONST,__got</c>), so the bound value identifies the slot. A lazily bound slot not yet
    /// called would hold its stub helper and is not found: that is reported as not bound, never patched blindly.
    /// </summary>
    private static List<RuntimeImage> FindRuntimeImages(nint target)
    {
        var images = new List<RuntimeImage>();
        var count = _dyld_image_count();
        for (uint i = 0; i < count; i++)
        {
            var path = Marshal.PtrToStringUTF8(_dyld_get_image_name(i));
            if (path is null || !IsRuntimeImage(path))
            {
                continue;
            }

            var header = (byte*)_dyld_get_image_header(i);
            if (header == null || *(uint*)header != MH_MAGIC_64)
            {
                continue;
            }

            var slots = new List<nint>();
            images.Add(new RuntimeImage(Path.GetFileName(path), slots));
            var slide = _dyld_get_image_vmaddr_slide(i);
            var ncmds = *(uint*)(header + 16);
            var command = header + 32;
            for (uint c = 0; c < ncmds; c++)
            {
                var cmd = *(uint*)command;
                var cmdSize = *(uint*)(command + 4);
                if (cmd == LC_SEGMENT_64)
                {
                    var nsects = *(uint*)(command + 64);
                    var section = command + 72;
                    for (uint s = 0; s < nsects; s++, section += 80)
                    {
                        var type = *(uint*)(section + 64) & SECTION_TYPE;
                        if (type != S_NON_LAZY_SYMBOL_POINTERS && type != S_LAZY_SYMBOL_POINTERS)
                        {
                            continue;
                        }

                        var start = (nint*)(*(ulong*)(section + 32) + (ulong)slide);
                        var entries = (long)(*(ulong*)(section + 40) / (ulong)sizeof(nint));
                        for (long e = 0; e < entries; e++)
                        {
                            if (start[e] == target)
                            {
                                slots.Add((nint)(start + e));
                            }
                        }
                    }
                }

                command += cmdSize;
            }
        }

        return images;
    }

    /// <summary>libcoreclr, or a standalone GC: an image that exports <c>GC_VersionInfo</c>.</summary>
    private static bool IsRuntimeImage(string path)
    {
        if (Path.GetFileName(path) == CoreClrImageName)
        {
            return true;
        }

        // The OS's own libraries are never a runtime image; skipping them keeps the lookup to the app's few dylibs.
        if (path.StartsWith("/usr/lib/", StringComparison.Ordinal) || path.StartsWith("/System/", StringComparison.Ordinal))
        {
            return false;
        }

        var handle = dlopen(path, RTLD_NOLOAD | RTLD_LAZY);
        if (handle == 0)
        {
            return false;
        }

        var isGc = dlsym(handle, StandaloneGcExport) != 0;
        _ = dlclose(handle);
        return isGc;
    }

    private static int RegionProtection(nint address, out int kr)
    {
        ulong regionAddress = (ulong)address;
        ulong regionSize = 0;
        var info = stackalloc int[16];
        var infoCount = VM_REGION_BASIC_INFO_COUNT_64;
        uint objectName = 0;
        kr = mach_vm_region(mach_task_self(), &regionAddress, &regionSize, VM_REGION_BASIC_INFO_64, info, &infoCount,
            &objectName);
        return kr != 0 || regionAddress > (ulong)address ? -1 : info[0];
    }

    internal static bool TryPatchSlot(nint slot, nint expected, nint replacement, List<string> warnings,
        out string error)
    {
        var pageSize = (nint)Environment.SystemPageSize;
        var page = slot & ~(pageSize - 1);

        ulong regionAddress = (ulong)page;
        ulong regionSize = 0;
        var info = stackalloc int[16];
        var infoCount = VM_REGION_BASIC_INFO_COUNT_64;
        uint objectName = 0;
        var kr = mach_vm_region(mach_task_self(), &regionAddress, &regionSize, VM_REGION_BASIC_INFO_64,
            info, &infoCount, &objectName);
        if (kr != 0 || regionAddress > (ulong)page)
        {
            error = $"mach_vm_region kern_return={kr}";
            return false;
        }

        var originalProtection = info[0];
        var writable = (originalProtection & PROT_WRITE) != 0;
        if (!writable && mprotect(page, (nuint)pageSize, originalProtection | PROT_WRITE) != 0)
        {
            error = $"mprotect errno={Marshal.GetLastPInvokeError()}";
            return false;
        }

        // An aligned 8-byte store: a concurrent caller sees either the old or the new target.
        var previous = Interlocked.CompareExchange(ref *(nint*)slot, replacement, expected);

        if (!writable && mprotect(page, (nuint)pageSize, originalProtection) != 0)
        {
            warnings.Add($"import page 0x{page:X} left writable (mprotect errno={Marshal.GetLastPInvokeError()})");
        }

        if (previous != expected)
        {
            error = $"slot changed to 0x{previous:X}";
            return false;
        }

        error = "";
        return true;
    }

    // The native code, assembled from this source (clang -arch x86_64 -c, Intel syntax) with no relocations
    // left: FlushOne at 0x00, ExitHook at 0x54, both load the data block's address from the movabs immediates
    // (0x1122334455667788) patched at MagicOffsets. Data block: +0 lock (0 free, 1 a flusher, else the port
    // name of an exiting thread), +8 threads flushed, +16 pthread_self, +24 pthread_mach_thread_np,
    // +32 thread_suspend, +40 thread_resume, +48 mach_thread_self, +56 mach_port_type, +64 mach_port_deallocate,
    // +72 this task's port name, +80 the introspection hook installed before ours, +88 forks guarded.
    // ForkPrepare at 0xED and ForkRelease at 0x10C are the pthread_atfork handlers: prepare acquire(1) (it waits for
    // a suspend/resume pair in progress, or for an exiting thread to be gone), parent and child release. The child
    // has only the forking thread, so its release leaves the lock free and usable there.
    //
    // FlushOne(thread) [the import's signature: thread, sp*, length*, values*]: unless thread is the caller,
    //   acquire(1), thread_suspend(thread), thread_resume(thread) if the suspend succeeded, release; return 0.
    // ExitHook(event, pthread, addr, size): chain the previous hook; on PTHREAD_INTROSPECTION_THREAD_TERMINATE (3),
    //   on the thread about to exit, acquire(mach_thread_self()) and never release: the lock stays with the
    //   exiting thread until it is gone, so no flusher suspends a thread inside its exit, which Rosetta cannot
    //   resume ("rosetta error: ThreadContext::resume failed 268435459", MACH_SEND_INVALID_DEST, and a freeze).
    // acquire(value): CAS 0 -> value; a lock held by an exiting thread whose port is now a dead name is taken
    //   over (CAS name -> value) and the extra reference mach_thread_self() made is dropped; otherwise pause and
    //   retry (in translated code, which Rosetta can suspend).
    //
    // _flush_one:
    //     push rbx
    //     push r12
    //     push r13
    //     mov ebx, edi
    //     movabs r12, 0x1122334455667788
    //     call qword ptr [r12 + 16]
    //     mov rdi, rax
    //     call qword ptr [r12 + 24]
    //     cmp eax, ebx
    //     je 3f
    //     mov edi, 1
    //     call Lacquire
    //     mov edi, ebx
    //     call qword ptr [r12 + 32]
    //     test eax, eax
    //     jne 2f
    //     mov edi, ebx
    //     call qword ptr [r12 + 40]
    //     lock inc qword ptr [r12 + 8]
    // 2:  mov dword ptr [r12], 0
    // 3:  xor eax, eax
    //     pop r13
    //     pop r12
    //     pop rbx
    //     ret
    // Lexit_hook:
    //     push rbx
    //     push r12
    //     push r13
    //     mov ebx, edi
    //     movabs r12, 0x1122334455667788
    //     mov rax, qword ptr [r12 + 80]
    //     test rax, rax
    //     jz 1f
    //     call rax
    // 1:  cmp ebx, 3
    //     jne 2f
    //     call qword ptr [r12 + 48]
    //     mov edi, eax
    //     call Lacquire
    // 2:  pop r13
    //     pop r12
    //     pop rbx
    //     ret
    // Lacquire:
    //     push r14
    //     push r15
    //     push rbx
    //     mov r14d, edi
    // 1:  xor eax, eax
    //     lock cmpxchg dword ptr [r12], r14d
    //     je 4f
    //     cmp eax, 1
    //     je 3f
    //     mov r15d, eax
    //     sub rsp, 16
    //     mov edi, dword ptr [r12 + 72]
    //     mov esi, r15d
    //     mov rdx, rsp
    //     call qword ptr [r12 + 56]
    //     mov ecx, dword ptr [rsp]
    //     add rsp, 16
    //     test eax, eax
    //     jne 2f
    //     test ecx, 0x100000
    //     jz 3f
    // 2:  mov eax, r15d
    //     lock cmpxchg dword ptr [r12], r14d
    //     jne 1b
    //     mov edi, dword ptr [r12 + 72]
    //     mov esi, r15d
    //     call qword ptr [r12 + 64]
    //     jmp 4f
    // 3:  pause
    //     jmp 1b
    // 4:  pop rbx
    //     pop r15
    //     pop r14
    //     ret
    // Lfork_prepare:
    //     push r12
    //     movabs r12, 0x1122334455667788
    //     mov edi, 1
    //     call Lacquire
    //     lock inc qword ptr [r12 + 88]
    //     pop r12
    //     ret
    // Lfork_release:
    //     movabs rax, 0x1122334455667788
    //     mov dword ptr [rax], 0
    //     ret
    private static ReadOnlySpan<byte> NativeCode =>
    [
        0x53, 0x41, 0x54, 0x41, 0x55, 0x89, 0xFB, 0x49, 0xBC, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22,
        0x11, 0x41, 0xFF, 0x54, 0x24, 0x10, 0x48, 0x89, 0xC7, 0x41, 0xFF, 0x54, 0x24, 0x18, 0x39, 0xD8,
        0x74, 0x2A, 0xBF, 0x01, 0x00, 0x00, 0x00, 0xE8, 0x5C, 0x00, 0x00, 0x00, 0x89, 0xDF, 0x41, 0xFF,
        0x54, 0x24, 0x20, 0x85, 0xC0, 0x75, 0x0D, 0x89, 0xDF, 0x41, 0xFF, 0x54, 0x24, 0x28, 0xF0, 0x49,
        0xFF, 0x44, 0x24, 0x08, 0x41, 0xC7, 0x04, 0x24, 0x00, 0x00, 0x00, 0x00, 0x31, 0xC0, 0x41, 0x5D,
        0x41, 0x5C, 0x5B, 0xC3, 0x53, 0x41, 0x54, 0x41, 0x55, 0x89, 0xFB, 0x49, 0xBC, 0x88, 0x77, 0x66,
        0x55, 0x44, 0x33, 0x22, 0x11, 0x49, 0x8B, 0x44, 0x24, 0x50, 0x48, 0x85, 0xC0, 0x74, 0x02, 0xFF,
        0xD0, 0x83, 0xFB, 0x03, 0x75, 0x0C, 0x41, 0xFF, 0x54, 0x24, 0x30, 0x89, 0xC7, 0xE8, 0x06, 0x00,
        0x00, 0x00, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3, 0x41, 0x56, 0x41, 0x57, 0x53, 0x41, 0x89, 0xFE,
        0x31, 0xC0, 0xF0, 0x45, 0x0F, 0xB1, 0x34, 0x24, 0x74, 0x4D, 0x83, 0xF8, 0x01, 0x74, 0x44, 0x41,
        0x89, 0xC7, 0x48, 0x83, 0xEC, 0x10, 0x41, 0x8B, 0x7C, 0x24, 0x48, 0x44, 0x89, 0xFE, 0x48, 0x89,
        0xE2, 0x41, 0xFF, 0x54, 0x24, 0x38, 0x8B, 0x0C, 0x24, 0x48, 0x83, 0xC4, 0x10, 0x85, 0xC0, 0x75,
        0x08, 0xF7, 0xC1, 0x00, 0x00, 0x10, 0x00, 0x74, 0x1A, 0x44, 0x89, 0xF8, 0xF0, 0x45, 0x0F, 0xB1,
        0x34, 0x24, 0x75, 0xBC, 0x41, 0x8B, 0x7C, 0x24, 0x48, 0x44, 0x89, 0xFE, 0x41, 0xFF, 0x54, 0x24,
        0x40, 0xEB, 0x04, 0xF3, 0x90, 0xEB, 0xA9, 0x5B, 0x41, 0x5F, 0x41, 0x5E, 0xC3, 0x41, 0x54, 0x49,
        0xBC, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0xBF, 0x01, 0x00, 0x00, 0x00, 0xE8, 0x85,
        0xFF, 0xFF, 0xFF, 0xF0, 0x49, 0xFF, 0x44, 0x24, 0x58, 0x41, 0x5C, 0xC3, 0x48, 0xB8, 0x88, 0x77,
        0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0xC7, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC3,
    ];

    private const int ExitHookOffset = 0x54;
    private const int ForkPrepareOffset = 0xED;
    private const int ForkReleaseOffset = 0x10C;
    private static readonly int[] MagicOffsets = [0x09, 0x5D, 0xF1, 0x10E];
    private const long Magic = 0x1122334455667788;
    private const int DataSize = 128;

    /// <summary>
    /// Writes the native code and its data block. Returns the code page (FlushOne at its start), or 0 with
    /// <paramref name="error"/>.
    /// </summary>
    private static nint EmitStub(out nint data, out string pageDescription, out string error)
    {
        data = 0;
        pageDescription = "";
        var exports = new[]
        {
            "pthread_self", "pthread_mach_thread_np", "thread_suspend", "thread_resume", "mach_thread_self",
            "mach_port_type", "mach_port_deallocate",
        };
        var addresses = new nint[exports.Length];
        for (var i = 0; i < exports.Length; i++)
        {
            addresses[i] = Export(exports[i]);
            if (addresses[i] == 0)
            {
                error = $"libSystem export {exports[i]} missing";
                return 0;
            }
        }

        var taskSelf = Export("mach_task_self_");
        if (taskSelf == 0)
        {
            error = "libSystem export mach_task_self_ missing";
            return 0;
        }

        for (var i = 0; i < MagicOffsets.Length; i++)
        {
            if (BitConverter.ToInt64(NativeCode.Slice(MagicOffsets[i], sizeof(long))) != Magic)
            {
                error = "native code does not match its patch offsets";
                return 0;
            }
        }

        const int PageSize = 4096;
        // MAP_JIT where the process may have it (the signed app: allow-jit), else plain anonymous memory; either way
        // the page is written once and then left read+execute for the life of the process: libcoreclr's import
        // slots point into it, so it must never stay writable.
        var page = mmap(0, PageSize, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
        var kind = "MAP_JIT";
        if (page == -1)
        {
            page = mmap(0, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            kind = "anonymous";
            if (page == -1)
            {
                error = $"mmap errno={Marshal.GetLastPInvokeError()}";
                return 0;
            }
        }

        var target = new Span<byte>((void*)page, NativeCode.Length);
        NativeCode.CopyTo(target);

        // Kept off the code page. Never freed: the code stays bound for the life of the process.
        var block = (byte*)NativeMemory.AlignedAlloc(DataSize, 64);
        NativeMemory.Clear(block, DataSize);
        for (var i = 0; i < addresses.Length; i++)
        {
            *(nint*)(block + 16 + i * sizeof(nint)) = addresses[i];
        }

        *(uint*)(block + 72) = *(uint*)taskSelf;
        foreach (var offset in MagicOffsets)
        {
            BitConverter.TryWriteBytes(target.Slice(offset, sizeof(long)), (long)(nint)block);
        }

        if (mprotect(page, PageSize, PROT_READ | PROT_EXEC) != 0)
        {
            error = $"mprotect read+execute of the {kind} stub page errno={Marshal.GetLastPInvokeError()}";
            _ = munmap(page, PageSize);
            NativeMemory.AlignedFree(block);
            return 0;
        }

        // What the kernel says, not what was asked for.
        var protection = RegionProtection(page, out var kr);
        if (protection != (PROT_READ | PROT_EXEC))
        {
            error = $"the {kind} stub page is not read+execute after mprotect (protection {protection}, " +
                $"kern_return={kr})";
            _ = munmap(page, PageSize);
            NativeMemory.AlignedFree(block);
            return 0;
        }

        pageDescription = $"{kind} stub page r-x";

        data = (nint)block;
        s_flushedThreads = (long*)(block + 8);
        s_guardedForks = (long*)(block + 88);
        error = "";
        return page;
    }

    private static nint Export(string name) => dlsym(RTLD_DEFAULT, name);

    [DllImport("libc")]
    private static extern nint dlsym(nint handle, string symbol);

    [DllImport("libc")]
    private static extern nint dlopen(string path, int mode);

    [DllImport("libc")]
    private static extern int dlclose(nint handle);

    [DllImport("libc")]
    private static extern int pthread_atfork(nint prepare, nint parent, nint child);

    [DllImport("libc", SetLastError = true)]
    private static extern nint mmap(nint addr, nuint length, int prot, int flags, int fd, long offset);

    [DllImport("libc")]
    private static extern int munmap(nint addr, nuint length);

    [DllImport("libc", SetLastError = true)]
    private static extern int mprotect(nint addr, nuint length, int prot);

    [DllImport("libc")]
    private static extern uint mach_task_self();

    [DllImport("libc")]
    private static extern int mach_vm_region(uint task, ulong* address, ulong* size, int flavor, int* info,
        uint* infoCount, uint* objectName);

    [DllImport("libc")]
    private static extern uint _dyld_image_count();

    [DllImport("libc")]
    private static extern nint _dyld_get_image_name(uint index);

    [DllImport("libc")]
    private static extern nint _dyld_get_image_header(uint index);

    [DllImport("libc")]
    private static extern nint _dyld_get_image_vmaddr_slide(uint index);
}
