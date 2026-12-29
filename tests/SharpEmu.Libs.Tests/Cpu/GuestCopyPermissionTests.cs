// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using System.Runtime.InteropServices;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Tests.Memory.GpuMemory;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// The guest's memcpy and memset stubs with a watched page under the destination, called as guest code calls them: the
/// stub, the import trampoline and the dispatch are the real ones, and the memory the export copies through only notes
/// that it was asked. The export writes the guest's memory past the protection the guest gave it, so it may make the copy
/// only where the guest may. Elsewhere the stub's own stores have to run, for the guest to get its fault; the pages are
/// writable for the host here, so those stores show in the bytes instead.
/// </summary>
[Collection("GuestFastPath")]
public sealed unsafe class GuestCopyPermissionTests
{
    private const BindingFlags Instance = BindingFlags.Instance | BindingFlags.NonPublic;
    private const string MemcpyNid = "Q3VBxCXhUHs";
    private const string MemsetNid = "8zTFvBIAIN8";
    private const int Page = (int)TrackerLayout.PageBytes;
    private const int Pages = 4;
    private const GuestPageProtection ReadWrite = GuestPageProtection.Read | GuestPageProtection.Write;

    [GuestExecutionTheory]
    [InlineData(MemcpyNid)]
    [InlineData(MemsetNid)]
    public void ACopyOverAWatchedPageGoesThroughTheExportOnlyWhereTheGuestMayMakeIt(string nid)
    {
        Exception? failure = null;
        // As in GatewayCrossingMeasurementTests: the gateway runs 64 KiB below the caller on the same stack.
        var thread = new Thread(() =>
        {
            try
            {
                Run(nid);
            }
            catch (Exception exception)
            {
                failure = exception;
            }
        }, 16 << 20);
        thread.Start();
        thread.Join();
        Assert.True(failure is null, failure?.ToString());
    }

    private static void Run(string nid)
    {
        if (!OperatingSystem.IsMacOS() || !GuestCopyWatchMap.Enabled)
        {
            return;
        }

        byte* region = null;
        for (var hint = 0x10_0000_0000UL; region == null && hint < TrackerLayout.SpaceBytes; hint += 0x10_0000_0000UL)
        {
            region = (byte*)HostMemory.Alloc((void*)hint, 2 * Pages * Page, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE);
        }

        Assert.True(region != null && (ulong)region + 2 * Pages * Page <= TrackerLayout.SpaceBytes, "no free pages below the tracked space");
        var map = (ulong*)HostMemory.Alloc(null, (nuint)(TrackerLayout.SpaceBytes / Page / 8), HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE);
        Assert.True(map != null);
        var destination = (ulong)region;
        var source = destination + Pages * Page;
        var fill = nid == MemsetNid;
        var argument = fill ? 0x5AUL : source;
        const ulong length = (Pages * Page) - 0x200;
        var modules = new ModuleManager();
        modules.Freeze();
        using var backend = new DirectExecutionBackend(modules);
        using var gpu = new GuestGpuMemory(new RecordingAddressSpace());
        var memory = new NotingMemory();
        var previousMap = GuestCopyWatchMap.Current;
        var previousGpu = GuestGpuMemoryHook.Current;
        var context = new CpuContext(memory, Generation.Gen5);
        using var caller = new Caller(backend, context);
        try
        {
            GuestGpuMemoryHook.Attach(null);
            GuestGpuMemoryHook.Attach(gpu);
            var stub = CreateStub(backend, nid, context);
            // The second page of the destination is watched. Creating the stub may have published this process's own map.
            GuestCopyWatchMap.Publish((nint)map);
            var watched = (destination / Page) + 1;
            map[watched >> 6] = 1UL << (int)(watched & 63);
            new Span<byte>((void*)source, Pages * Page).Fill(0x5A);

            void Copy(bool throughExport, string what)
            {
                memory.Written = 0;
                new Span<byte>(region, Pages * Page).Clear();
                Assert.True(destination == caller.Call(stub, destination, argument, length), what);
                Assert.True(memory.Written == (throughExport ? length : 0), $"{what}: the export was asked for {memory.Written} bytes");
                Assert.True(new ReadOnlySpan<byte>(region, Pages * Page).Count((byte)0x5A) == (throughExport ? 0 : (int)length), $"{what}: bytes of the stub");
                Assert.True(new ReadOnlySpan<byte>(region + length, 0x200).IndexOfAnyExcept((byte)0) < 0, $"{what}: bytes behind the copy");
            }

            gpu.Register(destination, Pages * Page, ReadWrite);
            gpu.Register(source, Pages * Page, ReadWrite);
            Copy(throughExport: true, "writable");
            // One page of it, not the watched one, and the last at that.
            Assert.True(gpu.NoteProtected(destination + 3 * Page, Page, GuestPageProtection.Read));
            Copy(throughExport: false, "a read-only page");
            Assert.True(gpu.NoteProtected(destination + 3 * Page, Page, ReadWrite));
            Copy(throughExport: true, "writable again");
            Assert.True(gpu.NoteProtected(source + Page, Page, 0));
            Copy(throughExport: fill, "a source page without access");
            Assert.True(gpu.NoteProtected(source + Page, Page, GuestPageProtection.Read));
            Copy(throughExport: true, "a read-only source");
            if (!fill)
            {
                // What the export cannot copy (it is not mapped) is the stub's as well. A fill it cuts short instead.
                memory.Refuses = true;
                Copy(throughExport: false, "refused by the export");
            }
        }
        finally
        {
            GuestCopyWatchMap.Publish(previousMap);
            GuestGpuMemoryHook.Attach(null);
            GuestGpuMemoryHook.Attach(previousGpu);
            _ = HostMemory.Free(map, 0, HostMemory.MEM_RELEASE);
            _ = HostMemory.Free(region, 0, HostMemory.MEM_RELEASE);
        }
    }

    // The stub the backend makes for the import, in front of the import's own trampoline.
    private static nint CreateStub(DirectExecutionBackend backend, string nid, CpuContext context)
    {
        var type = typeof(DirectExecutionBackend);
        type.GetField("_cpuContext", Instance)!.SetValue(backend, context);
        type.GetField("_guestFastPathEnabled", Instance)!.SetValue(backend, true);
        var entryType = type.GetNestedType("ImportStubEntry", BindingFlags.NonPublic)!;
        var entries = Array.CreateInstance(entryType, 1);
        var export = new ExportedFunction("libc", nid, "copy", Generation.Gen5,
            nid == MemsetNid ? KernelMemoryCompatExports.Memset : KernelMemoryCompatExports.Memcpy);
        var constructor = entryType.GetConstructors(BindingFlags.Instance | BindingFlags.Public).Single();
        entries.SetValue(constructor.Invoke([0x200000UL, nid, export, true, false, false, false, 0UL]), 0);
        type.GetField("_importEntries", Instance)!.SetValue(backend, entries);
        var trampoline = (nint)type.GetMethod("CreateImportHandlerTrampoline", Instance)!.Invoke(backend, [0])!;
        Assert.NotEqual(0, trampoline);
        object?[] arguments = [nid, trampoline, null];
        Assert.True((bool)type.GetMethod("TryCreateGuestFastPathStub", Instance)!.Invoke(backend, arguments)!);
        return (nint)arguments[2]!;
    }

    // The memory of the exports: a write is noted and not made.
    private sealed class NotingMemory : ICpuMemory
    {
        public ulong Written { get; set; }

        public bool Refuses { get; set; }

        public bool TryRead(ulong virtualAddress, Span<byte> destination) => false;

        public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source) => Note((ulong)source.Length);

        public bool TryCopy(ulong destinationAddress, ulong sourceAddress, ulong length) => Note(length);

        private bool Note(ulong length)
        {
            Written += Refuses ? 0 : length;
            return !Refuses;
        }
    }

    // Calls a stub with three arguments from native code that has pointed the host stack slot below its own frame, as
    // guest code runs. RDI, RSI, RDX = the arguments, RCX = the stub, R8 = the slot.
    private sealed class Caller : IDisposable
    {
        private readonly DirectExecutionBackend _backend;
        private readonly CpuContext _context;
        private readonly ulong* _hostRspSlot = (ulong*)NativeMemory.AllocZeroed(sizeof(ulong));
        private readonly uint _hostRspTlsIndex;
        private readonly byte* _code;

        public Caller(DirectExecutionBackend backend, CpuContext context)
        {
            _backend = backend;
            _context = context;
            _hostRspTlsIndex = (uint)typeof(DirectExecutionBackend).GetField("_hostRspSlotTlsIndex", Instance)!.GetValue(backend)!;
            Assert.True(DirectExecutionPlatform.Current.SetTlsValue(_hostRspTlsIndex, (nint)_hostRspSlot));
            _code = (byte*)HostMemory.Alloc(null, 4096, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_EXECUTE_READWRITE);
            byte[] code =
            [
                0x55, 0x53, 0x48, 0x83, 0xEC, 0x08,             // push rbp / push rbx / sub rsp, 8 (16-align the call)
                0x48, 0x8D, 0x84, 0x24, 0x00, 0x00, 0xFF, 0xFF, // lea rax, [rsp - 0x10000]
                0x48, 0x83, 0xE0, 0xF0,                         // and rax, -16
                0x49, 0x89, 0x00,                               // mov [r8], rax
                0xFF, 0xD1,                                     // call rcx
                0x48, 0x83, 0xC4, 0x08, 0x5B, 0x5D, 0xC3,       // add rsp, 8 / pop rbx / pop rbp / ret
            ];
            code.CopyTo(new Span<byte>(_code, code.Length));
            Assert.True(HostMemory.Protect(_code, 4096, HostMemory.PAGE_EXECUTE_READ, out _));
            HostMemory.FlushInstructionCache(_code, 4096);
        }

        public ulong Call(nint stub, ulong destination, ulong argument, ulong length) =>
            EmittedCode.Call(_backend, (nint)_code, _context, destination, argument, length, (ulong)stub, (ulong)_hostRspSlot);

        public void Dispose()
        {
            DirectExecutionPlatform.Current.SetTlsValue(_hostRspTlsIndex, 0);
            _ = HostMemory.Free(_code, 0, HostMemory.MEM_RELEASE);
            NativeMemory.Free(_hostRspSlot);
        }
    }
}
