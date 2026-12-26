// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using Iced.Intel;
using SharpEmu.Core.Cpu;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Tests.Agc;
using SharpEmu.Libs.Tests.Memory;
using SharpEmu.Libs.Tests.Memory.HostViews;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// sceAgcCbReleaseMem's native stub as machine code against the export: twelve arguments, six of them on the stack, the
/// same command buffer in and the same bytes, cursor and return value out, or a decline that leaves everything alone.
/// </summary>
[Collection(AgcCommandBufferChainCollection.Name)]
public sealed unsafe class AgcReleaseMemStubTests
{
    private const string Nid = "wr23dPKyWc0";
    private const ulong Sentinel = 0x5EEDFACE_0BADF00DUL;
    private const int BlockBytes = 0x400;
    private const int PacketOffset = 0x100;
    // RDI, RSI, RDX, RCX, R8, R9 and the six stack words, then what the fallback saw (the same twelve and RSP), its
    // flag and the RSP the stub was entered with.
    private const int ArgumentCount = 12;
    private const int SeenSlot = 12;
    private const int SeenRspSlot = 24;
    private const int FallbackRanSlot = 25;
    private const int EntryRspSlot = 26;
    private const int SlotCount = 27;

    [NativeX64Fact]
    public void TheStubWritesWhatTheExportWritesAndDeclinesTheRest()
    {
        using var stub = new Harness(fallback => DirectExecutionBackend.EmitGuestAgcStub(Nid, fallback));
        var manager = new ModuleManager();
        manager.RegisterExports(SharpEmu.Generated.SysAbiExportRegistry.CreateExports(Generation.Gen5));
        var random = new System.Random(0x5A17);
        ulong Wide() => (ulong)random.NextInt64() | ((ulong)random.Next(2) << 63);
        // A byte argument with garbage above it, as a caller may leave in the register or the stack word.
        ulong Byte(int below) => (Wide() & ~0xFFUL) | (uint)random.Next(below);
        var answered = 0;
        var seen = new HashSet<(int, int)>();
        var native = (byte*)NativeMemory.AlignedAlloc(BlockBytes, 16);
        var managed = (byte*)NativeMemory.AlignedAlloc(BlockBytes, 16);
        try
        {
            for (var iteration = 0; iteration < 4000; iteration++)
            {
                var room = random.Next(7) switch { 0 => 32, 1 => 28, 2 => 36, 3 => 0, 4 => -64, _ => 0x200 };
                var reserved = (uint)random.Next(3) * 3;
                var arguments = new ulong[ArgumentCount];
                arguments[1] = Wide();
                arguments[2] = Wide();
                arguments[3] = Byte(random.Next(8) == 0 ? 256 : 2);
                arguments[4] = Wide();
                arguments[5] = random.Next(8) == 0 ? 0 : Wide() & ~(ulong)(uint)random.Next(8);
                arguments[6] = Byte(random.Next(8) == 0 ? 256 : 7);
                arguments[7] = Wide();
                arguments[8] = Wide();
                arguments[9] = Wide();
                arguments[10] = Byte(random.Next(8) == 0 ? 256 : 8);
                arguments[11] = Wide();
                var nullBuffer = random.Next(40) == 0;
                var garbage = random.Next();
                foreach (var block in new[] { (nint)native, (nint)managed })
                {
                    var bytes = new Span<byte>((void*)block, BlockBytes);
                    new System.Random(garbage).NextBytes(bytes);
                    *(ulong*)(block + 0x10) = (ulong)block + PacketOffset;
                    *(ulong*)(block + 0x18) = (ulong)((long)block + PacketOffset + room);
                    *(uint*)(block + 0x30) = reserved;
                }

                arguments[0] = nullBuffer ? 0 : (ulong)managed;
                var memory = new TwoRegionMemory(managed, arguments);
                var context = new CpuContext(memory, Generation.Gen5);
                CpuRegister[] registers = [CpuRegister.Rdi, CpuRegister.Rsi, CpuRegister.Rdx, CpuRegister.Rcx, CpuRegister.R8, CpuRegister.R9];
                for (var index = 0; index < registers.Length; index++)
                {
                    context[registers[index]] = arguments[index];
                }

                context[CpuRegister.Rsp] = TwoRegionMemory.StackBase;
                context.DeclineGuestCallbacks = true;
                manager.Dispatch(Nid, context);

                arguments[0] = nullBuffer ? 0 : (ulong)native;
                var result = stub.Call(arguments);
                var where = $"room={room} reserved={reserved} dst={arguments[3] & 0xFF} sel={arguments[6] & 0xFF} int={arguments[10] & 0xFF}";
                if (result == Sentinel)
                {
                    // Only what the stub documents: no buffer, no room, or a packet that is not the arguments as they are.
                    var plain = (arguments[3] & 0xFF) <= 1 && (arguments[6] & 0xFF) <= 3 && (arguments[10] & 0xFF) <= 3;
                    Assert.True(nullBuffer || context.GuestCallbackDeclined || !plain, "declined a packet it builds: " + where);
                    Assert.True(stub.FallbackSaw(arguments), "the fallback saw other arguments: " + where);
                    var untouched = new byte[BlockBytes];
                    new System.Random(garbage).NextBytes(untouched);
                    Assert.True(new Span<byte>(native + PacketOffset, BlockBytes - PacketOffset).SequenceEqual(untouched.AsSpan(PacketOffset)), where);
                    Assert.Equal((ulong)native + PacketOffset, *(ulong*)(native + 0x10));
                    continue;
                }

                answered++;
                seen.Add(((int)(arguments[6] & 0xFF), (int)(arguments[10] & 0xFF)));
                Assert.False(stub.FallbackRan, where);
                Assert.False(context.GuestCallbackDeclined, where);
                Assert.NotEqual(0UL, context[CpuRegister.Rax]);
                Assert.Equal(context[CpuRegister.Rax] - (ulong)managed, result - (ulong)native);
                Assert.Equal(*(ulong*)(managed + 0x10) - (ulong)managed, *(ulong*)(native + 0x10) - (ulong)native);
                Assert.True(new Span<byte>(managed + 0x20, BlockBytes - 0x20).SequenceEqual(new Span<byte>(native + 0x20, BlockBytes - 0x20)), where);
            }
        }
        finally
        {
            NativeMemory.AlignedFree(native);
            NativeMemory.AlignedFree(managed);
        }

        // The arguments above make a packet the stub builds in about 395 of the 4,000 cases (each refusal is checked above).
        Assert.InRange(answered, 300, 500);
        // Every data selection and interrupt it takes was taken.
        Assert.Equal(16, seen.Count);
    }

    [Fact]
    public void TheStubIsInstalledWithItsExportAndRecordsItsWriter()
    {
        var all = new ModuleManager();
        all.RegisterExports(SharpEmu.Generated.SysAbiExportRegistry.CreateExports(Generation.Gen5));
        Assert.True(DirectExecutionBackend.IsAgcStubImport(Nid));
        Assert.True(DirectExecutionBackend.IsAgcBuilderLeafImport(Nid));
        Assert.True(DirectExecutionBackend.IsAgcStubAllowed(Nid, packetStubsEnabled: true, patchStubsEnabled: false, all));
        Assert.False(DirectExecutionBackend.IsAgcStubAllowed(Nid, packetStubsEnabled: false, patchStubsEnabled: true, all));
        Assert.False(DirectExecutionBackend.IsAgcStubAllowed(Nid, packetStubsEnabled: true, patchStubsEnabled: true, new ModuleManager()));

        var record = new AgcNativeWriterRecord(unchecked((nint)0x1234_5678_9000L), 0x10F, DirectExecutionBackend.GuestTlsBlockLoad.GsIndexedKeys);
        var assembler = new Assembler(64);
        DirectExecutionBackend.EmitAgcNativeWriterRecord(assembler, record);
        var snippet = DirectExecutionBackend.AssembleGuestStub(assembler);
        snippet.Add(0xC3);
        // The record stands between the cursor's store and the one ret.
        var code = DirectExecutionBackend.EmitGuestAgcStub(Nid, 0x1000, record).ToArray();
        Assert.True(code.AsSpan().IndexOf(snippet.ToArray()) > 0);
        Assert.True(DirectExecutionBackend.EmitGuestAgcStub(Nid, 0x1000).ToArray().AsSpan().IndexOf(snippet.ToArray()) < 0);
    }

    /// <summary>
    /// Nanoseconds per call through the real import trampoline, the export as a builder leaf against the stub
    /// (SHARPEMU_GATEWAY_BENCH_OUTPUT names the report file, with ".release" added; ordinary runs measure nothing).
    /// </summary>
    [NativeX64Fact]
    public void ReleaseMemCallCostMeasurement()
    {
        var output = Environment.GetEnvironmentVariable("SHARPEMU_GATEWAY_BENCH_OUTPUT");
        if (string.IsNullOrEmpty(output))
        {
            return;
        }

        Exception? failure = null;
        var lines = new List<string>();
        var thread = new Thread(() =>
        {
            try
            {
                Measure(lines);
            }
            catch (Exception exception)
            {
                failure = exception;
            }
        }, 16 << 20);
        thread.Start();
        thread.Join();
        File.WriteAllLines(output + ".release", lines);
        Assert.Null(failure);
    }

    private static void Measure(List<string> lines)
    {
        const BindingFlags Instance = BindingFlags.Instance | BindingFlags.NonPublic;
        using var memory = new PhysicalVirtualMemory(viewHost: HostViewMemory.Create(), backingBytes: HostViewTestSupport.BackingSize);
        Assert.True(memory.TryAllocateGuestMemory(0x10000, 0x4000, out var block));
        var modules = new ModuleManager();
        modules.RegisterExports(SharpEmu.Generated.SysAbiExportRegistry.CreateExports(Generation.Gen5));
        modules.Freeze();
        using var backend = new DirectExecutionBackend(modules);
        var type = typeof(DirectExecutionBackend);
        type.GetField("_cpuContext", Instance)!.SetValue(backend, new CpuContext(new TrackedCpuMemory(memory), Generation.Gen5));
        type.GetField("_leafDiagnosticsOff", Instance)!.SetValue(backend, true);
        var entryType = type.GetNestedType("ImportStubEntry", BindingFlags.NonPublic)!;
        var entries = Array.CreateInstance(entryType, 1);
        Assert.True(modules.TryGetExport(Nid, out var export));
        entries.SetValue(Activator.CreateInstance(entryType, [0x200000UL, Nid, export, false, false, false, false, 0UL]), 0);
        type.GetField("_importEntries", Instance)!.SetValue(backend, entries);
        var trampoline = (nint)type.GetMethod("CreateImportHandlerTrampoline", Instance)!.Invoke(backend, [0])!;
        var hostRspSlot = (ulong*)NativeMemory.AllocZeroed(sizeof(ulong));
        var hostRspTlsIndex = (uint)type.GetField("_hostRspSlotTlsIndex", Instance)!.GetValue(backend)!;
        Assert.True(DirectExecutionPlatform.Current.SetTlsValue(hostRspTlsIndex, (nint)hostRspSlot));
        try
        {
            var guestStack = block + 0xF000;
            using var stub = new Harness(_ => DirectExecutionBackend.EmitGuestAgcStub(Nid, trampoline), hostRspSlot, guestStack);
            using var managed = new Harness(_ => JumpTo(trampoline), hostRspSlot, guestStack);
            ulong[] arguments = [block, 0x28, 0x1234, 0, 3, block + 0x8000, 2, 0x1122334455667788, 0, 0, 0, 0];
            *(ulong*)(block + 0x18) = block + 0x8000;
            double Nanos(Harness harness, int count)
            {
                var ticks = 0L;
                for (var done = 0; done < count; done += 512)
                {
                    *(ulong*)(block + 0x10) = block + PacketOffset;
                    var start = Stopwatch.GetTimestamp();
                    harness.Repeat(arguments, 512);
                    ticks += Stopwatch.GetTimestamp() - start;
                    Assert.Equal(block + PacketOffset + 512 * 32, *(ulong*)(block + 0x10));
                }

                return ticks * 1e9 / Stopwatch.Frequency / count;
            }

            for (var warm = 0; warm < 5; warm++)
            {
                Nanos(managed, 200_000);
                Nanos(stub, 200_000);
            }

            for (var round = 0; round < 6; round++)
            {
                lines.Add(FormattableString.Invariant($"round {round}: export_ns={Nanos(managed, 200_000):F1} stub_ns={Nanos(stub, 200_000):F1}"));
            }
        }
        finally
        {
            DirectExecutionPlatform.Current.SetTlsValue(hostRspTlsIndex, 0);
            NativeMemory.Free(hostRspSlot);
        }
    }

    private static List<byte> JumpTo(nint target)
    {
        var a = new Assembler(64);
        DirectExecutionBackend.EmitGuestStubFallback(a, target);
        return DirectExecutionBackend.AssembleGuestStub(a);
    }

    /// <summary>The managed export's memory: the command buffer block and the six stack words above a return address.</summary>
    private sealed class TwoRegionMemory(byte* block, ulong[] arguments) : ICpuMemory
    {
        public const ulong StackBase = 0x7000_0000;

        public bool TryRead(ulong virtualAddress, Span<byte> destination)
        {
            if (virtualAddress - StackBase < 56 && virtualAddress - StackBase + (ulong)destination.Length <= 56)
            {
                var stack = new ulong[7];
                arguments.AsSpan(6, 6).CopyTo(stack.AsSpan(1));
                MemoryMarshal.AsBytes(stack.AsSpan()).Slice((int)(virtualAddress - StackBase), destination.Length).CopyTo(destination);
                return true;
            }

            var offset = virtualAddress - (ulong)block;
            if (offset > BlockBytes || (ulong)destination.Length > BlockBytes - offset)
            {
                return false;
            }

            new ReadOnlySpan<byte>(block + offset, destination.Length).CopyTo(destination);
            return true;
        }

        public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source)
        {
            var offset = virtualAddress - (ulong)block;
            if (offset > BlockBytes || (ulong)source.Length > BlockBytes - offset)
            {
                return false;
            }

            source.CopyTo(new Span<byte>(block + offset, source.Length));
            return true;
        }
    }

    /// <summary>A stub behind an adapter that takes the twelve arguments from a native block, and a fallback that records them.</summary>
    private sealed class Harness : IDisposable
    {
        private const int FallbackOffset = 0;
        private const int StubOffset = 0x200;
        private const int AdapterOffset = 0x600;
        private readonly byte* _page;
        private readonly ulong* _slots = (ulong*)NativeMemory.AlignedAlloc(SlotCount * sizeof(ulong), 64);
        private readonly delegate* unmanaged<ulong, ulong> _entry;

        public Harness(Func<nint, List<byte>> emit, ulong* hostRspSlot = null, ulong guestStack = 0)
        {
            _page = (byte*)HostMemory.Alloc(null, 4096, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_EXECUTE_READWRITE);
            Assert.True(_page != null);
            NativeMemory.Clear(_slots, SlotCount * sizeof(ulong));
            Place(Fallback(), FallbackOffset, StubOffset);
            Place(emit((nint)(_page + FallbackOffset)), StubOffset, AdapterOffset);
            Place(Adapter(hostRspSlot, guestStack), AdapterOffset, 4096);
            Assert.True(HostMemory.Protect(_page, 4096, HostMemory.PAGE_EXECUTE_READ, out _));
            HostMemory.FlushInstructionCache(_page, 4096);
            _entry = (delegate* unmanaged<ulong, ulong>)(_page + AdapterOffset);
        }

        public bool FallbackRan => _slots[FallbackRanSlot] != 0;

        public ulong Call(ulong[] arguments) => Repeat(arguments, 1);

        public ulong Repeat(ulong[] arguments, int count)
        {
            arguments.CopyTo(new Span<ulong>(_slots, ArgumentCount));
            _slots[FallbackRanSlot] = 0;
            return _entry((ulong)count);
        }

        public bool FallbackSaw(ulong[] arguments) =>
            FallbackRan && new Span<ulong>(_slots + SeenSlot, ArgumentCount).SequenceEqual(arguments) &&
            _slots[SeenRspSlot] == _slots[EntryRspSlot];

        public void Dispose()
        {
            HostMemory.Free(_page, 0, HostMemory.MEM_RELEASE);
            NativeMemory.AlignedFree(_slots);
        }

        private List<byte> Fallback()
        {
            var a = new Assembler(64);
            a.mov(rax, (ulong)_slots);
            AssemblerRegister64[] registers = [rdi, rsi, rdx, rcx, r8, r9];
            for (var index = 0; index < registers.Length; index++)
            {
                a.mov(__qword_ptr[rax + (SeenSlot + index) * 8], registers[index]);
                a.mov(r10, __qword_ptr[rsp + 8 + index * 8]);
                a.mov(__qword_ptr[rax + (SeenSlot + 6 + index) * 8], r10);
            }

            a.mov(__qword_ptr[rax + SeenRspSlot * 8], rsp);
            a.mov(__qword_ptr[rax + FallbackRanSlot * 8], 1);
            a.mov(rax, Sentinel);
            a.ret();
            return DirectExecutionBackend.AssembleGuestStub(a);
        }

        // RDI (RCX on Windows) = calls to make: each loads the registers again, over the same six stack words.
        private List<byte> Adapter(ulong* hostRspSlot, ulong guestStack)
        {
            var a = new Assembler(64);
            AssemblerRegister64[] saved = [rbx, rbp, rdi, rsi, r12, r13, r14, r15];
            foreach (var register in saved)
            {
                a.push(register);
            }

            // Eight pushes and the return address, six stack words and eight bytes more: 16-byte aligned at the call.
            a.sub(rsp, 56);
            a.mov(r12, OperatingSystem.IsWindows() ? rcx : rdi);
            a.mov(rbx, (ulong)_slots);
            if (hostRspSlot != null)
            {
                // The gateway runs 64 KiB below, as GatewayCrossingMeasurementTests sets it up.
                a.lea(rax, __[rsp - 0x10000]);
                a.and(rax, -16);
                a.mov(r10, (ulong)hostRspSlot);
                a.mov(__qword_ptr[r10], rax);
            }

            a.mov(r13, rsp);
            if (guestStack != 0)
            {
                // The gateway's export reads its stack words as guest memory.
                a.mov(rsp, guestStack);
            }

            for (var index = 0; index < 6; index++)
            {
                a.mov(rax, __qword_ptr[rbx + (6 + index) * 8]);
                a.mov(__qword_ptr[rsp + index * 8], rax);
            }

            a.lea(rax, __[rsp - 8]);
            a.mov(__qword_ptr[rbx + EntryRspSlot * 8], rax);
            var again = a.CreateLabel();
            a.Label(ref again);
            AssemblerRegister64[] registers = [rdi, rsi, rdx, rcx, r8, r9];
            for (var index = 0; index < registers.Length; index++)
            {
                a.mov(registers[index], __qword_ptr[rbx + index * 8]);
            }

            a.mov(rax, (ulong)(_page + StubOffset));
            a.call(rax);
            a.dec(r12);
            a.jnz(again);
            a.mov(rsp, r13);
            a.add(rsp, 56);
            for (var index = saved.Length - 1; index >= 0; index--)
            {
                a.pop(saved[index]);
            }

            a.ret();
            return DirectExecutionBackend.AssembleGuestStub(a);
        }

        private void Place(List<byte> code, int offset, int end)
        {
            Assert.True(offset + code.Count <= end);
            for (var index = 0; index < code.Count; index++)
            {
                _page[offset + index] = code[index];
            }
        }
    }
}
