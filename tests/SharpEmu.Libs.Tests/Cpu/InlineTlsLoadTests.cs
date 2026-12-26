// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>A guest's load of its thread pointer becomes one load from the host thread's slots, in the same place.</summary>
public sealed unsafe class InlineTlsLoadTests : IDisposable
{
    private const int PageBytes = 4096;
    private const int BlockBytes = 256;

    private readonly DirectExecutionBackend _backend = new(new ModuleManager());
    private readonly byte* _code = (byte*)HostMemory.Alloc(
        null, PageBytes, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_EXECUTE_READWRITE);
    private readonly byte* _block = (byte*)HostMemory.Alloc(
        null, PageBytes, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE);

    public void Dispose()
    {
        _backend.Dispose();
        HostMemory.Free(_code, 0, HostMemory.MEM_RELEASE);
        HostMemory.Free(_block, 0, HostMemory.MEM_RELEASE);
    }

    [GuestExecutionFact]
    public void TheLoadStaysOneInstructionInItsPlace()
    {
        // mov rax, fs:[0]; mov r9, fs:[0]; mov rax, r9; ret
        byte[] guest = [0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0, 0x64, 0x4C, 0x8B, 0x0C, 0x25, 0, 0, 0, 0, 0x4C, 0x89, 0xC8, 0xC3];
        Patch(guest);

        Assert.True(DirectExecutionBackend.TryGetThreadSlotOffset(Slot, out var offset));
        var expected = guest.ToArray();
        foreach (var load in (int[])[0, 9])
        {
            expected[load] = 0x65;
            BitConverter.TryWriteBytes(expected.AsSpan(load + 5), offset);
        }

        Assert.Equal(expected, new ReadOnlySpan<byte>(_code, guest.Length).ToArray());
        Assert.Equal((ulong)_block, Run());
    }

    [GuestExecutionFact]
    public void EachThreadReadsItsOwnPointer()
    {
        Patch([0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0, 0xC3]);
        var seen = new ulong[8];
        var threads = Enumerable.Range(0, seen.Length).Select(index => new Thread(() =>
        {
            Assert.True(DirectExecutionPlatform.Current.SetTlsValue(Slot, (nint)(_block + index * 64)));
            Thread.Sleep(5);
            seen[index] = Call();
        })).ToArray();
        foreach (var thread in threads) thread.Start();
        foreach (var thread in threads) thread.Join();
        Assert.Equal(Enumerable.Range(0, seen.Length).Select(index => (ulong)(_block + index * 64)), seen);
    }

    [GuestExecutionFact]
    public void ALoadOfAFieldKeepsTheFlagsAndTheRedZone()
    {
        *(ulong*)(_block + 0x30) = 0x1122_3344_5566_7788;
        // mov qword [rsp-8], 0x77; cmp eax, eax; mov rcx, fs:[0x30]; jne fail; cmp qword [rsp-8], 0x77; jne fail;
        // mov rax, rcx; ret; fail: xor eax, eax; ret
        Patch([
            0x48, 0xC7, 0x44, 0x24, 0xF8, 0x77, 0, 0, 0,
            0x39, 0xC0,
            0x64, 0x48, 0x8B, 0x0C, 0x25, 0x30, 0, 0, 0,
            0x75, 0x0C,
            0x48, 0x83, 0x7C, 0x24, 0xF8, 0x77,
            0x75, 0x04,
            0x48, 0x89, 0xC8, 0xC3,
            0x31, 0xC0, 0xC3,
        ]);
        Assert.NotEqual(0x64, _code[11]);
        Assert.Equal(0x1122_3344_5566_7788UL, Run());
    }

    private uint Slot => (uint)typeof(DirectExecutionBackend)
        .GetField("_guestTlsBaseTlsIndex", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(_backend)!;

    private void Patch(byte[] guest)
    {
        new Span<byte>(_code, BlockBytes).Fill(0x90);
        guest.CopyTo(new Span<byte>(_code, guest.Length));
        typeof(DirectExecutionBackend).GetMethod("PatchTlsPatternsInRange", BindingFlags.Instance | BindingFlags.NonPublic)!
            .Invoke(_backend, [(ulong)_code, (ulong)_code + BlockBytes]);
    }

    private ulong Call() => EmittedCode.Call(
        _backend, (nint)_code, new CpuContext(new FakeCpuMemory(0x1_0000_0000, 0x1000), Generation.Gen5), 0);

    private ulong Run()
    {
        Assert.True(DirectExecutionPlatform.Current.SetTlsValue(Slot, (nint)_block));
        try
        {
            return Call();
        }
        finally
        {
            DirectExecutionPlatform.Current.SetTlsValue(Slot, 0);
        }
    }
}
