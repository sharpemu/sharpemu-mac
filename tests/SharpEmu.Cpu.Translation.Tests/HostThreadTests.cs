// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.Translation.Tests;

public sealed unsafe partial class HostThreadTests
{
    /// <summary>
    /// Stubs of the emulator read the slots of pthread_key_create through gs, on whichever thread they run. Every
    /// thread must find its own value there, also one that pthread_setspecific changed since.
    /// </summary>
    [NativeFact]
    public void GuestCodeReadsTheSlotsOfItsThread()
    {
        Assert.Equal(0, pthread_key_create(out var key, null));
        try
        {
            lock (GuestMemory.Gate)
            {
                ControlFlowTests.Assemble(a => a.mov(rax, __qword_ptr.gs[(long)key * 8])).CopyTo(GuestMemory.CodeBytes);
                using var code = new GuestCode(GuestMemory.Read, MemoryOrdering.Barriers, GuestProgram.Stops);
                var failures = new List<string>();
                var threads = Enumerable.Range(1, 4).Select(n => new Thread(() =>
                {
                    using var runner = new GuestRunner(code);
                    for (var round = 0; round < 3; round++)
                    {
                        var value = (nint)(0x1000 * n + round);
                        _ = pthread_setspecific(key, value);
                        runner.State->GsBase = HostThread.SlotBase;
                        runner.State->Rip = GuestMemory.Code;
                        var exit = runner.Run();
                        if (exit != GuestExit.StopAddress || runner.State->Gpr[0] != (ulong)value)
                        {
                            lock (failures)
                            {
                                failures.Add($"thread {n}: {exit}, 0x{runner.State->Gpr[0]:X} instead of 0x{value:X}");
                            }
                        }
                    }
                })).ToArray();
                Array.ForEach(threads, thread => thread.Start());
                Array.ForEach(threads, thread => thread.Join());
                Assert.Empty(failures);
            }
        }
        finally
        {
            _ = pthread_key_delete(key);
        }
    }

    [LibraryImport("libSystem.B.dylib")]
    private static partial int pthread_key_create(out nuint key, void* destructor);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int pthread_key_delete(nuint key);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int pthread_setspecific(nuint key, nint value);
}
