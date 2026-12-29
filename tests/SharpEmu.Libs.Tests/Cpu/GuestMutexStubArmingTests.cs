// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Core.Cpu.Emulation;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// The backend arms the native mutex stubs on macOS through the platform's capabilities (the gs-indexed TLS read),
/// sharing the key the fast-path stubs of DirectExecutionBackend.FastPath.cs publish their block in, and leaves
/// pthread_self/getspecific/getthreadid to those stubs. SHARPEMU_HLE_FAST_MUTEX=0 (or SHARPEMU_HLE_FAST_PATH=0) in the
/// test process's environment turns the stubs off, which this test then checks instead.
/// </summary>
[Collection("GuestFastPath")]
public sealed class GuestMutexStubArmingTests
{
    private const BindingFlags Instance = BindingFlags.Instance | BindingFlags.NonPublic;

    [GuestExecutionFact]
    public void OnMacOsTheMutexStubsReadTheFastPathKeyThroughGs()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var modules = new ModuleManager();
        modules.Freeze();
        using var backend = new DirectExecutionBackend(modules, installFaultHandling: false);
        try
        {
            Invoke(backend, "ConfigureGuestFastPath");
            Invoke(backend, "ConfigureGuestStubs");
            var off = Environment.GetEnvironmentVariable("SHARPEMU_HLE_FAST_MUTEX") == "0" ||
                Environment.GetEnvironmentVariable("SHARPEMU_HLE_FAST_PATH") == "0" ||
                !KernelPthreadCompatExports.NativeMutexStubsAllowed;
            Assert.Equal(!off, Field<bool>(backend, "_mutexStubsReady"));
            Assert.False(Field<bool>(backend, "_threadStubsReady"));
            var stub = (List<byte>?)typeof(DirectExecutionBackend).GetMethod("TryEmitGuestStub", Instance)!
                .Invoke(backend, [DirectExecutionBackend.MutexLockStubNid, (nint)0x1000, null]);
            if (off)
            {
                Assert.Null(stub);
                return;
            }

            Assert.Equal(DirectExecutionBackend.GuestTlsBlockLoad.GsIndexedKeys,
                Field<DirectExecutionBackend.GuestTlsBlockLoad>(backend, "_guestStubTlsBlockLoad"));
            var key = Field<uint>(backend, "_fastPathBlockTlsIndex");
            Assert.NotEqual(uint.MaxValue, key);
            Assert.Equal(key, Field<uint>(backend, "_guestFastPathTlsIndex"));
            Assert.NotNull(stub);
            Assert.Equal(DirectExecutionBackend.EmitGuestMutexLockStub(key, 0x1000, DirectExecutionBackend.GuestTlsBlockLoad.GsIndexedKeys), stub);
            byte[] load = [0x65, 0x4C, 0x8B, 0x14, 0x25, .. BitConverter.GetBytes(key * 8)]; // mov r10, gs:[key * 8]
            Assert.True(Contains(stub!, load), "the lock stub does not read the block through the gs-indexed key");
        }
        finally
        {
            GuestFastPath.Disable();
        }
    }

    private static void Invoke(DirectExecutionBackend backend, string name) =>
        typeof(DirectExecutionBackend).GetMethod(name, Instance)!.Invoke(backend, null);

    private static T Field<T>(DirectExecutionBackend backend, string name) =>
        (T)typeof(DirectExecutionBackend).GetField(name, Instance)!.GetValue(backend)!;

    private static bool Contains(List<byte> haystack, byte[] needle)
    {
        for (var start = 0; start + needle.Length <= haystack.Count; start++)
        {
            var match = true;
            for (var i = 0; i < needle.Length && match; i++)
            {
                match = haystack[start + i] == needle[i];
            }

            if (match)
            {
                return true;
            }
        }

        return false;
    }
}
