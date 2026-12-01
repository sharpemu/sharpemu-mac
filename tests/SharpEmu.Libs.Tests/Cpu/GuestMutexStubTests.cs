// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Tests.Agc;
using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

[Collection(AgcCommandBufferChainCollection.Name)]
public sealed unsafe class GuestMutexStubTests
{
    private const ulong Sentinel = 0x5EEDFACE_0BADF00DUL;
    private const string MutexInitNid = "cmo1RIYva9o";
    private const string MutexattrInitNid = "F8bUHwAG284";
    private const string MutexattrSettypeNid = "iMp8QpE+XO4";
    private const string MutexDestroyNid = "2Of0f+3mhhE";
    private const ulong RecursiveType = 2;

    private const string MutexTrylockNid = "upoVrzMHFeE";

    [DllImport("kernel32.dll")]
    private static extern uint TlsAlloc();

    [DllImport("kernel32.dll")]
    private static extern bool TlsFree(uint index);

    [DllImport("kernel32.dll")]
    private static extern bool TlsSetValue(uint index, nint value);

    [DllImport("libc", EntryPoint = "pthread_key_create")]
    private static extern int PthreadKeyCreate(out nuint key, nint destructor);

    [DllImport("libc", EntryPoint = "pthread_key_delete")]
    private static extern int PthreadKeyDelete(nuint key);

    [DllImport("libc", EntryPoint = "pthread_setspecific")]
    private static extern int PthreadSetspecific(nuint key, nint value);

    // Windows reads the block from the TEB TLS slots; macOS from the gs-indexed pthread key array, the read the
    // backend uses there (DirectExecutionCapabilities.EmittedTlsFastPath).
    private static bool Supported =>
        (OperatingSystem.IsWindows() || OperatingSystem.IsMacOS()) && RuntimeInformation.ProcessArchitecture == Architecture.X64;

    private static DirectExecutionBackend.GuestTlsBlockLoad HostLoad => OperatingSystem.IsWindows()
        ? DirectExecutionBackend.GuestTlsBlockLoad.ThreadBlockSlots
        : DirectExecutionBackend.GuestTlsBlockLoad.GsIndexedKeys;

    private sealed class Fixture : IDisposable
    {
        public readonly ModuleManager Manager = new();
        public readonly DirectMemory Memory = new();
        public readonly uint TlsIndex;
        public readonly GuestStubTests.GuestStubHarness Lock;
        public readonly GuestStubTests.GuestStubHarness Unlock;
        private readonly List<nint> _blocks = new();

        public Fixture()
        {
            Manager.RegisterExports(SharpEmu.Generated.SysAbiExportRegistry.CreateExports(Generation.Gen5));
            KernelPthreadCompatExports.EnableNativeMutexWords();
            if (OperatingSystem.IsWindows())
            {
                TlsIndex = TlsAlloc();
            }
            else
            {
                TlsIndex = PthreadKeyCreate(out var key, 0) == 0 ? checked((uint)key) : uint.MaxValue;
            }

            var index = OperatingSystem.IsWindows() ? Math.Min(TlsIndex, DirectExecutionBackend.WindowsTlsMaximumSlots - 1) : TlsIndex;
            Lock = new GuestStubTests.GuestStubHarness(fallback => DirectExecutionBackend.EmitGuestMutexLockStub(index, fallback, HostLoad));
            Unlock = new GuestStubTests.GuestStubHarness(fallback => DirectExecutionBackend.EmitGuestMutexUnlockStub(index, fallback, HostLoad));
        }

        public bool Usable => OperatingSystem.IsWindows() ? TlsIndex < DirectExecutionBackend.WindowsTlsMaximumSlots : TlsIndex != uint.MaxValue;

        private void SetSlot(nint value)
        {
            if (OperatingSystem.IsWindows())
            {
                Assert.True(TlsSetValue(TlsIndex, value));
            }
            else
            {
                Assert.Equal(0, PthreadSetspecific(TlsIndex, value));
            }
        }

        public ulong BindCurrentThread(bool hostThread = false)
        {
            var handle = KernelPthreadState.GetCurrentThreadHandle();
            var block = (nint)NativeMemory.AllocZeroed(64);
            *(ulong*)(block + GuestFastPath.BlockSelfHandleOffset) = hostThread ? 0 : handle;
            *(ulong*)(block + GuestFastPath.BlockOwnerHandleOffset) = handle;
            lock (_blocks)
            {
                _blocks.Add(block);
            }

            SetSlot(block);
            return handle;
        }

        public CpuContext Context() => new(Memory, Generation.Gen5);

        public int Dispatch(string nid, ulong rdi, ulong rsi = 0)
        {
            var context = Context();
            context[CpuRegister.Rdi] = rdi;
            context[CpuRegister.Rsi] = rsi;
            return (int)Manager.Dispatch(nid, context);
        }

        public ulong CreateMutex(ulong type = 0)
        {
            var variable = Memory.Allocate(8);
            ulong attr = 0;
            if (type != 0)
            {
                attr = Memory.Allocate(8);
                Assert.Equal(0, Dispatch(MutexattrInitNid, attr));
                Assert.Equal(0, Dispatch(MutexattrSettypeNid, attr, type));
            }

            Assert.Equal(0, Dispatch(MutexInitNid, variable, attr));
            var handle = *(ulong*)variable;
            Assert.Equal(KernelPthreadCompatExports.NativeMutexMagic, *(ulong*)(handle + KernelPthreadCompatExports.NativeMutexMagicOffset));
            return variable;
        }

        public void Dispose()
        {
            if (TlsIndex != uint.MaxValue)
            {
                SetSlot(0);
                if (OperatingSystem.IsWindows())
                {
                    TlsFree(TlsIndex);
                }
                else
                {
                    PthreadKeyDelete(TlsIndex);
                }
            }

            foreach (var block in _blocks)
            {
                NativeMemory.Free((void*)block);
            }

            Lock.Dispose();
            Unlock.Dispose();
        }
    }

    private static ulong Owner(ulong variable) =>
        Volatile.Read(ref *(ulong*)(*(ulong*)variable + KernelPthreadCompatExports.NativeMutexOwnerOffset));

    private static int Recursion(ulong variable) =>
        Volatile.Read(ref *(int*)(*(ulong*)variable + KernelPthreadCompatExports.NativeMutexRecursionOffset));

    [Fact]
    public void TheNativeAndManagedPathsShareOneOwner()
    {
        if (!Supported)
        {
            return;
        }

        using var fixture = new Fixture();
        if (!fixture.Usable)
        {
            return;
        }

        var self = fixture.BindCurrentThread();
        var mutex = fixture.CreateMutex();
        Assert.Equal(0UL, fixture.Lock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(self, Owner(mutex));
        Assert.Equal(1, Recursion(mutex));
        Assert.Equal(Sentinel, fixture.Lock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(0, fixture.Dispatch(MutexUnlockNid, mutex));
        Assert.Equal(0UL, Owner(mutex));
        Assert.Equal(Sentinel, fixture.Unlock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(0, fixture.Dispatch(MutexLockNid, mutex));
        Assert.Equal(self, Owner(mutex));
        Assert.Equal(0UL, fixture.Unlock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(0UL, Owner(mutex));
        Assert.Equal(0, Recursion(mutex));
        Assert.Equal(Sentinel, fixture.Lock.Call(0, 0, 0, 0, 0));
        var uninitialized = fixture.Memory.Allocate(8);
        Assert.Equal(Sentinel, fixture.Lock.Call(uninitialized, 0, 0, 0, 0));
        Assert.Equal(0, fixture.Dispatch(MutexDestroyNid, mutex));
        Assert.Equal(Sentinel, fixture.Lock.Call(mutex, 0, 0, 0, 0));
    }

    [Fact]
    public void AHostThreadWithoutAGuestThreadHoldsTheMutexUnderItsOwnHandle()
    {
        if (!Supported)
        {
            return;
        }

        using var fixture = new Fixture();
        if (!fixture.Usable)
        {
            return;
        }

        var host = fixture.BindCurrentThread(hostThread: true);
        var mutex = fixture.CreateMutex();
        Assert.Equal(0UL, fixture.Lock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(host, Owner(mutex));
        Assert.Equal(0, fixture.Dispatch(MutexUnlockNid, mutex));
        Assert.Equal(0, fixture.Dispatch(MutexLockNid, mutex));
        Assert.Equal(host, Owner(mutex));
        Assert.Equal(0UL, fixture.Unlock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(0UL, Owner(mutex));
        Assert.Equal(0, fixture.Dispatch(MutexDestroyNid, mutex));
    }

    [Fact]
    public void ARecursiveHoldIsReleasedLevelByLevel()
    {
        if (!Supported)
        {
            return;
        }

        using var fixture = new Fixture();
        if (!fixture.Usable)
        {
            return;
        }

        var self = fixture.BindCurrentThread();
        var mutex = fixture.CreateMutex(RecursiveType);
        Assert.Equal(0UL, fixture.Lock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(Sentinel, fixture.Lock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(0, fixture.Dispatch(MutexLockNid, mutex));
        Assert.Equal(2, Recursion(mutex));
        Assert.Equal(Sentinel, fixture.Unlock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(0, fixture.Dispatch(MutexUnlockNid, mutex));
        Assert.Equal(1, Recursion(mutex));
        Assert.Equal(self, Owner(mutex));
        Assert.Equal(0UL, fixture.Unlock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(0UL, Owner(mutex));
    }

    [Fact]
    public void AQueuedWaiterTurnsTheNativeReleaseIntoAManagedHandoff()
    {
        if (!Supported)
        {
            return;
        }

        using var fixture = new Fixture();
        if (!fixture.Usable)
        {
            return;
        }

        var self = fixture.BindCurrentThread();
        var mutex = fixture.CreateMutex();
        Assert.Equal(0UL, fixture.Lock.Call(mutex, 0, 0, 0, 0));
        ulong waiterHandle = 0;
        var acquired = new ManualResetEventSlim();
        var release = new ManualResetEventSlim();
        var waiter = new Thread(() =>
        {
            waiterHandle = fixture.BindCurrentThread();
            Assert.Equal(0, fixture.Dispatch(MutexLockNid, mutex));
            acquired.Set();
            release.Wait();
            Assert.Equal(0UL, fixture.Unlock.Call(mutex, 0, 0, 0, 0));
        });
        waiter.Start();
        var deadline = Environment.TickCount64 + 10_000;
        while ((Owner(mutex) & KernelPthreadCompatExports.NativeMutexWaitersBit) == 0)
        {
            Assert.True(Environment.TickCount64 < deadline, "The waiter never queued.");
            Thread.Sleep(1);
        }

        Assert.Equal(self | KernelPthreadCompatExports.NativeMutexWaitersBit, Owner(mutex));
        Assert.Equal(Sentinel, fixture.Unlock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(1, Recursion(mutex));
        Assert.Equal(0, fixture.Dispatch(MutexUnlockNid, mutex));
        Assert.True(acquired.Wait(10_000));
        Assert.Equal(waiterHandle, Owner(mutex));
        release.Set();
        Assert.True(waiter.Join(10_000));
        Assert.Equal(0UL, Owner(mutex));
        Assert.Equal(0, Recursion(mutex));
    }

    [Fact]
    public void MixedNativeAndManagedLockingStaysMutuallyExclusive()
    {
        if (!Supported)
        {
            return;
        }

        using var fixture = new Fixture();
        if (!fixture.Usable)
        {
            return;
        }

        fixture.BindCurrentThread();
        var mutex = fixture.CreateMutex();
        var counter = (long*)NativeMemory.AllocZeroed(8);
        var threadCount = Math.Clamp(Environment.ProcessorCount, 2, 6);
        const int Iterations = 20000;
        var nativeLocks = 0L;
        var nativeUnlocks = 0L;
        var failures = 0;
        try
        {
            var threads = Enumerable.Range(0, threadCount).Select(index => new Thread(() =>
            {
                fixture.BindCurrentThread();
                var random = new System.Random(index * 7919);
                for (var iteration = 0; iteration < Iterations; iteration++)
                {
                    Thread.SpinWait(random.Next(50, 400));
                    var managedOnly = random.Next(4) == 0;
                    if (managedOnly || fixture.Lock.Call(mutex, 0, 0, 0, 0) == Sentinel)
                    {
                        if (fixture.Dispatch(MutexLockNid, mutex) != 0)
                        {
                            Interlocked.Increment(ref failures);
                            return;
                        }
                    }
                    else
                    {
                        Interlocked.Increment(ref nativeLocks);
                    }

                    var value = Volatile.Read(ref *counter);
                    Thread.SpinWait(random.Next(1, 20));
                    Volatile.Write(ref *counter, value + 1);
                    if (random.Next(4) == 0 || fixture.Unlock.Call(mutex, 0, 0, 0, 0) == Sentinel)
                    {
                        if (fixture.Dispatch(MutexUnlockNid, mutex) != 0)
                        {
                            Interlocked.Increment(ref failures);
                            return;
                        }
                    }
                    else
                    {
                        Interlocked.Increment(ref nativeUnlocks);
                    }
                }
            })).ToList();
            threads.ForEach(thread => thread.Start());
            foreach (var thread in threads)
            {
                Assert.True(thread.Join(120_000), "A locker hung.");
            }

            Assert.Equal(0, failures);
            Assert.Equal((long)threadCount * Iterations, *counter);
            Assert.Equal(0UL, Owner(mutex));
            Assert.Equal(0, Recursion(mutex));
            Assert.True(nativeLocks > 0, $"native locks {nativeLocks}");
            Assert.True(nativeUnlocks > 0, $"native unlocks {nativeUnlocks}");
        }
        finally
        {
            NativeMemory.Free(counter);
        }
    }

    // A mutex the stub took is held for every path: another thread's trylock sees it busy, the owner's own trylock
    // on an error-checking mutex reports EBUSY too, and after the native release the trylock takes it.
    [Fact]
    public void TrylockSeesANativeHoldAndTakesANativeRelease()
    {
        if (!Supported)
        {
            return;
        }

        using var fixture = new Fixture();
        if (!fixture.Usable)
        {
            return;
        }

        var self = fixture.BindCurrentThread();
        var mutex = fixture.CreateMutex();
        Assert.Equal(0UL, fixture.Lock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(self, Owner(mutex));
        var otherResult = int.MinValue;
        var other = new Thread(() =>
        {
            fixture.BindCurrentThread();
            otherResult = fixture.Dispatch(MutexTrylockNid, mutex);
        });
        other.Start();
        Assert.True(other.Join(10_000));
        Assert.NotEqual(0, otherResult);
        Assert.Equal(self, Owner(mutex));
        Assert.NotEqual(0, fixture.Dispatch(MutexTrylockNid, mutex));
        Assert.Equal(0UL, fixture.Unlock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(0UL, Owner(mutex));
        Assert.Equal(0, fixture.Dispatch(MutexTrylockNid, mutex));
        Assert.Equal(self, Owner(mutex));
        Assert.Equal(1, Recursion(mutex));
        Assert.Equal(0UL, fixture.Unlock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(0, fixture.Dispatch(MutexDestroyNid, mutex));
    }

    // SHARPEMU_MUTEX_HANDOFF=fifo: the managed unlock hands ownership to the parked queue head, and the native lock
    // stub of a third party cannot barge in between.
    [Fact]
    public void AFifoHandoffGoesToTheQueuedWaiterAndTheStubCannotBarge()
    {
        if (!Supported)
        {
            return;
        }

        using var fixture = new Fixture();
        if (!fixture.Usable)
        {
            return;
        }

        var self = fixture.BindCurrentThread();
        var previousPolicy = KernelPthreadCompatExports.DefaultMutexFifoHandoff;
        KernelPthreadCompatExports.DefaultMutexFifoHandoff = true;
        ulong mutex;
        try
        {
            mutex = fixture.CreateMutex();
        }
        finally
        {
            KernelPthreadCompatExports.DefaultMutexFifoHandoff = previousPolicy;
        }

        Assert.Equal(0UL, fixture.Lock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(self, Owner(mutex));
        ulong waiterHandle = 0;
        var acquired = new ManualResetEventSlim();
        var release = new ManualResetEventSlim();
        var waiter = new Thread(() =>
        {
            waiterHandle = fixture.BindCurrentThread();
            Assert.Equal(0, fixture.Dispatch(MutexLockNid, mutex));
            acquired.Set();
            release.Wait();
            Assert.Equal(0, fixture.Dispatch(MutexUnlockNid, mutex));
        });
        waiter.Start();
        var deadline = Environment.TickCount64 + 10_000;
        while ((Owner(mutex) & KernelPthreadCompatExports.NativeMutexWaitersBit) == 0)
        {
            Assert.True(Environment.TickCount64 < deadline, "The waiter never queued.");
            Thread.Sleep(1);
        }

        // The native release declines while a waiter is queued; the managed one hands the mutex over.
        Assert.Equal(Sentinel, fixture.Unlock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(0, fixture.Dispatch(MutexUnlockNid, mutex));
        Assert.Equal(waiterHandle, Owner(mutex) & ~KernelPthreadCompatExports.NativeMutexWaitersBit);
        Assert.Equal(Sentinel, fixture.Lock.Call(mutex, 0, 0, 0, 0));
        Assert.True(acquired.Wait(10_000));
        release.Set();
        Assert.True(waiter.Join(10_000));
        Assert.Equal(0UL, Owner(mutex));
        Assert.Equal(0UL, fixture.Lock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(0UL, fixture.Unlock.Call(mutex, 0, 0, 0, 0));
        Assert.Equal(0, fixture.Dispatch(MutexDestroyNid, mutex));
    }

    private const string MutexLockNid = DirectExecutionBackend.MutexLockStubNid;
    private const string MutexUnlockNid = DirectExecutionBackend.MutexUnlockStubNid;

    internal sealed class DirectMemory : ICpuMemory, IGuestMemoryAllocator, IHostAddressableMemory
    {
        private readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, ulong> _allocations = new();

        public ulong Allocate(ulong size) => TryAllocateGuestMemory(size, 16, out var address) ? address : throw new OutOfMemoryException();

        public bool TryAllocateGuestMemory(ulong size, ulong alignment, out ulong address)
        {
            address = (ulong)NativeMemory.AlignedAlloc((nuint)Math.Max(size, 16UL), (nuint)Math.Max(alignment, 16UL));
            NativeMemory.Clear((void*)address, (nuint)size);
            _allocations[address] = size;
            return true;
        }

        public bool TryFreeGuestMemory(ulong address)
        {
            if (!_allocations.TryRemove(address, out _))
            {
                return false;
            }

            NativeMemory.AlignedFree((void*)address);
            return true;
        }

        public bool TryRead(ulong virtualAddress, Span<byte> destination)
        {
            if (virtualAddress < 0x10000)
            {
                return false;
            }

            new ReadOnlySpan<byte>((void*)virtualAddress, destination.Length).CopyTo(destination);
            return true;
        }

        public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source)
        {
            if (virtualAddress < 0x10000)
            {
                return false;
            }

            source.CopyTo(new Span<byte>((void*)virtualAddress, source.Length));
            return true;
        }
    }
}
