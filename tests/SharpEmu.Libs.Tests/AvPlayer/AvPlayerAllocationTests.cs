// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using SharpEmu.Libs.AvPlayer;
using SharpEmu.Libs.Tests.Kernel;
using System.Text;
using Xunit;

namespace SharpEmu.Libs.Tests.AvPlayer;

[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed class AvPlayerAllocationTests : IDisposable
{
    private const ulong Handle = 0xA0_0000_1000;
    private readonly IGuestThreadScheduler? _previousScheduler = GuestThreadExecution.Scheduler;

    [Fact]
    public async Task FallbackPollDoesNotWaitForThePlayerLock()
    {
        var gate = typeof(AvPlayerExports).GetField(
            "StateGate", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!.GetValue(null)!;
        using var locked = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var owner = new Thread(() =>
        {
            lock (gate)
            {
                locked.Set();
                release.Wait();
            }
        });
        owner.Start();
        try
        {
            Assert.True(locked.Wait(TimeSpan.FromSeconds(10)));
            var poll = Task.Run(() =>
            {
                var found = AvPlayerExports.TryGetFallbackPresentationFrame(
                    out var pixels, out var width, out var height, out var serial);
                return (found, pixels, width, height, serial);
            });
            var result = await poll.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.False(result.found);
            Assert.Empty(result.pixels);
            Assert.Equal((0u, 0u, 0L), (result.width, result.height, result.serial));
        }
        finally
        {
            release.Set();
            owner.Join();
        }
    }

    [Fact]
    public void FailedGuestAllocatorsFallBackToHleMemoryInTheSameAttempt()
    {
        using var memory = new PhysicalVirtualMemory();
        var context = new CpuContext(memory, Generation.Gen5);
        var scheduler = new FailingAllocatorScheduler();
        GuestThreadExecution.Scheduler = scheduler;
        AvPlayerExports.RegisterPlayerForTest(
            Handle,
            width: 16,
            height: 16,
            durationMilliseconds: 1,
            allocateTextureCallback: 0x1000,
            allocateCallback: 0x2000);

        Assert.True(AvPlayerExports.AllocateGuestVideoBuffersForTest(
            context,
            Handle,
            out var firstBuffer));
        Assert.NotEqual(0UL, firstBuffer);
        Assert.Equal(2, scheduler.CallCount);
    }

    [Fact]
    public void ReplacementFileCallbacksMaterializeOffsetReadsAndCleanUp()
    {
        using var memory = new PhysicalVirtualMemory();
        var context = new CpuContext(memory, Generation.Gen5);
        var payload = new byte[(1024 * 1024) + 257];
        for (var index = 0; index < payload.Length; index++)
        {
            payload[index] = unchecked((byte)(index * 37));
        }

        var scheduler = new ReplacementFileScheduler(payload);
        GuestThreadExecution.Scheduler = scheduler;
        AvPlayerExports.RegisterPlayerForTest(
            Handle,
            width: 16,
            height: 16,
            durationMilliseconds: 1,
            fileObject: 0xCAFE,
            fileOpenCallback: ReplacementFileScheduler.OpenCallback,
            fileCloseCallback: ReplacementFileScheduler.CloseCallback,
            fileReadOffsetCallback: ReplacementFileScheduler.ReadCallback,
            fileSizeCallback: ReplacementFileScheduler.SizeCallback);

        Assert.True(AvPlayerExports.MaterializeReplacementSourceForTest(
            context,
            Handle,
            "archive:/packed.resource",
            out var path));
        Assert.Equal("archive:/packed.resource", scheduler.OpenedPath);
        Assert.Equal(payload, File.ReadAllBytes(path));
        Assert.Equal(2, scheduler.ReadCount);
        Assert.Equal(1, scheduler.CloseCount);

        AvPlayerExports.RemovePlayerForTest(Handle);
        Assert.False(File.Exists(path));
    }

    [Fact]
    public void ALargerMovieGetsLargerBuffersAndTheOldOnesGoBack()
    {
        using var memory = new PhysicalVirtualMemory();
        var context = new CpuContext(memory, Generation.Gen5);
        Assert.True(memory.TryAllocateGuestMemory(0x20000, 0x100, out var blocks));
        Assert.True(memory.TryAllocateGuestMemory(0x100, 0x100, out var info));
        var scheduler = new RecordingAllocatorScheduler(blocks);
        GuestThreadExecution.Scheduler = scheduler;
        var player = CreatePlayer(context, info);

        Assert.True(WriteFrame(context, player, 16, 16, info));
        var first = scheduler.Allocated.ToArray();
        Assert.NotEmpty(first);
        Assert.True(WriteFrame(context, player, 64, 64, info));

        Assert.True(context.TryReadUInt64(info, out var data));
        var block = Assert.Single(scheduler.Allocated, entry => entry.Address == data);
        Assert.True(block.Size >= 64 * 64 * 3 / 2, $"A 64x64 frame went to a block of {block.Size} bytes.");
        Assert.Equal(first.Select(entry => entry.Address), scheduler.Freed);

        // A smaller one fits in what the player has.
        var count = scheduler.Allocated.Count;
        Assert.True(WriteFrame(context, player, 16, 16, info));
        Assert.Equal(count, scheduler.Allocated.Count);
    }

    [Fact]
    public void CloseReturnsTheVideoBuffersToTheTitle()
    {
        using var memory = new PhysicalVirtualMemory();
        var context = new CpuContext(memory, Generation.Gen5);
        Assert.True(memory.TryAllocateGuestMemory(0x20000, 0x100, out var blocks));
        Assert.True(memory.TryAllocateGuestMemory(0x100, 0x100, out var info));
        var scheduler = new RecordingAllocatorScheduler(blocks);
        GuestThreadExecution.Scheduler = scheduler;
        var player = CreatePlayer(context, info);
        Assert.True(WriteFrame(context, player, 16, 16, info));
        Assert.Empty(scheduler.Freed);

        context[CpuRegister.Rdi] = _created;
        Assert.Equal(0, AvPlayerExports.AvPlayerClose(context));
        Assert.Equal(scheduler.Allocated.Select(entry => entry.Address), scheduler.Freed);
        Assert.False(AvPlayerExports.IsVideoBufferAddress(blocks));
    }

    private const ulong AllocatorObject = 0xCAFE;
    private ulong _created;

    // sceAvPlayerInitEx with the title's texture allocator, and nothing else.
    private object CreatePlayer(CpuContext context, ulong scratch)
    {
        Assert.True(((IGuestMemoryAllocator)context.Memory).TryAllocateGuestMemory(0x230, 0x100, out var init));
        Assert.True(context.Memory.TryWrite(init, new byte[0x230]));
        Assert.True(context.TryWriteUInt64(init, 0x230));
        Assert.True(context.TryWriteUInt64(init + 8, AllocatorObject));
        Assert.True(context.TryWriteUInt64(init + 32, RecordingAllocatorScheduler.AllocateTexture));
        Assert.True(context.TryWriteUInt64(init + 40, RecordingAllocatorScheduler.DeallocateTexture));
        context[CpuRegister.Rdi] = init;
        context[CpuRegister.Rsi] = scratch;
        Assert.Equal(0, AvPlayerExports.AvPlayerInitEx(context));
        Assert.True(context.TryReadUInt64(scratch, out _created));
        var players = (System.Collections.IDictionary)typeof(AvPlayerExports).GetField(
            "Players", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!.GetValue(null)!;
        return players[_created]!;
    }

    // Delivers one decoded frame as sceAvPlayerGetVideoData does.
    private static bool WriteFrame(CpuContext context, object player, int width, int height, ulong info)
    {
        var type = player.GetType();
        type.GetProperty("Width")!.SetValue(player, width);
        type.GetProperty("Height")!.SetValue(player, height);
        type.GetProperty("RawFrame")!.SetValue(player, new byte[width * height * 3 / 2]);
        return (bool)typeof(AvPlayerExports).GetMethod(
            "WriteVideoFrame", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!
            .Invoke(null, [context, player, info, 0UL, 0L, false])!;
    }

    public void Dispose()
    {
        AvPlayerExports.RemovePlayerForTest(_created);
        AvPlayerExports.RemovePlayerForTest(Handle);
        GuestThreadExecution.Scheduler = _previousScheduler;
    }

    private class FailingAllocatorScheduler : IGuestThreadScheduler
    {
        public int CallCount { get; private set; }

        public bool SupportsGuestContextTransfer => false;

        public void RegisterGuestThreadContext(ulong threadHandle, CpuContext context)
        {
        }

        public bool TryStartThread(
            CpuContext creatorContext,
            GuestThreadStartRequest request,
            out string? error)
        {
            error = "not supported";
            return false;
        }

        public bool TryJoinThread(
            CpuContext callerContext,
            ulong threadHandle,
            out ulong returnValue,
            out string? error)
        {
            returnValue = 0;
            error = "not supported";
            return false;
        }

        public void Pump(CpuContext callerContext, string reason)
        {
        }

        public int WakeBlockedThreads(string wakeKey, int maxCount = int.MaxValue) => 0;

        public bool HasPendingGuestExceptionForCurrentThread() => false;

        public bool TrySetGuestThreadPriority(ulong guestThreadHandle, int guestPriority) => false;

        public bool TrySetGuestThreadAffinity(ulong guestThreadHandle, ulong affinityMask) => false;

        public IReadOnlyList<GuestThreadSnapshot> SnapshotThreads() => [];

        public bool TryCallGuestFunction(
            CpuContext callerContext,
            ulong entryPoint,
            ulong arg0,
            ulong arg1,
            ulong stackAddress,
            ulong stackSize,
            string reason,
            out string? error)
        {
            error = "not supported";
            return false;
        }

        public virtual bool TryCallGuestFunction(
            CpuContext callerContext,
            ulong entryPoint,
            ulong arg0,
            ulong arg1,
            ulong arg2,
            ulong stackAddress,
            ulong stackSize,
            string reason,
            out ulong returnValue,
            out string? error)
        {
            CallCount++;
            returnValue = 0;
            error = "allocator rejected the request";
            return false;
        }

        public bool TryCallGuestFunction(
            CpuContext callerContext,
            ulong entryPoint,
            ulong arg0,
            ulong arg1,
            ulong arg2,
            ulong arg3,
            ulong stackAddress,
            ulong stackSize,
            string reason,
            out ulong returnValue,
            out string? error) =>
            TryCallGuestFunction(
                callerContext,
                entryPoint,
                arg0,
                arg1,
                arg2,
                stackAddress,
                stackSize,
                reason,
                out returnValue,
                out error);

        public bool TryCallGuestContinuation(
            CpuContext callerContext,
            GuestCpuContinuation continuation,
            string reason,
            out string? error)
        {
            error = "not supported";
            return false;
        }

        public bool TryRaiseGuestException(
            CpuContext callerContext,
            ulong threadHandle,
            ulong handler,
            int exceptionType,
            out string? error)
        {
            error = "not supported";
            return false;
        }
    }

    // The title's allocator: hands out consecutive blocks and records what comes back.
    private sealed class RecordingAllocatorScheduler(ulong firstBlock) : FailingAllocatorScheduler
    {
        public const ulong AllocateTexture = 0x1000;
        public const ulong DeallocateTexture = 0x2000;
        private ulong _next = firstBlock;

        public List<(ulong Address, ulong Size)> Allocated { get; } = [];
        public List<ulong> Freed { get; } = [];

        public override bool TryCallGuestFunction(
            CpuContext callerContext,
            ulong entryPoint,
            ulong arg0,
            ulong arg1,
            ulong arg2,
            ulong stackAddress,
            ulong stackSize,
            string reason,
            out ulong returnValue,
            out string? error)
        {
            Assert.Equal(AllocatorObject, arg0);
            error = null;
            returnValue = 0;
            if (entryPoint == DeallocateTexture)
            {
                Freed.Add(arg1);
                return true;
            }

            Assert.Equal(AllocateTexture, entryPoint);
            returnValue = _next;
            Allocated.Add((_next, arg2));
            _next += arg2;
            return true;
        }
    }

    private sealed class ReplacementFileScheduler(byte[] payload) : IGuestThreadScheduler
    {
        public const ulong OpenCallback = 0x10_0000;
        public const ulong CloseCallback = 0x10_0100;
        public const ulong ReadCallback = 0x10_0200;
        public const ulong SizeCallback = 0x10_0300;

        public string? OpenedPath { get; private set; }
        public int ReadCount { get; private set; }
        public int CloseCount { get; private set; }
        public bool SupportsGuestContextTransfer => false;

        public void RegisterGuestThreadContext(ulong threadHandle, CpuContext context)
        {
        }

        public bool TryStartThread(
            CpuContext creatorContext,
            GuestThreadStartRequest request,
            out string? error)
        {
            error = "not supported";
            return false;
        }

        public bool TryJoinThread(
            CpuContext callerContext,
            ulong threadHandle,
            out ulong returnValue,
            out string? error)
        {
            returnValue = 0;
            error = "not supported";
            return false;
        }

        public void Pump(CpuContext callerContext, string reason)
        {
        }

        public int WakeBlockedThreads(string wakeKey, int maxCount = int.MaxValue) => 0;

        public bool HasPendingGuestExceptionForCurrentThread() => false;

        public bool TrySetGuestThreadPriority(ulong guestThreadHandle, int guestPriority) => false;

        public bool TrySetGuestThreadAffinity(ulong guestThreadHandle, ulong affinityMask) => false;

        public IReadOnlyList<GuestThreadSnapshot> SnapshotThreads() => [];

        public bool TryCallGuestFunction(
            CpuContext callerContext,
            ulong entryPoint,
            ulong arg0,
            ulong arg1,
            ulong stackAddress,
            ulong stackSize,
            string reason,
            out string? error)
        {
            error = "unsupported callback shape";
            return false;
        }

        public bool TryCallGuestFunction(
            CpuContext callerContext,
            ulong entryPoint,
            ulong arg0,
            ulong arg1,
            ulong arg2,
            ulong stackAddress,
            ulong stackSize,
            string reason,
            out ulong returnValue,
            out string? error) =>
            TryCallGuestFunction(
                callerContext,
                entryPoint,
                arg0,
                arg1,
                arg2,
                0,
                stackAddress,
                stackSize,
                reason,
                out returnValue,
                out error);

        public bool TryCallGuestFunction(
            CpuContext callerContext,
            ulong entryPoint,
            ulong arg0,
            ulong arg1,
            ulong arg2,
            ulong arg3,
            ulong stackAddress,
            ulong stackSize,
            string reason,
            out ulong returnValue,
            out string? error)
        {
            error = null;
            switch (entryPoint)
            {
                case OpenCallback:
                    OpenedPath = ReadGuestString(callerContext, arg1);
                    returnValue = 0;
                    return true;
                case CloseCallback:
                    CloseCount++;
                    returnValue = 0;
                    return true;
                case SizeCallback:
                    returnValue = checked((ulong)payload.Length);
                    return true;
                case ReadCallback:
                    var position = checked((int)arg2);
                    if (position < 0 || position >= payload.Length)
                    {
                        returnValue = 0;
                        return true;
                    }

                    var count = Math.Min(checked((int)arg3), payload.Length - position);
                    if (count <= 0 ||
                        !callerContext.Memory.TryWrite(arg1, payload.AsSpan(position, count)))
                    {
                        returnValue = unchecked((ulong)-1L);
                        return true;
                    }

                    ReadCount++;
                    returnValue = checked((ulong)count);
                    return true;
                default:
                    returnValue = 0;
                    error = "unknown callback";
                    return false;
            }
        }

        public bool TryCallGuestContinuation(
            CpuContext callerContext,
            GuestCpuContinuation continuation,
            string reason,
            out string? error)
        {
            error = "not supported";
            return false;
        }

        public bool TryRaiseGuestException(
            CpuContext callerContext,
            ulong threadHandle,
            ulong handler,
            int exceptionType,
            out string? error)
        {
            error = "not supported";
            return false;
        }

        private static string ReadGuestString(CpuContext context, ulong address)
        {
            var bytes = new List<byte>();
            Span<byte> value = stackalloc byte[1];
            while (context.Memory.TryRead(address++, value) && value[0] != 0)
            {
                bytes.Add(value[0]);
            }

            return Encoding.UTF8.GetString(bytes.ToArray());
        }
    }
}
