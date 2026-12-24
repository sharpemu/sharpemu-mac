// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Net;
using System.Net.Sockets;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Network;
using Xunit;

namespace SharpEmu.Libs.Tests.Network;

// The scheduler is process-wide state.
[Collection("GuestThreadFlowProfile")]
public sealed class GuestSocketWaitTests
{
    private const ulong Base = 0x3_0000_0000;
    private const ulong Buffer = Base + 0x100;
    private const ulong Errno = Base + 0x840;

    // Unity stops the world by raising a handler on every thread and waiting for each to acknowledge. A thread
    // blocked in a receive must run it while it waits, or the collector waits forever and the game hangs.
    [Fact]
    public void ABlockedReceiveRunsTheHandlersRaisedForItsThreadWhileItWaits()
    {
        using var receiver = BindLoopbackReceiver();
        using var sender = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp);
        var scheduler = new DeliveryScheduler();
        scheduler.OnDelivery = count =>
        {
            if (count == 3)
            {
                sender.SendTo([1, 2, 3], receiver.LocalEndPoint!);
            }
        };

        var previous = GuestThreadExecution.Scheduler;
        GuestThreadExecution.Scheduler = scheduler;
        try
        {
            Assert.True(GuestSocketWait.WaitUntilReadable(CreateContext(), receiver));
        }
        finally
        {
            GuestThreadExecution.Scheduler = previous;
        }

        Assert.True(scheduler.Deliveries >= 3);
        Assert.Equal(3, receiver.Receive(new byte[16]));
    }

    // Unity's web requests receive with recv, not recvfrom.
    [Fact]
    public void RecvRunsTheHandlersRaisedForItsThreadWhileItWaits()
    {
        var context = CreateContext();
        var descriptor = OpenLoopbackDatagramSocket(context, out var endpoint);
        using var sender = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp);
        var scheduler = new DeliveryScheduler();
        scheduler.OnDelivery = count =>
        {
            if (count == 3)
            {
                sender.SendTo([1, 2, 3], endpoint);
            }
        };
        var previous = GuestThreadExecution.Scheduler;
        GuestThreadExecution.Scheduler = scheduler;
        try
        {
            var receive = StartReceive(context, descriptor);
            var returned = receive.Join(TimeSpan.FromSeconds(5));
            EndReceive(receive, sender, endpoint);
            Assert.True(returned, "recv waited without running the handlers of its thread");
            Assert.Equal(3UL, context[CpuRegister.Rax]);
            Assert.True(scheduler.Deliveries >= 3);
        }
        finally
        {
            GuestThreadExecution.Scheduler = previous;
            KernelSocketCompatExports.TryCloseSocketFd(descriptor);
        }
    }

    // .NET does not finish closing a socket while a call is blocked inside it, and the descriptor table stays locked
    // for as long: every other socket call of the game would hang with the close.
    [Fact]
    public void ASocketCanBeClosedWhileRecvWaitsOnIt()
    {
        var context = CreateContext();
        var descriptor = OpenLoopbackDatagramSocket(context, out var endpoint);
        using var sender = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp);
        var receive = StartReceive(context, descriptor);
        Assert.False(receive.Join(TimeSpan.FromMilliseconds(200)));

        var close = new Thread(() => KernelSocketCompatExports.TryCloseSocketFd(descriptor)) { IsBackground = true };
        close.Start();
        var closed = close.Join(TimeSpan.FromSeconds(5));
        EndReceive(receive, sender, endpoint);
        close.Join(TimeSpan.FromSeconds(5));

        Assert.True(closed, "close waited for the receive");
        Assert.Equal(ulong.MaxValue, context[CpuRegister.Rax]);
        Assert.True(context.TryReadUInt32(Errno, out var errno));
        Assert.Equal(9u, errno);
    }

    [Fact]
    public void ANonBlockingSocketDoesNotWait()
    {
        using var receiver = BindLoopbackReceiver();
        receiver.Blocking = false;

        Assert.True(GuestSocketWait.WaitUntilReadable(CreateContext(), receiver));
    }

    [Fact]
    public void TheWaitEndsWhenTheReceiveTimeoutRunsOut()
    {
        using var receiver = BindLoopbackReceiver();
        receiver.ReceiveTimeout = 50;

        Assert.False(GuestSocketWait.WaitUntilReadable(CreateContext(), receiver));
    }

    private static int OpenLoopbackDatagramSocket(CpuContext context, out EndPoint endpoint)
    {
        context[CpuRegister.Rdi] = 2;
        context[CpuRegister.Rsi] = 2;
        context[CpuRegister.Rdx] = 0;
        Assert.Equal(0, KernelSocketCompatExports.Socket(context));
        var descriptor = checked((int)context[CpuRegister.Rax]);
        Assert.True(KernelSocketCompatExports.TryGetHostSocket(descriptor, out var socket));
        socket!.Bind(new IPEndPoint(IPAddress.Loopback, 0));
        endpoint = socket.LocalEndPoint!;
        return descriptor;
    }

    private static Thread StartReceive(CpuContext context, int descriptor)
    {
        context[CpuRegister.Rdi] = (ulong)descriptor;
        context[CpuRegister.Rsi] = Buffer;
        context[CpuRegister.Rdx] = 16;
        context[CpuRegister.Rcx] = 0;
        var thread = new Thread(() => KernelSocketCompatExports.PosixReceive(context)) { IsBackground = true };
        thread.Start();
        return thread;
    }

    // A receive that is still blocked would keep its socket from closing, and the test from failing.
    private static void EndReceive(Thread receive, Socket sender, EndPoint endpoint)
    {
        if (!receive.Join(TimeSpan.FromMilliseconds(100)))
        {
            sender.SendTo([1], endpoint);
            receive.Join(TimeSpan.FromSeconds(5));
        }
    }

    private static Socket BindLoopbackReceiver()
    {
        var socket = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp);
        socket.Bind(new IPEndPoint(IPAddress.Loopback, 0));
        return socket;
    }

    private static CpuContext CreateContext() =>
        new(new FakeCpuMemory(Base, 0x1000), Generation.Gen5) { FsBase = Errno - 0x40 };

    private sealed class DeliveryScheduler : IGuestThreadScheduler
    {
        public int Deliveries { get; private set; }
        public Action<int>? OnDelivery { get; set; }
        public bool SupportsGuestContextTransfer => false;

        public void DeliverPendingGuestExceptionIfReady(CpuContext context)
        {
            Deliveries++;
            OnDelivery?.Invoke(Deliveries);
        }

        public bool TryCallGuestFunction(CpuContext callerContext, ulong entryPoint, ulong firstArgument, ulong secondArgument,
            ulong stackAddress, ulong stackSize, string reason, out string? error) => throw new NotSupportedException();
        public void RegisterGuestThreadContext(ulong threadHandle, CpuContext context) => throw new NotSupportedException();
        public bool TryStartThread(CpuContext creatorContext, GuestThreadStartRequest request, out string? error) => throw new NotSupportedException();
        public bool TryJoinThread(CpuContext callerContext, ulong threadHandle, out ulong returnValue, out string? error) => throw new NotSupportedException();
        public void Pump(CpuContext callerContext, string reason) => throw new NotSupportedException();
        public int WakeBlockedThreads(string wakeKey, int maxCount = int.MaxValue) => throw new NotSupportedException();
        public bool HasPendingGuestExceptionForCurrentThread() => false;
        public bool TrySetGuestThreadPriority(ulong guestThreadHandle, int guestPriority) => throw new NotSupportedException();
        public bool TrySetGuestThreadAffinity(ulong guestThreadHandle, ulong affinityMask) => throw new NotSupportedException();
        public IReadOnlyList<GuestThreadSnapshot> SnapshotThreads() => throw new NotSupportedException();
        public bool TryCallGuestFunction(CpuContext callerContext, ulong entryPoint, ulong firstArgument, ulong secondArgument,
            ulong thirdArgument, ulong stackAddress, ulong stackSize, string reason, out ulong returnValue, out string? error) =>
            throw new NotSupportedException();
        public bool TryCallGuestFunction(CpuContext callerContext, ulong entryPoint, ulong firstArgument, ulong secondArgument,
            ulong thirdArgument, ulong fourthArgument, ulong stackAddress, ulong stackSize, string reason,
            out ulong returnValue, out string? error) => throw new NotSupportedException();
        public bool TryCallGuestContinuation(CpuContext callerContext, GuestCpuContinuation continuation, string reason,
            out string? error) => throw new NotSupportedException();
        public bool TryRaiseGuestException(CpuContext callerContext, ulong threadHandle, ulong handler, int exceptionType,
            out string? error) => throw new NotSupportedException();
    }
}
