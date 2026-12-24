// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Network;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

[Collection(GuestDescriptorTableCollection.Name)]
public sealed class KernelSocketConnectionTests
{
    private const string WorkerVariable = "SHARPEMU_SOCKET_CONNECTION_TEST_WORKER";

    [Fact]
    public async Task ConnectDoesNotRequireAnAvailableThreadPoolWorker()
    {
        if (Environment.GetEnvironmentVariable(WorkerVariable) != "1")
        {
            await RunIsolatedWorker(nameof(ConnectDoesNotRequireAnAvailableThreadPoolWorker));
            return;
        }

        var completion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var thread = new Thread(() =>
        {
            ThreadPool.GetMinThreads(out var minimumWorkers, out var minimumCompletionThreads);
            ThreadPool.GetMaxThreads(out var maximumWorkers, out var maximumCompletionThreads);
            using var workerEntered = new ManualResetEventSlim();
            using var releaseWorker = new ManualResetEventSlim();
            using var workerExited = new ManualResetEventSlim();
            var queued = false;
            try
            {
                using var listener = new TcpListener(IPAddress.Loopback, 0);
                listener.Start();
                queued = ThreadPool.QueueUserWorkItem(_ =>
                {
                    workerEntered.Set();
                    releaseWorker.Wait();
                    workerExited.Set();
                });
                Assert.True(queued);
                Assert.True(workerEntered.Wait(TimeSpan.FromSeconds(10)), "The blocking worker did not start.");
                Assert.True(ThreadPool.SetMinThreads(1, minimumCompletionThreads));
                Assert.True(ThreadPool.SetMaxThreads(1, maximumCompletionThreads));
                ConnectToPort(((IPEndPoint)listener.LocalEndpoint).Port, succeeds: true);
                completion.TrySetResult();
            }
            catch (Exception exception)
            {
                completion.TrySetException(exception);
            }
            finally
            {
                releaseWorker.Set();
                ThreadPool.SetMaxThreads(maximumWorkers, maximumCompletionThreads);
                ThreadPool.SetMinThreads(minimumWorkers, minimumCompletionThreads);
                if (queued) workerExited.Wait();
            }
        }) { IsBackground = true };
        thread.Start();
        await completion.Task;
        Assert.True(thread.Join(TimeSpan.FromSeconds(10)), "The connection worker did not exit.");
    }

    [Fact]
    public void RefusedConnectionReturnsGuestFailureAndKeepsDescriptorOpen()
    {
        // Reserve an endpoint without listening so no other process can take the port.
        using var endpoint = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp);
        endpoint.Bind(new IPEndPoint(IPAddress.Loopback, 0));
        ConnectToPort(((IPEndPoint)endpoint.LocalEndPoint!).Port, succeeds: false);
    }

    // Unreal Engine takes a failed connect with errno 0, EWOULDBLOCK or EINPROGRESS for a connection under way, and Unity
    // waits for one with EINPROGRESS, so an errno left over from an earlier call turns a refusal into a connection.
    [Theory]
    [InlineData("127.0.0.1", 16, 61)] // ECONNREFUSED
    [InlineData("192.0.2.1", 16, 51)] // ENETUNREACH: only loopback is reachable
    [InlineData("127.0.0.1", 4, 22)] // EINVAL: no room for an address
    public void AFailedConnectReportsWhyItFailed(string address, int addressLength, int expected)
    {
        const ulong memoryBase = 0x10000;
        const ulong errno = memoryBase + 0x840;
        const ushort unusedPort = 1;
        var context = new CpuContext(new FakeCpuMemory(memoryBase, 0x1000), Generation.Gen5) { FsBase = errno - 0x40 };
        context[CpuRegister.Rdi] = 2;
        context[CpuRegister.Rsi] = 1;
        context[CpuRegister.Rdx] = 6;
        Assert.Equal(0, KernelSocketCompatExports.Socket(context));
        var descriptor = checked((int)context[CpuRegister.Rax]);
        try
        {
            Span<byte> name = stackalloc byte[16];
            name.Clear();
            name[0] = 16;
            name[1] = 2;
            BinaryPrimitives.WriteUInt16BigEndian(name[2..], unusedPort);
            IPAddress.Parse(address).GetAddressBytes().CopyTo(name[4..]);
            Assert.True(context.Memory.TryWrite(memoryBase, name));
            Assert.True(context.TryWriteUInt32(errno, 36)); // EINPROGRESS from an earlier call
            context[CpuRegister.Rdi] = (ulong)descriptor;
            context[CpuRegister.Rsi] = memoryBase;
            context[CpuRegister.Rdx] = (ulong)addressLength;
            KernelSocketCompatExports.Connect(context);
            Assert.Equal(ulong.MaxValue, context[CpuRegister.Rax]);
            Assert.True(context.TryReadUInt32(errno, out var error));
            Assert.Equal((uint)expected, error);
        }
        finally
        {
            KernelSocketCompatExports.TryCloseSocketFd(descriptor);
        }

        Assert.True(context.TryWriteUInt32(errno, 36));
        context[CpuRegister.Rdi] = (ulong)descriptor;
        KernelSocketCompatExports.Connect(context);
        Assert.Equal(ulong.MaxValue, context[CpuRegister.Rax]);
        Assert.True(context.TryReadUInt32(errno, out var closed));
        Assert.Equal(9u, closed); // EBADF
    }

    [Fact]
    public void PosixRecvPeeksThenConsumesTheSameBytes()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        ConnectToPort(((IPEndPoint)listener.LocalEndpoint).Port, true, (ctx, fd) =>
        {
            using var peer = listener.AcceptTcpClient();
            peer.GetStream().Write(new byte[] { 1, 2, 3, 4 });
            ctx[CpuRegister.Rdi] = (ulong)fd;
            ctx[CpuRegister.Rsi] = 0x10100;
            ctx[CpuRegister.Rdx] = 4;
            ctx[CpuRegister.Rcx] = 2;
            Assert.Equal(4, KernelSocketCompatExports.PosixReceive(ctx));
            ctx[CpuRegister.Rcx] = 0x40;
            Assert.Equal(4, KernelSocketCompatExports.PosixReceive(ctx));
            Assert.True(ctx.TryReadUInt32(0x10100, out var data));
            Assert.Equal(0x04030201u, data);
            ctx[CpuRegister.Rcx] = 0x80;
            Assert.Equal(-1, KernelSocketCompatExports.PosixReceive(ctx));
            Assert.Equal(ulong.MaxValue, ctx[CpuRegister.Rax]);
        });
    }

    // recv with MSG_DONTWAIT never waits, even on a socket that is readable for other data: here ordinary data is queued
    // and the receive asks for out-of-band data, which a readiness check does not tell apart. With nothing to read it fails
    // with EWOULDBLOCK (35).
    [Fact]
    public void PosixRecvDontWaitNeverBlocks()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        ConnectToPort(((IPEndPoint)listener.LocalEndpoint).Port, true, (ctx, fd) =>
        {
            const ulong errno = 0x10840;
            ctx.FsBase = errno - 0x40;
            using var peer = listener.AcceptTcpClient();
            peer.GetStream().Write(new byte[] { 1, 2, 3, 4 });
            ctx[CpuRegister.Rdi] = (ulong)fd;
            ctx[CpuRegister.Rsi] = 0x10100;
            ctx[CpuRegister.Rdx] = 4;
            ctx[CpuRegister.Rcx] = 2;
            Assert.Equal(4, KernelSocketCompatExports.PosixReceive(ctx));
            ctx[CpuRegister.Rcx] = 1 | 0x80;
            var result = 0;
            var receiver = new Thread(() => result = KernelSocketCompatExports.PosixReceive(ctx)) { IsBackground = true };
            receiver.Start();
            Assert.True(receiver.Join(TimeSpan.FromSeconds(10)), "recv(MSG_DONTWAIT) waited");
            Assert.Equal(-1, result);
            // The socket still delivers its data afterwards, and once it is all read the receive fails at once.
            ctx[CpuRegister.Rcx] = 0;
            Assert.Equal(4, KernelSocketCompatExports.PosixReceive(ctx));
            Assert.True(ctx.TryReadUInt32(0x10100, out var data));
            Assert.Equal(0x04030201u, data);
            Assert.True(ctx.TryWriteUInt32(errno, 0));
            ctx[CpuRegister.Rcx] = 0x80;
            var empty = new Thread(() => result = KernelSocketCompatExports.PosixReceive(ctx)) { IsBackground = true };
            empty.Start();
            Assert.True(empty.Join(TimeSpan.FromSeconds(10)), "recv(MSG_DONTWAIT) on an empty socket waited");
            Assert.Equal(-1, result);
            Assert.True(ctx.TryReadUInt32(errno, out var error));
            Assert.Equal(35u, error);
        });
    }

    [Fact]
    public void PosixWriteShutdownDeliversEofAndKeepsTheReadHalfOpen()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        ConnectToPort(((IPEndPoint)listener.LocalEndpoint).Port, true, (ctx, fd) =>
        {
            using var peer = listener.AcceptTcpClient();
            peer.ReceiveTimeout = 2000;
            ctx[CpuRegister.Rdi] = (ulong)fd;
            ctx[CpuRegister.Rsi] = 1;
            Assert.Equal(0, KernelSocketCompatExports.PosixShutdown(ctx));
            Assert.Equal(-1, peer.GetStream().ReadByte());
            peer.GetStream().WriteByte(42);
            ctx[CpuRegister.Rsi] = 0x10100;
            ctx[CpuRegister.Rdx] = 1;
            ctx[CpuRegister.Rcx] = 0;
            Assert.Equal(1, KernelSocketCompatExports.PosixReceive(ctx));
            Assert.True(ctx.TryReadUInt32(0x10100, out var data));
            Assert.Equal(42u, data);
        });
    }

    [Fact]
    public void NetSendWritesToAConnectedGuestDescriptor()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        ConnectToPort(((IPEndPoint)listener.LocalEndpoint).Port, true, (ctx, fd) =>
        {
            using var peer = listener.AcceptTcpClient();
            peer.ReceiveTimeout = 2000;
            Assert.True(ctx.TryWriteUInt32(0x10100, 0x04030201));
            ctx[CpuRegister.Rdi] = (ulong)fd;
            ctx[CpuRegister.Rsi] = 0x10100;
            ctx[CpuRegister.Rdx] = 4;
            ctx[CpuRegister.Rcx] = 0;
            Assert.Equal(4, SharpEmu.Libs.Network.NetExports.NetSend(ctx));
            var data = new byte[4];
            peer.GetStream().ReadExactly(data);
            Assert.Equal(new byte[] { 1, 2, 3, 4 }, data);
        });
    }

    [Fact]
    public async Task OverlappingDescriptorsKeepTheirSocketOwners()
    {
        // Start with fresh descriptor allocators; other tests may have passed the fd_set range.
        if (Environment.GetEnvironmentVariable(WorkerVariable) != "1")
        {
            await RunIsolatedWorker(nameof(OverlappingDescriptorsKeepTheirSocketOwners));
            return;
        }

        var ctx = new CpuContext(new FakeCpuMemory(0x10000, 0x1000), Generation.Gen5);
        ctx[CpuRegister.Rsi] = 2;
        ctx[CpuRegister.Rdx] = 1;
        ctx[CpuRegister.Rcx] = 6;
        Assert.Equal(0, NetExports.NetSocket(ctx));
        var libraryFd = checked((int)ctx[CpuRegister.Rax]);
        Assert.Equal(256, libraryFd);
        try
        {
            using var listener = new TcpListener(IPAddress.Loopback, 0);
            listener.Start();
            Assert.True(NetExports.TryGetHostSocket(libraryFd, out var librarySocket));
            await librarySocket!.ConnectAsync(listener.LocalEndpoint);
            using var libraryPeer = listener.AcceptTcpClient();
            libraryPeer.ReceiveTimeout = 2000;

            using var kernelListener = new TcpListener(IPAddress.Loopback, 0);
            kernelListener.Start();
            var kernelPort = ((IPEndPoint)kernelListener.LocalEndpoint).Port;
            while (KernelMemoryCompatExports.AllocateGuestFileDescriptor() < libraryFd - 1) { }
            ConnectToPort(kernelPort, true, (sender, kernelFd) =>
            {
                Assert.Equal(libraryFd, kernelFd);
                using var kernelPeer = kernelListener.AcceptTcpClient();
                kernelPeer.ReceiveTimeout = 2000;
                sender[CpuRegister.Rdi] = (ulong)kernelFd;
                sender[CpuRegister.Rsi] = 0x10100;
                sender[CpuRegister.Rdx] = 1;
                sender[CpuRegister.Rcx] = 0;
                Assert.True(sender.TryWriteUInt32(0x10100, 17));
                Assert.Equal(1, NetExports.NetSend(sender));
                Assert.True(sender.TryWriteUInt32(0x10100, 42));
                Assert.Equal(1, NetExports.PosixSend(sender));
                Assert.Equal(42, kernelPeer.GetStream().ReadByte());
                Assert.Equal(17, libraryPeer.GetStream().ReadByte());

                var libraryPort = ((IPEndPoint)listener.LocalEndpoint).Port;
                Assert.Equal(libraryPort, ReadSocketPeerPort(sender, libraryFd));
                Assert.Equal(libraryPort, ReadSocketPeerPort(sender, -1));
                sender[CpuRegister.Rdi] = (ulong)libraryFd;
                Assert.Equal(0, NetExports.NetSocketClose(sender));
                Assert.False(NetExports.TryGetHostSocket(libraryFd, out _));
                Assert.Equal(-1, libraryPeer.GetStream().ReadByte());

                Assert.Equal(kernelPort, ReadSocketPeerPort(sender, kernelFd));
                sender[CpuRegister.Rdi] = (ulong)kernelFd;
                sender[CpuRegister.Rsi] = 0x10100;
                sender[CpuRegister.Rdx] = 1;
                Assert.True(sender.TryWriteUInt32(0x10100, 63));
                Assert.Equal(1, NetExports.NetSend(sender));
                Assert.Equal(63, kernelPeer.GetStream().ReadByte());
            });
        }
        finally
        {
            ctx[CpuRegister.Rdi] = (ulong)libraryFd;
            if (NetExports.TryGetHostSocket(libraryFd, out _))
                NetExports.NetSocketClose(ctx);
        }

        ctx[CpuRegister.Rdi] = 2;
        ctx[CpuRegister.Rsi] = 1;
        ctx[CpuRegister.Rdx] = 6;
        Assert.Equal(0, KernelSocketCompatExports.Socket(ctx));
        var kernelOnlyFd = checked((int)ctx[CpuRegister.Rax]);
        ctx[CpuRegister.Rdi] = (ulong)kernelOnlyFd;
        Assert.Equal(0, NetExports.NetSocketClose(ctx));
        Assert.False(KernelSocketCompatExports.IsEmulatedSocketFd(kernelOnlyFd));
    }

    private static int ReadSocketPeerPort(CpuContext ctx, int fd)
    {
        const ulong output = 0x10200;
        ctx[CpuRegister.Rdi] = unchecked((ulong)fd);
        ctx[CpuRegister.Rsi] = output;
        ctx[CpuRegister.Rdx] = 2;
        Assert.Equal(1, NetExports.NetGetSockInfo(ctx));
        Span<byte> port = stackalloc byte[2];
        Assert.True(ctx.Memory.TryRead(output + 62, port));
        return BinaryPrimitives.ReadUInt16BigEndian(port);
    }

    [Fact]
    public void SocketInfoReportsNetworkOrderedPortsWithinOneRecord()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        var listenerPort = ((IPEndPoint)listener.LocalEndpoint).Port;
        ConnectToPort(listenerPort, true, (ctx, fd) =>
        {
            using var peer = listener.AcceptTcpClient();
            var localPort = ((IPEndPoint)peer.Client.RemoteEndPoint!).Port;
            const ulong output = 0x10100;
            Assert.True(ctx.TryWriteUInt32(output + 160, 0xDEADBEEF));
            ctx[CpuRegister.Rdi] = (ulong)fd;
            ctx[CpuRegister.Rsi] = output;
            ctx[CpuRegister.Rdx] = 1;
            ctx[CpuRegister.Rcx] = 0;
            Assert.Equal(1, SharpEmu.Libs.Network.NetExports.NetGetSockInfo(ctx));
            Span<byte> addresses = stackalloc byte[8];
            Assert.True(ctx.Memory.TryRead(output + 52, addresses));
            Assert.Equal(IPAddress.Loopback, new IPAddress(addresses[..4]));
            Assert.Equal(IPAddress.Loopback, new IPAddress(addresses[4..]));
            Span<byte> ports = stackalloc byte[4];
            Assert.True(ctx.Memory.TryRead(output + 60, ports));
            Assert.Equal(localPort, BinaryPrimitives.ReadUInt16BigEndian(ports));
            Assert.Equal(listenerPort, BinaryPrimitives.ReadUInt16BigEndian(ports[2..]));
            Assert.True(ctx.TryReadUInt32(output + 160, out var sentinel));
            Assert.Equal(0xDEADBEEFu, sentinel);
        });
    }

    private static void ConnectToPort(int port, bool succeeds, Action<CpuContext, int>? connected = null)
    {
        const ulong memoryBase = 0x10000;
        var memory = new FakeCpuMemory(memoryBase, 0x1000);
        var context = new CpuContext(memory, Generation.Gen5);
        context[CpuRegister.Rdi] = 2;
        context[CpuRegister.Rsi] = 1;
        context[CpuRegister.Rdx] = 6;
        Assert.Equal(0, KernelSocketCompatExports.Socket(context));
        var descriptor = checked((int)context[CpuRegister.Rax]);
        try
        {
            Span<byte> address = stackalloc byte[16];
            address.Clear();
            address[0] = 16;
            address[1] = 2;
            BinaryPrimitives.WriteUInt16BigEndian(address[2..], checked((ushort)port));
            IPAddress.Loopback.GetAddressBytes().CopyTo(address[4..]);
            Assert.True(memory.TryWrite(memoryBase, address));
            context[CpuRegister.Rdi] = (ulong)descriptor;
            context[CpuRegister.Rsi] = memoryBase;
            context[CpuRegister.Rdx] = 16;
            Assert.Equal(succeeds ? 0 : -1, KernelSocketCompatExports.Connect(context));
            Assert.Equal(succeeds ? 0UL : ulong.MaxValue, context[CpuRegister.Rax]);
            Assert.True(KernelSocketCompatExports.IsEmulatedSocketFd(descriptor));
            connected?.Invoke(context, descriptor);
        }
        finally
        {
            Assert.True(KernelSocketCompatExports.TryCloseSocketFd(descriptor));
        }
    }

    private static async Task RunIsolatedWorker(string testName)
    {
        // Fork-free (SpawnedProcess): this test host may be x64 under Rosetta. The child is
        // `dotnet exec` of this assembly running the one method (IsolatedTestWorker); on a loaded CI
        // runner the start-up alone can take seconds. A deadlock in the connect path never finishes at all.
        var result = await Cpu.SpawnedProcess.RunAsync(IsolatedTestWorker.ResolveDotnetHost(),
            IsolatedTestWorker.Arguments(typeof(KernelSocketConnectionTests), testName),
            new Dictionary<string, string?> { [WorkerVariable] = "1" }, TimeSpan.FromSeconds(300));
        Assert.True(result.Completed, $"The isolated connection test stalled.\n{result.Output}");
        Assert.True(result.ExitCode == 0, result.Output);
    }
}
