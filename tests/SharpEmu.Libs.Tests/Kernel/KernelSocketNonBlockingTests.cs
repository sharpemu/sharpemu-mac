// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Net;
using System.Net.Sockets;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Network;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

/// <summary>
/// O_NONBLOCK on sockets. Unreal Engine sets it with fcntl(F_GETFL)/fcntl(F_SETFL) and then polls with recv: a socket
/// that stays blocking holds the calling thread until data arrives, which may be never.
/// </summary>
[Collection(GuestDescriptorTableCollection.Name)]
public sealed class KernelSocketNonBlockingTests
{
    private const ulong Base = 0x1_0000_0000;
    private const ulong Address = Base + 0x100;
    private const ulong Buffer = Base + 0x200;
    private const ulong Errno = Base + 0x840;
    private const int GetStatusFlags = 3;
    private const int SetStatusFlags = 4;
    private const int NonBlocking = 4;
    private const int ReadWrite = 2;
    private const int WouldBlock = 35;
    private const int Datagram = 2;
    private const int Stream = 1;

    private readonly CpuContext _ctx = new(new FakeCpuMemory(Base, 0x1000), Generation.Gen5) { FsBase = Errno - 0x40 };

    [Fact]
    public void FcntlMakesADatagramSocketNonBlocking()
    {
        var fd = OpenSocket(Datagram);
        try
        {
            BindToLoopback(fd);
            Assert.Equal(ReadWrite, Fcntl(fd, GetStatusFlags, 0));
            Assert.Equal(0, Fcntl(fd, SetStatusFlags, ReadWrite | NonBlocking));
            Assert.Equal(ReadWrite | NonBlocking, Fcntl(fd, GetStatusFlags, 0));

            using var sender = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp);
            var endpoint = HostSocket(fd).LocalEndPoint!;
            AssertWouldBlock(fd, KernelSocketCompatExports.PosixReceive, () => sender.SendTo([1], endpoint));
            AssertWouldBlock(fd, NetExports.PosixReceiveFrom, () => sender.SendTo([1], endpoint));

            Assert.Equal(0, Fcntl(fd, SetStatusFlags, ReadWrite));
            Assert.Equal(ReadWrite, Fcntl(fd, GetStatusFlags, 0));
            Assert.True(HostSocket(fd).Blocking);
        }
        finally
        {
            KernelSocketCompatExports.TryCloseSocketFd(fd);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NonBlockingModeSetBeforeConnectHoldsAfterIt(bool useIoctl)
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        var fd = OpenSocket(Stream);
        try
        {
            if (useIoctl)
            {
                Assert.True(_ctx.TryWriteUInt32(Buffer, 1));
                _ctx[CpuRegister.Rdi] = (ulong)fd;
                _ctx[CpuRegister.Rsi] = 0x8004667E; // FIONBIO
                _ctx[CpuRegister.Rdx] = Buffer;
                Assert.Equal(0, KernelMemoryCompatExports.PosixIoctl(_ctx));
            }
            else
            {
                Assert.Equal(0, Fcntl(fd, SetStatusFlags, ReadWrite | NonBlocking));
            }

            Assert.Equal(ReadWrite | NonBlocking, Fcntl(fd, GetStatusFlags, 0));

            WriteLoopbackAddress(((IPEndPoint)listener.LocalEndpoint).Port);
            _ctx[CpuRegister.Rdi] = (ulong)fd;
            _ctx[CpuRegister.Rsi] = Address;
            _ctx[CpuRegister.Rdx] = 16;
            Assert.Equal(0, KernelSocketCompatExports.Connect(_ctx));
            Assert.Equal(0UL, _ctx[CpuRegister.Rax]);
            using var peer = listener.AcceptTcpClient();

            AssertWouldBlock(fd, KernelSocketCompatExports.PosixReceive, () => peer.Client.Send([1]));
            AssertWouldBlock(fd, KernelMemoryCompatExports.PosixRead, () => peer.Client.Send([1]));
        }
        finally
        {
            KernelSocketCompatExports.TryCloseSocketFd(fd);
        }
    }

    [Fact]
    public void FcntlReachesASocketOfTheNetLibrary()
    {
        _ctx[CpuRegister.Rdi] = 0;
        _ctx[CpuRegister.Rsi] = 2;
        _ctx[CpuRegister.Rdx] = Datagram;
        _ctx[CpuRegister.Rcx] = 0;
        Assert.Equal(0, NetExports.NetSocket(_ctx));
        var id = checked((int)_ctx[CpuRegister.Rax]);
        try
        {
            Assert.True(NetExports.TryGetHostSocket(id, out var socket));
            Assert.Equal(0, Fcntl(id, SetStatusFlags, ReadWrite | NonBlocking));
            Assert.False(socket!.Blocking);
            Assert.Equal(ReadWrite | NonBlocking, Fcntl(id, GetStatusFlags, 0));
        }
        finally
        {
            _ctx[CpuRegister.Rdi] = (ulong)id;
            NetExports.NetSocketClose(_ctx);
        }
    }

    // Runs the receive on its own thread: a socket left in blocking mode would hold the test for ever, and so would
    // closing it, because .NET waits for a call that is still inside the socket. Data ends such a receive.
    private void AssertWouldBlock(int fd, Func<CpuContext, int> receive, Action sendData)
    {
        Assert.True(_ctx.TryWriteUInt32(Errno, 0));
        _ctx[CpuRegister.Rdi] = (ulong)fd;
        _ctx[CpuRegister.Rsi] = Buffer;
        _ctx[CpuRegister.Rdx] = 16;
        _ctx[CpuRegister.Rcx] = 0;
        _ctx[CpuRegister.R8] = 0;
        _ctx[CpuRegister.R9] = 0;
        var thread = new Thread(() => receive(_ctx)) { IsBackground = true };
        thread.Start();
        var returned = thread.Join(TimeSpan.FromSeconds(5));
        if (!returned)
        {
            sendData();
            thread.Join(TimeSpan.FromSeconds(5));
        }

        Assert.True(returned, "a receive on a non-blocking socket waited for data");
        Assert.Equal(ulong.MaxValue, _ctx[CpuRegister.Rax]);
        Assert.True(_ctx.TryReadUInt32(Errno, out var errno));
        Assert.Equal((uint)WouldBlock, errno);
    }

    private int Fcntl(int fd, int command, int argument)
    {
        _ctx[CpuRegister.Rdi] = (ulong)fd;
        _ctx[CpuRegister.Rsi] = (ulong)command;
        _ctx[CpuRegister.Rdx] = (ulong)argument;
        Assert.Equal(0, KernelMemoryCompatExports.PosixFcntl(_ctx));
        return unchecked((int)_ctx[CpuRegister.Rax]);
    }

    private int OpenSocket(int type)
    {
        _ctx[CpuRegister.Rdi] = 2;
        _ctx[CpuRegister.Rsi] = (ulong)type;
        _ctx[CpuRegister.Rdx] = 0;
        Assert.Equal(0, KernelSocketCompatExports.Socket(_ctx));
        return checked((int)_ctx[CpuRegister.Rax]);
    }

    private void BindToLoopback(int fd)
    {
        WriteLoopbackAddress(0);
        _ctx[CpuRegister.Rdi] = (ulong)fd;
        _ctx[CpuRegister.Rsi] = Address;
        _ctx[CpuRegister.Rdx] = 16;
        Assert.Equal(0, KernelSocketCompatExports.Bind(_ctx));
        Assert.Equal(0UL, _ctx[CpuRegister.Rax]);
    }

    private void WriteLoopbackAddress(int port)
    {
        Span<byte> address = stackalloc byte[16];
        address.Clear();
        address[0] = 16;
        address[1] = 2;
        BinaryPrimitives.WriteUInt16BigEndian(address[2..], checked((ushort)port));
        IPAddress.Loopback.GetAddressBytes().CopyTo(address[4..]);
        Assert.True(_ctx.Memory.TryWrite(Address, address));
    }

    private static Socket HostSocket(int fd)
    {
        Assert.True(KernelSocketCompatExports.TryGetHostSocket(fd, out var socket));
        return socket!;
    }
}
