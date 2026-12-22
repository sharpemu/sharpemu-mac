// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Packets;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.GpuCommands;

/// <summary>
/// The gate of a guest word's read-modify-writes: one per 8-byte word, so a thread that waits inside one never holds up a
/// store to another word, and the packets settle what the stream owes the word before they take it.
/// </summary>
public sealed class GuestAtomicGateTests
{
    // Reads and writes yield in between, so two unserialized read-modify-writes would lose one.
    private sealed class YieldingMemory(ulong origin, int size) : ICpuMemory
    {
        private readonly byte[] _bytes = new byte[size];

        public bool TryRead(ulong virtualAddress, Span<byte> destination)
        {
            _bytes.AsSpan((int)(virtualAddress - origin), destination.Length).CopyTo(destination);
            Thread.Yield();
            return true;
        }

        public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source)
        {
            source.CopyTo(_bytes.AsSpan((int)(virtualAddress - origin)));
            return true;
        }

        public uint Word(int index) => BinaryPrimitives.ReadUInt32LittleEndian(_bytes.AsSpan(index * 4));
    }

    [Fact]
    public void AddsFromSeveralThreadsAllLand()
    {
        const ulong origin = 0x7A_0000_0000;
        const int threads = 4, adds = 2000;
        var memory = new YieldingMemory(origin, 32);
        var workers = Enumerable.Range(0, threads).Select(_ => new Thread(() =>
        {
            for (var index = 0; index < adds; index++)
            {
                // Words 0 and 1 share a gate, word 4 has its own.
                Assert.True(AtomicMemoryPacket.TryAdd32(memory, origin, 1));
                Assert.True(AtomicMemoryPacket.TryAdd32(memory, origin + 4, 2));
                Assert.True(AtomicMemoryPacket.TryAdd32(memory, origin + 16, 3));
            }
        })).ToArray();
        foreach (var worker in workers) worker.Start();
        foreach (var worker in workers) worker.Join();
        Assert.Equal((uint)(threads * adds), memory.Word(0));
        Assert.Equal((uint)(2 * threads * adds), memory.Word(1));
        Assert.Equal((uint)(3 * threads * adds), memory.Word(4));
        Assert.False(GuestAtomicGate.InUse(origin));
        Assert.False(GuestAtomicGate.InUse(origin + 16));
    }

    [Fact]
    public void AHeldWordDoesNotHoldUpAnotherOne()
    {
        const ulong origin = 0x7B_0000_0000;
        var memory = new YieldingMemory(origin, 32);
        using var held = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var holder = new Thread(() =>
        {
            using (GuestAtomicGate.Enter(origin + 4))
            {
                held.Set();
                release.Wait();
            }
        });
        holder.Start();
        held.Wait();
        var other = new Thread(() => AtomicMemoryPacket.TryAdd32(memory, origin + 8, 5));
        other.Start();
        Assert.True(other.Join(10_000), "an add to another word waited for the gate");
        Assert.Equal(5u, memory.Word(2));

        // The other half of the held 8 bytes does wait: a 64-bit packet and a 32-bit one may meet there.
        var same = new Thread(() => AtomicMemoryPacket.TryAdd32(memory, origin, 7));
        same.Start();
        Assert.False(same.Join(50));
        Assert.Equal(0u, memory.Word(0));
        release.Set();
        Assert.True(same.Join(10_000));
        Assert.Equal(7u, memory.Word(0));
        holder.Join();
        Assert.False(GuestAtomicGate.InUse(origin));
    }

    // A host whose completions take the word's gate: settling waits for one, as the Metal host does.
    private sealed class OwingHost(ICpuMemory memory, ulong word) : ManagedCommandStreamHost(memory, null!, null!), ICommandStreamHost
    {
        public int Settled { get; private set; }

        void ICommandStreamHost.SettleGuestBytes(ulong address, ulong size)
        {
            Assert.Equal(word, address);
            var completion = new Thread(() => AtomicMemoryPacket.TryAdd32(Memory, word, 100));
            completion.Start();
            Assert.True(completion.Join(10_000), "the packet settled its word while it held the gate");
            Settled++;
        }

        bool ICommandStreamHost.TryReadSettledGuest(ulong address, Span<byte> destination) => Memory.TryRead(address, destination);
    }

    [Theory]
    [InlineData("atomic", 103u)]
    [InlineData("signal", 101u)]
    [InlineData("consume", 99u)]
    public void APacketSettlesItsWordBeforeItTakesTheGate(string kind, uint expected)
    {
        const ulong word = 0x7C_0000_0000;
        var memory = new YieldingMemory(word, 16);
        var host = new OwingHost(memory, word);
        CommandMemoryOperation operation = kind switch
        {
            "atomic" => CommandMemoryOperation.Atomic(new AtomicMemoryPacket(0x2F, 0, 0, word, 3, 0, 0, 0)),
            "signal" => CommandMemoryOperation.Semaphore(new MemorySemaphorePacket(word, false, false, 6)),
            _ => CommandMemoryOperation.Semaphore(new MemorySemaphorePacket(word, false, false, 7)),
        };
        operation.Execute(host);
        Assert.Equal(1, host.Settled);
        Assert.Equal(expected, memory.Word(0));
    }
}
