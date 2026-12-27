// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Ampr;
using SharpEmu.Libs.Kernel;
using System.Diagnostics;
using Xunit;

namespace SharpEmu.Libs.Tests.Ampr;

// A model of how an open-world title manages its heap pages with the memory manager, against what it may rely on:
// - All page changes go through a ring of batches. A batch has one AMM and one APR buffer. Its last AMM command counts a
//   counter up, its APR buffer waits for that count and then writes a status the title polls. The AMM buffer is submitted
//   first, the APR buffer right after it, in two calls.
// - Freed pages are free for the next allocation at once, while the unmap of them is only recorded: the order of the
//   commands is all that keeps the next owner's pages.
// - Once the status of the batch that commits a block is written, the block is the owner's until the owner frees it.
// Every owner writes a pattern of its own to its pages and looks at it until it frees them.
public sealed partial class AmprAmmTests
{
    // SHARPEMU_TEST_STRESS_SECONDS=<n> runs each seed longer.
    [AmmTheory]
    [InlineData(1, false, true)]
    [InlineData(2, false, false)]
    [InlineData(3, true, true)]
    [InlineData(4, true, true)]
    [InlineData(5, true, false)]
    public void ABlockStaysMappedFromItsCommitToItsRelease(int seed, bool gpuSideElsewhere, bool resetsWithACall)
    {
        if (gpuSideElsewhere && Environment.SystemPageSize != 4096)
        {
            throw new AmmAreaUnavailableException("The GPU memory manager needs native 4 KiB page protection.");
        }

        using var amm = new AmmHarness();
        amm.RequireArea();
        using var reads = new ReadBuffers(amm, asyncReads: true);
        using var gpu = gpuSideElsewhere ? new GuestGpuMemory(amm.Kernel.Memory) : null;
        var previous = GuestGpuMemoryHook.Current;
        if (gpu is not null)
        {
            GuestGpuMemoryHook.Attach(gpu);
            gpu.AttachGpuQueue(new SerialRelay(seed), null);
            gpu.AttachSpanObserver(new SilentSpanObserver());
        }

        try
        {
            var heap = new PagedHeap(amm, reads, seed, resetsWithACall);
            var seconds = double.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_TEST_STRESS_SECONDS"), out var asked) ? asked : 1.5;
            heap.Run(owners: 4, TimeSpan.FromSeconds(seconds));
            Assert.True(heap.Failure is null, $"seed {seed} after {heap.Blocks} blocks, {heap.Batches} batches: {heap.Failure}{Environment.NewLine}{amm.Errors}");
            Assert.DoesNotContain("command failed", amm.Errors);
            Assert.True(heap.Blocks > 20 && heap.Batches > 20, $"{heap.Blocks} blocks, {heap.Batches} batches");
        }
        finally
        {
            if (gpu is not null)
            {
                gpu.AttachSpanObserver(null);
                gpu.AttachGpuQueue(null, null);
                GuestGpuMemoryHook.Attach(previous);
            }
        }
    }

    // The GPU worker: one piece of work at a time, some of it slow.
    private sealed class SerialRelay(int seed) : IGpuQueueRelay
    {
        private readonly object _worker = new();
        private readonly System.Random _random = new(seed);
        private int _owner;

        public bool IsGpuQueueThread => Volatile.Read(ref _owner) == Environment.CurrentManagedThreadId;
        public void Post(Action work) => RunOnGpuQueue(work);
        public bool TryRunOnGpuQueue(Action work)
        {
            RunOnGpuQueue(work);
            return true;
        }

        public void RunOnGpuQueue(Action work)
        {
            if (IsGpuQueueThread)
            {
                work();
                return;
            }

            lock (_worker)
            {
                Volatile.Write(ref _owner, Environment.CurrentManagedThreadId);
                try
                {
                    if (_random.Next(8) == 0) Thread.Sleep(_random.Next(4));
                    work();
                }
                finally
                {
                    Volatile.Write(ref _owner, 0);
                }
            }
        }
    }

    private sealed class PagedHeap
    {
        private const ulong HeapPage = 0x1_0000;
        private const int HeapPages = 0x100;
        // Fewer pages than addresses, so new blocks take the pages of released ones.
        private const int BackedPages = 0xA0;
        private const int Slots = 4;
        private const int MostCommands = 24;
        private const uint FileBytes = 0x3_0000;
        private const ulong Heap = AreaStart + 0x2000_0000;

        private readonly AmmHarness _amm;
        private readonly ReadBuffers _reads;
        private readonly int _seed;
        private readonly byte[] _contents = new byte[FileBytes];
        private readonly uint _file;
        // The title's heap lock: the free pages, the ring and what is recorded in it.
        private readonly object _gate = new();
        private readonly bool[] _taken = new bool[HeapPages];
        private readonly Slot[] _ring;
        private readonly ulong _memory;
        private int _committed;
        private int _current;
        private long _completed;
        private long _sequence;
        private int _blocks;
        private int _threads;
        private volatile string? _failure;

        public PagedHeap(AmmHarness amm, ReadBuffers reads, int seed, bool resetsWithACall)
        {
            (_amm, _reads, _seed) = (amm, reads, seed);
            new System.Random(seed).NextBytes(_contents);
            _file = reads.File("streamed.bin", _contents);
            _memory = amm.Allocate(0x4_0000);
            _ring = [.. Enumerable.Range(0, Slots).Select(i => new Slot(_memory + 0x4000UL * (ulong)i, (byte)(100 + 2 * i), resetsWithACall))];
            amm.Give(BackedPages * HeapPage, auto: true);
            amm.Record(c => c.MapAsPrt(Heap, HeapPages * HeapPage));
            amm.Submit();
            var context = NewContext(0);
            foreach (var slot in _ring) slot.Create(context);
        }

        public string? Failure => _failure;
        public int Blocks => _blocks;
        public long Batches => _sequence;

        // One batch of the ring: its two buffers, the status its APR buffer writes, and its two counters.
        // A batch that is used again is emptied with the reset call, or by the title in the two headers.
        private sealed class Slot(ulong memory, byte counter, bool resetsWithACall)
        {
            private uint _mapped = (uint)AmprExports.ReadCounter(counter, 1);
            private uint _read = (uint)AmprExports.ReadCounter((byte)(counter + 1), 1);
            public long Sequence;
            public bool InFlight;
            public int Commands;
            public ulong Status => memory + 0xF00;
            public ulong Amm => memory + 0x100;
            public ulong Apr => memory + 0x200;
            private ulong AmmRecords => memory + 0x1000;
            private ulong AprRecords => memory + 0x2000;

            public void Create(CpuContext context)
            {
                Call(context, AmprExports.AmmCommandBufferConstructor, Amm);
                Call(context, AmprExports.CommandBufferSetBuffer, Amm, AmmRecords, 0x1000);
                Call(context, AmprExports.CommandBufferConstructor, Apr);
                Call(context, AmprExports.CommandBufferSetBuffer, Apr, AprRecords, 0x1000);
            }

            // What follows in the APR buffer waits for what the AMM buffer has so far.
            public void ReadsWaitForMappings(CpuContext context)
            {
                Call(context, AmprExports.CommandBufferWriteCounter0400, Amm, counter, 1, ++_mapped, 0, 0);
                WaitAbove(context, Apr, counter, _mapped - 1);
            }

            // What follows in the AMM buffer waits for what the APR buffer has so far.
            public void MappingsWaitForReads(CpuContext context)
            {
                Call(context, AmprExports.CommandBufferWriteCounter0400, Apr, counter + 1UL, 1, ++_read, 0, 0);
                WaitAbove(context, Amm, counter + 1UL, _read - 1);
            }

            public void Submit(CpuContext context)
            {
                ReadsWaitForMappings(context);
                Call(context, AmprExports.CommandBufferWriteAddress0400, Apr, Status, 2, 0);
                Assert.True(context.TryReadUInt32(Amm + 4, out var bytes));
                Call(context, AmprExports.AmmSubmitCommandBuffer, AmmRecords, bytes, 0);
                Call(context, KernelAprCompatExports.KernelAprSubmitCommandBuffer, Apr, 1);
                InFlight = true;
            }

            public bool IsDone(CpuContext context) => context.TryReadUInt64(Status, out var status) && status == 2;

            public void Reset(CpuContext context)
            {
                foreach (var header in (ulong[])[Amm, Apr])
                {
                    if (resetsWithACall) Call(context, AmprExports.CommandBufferReset, header);
                    else Assert.True(context.TryWriteUInt64(header + 4, 0));
                }

                Assert.True(context.TryWriteUInt64(Status, 0));
                (InFlight, Commands) = (false, 0);
            }

            private static void WaitAbove(CpuContext context, ulong buffer, ulong index, uint reference)
            {
                Assert.True(context.TryWriteUInt64(context[CpuRegister.Rsp] + 8, 0) && context.TryWriteUInt64(context[CpuRegister.Rsp] + 16, 0));
                Call(context, AmprExports.CommandBufferWaitOnCounter0400, buffer, index, 1, reference, 1, 0);
            }
        }

        private static readonly CpuRegister[] Registers =
            [CpuRegister.Rdi, CpuRegister.Rsi, CpuRegister.Rdx, CpuRegister.Rcx, CpuRegister.R8, CpuRegister.R9];

        private static void Call(CpuContext context, Func<CpuContext, int> export, params ulong[] arguments)
        {
            for (var i = 0; i < arguments.Length; i++) context[Registers[i]] = arguments[i];
            var result = export(context);
            if (result != 0) throw new InvalidOperationException($"{export.Method.Name} returned 0x{result:X8}");
        }

        private CpuContext NewContext(int thread)
        {
            var context = new CpuContext(_amm.Context.Memory, Generation.Gen5);
            context[CpuRegister.Rsp] = _memory + 0x3_0000 + 0x100UL * (ulong)thread;
            return context;
        }

        public void Run(int owners, TimeSpan time)
        {
            var clock = Stopwatch.StartNew();
            var threads = Enumerable.Range(1, owners).Select(n => new Thread(() =>
            {
                try
                {
                    var context = NewContext(Interlocked.Increment(ref _threads));
                    var random = new System.Random(_seed * 1000 + n);
                    while (_failure is null && clock.Elapsed < time) Own(context, random, n);
                }
                catch (Exception error)
                {
                    Fail(error.ToString());
                }
            }) { IsBackground = true }).ToArray();
            foreach (var thread in threads) thread.Start();
            foreach (var thread in threads)
            {
                if (!thread.Join(time + TimeSpan.FromSeconds(30)))
                {
                    Fail($"a thread waits for ever; completed={_completed} of {_sequence}");
                    _amm.Abandon();
                    return;
                }
            }

            // The harness's memory goes away after this: nothing may be left on a queue.
            WaitFor(NewContext(0), Flush(NewContext(0)));
        }

        // One block from its allocation to its release.
        private void Own(CpuContext context, System.Random random, int owner)
        {
            var pages = random.Next(6) switch { 0 => random.Next(10, 30), 1 or 2 => 1, _ => random.Next(1, 6) };
            int first;
            long committed;
            var streamed = random.Next(3) == 0;
            var bytes = Math.Min((uint)(pages * (int)HeapPage), FileBytes);
            lock (_gate)
            {
                first = Take(random, pages);
                if (first < 0) return;
                var block = Heap + (ulong)first * HeapPage;
                var slot = Record(context, AmprExports.AmmCommandBufferAllocatePaForPrt, block, (ulong)pages * HeapPage, 0xC, CpuGpuReadWrite);
                if (streamed)
                {
                    slot.ReadsWaitForMappings(context);
                    Assert.True(context.TryWriteUInt64(context[CpuRegister.Rsp] + 8, 0));
                    Call(context, AmprExports.AprCommandBufferReadFile, slot.Apr, 0, 0, _file, block, bytes);
                    if (random.Next(4) == 0)
                    {
                        // Given up before the read ran: the pages go once it has.
                        slot.MappingsWaitForReads(context);
                        Release(context, first, pages);
                        return;
                    }
                }

                committed = _sequence + 1;
                if (random.Next(3) != 0) Flush(context);
            }

            Interlocked.Increment(ref _blocks);
            var address = Heap + (ulong)first * HeapPage;
            if (random.Next(4) == 0) Thread.Sleep(random.Next(3));
            WaitFor(context, committed);
            var length = (ulong)pages * HeapPage;
            if (streamed && !IsFile(context, address, bytes)) return;
            var mark = ((ulong)owner << 56) | ((ulong)random.Next() << 8);
            for (var at = 0UL; at < length; at += Page)
            {
                if (!Check(context, address + at, mark + at / Page, write: true)) return;
            }

            for (var looks = random.Next(1, 12); looks > 0; looks--)
            {
                if (random.Next(3) == 0) Thread.Sleep(random.Next(2));
                else Thread.Yield();
                if (random.Next(5) == 0 && pages > 1)
                {
                    // The end of the block goes back, the rest stays.
                    lock (_gate) Release(context, first + --pages, 1);
                    length -= HeapPage;
                }

                for (var at = 0UL; at < length; at += Page)
                {
                    if (!Check(context, address + at, mark + at / Page, write: false)) return;
                }
            }

            lock (_gate)
            {
                Release(context, first, pages);
                if (random.Next(3) == 0) Flush(context);
            }
        }

        private bool Check(CpuContext context, ulong address, ulong mark, bool write)
        {
            var mapped = HostViewRegions.TryQuery(address, out var host) && host.State == HostMemory.MEM_COMMIT;
            if (write ? mapped && context.TryWriteUInt64(address, mark) && context.TryWriteUInt64(address + Page - 8, mark)
                : mapped && context.TryReadUInt64(address, out var low) && context.TryReadUInt64(address + Page - 8, out var high) &&
                    low == mark && high == mark)
                return true;
            var found = context.TryReadUInt64(address, out var value) ? $"0x{value:X}" : "nothing";
            Fail($"{(write ? "write" : "read")} at 0x{address:X}: mapped={mapped}, found {found}, not 0x{mark:X}{Environment.NewLine}" +
                string.Join(Environment.NewLine, AmprExports.DescribeAmmFault(address)));
            return false;
        }

        private bool IsFile(CpuContext context, ulong address, uint bytes)
        {
            var read = new byte[bytes];
            if (context.Memory.TryRead(address, read) && read.AsSpan().SequenceEqual(_contents.AsSpan(0, (int)bytes))) return true;
            Fail($"the file is not at 0x{address:X}+0x{bytes:X}{Environment.NewLine}" + string.Join(Environment.NewLine, AmprExports.DescribeAmmFault(address)));
            return false;
        }

        private void Fail(string what) => Interlocked.CompareExchange(ref _failure!, what, null);

        // Under the heap lock, all of it from here on.
        private int Take(System.Random random, int pages)
        {
            if (_committed + pages > BackedPages) return -1;
            var start = random.Next(HeapPages);
            for (var i = 0; i < HeapPages; i++)
            {
                var first = (start + i) % HeapPages;
                if (first + pages > HeapPages || Array.IndexOf(_taken, true, first, pages) >= 0) continue;
                Array.Fill(_taken, true, first, pages);
                _committed += pages;
                return first;
            }

            return -1;
        }

        private void Release(CpuContext context, int first, int pages)
        {
            Record(context, AmprExports.AmmCommandBufferUnmapToPrt, Heap + (ulong)first * HeapPage, (ulong)pages * HeapPage);
            Array.Fill(_taken, false, first, pages);
            _committed -= pages;
        }

        private Slot Record(CpuContext context, Func<CpuContext, int> export, params ulong[] arguments)
        {
            if (_ring[_current].Commands >= MostCommands) Flush(context);
            var slot = _ring[_current];
            // The next batch may still run: the title waits for it before it records.
            while (slot.InFlight) Collect(context, slot);
            Call(context, export, [slot.Amm, .. arguments]);
            slot.Commands++;
            return slot;
        }

        // Submits what is recorded and returns the sequence of the last batch.
        private long Flush(CpuContext context)
        {
            lock (_gate)
            {
                var slot = _ring[_current];
                if (slot.InFlight || slot.Commands == 0) return _sequence;
                slot.Sequence = ++_sequence;
                slot.Submit(context);
                _current = (_current + 1) % Slots;
                return _sequence;
            }
        }

        private void Collect(CpuContext context, Slot slot)
        {
            if (!slot.IsDone(context))
            {
                Thread.Yield();
                return;
            }

            _completed = Math.Max(_completed, slot.Sequence);
            slot.Reset(context);
        }

        private void WaitFor(CpuContext context, long sequence)
        {
            for (var clock = Stopwatch.StartNew(); ; Thread.Yield())
            {
                lock (_gate)
                {
                    if (_sequence < sequence) Flush(context);
                    for (var i = 0; i < Slots; i++)
                    {
                        // Oldest first: the batches end in order.
                        var slot = _ring[(_current + i) % Slots];
                        if (slot.InFlight && slot.IsDone(context)) Collect(context, slot);
                    }

                    if (_completed >= sequence) return;
                }

                if (clock.Elapsed > TimeSpan.FromSeconds(20)) throw new TimeoutException($"batch {sequence} did not end; completed={_completed} of {_sequence}");
            }
        }
    }
}
