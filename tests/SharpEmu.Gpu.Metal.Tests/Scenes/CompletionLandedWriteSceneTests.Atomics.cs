// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// ATOMIC_MEM and MEM_SEMAPHORE packets on a word earlier packets of the stream still owe a store: the packet reads,
/// changes and stores the word on the CPU, so what is owed lands first (ICommandStreamHost.SettleGuestBytes) and outside
/// the word's gate, which an end-of-pipe atomic add takes on the completion thread.
/// </summary>
public sealed partial class CompletionLandedWriteSceneTests
{
    public enum WordPacket
    {
        // ATOMIC_MEM add 1, no return.
        AtomicAdd,
        // MEM_SEMAPHORE signal: the 64-bit count goes up by one.
        SemaphoreSignal,
        // MEM_SEMAPHORE wait: takes one token.
        SemaphoreWait,
    }

    private static uint[] WordPacketOf(WordPacket kind, ulong word)
    {
        var pm4 = new ScenePm4();
        if (kind == WordPacket.AtomicAdd)
        {
            pm4.Packet(0x1E, 0x4Fu | (2u << 8), (uint)word, (uint)(word >> 32), 1, 0, 0, 0, 0);
        }
        else
        {
            pm4.Packet(0x39, (uint)word, (uint)(word >> 32), (kind == WordPacket.SemaphoreSignal ? 6u : 7u) << 29);
        }

        return pm4.ToArray();
    }

    // Work in the open command buffer (needs gpuLabels), so a store that lands at completion is owed rather than landed at
    // its packet. RecordPending commits, and the GPU may be done with a committed buffer before the store comes.
    private static void LeaveWorkUncommitted(SceneRig rig)
    {
        rig.Host.RecordCommandProcessorWrite(rig.Memory.Allocate(256, 0x100), new byte[8], "WRITE_DATA");
        Assert.Equal(rig.Host.SubmissionSerial, rig.Host.LastWorkSerial);
    }

    // Ends a worker wait that goes on for this long, so a deadlock fails the test instead of hanging the run.
    private sealed class StuckWait : IDisposable
    {
        private readonly SceneRig _rig;
        private readonly ManualResetEventSlim _done = new();
        private readonly Thread _thread;
        private bool _stuck;

        public StuckWait(SceneRig rig, int milliseconds = 8000)
        {
            _rig = rig;
            _thread = new Thread(() =>
            {
                if (!_done.Wait(milliseconds))
                {
                    Volatile.Write(ref _stuck, true);
                    rig.Host.Completions.CancelWaits();
                }
            }) { IsBackground = true };
            _thread.Start();
        }

        public bool Ended()
        {
            _done.Set();
            _thread.Join();
            return Volatile.Read(ref _stuck);
        }

        public void Dispose()
        {
            if (Ended()) _rig.Host.Completions.ResumeWaits();
        }
    }

    /// <summary>
    /// RELEASE_MEM data select 7 owes the word an atomic add, then the stream runs an atomic or semaphore packet on it. The
    /// packet used to wait for the add while it held the one gate the add needs to land, and both threads stopped for good.
    /// </summary>
    [Theory]
    [InlineData(WordPacket.AtomicAdd, true, 16u)]
    [InlineData(WordPacket.AtomicAdd, false, 16u)]
    [InlineData(WordPacket.SemaphoreSignal, true, 16u)]
    [InlineData(WordPacket.SemaphoreSignal, false, 16u)]
    [InlineData(WordPacket.SemaphoreWait, true, 14u)]
    [InlineData(WordPacket.SemaphoreWait, false, 14u)]
    public void APacketOnAWordAnAtomicAddIsOwedToLandsTheAddFirst(WordPacket kind, bool hold, uint expected)
    {
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        var word = rig.Memory.Upload<uint>([10u, 0u, 0u, 0u]);
        LeaveWorkUncommitted(rig);
        using (var landing = hold ? new LandingHold(rig.Host) : null)
        using (var watchdog = new StuckWait(rig))
        {
            rig.Host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.AtomicAdd32, 1, word, Addend));
            if (hold)
            {
                // Unheld, the add may have landed by now; that row runs the race as it comes.
                Assert.Equal(1, Volatile.Read(ref rig.Host.ImageCache.PendingCompletionStores));
            }

            try
            {
                rig.Enqueue(WordPacketOf(kind, word));
                rig.RecordPending();
            }
            catch (Exception exception) when (watchdog.Ended())
            {
                Output.WriteLine("after the cancel: " + exception.Message);
            }

            Assert.False(watchdog.Ended(), "the packet and the completion thread waited for each other");
            Assert.Equal(0, landing?.TimedOut ?? 0);
        }

        rig.Drain();
        Assert.Equal(expected, MemoryMarshal.Cast<byte, uint>(rig.Memory.ReadRaw(word, 4))[0]);
        Assert.Empty(rig.Fatals);
    }

    /// <summary>
    /// The same, with the add owed to another word: the packet waits for a writeback over its own bytes while the add
    /// before that writeback's completion lands, so the two words' gates are apart (GuestAtomicGate).
    /// </summary>
    [Fact]
    public void AnAddOwedToAnotherWordLandsWhileAPacketHoldsItsGate()
    {
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        var words = rig.Memory.Upload<uint>([10u, 0u, 0u, 0u]);
        LeaveWorkUncommitted(rig);
        using (SharpEmu.Libs.Gpu.GpuCommands.Packets.GuestAtomicGate.Enter(words + 8))
        using (var watchdog = new StuckWait(rig))
        {
            rig.Host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.AtomicAdd32, 1, words, Addend));
            rig.Host.FlushCommandBuffer();
            WaitForLandings(rig);
            Assert.False(watchdog.Ended());
        }

        Assert.Equal(10u + Addend, MemoryMarshal.Cast<byte, uint>(rig.Memory.ReadRaw(words, 4))[0]);
    }

    /// <summary>
    /// A WRITE_DATA the GPU copies sets the word, then a packet changes it. The packet read the written value through the
    /// overlay and stored at once, and the copy then landed over its store.
    /// </summary>
    [Theory]
    [InlineData(WordPacket.AtomicAdd, 41u)]
    [InlineData(WordPacket.SemaphoreSignal, 41u)]
    [InlineData(WordPacket.SemaphoreWait, 39u)]
    public void APacketAfterACopiedWriteOfItsWordIsNotLostUnderTheCopy(WordPacket kind, uint expected)
    {
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        var word = rig.Memory.Upload<uint>([10u, 0u, 0u, 0u]);
        LeaveWorkUncommitted(rig);
        using (var watchdog = new StuckWait(rig))
        {
            rig.Host.RecordCommandProcessorWrite(word, BitConverter.GetBytes(40u), "WRITE_DATA");
            Assert.True(Volatile.Read(ref rig.Host.ImageCache.PendingCompletionStores) == 0, "the write was not a GPU copy");
            rig.Enqueue(WordPacketOf(kind, word));
            rig.RecordPending();
            Assert.False(watchdog.Ended(), "the packet's wait did not end");
        }

        rig.Drain();
        Assert.Equal(expected, MemoryMarshal.Cast<byte, uint>(rig.Memory.ReadRaw(word, 4))[0]);
        Assert.Empty(rig.Fatals);
    }

    // Holds the GPU at an event from the next planted write fence on; the event is signalled when a worker wait has gone on
    // for a while, or at the end.
    private sealed class HeldBehindFence : IDisposable
    {
        private readonly SceneRig _rig;
        private readonly nint _gate;
        private readonly ManualResetEventSlim _stop = new();
        private readonly Thread _release;

        public HeldBehindFence(SceneRig rig)
        {
            _rig = rig;
            var host = rig.Host;
            // The open buffer goes on past the end of a submission, as with the next one queued behind it.
            host.AssumeStreamBusy = true;
            _gate = MetalNative.Send(((IMetalImageCacheOwner)host).Device, MetalNative.Selector("newSharedEvent"));
            Assert.NotEqual(0, _gate);
            host.WriteFencePlantedHook = buffer =>
            {
                Planted++;
                MetalV2Native.SendEventValue(buffer, MetalNative.Selector("encodeWaitForEvent:value:"), _gate, 1);
            };
            _release = new Thread(() =>
            {
                _stop.Wait(400);
                MetalNative.SendVoid(_gate, MetalNative.Selector("setSignaledValue:"), (nint)1);
            }) { IsBackground = true };
        }

        public int Planted { get; private set; }

        /// <summary>Ends the guest submission, which plants the fence, and starts the clock of the release.</summary>
        public void EndSubmission()
        {
            ((ICommandStreamHost)_rig.Host).Flush();
            Assert.Equal(1, Planted);
            _release.Start();
        }

        public void Dispose()
        {
            _rig.Host.WriteFencePlantedHook = null;
            _stop.Set();
            MetalNative.SendVoid(_gate, MetalNative.Selector("setSignaledValue:"), (nint)1);
            if (_release.IsAlive) _release.Join();
            _rig.Drain();
            MetalNative.SendVoid(_gate, MetalNative.Selector("release"));
        }
    }

    /// <summary>
    /// The copied write ends one submission and the packet is in the next, with a write fence planted between them. A copy
    /// held to the commit is encoded behind the fence, so the fence reached does not say it landed: the packet read the
    /// value from before the write, and the copy then landed over its store.
    /// </summary>
    [Theory]
    [InlineData(WordPacket.AtomicAdd, 41u)]
    [InlineData(WordPacket.SemaphoreSignal, 41u)]
    [InlineData(WordPacket.SemaphoreWait, 39u)]
    public void AFencePlantedAheadOfAHeldCopyDoesNotAnswerForIt(WordPacket kind, uint expected)
    {
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        var word = rig.Memory.Upload<uint>([10u, 0u, 0u, 0u]);
        LeaveWorkUncommitted(rig);
        using (var gpu = new HeldBehindFence(rig))
        using (var watchdog = new StuckWait(rig))
        {
            rig.Host.RecordCommandProcessorWrite(word, BitConverter.GetBytes(40u), "WRITE_DATA");
            Assert.True(rig.Host.DeferredLabelCopyCount != 0, "the write was not held to the commit");
            gpu.EndSubmission();
            rig.Enqueue(WordPacketOf(kind, word));
            rig.RecordPending();
            Assert.False(watchdog.Ended(), "the packet's wait did not end");
        }

        rig.Drain();
        Assert.Equal(expected, MemoryMarshal.Cast<byte, uint>(rig.Memory.ReadRaw(word, 4))[0]);
        Assert.Empty(rig.Fatals);
    }

    /// <summary>A store the stream makes as it parses (DUMP_CONST_RAM) lands over an older copied write, not under it.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AParsedStoreIsNotLostUnderAnOlderCopy(bool fenceBetween)
    {
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        var word = rig.Memory.Upload<uint>([10u, 0u, 0u, 0u]);
        LeaveWorkUncommitted(rig);
        using (var gpu = new HeldBehindFence(rig))
        using (var watchdog = new StuckWait(rig))
        {
            rig.Host.RecordCommandProcessorWrite(word, BitConverter.GetBytes(40u), "WRITE_DATA");
            if (fenceBetween)
            {
                gpu.EndSubmission();
            }

            Assert.True(rig.Host.TryWriteGuest(word, BitConverter.GetBytes(7u)));
            Assert.False(watchdog.Ended(), "the store's wait did not end");
        }

        rig.Drain();
        Assert.Equal(7u, MemoryMarshal.Cast<byte, uint>(rig.Memory.ReadRaw(word, 4))[0]);
        Assert.Empty(rig.Fatals);
    }

    /// <summary>
    /// A store into memory with no backing alias lands through the guest mapping and takes every image on its pages with
    /// it, so a target beside it on the page that is drawn while the store is owed waits for the store too.
    /// </summary>
    [Fact]
    public void ATargetOnThePageOfAnUnbackedStoreWaitsForIt()
    {
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        var errors = new StringWriter();
        rig.Host.ErrorLines = errors;
        const uint width = 64, height = 4;
        var target = rig.Memory.Allocate(0x4000, 0x10000);
        var store = target + 0x800;
        rig.Memory.NoAlias = (store, 16);
        AnnounceWrites(rig);
        LeaveWorkUncommitted(rig);
        using (var hold = new LandingHold(rig.Host))
        {
            _ = rig.Host.TakeCompletionStoreWaits();
            RecordStore(rig, StoreKind.AtomicAdd, store);
            Assert.Equal(1, Volatile.Read(ref rig.Host.ImageCache.PendingCompletionStores));
            var draw = new ScenePm4();
            rig.DrawMesh(draw, new SceneState(width, height).ColorTarget(0, target, width, height), ColourQuad(-1, 1, 0, 0, 1));
            rig.Enqueue(draw.ToArray());
            rig.RecordPending();
            Assert.True(rig.Host.TakeCompletionStoreWaits() >= 1, "the draw did not wait for the store on its page");
            Assert.Equal(0, hold.TimedOut);
        }

        var pixels = MemoryMarshal.Cast<byte, uint>(rig.Read(target, (int)(width * height * 4))).ToArray();
        rig.Drain();
        Assert.All(pixels, pixel => Assert.Equal(Drawn, pixel));
        Assert.Equal(Addend, MemoryMarshal.Cast<byte, uint>(rig.Memory.ReadRaw(store, 4))[0]);
        AssertNoOrderFailures(rig, errors);
    }
}
