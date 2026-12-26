// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.GpuRemote;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Host.MacOS;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Overlay;
using SharpEmu.Libs.Pad;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler;
using SkiaSharp;
using Xunit;

namespace SharpEmu.GpuSplit.Tests;

/// <summary>
/// Both halves of the split in one process, over one real region and one real guest memory
/// service: process A's session and proxies, process B's host service and address space, a
/// recording backend in place of Metal and a recording guest in place of the emulator.
/// </summary>
internal sealed class InProcessSplit : IDisposable
{
    public const GuestPageProtection ReadWrite = GuestPageProtection.Read | GuestPageProtection.Write;

    private readonly IDisposable _server;
    private readonly GpuRemoteChannel _hostChannel;
    private readonly GpuProcessClient _client;

    /// <summary>How many threads of the GPU side answer the guest's calls.</summary>
    public int CallThreads => _client.SyncThreadCount;

    private readonly Thread _loop;

    public InProcessSplit(Action<GuestGpuMemory>? beforeStart = null, TimeSpan? inputPoll = null, IGuestImageStore? gpuStore = null)
    {
        Guest = new SharedGuestMemory();
        _server = MacOSHost.ServeGuestMemory(Guest.Export, Guest.Table.Region, out var service);
        _hostChannel = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("sesplit"), SplitSharedState.Layout);
        var hello = new HelloMessage { ProtocolVersion = GpuRemoteProtocol.Version, ProcessId = System.Environment.ProcessId, Translated = -1 };
        Assert.True(_hostChannel.Outbound.TryWrite((uint)GpuRemoteMessage.Hello, in hello));
        _client = GpuProcessClient.Attach(_hostChannel.Name, parentProcessId: 0, TimeSpan.FromSeconds(5));
        Host = new SplitGpuHost(_client.Channel, _client.OutboundLock, new SplitGpuHostOptions
        {
            ComposeBackend = environment =>
            {
                Environment = environment;
                environment.Memory.AttachStores(null, gpuStore ?? GpuStore);
                return Backend;
            },
            ConfigureVideo = options => ConfiguredVideo = options,
            QueryHdrOutputSupport = static () => true,
            InstallGlobals = false,
            InputPollInterval = inputPoll ?? TimeSpan.Zero,
        });
        _client.Service = Host;
        _loop = new Thread(() => _client.Run()) { IsBackground = true, Name = "test GPU host ring" };
        _loop.Start();

        Assert.True(_hostChannel.Inbound.WaitForData(5_000_000_000));
        Assert.True(_hostChannel.Inbound.TryRead(out var type, out _));
        Assert.Equal((uint)GpuRemoteMessage.HelloAck, type);
        _hostChannel.Inbound.Advance();

        GuestMemory = new GuestGpuMemory(GuestSpace);
        beforeStart?.Invoke(GuestMemory);
        Session = new SplitGpuSession(_hostChannel, new object(), GuestMemory, Guest.Table, GuestSide);
        Session.Begin(service, new HostVideoOptions { Width = 1600, Height = 900, VSync = false }, "PPSA01234", installGlobals: false);
        Assert.True(Host.IsReady);
    }

    public SharedGuestMemory Guest { get; }

    public RecordingGuestSpace GuestSpace { get; } = new();

    public RecordingGuestSide GuestSide { get; } = new();

    public GuestGpuMemory GuestMemory { get; }

    public SplitGpuSession Session { get; }

    public SplitGpuHost Host { get; }

    public RecordingBackend Backend { get; } = new();

    public RecordingImageStore GpuStore { get; } = new();

    public SplitGpuEnvironment? Environment { get; private set; }

    public HostVideoOptions? ConfiguredVideo { get; private set; }

    public GuestGpuMemory GpuMemory => Host.Memory!;

    /// <summary>Process B dies: what the parent watch reports in A.</summary>
    public void KillGpuSide() => _hostChannel.MarkPeerExited();

    public void Dispose()
    {
        Session.Dispose();
        _hostChannel.Outbound.TryWrite((uint)GpuRemoteMessage.Shutdown, ReadOnlySpan<byte>.Empty);
        _hostChannel.MarkPeerExited();
        _client.Channel.MarkPeerExited();
        _ = _loop.Join(5_000);
        Host.Dispose();
        Host.GuestMemory?.Dispose();
        _client.Dispose();
        _hostChannel.Dispose();
        _server.Dispose();
        Guest.Dispose();
    }
}

[Collection(SplitCollection.Name)]
public sealed unsafe class SplitInProcessTests
{
    private const GuestPageProtection ReadWrite = InProcessSplit.ReadWrite;

    [MacOSFact]
    public void TheStartReplaysSpansAndComposesTheBackendOverTheSharedMemory()
    {
        ulong address = 0;
        using var split = new InProcessSplit(memory =>
        {
            // Registered before the GPU process exists: the start replays it.
            address = 0xF0_0000_0000;
            memory.Register(address, 0x20000, ReadWrite);
            memory.NoteProtected(address + 0x10000, 0x10000, GuestPageProtection.Read);
        });

        Assert.True(split.GpuMemory.Covers(address, 0x20000));
        Assert.Equal(ReadWrite, split.GpuMemory.Pages.Permissions.Lookup(address));
        Assert.Equal(GuestPageProtection.Read, split.GpuMemory.Pages.Permissions.Lookup(address + 0x10000));
        Assert.Equal(1600, split.Environment!.VideoOptions!.Width);
        Assert.False(split.Environment.VideoOptions.VSync);
        Assert.Equal("PPSA01234", split.Host.VideoOut!.GetApplicationTitleId());
        Assert.True(split.Host.VideoOut.IsHdrOutputRequested);

        // A registration after the start crosses as it happens.
        split.GuestMemory.Register(split.Guest.Address, SharedGuestMemory.ViewBytes, ReadWrite);
        Assert.True(split.GpuMemory.Covers(split.Guest.Address, SharedGuestMemory.ViewBytes));
        Assert.True(split.GuestMemory.NoteProtected(split.Guest.Address, 0x1000, GuestPageProtection.Read));
        Assert.Equal(GuestPageProtection.Read, split.GpuMemory.Pages.Permissions.Lookup(split.Guest.Address));
    }

    [MacOSFact]
    public void AFrameBoundaryWaitsForTheSubmissionsBeforeIt()
    {
        using var split = new InProcessSplit();
        split.Backend.SubmissionDelayMilliseconds = 30;
        for (var index = 0; index < 3; index++)
        {
            split.Session.Backend.SubmitCommandStream(null!, queue: 0, address: 0x1000 + (ulong)index, dwordCount: 16, submissionId: (ulong)index, null);
        }

        var watch = Stopwatch.StartNew();
        Assert.Equal(IdleOutcome.Completed, split.Session.Backend.SubmitDone(null!));
        Assert.True(watch.ElapsedMilliseconds >= 50, $"SubmitDone returned after {watch.ElapsedMilliseconds} ms");
        Assert.Contains("done 3", split.Backend.Calls);
        var submissions = split.Backend.Submissions.ToArray();
        Assert.Equal(new ulong[] { 0, 1, 2 }, submissions.Select(submission => submission.SubmissionId));
        Assert.All(submissions, submission => Assert.Same(split.Host.AddressSpace, submission.Memory));
        Assert.True(split.Host.GuestMemory!.Replica.ReplayedSequence >= split.Guest.Table.LogSequence);
    }

    [MacOSFact]
    public void ASplitFrameBoundaryIsOrderedOnTheRingAndWaitsOutsideIt()
    {
        using var split = new InProcessSplit();
        var backend = split.Session.Backend;
        backend.SubmitCommandStream(null!, queue: 0, address: 0x1000, dwordCount: 16, submissionId: 1, null);
        backend.SubmitCommandStream(null!, queue: 0x20, address: 0x2000, dwordCount: 16, submissionId: 2, null);
        split.Backend.BoundaryRelease.Reset();

        // The ordering half only writes the record; the GPU side queues it behind both submissions.
        Assert.Equal(IdleOutcome.Completed, backend.BeginSubmitDone(null!, out var wait));
        Assert.NotNull(wait);
        var waiter = Task.Run(wait!);

        // A submission sent while the boundary is still waited on reaches the GPU side after it.
        backend.SubmitCommandStream(null!, queue: 0x20, address: 0x3000, dwordCount: 16, submissionId: 3, null);
        Wait.Until(() => split.Backend.Submissions.Count == 3, "the submission behind the boundary");
        Assert.Contains("boundary 2", split.Backend.Calls);
        Assert.False(waiter.IsCompleted);

        split.Backend.BoundaryRelease.Set();
        Assert.True(waiter.Wait(TimeSpan.FromSeconds(10)));
        Assert.Equal(IdleOutcome.Completed, waiter.Result);
        Assert.Contains("boundary-waited", split.Backend.Calls);
    }

    [MacOSFact]
    public void ExportFlipsAreAcceptedOrRefusedBack()
    {
        using var split = new InProcessSplit();
        Assert.True(split.Session.Backend.TrySubmitGuestImage(1, 2, 0x5000, 1920, 1080, 1920, flipRequestId: 8));
        Assert.True(split.Session.Backend.TrySubmitGuestImage(1, 3, 0x6000, 1920, 1080, 1920, flipRequestId: 7));
        Wait.Until(() => split.GuestSide.FlipEvents.Contains((GpuSplitFlipEvent.Refused, 7UL)), "the refused flip");
        Assert.DoesNotContain(split.GuestSide.FlipEvents, flip => flip.RequestId == 8);
        Assert.Contains("flip 1 2 0x5000 8", split.Backend.Calls);
        // The GPU process's exit summary counts both flips and the refusal it sent back.
        Assert.Contains(" flips=2 flips_refused=1 flips_presented=0 ", split.Host.Summary);
    }

    [MacOSFact]
    public void WatchesCrossAsProtectionsAndFilterTheManagedWrites()
    {
        using var split = new InProcessSplit();
        var address = split.Guest.Address;
        split.GuestMemory.Register(address, SharedGuestMemory.ViewBytes, ReadWrite);
        // The GPU side owns the protections: the span's protection is applied once, by its request.
        Assert.Single(split.GuestSpace.Protections, protection => protection.Address == address);

        // B arms a watch: A applies it before AddWatch returns, and the summary shows it.
        var watcher = new Thread(() => split.GpuMemory.Pages.AddWatch(address, 0x1000, blockReads: false));
        watcher.Start();
        Assert.True(watcher.Join(10_000));
        Assert.Equal(GuestPageProtection.Read, split.GuestSpace.Last(address).Access);

        // A managed write under the watch crosses before it lands (a call) and after (a record).
        Assert.True(split.GuestMemory.MarkCpuWrite(address + 8, 8));
        Assert.True(split.GpuStore.Saw("precise", address + 8));
        split.GuestMemory.MarkCpuWriteLanded(address + 8, 8);
        Wait.Until(() => split.GpuStore.Saw("landed", address + 8), "the landed write");

        // Outside every watched group nothing crosses.
        Assert.True(split.GuestMemory.MarkCpuWrite(address + 3 * SharedGuestMemory.Chunk, 8));
        split.GuestMemory.MarkCpuWriteLanded(address + 3 * SharedGuestMemory.Chunk, 8);
        _ = split.Session.Backend.SubmitDone(null!);
        Assert.DoesNotContain(split.GpuStore.Calls, call => call.Address == address + 3 * SharedGuestMemory.Chunk);

        // A write fault: B's store drops the watch, and A has the page writable again before the
        // fault returns, so the retried store passes.
        split.GpuStore.OnFault = (faulted, _) =>
        {
            split.GpuMemory.Pages.RemoveWatch(faulted & ~0xFFFUL, 0x1000, blockReads: false);
            return true;
        };
        Assert.True(split.GuestMemory.TryResolveFault(FaultKind.Write, address + 16));
        Assert.True(split.GpuStore.Saw("fault", address + 16));
        Assert.Equal(ReadWrite, split.GuestSpace.Last(address).Access);
        Assert.True(split.Session.ProtectCounts.Applied >= 2);

        // A watch removed before the fault reaches the store: the store declines, and the page's
        // restoration lets the store retry once - not twice for the same restoration.
        var page = address + 0x2000;
        var watcherAgain = new Thread(() => split.GpuMemory.Pages.AddWatch(page, 0x1000, blockReads: false));
        watcherAgain.Start();
        Assert.True(watcherAgain.Join(10_000));
        var remover = new Thread(() => split.GpuMemory.Pages.RemoveWatch(page, 0x1000, blockReads: false));
        remover.Start();
        Assert.True(remover.Join(10_000));
        split.GpuStore.OnFault = null;
        Assert.True(split.GuestMemory.TryResolveFault(FaultKind.Write, page + 8));
        Assert.False(split.GuestMemory.TryResolveFault(FaultKind.Write, page + 8));
    }

    [MacOSFact]
    public void AProtectionThatRunsPastTheGuestsSpansLandsOnTheRegisteredPart()
    {
        using var split = new InProcessSplit();
        var address = split.Guest.Address;
        // A registers the first chunk only. The GPU side's guard also covers the next one (a watch
        // over a partly resident texture runs across pages A does not register), so one protection
        // request spans both.
        split.GuestMemory.Register(address, SharedGuestMemory.Chunk, ReadWrite);
        split.GpuMemory.Register(address + SharedGuestMemory.Chunk, SharedGuestMemory.Chunk, ReadWrite);

        var watcher = new Thread(() => split.GpuMemory.Pages.AddWatch(address, 2 * SharedGuestMemory.Chunk, blockReads: false));
        watcher.Start();
        Assert.True(watcher.Join(10_000));
        Assert.Equal(GuestPageProtection.Read, split.GuestSpace.Last(address).Access);

        // Dropping the watch gives the registered chunk its rights back: a guest store there must
        // not keep faulting on a protection no watch holds.
        var remover = new Thread(() => split.GpuMemory.Pages.RemoveWatch(address, 2 * SharedGuestMemory.Chunk, blockReads: false));
        remover.Start();
        Assert.True(remover.Join(10_000));
        // A request that gives rights back is not waited for where it is made.
        Wait.Until(() => split.GuestSpace.Last(address).Access == ReadWrite, "the watch's protection dropped");

        // Memory A does not register is never protected.
        Assert.DoesNotContain(split.GuestSpace.Protections, protection =>
            protection.Address + protection.Size > address + SharedGuestMemory.Chunk);
    }

    [MacOSFact]
    public void AMappingChangeParksTheWorkerAndUnregistersOnIt()
    {
        using var split = new InProcessSplit();
        using var worker = new ThreadRelay();
        var address = split.Guest.Address;
        split.GuestMemory.Register(address, SharedGuestMemory.ViewBytes, ReadWrite);
        split.GpuMemory.AttachGpuQueue(worker, null);
        try
        {
            var ranInside = false;
            split.GuestMemory.RunMappingChange(() =>
            {
                // A's change runs while B's worker is parked, and A is the GPU queue thread meanwhile.
                ranInside = true;
                split.GuestMemory.Unregister(address + SharedGuestMemory.Chunk, SharedGuestMemory.Chunk);
            });

            Assert.True(ranInside);
            var unregistered = Assert.Single(split.GpuStore.Calls, call => call.Call == "unregister");
            Assert.Equal(address + SharedGuestMemory.Chunk, unregistered.Address);
            Assert.Equal(worker.ThreadId, unregistered.ThreadId);
            Assert.False(split.GpuMemory.Covers(address + SharedGuestMemory.Chunk, 8));
            Assert.False(split.GuestMemory.Covers(address + SharedGuestMemory.Chunk, 8));
            Assert.True(split.GpuMemory.Covers(address, 8));

            // Outside a mapping change an unregistration brackets itself.
            split.GuestMemory.Unregister(address, SharedGuestMemory.Chunk);
            Assert.False(split.GpuMemory.Covers(address, 8));

            // An ordered video-out change runs behind the backend's accepted streams.
            split.Backend.Worker = worker;
            var ran = false;
            split.Session.Backend.RunAfterPendingCommandStreams(() => ran = true);
            Assert.True(ran);
            Assert.Contains("after-pending", split.Backend.Calls);
        }
        finally
        {
            split.GpuMemory.AttachGpuQueue(null, null);
        }
    }

    // Several ranges are forgotten in one stop of the worker, more of them than one call holds.
    [MacOSFact]
    public void AListOfUnmappedRangesIsUnregisteredOnTheParkedWorkerInOrder()
    {
        using var split = new InProcessSplit();
        using var worker = new ThreadRelay();
        var address = split.Guest.Address;
        const ulong Part = 0x1000;
        const int Count = SpanListRequest.MaxRanges + 1;
        Assert.True(2 * Count * Part <= SharedGuestMemory.ViewBytes);
        split.GuestMemory.Register(address, SharedGuestMemory.ViewBytes, ReadWrite);
        split.GpuMemory.AttachGpuQueue(worker, null);
        try
        {
            var ranges = Enumerable.Range(0, Count).Select(index => new GuestSpan(address + (ulong)(2 * index) * Part, Part)).ToArray();
            split.GuestMemory.Unregister(ranges);

            var unregistered = split.GpuStore.Calls.Where(call => call.Call == "unregister").ToArray();
            Assert.Equal(ranges, unregistered.Select(call => new GuestSpan(call.Address, call.Size)));
            Assert.All(unregistered, call => Assert.Equal(worker.ThreadId, call.ThreadId));
            foreach (var range in ranges)
            {
                Assert.False(split.GpuMemory.Covers(range.Address, 8) || split.GuestMemory.Covers(range.Address, 8));
                Assert.True(split.GpuMemory.Covers(range.Address + Part, 8) && split.GuestMemory.Covers(range.Address + Part, 8));
            }

            Assert.True(split.GuestMemory.GpuSideHasItsOwnViews);
        }
        finally
        {
            split.GpuMemory.AttachGpuQueue(null, null);
        }
    }

    // The GPU process's image cache tells a level the guest unmapped from memory that was never mapped by these notes.
    [MacOSFact]
    public void MapsAndUnmapsReachTheGpuSidesImageStoreInOrder()
    {
        using var split = new InProcessSplit();
        var address = split.Guest.Address;
        var second = address + SharedGuestMemory.Chunk;
        split.GuestMemory.Register(address, 2 * SharedGuestMemory.Chunk, ReadWrite);
        split.GuestMemory.Unregister(second, 2 * SharedGuestMemory.Chunk);
        split.GuestMemory.Register(second, SharedGuestMemory.Chunk, ReadWrite);

        // Only the part of the unmapped range that was mapped loses backing.
        Assert.Equal(
            [
                ("mapped", address, 2 * SharedGuestMemory.Chunk),
                ("unbacked", second, SharedGuestMemory.Chunk),
                ("unregister", second, 2 * SharedGuestMemory.Chunk),
                ("mapped", second, SharedGuestMemory.Chunk),
            ],
            split.GpuStore.Calls.Where(call => call.Call is "mapped" or "unbacked" or "unregister")
                .Select(call => (call.Call, call.Address, call.Size)));
    }

    [MacOSFact]
    public void AReservedDisplayBufferCannotCrossBridgeInstances() => CheckReservationInvalidation(crossBridge: true);

    [MacOSFact]
    public void AReservedDisplayBufferCannotSurviveAnInterveningSlotLookup() => CheckReservationInvalidation(crossBridge: false);

    private static void CheckReservationInvalidation(bool crossBridge)
    {
        using var split = new InProcessSplit();
        var bridge = split.Host.VideoOut!;
        var other = new RemoteVideoOutBridge(split.Host, "other-session", false, split.Session.SharedState.AgcBuffers);
        Exception? failure = null;
        var caller = new Thread(() =>
        {
            try
            {
                {
                    split.GuestSide.Calls.Clear();
                    Assert.Equal(0, bridge.TryReserveFlipRequest(1, 2, 1, 42, gpuQueued: true, out _));
                    if (crossBridge)
                        Assert.True(other.TryGetDisplayBufferInfo(1, 2, out _));
                    else
                        Assert.True(bridge.TryGetDisplayBufferInfo(1, 3, out _));
                    Assert.True(bridge.TryGetDisplayBufferInfo(1, 2, out _));
                    // Reservation plus both lookups must ask the guest for their own buffer.
                    Assert.Equal(3, split.GuestSide.Calls.Count(call => call.StartsWith("buffer ", StringComparison.Ordinal)));
                }
            }
            catch (Exception exception)
            {
                failure = exception;
            }
        }) { IsBackground = true };
        caller.Start();
        Assert.True(caller.Join(20_000));
        Assert.Null(failure);
    }

    [MacOSFact]
    public void TheGpuSideReachesTheGuestsVideoOutState()
    {
        using var split = new InProcessSplit();
        var bridge = split.Host.VideoOut!;
        split.GuestSide.Hdr = false;
        string? failure = null;
        var caller = new Thread(() =>
        {
            try
            {
                Assert.Equal(0, bridge.TryReserveFlipRequest(1, 2, 1, 42, gpuQueued: true, out var request));
                Assert.Equal(77UL, request);
                Assert.False(bridge.IsHdrOutputRequested);
                Assert.True(bridge.IsFlipDone(1, 2));
                Assert.True(bridge.CanPresentFlip(77, 1000));
                Assert.Equal(1100, bridge.NextFlipPresentTimestamp(77, 1000));
                Assert.True(bridge.TryGetDisplayBufferInfo(1, 2, out var buffer));
                Assert.Equal(new VideoOutExports.DisplayBufferInfo(0x5000, 0x8000_0000, 0, 1920, 1080, 1920, 3), buffer);
                // The reservation carried that buffer, so no second call was made for it; the
                // next lookup of the slot asks the guest again, and a flip that names a buffer
                // is never released without a call to the guest.
                Assert.True(bridge.TryGetDisplayBufferInfo(1, 2, out _));
                Assert.False(bridge.ReleaseNoBufferFlip(2, 77));
                Assert.Equal(2, bridge.GetFlipEventCount(77));
                Assert.True(bridge.ReleaseNoBufferFlip(-1, 77));
                Assert.True(bridge.IsFlipPresentationPending(77));
                Assert.Equal("SharpEmu · test window", bridge.GetWindowTitle());

                // A flip step is a call: the guest's state moved before it returns.
                bridge.MarkFlipPresented(77);
                Assert.Contains((GpuSplitFlipEvent.Presented, 77UL), split.GuestSide.FlipEvents);
                bridge.CompleteFlipOnGpu(78);
                bridge.DiscardFlip(79);
                bridge.CancelFlip(80);
                Assert.Equal(
                    new[] { GpuSplitFlipEvent.Presented, GpuSplitFlipEvent.CompleteOnGpu, GpuSplitFlipEvent.Discarded, GpuSplitFlipEvent.Cancelled },
                    split.GuestSide.FlipEvents.Select(flip => flip.Kind));
            }
            catch (Exception exception)
            {
                failure = exception.ToString();
            }
        });
        caller.Start();
        Assert.True(caller.Join(20_000));
        Assert.Null(failure);
        // Each flip step the GPU side reported back is in its exit summary, by kind.
        Assert.EndsWith(
            "flips=0 flips_refused=0 flips_presented=1 flips_discarded=1 flips_cancelled=1 flips_completed_on_gpu=1",
            split.Host.Summary);
        Assert.Equal(
            new[] { "reserve 1 2 1 42", "buffer 1 2", "done 1 2", "can 77 1000", "next 77 1000", "buffer 1 2", "events 77", "release -1 77", "pending 77" },
            split.GuestSide.Calls);

        bridge.SetSelectedGpuName("Apple M5 Pro");
        bridge.NotifyPresentationWindowClosed();
        bridge.CancelOutstandingFlips();
        Wait.Until(() => split.GuestSide.Notices.Count == 3, "the notices");
        Assert.Equal(
            new[] { (GpuSplitNotice.SelectedGpuName, "Apple M5 Pro"), (GpuSplitNotice.PresentationWindowClosed, ""), (GpuSplitNotice.CancelOutstandingFlips, "") },
            split.GuestSide.Notices);
    }

    [MacOSFact]
    public void InterruptsAndWindowInputReachTheGuest()
    {
        using var split = new InProcessSplit(inputPoll: TimeSpan.FromMilliseconds(2));
        split.Host.SendInterrupt(5, 2);
        Wait.Until(() => split.GuestSide.Interrupts.Contains((5, 2u)), "the interrupt");

        // From a GPU thread an interrupt is a call: delivered before it returns.
        var completion = new Thread(() => split.Host.TriggerInterrupt(6, 1));
        completion.Start();
        Assert.True(completion.Join(10_000));
        Assert.Contains((6, 1u), split.GuestSide.Interrupts);

        HostWindowInput.Connect();
        try
        {
            HostWindowInput.SetKey(33, down: true);
            Wait.Until(() => split.GuestSide.Inputs.Any(keys => keys.Contains(33)), "the key");
        }
        finally
        {
            HostWindowInput.Disconnect();
        }
    }

    [MacOSFact]
    public void OverlayLayersArePaintedForTheGpuSidesSurfaceAndCrossInPieces()
    {
        using var split = new InProcessSplit();
        var layer = new SolidLayer();
        split.Session.OverlayLayerSender.Layers = () => [layer];
        var store = split.Host.GuestOverlayLayers;

        // Nothing is painted before the GPU side reports its drawable.
        layer.Show();
        split.Session.OverlayLayerSender.SendChanges();
        Assert.Empty(Collect(store, 1280, 720));

        split.Host.SendOverlaySurface(1280, 720);
        Wait.Until(() => Collect(store, 1280, 720).Count == 1, "the painted layer");
        var frame = Assert.Single(Collect(store, 1280, 720));
        // The layer's 600x400 bounds are centred; its render used 300 rows, centred in them as the
        // Vulkan presenter places them. 600 * 300 * 4 bytes take several ring records.
        Assert.Equal((340, 160 + 50, 600, 300), (frame.Left, frame.Top, frame.Width, frame.Height));
        Assert.True(frame.Pixels.Length > SplitOverlayLayerSender.PieceBytes);
        Assert.Equal(new byte[] { 30, 20, 10, 255 }, frame.Pixels[^4..]);
        var version = store.Version;

        // An unchanged layer is not sent again; a new drawable size repaints it.
        split.Session.OverlayLayerSender.SendChanges();
        split.Host.SendOverlaySurface(1920, 1080);
        Wait.Until(() => Collect(store, 1920, 1080).Count == 1, "the layer repainted for the new size");
        Assert.Empty(Collect(store, 1280, 720));
        Assert.Equal(version + 1, store.Version);

        layer.Hide();
        Wait.Until(() => Collect(store, 1920, 1080).Count == 0, "the hidden layer");

        // Typed text goes back to the guest; the guest's dialog says when the window should type.
        split.Host.SendTypedText("é1");
        Wait.Until(() => split.GuestSide.Notices.Contains((GpuSplitNotice.TypedText, "é1")), "the typed text");
        try
        {
            Assert.True(split.Session.Writer.Write(
                GpuRemoteMessage.Control, new ControlMessage { Kind = (uint)GpuSplitControl.TextInput, Width = 1 }));
            Wait.Until(() => HostWindowInput.WantsText, "the window taking text");
            Assert.True(split.Session.Writer.Write(
                GpuRemoteMessage.Control, new ControlMessage { Kind = (uint)GpuSplitControl.TextInput, Width = 0 }));
            Wait.Until(() => !HostWindowInput.WantsText, "the window no longer taking text");
        }
        finally
        {
            HostWindowInput.SetPeerWantsText(false);
        }
    }

    private static List<OverlayLayerFrame> Collect(IOverlayLayerSource source, int width, int height)
    {
        var frames = new List<OverlayLayerFrame>();
        source.Collect(width, height, frames);
        return frames;
    }

    private sealed class SolidLayer : OverlayLayer
    {
        private volatile bool _visible;

        public override bool IsVisible => _visible;

        public void Show()
        {
            _visible = true;
            Invalidate();
        }

        public void Hide()
        {
            _visible = false;
            Invalidate();
        }

        public override SKRectI Bounds(int surfaceWidth, int surfaceHeight) =>
            Centered(surfaceWidth, surfaceHeight, 600, 400);

        public override int Render(SKCanvas canvas, int width, int height, float unit)
        {
            canvas.Clear(new SKColor(10, 20, 30));
            return 300;
        }
    }

    // Protected reads in the GPU process ask the guest process's mapping table (MayGpuWriteSince): bytes no mapping
    // covers may have been written (the answer that keeps the wait).
    [MacOSFact]
    public void TheGpuProcessAsksTheGuestWhetherAStoreMayHaveReachedBytes()
    {
        using var split = new InProcessSplit();
        Assert.True(split.Host.CallGuest(GpuRemoteReverseOpcode.MayGpuWriteSince,
            new GpuWriteReachRequest { Address = 0x7FFF_0000_0000, Size = 0x1000, Version = 0 }, out ValueResponse answer));
        Assert.Equal(1, answer.Value);
    }

    // The GPU process holds the splash screen while its prewarm runs: the guest's call waits inside it, as it does in one
    // process, instead of returning into GPU work the held process cannot take (the stall watchdog then ended the run).
    [MacOSFact]
    public void HideSplashScreenWaitsWhileTheGpuProcessHoldsIt()
    {
        using var split = new InProcessSplit();
        var backend = split.Session.Backend;
        backend.EnsureStarted(1280, 720);
        split.Backend.Holding = true;
        var returned = new ManualResetEventSlim();
        var caller = new Thread(() => { backend.HideSplashScreen(); returned.Set(); }) { IsBackground = true };
        caller.Start();
        Assert.False(returned.Wait(TimeSpan.FromMilliseconds(600)));
        split.Backend.Holding = false;
        Assert.True(returned.Wait(TimeSpan.FromSeconds(5)));
        Assert.Contains("hide-splash", split.Backend.Calls);
    }

    [MacOSFact]
    public void ControlCallsFramesQueriesAndMirrorsCross()
    {
        using var split = new InProcessSplit();
        var backend = split.Session.Backend;
        backend.EnsureStarted(1280, 720);
        backend.HideSplashScreen();
        backend.CountShaderCompilation();
        var frame = new byte[600 * 400 * 4];
        frame[^1] = 0xA5;
        backend.Submit(frame, 600, 400);
        split.Session.SendVideoOptions(new HostVideoOptions { Width = 2560, Height = 1440, FpsLimit = 45 });
        split.Session.SendShaderHeader(0xC0DE_0000, TestSnapshot(0xC0DE_1000, fill: 0x5A));
        split.Session.SendFusedProgram(0xF00D_0000, 0xF00D_1000, 0xF00D_2000, 0xF00D_3000,
            new FusedProgramDescriptor(0x40, 0x80, 12, 0xF00D_4000, [0x10u, 0xAAu]));
        Assert.Equal(IdleOutcome.Completed, backend.SubmitDone(null!));

        Assert.Equal(new[] { "start 1280x720", "hide-splash", "count-shader", "frame 600x400 960000" }, split.Backend.Calls.Take(4));
        Assert.Equal(0xA5, Assert.Single(split.Backend.Frames)[^1]);
        Assert.Equal(2560, split.ConfiguredVideo!.Width);
        // Protocol 18: the frame limit crosses with the window options.
        Assert.Equal(45, split.ConfiguredVideo.FpsLimit);
        Assert.Contains(new KeyValuePair<ulong, ulong>(0xC0DE_0000, 0xC0DE_1000), AgcBackendServices.SnapshotShaderHeaders());
        Assert.Contains((0xF00D_0000UL, 0xF00D_1000UL, 0xF00D_2000UL, 0xF00D_3000UL), Gen5ShaderTranslator.SnapshotFusedPrograms(split.Host.AddressSpace!));

        Assert.Equal((11L, 2.5, 3L, 4L), backend.ReadAndResetPerfCounters());
        Assert.True(backend.QueryHdrOutputSupport());

        // Protocol 23: the stall watchdog's question. A GPU side that hangs is given up after seconds, not a minute.
        Assert.True(backend.ReportStall());
        Assert.Contains("report-stall", split.Backend.Calls);
        split.Backend.StallReportRelease.Reset();
        try
        {
            var asked = Stopwatch.StartNew();
            Assert.False(backend.ReportStall());
            Assert.InRange(asked.Elapsed, TimeSpan.FromSeconds(2.5), TimeSpan.FromSeconds(30));
        }
        finally
        {
            split.Backend.StallReportRelease.Set();
        }

        // The pad lives with the window: its output crosses to the GPU side's input source.
        var source = new RecordingInputSource();
        HostWindowInputSource.Set(source);
        try
        {
            var output = new SplitGamepadOutput(split.Session.Writer);
            output.SetRumble(10, 20);
            output.SetTriggerRumble(null, 7);
            output.SetLightbar(1, 2, 3);
            output.SetAdaptiveTriggerEffect(new HostAdaptiveTriggerEffect(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), null);
            output.ResetLightbar();
            _ = backend.SubmitDone(null!);
            Assert.Equal(new[] { "rumble 10 20", "triggers  7", "lightbar 1 2 3", "adaptive 11 none", "reset" }, source.Calls);

            // The orientation accumulates on the GPU side, where the sensor readings arrive; the game's reset
            // crosses to it, and the orientation crosses back with the pad state.
            var motion = new HostGamepadState(
                Connected: true, Buttons: 0, LeftX: 128, LeftY: 128, RightX: 128, RightY: 128, LeftTrigger: 0,
                RightTrigger: 0, Type: HostGamepadType.DualSense, Connection: HostGamepadConnection.Unknown,
                Motion: new HostMotionState(true, 0, -9.8f, 0, 0, 0, 0), Touch: default, BatteryPercent: 100);
            HostWindowInput.ApplyGamepadMotion(angularVelocity: true, 0, 0, 1f, 1_000_000);
            HostWindowInput.ApplyGamepadMotion(angularVelocity: true, 0, 0, 1f, 51_000_000);
            HostWindowInput.SetGamepad("pad", motion);
            _ = HostWindowInput.CopyState(stackalloc int[4], out _, out var turned, out _);
            Assert.True(turned.Motion.OrientationW < 0.9999f);
            var crossed = SplitConvert.FromWire(SplitConvert.ToWire(turned));
            Assert.Equal(turned.Motion, crossed.Motion);

            output.SetMotionTiltCorrection(true);
            output.ResetMotionOrientation();
            _ = backend.SubmitDone(null!);
            HostWindowInput.SetGamepad("pad", motion);
            _ = HostWindowInput.CopyState(stackalloc int[4], out _, out var reset, out _);
            Assert.Equal(1f, reset.Motion.OrientationW);

            // A state that carries its source's orientation keeps it.
            HostWindowInput.SetGamepad("pad", crossed, sourceOrientation: true);
            _ = HostWindowInput.CopyState(stackalloc int[4], out _, out var kept, out _);
            Assert.Equal(crossed.Motion, kept.Motion);
        }
        finally
        {
            HostWindowInputSource.Clear(source);
            HostWindowInput.SetMotionTiltCorrection(false, forwardToOutput: false);
            HostWindowInput.ClearGamepad();
        }

        backend.RequestClose();
        Wait.Until(() => split.Backend.Calls.Contains("close"), "the close");
        HostSessionControl.ResetShutdownRequest();
    }

    // A descriptor snapshot as sceAgcCreateShader captures it: a 0x60-byte header and the tables behind it.
    internal static ShaderDescriptorSnapshot TestSnapshot(ulong headerAddress, byte fill)
    {
        var header = Enumerable.Repeat(fill, ShaderDescriptorSnapshot.HeaderStructBytes).ToArray();
        return new ShaderDescriptorSnapshot(headerAddress, 0x180, 6, 3, [0x11u, 0x22u, 0x33u], true, 2, [0x8, 0x14], header);
    }

    // The title may overwrite a descriptor once its registering call returns (UFC 6 builds them on its stack): the
    // GPU process works from the snapshot A captured then, not from guest memory as it is when B first needs it.
    [MacOSFact]
    public void DescriptorSnapshotsCrossWithTheirRegistrationsAndOutliveTheGuestBytes()
    {
        using var split = new InProcessSplit();
        var backend = split.Session.Backend;
        split.GuestMemory.Register(split.Guest.Address, SharedGuestMemory.ViewBytes, ReadWrite);
        var space = split.Host.AddressSpace!;
        var headerAddress = split.Guest.Address + 0x200;
        var guestHeader = new Span<byte>((byte*)headerAddress, ShaderDescriptorSnapshot.HeaderStructBytes);
        guestHeader.Fill(0x77);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(guestHeader[0x44..], 0x40); // the code size: 0x40 bytes
        Assert.True(ShaderDescriptorSnapshot.TryCapture(space, headerAddress, out var created));
        Assert.Equal(0x40u, created.CodeSizeBytes);

        // The guest reuses the descriptor's memory before the GPU process looks the shader up.
        guestHeader.Fill(0x99);
        const ulong code = 0xC0DE_8000;
        split.Session.SendShaderHeader(code, created);
        var fused = new FusedProgramDescriptor(0x40, 0x80, null, 0xF00D_9000, [0x10u, 0xAAu, 0x11u, 0xBBu]);
        split.Session.SendFusedProgram(0xF00D_8000, headerAddress, 0xF00D_A000, headerAddress + 0x100, fused);
        Assert.Equal(IdleOutcome.Completed, backend.SubmitDone(null!));

        Assert.True(ShaderDescriptorSnapshot.TryCapture(space, headerAddress, out var now));
        Assert.Equal(0x99, now.HeaderBytes[0]);
        Assert.True(AgcBackendServices.TryGetShaderSnapshot(code, out var mirrored));
        Assert.Equal(created.HeaderBytes, mirrored.HeaderBytes);
        Assert.Equal(0x40u, mirrored.CodeSizeBytes);
        Assert.Equal(headerAddress, mirrored.HeaderAddress);
        Assert.Equal(created.InputSemantics, mirrored.InputSemantics);
        Assert.Equal(created.DirectResourceOffsets, mirrored.DirectResourceOffsets);
        Assert.Equal(
            (created.ScratchDwords, created.InputSemanticsCount, created.HasUserData, created.DirectResourceCount, created.UserDataReadable),
            (mirrored.ScratchDwords, mirrored.InputSemanticsCount, mirrored.HasUserData, mirrored.DirectResourceCount, mirrored.UserDataReadable));

        Assert.True(Gen5ShaderTranslator.TryGetFusedProgramDescriptor(space, 0xF00D_8000, out var program));
        Assert.Equal((0x40u, 0x80u, (uint?)null, 0xF00D_9000ul), (program.EntrySizeBytes, program.ContinuationSizeBytes,
            program.ContinuationScratchDwords, program.OriginalEntryAddress));
        Assert.Equal(fused.EntryShRegisters, program.EntryShRegisters);

        // An unregistration carries no descriptor.
        split.Session.SendFusedProgram(0xF00D_8000, 0, 0, 0, null);
        Assert.Equal(IdleOutcome.Completed, backend.SubmitDone(null!));
        Assert.False(Gen5ShaderTranslator.TryGetFusedProgramDescriptor(space, 0xF00D_8000, out _));
    }

    // Protocol 27: the GPU process's shader precompile hears of the programs the guest creates. A record whose header is
    // not as long as it says ends the reader loudly instead of naming another program.
    [MacOSFact]
    public void ACreatedShaderCrossesWithItsHeader()
    {
        using var split = new InProcessSplit();
        split.GuestMemory.Register(split.Guest.Address, SharedGuestMemory.ViewBytes, ReadWrite);
        var code = split.Guest.Address + 0x1000;
        // The smallest AGC header (its fixed part) of a compute program of one instruction, s_endpgm.
        var header = new byte[96];
        new byte[] { 0x31, 0x32, 0x33, 0x34, 0x18 }.CopyTo(header, 0);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(64), (uint)header.Length);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(68), sizeof(uint));
        *(uint*)code = 0xBF810000;

        var before = AgcBackendServices.CreatedShadersCaptured;
        split.Session.SendCreatedShader(code, split.Guest.Address + 0x2000, header, thread: 3);
        Assert.Equal(IdleOutcome.Completed, split.Session.Backend.SubmitDone(null!));
        Assert.Equal(before + 1, AgcBackendServices.CreatedShadersCaptured);
    }

    // The flip state crosses the split (protocol 17), so the split backend takes the native AGC flip packet like
    // upstream's backends; SHARPEMU_AGC_NATIVE_FLIP=0 keeps the NOP flip packet.
    [MacOSFact]
    public void TheSplitBackendRecordsTheNativeFlipPacketUnlessSwitchedOff()
    {
        using var split = new InProcessSplit();
        var backend = split.Session.Backend;
        Assert.True(backend.RecordsNativeAgcFlips);
        Assert.True(AgcBackendServices.SelectFlipPackets(null, backend).Native);
        Assert.True(AgcBackendServices.SelectFlipPackets("", backend).Native);
        Assert.True(AgcBackendServices.SelectFlipPackets("1", backend).Native);
        Assert.False(AgcBackendServices.SelectFlipPackets("0", backend).Native);
        Assert.Contains("takes native flips", AgcBackendServices.SelectFlipPackets(null, backend).Reason);
        // Without a backend (the shared engine's own tests) the interpreter takes the native packet itself.
        Assert.True(AgcBackendServices.SelectFlipPackets(null, null).Native);
    }

    // Native AGC flips across the split (protocol 17): the GPU process's interpreter finds and releases the recorded
    // flip in the guest process by calls, and its polled display waits read the holds the guest process publishes in
    // the shared block (A's mapping written, B's read), with no call per poll.
    [MacOSFact]
    public void NativeAgcFlipStateCrossesAndDisplayWaitsReadThePublishedHolds()
    {
        var guest = default(RecordingGuestSide);
        using (var split = new InProcessSplit())
        {
            guest = split.GuestSide;
            var bridge = split.Host.VideoOut!;
            Assert.NotNull(guest.AgcBuffers);
            Assert.True(bridge.IsAgcBufferSafe(1, 2, ulong.MaxValue, ulong.MaxValue));
            Assert.Equal(0ul, bridge.CurrentEopOrder);

            Assert.Equal(0ul, bridge.FindAgcFlip(0x08000055u, RecordingGuestSide.RecordedFlipLabel + 8));
            Assert.Equal(RecordingGuestSide.RecordedFlipId, bridge.FindAgcFlip(0x08000055u, RecordingGuestSide.RecordedFlipLabel));
            var callsBefore = guest.Calls.Count;
            // The guest reserved the flip itself: its HDR flag comes back with the release.
            guest.Hdr = !bridge.IsHdrOutputRequested;
            Assert.True(bridge.ReleaseAgcFlip(RecordingGuestSide.RecordedFlipId, out var flip));
            Assert.Equal(guest.Hdr, bridge.IsHdrOutputRequested);
            Assert.Equal(new VideoOutExports.FlipRequestInfo(1, 2, 3, 0x1234), flip);
            Assert.False(bridge.ReleaseAgcFlip(RecordingGuestSide.RecordedFlipId, out var again));
            Assert.Equal(default, again);

            // The release was published before its call returned.
            Assert.Equal(RecordingGuestSide.RecordedFlipOrder, bridge.CurrentEopOrder);
            Assert.False(bridge.IsAgcBufferSafe(1, 2, 0, RecordingGuestSide.RecordedFlipOrder));
            Assert.False(bridge.IsAgcBufferSafe(1, 2, 0, ulong.MaxValue));
            Assert.True(bridge.IsAgcBufferSafe(1, 2, ulong.MaxValue, RecordingGuestSide.RecordedFlipOrder - 1));
            Assert.True(bridge.IsAgcBufferSafe(1, 3, 0, ulong.MaxValue));
            Assert.True(bridge.IsAgcBufferSafe(2, 2, 0, ulong.MaxValue));
            Assert.True(bridge.IsAgcBufferSafe(1, -1, 0, ulong.MaxValue));
            // Polls are not calls.
            Assert.Equal(callsBefore + 2, guest.Calls.Count);

            // A unreleased-flip hold (an older request id) answers by the request threshold.
            guest.AgcBuffers!.PublishBuffer(1, 3, 0, 40);
            Assert.False(bridge.IsAgcBufferSafe(1, 3, 41, 0));
            Assert.True(bridge.IsAgcBufferSafe(1, 3, 40, 0));
            guest.AgcBuffers.ClosePort(1);
            Assert.True(bridge.IsAgcBufferSafe(1, 2, 0, ulong.MaxValue));
            Assert.True(bridge.IsAgcBufferSafe(1, 3, 41, 0));
        }

        Assert.Equal([true, false], guest!.AgcStates);
    }

    [Fact]
    public void DescriptorRecordsRoundTripAndRefuseAMalformedLength()
    {
        var snapshot = TestSnapshot(0x1234_0000, fill: 0x3C) with { DirectResourceOffsets = null, UserDataReadable = false };
        var payload = SplitConvert.ToWire(0xABCD_0000, snapshot);
        var back = SplitConvert.ShaderSnapshotFromWire(payload, out var code);
        Assert.Equal(0xABCD_0000ul, code);
        Assert.Equal(snapshot.HeaderBytes, back.HeaderBytes);
        Assert.Equal(snapshot.InputSemantics, back.InputSemantics);
        Assert.Null(back.DirectResourceOffsets);
        Assert.False(back.UserDataReadable);
        Assert.Throws<InvalidDataException>(() => SplitConvert.ShaderSnapshotFromWire(payload.AsSpan(0, payload.Length - 1), out _));

        var registers = SplitConvert.ToWire(1, 2, 3, 4, new FusedProgramDescriptor(5, 6, 7, 8, null));
        var descriptor = SplitConvert.FusedDescriptorFromWire(registers, out var header);
        Assert.Equal((1ul, 2ul, 3ul, 4ul), (header.Entry, header.EntryHeader, header.Continuation, header.ContinuationHeader));
        Assert.Equal((5u, 6u, (uint?)7u, 8ul), (descriptor!.EntrySizeBytes, descriptor.ContinuationSizeBytes,
            descriptor.ContinuationScratchDwords, descriptor.OriginalEntryAddress));
        Assert.Null(descriptor.EntryShRegisters);
        Assert.Null(SplitConvert.FusedDescriptorFromWire(SplitConvert.ToWire(1, 0, 0, 0, null), out _));
        Assert.Throws<InvalidDataException>(() => SplitConvert.FusedDescriptorFromWire([.. registers, 0, 0, 0, 0], out _));
    }

    [MacOSFact]
    public void TheGuestStopsWhenTheGpuProcessDies()
    {
        using var split = new InProcessSplit();
        split.GuestMemory.Register(split.Guest.Address, SharedGuestMemory.ViewBytes, ReadWrite);
        var watcher = new Thread(() => split.GpuMemory.Pages.AddWatch(split.Guest.Address, 0x1000, blockReads: false));
        watcher.Start();
        Assert.True(watcher.Join(10_000));
        Assert.Equal(GuestPageProtection.Read, split.GuestSpace.Last(split.Guest.Address).Access);
        split.KillGpuSide();
        Wait.Until(() => split.GuestSide.LostReason is not null, "the loss report");
        Assert.Contains("exited unexpectedly", split.GuestSide.LostReason);
        Assert.False(split.Session.IsAlive);
        // The dead side's watch comes off before the guest is stopped.
        Assert.Equal(ReadWrite, split.GuestSpace.Last(split.Guest.Address).Access);

        // Nothing waits for the dead GPU process any more.
        var watch = Stopwatch.StartNew();
        Assert.Equal(IdleOutcome.Cancelled, split.Session.Backend.SubmitDone(null!));
        split.GuestMemory.Unregister(split.Guest.Address, SharedGuestMemory.Chunk);
        Assert.False(split.GuestMemory.Covers(split.Guest.Address, 8));
        Assert.False(split.Session.Backend.TrySubmitGuestImage(1, 0, 0, 1, 1, 1, 2));
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(8), $"calls to a dead GPU process took {watch.Elapsed}");
    }

    [MacOSFact]
    public void TheGpuSidesClockHoldsHoldTheGuestSidesClockOnce()
    {
        using var split = new InProcessSplit();
        // Protocol 19: the GPU process's pause and resume notices reach the guest side in order, applied on the reader.
        split.Host.ForwardGuestClock(true);
        Wait.Until(() => split.Session.GuestClockHeld, "the guest side holds its clock");
        // A repeated notice does not hold it twice.
        split.Host.ForwardGuestClock(true);
        split.Host.ForwardGuestClock(false);
        Wait.Until(() => !split.Session.GuestClockHeld, "the guest side releases its clock");
        Assert.Equal([true, false], split.GuestSide.ClockHolds);
    }

    // The watchdog's question waits on a thread of its own, in the region the session's end unmaps.
    [MacOSFact]
    public void TheSessionsEndWaitsForAStallReportUnderWay()
    {
        using var split = new InProcessSplit();
        split.Backend.StallReportRelease.Reset();
        try
        {
            var answered = true;
            var asking = new Thread(() => answered = split.Session.AskStallReport()) { IsBackground = true };
            asking.Start();
            Assert.True(SpinWait.SpinUntil(() => split.Backend.StallReportAsked, TimeSpan.FromSeconds(10)), "the GPU side was never asked");
            split.Session.Dispose();
            // Only what is left of the thread once its call is over.
            Assert.True(asking.Join(TimeSpan.FromMilliseconds(200)), "the call outlived the session");
            Assert.False(answered);
            Assert.False(split.Session.AskStallReport());
        }
        finally
        {
            split.Backend.StallReportRelease.Set();
        }
    }

    [MacOSFact]
    public void AClockHoldTheGpuSideNeverEndsIsGivenBackWhenTheSessionEnds()
    {
        using var split = new InProcessSplit();
        split.Host.ForwardGuestClock(true);
        Wait.Until(() => split.Session.GuestClockHeld, "the guest side holds its clock");
        split.Session.Dispose();
        Assert.False(split.Session.GuestClockHeld);
        Assert.Equal([true, false], split.GuestSide.ClockHolds);
        // A hold notice taken after the session detached (still in the ring) does not pause the clock for good.
        split.Session.HoldGuestClock(true);
        Assert.False(split.Session.GuestClockHeld);
        Assert.Equal([true, false], split.GuestSide.ClockHolds);
    }

    [MacOSFact]
    public void TheClockForwardSeesEachOuterPauseAndResumeOnly()
    {
        var seen = new List<(bool Held, bool Paused)>();
        // Told after the transition is published: the clock here already reads as held or running.
        Action<bool> forward = held => seen.Add((held, SharpEmu.HLE.GuestClockHold.Paused));
        var previous = SharpEmu.HLE.GuestClockHold.Forward;
        SharpEmu.HLE.GuestClockHold.Forward = forward;
        try
        {
            SharpEmu.HLE.GuestClockHold.Pause();
            SharpEmu.HLE.GuestClockHold.Pause();
            SharpEmu.HLE.GuestClockHold.Resume();
            SharpEmu.HLE.GuestClockHold.Resume();
        }
        finally
        {
            SharpEmu.HLE.GuestClockHold.Forward = previous;
        }

        Assert.Equal([(true, true), (false, false)], seen);
    }

    [MacOSFact]
    public void TheGuestProcessSideHoldsTheGuestClockForTheGpuSide()
    {
        Assert.False(SharpEmu.HLE.GuestClockHold.Paused);
        var side = new GuestProcessSide();
        side.HoldGuestClock(true);
        try
        {
            Assert.True(SharpEmu.HLE.GuestClockHold.Paused);
        }
        finally
        {
            side.HoldGuestClock(false);
        }

        Assert.False(SharpEmu.HLE.GuestClockHold.Paused);
    }

    private sealed class RecordingInputSource : IHostWindowInputSource
    {
        public List<string> Calls { get; } = new();

        public bool HasKeyboardFocus => true;

        public bool IsKeyDown(int virtualKey) => false;

        public int GetGamepadStates(Span<HostGamepadState> destination) => 0;

        public string? DescribeConnectedGamepad() => null;

        public void SetRumble(byte largeMotor, byte smallMotor) => Calls.Add($"rumble {largeMotor} {smallMotor}");
        public void SetHapticRumble(byte largeMotor, byte smallMotor, uint durationMs) => Calls.Add($"haptic {largeMotor} {smallMotor} {durationMs}");

        public void SetTriggerRumble(byte? leftTrigger, byte? rightTrigger) => Calls.Add($"triggers {leftTrigger} {rightTrigger}");

        public void SetAdaptiveTriggerEffect(HostAdaptiveTriggerEffect? leftTrigger, HostAdaptiveTriggerEffect? rightTrigger) =>
            Calls.Add($"adaptive {leftTrigger?.B10.ToString() ?? "none"} {rightTrigger?.B10.ToString() ?? "none"}");

        public void SetLightbar(byte red, byte green, byte blue) => Calls.Add($"lightbar {red} {green} {blue}");

        public void ResetLightbar() => Calls.Add("reset");
    }
}
