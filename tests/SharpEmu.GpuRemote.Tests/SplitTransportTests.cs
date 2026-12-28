// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.GpuRemote.Tests;

/// <summary>
/// What protocol 2 added for the split: the B → A call table, the application block with its
/// shared counters, one-call-at-a-time serving, and the client's host-service hook.
/// </summary>
public sealed unsafe class SplitTransportTests
{
    private const long Second = 1_000_000_000;

    [Fact]
    public void LayoutPlacesTheReverseTableAndTheApplicationBlockOnTheirOwnLines()
    {
        var layout = new GpuRemoteLayout { ApplicationBytes = 1000 };
        var size = GpuRemoteChannel.RegionSize(layout, out _, out _, out var sync, out var reverse, out var application);
        Assert.Equal(0, reverse % 128);
        Assert.Equal(0, application % 128);
        Assert.True(reverse >= sync + SyncCallTable.BlockSize(layout.SyncSlotCount, layout.SyncSlotPayloadBytes));
        Assert.True(application >= reverse + SyncCallTable.BlockSize(layout.ReverseSyncSlotCount, layout.ReverseSyncSlotPayloadBytes));
        Assert.True(size >= application + 1000);
    }

    [MacOSFact]
    public void BothViewsShareTheApplicationBlockAndTheReverseTable()
    {
        using var host = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("setest"), new GpuRemoteLayout { ApplicationBytes = 4096 });
        using var gpu = GpuRemoteChannel.Attach(host.Name);
        Assert.True(host.Application != null);
        Assert.Equal(4096, host.ApplicationBytes);
        Assert.Equal(4096, gpu.ApplicationBytes);
        host.Application[100] = 0x5A;
        Assert.Equal(0x5A, gpu.Application[100]);

        // B calls, A serves: the direction the split's video-out questions take.
        using var stop = new ManualResetEventSlim(false);
        var server = new Thread(() =>
        {
            while (!stop.IsSet)
            {
                if (host.ReverseSyncCalls.WaitForRequests(Second / 10))
                {
                    while (host.ReverseSyncCalls.ServeOne(static (opcode, request, response, out status) =>
                    {
                        status = (int)opcode;
                        var value = request[0];
                        response[0] = (byte)(value * 2);
                        return 1;
                    }))
                    {
                    }
                }
            }
        });
        server.Start();
        try
        {
            var response = new byte[4];
            Assert.Equal(SyncCallStatus.Completed, gpu.ReverseSyncCalls.Call(11, [21], response, out var length, out var status, 5 * Second));
            Assert.Equal(1, length);
            Assert.Equal(11, status);
            Assert.Equal(42, response[0]);
        }
        finally
        {
            stop.Set();
            host.ReverseSyncCalls.WakeAll();
            server.Join();
        }
    }

    [MacOSFact]
    public void ASharedCounterWakesItsWaiterAndNeverGoesBack()
    {
        using var host = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("setest"), new GpuRemoteLayout { ApplicationBytes = 4096 });
        using var gpu = GpuRemoteChannel.Attach(host.Name);
        var published = SharedCounter.InApplicationBlock(host, 256);
        var watched = SharedCounter.InApplicationBlock(gpu, 256);

        var reached = false;
        var waiter = new Thread(() => reached = watched.WaitAtLeast(5, 10 * Second, spinNanoseconds: 0));
        waiter.Start();
        Thread.Sleep(30);
        published.Publish(3);
        Thread.Sleep(30);
        Assert.True(waiter.IsAlive);
        published.Publish(7);
        Assert.True(waiter.Join(5_000));
        Assert.True(reached);

        published.Publish(2);
        Assert.Equal(7ul, watched.Value);
        Assert.False(watched.WaitAtLeast(8, Second / 50));
    }

    [MacOSFact]
    public void ACounterWaitEndsSoonAfterThePeerExits()
    {
        using var host = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("setest"), new GpuRemoteLayout { ApplicationBytes = 4096 });
        using var gpu = GpuRemoteChannel.Attach(host.Name);
        var watched = SharedCounter.InApplicationBlock(gpu, 0);
        var result = true;
        var waiter = new Thread(() => result = watched.WaitAtLeast(1, -1, spinNanoseconds: 0));
        waiter.Start();
        Thread.Sleep(30);
        // Timed from the exit mark: a late-starting waiter must not count against the wake.
        var watch = Stopwatch.StartNew();
        gpu.MarkPeerExited();
        Assert.True(waiter.Join(10_000), "the wait did not end after the peer exited");
        Assert.False(result);
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(5), $"the wait ended {watch.Elapsed} after the peer exited");
    }

    [MacOSFact]
    public void ACounterOutsideTheApplicationBlockIsRefused()
    {
        using var host = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("setest"), new GpuRemoteLayout { ApplicationBytes = 256 });
        Assert.Throws<ArgumentOutOfRangeException>(() => SharedCounter.InApplicationBlock(host, 256));
        using var bare = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("setest"));
        Assert.True(bare.Application == null);
        Assert.Throws<ArgumentOutOfRangeException>(() => SharedCounter.InApplicationBlock(bare, 0));
    }

    [MacOSFact]
    public void ServeOneLetsAQuickCallPassASlowOne()
    {
        using var host = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("setest"));
        using var gpu = GpuRemoteChannel.Attach(host.Name);
        using var release = new ManualResetEventSlim(false);
        using var stop = new ManualResetEventSlim(false);
        SyncCallHandler handler = (opcode, request, response, out status) =>
        {
            if (opcode == 2)
            {
                release.Wait(10_000);
            }

            status = 0;
            return 0;
        };
        var servers = Enumerable.Range(0, 2).Select(_ => new Thread(() =>
        {
            while (!stop.IsSet)
            {
                if (gpu.SyncCalls.WaitForRequests(Second / 10))
                {
                    while (gpu.SyncCalls.ServeOne(handler))
                    {
                    }
                }
            }
        })).ToList();
        servers.ForEach(thread => thread.Start());
        try
        {
            var slow = new Thread(() => _ = host.SyncCalls.Call(2, [1], new byte[4], out _, out _, 10 * Second));
            slow.Start();
            Thread.Sleep(30);
            var watch = Stopwatch.StartNew();
            Assert.Equal(SyncCallStatus.Completed, host.SyncCalls.Call(1, [1], new byte[4], out _, out _, 5 * Second));
            Assert.True(watch.Elapsed < TimeSpan.FromSeconds(4), $"the quick call waited {watch.Elapsed}");
            release.Set();
            Assert.True(slow.Join(5_000));
        }
        finally
        {
            release.Set();
            stop.Set();
            gpu.SyncCalls.WakeAll();
            servers.ForEach(thread => thread.Join());
        }
    }

    // The game process ends without a word while a record waits for something only this process finishes, as the first
    // command does for the shader precompile: the record has to hear of it, or the GPU process outlives its game.
    [MacOSTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void AParentThatEndsFreesARecordThatHoldsTheLoop(bool toldBeforeItEnds)
    {
        using var host = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("setest"));
        var hello = GpuPeerInfo.DescribeThisProcess();
        Assert.True(host.Outbound.TryWrite((uint)GpuRemoteMessage.Hello, in hello));
        using var parent = Process.Start(new ProcessStartInfo("/bin/cat") { RedirectStandardInput = true })!;
        using var client = GpuProcessClient.Attach(host.Name, parent.Id, TimeSpan.FromSeconds(5));
        using var gone = new ManualResetEventSlim();
        var service = new HoldingService(gone);
        client.Service = service;
        if (toldBeforeItEnds) client.ParentGone = gone.Set;
        var exitCode = -1;
        var loop = new Thread(() => exitCode = client.Run()) { IsBackground = true };
        loop.Start();
        var message = new ShaderHeaderMessage { CodeAddress = 0x1000, HeaderAddress = 0x2000 };
        Assert.True(host.Outbound.TryWrite((uint)GpuRemoteMessage.ShaderHeader, in message));
        Assert.True(service.Holds.Wait(5_000));

        parent.StandardInput.Close();
        if (!toldBeforeItEnds)
        {
            Assert.True(SpinWait.SpinUntil(() => client.ParentExited, 5_000));
            client.ParentGone = gone.Set;
        }

        Assert.True(loop.Join(10_000), "the message loop still runs without its parent");
        Assert.Equal(GpuProcessClient.ExitHostGone, exitCode);
        Assert.True(client.ParentExited);
    }

    // A record stuck for good, behind a lock whose owner waits for the guest: nothing lets it go, so the process ends itself.
    [MacOSTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void AParentThatEndsEndsAProcessWhoseLoopIsStuck(bool setBeforeItEnds)
    {
        using var host = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("setest"));
        var hello = GpuPeerInfo.DescribeThisProcess();
        Assert.True(host.Outbound.TryWrite((uint)GpuRemoteMessage.Hello, in hello));
        using var parent = Process.Start(new ProcessStartInfo("/bin/cat") { RedirectStandardInput = true })!;
        using var client = GpuProcessClient.Attach(host.Name, parent.Id, TimeSpan.FromSeconds(5));
        using var never = new ManualResetEventSlim();
        using var ended = new ManualResetEventSlim();
        var status = -1;
        client.EndProcess = code =>
        {
            status = code;
            ended.Set();
        };
        var service = new HoldingService(never);
        client.Service = service;
        var deadline = TimeSpan.FromMilliseconds(400);
        if (setBeforeItEnds) client.ParentGoneDeadline = deadline;
        var loop = new Thread(() => client.Run()) { IsBackground = true };
        loop.Start();
        var message = new ShaderHeaderMessage { CodeAddress = 0x1000, HeaderAddress = 0x2000 };
        Assert.True(host.Outbound.TryWrite((uint)GpuRemoteMessage.ShaderHeader, in message));
        Assert.True(service.Holds.Wait(5_000));
        Assert.False(ended.Wait(600), "the deadline ran while the parent was alive");

        var watch = Stopwatch.StartNew();
        parent.StandardInput.Close();
        if (!setBeforeItEnds)
        {
            Assert.True(SpinWait.SpinUntil(() => client.ParentExited, 5_000));
            Assert.False(ended.Wait(200), "no deadline is set yet");
            client.ParentGoneDeadline = deadline;
        }

        Assert.True(ended.Wait(10_000), "the process outlives its parent");
        Assert.True(watch.Elapsed >= deadline, $"ended after {watch.Elapsed}, before the deadline");
        Assert.Equal(GpuProcessClient.ExitHostGone, status);
        never.Set();
        Assert.True(loop.Join(10_000));
    }

    private sealed class HoldingService(ManualResetEventSlim gone) : IGpuHostService
    {
        public ManualResetEventSlim Holds { get; } = new();

        public void HandleRecord(uint type, ReadOnlySpan<byte> payload)
        {
            Holds.Set();
            gone.Wait();
        }

        public int HandleCall(uint opcode, ReadOnlySpan<byte> request, Span<byte> response, out int status)
        {
            status = 0;
            return 0;
        }

        public void Stop()
        {
        }
    }

    [MacOSFact]
    public void TheClientHandsUnknownRecordsAndCallsToItsService()
    {
        using var host = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("setest"));
        var hello = GpuPeerInfo.DescribeThisProcess();
        Assert.True(host.Outbound.TryWrite((uint)GpuRemoteMessage.Hello, in hello));
        using var client = GpuProcessClient.Attach(host.Name, parentProcessId: 0, TimeSpan.FromSeconds(5));
        var service = new RecordingService();
        client.Service = service;
        var exitCode = -1;
        var loop = new Thread(() => exitCode = client.Run());
        loop.Start();

        var message = new ShaderHeaderMessage { CodeAddress = 0x1000, HeaderAddress = 0x2000 };
        Assert.True(host.Outbound.TryWrite((uint)GpuRemoteMessage.ShaderHeader, in message));
        var request = new QueryRequest { Which = 9 };
        var response = new byte[64];
        Assert.Equal(
            SyncCallStatus.Completed,
            host.SyncCalls.Call((uint)GpuRemoteSyncOpcode.Query, GpuSplitWire.Bytes(in request), response, out var length, out var status, 5 * Second));
        Assert.Equal(GpuSplitStatus.Ok, status);
        Assert.Equal(sizeof(QueryResponse), length);
        Assert.Equal(9, GpuSplitWire.Read<QueryResponse>(response).A);

        Assert.True(host.Outbound.TryWrite((uint)GpuRemoteMessage.Shutdown, ReadOnlySpan<byte>.Empty));
        Assert.True(loop.Join(5_000));
        Assert.Equal(GpuProcessClient.ExitClean, exitCode);
        Assert.Equal(new[] { (uint)GpuRemoteMessage.ShaderHeader }, service.Records);
        Assert.Equal(0x2000ul, service.LastHeader);
        Assert.True(service.Stopped);
    }

    [Fact]
    public void SplitPayloadsKeepTheirSizesOnEveryArchitecture()
    {
        // Explicit fields only: a size change here is a protocol change (bump the version).
        Assert.Equal(56, sizeof(VideoOptionsWire));
        Assert.Equal(112, sizeof(SplitStartMessage));
        Assert.Equal(16, sizeof(PssrCaptureRequest));
        // Protocol 25: the region table version beside the send time.
        Assert.Equal(48, sizeof(SubmitCommandStreamMessage));
        Assert.Equal(16, sizeof(SubmitCommandBytesMessage));
        Assert.Equal(40, sizeof(FlipRequestMessage));
        Assert.Equal(40, sizeof(ProtectRequestMessage));
        Assert.Equal(44, sizeof(GamepadOutputMessage));
        Assert.Equal(48, sizeof(DisplayBufferResponse));
        Assert.Equal(64, sizeof(ReserveFlipResponse));
        Assert.Equal(32, sizeof(SpanRequest));
        // Protocol 20: the overlay layer's order and offset; the system UI's records.
        Assert.Equal(56, sizeof(OverlayLayerMessage));
        Assert.Equal(16, sizeof(SystemUiRequestMessage));
        Assert.Equal(32, sizeof(FramePieceMessage));
        Assert.Equal(24, sizeof(SystemMenuPointerMessage));
        Assert.Equal(8, sizeof(OverlaySurfaceMessage));
        // Protocol 21: immersive keyboard and mouse, controller settings; the pad state carries the keyboard profile.
        Assert.Equal(24, sizeof(MouseMotionMessage));
        Assert.Equal(8, sizeof(InputSettingsMessage));
        Assert.Equal(34u, (uint)GpuRemoteMessage.MouseMotion);
        Assert.Equal(35u, (uint)GpuRemoteMessage.InputSettings);
        Assert.Equal(6u, (uint)GpuSplitControl.MouseCapture);
        Assert.Equal(14u, (uint)GpuSplitNotice.ActiveController);
        Assert.Equal(Marshal.OffsetOf<GamepadStateWire>(nameof(GamepadStateWire.BatteryPercent)) + 4,
            Marshal.OffsetOf<GamepadStateWire>(nameof(GamepadStateWire.InputProfile)));
        Assert.Equal(0, sizeof(GamepadStateWire) % 4);
        // Protocol 16: the descriptor snapshots' fixed parts (their tables follow the record).
        Assert.Equal(48, sizeof(ShaderHeaderMessage));
        Assert.Equal(64, sizeof(FusedProgramMessage));
        // Protocol 17: native AGC flips (FindAgcFlip, ReleaseAgcFlip reverse calls).
        Assert.Equal(16, sizeof(FindAgcFlipRequest));
        Assert.Equal(32, sizeof(ReleaseAgcFlipResponse));
        Assert.Equal(14u, (uint)GpuRemoteReverseOpcode.FindAgcFlip);
        Assert.Equal(15u, (uint)GpuRemoteReverseOpcode.ReleaseAgcFlip);
        Assert.True(sizeof(InputMessage) < 512);
    }

    [Fact]
    public void TextPayloadsRoundTripAndRefuseAShortRecord()
    {
        var notice = new VideoOutNoticeMessage { Kind = (uint)GpuSplitNotice.PresentationWindowClosed };
        var payload = GpuSplitWire.WithText(in notice, "Grand Theft Auto V", 8, out var length);
        Assert.Equal(8, length);
        Assert.Equal("Grand Th", GpuSplitWire.TextAfter<VideoOutNoticeMessage>(payload, length));
        Assert.Throws<InvalidDataException>(() => GpuSplitWire.TextAfter<VideoOutNoticeMessage>(payload, length + 1));
    }

    private sealed class RecordingService : IGpuHostService
    {
        public List<uint> Records { get; } = new();

        public ulong LastHeader { get; private set; }

        public bool Stopped { get; private set; }

        public void HandleRecord(uint type, ReadOnlySpan<byte> payload)
        {
            Records.Add(type);
            LastHeader = GpuSplitWire.Read<ShaderHeaderMessage>(payload).HeaderAddress;
        }

        public int HandleCall(uint opcode, ReadOnlySpan<byte> request, Span<byte> response, out int status)
        {
            var query = GpuSplitWire.Read<QueryRequest>(request);
            status = GpuSplitStatus.Ok;
            return GpuSplitWire.Write(response, new QueryResponse { A = query.Which });
        }

        public void Stop() => Stopped = true;
    }
}
