// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.GpuRemote;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Host.MacOS;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Libs.VideoOut.Upscaling;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.GpuSplit.Tests;

/// <summary>
/// The real native GPU host, started by this test as process A starts it, with the probe backend
/// instead of Metal (<c>SHARPEMU_GPU_HOST_BACKEND=probe</c>, SharpEmu.GpuHost's SplitProbeBackend):
/// every split message kind crosses between two processes, over a guest memory the host maps
/// through Mach and its own replica.
/// </summary>
[Collection(SplitCollection.Name)]
public sealed unsafe class SplitCrossProcessTests(ITestOutputHelper output)
{
    private const GuestPageProtection ReadWrite = GuestPageProtection.Read | GuestPageProtection.Write;
    private const uint ProbeQueue = 0xEE;
    // SplitProbeBackend.StallReleaseOffset: the probe's compile lasts until this word is set.
    private const ulong ProbeStallRelease = 0x8000;
    private const ulong Marker = 0x5052_4F42_4553_504C;

    [MacOSTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void EveryMessageKindCrossesToTheNativeGpuHostAndBack(bool pro)
    {
        using var guest = new SharedGuestMemory(chunked: true);
        var server = MacOSHost.ServeGuestMemory(guest.Export, guest.Table.Region, out var service);
        var space = new RecordingGuestSpace();
        var side = new RecordingGuestSide();
        using var memory = new GuestGpuMemory(space);
        GpuProcessHost process;
        var previous = Environment.GetEnvironmentVariable("SHARPEMU_GPU_HOST_BACKEND");
        var previousCapture = Environment.GetEnvironmentVariable("SHARPEMU_PSSR_CAPTURE");
        try
        {
            Environment.SetEnvironmentVariable("SHARPEMU_GPU_HOST_BACKEND", "probe");
            // The GPU process inherits it; it captures only as a Pro or with PS5-mode upscaling, which the start record tells it.
            Environment.SetEnvironmentVariable("SHARPEMU_PSSR_CAPTURE", "1");
            process = GpuProcessHost.Start(new GpuProcessHostOptions { Layout = SplitSharedState.Layout });
        }
        finally
        {
            Environment.SetEnvironmentVariable("SHARPEMU_GPU_HOST_BACKEND", previous);
            Environment.SetEnvironmentVariable("SHARPEMU_PSSR_CAPTURE", previousCapture);
        }

        var session = new SplitGpuSession(process.Channel, process.SyncRoot, memory, guest.Table, side, process, server);
        var wasPro = SharpEmu.Libs.Kernel.ConsoleHardware.IsPro;
        try
        {
            SharpEmu.Libs.Kernel.ConsoleHardware.Configure(pro);
            if (!pro)
            {
                SuperResolutionSettings.Adopt(SuperResolutionQuality.Dlaa, new SuperResolutionPlan(1280, 720, 1920, 1080));
            }

            session.Begin(service, new HostVideoOptions(), "PPSA09999", installGlobals: false);
            output.WriteLine($"GPU host {process.Peer} up in {process.StartupTime.TotalMilliseconds:F0} ms");

            var address = guest.Address;
            memory.Register(address, SharedGuestMemory.ViewBytes, ReadWrite);
            *guest.Pointer(0) = Marker;
            session.SendShaderHeader(0x100, SplitInProcessTests.TestSnapshot(0x200, fill: 0x5A));
            session.SendFusedProgram(0x300, 0x400, 0x500, 0x600, new SharpEmu.ShaderCompiler.FusedProgramDescriptor(0x40, 0x80, 12, 0x700, [0x10u, 0xAAu]));

            // The probe: a watch, every video-out question, a flip, an interrupt, a key, a read.
            var backend = session.Backend;
            var probed = Stopwatch.GetTimestamp();
            backend.SubmitCommandStream(null!, ProbeQueue, address, dwordCount: 9, submissionId: 11, null);
            Wait.Until(() => side.Notices.Any(notice => notice.Kind == GpuSplitNotice.SelectedGpuName), "the probe's report", 30_000);
            var report = side.Notices.First(notice => notice.Kind == GpuSplitNotice.SelectedGpuName).Text;
            output.WriteLine(report);
            Assert.Contains("result=0 request=77 done=True present=True next=105 buffer=True:0x5000 events=2", report);
            Assert.Contains("title=SharpEmu · test window", report);
            Assert.Contains($"read=0x{Marker:X}", report);

            // Protocol 12: the console model reached the GPU process (and with it PSSR capture), the screen's refresh
            // rate came back as a notice, and the probe's compile wait is in the shared block until it ends.
            // Protocol 25: so did the PS5-mode upscaling quality and plan, which turn capture on without a Pro.
            Assert.Contains(pro ? "pro=True capture=True upscaling=:x->x" : "pro=False capture=True upscaling=Dlaa:1280x720->1920x1080", report);
            Assert.True(session.SharedState.Read().Active > 0, "the probe's compile wait is published while it lasts");
            // Protocol 23: the same compile is the native process's progress, on this process's clock, for the stall
            // watchdog here; once it is over, the date of its end stands.
            Wait.Until(() => session.SharedState.ReadGpuProgress().Compiles > 0, "the probe's compile as GPU progress");
            Assert.InRange(session.SharedState.ReadGpuProgress().CompilingSince, probed, Stopwatch.GetTimestamp());
            // Only a wait of at least 50 ms leaves the date of its end (HostCompileStall.Shared's minimumWait), and a quick
            // probe is here before that.
            output.WriteLine($"the probe's compile wait has lasted {ProbeWait().TotalMilliseconds:F1} ms");
            Wait.Until(() => ProbeWait() > TimeSpan.FromMilliseconds(100), "a compile wait long enough to count");
            *guest.Pointer(ProbeStallRelease) = 1;
            Wait.Until(() => side.Notices.Contains((GpuSplitNotice.DisplayRefreshRate, "120")), "the refresh-rate notice");
            Wait.Until(() => session.SharedState.Read() is { Active: 0, LastEnd: not 0 }, "the end of the probe's compile wait");
            Wait.Until(() => session.SharedState.ReadGpuProgress() is { Compiles: 0 } done && done.LastWork > probed, "the end of it as GPU progress");
            Assert.True(session.SharedState.ReadGpuProgress().LastWork <= Stopwatch.GetTimestamp());
            Assert.True(session.Backend.ReportStall());

            TimeSpan ProbeWait() => Stopwatch.GetElapsedTime(session.SharedState.Read().JoinedStart);

            // The guest's PSSR capture calls are answered by the GPU process, which keeps the capture.
            Assert.Equal(0, PssrCapture(session, GpuSplitPssrCapture.Request, contextId: 7, frames: 4));
            Assert.Equal(1, PssrCapture(session, GpuSplitPssrCapture.InProgress, contextId: 7));
            Assert.Equal(0, PssrCapture(session, GpuSplitPssrCapture.InProgress, contextId: 8));
            Assert.Equal((long)(int)OrbisGen2Result.ORBIS_GEN2_ERROR_BUSY,
                PssrCapture(session, GpuSplitPssrCapture.Request, contextId: 8, frames: 1));
            Assert.Contains("reserve 1 0 1 11", side.Calls);
            // Protocol 13, a posted flip across the boundary: A records the id before the reservation that names
            // it, counts the buffer as flipped in between, and the reservation takes exactly that id.
            var calls = side.Calls.ToArray();
            var allocation = Array.FindIndex(calls, call => call.StartsWith("allocate 1 1 ", StringComparison.Ordinal));
            Assert.True(allocation >= 0, string.Join(" | ", calls));
            var allocatedId = calls[allocation]["allocate 1 1 ".Length..];
            var reservation = Array.IndexOf(calls, $"reserve 1 1 1 12 id={allocatedId}");
            Assert.True(reservation > allocation, string.Join(" | ", calls));
            Assert.Contains($"allocated={allocatedId} held_done=False posted=0 posted_request={allocatedId} released_done=True", report);
            Assert.Contains((GpuSplitFlipEvent.Presented, 77UL), side.FlipEvents);
            // Protocol 17, a native AGC flip: the native host finds and releases the recorded flip in A, and its display
            // waits read the hold A published through its own mapping of the region.
            Assert.Contains("agc_safe_before=True agc_found=341 agc_released=True:1/2/3/4660 agc_order=5 agc_held=True agc_older_safe=True", report);
            Assert.Contains("find-agc 0x08000055 0x7000", side.Calls);
            Assert.Contains("release-agc 341", side.Calls);
            // Protocol 19: the native host's clock hold held this process's clock once, and gave it back.
            Assert.Equal([true, false], side.ClockHolds);
            Assert.Contains((9, 3u), side.Interrupts);
            Wait.Until(() => side.Inputs.Any(keys => keys.Contains(42)), "the probe's key");

            // The probe's watch: applied here, and in the summary, so managed writes cross.
            Assert.Equal(GuestPageProtection.Read, space.Last(address).Access);
            Assert.True(memory.MarkCpuWrite(address, 8));
            memory.MarkCpuWriteLanded(address, 8);
            Assert.False(session.ImageStore.MarkCpuWrite(address, 8));

            // Export flips: an odd request id is refused, an even one taken.
            Assert.True(backend.TrySubmitGuestImage(1, 0, address, 64, 64, 64, flipRequestId: 13));
            Assert.True(backend.TrySubmitGuestImage(1, 0, address, 64, 64, 64, flipRequestId: 14));
            Wait.Until(() => side.FlipEvents.Contains((GpuSplitFlipEvent.Refused, 13UL)), "the refused flip");

            // Control calls, a host frame in pieces, window options, gamepad output.
            backend.EnsureStarted(1920, 1080);
            backend.HideSplashScreen();
            backend.CountShaderCompilation();
            backend.Submit(new byte[640 * 480 * 4], 640, 480);
            session.SendVideoOptions(new HostVideoOptions { Width = 1280, Height = 720 });
            new SplitGamepadOutput(session.Writer).SetRumble(1, 2);
            backend.SubmitCommandStream(null!, 0, address, 4, 12, null);

            // The frame boundary waits for all of it; the counters say what arrived.
            Assert.Equal(IdleOutcome.Completed, backend.SubmitDone(null!));
            Assert.Equal((2L, 3.0, 2L, 1L), backend.ReadAndResetPerfCounters());

            // A mapping change parks the host's worker, and an unregistration crosses inside it.
            memory.RunMappingChange(() => memory.Unregister(address + SharedGuestMemory.Chunk, SharedGuestMemory.Chunk));
            Assert.False(memory.Covers(address + SharedGuestMemory.Chunk, 8));
            var ran = false;
            backend.RunAfterPendingCommandStreams(() => ran = true);
            Assert.True(ran);
            Assert.True(memory.NoteProtected(address, 0x1000, GuestPageProtection.Read));
            Assert.False(backend.QueryHdrOutputSupport());
            Assert.Equal(0, session.ProtectCounts.Skipped);
        }
        finally
        {
            SharpEmu.Libs.Kernel.ConsoleHardware.Configure(wasPro);
            SuperResolutionSettings.Adopt(null, null);
            session.Dispose();
        }

        Assert.True(process.HasExited);
        Assert.Equal(GpuProcessClient.ExitClean, process.ExitCode);
        Assert.Equal([true, false], side.AgcStates);
    }

    private static long PssrCapture(SplitGpuSession session, GpuSplitPssrCapture kind, uint contextId, int frames = 0)
    {
        Assert.True(session.Call(GpuRemoteSyncOpcode.PssrCapture,
            new PssrCaptureRequest { Kind = (uint)kind, ContextId = contextId, Frames = (uint)frames },
            out ValueResponse response, SplitGpuSession.CallNanoseconds));
        return response.Value;
    }
}
