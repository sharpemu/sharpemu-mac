// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.GpuRemote;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Host.MacOS;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.GpuSplit.Tests;

/// <summary>
/// The frame trace (SHARPEMU_FRAME_TRACE) in two real processes: the native GPU host takes the live switch from the control
/// file, and its records name the same transport records, on the same clock, as this process's.
/// </summary>
[Collection(SplitCollection.Name)]
public sealed unsafe class SplitFrameTraceTests(ITestOutputHelper output)
{
    private const uint ProbeQueue = 0xEE;
    private const ulong ProbeStallRelease = 0x8000;

    [MacOSFact]
    public void BothProcessesNumberAndTimeTheSameTransportRecords()
    {
        var folder = Path.Combine(Path.GetTempPath(), "sharpemu-frame-trace-" + Guid.NewGuid().ToString("N"));
        var traces = Path.Combine(folder, "frame-trace");
        var control = Path.Combine(folder, "control.txt");
        Directory.CreateDirectory(folder);
        File.WriteAllText(control, "# live\n");
        var settings = new (string Name, string Value)[]
        {
            ("SHARPEMU_GPU_HOST_BACKEND", "probe"), ("SHARPEMU_LOG_DIR", folder), (LiveAb.ControlVariable, control), (LiveAb.EpochVariable, "7"),
        };
        var previous = settings.Select(setting => (setting.Name, Value: Environment.GetEnvironmentVariable(setting.Name))).ToArray();
        try
        {
            foreach (var (name, value) in settings) Environment.SetEnvironmentVariable(name, value);
            var log = new StringWriter();
            Exchange(control, traces, log);
            var guest = FrameTraceFile.Read(Path.Combine(traces, "frametrace-7-1-guest.bin"));
            var host = FrameTraceFile.Read(Path.Combine(traces, "frametrace-7-1-gpuhost.bin"));
            output.WriteLine(log.ToString());
            Assert.NotEqual(guest.Header.GetProperty("pid").GetInt32(), host.Header.GetProperty("pid").GetInt32());
            foreach (var file in new[] { guest, host })
            {
                output.WriteLine(file.Header.GetProperty("process").GetString() + ": " +
                    string.Join(", ", file.Records.GroupBy(record => record.Kind).Select(group => $"{group.Key} {group.Count()}")));
            }

            // Twenty submissions after the probe's; the probe answers with its notices and asks its video-out questions as calls.
            AssertSameRecords("guest -> gpuhost", guest, host, least: 21);
            AssertSameRecords("gpuhost -> guest", host, guest, least: 2);
            var calls = host.Of(FrameTraceKind.Call).ToArray();
            var answers = guest.Of(FrameTraceKind.Serve).ToArray();
            Assert.True(answers.Length >= 10, $"{answers.Length} calls answered");
            Assert.All(answers, answer => Assert.Contains(calls, call => call.A == answer.A && call.Start <= answer.Start && call.End >= answer.Start));
        }
        finally
        {
            FrameTrace.Stop();
            FrameTrace.WaitWritten(TimeSpan.FromSeconds(30));
            foreach (var (name, value) in previous) Environment.SetEnvironmentVariable(name, value);
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void Exchange(string control, string traces, StringWriter log)
    {
        using var guest = new SharedGuestMemory(chunked: true);
        var server = MacOSHost.ServeGuestMemory(guest.Export, guest.Table.Region, out var service);
        var side = new RecordingGuestSide();
        using var memory = new GuestGpuMemory(new RecordingGuestSpace());
        var process = GpuProcessHost.Start(new GpuProcessHostOptions { Layout = SplitSharedState.Layout });
        using var session = new SplitGpuSession(process.Channel, process.SyncRoot, memory, guest.Table, side, process, server);
        session.Begin(service, new HostVideoOptions(), "PPSA09999", installGlobals: false);
        var address = guest.Address;
        memory.Register(address, SharedGuestMemory.ViewBytes, GuestPageProtection.Read | GuestPageProtection.Write);

        // Records crossed before the captures begin, so the numbers do not start at 1 in them.
        File.AppendAllText(control, $"set {FrameTrace.Variable}=1000\n");
        Assert.True(FrameTrace.Start(1000, "guest", 16 << 20, traces, log), log.ToString());
        // The host reads its control file every 100 ms.
        Thread.Sleep(400);
        session.Backend.SubmitCommandStream(null!, ProbeQueue, address, dwordCount: 9, submissionId: 11, null);
        *guest.Pointer(ProbeStallRelease) = 1;
        Wait.Until(() => side.Notices.Any(notice => notice.Kind == GpuSplitNotice.SelectedGpuName), "the probe's report, its last notice", 30_000);
        for (ulong submission = 12; submission < 32; submission++)
        {
            session.Backend.SubmitCommandStream(null!, 0, address, 4, submission, null);
        }

        _ = session.Backend.SubmitDone(null!);
        File.AppendAllText(control, $"set {FrameTrace.Variable}=0\n");
        FrameTrace.Stop();
        Assert.True(FrameTrace.WaitWritten(TimeSpan.FromSeconds(30)));
        Wait.Until(() => IsWhole(Path.Combine(traces, "frametrace-7-1-gpuhost.bin")), "the GPU host's file", 30_000);
    }

    private static bool IsWhole(string path)
    {
        try
        {
            return File.Exists(path) && FrameTraceFile.Read(path).Threads.Count > 0;
        }
        catch (Exception exception) when (exception is IOException or InvalidDataException or ArgumentException or System.Text.Json.JsonException)
        {
            return false;
        }
    }

    private void AssertSameRecords(string direction, FrameTraceFile from, FrameTraceFile to, int least)
    {
        var sends = from.Of(FrameTraceKind.Send).ToDictionary(record => record.A);
        Assert.NotEmpty(sends);
        // One sent before the sender's capture began can be taken in the other's.
        var takes = to.Of(FrameTraceKind.Receive).Where(record => record.A >= sends.Keys.Min()).ToArray();
        Assert.True(takes.Length >= least, $"{direction}: {takes.Length} records on both sides");
        Assert.All(takes, take => Assert.Contains(take.A, sends.Keys));
        foreach (var take in takes)
        {
            var send = sends[take.A];
            Assert.True(send.Sub == 0 || send.Sub == take.Sub, $"{direction}: record {take.A} went as type {send.Sub} and came as {take.Sub}");
            Assert.True(take.Start >= send.Start, $"{direction}: record {take.A} was taken {send.Start - take.Start} ns before it was sent");
        }

        Assert.Contains(takes, take => sends[take.A].Sub != 0);
        output.WriteLine($"{direction}: {takes.Length} records, numbers {takes.Min(take => take.A)} to {takes.Max(take => take.A)}, taken " +
            $"{takes.Min(take => take.Start - sends[take.A].Start) / 1000.0:F1} us after their sending began, at the least");
    }
}
