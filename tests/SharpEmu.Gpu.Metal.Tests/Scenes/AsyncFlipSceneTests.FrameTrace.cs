// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Diagnostics;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The frame trace (SHARPEMU_FRAME_TRACE) of a small stream of drawn and flipped frames: every link from the command stream to
/// the completion handler is in the file, its times agree across the threads and with the GPU's own clock, and
/// scripts/macos/frametrace.py reads a critical path and a replay out of it.
/// </summary>
public sealed partial class AsyncFlipSceneTests
{
    private const int TracedFrames = 6;

    [Fact]
    public void AFrameTraceHoldsTheChainFromTheStreamToTheGpu()
    {
        var folder = Path.Combine(Path.GetTempPath(), "sharpemu-frame-trace-" + Guid.NewGuid().ToString("N"));
        using var session = Open(asyncFlip: true);
        if (session is null) return;
        var state = new SceneState(Side, Side).ColorTarget(0, session.Display, Side, Side, format: 10, tileMode: 27);
        var pm4 = new ScenePm4();
        for (var frame = 0; frame <= TracedFrames + 2; frame++)
        {
            var (r, g, b) = Shade(frame);
            session.Rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, r / 255f, g / 255f, b / 255f));
            if (frame < TracedFrames + 2) Flip(pm4, 0, frame + 1);
        }

        var log = new StringWriter();
        try
        {
            Assert.True(FrameTrace.Start(TracedFrames, "gpuhost", 16 << 20, folder, log), log.ToString());
            session.Rig.Submit(pm4);
            Assert.False(FrameTrace.On, "the flips did not end the capture");
            Assert.True(FrameTrace.WaitWritten(TimeSpan.FromSeconds(30)));
            Assert.Empty(session.Rig.Fatals);
            var file = FrameTraceFile.Read(Assert.Single(Directory.GetFiles(folder)));
            Output.WriteLine(log.ToString());
            Output.WriteLine(string.Join(", ", file.Records.GroupBy(record => record.Kind).Select(group => $"{group.Key} {group.Count()}")));

            Assert.Equal(0, file.Header.GetProperty("dropped").GetInt64());
            Assert.Equal(TracedFrames + 1, file.Of(FrameTraceKind.WorkerFlip).Count());
            Assert.NotEmpty(file.Of(FrameTraceKind.Queued));
            Assert.Contains(file.Of(FrameTraceKind.Work), record => record.Sub == 2);

            // Every queued item ran after it was queued; positions of both sides are the same numbers.
            var work = file.Of(FrameTraceKind.Work).ToArray();
            foreach (var queued in file.Of(FrameTraceKind.Queued))
            {
                var ran = work.FirstOrDefault(record => record.A <= queued.A && queued.A < record.A + record.D);
                if (ran.D != 0) Assert.True(ran.End >= queued.Start, $"item {queued.A} ran before it was queued");
            }

            // A serial's own order, over three clocks: the worker's Stopwatch, Metal's GPU times, the handler's Stopwatch.
            var commits = file.Of(FrameTraceKind.Commit).ToDictionary(record => record.A);
            var handlers = file.Of(FrameTraceKind.Handler).ToDictionary(record => record.A);
            var compared = 0;
            foreach (var gpu in file.Of(FrameTraceKind.Gpu))
            {
                if (!commits.TryGetValue(gpu.A, out var commit) || !handlers.TryGetValue(gpu.A, out var handler)) continue;
                Assert.True(commit.Start <= gpu.Start && gpu.Start < gpu.End && gpu.End <= handler.Start,
                    $"serial {gpu.A}: commit {commit.Start} to {commit.End}, GPU {gpu.Start} to {gpu.End}, handler {handler.Start}");
                Assert.NotEmpty(file.Text(commit.B));
                compared++;
            }

            Assert.True(compared > 0, "no serial has its commit, its GPU time and its handler");
            RunTheScript(folder);
        }
        finally
        {
            FrameTrace.Stop();
            FrameTrace.WaitWritten(TimeSpan.FromSeconds(30));
            if (Directory.Exists(folder)) Directory.Delete(folder, recursive: true);
        }
    }

    private void RunTheScript(string folder)
    {
        var root = new DirectoryInfo(AppContext.BaseDirectory);
        while (root is not null && !File.Exists(Path.Combine(root.FullName, "SharpEmu.slnx"))) root = root.Parent;
        Assert.NotNull(root);
        var start = new ProcessStartInfo("/usr/bin/env") { RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (var argument in new[] { "python3", Path.Combine(root.FullName, "scripts", "macos", "frametrace.py"), folder })
        {
            start.ArgumentList.Add(argument);
        }

        using var process = Process.Start(start)!;
        var error = process.StandardError.ReadToEndAsync();
        var text = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        Output.WriteLine(text);
        Assert.True(process.ExitCode == 0, error.Result);
        Assert.Contains($"{TracedFrames} frames, mean ", text);
        Assert.Contains("Replay with nothing changed: ", text);
        Assert.DoesNotContain("WRONG", text);
        Assert.DoesNotContain("TOO FAR OFF", text);
    }
}
