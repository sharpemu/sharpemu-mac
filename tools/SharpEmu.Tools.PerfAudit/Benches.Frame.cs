// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO.Hashing;
using System.Text;
using System.Text.RegularExpressions;
using SharpEmu.Gpu.Metal.Tests.Scenes;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.PerfAudit;

/// <summary>
/// Whole synthetic frames (<see cref="SyntheticFrames"/>) through the whole path, threaded as in a title: a guest thread
/// writes and submits, the command stream thread parses, the resolvers plan, the worker's own loop records into Metal, the
/// GPU runs it, the flip copies the picture, and the guest waits for labels the GPU wrote. Per frame: what each thread used,
/// how long who waited, what the GPU did, and a hash of the picture. Two arms alternate in windows of one process
/// (A B B A), each started from a drained pipeline, so a drift of the machine falls on both.
/// <code>frame --shape=ds|open [--ab=SWITCH=a,b] [--seconds=40] [--frames=12] [--inflight=2] [--edge=512]</code>
/// Without --ab both arms are the same: what then differs is the noise.
/// </summary>
internal static class FrameBenches
{
    private sealed class Worker : IDisposable
    {
        private readonly SceneRig _rig;
        private readonly HostHelperThread _thread;
        private readonly ConcurrentQueue<Action> _asked = new();
        private volatile bool _stop;
        private long _parked;

        public Exception? Failure { get; private set; }

        public double ParkedMilliseconds => Interlocked.Read(ref _parked) * 1000.0 / Stopwatch.Frequency;

        public Worker(SceneRig rig)
        {
            _rig = rig;
            _thread = HostHelperThread.Start("SharpEmu Metal v2 GPU worker", 16 * 1024 * 1024, Run, HostThreadQos.UserInteractive);
        }

        private void Run()
        {
            try
            {
                _rig.Relay.BindCurrentThread();
                // The scheduling class the presenter gives its worker.
                using var frameThread = HostFrameThreads.Enter("SharpEmu Metal v2 GPU worker");
                while (!_stop)
                {
                    while (_asked.TryDequeue(out var action)) action();
                    if (!MetalV2Presenter.RunWorkerStep(_rig.Host, _rig.Relay)) continue;
                    var started = Stopwatch.GetTimestamp();
                    _rig.Host.WaitForCommandThreadWork(CommandStreamQueue.AllBlockedRetryMilliseconds);
                    Interlocked.Add(ref _parked, Stopwatch.GetTimestamp() - started);
                }
            }
            catch (Exception exception)
            {
                Failure = exception;
                _rig.Host.CommandStream.Fail(exception);
            }
        }

        /// <summary>Runs the action on the worker, between two of its passes, and waits for it.</summary>
        public void Ask(Action action)
        {
            using var done = new ManualResetEventSlim();
            _asked.Enqueue(() =>
            {
                try { action(); }
                finally { done.Set(); }
            });
            while (!done.Wait(100))
            {
                if (Failure is not null) throw new InvalidOperationException("The worker stopped.", Failure);
            }
        }

        public void Dispose()
        {
            _stop = true;
            _thread.Join(TimeSpan.FromSeconds(30));
            _rig.Relay.BindCurrentThread();
        }
    }

    // The host's counter lines are read, not shown; everything else passes.
    private sealed class CounterReader(TextWriter behind) : TextWriter
    {
        private readonly StringBuilder _lines = new();

        public override Encoding Encoding => behind.Encoding;

        public override void Write(char value) => behind.Write(value);

        public override void WriteLine(string? value)
        {
            if (value?.StartsWith("[METAL-V2][PERF]", StringComparison.Ordinal) == true ||
                value?.StartsWith("[METAL-V2][WAITS]", StringComparison.Ordinal) == true)
            {
                lock (_lines) _lines.AppendLine(value);
            }
            else
            {
                behind.WriteLine(value);
            }
        }

        public string Take()
        {
            lock (_lines)
            {
                var taken = _lines.ToString();
                _lines.Clear();
                return taken;
            }
        }
    }

    private static readonly string[] Counters = ["draws", "passes", "compute_encoders", "encoder_barriers", "label_barriers", "flushes"];

    // How the program resolver answered its jobs, for comparison with a title's counters: a graphics job is a delta of the one
    // before it, an earlier plan as it stands, one whose words changed, one of a known shape, or new.
    private static readonly (string Name, string Pattern)[] Resolves =
    [
        ("resolves: delta", @"resolve_delta=\(mode=\w+,marked=\d+,taken=(\d+)"),
        ("resolves: memo", @"resolve_memo=\(mode=\w+,hits=(\d+)"),
        ("resolves: memo, other words", @"words_rebuilt=(\d+)"),
        ("resolves: shape", @"resolve_shapes=\(taken=(\d+)"),
        ("resolves: memo missed, new", @"miss_by=\(new=(\d+)"),
        ("resolves: dispatches", @"dispatch_jobs=(\d+)"),
    ];

    private static double Sum(string lines, string counter) =>
        Regex.Matches(lines, $@"(?<![\w.]){counter}=(-?\d+(?:\.\d+)?)").Sum(match => double.Parse(match.Groups[1].Value, CultureInfo.InvariantCulture));

    public static void Run(string[] args)
    {
        string Setting(string name, string fallback) => args.FirstOrDefault(argument => argument.StartsWith($"--{name}=", StringComparison.Ordinal))?[(name.Length + 3)..] ?? fallback;
        var shapeName = Setting("shape", "ds");
        var shape = SyntheticFrames.Shapes.FirstOrDefault(one => one.Name == shapeName) ?? throw new ArgumentException($"--shape={shapeName}: ds or open.");
        var seconds = double.Parse(Setting("seconds", "40"), CultureInfo.InvariantCulture);
        var frames = int.Parse(Setting("frames", "12"), CultureInfo.InvariantCulture);
        var inflight = int.Parse(Setting("inflight", "2"), CultureInfo.InvariantCulture);
        if (inflight is < 1 or > 2) throw new ArgumentException("--inflight: 1 or 2.");
        var edge = uint.Parse(Setting("edge", "512"), CultureInfo.InvariantCulture);
        LiveSwitch? live = null;
        int[] values = [0, 0];
        if (Setting("ab", "") is { Length: > 0 } ab)
        {
            var parts = ab.Split('=', 2);
            live = LiveSwitches.Find(parts[0]) ?? throw new ArgumentException(LiveSwitches.Refusal(parts[0]));
            values = [.. (parts.Length == 2 ? parts[1] : "").Split(',').Select(text =>
                live.Parse(text) ?? throw new ArgumentException($"--ab={ab}: {live.Name} takes {live.Allowed}."))];
            if (values.Length != 2) throw new ArgumentException($"--ab={ab}: two values, a comma between them.");
        }

        // Read once, by the scene memory's first use.
        Environment.SetEnvironmentVariable("SHARPEMU_SCENE_MEMORY_MB", "1024");
        var counters = new CounterReader(Console.Error);
        Console.SetError(counters);
        Exception? failure = null;
        // The guest's thread, of a class of its own as a title's.
        var guest = HostHelperThread.Start("guest", 16 * 1024 * 1024, () =>
        {
            try { Measure(shape, live, values, seconds, frames, inflight, edge, counters); }
            catch (Exception exception) { failure = exception; }
        }, HostThreadQos.UserInteractive);
        guest.Join(TimeSpan.FromSeconds((seconds * 2) + 180));
        if (failure is not null) throw new InvalidOperationException("The frame bench failed.", failure);
    }

    private static void Measure(SyntheticFrames.Shape shape, LiveSwitch? live, int[] values, double seconds, int frames, int inflight, uint edge,
        CounterReader counters)
    {
        var device = SharpEmu.Gpu.Metal.MetalNative.MTLCreateSystemDefaultDevice();
        var previousBridge = VideoOutBackendServices.Bridge;
        using var rig = new SceneRig(device);
        var built = Stopwatch.StartNew();
        var scene = new SyntheticFrames(rig, shape, edge);
        VideoOutBackendServices.Bridge = new RecordedVideoOut(scene.Display, scene.DisplaySide);
        Console.WriteLine($"{shape.Name}: {shape.Draws} draws, {shape.Dispatches} dispatches, {shape.ComputeEncoders} compute groups, " +
            $"{scene.Streams[0].Length} submissions, {scene.Streams[0].Sum(submission => submission.Length) * 4 / 1024} KB of commands; built in {built.ElapsedMilliseconds} ms");
        var gpu = new List<(double Opened, double Committed, double Start, double End)>();
        rig.Host.GpuTimesSampled = (opened, committed, start, end) => gpu.Add((opened, committed, start, end));
        var worker = new Worker(rig);
        try
        {
            var number = 0u;
            var submissionId = 1000UL;
            var guestWait = 0L;
            var guestUse = default((ulong Instructions, ulong Cycles));
            var submitted = new List<double>();
            var labelLatency = new List<double>();

            void WaitFor(ulong label, uint value)
            {
                var started = Stopwatch.GetTimestamp();
                Span<byte> word = stackalloc byte[4];
                var spins = 0;
                while (true)
                {
                    if (!rig.Memory.TryRead(label, word)) throw new InvalidOperationException("The label is not mapped.");
                    if (unchecked((int)(BitConverter.ToUInt32(word) - value)) >= 0) break;
                    if (worker.Failure is { } stopped) throw new InvalidOperationException("The worker stopped.", stopped);
                    if (rig.Fatals.Count != 0) throw new InvalidOperationException(rig.Fatals[0]);
                    if (Stopwatch.GetElapsedTime(started).TotalSeconds > 60) throw new TimeoutException($"Label 0x{label:X} never became {value}.");
                    if (++spins < 64) Thread.SpinWait(32);
                    else Thread.Sleep(0);
                }

                guestWait += Stopwatch.GetTimestamp() - started;
            }

            void Frame()
            {
                number++;
                var variant = (int)(number % SyntheticFrames.Variants);
                if (number > inflight)
                {
                    var before = number - (uint)inflight;
                    WaitFor(scene.Streams[before % SyntheticFrames.Variants][^1].Label, before);
                }

                var used = ThreadCounts.Now();
                void Pause()
                {
                    var now = ThreadCounts.Now();
                    guestUse = (guestUse.Instructions + now.Instructions - used.Instructions, guestUse.Cycles + now.Cycles - used.Cycles);
                }

                scene.WriteFrame(variant, number);
                submitted.Add(Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency);
                foreach (var submission in scene.Streams[variant])
                {
                    var at = Stopwatch.GetTimestamp();
                    rig.Host.CommandStream.EnqueueGraphics(submission.Address, submission.Length, submissionId++, null);
                    rig.Host.CommandStream.Wake();
                    if (!submission.Waited) continue;
                    Pause();
                    WaitFor(submission.Label, number);
                    labelLatency.Add(Stopwatch.GetElapsedTime(at).TotalMilliseconds);
                    used = ThreadCounts.Now();
                }

                Pause();
            }

            void Drain() => WaitFor(scene.Streams[number % SyntheticFrames.Variants][^1].Label, number);

            var clock = Stopwatch.StartNew();
            for (var warm = 0; warm < 6 || clock.Elapsed.TotalSeconds < Math.Min(seconds / 4, 12); warm++) Frame();
            Drain();
            Console.WriteLine($"{number} frames to warm up in {clock.Elapsed.TotalSeconds:F1} s");

            var windows = new List<(int Arm, Dictionary<string, double> Values, string Picture)>();
            clock.Restart();
            // The first window is not kept: code is still being compiled again for speed, and caches still fill, after the first frames.
            for (var window = -1; window < 4 || window % 4 != 0 || clock.Elapsed.TotalSeconds < seconds; window++)
            {
                if (window == 0) clock.Restart();
                var arm = (window % 4) is 1 or 2 ? 1 : 0;
                if (live is not null) worker.Ask(() => live.SetNow(values[arm]));
                for (var settle = 0; settle < 2; settle++) Frame();
                Drain();
                worker.Ask(() => rig.Host.ReportCounters(now: true));
                _ = counters.Take();
                worker.Ask(gpu.Clear);
                submitted.Clear();
                labelLatency.Clear();
                (guestWait, guestUse) = (0, default);
                var threads = ProcessThreads.Sample();
                var parked = worker.ParkedMilliseconds;
                var (bytes, collections) = (GC.GetTotalAllocatedBytes(), GC.CollectionCount(0));
                var paused = GC.GetTotalPauseDuration();
                var started = Stopwatch.GetTimestamp();
                for (var frame = 0; frame < frames; frame++) Frame();
                Drain();
                var elapsed = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
                var result = new Dictionary<string, double> { ["frame ms"] = elapsed / frames };
                var after = ProcessThreads.Sample();
                foreach (var group in after.Select(thread => (Name: Group(thread.Value.Name),
                             Use: thread.Value.Use - (threads.TryGetValue(thread.Key, out var was) ? was.Use : default)))
                             .GroupBy(thread => thread.Name))
                {
                    var use = group.Aggregate(default(ProcessThreads.Use), (all, thread) => all + thread.Use);
                    if (group.Key == "guest") use = use with { Instructions = guestUse.Instructions, Cycles = guestUse.Cycles };
                    result[$"{group.Key}: cpu ms"] = use.Milliseconds / frames;
                    result[$"{group.Key}: M instructions"] = use.Instructions / 1e6 / frames;
                }

                result["guest waits ms"] = guestWait * 1000.0 / Stopwatch.Frequency / frames;
                result["worker parked ms"] = (worker.ParkedMilliseconds - parked) / frames;
                result["allocated KB"] = (GC.GetTotalAllocatedBytes() - bytes) / 1024.0 / frames;
                result["gc pause ms"] = (GC.GetTotalPauseDuration() - paused).TotalMilliseconds / frames;
                result["gen0 collections"] = (GC.CollectionCount(0) - collections) / (double)frames;
                worker.Ask(() => rig.Host.ReportCounters(now: true));
                var lines = counters.Take();
                foreach (var counter in Counters) result[counter] = Sum(lines, counter) / frames;
                foreach (var (name, pattern) in Resolves)
                    result[name] = Regex.Matches(lines, pattern).Sum(match => double.Parse(match.Groups[1].Value, CultureInfo.InvariantCulture)) / frames;
                (double Opened, double Committed, double Start, double End)[] buffers = [];
                worker.Ask(() => buffers = [.. gpu.OrderBy(buffer => buffer.Start)]);
                Gpu(result, buffers, submitted, frames);
                if (labelLatency.Count != 0) result["submit to label ms"] = Median(labelLatency);
                var picture = "";
                worker.Ask(() => picture = Picture(rig, scene));
                if (window >= 0) windows.Add((arm, result, picture));
            }

            Report(windows, live, values, frames);
            if (rig.Fatals.Count != 0) throw new InvalidOperationException(rig.Fatals[0]);
        }
        finally
        {
            worker.Dispose();
            rig.Host.GpuTimesSampled = null;
            VideoOutBackendServices.Bridge = previousBridge;
        }

        if (worker.Failure is { } workerFailure) throw new InvalidOperationException("The worker stopped.", workerFailure);
    }

    // The picture as the guest would read it back, after everything drawn landed.
    private static string Picture(SceneRig rig, SyntheticFrames scene)
    {
        var bytes = new byte[scene.DisplaySide * scene.DisplaySide * 4];
        if (!rig.Host.TryReadGuest(scene.Display, bytes)) throw new InvalidOperationException("The display buffer could not be read.");
        if (bytes.AsSpan().IndexOfAnyExcept(bytes[0]) < 0) throw new InvalidOperationException("The picture is one flat colour: the frame drew nothing.");
        return Convert.ToHexString(XxHash64.Hash(bytes));
    }

    private static string Group(string name) => name switch
    {
        "guest" => "guest",
        "SharpEmu Metal v2 GPU worker" => "worker",
        "SharpEmu command stream" => "command stream",
        _ when name.StartsWith("SharpEmu program resolve", StringComparison.Ordinal) => "resolvers",
        _ when name.StartsWith("SharpEmu", StringComparison.Ordinal) => "other SharpEmu",
        _ => "runtime and Metal",
    };

    // Busy is the union of the buffers' times. Idle is the rest of the time from the first start to the last end. The buffer
    // that starts a frame is the first opened after its first submission, so with two frames in flight it is near, not exact.
    private static void Gpu(Dictionary<string, double> result, (double Opened, double Committed, double Start, double End)[] buffers, List<double> submitted, int frames)
    {
        if (buffers.Length == 0) return;
        double busy = 0, until = buffers[0].Start;
        foreach (var (_, _, start, end) in buffers)
        {
            busy += Math.Max(0, end - Math.Max(start, until));
            until = Math.Max(until, end);
        }

        result["gpu busy ms"] = busy * 1000 / frames;
        result["gpu idle ms"] = (until - buffers[0].Start - busy) * 1000 / frames;
        result["command buffers"] = buffers.Length / (double)frames;
        result["commit to gpu start ms"] = Median([.. buffers.Select(buffer => Math.Max(0, buffer.Start - buffer.Committed) * 1000)]);
        var starts = submitted.Select(at => buffers.Where(buffer => buffer.Opened >= at).Select(buffer => (buffer.Start - at) * 1000).DefaultIfEmpty(double.NaN).Min())
            .Where(double.IsFinite).ToList();
        if (starts.Count != 0) result["submit to gpu start ms"] = Median(starts);
    }

    private static double Median(List<double> values) => Quantile(values, 0.5);

    private static double Quantile(IEnumerable<double> values, double at)
    {
        var sorted = values.Order().ToArray();
        var place = at * (sorted.Length - 1);
        var low = (int)place;
        return low + 1 < sorted.Length ? sorted[low] + ((place - low) * (sorted[low + 1] - sorted[low])) : sorted[low];
    }

    private static void Report(List<(int Arm, Dictionary<string, double> Values, string Picture)> windows, LiveSwitch? live, int[] values, int frames)
    {
        var names = live is null ? ["A", "A again"] : values.Select(value => $"{live.Name}={live.Format(value)}").ToArray();
        Console.WriteLine($"{windows.Count} windows of {frames} frames, A B B A; per frame, median [quartiles]; difference: median over neighbouring windows [quartiles]");
        Console.WriteLine($"{"",-36}{names[0],34}{names[1],34}{"difference",34}");
        foreach (var metric in windows.SelectMany(window => window.Values.Keys).Distinct())
        {
            double[] Of(int arm) => [.. windows.Where(window => window.Arm == arm).Select(window => window.Values.GetValueOrDefault(metric))];
            var (a, b) = (Of(0), Of(1));
            // Windows 0 and 1 are a pair, and 2 and 3 (in the other order).
            var pairs = windows.Chunk(2).Select(pair => pair.OrderBy(window => window.Arm).ToArray())
                .Select(pair => pair[1].Values.GetValueOrDefault(metric) - pair[0].Values.GetValueOrDefault(metric)).ToArray();
            string Spread(double[] of) => string.Create(CultureInfo.InvariantCulture, $"{Quantile(of, 0.5):F3} [{Quantile(of, 0.25):F3}, {Quantile(of, 0.75):F3}]");
            var percent = Quantile(a, 0.5) is var middle && middle != 0 ? string.Create(CultureInfo.InvariantCulture, $" {100 * Quantile(pairs, 0.5) / middle:F1}%") : "";
            Console.WriteLine($"{metric,-36}{Spread(a),34}{Spread(b),34}{Spread(pairs) + percent,34}");
        }

        var pictures = windows.GroupBy(window => (window.Arm, window.Picture)).Select(group => $"{names[group.Key.Arm]}: {group.Key.Picture} ({group.Count()} windows)");
        Console.WriteLine($"picture {(windows.Select(window => window.Picture).Distinct().Count() == 1 ? "the same in every window" : "DIFFERS")}: {string.Join("; ", pictures)}");
    }
}
