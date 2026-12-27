// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace SharpEmu.HLE.Diagnostics;

/// <summary>
/// Live A/B windows (docs/macos/configuration.md, "Live switches, in-run A/B and the delay probe"): a schedule given at start
/// (SHARPEMU_LIVE_AB) and a command file polled every 100 ms (SHARPEMU_LIVE_CONTROL) flip live switches
/// (<see cref="LiveSwitches"/>) while the game runs and measure each window. Both processes of the split run the same
/// schedule against one clock, the guest process's start (SHARPEMU_LIVE_AB_EPOCH_UNIX_MS, set by the guest process
/// for the GPU host it launches): the GPU host's worker commits and acknowledges the switches it owns at its frame
/// boundary, and each process writes one window line with what it measured.
/// </summary>
public static class LiveAb
{
    public const string ScheduleVariable = "SHARPEMU_LIVE_AB";
    public const string ControlVariable = "SHARPEMU_LIVE_CONTROL";
    public const string EpochVariable = "SHARPEMU_LIVE_AB_EPOCH_UNIX_MS";
    public const string SettleVariable = "SHARPEMU_LIVE_AB_SETTLE_S";

    /// <summary>AppContext switch a test assembly sets to arm the frame hooks and every delay site.</summary>
    public const string TestingSwitch = "SharpEmu.LiveAb.Testing";

    /// <summary>Whether the frame hooks run: a schedule or a command file is configured (or a test armed them).</summary>
    public static readonly bool Enabled =
        !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(ScheduleVariable)) ||
        !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(ControlVariable)) ||
        (AppContext.TryGetSwitch(TestingSwitch, out var testing) && testing);

    private static LiveAbController? _controller;
    private static int _started;

    /// <summary>The process's controller, or null when none runs.</summary>
    public static LiveAbController? Controller
    {
        get => Volatile.Read(ref _controller);
        set => Volatile.Write(ref _controller, value);
    }

    /// <summary>
    /// The render host's cumulative counters, read on the worker at each of its frames: draws, worker idle ticks and
    /// GPU busy milliseconds since the start (MetalRenderHost.LiveCounters). Null outside a render host's process.
    /// </summary>
    public static Func<(long Draws, long IdleTicks, double GpuMs)>? HostCounters { get; set; }

    /// <summary>Writes a <c># mark</c> line into SHARPEMU_FRAME_TIMES (VideoOut's FrameTimeLog), when that log is open.</summary>
    public static Action<string>? MarkSink { get; set; }

    /// <summary>
    /// Checks the delay probe and the schedule and starts this process's controller. Called once by each process
    /// before the game runs (the guest process before it launches the GPU host). A setting it refuses is fatal: it
    /// writes the reason and throws.
    /// </summary>
    public static void Start(string process)
    {
        if (Interlocked.Exchange(ref _started, 1) != 0)
        {
            return;
        }

        try
        {
            if (DiagDelay.ConfigurationError is { } delayError)
            {
                throw new InvalidOperationException(delayError);
            }

            if (DiagDelay.Any)
            {
                Console.Error.WriteLine($"[DIAG-DELAY] proc={process} configured {DiagDelay.DescribeConfiguration()} " +
                    "(busy-wait per item; counts in the periodic diag_delay=[site:count@us] field)");
            }

            if (!Enabled)
            {
                return;
            }

            var epochText = Environment.GetEnvironmentVariable(EpochVariable);
            long epochUnixMs;
            if (string.IsNullOrWhiteSpace(epochText))
            {
                epochUnixMs = new DateTimeOffset(Process.GetCurrentProcess().StartTime.ToUniversalTime()).ToUnixTimeMilliseconds();
                // The GPU host inherits it and runs the schedule against the same clock.
                Environment.SetEnvironmentVariable(EpochVariable, epochUnixMs.ToString(CultureInfo.InvariantCulture));
            }
            else if (!long.TryParse(epochText, NumberStyles.None, CultureInfo.InvariantCulture, out epochUnixMs))
            {
                throw new InvalidOperationException($"{EpochVariable}={epochText} is not a Unix time in milliseconds.");
            }

            var nowTicks = Stopwatch.GetTimestamp();
            var nowUnixMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            var epochTicks = nowTicks - (nowUnixMs - epochUnixMs) * Stopwatch.Frequency / 1000;
            var controller = LiveAbController.FromEnvironment(process, epochTicks, Console.Error, Stopwatch.GetTimestamp);
            Controller = controller;
            FrameTrace.Arm(process);
            controller.Log($"[LIVE-AB] start proc={process} epoch_unix_ms={epochUnixMs} {controller.Describe()}");
            controller.StartPolling();
        }
        catch (Exception exception) when (exception is InvalidOperationException or FormatException or IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[LIVE-AB][FATAL] proc={process} {exception.Message}");
            throw new InvalidOperationException($"Live A/B setup refused: {exception.Message}", exception);
        }
    }

    /// <summary>
    /// The GPU worker's frame boundary (a flip published, after its command buffer went out): commits the switches the
    /// worker owns, notes the frame and runs the worker_frame delay. Callers test <see cref="Enabled"/> or
    /// <see cref="DiagDelay.WorkerFrame"/> first.
    /// </summary>
    public static void WorkerFrame()
    {
        if (DiagDelay.WorkerFrame)
        {
            DiagDelay.Hit(DelaySite.WorkerFrame);
        }

        if (DiagDelay.Idle)
        {
            DiagDelay.NoteWorkerFrame();
        }

        FrameTrace.WorkerFrame();
        Controller?.OnWorkerFrame();
    }

    /// <summary>A guest flip request (the frame SHARPEMU_FRAME_TIMES records). Callers test <see cref="Enabled"/> first.</summary>
    public static void GuestFrame()
    {
        FrameTrace.GuestFrame();
        Controller?.OnGuestFrame();
    }
}

/// <summary>One assignment of a schedule: a switch and its value per slot.</summary>
public sealed record LiveAssignment(LiveSwitch Switch, int[] Values);

/// <summary>
/// SHARPEMU_LIVE_AB=&lt;start_s&gt;:&lt;window_s&gt;:&lt;rounds&gt;:&lt;assignments&gt;, assignments separated by ';'.
/// Pair form <c>NAME=a|b</c>: each round is four windows A B B A. Sequence form <c>NAME=v0/v1/.../vk</c>: each round is
/// one window per value in that order. All assignments of a schedule have the same form and length; they switch
/// together. Seconds count from the guest process's start.
/// </summary>
public sealed class LiveSchedule
{
    private LiveSchedule(double startSeconds, double windowSeconds, int rounds, bool pairs, int slots, LiveAssignment[] assignments)
    {
        StartSeconds = startSeconds;
        WindowSeconds = windowSeconds;
        Rounds = rounds;
        Pairs = pairs;
        Slots = slots;
        Assignments = assignments;
    }

    public double StartSeconds { get; }
    public double WindowSeconds { get; }
    public int Rounds { get; }

    /// <summary>A B B A rounds (pair form), or one window per listed value (sequence form).</summary>
    public bool Pairs { get; }

    /// <summary>Values per assignment: 2 in pair form.</summary>
    public int Slots { get; }

    public IReadOnlyList<LiveAssignment> Assignments { get; }

    public int WindowsPerRound => Pairs ? 4 : Slots;

    public int WindowCount => WindowsPerRound * Rounds;

    /// <summary>The slot (index into each assignment's values) of window <paramref name="window"/>.</summary>
    public int SlotOf(int window)
    {
        var position = window % WindowsPerRound;
        return Pairs ? (position is 0 or 3 ? 0 : 1) : position;
    }

    public string SlotName(int slot) => Pairs ? (slot == 0 ? "A" : "B") : "v" + slot.ToString(CultureInfo.InvariantCulture);

    /// <summary>Parses <paramref name="text"/>; throws <see cref="FormatException"/> with the reason.</summary>
    public static LiveSchedule Parse(string text)
    {
        var parts = text.Trim().Split(':', 4);
        if (parts.Length != 4)
        {
            throw new FormatException($"{LiveAb.ScheduleVariable}={text}: expected <start_s>:<window_s>:<rounds>:<NAME>=<a>|<b>[;...].");
        }

        var culture = CultureInfo.InvariantCulture;
        if (!double.TryParse(parts[0], NumberStyles.Float, culture, out var start) || start < 0 ||
            !double.TryParse(parts[1], NumberStyles.Float, culture, out var window) || window < 2 ||
            !int.TryParse(parts[2], NumberStyles.None, culture, out var rounds) || rounds < 1 || rounds > 1000)
        {
            throw new FormatException(
                $"{LiveAb.ScheduleVariable}={text}: start_s must be >= 0, window_s >= 2 (one second of it settles), rounds 1 to 1000.");
        }

        var assignments = new List<LiveAssignment>();
        bool? pairs = null;
        var slots = 0;
        foreach (var item in parts[3].Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var equals = item.IndexOf('=');
            if (equals <= 0)
            {
                throw new FormatException($"{LiveAb.ScheduleVariable}: '{item}' is not NAME=a|b or NAME=v0/v1/....");
            }

            var name = item[..equals].Trim();
            var live = LiveSwitches.Find(name) ?? throw new FormatException(LiveSwitches.Refusal(name));
            var valueText = item[(equals + 1)..];
            var pair = valueText.Contains('|');
            var texts = valueText.Split(pair ? '|' : '/', StringSplitOptions.TrimEntries);
            if ((pair && texts.Length != 2) || (!pair && texts.Length < 2))
            {
                throw new FormatException($"{LiveAb.ScheduleVariable}: '{item}' needs two values a|b, or two or more v0/v1/....");
            }

            if ((pairs is { } form && form != pair) || (slots != 0 && slots != texts.Length))
            {
                throw new FormatException($"{LiveAb.ScheduleVariable}: every assignment needs the same form and number of values ('{item}').");
            }

            if (assignments.Any(entry => entry.Switch == live))
            {
                throw new FormatException($"{LiveAb.ScheduleVariable}: {name} is assigned twice.");
            }

            pairs = pair;
            slots = texts.Length;
            var values = new int[texts.Length];
            for (var slot = 0; slot < texts.Length; slot++)
            {
                values[slot] = live.Parse(texts[slot]) ??
                    throw new FormatException($"{LiveAb.ScheduleVariable}: {name}={texts[slot]} is not one of {live.Allowed}.");
            }

            assignments.Add(new LiveAssignment(live, values));
        }

        if (assignments.Count == 0)
        {
            throw new FormatException($"{LiveAb.ScheduleVariable}={text}: no NAME=a|b assignment.");
        }

        return new LiveSchedule(start, window, rounds, pairs!.Value, slots, [.. assignments]);
    }

    public override string ToString() =>
        string.Create(CultureInfo.InvariantCulture, $"{StartSeconds}:{WindowSeconds}:{Rounds}:") +
        string.Join(';', Assignments.Select(entry =>
            entry.Switch.Name + "=" + string.Join(Pairs ? "|" : "/", entry.Values.Select(entry.Switch.Format))));
}

/// <summary>One process's live controller (<see cref="LiveAb"/>). Public for the tests, which drive its clock.</summary>
public sealed class LiveAbController
{
    private const double PollSeconds = 0.1;

    private readonly string _process;
    private readonly LiveSchedule? _schedule;
    private readonly string? _controlPath;
    private readonly long _epochTicks;
    private readonly long _settleTicks;
    private readonly TextWriter _log;
    private readonly Func<long> _clock;
    private readonly long _frequency = Stopwatch.Frequency;
    private readonly object _gate = new();
    private readonly List<Window> _open = [];
    private readonly List<FrameSample> _guestFrames = [];
    private readonly List<FrameSample> _workerFrames = [];
    private readonly HashSet<(string Window, LiveSwitch Switch)> _acked = [];
    private readonly Dictionary<LiveSwitch, string> _pendingFor = [];
    private int _nextWindow;
    private bool _restored;
    private bool _sawGuest;
    private bool _sawWorker;
    private long _workerFrameCount;
    private long _controlOffset;
    private string _controlPartial = string.Empty;
    private bool _controlFailed;
    private int _manualWindows;
    private Thread? _thread;

    public LiveAbController(string process, LiveSchedule? schedule, string? controlPath, double settleSeconds, long epochTicks,
        TextWriter log, Func<long> clock)
    {
        _process = process;
        _schedule = schedule;
        _controlPath = controlPath;
        _epochTicks = epochTicks;
        _settleTicks = (long)(settleSeconds * Stopwatch.Frequency);
        _log = log;
        _clock = clock;
        if (controlPath is not null)
        {
            // It must exist and be readable at start: a sandbox that hides it would otherwise ignore every command.
            using var probe = new FileStream(controlPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            _controlOffset = probe.Length;
        }
    }

    public static LiveAbController FromEnvironment(string process, long epochTicks, TextWriter log, Func<long> clock)
    {
        var scheduleText = Environment.GetEnvironmentVariable(LiveAb.ScheduleVariable);
        var schedule = string.IsNullOrWhiteSpace(scheduleText) ? null : LiveSchedule.Parse(scheduleText);
        var control = Environment.GetEnvironmentVariable(LiveAb.ControlVariable);
        var settleText = Environment.GetEnvironmentVariable(LiveAb.SettleVariable);
        var settle = 1.0;
        if (!string.IsNullOrWhiteSpace(settleText) &&
            (!double.TryParse(settleText, NumberStyles.Float, CultureInfo.InvariantCulture, out settle) || settle < 0 ||
             (schedule is not null && settle >= schedule.WindowSeconds)))
        {
            throw new FormatException($"{LiveAb.SettleVariable}={settleText} is not 0 or more seconds shorter than a window.");
        }

        if (!string.IsNullOrWhiteSpace(control) && !File.Exists(control))
        {
            throw new FileNotFoundException(
                $"{LiveAb.ControlVariable}={control} does not exist or this process cannot read it (create it before the " +
                "launch, inside the logs folder when the sandbox is on).");
        }

        return new LiveAbController(process, schedule, string.IsNullOrWhiteSpace(control) ? null : control, settle, epochTicks, log, clock);
    }

    public string Describe() =>
        $"schedule={(_schedule is null ? "none" : "\"" + _schedule + "\"")} " +
        $"windows={_schedule?.WindowCount ?? 0} settle_s={(_settleTicks / (double)_frequency).ToString("0.###", CultureInfo.InvariantCulture)} " +
        $"control={_controlPath ?? "none"} delays=[{DiagDelay.DescribeConfiguration()}]";

    public void Log(string line)
    {
        _log.WriteLine(line);
        _log.Flush();
    }

    public void StartPolling()
    {
        _thread = new Thread(() =>
        {
            while (true)
            {
                Thread.Sleep(TimeSpan.FromSeconds(PollSeconds));
                Tick();
            }
        })
        {
            IsBackground = true,
            Name = "SharpEmu live A/B",
        };
        _thread.Start();
    }

    private long Ticks(double seconds) => _epochTicks + (long)(seconds * _frequency);

    private double Seconds(long ticks) => (ticks - _epochTicks) / (double)_frequency;

    /// <summary>One poll: the command file, the schedule's next window, and the windows that ended.</summary>
    public void Tick()
    {
        var now = _clock();
        if (_controlPath is not null && !_controlFailed)
        {
            try
            {
                PollControl(now);
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                // Once, loudly: a sandbox applied after the start (the GPU host's, the guest's) hides a file outside the
                // logs folder. The schedule keeps running; the file's commands do not.
                _controlFailed = true;
                Log($"[LIVE-AB][ERROR] proc={_process} {LiveAb.ControlVariable}={_controlPath} can no longer be read " +
                    $"({exception.Message}); its commands stop here. Put it in the logs folder when the sandbox is on.");
            }
        }

        lock (_gate)
        {
            // Windows that ended close first, under the values they ran with.
            for (var index = 0; index < _open.Count; index++)
            {
                if (now >= _open[index].End)
                {
                    CloseLocked(_open[index]);
                    _open.RemoveAt(index--);
                }
            }

            if (_schedule is { } schedule)
            {
                // The latest window whose start has passed; windows skipped over (a stalled poll) are begun and closed
                // unmeasured rather than silently dropped.
                while (_nextWindow < schedule.WindowCount && now >= Ticks(schedule.StartSeconds + _nextWindow * schedule.WindowSeconds))
                {
                    var index = _nextWindow++;
                    var slot = schedule.SlotOf(index);
                    var start = Ticks(schedule.StartSeconds + index * schedule.WindowSeconds);
                    BeginLocked(new Window(
                        index.ToString(CultureInfo.InvariantCulture), schedule.SlotName(slot),
                        index / schedule.WindowsPerRound, schedule.SlotName(slot),
                        [.. schedule.Assignments.Select(entry => (entry.Switch, entry.Values[slot]))],
                        start, start + _settleTicks, start + (long)(schedule.WindowSeconds * _frequency)), now);
                }

                if (!_restored && _nextWindow == schedule.WindowCount &&
                    now >= Ticks(schedule.StartSeconds + schedule.WindowCount * schedule.WindowSeconds))
                {
                    _restored = true;
                    Log($"[LIVE-AB] restore proc={_process} at_s={Seconds(now).ToString("F2", CultureInfo.InvariantCulture)} " +
                        $"set=[{string.Join(',', schedule.Assignments.Select(entry => entry.Switch.Name + "=" + entry.Switch.Format(entry.Switch.Initial)))}]");
                    foreach (var entry in schedule.Assignments)
                    {
                        RequestLocked(entry.Switch, entry.Switch.Initial, "restore", now);
                    }
                }
            }

            Prune();
        }
    }

    private const string LateNote = " late=1 (committed after the settle time: the window is not valid)";

    private void BeginLocked(Window window, long now)
    {
        Log($"[LIVE-AB] begin proc={_process} w={window.Id} label={window.Label} round={window.Round} slot={window.Slot} " +
            $"at_s={Seconds(now).ToString("F2", CultureInfo.InvariantCulture)} " +
            $"set=[{string.Join(',', window.Values.Select(entry => entry.Switch.Name + "=" + entry.Switch.Format(entry.Value)))}]");
        LiveAb.MarkSink?.Invoke($"live-ab w={window.Id} label={window.Label} begin");
        foreach (var (live, value) in window.Values)
        {
            RequestLocked(live, value, window.Id, now, window.MeasureFrom);
        }

        _open.Add(window);
    }

    private void RequestLocked(LiveSwitch live, int value, string window, long now, long measureFrom = long.MaxValue)
    {
        if (live.Owner == LiveOwner.Immediate)
        {
            var previous = live.Value;
            live.SetNow(value);
            // A stalled poll begins a window after its settle time: part of what it measures ran under the previous value.
            var late = now > measureFrom;
            Log($"[LIVE-AB] ack proc={_process} w={window} set {live.Name}={live.Format(value)} ok={(late ? 0 : 1)} " +
                $"from={live.Format(previous)} frame=- lag_ms=0" + (late ? LateNote : string.Empty));
            if (!late)
            {
                _acked.Add((window, live));
            }

            return;
        }

        // A process without a worker (the guest process of the split) never commits these: the GPU host does.
        if (_sawWorker && _pendingFor.TryGetValue(live, out var replaced))
        {
            Log($"[LIVE-AB][ERROR] proc={_process} w={replaced} {live.Name} was never committed (no worker frame before " +
                $"w={window} asked again): window {replaced} is not valid.");
        }

        _pendingFor[live] = window;
        live.Request(value, 0, now);
    }

    /// <summary>The worker's frame boundary: commit what the worker owns, then note the frame.</summary>
    public void OnWorkerFrame()
    {
        var now = _clock();
        (long Draws, long IdleTicks, double GpuMs) counters = LiveAb.HostCounters?.Invoke() ?? default;
        lock (_gate)
        {
            _sawWorker = true;
            _workerFrameCount++;
            foreach (var (live, window) in _pendingFor.ToArray())
            {
                if (!live.TryCommit(out var previous, out var value, out _, out var requestedAt))
                {
                    continue;
                }

                _pendingFor.Remove(live);
                _acked.Add((window, live));
                var lag = (now - requestedAt) * 1000.0 / _frequency;
                var late = _open.FirstOrDefault(entry => entry.Id == window) is { } open && now > open.MeasureFrom;
                Log($"[LIVE-AB] ack proc={_process} w={window} set {live.Name}={live.Format(value)} ok={(late ? 0 : 1)} " +
                    $"from={live.Format(previous)} frame={_workerFrameCount} lag_ms={lag.ToString("F1", CultureInfo.InvariantCulture)}" +
                    (late ? LateNote : string.Empty));
                if (late)
                {
                    _acked.Remove((window, live));
                }
            }

            _workerFrames.Add(new FrameSample(now, counters.Draws, counters.IdleTicks, counters.GpuMs, DiagDelay.Counts()));
        }
    }

    public void OnGuestFrame()
    {
        var now = _clock();
        lock (_gate)
        {
            _sawGuest = true;
            _guestFrames.Add(new FrameSample(now, 0, 0, 0, DiagDelay.Counts()));
        }
    }

    // ---- the command file ----

    private void PollControl(long now)
    {
        string text;
        using (var stream = new FileStream(_controlPath!, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
        {
            if (stream.Length < _controlOffset)
            {
                // Truncated: start over at its new end (the commands before it already ran).
                _controlOffset = stream.Length;
                return;
            }

            if (stream.Length == _controlOffset)
            {
                return;
            }

            stream.Position = _controlOffset;
            var bytes = new byte[stream.Length - _controlOffset];
            stream.ReadExactly(bytes);
            _controlOffset = stream.Length;
            text = _controlPartial + Encoding.UTF8.GetString(bytes);
        }

        var lastNewline = text.LastIndexOf('\n');
        _controlPartial = lastNewline < 0 ? text : text[(lastNewline + 1)..];
        if (lastNewline < 0)
        {
            return;
        }

        foreach (var raw in text[..lastNewline].Split('\n'))
        {
            var line = raw.Trim();
            if (line.Length == 0 || line.StartsWith('#'))
            {
                continue;
            }

            lock (_gate)
            {
                RunCommandLocked(line, now);
            }
        }
    }

    /// <summary>Runs one command-file line: <c>set NAME=value</c> or <c>measure &lt;seconds&gt; &lt;label&gt;</c>.</summary>
    public void RunCommand(string line)
    {
        lock (_gate)
        {
            RunCommandLocked(line.Trim(), _clock());
        }
    }

    private void RunCommandLocked(string line, long now)
    {
        var words = line.Split(' ', 3, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (words is ["set", var assignment] && assignment.IndexOf('=') is > 0 and var equals)
        {
            var name = assignment[..equals];
            if (LiveSwitches.Find(name) is not { } live)
            {
                Log($"[LIVE-AB][ERROR] proc={_process} command \"{line}\" ok=0: {LiveSwitches.Refusal(name)}");
                return;
            }

            if (live.Parse(assignment[(equals + 1)..]) is not { } value)
            {
                Log($"[LIVE-AB][ERROR] proc={_process} command \"{line}\" ok=0: {assignment[(equals + 1)..]} is not one of {live.Allowed}.");
                return;
            }

            var id = "c" + (++_manualWindows).ToString(CultureInfo.InvariantCulture);
            Log($"[LIVE-AB] command proc={_process} id={id} \"{line}\"");
            RequestLocked(live, value, id, now);
            return;
        }

        if (words is ["measure", var secondsText, ..] &&
            double.TryParse(secondsText, NumberStyles.Float, CultureInfo.InvariantCulture, out var seconds) && seconds > 0)
        {
            var label = words.Length > 2 ? words[2].Replace(' ', '_') : "measure";
            var id = "m" + (++_manualWindows).ToString(CultureInfo.InvariantCulture);
            var values = LiveSwitches.All.Where(entry => entry.Value != entry.Initial).Select(entry => (entry, entry.Value)).ToArray();
            Log($"[LIVE-AB] begin proc={_process} w={id} label={label} round=- slot=- at_s={Seconds(now).ToString("F2", CultureInfo.InvariantCulture)} set=[]");
            LiveAb.MarkSink?.Invoke($"live-ab w={id} label={label} begin");
            _open.Add(new Window(id, label, -1, "-", values, now, now, now + (long)(seconds * _frequency)) { Manual = true });
            return;
        }

        Log($"[LIVE-AB][ERROR] proc={_process} command \"{line}\" ok=0: expected 'set NAME=value' or 'measure <seconds> <label>'.");
    }

    // ---- windows ----

    private void CloseLocked(Window window)
    {
        var culture = CultureInfo.InvariantCulture;
        var guest = _sawGuest;
        var frames = guest ? _guestFrames : _workerFrames;
        var inside = frames.Where(sample => sample.Ticks >= window.MeasureFrom && sample.Ticks < window.End).ToList();
        var intervals = new List<double>();
        for (var index = 1; index < inside.Count; index++)
        {
            intervals.Add((inside[index].Ticks - inside[index - 1].Ticks) * 1000.0 / _frequency);
        }

        intervals.Sort();
        var mean = intervals.Count == 0 ? 0 : intervals.Average();
        var median = intervals.Count == 0 ? 0 : intervals[intervals.Count / 2];
        var p95 = intervals.Count == 0 ? 0 : intervals[Math.Min(intervals.Count - 1, (int)(0.95 * intervals.Count))];
        string acked;
        if (window.Manual || window.Values.Length == 0)
        {
            acked = "-";
        }
        else if (window.Values.All(entry => _acked.Contains((window.Id, entry.Switch))))
        {
            acked = "1";
        }
        else if (window.Values.Any(entry => entry.Switch.Owner == LiveOwner.Immediate) || _sawWorker)
        {
            acked = "0";
        }
        else
        {
            // No worker runs in this process: the GPU host's line acknowledges the worker's switches.
            acked = "-";
        }

        var line = new StringBuilder();
        line.Append("[LIVE-AB] window proc=").Append(_process).Append(" w=").Append(window.Id).Append(" label=").Append(window.Label)
            .Append(" round=").Append(window.Round < 0 ? "-" : window.Round.ToString(culture)).Append(" slot=").Append(window.Slot)
            .Append(" values=[").Append(string.Join(',', window.Values.Select(entry => entry.Switch.Name + "=" + entry.Switch.Format(entry.Value))))
            .Append("] seconds=").Append(((window.End - window.MeasureFrom) / (double)_frequency).ToString("F2", culture))
            .Append(" source=").Append(guest ? "guest_flips" : "worker_flips")
            .Append(" frames=").Append(inside.Count)
            .Append(" mean_ms=").Append(mean.ToString("F3", culture))
            .Append(" median_ms=").Append(median.ToString("F3", culture))
            .Append(" p95_ms=").Append(p95.ToString("F3", culture))
            .Append(" acked=").Append(acked);
        var worker = _workerFrames.Where(sample => sample.Ticks >= window.MeasureFrom && sample.Ticks < window.End).ToList();
        if (worker.Count >= 2 && LiveAb.HostCounters is not null)
        {
            var first = worker[0];
            var last = worker[^1];
            var count = worker.Count - 1;
            var wallMs = (last.Ticks - first.Ticks) * 1000.0 / _frequency;
            var idleMs = (last.IdleTicks - first.IdleTicks) * 1000.0 / _frequency;
            line.Append(" worker_frames=").Append(worker.Count)
                .Append(" worker_frame_ms=").Append((wallMs / count).ToString("F3", culture))
                .Append(" worker_busy_ms=").Append(((wallMs - idleMs) / count).ToString("F3", culture))
                .Append(" gpu_ms=").Append(((last.GpuMs - first.GpuMs) / count).ToString("F3", culture))
                .Append(" draws=").Append(((last.Draws - first.Draws) / (double)count).ToString("F1", culture));
        }

        if ((DiagDelay.Any || window.Values.Any(entry => entry.Switch.Owner == LiveOwner.Immediate)) && inside.Count >= 2)
        {
            var first = inside[0];
            var last = inside[^1];
            var count = inside.Count - 1;
            var delayMs = 0.0;
            var parts = new List<string>();
            for (var site = 0; site < (int)DelaySite.Count; site++)
            {
                var hits = last.DelayCounts[site] - first.DelayCounts[site];
                var nanoseconds = LiveSwitches.Delays[site].Value;
                if (hits == 0 && nanoseconds == 0)
                {
                    continue;
                }

                delayMs += hits * nanoseconds / 1e6;
                parts.Add($"{DiagDelay.SiteName((DelaySite)site)}:{(hits / (double)count).ToString("F1", culture)}@{DiagDelay.FormatMicroseconds(nanoseconds)}");
            }

            line.Append(" delay_per_frame=[").Append(string.Join(',', parts)).Append("] delay_ms_per_frame=")
                .Append((delayMs / count).ToString("F3", culture));
        }

        Log(line.ToString());
        LiveAb.MarkSink?.Invoke($"live-ab w={window.Id} label={window.Label} end");
    }

    private void Prune()
    {
        var keepFrom = _open.Count == 0 ? long.MaxValue : _open.Min(entry => entry.Start);
        PruneList(_guestFrames, keepFrom);
        PruneList(_workerFrames, keepFrom);
    }

    private static void PruneList(List<FrameSample> samples, long keepFrom)
    {
        // Keep the last sample before the earliest open window: a frame interval may start there.
        var drop = 0;
        while (drop < samples.Count - 1 && samples[drop + 1].Ticks < keepFrom)
        {
            drop++;
        }

        if (drop > 0)
        {
            samples.RemoveRange(0, drop);
        }
    }

    private readonly record struct FrameSample(long Ticks, long Draws, long IdleTicks, double GpuMs, long[] DelayCounts);

    private sealed record Window(string Id, string Label, int Round, string Slot, (LiveSwitch Switch, int Value)[] Values,
        long Start, long MeasureFrom, long End)
    {
        public bool Manual { get; init; }
    }
}
