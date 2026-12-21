// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// Diagnostic (SHARPEMU_DIAG_DRAW_IDENTITY=1): how much of a frame's draw stream repeats the previous frame. It sizes a
/// retained per-pass translation before one is built and changes nothing that is drawn or bound.
///
/// Every recorded draw (RenderRecorder, ResolvedDrawKind.Draw) leaves a <see cref="DrawFact"/>: hashes of its targets,
/// pipeline and programs, image and sampler words, per-draw geometry (counts, offsets, index and vertex buffer ranges),
/// the addresses of every other bound buffer range (stage V#s, flattened table words, device-address ranges), its user
/// data, and the bytes of every bound range (read from guest memory, memoised per frame by address and size). Other
/// recorded kinds (clears, resolves, depth copies, tessellation) leave an op in the pass's op signature.
///
/// A pass is a host render-pass serial (IRenderHost.RenderPassSerial). Passes are matched across frames by the
/// addresses of their colour and depth targets plus their occurrence among the frame's passes with those addresses, so
/// an inserted pass does not shift every later one. At each flip (<see cref="NoteFlip"/>) frame N is compared with
/// frame N-1, draw by draw at the same index of the matched pass, and each draw lands in the worst class it differs in
/// (<see cref="DrawClass"/>). A pass is reported as repeating under a class set when it has as many draws as its
/// counterpart and every draw falls in that set. Off, it costs one static check per recorded draw.
/// </summary>
internal sealed class DrawIdentityCensus
{
    internal static readonly bool Enabled = Environment.GetEnvironmentVariable("SHARPEMU_DIAG_DRAW_IDENTITY") == "1";

    // Ranges longer than this are hashed over their first MaxHashedBytes only (counted as truncated).
    internal static readonly int MaxHashedBytes =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_DIAG_DRAW_IDENTITY_MAX_RANGE"), out var max) && max > 0 ? max : 1 << 20;

    // Run lengths reported (before Shared: its constructor sizes an array by this).
    private static readonly int[] RunBuckets = [8, 64, 256];

    internal static DrawIdentityCensus Shared { get; } = new();

    /// <summary>Worst first: a draw counts in the first class whose inputs differ from its counterpart's.</summary>
    internal enum DrawClass
    {
        Identical,   // everything equal, the bytes of every bound range included
        Contents,    // only bytes of bound ranges differ (or user data with no range moving: inline constants)
        Relocated,   // only addresses moved (stage V#s, table, device ranges, user data), the bytes behind them equal
        Geometry,    // draw counts, offsets, instance count, index or vertex buffer address/size
        Images,      // image or sampler descriptor words
        Pipeline,    // pipeline, programs, vertex layout, pixel stage on/off, dynamic state
        Target,      // the targets' values (clear values, depth state, extents) within a matched pass
        NoCounterpart, // no pass with these target addresses in N-1, or the pass is longer than its counterpart
        Count,
    }

    private static readonly string[] ClassNames =
        ["identical", "contents", "relocated", "geometry", "images", "pipeline", "target", "none"];

    // Which bound ranges' bytes differed, for draws in the Contents class.
    [Flags]
    internal enum ContentKinds : byte
    {
        None = 0,
        Constant = 1,   // stage V# the program reads with scalar loads
        Other = 2,      // any other stage V# or device-address range
        Vertex = 4,     // vertex fetch buffers
        Index = 8,      // index buffer
        UserData = 16,  // user data words with no range moving
    }

    internal struct DrawFact
    {
        public ulong TargetKey;     // the targets' addresses (what passes are matched by)
        public ulong Target;        // the targets' values, the key included
        public ulong Pipeline;      // everything below, combined
        public ulong PipelineHandle; // the host pipeline the recorder bound last
        public ulong Programs;      // program hashes, shader bases, pixel stage on/off, mesh
        public ulong Dynamic;       // dynamic state and depth/stencil state
        public ulong Layout;        // vertex attributes and strides, topology, primitive restart
        public ulong Images;
        public ulong Geometry;
        public ulong Addresses;
        public ulong UserData;
        public ulong ConstantBytes;
        public ulong OtherBytes;
        public ulong VertexBytes;
        public ulong IndexBytes;
        public bool Replayed;
        public bool Truncated;
    }

    private sealed class Pass
    {
        public ulong Key;
        public ulong TargetDetail;
        public ulong Ops;
        public readonly List<DrawFact> Draws = new();
    }

    private sealed class Frame
    {
        public readonly List<Pass> Passes = new();
        public readonly List<DrawFact> All = new();
        public readonly HashSet<int> PassStarts = new();
        public readonly Dictionary<ulong, Pass> ByKey = new();
        public readonly Dictionary<ulong, int> Occurrences = new();
        public long Serial = long.MinValue;
        public Pass? Current;

        public void Clear()
        {
            Passes.Clear();
            All.Clear();
            PassStarts.Clear();
            ByKey.Clear();
            Occurrences.Clear();
            Serial = long.MinValue;
            Current = null;
        }
    }

    private readonly object _gate = new();
    private Frame _current = new();
    private Frame _previous = new();
    private Frame _beforePrevious = new();
    private bool _havePrevious;
    private bool _haveBeforePrevious;
    private readonly Dictionary<(ulong, ulong), ulong> _rangeHashes = new();
    private readonly byte[] _readBuffer = new byte[64 * 1024];
    private long _pendingOpsSerial = long.MinValue;
    private ulong _pendingOps;

    // Window counters (reset at each report).
    private long _frames;
    private long _draws;
    private readonly long[] _classes = new long[(int)DrawClass.Count];
    private readonly long[] _replayedByClass = new long[(int)DrawClass.Count];
    private readonly long[] _contentKinds = new long[5];
    private long _passes;
    private long _passesMatched;
    private long _passesFromBeforePrevious;
    private long _drawsInPassesFromBeforePrevious;
    private long _passesSameCount;
    private long _passesTargetsSame;
    private long _passesOpsSame;
    private readonly long[] _passesRepeat = new long[4];
    private readonly long[] _drawsInRepeat = new long[4];
    private readonly long[] _positional = new long[(int)DrawClass.Count];
    private readonly long[] _keyed = new long[(int)DrawClass.Count];
    private readonly long[] _pipelineBy = new long[4];
    private readonly long[] _runDraws = new long[RunBuckets.Length];
    private long _passStarts;
    private long _passStartsSame;
    private readonly Dictionary<ulong, int> _keyIndex = new();
    private readonly Dictionary<ulong, int> _keyCount = new();
    private long _rangesHashed;
    private long _bytesHashed;
    private long _truncatedRanges;
    private long _truncatedDraws;
    private long _readFailures;
    private long _ops;
    private long _drawsOutsidePass;
    private long _censusTicks;
    private long _windowStart = Stopwatch.GetTimestamp();

    // The four class sets a pass can repeat under, in report order.
    private static readonly string[] RepeatNames = ["identical", "le_contents", "le_relocated", "identical_or_relocated"];

    private static bool InRepeatSet(int set, DrawClass drawClass) => set switch
    {
        0 => drawClass == DrawClass.Identical,
        1 => drawClass <= DrawClass.Contents,
        2 => drawClass <= DrawClass.Relocated,
        _ => drawClass is DrawClass.Identical or DrawClass.Relocated,
    };

    /// <summary>Hashes the bytes of a guest range; memoised for the frame by address and size.</summary>
    internal ulong HashRange(IRenderHost host, ulong address, ulong size, ref bool truncated)
    {
        if (address == 0 || size == 0)
        {
            return 0;
        }

        if (size > (ulong)MaxHashedBytes)
        {
            truncated = true;
            _truncatedRanges++;
            size = (ulong)MaxHashedBytes;
        }

        ref var hash = ref CollectionsMarshal.GetValueRefOrAddDefault(_rangeHashes, (address, size), out var exists);
        if (exists)
        {
            return hash;
        }

        var hasher = new System.IO.Hashing.XxHash3();
        var offset = 0ul;
        while (offset < size)
        {
            var chunk = (int)Math.Min((ulong)_readBuffer.Length, size - offset);
            var span = _readBuffer.AsSpan(0, chunk);
            if (!host.TryReadGuest(address + offset, span))
            {
                _readFailures++;
                hasher.Append(BitConverter.GetBytes(0xDEADul ^ offset));
                break;
            }

            hasher.Append(span);
            offset += (ulong)chunk;
        }

        _rangesHashed++;
        _bytesHashed += (long)offset;
        hash = hasher.GetCurrentHashAsUInt64() | 1;
        return hash;
    }

    internal object Gate => _gate;

    internal void AddCensusTicks(long ticks) => _censusTicks += ticks;

    /// <summary>One recorded draw, in the pass the host has open after recording it.</summary>
    internal void NoteDraw(long passSerial, ulong targetKey, in DrawFact fact)
    {
        var pass = PassFor(passSerial, targetKey, fact.Target);
        if (pass is null)
        {
            _drawsOutsidePass++;
            return;
        }

        pass.Draws.Add(fact);
        _current.All.Add(fact);
    }

    /// <summary>A recorded item that is not a draw (clear, resolve, copy, tessellation): part of the pass's op signature.</summary>
    internal void NoteOp(long passSerial, int kind, int drawIndexInPass)
    {
        _ops++;
        var op = ((ulong)(uint)kind << 32) | (uint)drawIndexInPass;
        if (_current.Current is { } pass && _current.Serial == passSerial)
        {
            pass.Ops = Mix(pass.Ops, op);
            return;
        }

        // An op that opened a pass no draw has reached yet (a clear folded into the pass's load): the pass adopts it.
        if (_pendingOpsSerial != passSerial)
        {
            _pendingOpsSerial = passSerial;
            _pendingOps = 0;
        }

        _pendingOps = Mix(_pendingOps, op);
    }

    internal int CurrentPassDrawCount(long passSerial) =>
        _current.Current is { } pass && _current.Serial == passSerial ? pass.Draws.Count : -1;

    private Pass? PassFor(long passSerial, ulong targetKey, ulong targetDetail)
    {
        var frame = _current;
        if (passSerial == 0)
        {
            return null;
        }

        if (frame.Current is { } open && frame.Serial == passSerial)
        {
            return open;
        }

        ref var occurrence = ref CollectionsMarshal.GetValueRefOrAddDefault(frame.Occurrences, targetKey, out _);
        var key = Mix(targetKey, (ulong)occurrence);
        occurrence++;
        var pass = new Pass { Key = key, TargetDetail = targetDetail, Ops = _pendingOpsSerial == passSerial ? _pendingOps : 0 };
        frame.PassStarts.Add(frame.All.Count);
        _pendingOpsSerial = long.MinValue;
        frame.Passes.Add(pass);
        frame.ByKey[key] = pass;
        frame.Current = pass;
        frame.Serial = passSerial;
        return pass;
    }

    /// <summary>The guest flipped: compares the frame with the one before and reports every ~2 s.</summary>
    internal static void NoteFlip()
    {
        if (!Enabled)
        {
            return;
        }

        Shared.CloseFrame();
    }

    private void CloseFrame()
    {
        lock (_gate)
        {
            var start = Stopwatch.GetTimestamp();
            ShiftFrames();
            _censusTicks += Stopwatch.GetTimestamp() - start;
            if (Stopwatch.GetElapsedTime(_windowStart).TotalSeconds >= 2 && _frames > 0)
            {
                Console.Error.WriteLine(TakeReport());
            }
        }
    }

    private void ShiftFrames()
    {
        if (_havePrevious)
        {
            Compare(_current, _previous, _haveBeforePrevious ? _beforePrevious : null);
            CompareFrameWide(_current, _previous);
            _frames++;
        }

        (_beforePrevious, _previous, _current) = (_previous, _current, _beforePrevious);
        _haveBeforePrevious = _havePrevious;
        _havePrevious = true;
        _current.Clear();
        _rangeHashes.Clear();
        _pendingOpsSerial = long.MinValue;
    }

    private void Compare(Frame frame, Frame previous, Frame? beforePrevious)
    {
        foreach (var pass in frame.Passes)
        {
            _passes++;
            _draws += pass.Draws.Count;
            if (!previous.ByKey.TryGetValue(pass.Key, out var counterpart))
            {
                if (beforePrevious is not null && beforePrevious.ByKey.ContainsKey(pass.Key))
                {
                    _passesFromBeforePrevious++;
                    _drawsInPassesFromBeforePrevious += pass.Draws.Count;
                }

                foreach (var draw in pass.Draws)
                {
                    Count(DrawClass.NoCounterpart, in draw);
                }

                continue;
            }

            _passesMatched++;
            var sameCount = pass.Draws.Count == counterpart.Draws.Count;
            if (sameCount)
            {
                _passesSameCount++;
            }

            if (pass.TargetDetail == counterpart.TargetDetail)
            {
                _passesTargetsSame++;
            }

            if (pass.Ops == counterpart.Ops)
            {
                _passesOpsSame++;
            }

            Span<bool> repeats = stackalloc bool[4];
            repeats.Fill(sameCount && pass.Draws.Count != 0);
            var draws = CollectionsMarshal.AsSpan(pass.Draws);
            var before = CollectionsMarshal.AsSpan(counterpart.Draws);
            for (var index = 0; index < draws.Length; index++)
            {
                var kinds = ContentKinds.None;
                var drawClass = index < before.Length ? Classify(in draws[index], in before[index], out kinds) : DrawClass.NoCounterpart;
                if (drawClass == DrawClass.Contents)
                {
                    for (var bit = 0; bit < _contentKinds.Length; bit++)
                    {
                        if (((int)kinds & (1 << bit)) != 0)
                        {
                            _contentKinds[bit]++;
                        }
                    }
                }

                Count(drawClass, in draws[index]);
                for (var set = 0; set < repeats.Length; set++)
                {
                    repeats[set] &= InRepeatSet(set, drawClass);
                }
            }

            for (var set = 0; set < repeats.Length; set++)
            {
                if (repeats[set])
                {
                    _passesRepeat[set]++;
                    _drawsInRepeat[set] += draws.Length;
                }
            }
        }
    }

    // The frame as one sequence: by index in the frame (positional), and by content key plus occurrence (keyed: the
    // draw's counterpart wherever it sits in N-1). Also the runs of consecutive positional draws whose class is at most
    // Relocated, and how many pass starts sit at the same frame index as in N-1.
    private void CompareFrameWide(Frame frame, Frame previous)
    {
        var draws = CollectionsMarshal.AsSpan(frame.All);
        var before = CollectionsMarshal.AsSpan(previous.All);
        var run = 0;
        for (var index = 0; index < draws.Length; index++)
        {
            var drawClass = index < before.Length ? Classify(in draws[index], in before[index], out _) : DrawClass.NoCounterpart;
            _positional[(int)drawClass]++;
            if (drawClass == DrawClass.Pipeline)
            {
                ref readonly var a = ref draws[index];
                ref readonly var b = ref before[index];
                if (a.PipelineHandle != b.PipelineHandle) _pipelineBy[0]++;
                if (a.Programs != b.Programs) _pipelineBy[1]++;
                if (a.Dynamic != b.Dynamic) _pipelineBy[2]++;
                if (a.Layout != b.Layout) _pipelineBy[3]++;
            }

            if (drawClass <= DrawClass.Relocated)
            {
                run++;
            }
            else
            {
                CloseRun(run);
                run = 0;
            }
        }

        CloseRun(run);

        foreach (var start in frame.PassStarts)
        {
            _passStarts++;
            if (previous.PassStarts.Contains(start))
            {
                _passStartsSame++;
            }
        }

        // Keyed: full key (targets, pipeline, images, geometry), then without geometry, then without images.
        Span<int> matched = draws.Length <= 16384 ? stackalloc int[draws.Length] : new int[draws.Length];
        matched.Fill(-1);
        for (var level = 0; level < 3; level++)
        {
            _keyIndex.Clear();
            _keyCount.Clear();
            for (var index = 0; index < before.Length; index++)
            {
                var key = KeyOf(in before[index], level);
                ref var count = ref CollectionsMarshal.GetValueRefOrAddDefault(_keyCount, key, out _);
                _keyIndex[Mix(key, (ulong)count)] = index;
                count++;
            }

            _keyCount.Clear();
            for (var index = 0; index < draws.Length; index++)
            {
                var key = KeyOf(in draws[index], level);
                ref var count = ref CollectionsMarshal.GetValueRefOrAddDefault(_keyCount, key, out _);
                var occurrence = count++;
                if (matched[index] >= 0 || !_keyIndex.TryGetValue(Mix(key, (ulong)occurrence), out var found))
                {
                    continue;
                }

                matched[index] = level;
                var drawClass = level switch
                {
                    0 => Classify(in draws[index], in before[found], out _),
                    1 => DrawClass.Geometry,
                    _ => DrawClass.Images,
                };
                _keyed[(int)drawClass]++;
            }
        }

        foreach (var level in matched)
        {
            if (level < 0)
            {
                _keyed[(int)DrawClass.NoCounterpart]++;
            }
        }
    }

    private static ulong KeyOf(in DrawFact draw, int level) => level switch
    {
        0 => Mix(Mix(Mix(draw.Target, draw.Pipeline), draw.Images), draw.Geometry),
        1 => Mix(Mix(draw.Target, draw.Pipeline), draw.Images),
        _ => Mix(draw.Target, draw.Pipeline),
    };

    private void CloseRun(int run)
    {
        for (var bucket = 0; bucket < RunBuckets.Length; bucket++)
        {
            if (run >= RunBuckets[bucket])
            {
                _runDraws[bucket] += run;
            }
        }
    }

    private void Count(DrawClass drawClass, in DrawFact draw)
    {
        _classes[(int)drawClass]++;
        if (draw.Replayed)
        {
            _replayedByClass[(int)drawClass]++;
        }

        if (draw.Truncated)
        {
            _truncatedDraws++;
        }
    }

    /// <summary>The worst way <paramref name="current"/> differs from <paramref name="counterpart"/>.</summary>
    internal static DrawClass Classify(in DrawFact current, in DrawFact counterpart, out ContentKinds kinds)
    {
        kinds = ContentKinds.None;
        if (current.Target != counterpart.Target)
        {
            return DrawClass.Target;
        }

        if (current.Pipeline != counterpart.Pipeline)
        {
            return DrawClass.Pipeline;
        }

        if (current.Images != counterpart.Images)
        {
            return DrawClass.Images;
        }

        if (current.Geometry != counterpart.Geometry)
        {
            return DrawClass.Geometry;
        }

        var moved = current.Addresses != counterpart.Addresses;
        if (current.ConstantBytes != counterpart.ConstantBytes) kinds |= ContentKinds.Constant;
        if (current.OtherBytes != counterpart.OtherBytes) kinds |= ContentKinds.Other;
        if (current.VertexBytes != counterpart.VertexBytes) kinds |= ContentKinds.Vertex;
        if (current.IndexBytes != counterpart.IndexBytes) kinds |= ContentKinds.Index;
        // User data that changed while no range moved holds inline constants; with a range moving it is the pointers.
        if (current.UserData != counterpart.UserData && !moved) kinds |= ContentKinds.UserData;
        if (kinds != ContentKinds.None)
        {
            return DrawClass.Contents;
        }

        return moved || current.UserData != counterpart.UserData ? DrawClass.Relocated : DrawClass.Identical;
    }

    private string TakeReport()
    {
        var frames = Math.Max(1, _frames);
        var draws = Math.Max(1, _draws);
        var builder = new StringBuilder(1024);
        builder.Append(FormattableString.Invariant(
            $"[GPU][DRAW-IDENTITY] frames={_frames} draws/frame={(double)_draws / frames:F0} passes/frame={(double)_passes / frames:F1} classes(%,/frame)="));
        for (var index = 0; index < _classes.Length; index++)
        {
            builder.Append(FormattableString.Invariant(
                $"{(index == 0 ? "" : ",")}{ClassNames[index]}:{100.0 * _classes[index] / draws:F1}/{(double)_classes[index] / frames:F0}"));
        }

        builder.Append(" replayed/frame=");
        for (var index = 0; index < _replayedByClass.Length; index++)
        {
            builder.Append(FormattableString.Invariant($"{(index == 0 ? "" : ",")}{ClassNames[index]}:{(double)_replayedByClass[index] / frames:F0}"));
        }

        builder.Append(FormattableString.Invariant(
            $" contents_by/frame=const:{_contentKinds[0] / (double)frames:F0},other:{_contentKinds[1] / (double)frames:F0},vertex:{_contentKinds[2] / (double)frames:F0},index:{_contentKinds[3] / (double)frames:F0},user_data:{_contentKinds[4] / (double)frames:F0}"));
        builder.Append(FormattableString.Invariant(
            $" passes/frame matched={(double)_passesMatched / frames:F1} from_n_minus_2={(double)_passesFromBeforePrevious / frames:F1}({(double)_drawsInPassesFromBeforePrevious / frames:F0} draws) same_count={(double)_passesSameCount / frames:F1} targets_same={(double)_passesTargetsSame / frames:F1} ops_same={(double)_passesOpsSame / frames:F1} repeat(passes/draws/%draws)="));
        for (var set = 0; set < RepeatNames.Length; set++)
        {
            builder.Append(FormattableString.Invariant(
                $"{(set == 0 ? "" : ",")}{RepeatNames[set]}:{(double)_passesRepeat[set] / frames:F1}/{(double)_drawsInRepeat[set] / frames:F0}/{100.0 * _drawsInRepeat[set] / draws:F1}"));
        }

        AppendClasses(builder, " frame_pos(%)=", _positional, draws);
        AppendClasses(builder, " keyed(%)=", _keyed, draws);
        builder.Append(FormattableString.Invariant(
            $" pipeline_by/frame=handle:{_pipelineBy[0] / (double)frames:F0},programs:{_pipelineBy[1] / (double)frames:F0},dynamic:{_pipelineBy[2] / (double)frames:F0},layout:{_pipelineBy[3] / (double)frames:F0}"));
        builder.Append(FormattableString.Invariant(
            $" runs_le_relocated(%draws)=ge8:{100.0 * _runDraws[0] / draws:F1},ge64:{100.0 * _runDraws[1] / draws:F1},ge256:{100.0 * _runDraws[2] / draws:F1} pass_starts_same={100.0 * _passStartsSame / Math.Max(1, _passStarts):F1}%"));
        builder.Append(FormattableString.Invariant(
            $" hashed/frame={(double)_rangesHashed / frames:F0} ranges {(double)_bytesHashed / frames / (1 << 20):F1} MiB truncated={(double)_truncatedRanges / frames:F1} ranges/{(double)_truncatedDraws / frames:F0} draws read_failed={_readFailures} ops/frame={(double)_ops / frames:F0} outside_pass={_drawsOutsidePass} census_ms/frame={Stopwatch.GetElapsedTime(0, _censusTicks).TotalMilliseconds / frames:F1}"));

        _frames = _draws = _passes = _passesMatched = _passesFromBeforePrevious = _drawsInPassesFromBeforePrevious = 0;
        _passesSameCount = _passesTargetsSame = _passesOpsSame = 0;
        _rangesHashed = _bytesHashed = _truncatedRanges = _truncatedDraws = _readFailures = _ops = _drawsOutsidePass = _censusTicks = 0;
        Array.Clear(_classes);
        Array.Clear(_positional);
        Array.Clear(_keyed);
        Array.Clear(_pipelineBy);
        Array.Clear(_runDraws);
        _passStarts = _passStartsSame = 0;
        Array.Clear(_replayedByClass);
        Array.Clear(_contentKinds);
        Array.Clear(_passesRepeat);
        Array.Clear(_drawsInRepeat);
        _windowStart = Stopwatch.GetTimestamp();
        return builder.ToString();
    }

    private static void AppendClasses(StringBuilder builder, string label, long[] counts, long draws)
    {
        builder.Append(label);
        for (var index = 0; index < counts.Length; index++)
        {
            builder.Append(FormattableString.Invariant($"{(index == 0 ? "" : ",")}{ClassNames[index]}:{100.0 * counts[index] / draws:F1}"));
        }
    }

    internal static ulong Mix(ulong hash, ulong value)
    {
        hash ^= value + 0x9E3779B97F4A7C15ul + (hash << 6) + (hash >> 2);
        return hash * 0xBF58476D1CE4E5B9ul;
    }

    // Test seam: feed facts and flips without a host.
    internal void NoteDrawForTest(long passSerial, ulong targetKey, in DrawFact fact)
    {
        lock (_gate)
        {
            NoteDraw(passSerial, targetKey, in fact);
        }
    }

    internal string CloseFrameForTest()
    {
        lock (_gate)
        {
            ShiftFrames();
            return _frames > 0 ? TakeReport() : "";
        }
    }

    internal void NoteOpForTest(long passSerial, int kind)
    {
        lock (_gate)
        {
            NoteOp(passSerial, kind, CurrentPassDrawCount(passSerial));
        }
    }
}

/// <summary>The flip hook of the draw identity census for hosts outside this assembly (MetalRenderHost.CaptureFlip).</summary>
public static class DrawIdentityFlips
{
    public static bool Enabled => DrawIdentityCensus.Enabled;

    public static void Note() => DrawIdentityCensus.NoteFlip();
}
