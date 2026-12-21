// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Text;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// Diagnostic (SHARPEMU_TRACE_DRAW_REPLAY_CLASSES=1): what a draw differs in from the draw a replay could start from.
/// It sizes a wider draw replay before one is built and changes nothing that is drawn or bound.
///
/// Each draw is compared with two baselines: the previous draw the recorder saw (what RenderRecorder.TryReplayDraw
/// starts from) and the previous draw of the same vertex/pixel program pair (what a per-program replay cache would
/// start from). The comparison covers what TryReplayDraw compares (programs, descriptor words, flattened table,
/// device-address ranges, the rest of the stage, vertex input, targets) and, separately, what it does not have to
/// (user data, index buffer, render pass, items in between). Whether the draw could seal a replay basis at all,
/// whatever it is compared with, is the Ineligible bit; its reasons are counted on their own.
/// </summary>
internal sealed class DrawReplayClassifier
{
    internal static readonly bool Enabled = Environment.GetEnvironmentVariable("SHARPEMU_TRACE_DRAW_REPLAY_CLASSES") == "1";

    [Flags]
    internal enum Diff : uint
    {
        None = 0,
        Programs = 1u << 0,           // vertex or pixel program, shader base or pixel-active differ
        Images = 1u << 1,             // image descriptor words of either stage
        Samplers = 1u << 2,           // sampler words of either stage
        VertexBufferAddress = 1u << 3, // a vertex-stage V# has another base address (word 0, word 1 bits 0-15)
        VertexBufferSize = 1u << 4,   // a vertex-stage V# has another record count (word 2)
        VertexBufferLayout = 1u << 5, // a vertex-stage V# has another stride or format, or the stage another V# count
        PixelBufferAddress = 1u << 6,
        PixelBufferSize = 1u << 7,
        PixelBufferLayout = 1u << 8,
        Table = 1u << 9,              // flattened resource table words of either stage
        Ranges = 1u << 10,            // device-address ranges of either stage
        Extras = 1u << 11,            // thread limits, mesh, tessellation, call arguments, heaps, mip statistics
        UserData = 1u << 12,          // user data of either stage (TryReplayDraw re-patches it already)
        VertexInput = 1u << 13,       // fetch streams or attributes (SameVertexInput)
        Index = 1u << 14,             // index buffer address, size or type (re-acquired by a replay already)
        Targets = 1u << 15,           // target version: the target registers' values
        Pass = 1u << 16,              // another render pass (the host's capture is per pass)
        Gap = 1u << 17,               // other command-thread items ran since the baseline (a replay needs none)
        Ineligible = 1u << 18,        // the draw could not seal a basis even with a table rewrite (see the reasons)
    }

    internal const int DiffBits = 19;

    private static readonly string[] DiffNames =
    [
        "programs", "images", "samplers", "vbuf_addr", "vbuf_size", "vbuf_layout", "pbuf_addr", "pbuf_size", "pbuf_layout", "table",
        "ranges", "extras",
        "user_data", "vertex_input", "index", "targets", "pass", "gap", "ineligible",
    ];

    /// <summary>What one draw binds, as far as replay is concerned.</summary>
    internal struct Snapshot
    {
        public ShaderStageResources Vertex;
        public ShaderStageResources Pixel;
        public bool PixelActive;
        public VertexInputBuffer[] VertexBuffers;
        public VertexAttributeResource[] VertexAttributes;
        public ulong IndexAddress;
        public ulong IndexSize;
        public int IndexType;
        public uint TargetVersion;
        public long PassSerial;
        public long Sequence;
        public bool Valid;
    }

    private const int MaxPairs = 16384;
    private static readonly long[] _previous = new long[1 << DiffBits];
    private static readonly long[] _sameProgram = new long[1 << DiffBits];
    private static long _firstOfPair;
    private static long _noBaseline;
    private static readonly Dictionary<string, long> _ineligibleReasons = new(StringComparer.Ordinal);
    private static readonly object _reasonLock = new();

    private Snapshot _last;
    private readonly Dictionary<(ShaderProgramInfo Vertex, ShaderProgramInfo? Pixel), Snapshot> _byPrograms = new();
    private readonly Dictionary<ShaderProgramInfo, string?> _programReasons = new(ReferenceEqualityComparer.Instance);

    /// <summary>Counts the draw against both baselines and makes it the new baseline of each.</summary>
    internal void Classify(in Snapshot current, string? drawRefusal, Func<ShaderProgramInfo, string?> programReason)
    {
        string? reason = drawRefusal;
        if (reason is null && current.Vertex.Program is { } vertexProgram)
        {
            reason = ReasonOf(vertexProgram, "v:", programReason);
        }

        if (reason is null && current.PixelActive && current.Pixel.Program is { } pixelProgram)
        {
            reason = ReasonOf(pixelProgram, "p:", programReason);
        }

        if (current.Vertex.Program is null)
        {
            reason ??= "v:no_program";
        }

        var ineligible = reason is null ? Diff.None : Diff.Ineligible;
        if (reason is not null)
        {
            lock (_reasonLock)
            {
                CollectionsMarshal.GetValueRefOrAddDefault(_ineligibleReasons, reason, out _)++;
            }
        }

        if (_last.Valid)
        {
            Interlocked.Increment(ref _previous[(int)(Compare(in current, in _last) | ineligible)]);
        }
        else
        {
            Interlocked.Increment(ref _noBaseline);
        }

        _last = current;
        _last.Valid = true;

        if (current.Vertex.Program is null)
        {
            return;
        }

        if (_byPrograms.Count >= MaxPairs)
        {
            _byPrograms.Clear();
        }

        ref var kept = ref CollectionsMarshal.GetValueRefOrAddDefault(
            _byPrograms, (current.Vertex.Program, current.PixelActive ? current.Pixel.Program : null), out var exists);
        if (exists)
        {
            Interlocked.Increment(ref _sameProgram[(int)(Compare(in current, in kept) | ineligible)]);
        }
        else
        {
            Interlocked.Increment(ref _firstOfPair);
        }

        kept = current;
        kept.Valid = true;
    }

    private string? ReasonOf(ShaderProgramInfo program, string prefix, Func<ShaderProgramInfo, string?> programReason)
    {
        if (!_programReasons.TryGetValue(program, out var reason))
        {
            reason = programReason(program) is { } found ? prefix + found : null;
            _programReasons[program] = reason;
        }

        return reason;
    }

    /// <summary>Every way <paramref name="current"/> differs from <paramref name="kept"/> (Ineligible is never set here).</summary>
    internal static Diff Compare(in Snapshot current, in Snapshot kept)
    {
        var diff = Diff.None;
        if (!ReferenceEquals(current.Vertex.Program, kept.Vertex.Program) || current.Vertex.ShaderBase != kept.Vertex.ShaderBase ||
            current.PixelActive != kept.PixelActive ||
            (current.PixelActive && (!ReferenceEquals(current.Pixel.Program, kept.Pixel.Program) || current.Pixel.ShaderBase != kept.Pixel.ShaderBase)))
        {
            diff |= Diff.Programs;
        }

        diff |= CompareStage(in current.Vertex, in kept.Vertex, Diff.VertexBufferAddress);
        if (current.PixelActive && kept.PixelActive)
        {
            diff |= CompareStage(in current.Pixel, in kept.Pixel, Diff.PixelBufferAddress);
        }

        if (!SameSpan(current.VertexBuffers, kept.VertexBuffers) || !SameSpan(current.VertexAttributes, kept.VertexAttributes))
        {
            diff |= Diff.VertexInput;
        }

        if (current.IndexAddress != kept.IndexAddress || current.IndexSize != kept.IndexSize || current.IndexType != kept.IndexType)
        {
            diff |= Diff.Index;
        }

        if (current.TargetVersion != kept.TargetVersion)
        {
            diff |= Diff.Targets;
        }

        if (current.PassSerial != kept.PassSerial)
        {
            diff |= Diff.Pass;
        }

        if (current.Sequence == 0 || current.Sequence != kept.Sequence + 1)
        {
            diff |= Diff.Gap;
        }

        return diff;
    }

    private static Diff CompareStage(in ShaderStageResources current, in ShaderStageResources kept, Diff bufferAddress)
    {
        var diff = Diff.None;
        if (current.ThreadLimits != kept.ThreadLimits || current.MeshDraw != kept.MeshDraw ||
            current.TessellationData is { Length: > 0 } || kept.TessellationData is { Length: > 0 } ||
            !(current.CallArguments ?? []).AsSpan().SequenceEqual(kept.CallArguments ?? []))
        {
            diff |= Diff.Extras;
        }

        var resources = current.Resources;
        var keptResources = kept.Resources;
        if (ReferenceEquals(resources, keptResources))
        {
            return diff;
        }

        if (resources is null || keptResources is null)
        {
            return diff | Diff.Extras;
        }

        if (!SameWordSets(resources.Images, keptResources.Images))
        {
            diff |= Diff.Images;
        }

        if (!SameWordSets(resources.Samplers, keptResources.Samplers))
        {
            diff |= Diff.Samplers;
        }

        diff |= CompareBuffers(resources.Buffers, keptResources.Buffers, bufferAddress);
        if (!resources.FlattenedResourceTable.AsSpan().SequenceEqual(keptResources.FlattenedResourceTable))
        {
            diff |= Diff.Table;
        }

        if (!SameSpan(resources.DeviceAddressRanges, keptResources.DeviceAddressRanges))
        {
            diff |= Diff.Ranges;
        }

        if (resources.Heaps.Length != 0 || keptResources.Heaps.Length != 0 ||
            !(resources.MipStatistics ?? []).AsSpan().SequenceEqual(keptResources.MipStatistics ?? []))
        {
            diff |= Diff.Extras;
        }

        if (!SameSpan(resources.UserData, keptResources.UserData))
        {
            diff |= Diff.UserData;
        }

        return diff;
    }

    // What the stage's V#s differ in: the base address (word 0, word 1 bits 0-15), the record count (word 2), or the
    // layout (stride in word 1 bits 16-29 and swizzle, format word 3, or the number of V#s). The three bits are
    // address, address << 1 and address << 2.
    internal static Diff CompareBuffers(uint[][] current, uint[][] kept, Diff address)
    {
        var size = (Diff)((uint)address << 1);
        var layout = (Diff)((uint)address << 2);
        if (ReferenceEquals(current, kept))
        {
            return Diff.None;
        }

        if (current.Length != kept.Length)
        {
            return layout;
        }

        var diff = Diff.None;
        for (var index = 0; index < current.Length; index++)
        {
            var words = current[index];
            var keptWords = kept[index];
            if (ReferenceEquals(words, keptWords) || words.AsSpan().SequenceEqual(keptWords))
            {
                continue;
            }

            if (words.Length != keptWords.Length || words.Length < 4 || !words.AsSpan(3).SequenceEqual(keptWords.AsSpan(3)) ||
                (words[1] >> 16) != (keptWords[1] >> 16))
            {
                diff |= layout;
                continue;
            }

            if (words[0] != keptWords[0] || (words[1] & 0xFFFF) != (keptWords[1] & 0xFFFF))
            {
                diff |= address;
            }

            if (words[2] != keptWords[2])
            {
                diff |= size;
            }
        }

        return diff;
    }

    private static bool SameWordSets(uint[][] current, uint[][] kept)
    {
        if (ReferenceEquals(current, kept))
        {
            return true;
        }

        if (current.Length != kept.Length)
        {
            return false;
        }

        for (var index = 0; index < current.Length; index++)
        {
            if (!ReferenceEquals(current[index], kept[index]) && !current[index].AsSpan().SequenceEqual(kept[index]))
            {
                return false;
            }
        }

        return true;
    }

    private static bool SameSpan<T>(T[]? current, T[]? kept) where T : IEquatable<T> =>
        ReferenceEquals(current, kept) || (current ?? []).AsSpan().SequenceEqual(kept ?? []);

    internal static string Describe(Diff diff)
    {
        if (diff == Diff.None)
        {
            return "same";
        }

        var builder = new StringBuilder();
        for (var bit = 0; bit < DiffBits; bit++)
        {
            if (((uint)diff & (1u << bit)) != 0)
            {
                builder.Append(builder.Length == 0 ? "" : "+").Append(DiffNames[bit]);
            }
        }

        return builder.ToString();
    }

    /// <summary>The counts since the last call: every non-empty class of both baselines, and the ineligibility reasons.</summary>
    internal static string TakeReport()
    {
        if (!Enabled)
        {
            return string.Empty;
        }

        var builder = new StringBuilder("[GPU][REPLAY-CLASSES]");
        builder.Append(" no_baseline=").Append(Interlocked.Exchange(ref _noBaseline, 0));
        builder.Append(" first_of_pair=").Append(Interlocked.Exchange(ref _firstOfPair, 0));
        AppendHistogram(builder, " prev=(", _previous);
        AppendHistogram(builder, " same_program=(", _sameProgram);
        builder.Append(" ineligible=(");
        lock (_reasonLock)
        {
            var first = true;
            foreach (var (reason, count) in _ineligibleReasons)
            {
                if (count == 0)
                {
                    continue;
                }

                builder.Append(first ? "" : ",").Append(reason).Append(':').Append(count);
                first = false;
            }

            _ineligibleReasons.Clear();
        }

        return builder.Append(')').ToString();
    }

    private static void AppendHistogram(StringBuilder builder, string prefix, long[] counts)
    {
        var entries = new List<(long Count, int Mask)>();
        long total = 0;
        for (var mask = 0; mask < counts.Length; mask++)
        {
            if (Volatile.Read(ref counts[mask]) == 0)
            {
                continue;
            }

            var count = Interlocked.Exchange(ref counts[mask], 0);
            total += count;
            entries.Add((count, mask));
        }

        entries.Sort(static (left, right) => right.Count.CompareTo(left.Count));
        builder.Append(prefix).Append("total=").Append(total);
        foreach (var (count, mask) in entries)
        {
            builder.Append(',').Append(Describe((Diff)mask)).Append(':').Append(count);
        }

        builder.Append(')');
    }
}
