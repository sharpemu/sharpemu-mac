// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.ShaderCompiler.Resources;

// Resolves a plan against one draw: descriptor sources, indirect image tables and the
// specialization. Both outputs change only when the whole materialisation succeeds.
public static partial class ResourceMaterializer
{
    private const ulong AddressMask = 0x0000_FFFF_FFFF_FFFFul;
    private const ulong MaxIndirectImageProbes = 65536;

    /// <summary>The most entries a V#-described image table is read through a device handle table with.</summary>
    public const ulong MaxBindlessImageEntries = 1 << 20;

    /// <summary>The most class variants one bindless access switches over.</summary>
    public const int MaxBindlessImageVariants = 8;
    // The smallest and largest layouts of a table selected by a loop counter; see FitSharedImageTables.
    private const int MinSharedCandidates = 8;
    internal const int MaxSharedCandidates = 256;
    private const int MinSharedKeyCapacity = 32;
    private const int MaxSharedKeyCapacity = 1024;

    // Written to standard error like every specialization refusal; the host turns it
    // into its fatal.
    public static Action<string> SpecializationFailed { get; set; } = message => Console.Error.WriteLine($"shader resource specialization failed: {message}");

    internal sealed class IndirectImageTable
    {
        public uint Resource;
        public List<uint> Keys = [];
        public List<uint> Candidates = [];
        public List<DescriptorWords> Descriptors = [];
        public uint[] MaterialDescriptor = [];
        public uint[] HeapDescriptor = [];
        public uint SelectorStride;
        public uint SelectorOffset;
        public bool Shared;
        public IndirectImageSelector? FixedDense;
        public int KeyCapacity;
        public IndirectSelectorDiagnostic? SelectorDiagnostic;
        // The search has no analysis of the values its selector takes, so it reads every key the table holds.
        public bool UnboundedSelector;
        // A counted loop's records (ResourceRuntimeInputs.NullsOffClassLoopRecords): one whose texture is of another
        // class reads as null.
        public bool LoopSelected;
    }

    // A counted loop's counter against its bound, ordered as the loop's comparison orders them.
    internal static bool CounterWithinLimit(uint counter, uint bound, bool inclusive, bool signed) =>
        signed
            ? inclusive ? (int)counter <= (int)bound : (int)counter < (int)bound
            : inclusive ? counter <= bound : counter < bound;

    // Direct candidates in record order over a table whose end the guest does not state (DirectRecordsMayEnd):
    // the records the host can read are a prefix, found by a binary search, and read together; the first record
    // past the end of the guest's table and every later one read as null.
    private static bool TryReadRecordsUpToTheEnd(ShaderResourcePlan plan, uint[] sources, ResourceRuntimeInputs inputs,
        out List<DescriptorWords> descriptors)
    {
        bool Readable(int index) =>
            RuntimeValueEvaluator.EvaluateSources(plan, [sources[index]], inputs, [], evaluateTable: false, out _, out _);

        var readable = 0;
        if (sources.Length != 0 && Readable(0))
        {
            var low = 1;
            var high = sources.Length;
            while (low < high)
            {
                var middle = low + (high - low) / 2;
                if (Readable(middle)) low = middle + 1;
                else high = middle;
            }
            readable = low;
        }

        descriptors = [];
        if (readable != 0 &&
            !RuntimeValueEvaluator.EvaluateSources(plan, sources[..readable], inputs, [], evaluateTable: false, out descriptors, out _))
        {
            // A hole inside the table: one at a time.
            descriptors = sources[..readable].Select(source =>
                RuntimeValueEvaluator.EvaluateSources(plan, [source], inputs, [], evaluateTable: false, out var one, out _)
                    ? one[0] : DescriptorWords.Empty(8)).ToList();
        }

        for (var index = readable; index < sources.Length; index++)
            descriptors.Add(DescriptorWords.Empty(8));
        return true;
    }

    private sealed class MaterializedSnapshot
    {
        public uint[][] Buffers = [];
        public uint[][] Images = [];
        public uint[][] Samplers = [];
        public uint[] FlattenedTable = [];
        public uint[] UserData = [];
        public List<IndirectImageTable> IndirectImages = [];
        public List<BufferCandidateTable> BufferCandidateTables = [];
        public List<BindlessImageEntries> BindlessImages = [];
        public BindlessImageTable[] BindlessTables = [];
        public BindlessHeapDescriptor[] Heaps = [];
        public ResourceSpecialization? CompactImageSpecialization;
    }

    // A V#-described image table read for one draw: the distinct usable descriptors it holds
    // and, per entry, the one it names (NullEntry for a null or unusable one).
    private sealed class BindlessImageEntries
    {
        public uint Resource;
        public ulong Address;
        public uint DynamicOffsetBase;
        public uint RecordStride = 32;
        public List<uint[]> Descriptors = [];
        public int[] Entries = [];
        // Entries read as null before classification, by reason.
        public Dictionary<string, int> Nulls = [];
        // The memo of the table these entries came from, when its words were all read.
        public BindlessTableMemo? Memo;
    }

    // The last bindless table read at an address, kept while its guest words stay the same. Sorting
    // tens of thousands of descriptors into distinct ones and classes costs tens of milliseconds a
    // draw, and the host reuses a table's device handles only for the same BindlessImageTable object.
    private sealed class BindlessTableMemo
    {
        public required uint[] Words;
        public required List<uint[]> Descriptors;
        public required int[] Entries;
        public required Dictionary<string, int> Nulls;
        // The classifications of the accesses that read the table, by what each read of its access besides the
        // words: the resource, dimension and swizzle. A few shaders often share one table.
        public readonly List<((uint Resource, ImageDimension Dimension, uint Swizzle) Access, BindlessClassification Classification)> Classes = [];
    }

    // Diagnostics: bindless table memo hits, words that changed, keys not kept, and tables not wholly read.
    public static long BindlessMemoHits, BindlessMemoChanged, BindlessMemoAbsent, BindlessMemoUnread, BindlessMemoClassHits;

    // A table of records (RecordStride above 32) is kept whatever its size: each of a material's textures is a table
    // of its own, and the host would make every draw's device handles anew.
    private const int BindlessMemoMinEntries = 256;
    private const int BindlessMemoCapacity = 512;
    // The words the kept tables hold together (128 MiB): a few descriptor heaps of 65536 entries fill it.
    private const long BindlessMemoWordBudget = 32L << 20;
    private static long BindlessMemoWords;
    private static readonly Dictionary<(ulong Address, ulong Entries, bool R128, uint DynamicOffsetBase, uint RecordStride), BindlessTableMemo> BindlessMemos = [];

    // SHARPEMU_TRACE_BINDLESS_TABLES=1: each V#-described table's reach - the V#, its offset and record stride, the key
    // bound and the entries enumerated - so a table cut short can be told from one the guest made small.
    private static readonly bool TraceBindlessTables =
        Environment.GetEnvironmentVariable("SHARPEMU_TRACE_BINDLESS_TABLES") == "1";
    private static readonly Lock BindlessMemoGate = new();

    // One bounded runtime V# table resolved for this draw: the distinct candidate descriptors
    // and the run-time offset -> candidate mapping the emitter searches.
    private sealed class BufferCandidateTable
    {
        public int MemoryIndex;
        public List<uint> Keys = [];
        public List<uint> Candidates = [];
        public List<DescriptorWords> Descriptors = [];
    }

    public static bool Materialize(
        ShaderResourcePlan plan,
        ResourceRuntimeInputs inputs,
        ref ResourceSnapshot snapshot,
        ref ResourceSpecialization specialization,
        Action<IndirectImageFailure>? captureIndirectImageFailure = null)
        => Materialize(plan, inputs, ref snapshot, ref specialization, out _, captureIndirectImageFailure);

    public static bool Materialize(
        ShaderResourcePlan plan,
        ResourceRuntimeInputs inputs,
        ref ResourceSnapshot snapshot,
        ref ResourceSpecialization specialization,
        out ResourceMaterializationFailure failure,
        Action<IndirectImageFailure>? captureIndirectImageFailure = null) =>
        Materialize(plan, inputs, ref snapshot, ref specialization, out failure, captureIndirectImageFailure, remembers: false);

    // remembers: the specialization may come from, and be kept for, other materializations of the plan with the same words
    // (ResourceMaterializer.Unkept.cs).
    private static bool Materialize(
        ShaderResourcePlan plan,
        ResourceRuntimeInputs inputs,
        ref ResourceSnapshot snapshot,
        ref ResourceSpecialization specialization,
        out ResourceMaterializationFailure failure,
        Action<IndirectImageFailure>? captureIndirectImageFailure,
        bool remembers)
    {
        using var independent = new IndependentReads();
        using var totalProfile = ResourceMaterializationProfile.Measure(ResourceMaterializationProfile.Phase.Total);
        if (!MaterializeSnapshot(plan, inputs, captureIndirectImageFailure is not null, out var materialized, out var programRanges, out failure))
        {
            return Fail();
        }
        if (plan.NormalizeBufferDescriptor is { } normalize)
        {
            for (var index = 0; index < materialized.Buffers.Length; index++)
                materialized.Buffers[index] = normalize(materialized.Buffers[index]);
            foreach (var candidates in materialized.BufferCandidateTables)
                for (var index = 0; index < candidates.Descriptors.Count; index++)
                    candidates.Descriptors[index] = new DescriptorWords(normalize(candidates.Descriptors[index].Dwords));
        }

        // The written ranges follow the table reads so every store can check its own.
        DeviceAddressRange[] ranges;
        using (ResourceMaterializationProfile.Measure(ResourceMaterializationProfile.Phase.DeviceAddressRanges))
            ranges = programRanges ?? DeviceAddressRangePlanner.Evaluate(plan, inputs);
        foreach (var range in ranges)
        {
            if (!plan.WrittenRangeSlotByHandle.TryGetValue(range.Handle, out var slot))
            {
                continue;
            }

            var offset = (int)slot;
            materialized.FlattenedTable[offset] = (uint)range.Base;
            materialized.FlattenedTable[offset + 1] = (uint)(range.Base >> 32);
            materialized.FlattenedTable[offset + 2] = (uint)Math.Min(range.Size, uint.MaxValue);
        }

        var guard = !remembers && SpecializationGuards && plan.NormalizeImageDescriptor is null ? Volatile.Read(ref plan.SpecializationGuard) : null;
        MaterializedSnapshot nextSnapshot;
        ResourceSpecialization nextSpecialization;
        if (guard is not null && MatchesGuard(plan, materialized, guard))
        {
            using var guardProfile = ResourceMaterializationProfile.Measure(ResourceMaterializationProfile.Phase.SpecializationGuardHit);
            ApplyGuard(materialized, guard);
            nextSnapshot = materialized;
            nextSpecialization = guard.Specialization.Clone();
        }
        else if (remembers)
        {
            if (!SpecializeThroughMemo(plan, materialized, out nextSpecialization, out failure))
            {
                return Fail();
            }

            nextSnapshot = materialized;
        }
        else
        {
            // A guard is only kept when guards are on; the Metal backend turns them off, and
            // capturing one anyway copied every descriptor of every miss for nothing. A plan whose
            // image descriptors a frontend normalizes keeps none either.
            var candidate = SpecializationGuards && plan.NormalizeImageDescriptor is null ? CaptureGuard(plan, materialized) : null;
            var originalSamplers = materialized.Samplers;
            if (!BuildSpecialization(plan, materialized, out nextSnapshot, out nextSpecialization, out failure, captureIndirectImageFailure))
                return Fail();
            if (SpecializationGuards && candidate is not null && MatchesGuard(plan, materialized, candidate, checkSamplers: false))
            {
                candidate.SamplerSources = materialized.Samplers.Select(words => Array.FindIndex(originalSamplers,
                    original => ReferenceEquals(original, words))).ToArray();
                if (candidate.SamplerSources.All(index => index >= 0))
                {
                    candidate.Specialization = nextSpecialization.Clone();
                    Volatile.Write(ref plan.SpecializationGuard, candidate);
                }
            }
        }

        using var outputProfile = ResourceMaterializationProfile.Measure(ResourceMaterializationProfile.Phase.OutputAssembly);
        snapshot = new ResourceSnapshot
        {
            Buffers = nextSnapshot.Buffers,
            Images = nextSnapshot.Images,
            Samplers = nextSnapshot.Samplers,
            FlattenedResourceTable = nextSnapshot.FlattenedTable,
            UserData = nextSnapshot.UserData,
            DeviceAddressRanges = ranges,
            BindlessImages = nextSnapshot.BindlessTables,
            Heaps = nextSnapshot.Heaps,
            CompactImageSpecialization = nextSnapshot.CompactImageSpecialization,
        };
        ReturnMaterialized(nextSnapshot);
        specialization = nextSpecialization;
        failure = ResourceMaterializationFailure.None;
        MaterializedCheck?.Invoke(plan, inputs, snapshot, specialization);
        return true;
    }

    // The words BuildSpecialization reads, with the specialization and the specialized image and
    // sampler arrays they produced; a draw whose words match takes all three unchanged.
    private sealed class SpecializationMemo
    {
        public required uint[][] KeyImages;
        public required uint[][] KeySamplers;
        public required uint[] KeyBuffers;
        public required uint[][] Buffers;
        public required uint[] FlattenedTable;
        public required uint[][] Images;
        public required uint[][] Samplers;
        public required ResourceSpecialization Specialization;
        // SpecializationKeyHash of the key words.
        public required ulong Hash;
        private int _distinctFirstWords;

        // MatchesOutput and MatchesMemo have compared every non-statistics bit. If word zero
        // distinguishes every descriptor, changing words five and six cannot create an alias.
        // (Mip statistics are not part of the specialization here: ApplyTo sets their eligibility from the plan and the
        // shader reads the bound T#'s enable bit at run time, so both statistics words are always ignored.)
        public bool StatisticsKeepGroups()
        {
            if (Specialization.ImageDescriptorGroups.Count != 0 || KeyImages.Length > 16) return Fail();
            if (KeyImages.Length <= 1) return true;
            var known = Volatile.Read(ref _distinctFirstWords);
            if (known != 0) return known > 0;
            for (int i = 0; i < KeyImages.Length; i++)
            {
                var words = KeyImages[i];
                if (words.Length == 0) return Fail();
                for (int j = 0; j < i; j++)
                    if (words[0] == KeyImages[j][0])
                    {
                        Volatile.Write(ref _distinctFirstWords, -1);
                        return Fail();
                    }
            }
            Volatile.Write(ref _distinctFirstWords, 1);
            return true;
        }
    }

    // A plan's memos, replaced in turn, and their key hashes, scanned before any key is compared. A pixel program
    // bound with one material table per draw sees a specialization per material: Demon's Souls-shaped draws cycle
    // through dozens per program, so the eight memos a plan kept before, each compared word by word in turn,
    // missed every such draw, and each miss rebuilt the specialization. A hash is written after its memo and a
    // match compares the memo's own, so a reader racing a replacement at most misses.
    private sealed class SpecializationMemoTable
    {
        public readonly ulong[] Hashes = new ulong[SpecializationMemoEntries];
        public readonly SpecializationMemo?[] Entries = new SpecializationMemo?[SpecializationMemoEntries];
    }

    private const int SpecializationMemoEntries = 64;

    // A program's memos differ in one or two of the descriptors their images have, and seldom in what those specialize. So a new one
    // takes over what is equal: the specialization of one of the last few, which also spares its users the compare, and the words of
    // the last one. Neither is ever written once a memo holds it: a hit hands both out. An open-world title's 9,300 memos held
    // half a million arrays of eight words.
    private const int SpecializationsCompared = 8;

    private static ResourceSpecialization ShareWithEarlier(SpecializationMemoTable memos, int slot, ResourceSpecialization built,
        uint[][] images, uint[][] samplers, uint[][] keyImages, uint[][] keySamplers)
    {
        if (EarlierMemo(memos, slot, 1) is { } last)
        {
            ShareWords(images, last.Images);
            ShareWords(samplers, last.Samplers);
        }

        // The key was copied because building may clear a descriptor. What it left alone is the same.
        ShareWords(keyImages, images);
        ShareWords(keySamplers, samplers);
        for (var back = 1; back <= SpecializationsCompared && EarlierMemo(memos, slot, back) is { } earlier; back++)
        {
            if (earlier.Specialization.Equals(built)) return earlier.Specialization;
        }

        return built;
    }

    private static SpecializationMemo? EarlierMemo(SpecializationMemoTable memos, int slot, int back) =>
        Volatile.Read(ref memos.Entries[(slot + SpecializationMemoEntries - back) % SpecializationMemoEntries]);

    private static void ShareWords(uint[][] words, uint[][] earlier)
    {
        for (var index = 0; index < Math.Min(words.Length, earlier.Length); index++)
        {
            if (words[index].AsSpan().SequenceEqual(earlier[index])) words[index] = earlier[index];
        }
    }

    private static ulong MixKey(ulong hash, uint word) => (hash ^ word) * 0x100000001B3UL;

    // The key words as MatchesOutput and MatchesMemo compare them: of each buffer the stride and the last word, of
    // each image every word but the mip statistics bits, of each sampler every word, and the counts.
    private static ulong MixImage(ulong hash, ReadOnlySpan<uint> words)
    {
        hash = MixKey(hash, (uint)words.Length);
        for (var word = 0; word < words.Length; word++)
        {
            var mask = word == 5 ? ResourceSnapshot.MipStatisticsEnableWordMask : word == 6 ? ResourceSnapshot.MipStatisticsSlotWordMask : 0u;
            hash = MixKey(hash, words[word] & ~mask);
        }

        return hash;
    }

    private static ulong MixSampler(ulong hash, ReadOnlySpan<uint> words)
    {
        hash = MixKey(hash, (uint)words.Length);
        foreach (var word in words) hash = MixKey(hash, word);
        return hash;
    }

    private static ulong SpecializationKeyHash(uint[][] images, uint[][] samplers, uint[] keyBuffers)
    {
        var hash = MixKey(MixKey(MixKey(0xCBF29CE484222325UL, (uint)(keyBuffers.Length / 2)), (uint)images.Length), (uint)samplers.Length);
        foreach (var word in keyBuffers) hash = MixKey(hash, word);
        foreach (var words in images) hash = MixImage(hash, words);
        foreach (var words in samplers) hash = MixSampler(hash, words);
        return hash;
    }

    // False when a buffer is not four words: no memo holds such a key.
    private static bool TrySpecializationKeyHash(MaterializationProgram.Output output, int bufferCount, int imageCount, int samplerCount,
        out ulong hash)
    {
        hash = MixKey(MixKey(MixKey(0xCBF29CE484222325UL, (uint)bufferCount), (uint)imageCount), (uint)samplerCount);
        for (var index = 0; index < bufferCount; index++)
        {
            var words = output.Source(index);
            if (words.Length != 4) return false;
            hash = MixKey(MixKey(hash, BufferMemoKey(words)), words[3]);
        }

        for (var index = 0; index < imageCount; index++) hash = MixImage(hash, output.Source(bufferCount + index));
        for (var index = 0; index < samplerCount; index++) hash = MixSampler(hash, output.Source(bufferCount + imageCount + index));
        return true;
    }

    private static bool TrySpecializationKeyHash(MaterializedSnapshot snapshot, out ulong hash)
    {
        hash = MixKey(MixKey(MixKey(0xCBF29CE484222325UL, (uint)snapshot.Buffers.Length), (uint)snapshot.Images.Length), (uint)snapshot.Samplers.Length);
        foreach (var words in snapshot.Buffers)
        {
            if (words.Length != 4) return false;
            hash = MixKey(MixKey(hash, BufferMemoKey(words)), words[3]);
        }

        foreach (var words in snapshot.Images) hash = MixImage(hash, words);
        foreach (var words in snapshot.Samplers) hash = MixSampler(hash, words);
        return true;
    }

    // The entries of the table whose key hash is the given one, in slot order from start; -1 past the last.
    private static int NextSpecializationMemo(SpecializationMemoTable table, ulong hash, int start)
    {
        var found = table.Hashes.AsSpan(start).IndexOf(hash);
        return found < 0 ? -1 : start + found;
    }

    internal static Action<ShaderResourcePlan, ResourceRuntimeInputs, ResourceSnapshot, ResourceSpecialization>? MaterializedCheck;

    private static readonly ThreadCounter _fastMaterializations = new();
    private static readonly ThreadCounter _fastSpecializationHits = new();
    private static readonly ThreadCounter _fastStatisticsHits = new();
    private static readonly ThreadCounter _fastBufferDescriptorsReused = new();
    private static readonly ThreadCounter _fastTableWordsReused = new();

    public static string TakeFastReport() => FormattableString.Invariant(
        $"fast_materializations={_fastMaterializations.Take()} fast_specialization_hits={_fastSpecializationHits.Take()} fast_statistics_hits={_fastStatisticsHits.Take()} fast_buffer_descriptors_reused={_fastBufferDescriptorsReused.Take()} fast_table_words_reused={_fastTableWordsReused.Take()}");

    // The plan a fast snapshot came from and the draw inputs it was evaluated with. The inputs object is refilled for
    // every lookup (ShaderProgramCache), so the draw's own user data, shader base and compute state are kept beside it:
    // revalidating with whatever the object held last evaluated another stage's or another draw's words. The
    // specialization the snapshot was materialized with is kept to tell whether a rebuild keeps its program.
    private sealed record FastOrigin(ShaderResourcePlan Plan, ResourceRuntimeInputs Inputs, IReadOnlyList<uint> UserData, ulong ShaderBase,
        ComputeSelectorState? ComputeState, ResourceSpecialization Specialization)
    {
        public FastOrigin(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, ResourceSpecialization specialization)
            : this(plan, inputs, inputs.UserData, inputs.ShaderBase, inputs.ComputeState, specialization)
        {
        }

        private MaterializationProgram.ReadProof? _proof;

        // What an evaluation of this origin's own draw values that emitted the snapshot's words read (ReadProof, set by
        // AttachProof and NoteRevalidation only): the origin's user data, shader base and readers are the ones it was
        // recorded with. Read and replaced from any thread.
        public MaterializationProgram.ReadProof? Proof
        {
            get => Volatile.Read(ref _proof);
            set => Volatile.Write(ref _proof, value);
        }

        // The read-proof back-off (ReadProofBackoff): revalidations in a row whose proof did not hold and whose words
        // changed, and the revalidations left that neither compare nor record a proof. Plain fields: a lost update moves
        // only the heuristic, never an answer, since a backed-off revalidation evaluates in full. Neither exceeds
        // BackoffRevalidations; short, so that ChangedLast fits beside them (an origin is made for every stage of a draw), and
        // signed, so that a count two threads take the last of ends below zero instead of starting over.
        public short ProofChanges;
        public short ProofSkips;

        // The last revalidation that could rebuild this origin's snapshot found other words (RecordsRebuild). Plain as well.
        public bool ChangedLast;

        // A snapshot rebuilt from this origin's revalidation stands for the same draw: its origin carries the back-off on.
        public void CarryBackoffTo(FastOrigin rebuilt)
        {
            rebuilt.ProofChanges = ProofChanges;
            rebuilt.ProofSkips = ProofSkips;
        }
    }

    // SHARPEMU_RESOURCE_READ_PROOF: on (default), 0 or off (every revalidation evaluates the program word by word),
    // verify (a proved revalidation also evaluates in full and stops when the snapshot is not current).
    //
    // On by default again since 2026-11-15. The verify mismatches that had turned it off (plans 0x4DFFC096614D79ED,
    // 0xB3AB9F05FA5AFAA8, 0x8B94AE10B80DDFCD in Demon's Souls) were resolutions ahead of the GPU worker whose reads
    // straddled a GPU write the worker recorded meanwhile: the full evaluation read a line answered clean before the
    // write, the proof compared it through the write's copy after it. The draw needs the value after the write; the take
    // now refuses every such resolution (the GPU write log, MetalRenderHost.IsConcurrentResolveStillCurrent) and verify
    // counts it as verify_superseded. Evidence: long in-world verify run (LOOKAHEAD, READ_PROOF and RESOLVE_MEMO all
    // =verify, 419 s) with verify_failed=0, 862 superseded, 15.5M verified, no fatal; proofs worth ~5 ms a frame there
    // (median 86.5 ms off vs 81.0 ms on).
    //
    // A fast snapshot's revalidation evaluates its program again with the snapshot's own user data, shader base and
    // readers and compares the words it emits with the snapshot. The evaluation that made the snapshot (or last found it
    // current) records what it read (MaterializationProgram.ReadProof); with it on, the revalidation compares those words
    // where they lie (ResourceRuntimeInputs.CompareGuestWords: the ownership tests a word read makes, recorded as it
    // records them, then the bytes), reads its unreadable words again and evaluates the branches' active sources, and
    // when all are as recorded the snapshot is current without evaluating the program, emitting its words or comparing
    // them (TryProve). Any refusal or difference evaluates in full, which records a new proof. Demon's Souls revalidates
    // ~5000 kept stages a frame through the resolve memo, each reading ~45-100 descriptor words one by one.
    internal enum ReadProofMode
    {
        Off,
        On,
        Verify,
    }

    internal static ReadProofMode ParseReadProofMode(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        "0" or "off" => ReadProofMode.Off,
        "verify" => ReadProofMode.Verify,
        _ => ReadProofMode.On,
    };

    internal static ReadProofMode ReadProofs { get; set; } = ParseReadProofMode(Environment.GetEnvironmentVariable("SHARPEMU_RESOURCE_READ_PROOF"));

    // An origin whose words keep changing pays for its proof without ever using it: the compare that fails, then a full
    // evaluation that records a new proof, and on a rebuild the check that the new snapshot matches it. Demon's Souls:
    // ~3.0k of ~18k revalidations a frame changed, and read proofs saved nothing in game. After BackoffAfterChanges
    // changed revalidations in a row, the origin (and the snapshots rebuilt from it) skips proofs for the next
    // BackoffRevalidations revalidations, which evaluate in full as with proofs off; a revalidation that finds the
    // snapshot current ends the back-off at once, and the next one records a proof again.
    // SHARPEMU_RESOURCE_READ_PROOF_BACKOFF=0 compares and records on every revalidation, as before.
    internal static bool ReadProofBackoff { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_RESOURCE_READ_PROOF_BACKOFF") != "0";

    internal const int BackoffAfterChanges = 2;
    internal const int BackoffRevalidations = 16;

    // A verify-mode proof whose replay differs from the full evaluation (the full one compared its words again first).
    public sealed class ReadProofMismatchException(string message, ulong? address = null) : InvalidOperationException(message)
    {
        // The guest address of the first differing flattened-table word, when one differs and its address evaluates.
        public ulong? Address { get; } = address;
    }

    private static readonly ThreadCounter _proofHits = new();
    private static readonly ThreadCounter _proofNone = new();
    private static readonly ThreadCounter _proofNoComparer = new();
    private static readonly ThreadCounter _proofNormalized = new();
    private static readonly ThreadCounter _proofRefusedCurrent = new();
    private static readonly ThreadCounter _proofChanged = new();
    private static readonly ThreadCounter _proofRecorded = new();
    private static readonly ThreadCounter _proofTorn = new();
    private static readonly ThreadCounter _proofUnmatched = new();
    private static readonly ThreadCounter _proofVerified = new();
    private static readonly ThreadCounter _proofVerifyRaced = new();
    private static readonly ThreadCounter _proofVerifySuperseded = new();
    private static readonly ThreadCounter _proofBackoffs = new();
    private static readonly ThreadCounter _proofBackedOff = new();
    private static readonly ThreadCounter _proofNotWanted = new();
    private static readonly ThreadCounter _proofChurning = new();
    private static long _proofVerifyFailed;

    // The read_proof=(...) part of the prefetch counters: revalidations proved current (hits); revalidations evaluated in
    // full because the origin had no proof (none), there was no comparer (no_comparer) or the plan normalizes images
    // through the host (normalized), or because the proof did not hold and the words then evaluated to the snapshot
    // (refused: owned or unreadable words, or changes the output does not show) or not (changed); proofs recorded,
    // refused (torn: one address read as two values) and not kept (unmatched: a snapshot that differs from the words
    // its evaluation emitted); verify counts (verify_superseded: a difference in a resolution the take refuses, its reads
    // straddling a GPU write recorded since it began); origins that entered the back-off (backoffs) and revalidations that skipped
    // their proof in it (backed_off); evaluations that recorded none for a snapshot found changed twice in a row (churning,
    // RecordsRebuild).
    public static string TakeReadProofReport() => FormattableString.Invariant(
        $"read_proof=(mode={ReadProofs.ToString().ToLowerInvariant()},hits={_proofHits.Take()},none={_proofNone.Take()},") +
        FormattableString.Invariant($"no_comparer={_proofNoComparer.Take()},normalized={_proofNormalized.Take()},refused={_proofRefusedCurrent.Take()},changed={_proofChanged.Take()},") +
        FormattableString.Invariant($"recorded={_proofRecorded.Take()},torn={_proofTorn.Take()},unmatched={_proofUnmatched.Take()},verified={_proofVerified.Take()},") +
        FormattableString.Invariant($"verify_raced={_proofVerifyRaced.Take()},verify_superseded={_proofVerifySuperseded.Take()},verify_failed={Interlocked.Read(ref _proofVerifyFailed)},") +
        FormattableString.Invariant($"backoff={(ReadProofBackoff ? "on" : "off")},backoffs={_proofBackoffs.Take()},backed_off={_proofBackedOff.Take()},") +
        FormattableString.Invariant($"not_wanted={_proofNotWanted.Take()},churning={_proofChurning.Take()}) {TakeUnkeptReport()}");

    // The proof a fast snapshot's origin holds (tests).
    internal static MaterializationProgram.ReadProof? ReadProofOf(ResourceSnapshot snapshot) => (snapshot.Origin as FastOrigin)?.Proof;

    // Diagnostics: the specialization a fast snapshot was materialized with (the permutation's key), else null.
    public static ResourceSpecialization? SpecializationOf(ResourceSnapshot snapshot) => (snapshot.Origin as FastOrigin)?.Specialization;

    // Diagnostics: every guest word a fast snapshot's program reads when evaluated now with the snapshot's own draw values
    // (word reads only, no resident or clean shortcuts), in read order; null when the snapshot is not a fast one or the
    // evaluation threw (an abandoned read on a resolving thread included).
    public static List<(ulong Address, uint Word)>? RecordWordReads(ResourceSnapshot snapshot) =>
        RecordReads(snapshot, clean: false)?.ConvertAll(read => (read.Address, read.Word));

    // RecordWordReads, with the clean reader's reads recorded too when clean is set (Clean marks them; a refused clean
    // read is recorded with word 0 and Refused set).
    public static List<(ulong Address, uint Word, bool Clean, bool Refused)>? RecordReads(ResourceSnapshot snapshot, bool clean)
    {
        if (snapshot.Origin is not FastOrigin { Plan.MaterializationProgram: not null } origin)
        {
            return null;
        }

        var reads = new List<(ulong Address, uint Word, bool Clean, bool Refused)>();
        var reader = origin.Inputs.ReadMemory;
        bool Recording(ulong address, out uint word)
        {
            word = 0;
            if (reader is null || !reader(address, out word))
            {
                return false;
            }

            reads.Add((address, word, false, false));
            return true;
        }

        var cleanReader = origin.Inputs.ReadCleanMemory;
        bool RecordingClean(ulong address, out uint word)
        {
            word = 0;
            if (cleanReader is null)
            {
                return false;
            }

            var read = cleanReader(address, out word);
            reads.Add((address, word, true, !read));
            return read;
        }

        var inputs = new ResourceRuntimeInputs
        {
            ReadMemory = Recording,
            ReadCleanMemory = clean && cleanReader is not null ? RecordingClean : cleanReader,
            UserData = origin.UserData,
            ShaderBase = origin.ShaderBase,
            ComputeState = origin.ComputeState,
        };
        try
        {
            EvaluateInto(origin.Plan, inputs, new MaterializationProgram.Output());
            return reads;
        }
        catch (Exception)
        {
            return null;
        }
    }

    // Diagnostics: the guest address flattened-table word flatOffset of a fast snapshot is loaded from, evaluated now with
    // the snapshot's own draw values and readers; null when no table read fills that word, the snapshot is not a fast
    // one, or the address cannot be evaluated (an abandoned read on a resolving thread included).
    public static ulong? TableWordAddress(ResourceSnapshot snapshot, int flatOffset)
    {
        if (snapshot.Origin is not FastOrigin origin)
        {
            return null;
        }

        var inputs = origin.Inputs.CopyReaders();
        inputs.UserData = origin.UserData;
        inputs.ShaderBase = origin.ShaderBase;
        inputs.ComputeState = origin.ComputeState;
        try
        {
            return RuntimeValueEvaluator.TableWordAddress(origin.Plan, inputs, flatOffset);
        }
        catch (Exception)
        {
            return null;
        }
    }

    // The test seam for verify: puts a proof on a fast snapshot's origin as if its evaluation had recorded it.
    internal static void SetReadProofForTest(ResourceSnapshot snapshot, MaterializationProgram.ReadProof? proof) =>
        ((FastOrigin)snapshot.Origin!).Proof = proof;

    // RevalidateOrRebuildFast's answer.
    public enum FastRevalidation
    {
        // The snapshot did not come from the fast path.
        NotFast,
        // The plan evaluates to the snapshot's words again.
        Current,
        // Neither current nor rebuilt (LastRebuildRefusal says why).
        Stale,
        // The words changed; the rebuilt snapshot is the one a fast materialization of the draw makes now, with the
        // same specialization.
        Rebuilt,
    }

    // Why RevalidateOrRebuildFast left a stale snapshot stale.
    public enum RebuildRefusal
    {
        None,
        // A reader that tells table words apart, or a plan with no program to evaluate (as Revalidate refuses).
        Refused,
        // The program could not evaluate the draw's words (MaterializeFast falls to the general evaluator).
        Evaluate,
        // The materialization from the evaluated words failed.
        Failed,
        // The words specialize the program otherwise: another permutation may be the draw's.
        Specialization,
        // An image slot that was null holds an image now, and the program is compiled for another (FillsNullSlot).
        NullSlot,
    }

    [ThreadStatic]
    private static RebuildRefusal _lastRebuildRefusal;

    public static RebuildRefusal LastRebuildRefusal => _lastRebuildRefusal;

    // RevalidateFast; and when the snapshot's own draw values evaluate to other words, the snapshot MaterializeFast
    // makes for that draw now, built from this one evaluation instead of reading the words again, when it keeps the
    // snapshot's specialization (so the permutation, and the program a lookup hands out, stay the snapshot's).
    // compiledFor: the specialization of the program the snapshot is used with, when the caller has one; without it no slot
    // that was null is filled.
    public static FastRevalidation RevalidateOrRebuildFast(ResourceSnapshot snapshot, out ResourceSnapshot? rebuilt) =>
        RevalidateOrRebuildFast(snapshot, null, out rebuilt);

    public static FastRevalidation RevalidateOrRebuildFast(ResourceSnapshot snapshot, ResourceSpecialization? compiledFor,
        out ResourceSnapshot? rebuilt) =>
        RevalidateOrRebuildFast(snapshot, compiledFor, null, null, out rebuilt);

    // The snapshot MaterializeFast makes for the same stage with these user data words, as many as the snapshot's, when it keeps
    // the snapshot's specialization; never Current. The snapshot's proof says nothing of other words, and theirs is not
    // recorded: a draw that comes back with them has a snapshot of its own.
    // bindingPending: DeviceBindingPlan.LearnPending before the words are read, as a lookup of the draw does.
    internal static FastRevalidation RebuildFast(ResourceSnapshot snapshot, ResourceSpecialization? compiledFor, uint[] userData,
        Func<ulong, bool>? bindingPending, out ResourceSnapshot? rebuilt) =>
        RevalidateOrRebuildFast(snapshot, compiledFor, userData, bindingPending, out rebuilt);

    // The plan a fast snapshot was made from, or null.
    internal static ShaderResourcePlan? FastPlanOf(ResourceSnapshot snapshot) => (snapshot.Origin as FastOrigin)?.Plan;

    // A slot whose descriptor was null holds an image now. A null slot takes whatever permutation differs from its
    // specialization in that slot alone (ShaderProgramCache.ServesNullSlots), so the same specialization does not mean that the
    // snapshot's permutation declares what the image needs: only the permutation's own does.
    private static bool FillsNullSlot(uint[][] before, uint[][] after)
    {
        if (ReferenceEquals(before, after))
        {
            return false;
        }

        for (var index = 0; index < before.Length && index < after.Length; index++)
        {
            if (!ReferenceEquals(before[index], after[index]) && before[index].Length >= 2 && after[index].Length >= 2 &&
                NullImageDescriptor(before[index]) && !NullImageDescriptor(after[index]))
            {
                return true;
            }
        }

        return false;
    }

    // other: user data words to rebuild the snapshot for in place of its own (RebuildFast).
    private static FastRevalidation RevalidateOrRebuildFast(ResourceSnapshot snapshot, ResourceSpecialization? compiledFor, uint[]? other,
        Func<ulong, bool>? bindingPending, out ResourceSnapshot? rebuilt)
    {
        rebuilt = null;
        _lastRebuildRefusal = RebuildRefusal.None;
        if (snapshot.Origin is not FastOrigin origin)
        {
            return FastRevalidation.NotFast;
        }

        var plan = origin.Plan;
        _lastRevalidateRefused = origin.Inputs.TablePhase is not null || plan.MaterializationProgram is null;
        if (_lastRevalidateRefused)
        {
            _lastRebuildRefusal = RebuildRefusal.Refused;
            return FastRevalidation.Stale;
        }

        // Record counts are proven for a dispatch's descriptors (ShaderProgramCache.TryCompleteProgramUnshared).
        if (other is not null && plan.DeviceRecordCounts is not null)
        {
            _lastRebuildRefusal = RebuildRefusal.Refused;
            return FastRevalidation.Stale;
        }

        var inputs = TakeRevalidationInputs(origin.Inputs);
        inputs.UserData = other ?? origin.UserData;
        inputs.ShaderBase = origin.ShaderBase;
        inputs.ComputeState = origin.ComputeState;
        if (bindingPending is not null)
        {
            DeviceBindingPlan.LearnPending(plan, inputs, bindingPending);
        }

        // As MaterializeFast, and before anything here reads the words (and waits for them).
        if (plan.HeapRecordSources.Count != 0)
        {
            RuntimeValueEvaluator.LearnPendingDataOfProgram(plan, inputs);
        }

        var output = TakeOutput();
        try
        {
            MaterializationProgram.ReadProof? proof = null;
            if (other is not null)
            {
                if (!EvaluateInto(plan, inputs, output))
                {
                    _lastRebuildRefusal = RebuildRefusal.Evaluate;
                    return FastRevalidation.Stale;
                }
            }
            else
            {
                var path = TryProve(plan, snapshot, origin, inputs, output);
                if (path == ProofPath.Proved)
                {
                    return FastRevalidation.Current;
                }

                if (!EvaluateInto(plan, inputs, output, RecordsRebuild(path, origin), out proof, origin.Proof))
                {
                    _lastRebuildRefusal = RebuildRefusal.Evaluate;
                    return FastRevalidation.Stale;
                }

                var same = SameAsOutput(plan, snapshot, output);
                NoteRevalidation(origin, proof, path, same, rebuilds: true);
                if (same)
                {
                    return FastRevalidation.Current;
                }
            }

            // As MaterializeFast after its own evaluation.
            if (plan.RequiresSpecializationMemory && inputs.ReadCleanMemory is null)
            {
                _lastRebuildRefusal = RebuildRefusal.Failed;
                return FastRevalidation.Stale;
            }

            _programRuns.Increment();
            _fastMaterializations.Increment();
            _lastFastOutcome = MaterializationTally.Outcome.FastMiss;
            ResourceSnapshot next = null!;
            ResourceSpecialization specialization = null!;
            if (!MaterializeFromOutput(plan, inputs, output, ref next, ref specialization, out _, previous: snapshot))
            {
                _lastRebuildRefusal = RebuildRefusal.Failed;
                return FastRevalidation.Stale;
            }

            if (!ReferenceEquals(specialization, origin.Specialization) && !specialization.Equals(origin.Specialization))
            {
                _lastRebuildRefusal = RebuildRefusal.Specialization;
                return FastRevalidation.Stale;
            }

            if (FillsNullSlot(snapshot.Images, next.Images) && (compiledFor is null || !specialization.Equals(compiledFor)))
            {
                _lastRebuildRefusal = RebuildRefusal.NullSlot;
                return FastRevalidation.Stale;
            }

            if (other is not null)
            {
                rebuilt = next;
                return FastRevalidation.Rebuilt;
            }

            // The rebuilt snapshot's origin has this origin's draw values and readers: the reads just made are its own.
            // A rebuilt origin that carries a back-off on would not use the proof: it is not checked against the snapshot.
            if (next.Origin is FastOrigin rebuiltOrigin)
            {
                origin.CarryBackoffTo(rebuiltOrigin);
            }

            if (next.Origin is not FastOrigin { ProofSkips: > 0 })
            {
                AttachProof(plan, next, output, proof);
            }

            rebuilt = next;
            return FastRevalidation.Rebuilt;
        }
        finally
        {
            _programOutput = output;
            inputs.UserData = [];
            _revalidationInputs = inputs;
        }
    }

    [ThreadStatic]
    private static MaterializationTally.Outcome _lastFastOutcome;

    [ThreadStatic]
    private static bool _lastRevalidateRefused;

    public static MaterializationTally.Outcome LastFastOutcome => _lastFastOutcome;

    public static bool LastRevalidateRefused => _lastRevalidateRefused;

    // A fast snapshot is still current when its plan evaluates to the same words again; null when
    // the snapshot did not come from the fast path.
    public static bool? RevalidateFast(ResourceSnapshot snapshot)
    {
        using var independent = new IndependentReads();
        // Always a FastOrigin here: it keeps the draw's own values and the read proof beside the refilled inputs object,
        // so upstream's inputs-as-origin shortcut (ResourceRuntimeInputs.OriginPlan) is not taken.
        if (snapshot.Origin is not FastOrigin origin)
        {
            return null;
        }

        if (origin.Inputs.TablePhase is not null)
        {
            _lastRevalidateRefused = true;
            return false;
        }

        var inputs = TakeRevalidationInputs(origin.Inputs);
        inputs.UserData = origin.UserData;
        inputs.ShaderBase = origin.ShaderBase;
        inputs.ComputeState = origin.ComputeState;
        try
        {
            var plan = origin.Plan;
            _lastRevalidateRefused = plan.MaterializationProgram is null;
            if (_lastRevalidateRefused)
            {
                return false;
            }

            var output = TakeOutput();
            try
            {
                var path = TryProve(plan, snapshot, origin, inputs, output);
                if (path == ProofPath.Proved)
                {
                    return true;
                }

                if (!EvaluateInto(plan, inputs, output, Records(path), out var proof, origin.Proof))
                {
                    return false;
                }

                var same = SameAsOutput(plan, snapshot, output);
                NoteRevalidation(origin, proof, path, same, rebuilds: false);
                return same;
            }
            finally
            {
                _programOutput = output;
            }
        }
        finally
        {
            inputs.UserData = [];
            _revalidationInputs = inputs;
        }
    }

    // How a revalidation went (TryProve).
    private enum ProofPath
    {
        // SHARPEMU_RESOURCE_READ_PROOF=0: evaluated in full, nothing recorded.
        Off,
        // The origin holds no proof: evaluated in full, recorded.
        None,
        // No comparer, or the plan normalizes image descriptors through a host: evaluated in full, nothing recorded.
        NoComparer,
        Normalized,
        // The proof stands: the snapshot is current, nothing evaluated.
        Proved,
        // A word compared unequal or owned, an unreadable word read, or the active sources differ: evaluated in full.
        Refused,
        // The origin's words kept changing (ReadProofBackoff): evaluated in full, nothing compared or recorded.
        BackedOff,
    }

    // Whether the origin's proof shows its snapshot current without evaluating its program (ReadProofMode). The proof is
    // only ever held by an origin whose snapshot matched the words that proof's evaluation emitted (AttachProof), and it
    // was recorded with the origin's own user data, shader base, compute state and readers (the inputs here), so while
    // its words compare equal (through the ownership tests a word read makes, recorded as that read records them), its
    // unreadable words still read nothing, and the branches leave the same sources active, a full evaluation would emit
    // the same words and SameAsOutput would answer true again (MaterializationProgram.ReadProof). Verify also evaluates
    // in full and stops on a snapshot that is not current while the proof still compares equal.
    private static ProofPath TryProve(ShaderResourcePlan plan, ResourceSnapshot snapshot, FastOrigin origin, ResourceRuntimeInputs inputs,
        MaterializationProgram.Output output)
    {
        var mode = ReadProofs;
        if (mode == ReadProofMode.Off)
        {
            return ProofPath.Off;
        }

        // A host image normalizer may answer from more than the words (ShaderProgramCache.ImageNormalizer).
        if (plan.NormalizeImageDescriptor is not null)
        {
            return ProofPath.Normalized;
        }

        if (inputs.CompareGuestWords is not { } compare)
        {
            return ProofPath.NoComparer;
        }

        plan.ReadProofDemand = ReadProofDemand;
        if (ReadProofBackoff && origin.ProofSkips > 0)
        {
            origin.ProofSkips--;
            _proofBackedOff.Increment();
            return ProofPath.BackedOff;
        }

        if (origin.Proof is not { } proof)
        {
            return ProofPath.None;
        }

        if (!Holds(plan, proof, inputs, compare))
        {
            return ProofPath.Refused;
        }

        _proofHits.Increment();
        // Proved: the changes before it were not in a row, nor is the next one with the last.
        if (origin.ProofChanges != 0)
        {
            origin.ProofChanges = 0;
        }

        if (origin.ChangedLast)
        {
            origin.ChangedLast = false;
        }

        if (mode == ReadProofMode.Verify)
        {
            VerifyProof(plan, snapshot, proof, inputs, output);
        }

        return ProofPath.Proved;
    }

    // Whether the evaluation a path leads to records a proof: only where one could be taken next time.
    private static bool Records(ProofPath path) => path is ProofPath.None or ProofPath.Refused;

    // Records for a revalidation that may rebuild (SHARPEMU_RESOLVE_LEAN_TAKES). A snapshot found changed twice in a row is
    // one its holder kept over the rebuild made from it (GraphicsResolveMemo.HoldChurn): the rebuilt one was handed out and
    // dropped, and the proof with it, so the held origin never had one and recorded another at every take. The back-off does
    // not see it either: it counts proofs that did not hold. So no proof is recorded until the words are the snapshot's again;
    // the evaluation after that one records it. An origin of a rebuilt snapshot starts anew.
    private static bool RecordsRebuild(ProofPath path, FastOrigin origin)
    {
        if (!Records(path))
        {
            return false;
        }

        if (!origin.ChangedLast || LiveSwitches.ResolveLeanTakes.Value == 0)
        {
            return true;
        }

        _proofChurning.Increment();
        return false;
    }

    private static bool Holds(ShaderResourcePlan plan, MaterializationProgram.ReadProof proof, ResourceRuntimeInputs inputs, GuestWordsComparer compare)
    {
        if (!ReferenceEquals(proof.Program, plan.MaterializationProgram) || !compare(proof.Addresses, proof.Lengths, proof.Bytes))
        {
            return false;
        }

        if (proof.Unreadable.Length != 0 && inputs.ReadMemory is { } read)
        {
            using var shader = SharpEmu.HLE.GuestMemory.GuestReadContext.EnterShader(plan.Hash, MaterializingShader.StageName(plan.Stage));
            foreach (var address in proof.Unreadable)
            {
                if (read(address, out _))
                {
                    return false;
                }
            }
        }

        return plan.ResourceBranches.Count == 0 ||
            RuntimeValueEvaluator.EvaluateActiveSources(plan, inputs).AsSpan().SequenceEqual(proof.ActiveSources);
    }

    // After a full revalidation: counted by why it was not proved, and its proof kept on the origin when its words were
    // the snapshot's (a rebuild hands it to the rebuilt snapshot's origin instead, AttachProof). A change found where a
    // rebuild follows (rebuilds) counts toward the back-off: each is a new generation of the snapshot's words, where a
    // snapshot only revalidated stays stale and may be asked again about the same change.
    private static void NoteRevalidation(FastOrigin origin, MaterializationProgram.ReadProof? proof, ProofPath path, bool same, bool rebuilds)
    {
        if (same || rebuilds)
        {
            origin.ChangedLast = !same;
        }

        switch (path)
        {
            case ProofPath.Off:
                return;
            case ProofPath.None:
                _proofNone.Increment();
                break;
            case ProofPath.NoComparer:
                _proofNoComparer.Increment();
                break;
            case ProofPath.Normalized:
                _proofNormalized.Increment();
                break;
            case ProofPath.BackedOff:
                // Current again: the next revalidation records a proof.
                if (same)
                {
                    origin.ProofSkips = 0;
                    origin.ProofChanges = 0;
                }

                return;
            default:
                (same ? _proofRefusedCurrent : _proofChanged).Increment();
                if (!same && rebuilds && ReadProofBackoff && ++origin.ProofChanges >= BackoffAfterChanges)
                {
                    origin.ProofChanges = 0;
                    origin.ProofSkips = BackoffRevalidations;
                    origin.Proof = null;
                    _proofBackoffs.Increment();
                }

                break;
        }

        if (same)
        {
            origin.ProofChanges = 0;
            origin.Proof = proof;
        }
    }

    // A proof recorded by the evaluation that emitted output, kept on the origin of the snapshot materialized from it with
    // the same draw values and readers only when the snapshot matches those words (unmatched otherwise, never expected).
    private static void AttachProof(ShaderResourcePlan plan, ResourceSnapshot snapshot, MaterializationProgram.Output output,
        MaterializationProgram.ReadProof? proof)
    {
        if (proof is null || snapshot.Origin is not FastOrigin origin)
        {
            return;
        }

        if (!SameAsOutput(plan, snapshot, output))
        {
            _proofUnmatched.Increment();
            return;
        }

        origin.Proof = proof;
    }

    [ThreadStatic]
    private static MaterializationProgram.Output? _verifyOutput;


    // Verify: a proved snapshot against a full evaluation of the same inputs. Not current while the proof's words still
    // compare equal is a wrong proof (counted, then thrown for the host's fatal); after they changed, a race with a guest
    // write (verify_raced).
    private static void VerifyProof(ShaderResourcePlan plan, ResourceSnapshot snapshot, MaterializationProgram.ReadProof proof,
        ResourceRuntimeInputs inputs, MaterializationProgram.Output output)
    {
        var evaluated = EvaluateInto(plan, inputs, output);
        if (evaluated && SameAsOutput(plan, snapshot, output))
        {
            _proofVerified.Increment();
            return;
        }

        // A resolution ahead of the GPU worker whose reads straddle a GPU write recorded since it began (a line answered
        // clean and read from memory before the write, compared through the write's copy after it): the take refuses it,
        // and the draw sees the bytes after the write, which the proof's compare read (ResourceRuntimeInputs.ReadsSuperseded).
        if (inputs.ReadsSuperseded is { } superseded && superseded())
        {
            _proofVerifySuperseded.Increment();
            return;
        }

        // Taken before the proof is compared again, which reads (and on a resolving thread records) the words anew.
        var first = evaluated ? OutputDifference(plan, snapshot, output) : "refused";
        // Where the first differing table word lies, and what the evaluation's word reader answers for it now.
        ulong? at = null;
        var atRead = "none";
        if (evaluated && output.TableWords is { } tableWords)
        {
            var known = snapshot.FlattenedResourceTable;
            for (var slot = 0; slot < Math.Min(known.Length, tableWords.Length); slot++)
            {
                if (known[slot] == tableWords[slot]) continue;
                try
                {
                    at = RuntimeValueEvaluator.TableWordAddress(plan, inputs, slot);
                    atRead = at is { } address && inputs.ReadMemory is { } reader
                        ? reader(address, out var word) ? FormattableString.Invariant($"0x{word:X8}") : "refused"
                        : "no_address";
                }
                catch (Exception exception)
                {
                    atRead = "threw " + exception.GetType().Name;
                }

                break;
            }
        }

        if (!Holds(plan, proof, inputs, inputs.CompareGuestWords!))
        {
            _proofVerifyRaced.Increment();
            return;
        }

        // A second evaluation tells a difference that keeps (the proof misses something the evaluation reads) from one that
        // came and went (a refusal or a read the evaluation made of state that moved meanwhile).
        string again;
        try
        {
            again = !EvaluateInto(plan, inputs, output) ? "refused" : SameAsOutput(plan, snapshot, output) ? "current" : OutputDifference(plan, snapshot, output);
        }
        catch (Exception exception)
        {
            // An abandoned read on a resolving thread: reported with the mismatch, which is thrown below either way.
            again = "threw " + exception.GetType().Name;
        }

        Interlocked.Increment(ref _proofVerifyFailed);
        var thread = Thread.CurrentThread;
        var message = $"[SHADER][READ_PROOF] verify mismatch: proved current but evaluates otherwise plan=0x{plan.Hash:X16} stage={plan.Stage} " +
            $"ranges={proof.Addresses.Length} bytes={proof.Bytes.Length} unreadable={proof.Unreadable.Length} " +
            $"first={first} again={again} branches={plan.ResourceBranches.Count} thread={thread.Name ?? thread.ManagedThreadId.ToString(System.Globalization.CultureInfo.InvariantCulture)} " +
            $"at={(at is { } a ? FormattableString.Invariant($"0x{a:X}") : "unknown")} word_reader_now={atRead}.";
        Console.Error.WriteLine(message);
        throw new ReadProofMismatchException(message, at);
    }

    // Whether the plan evaluates to the snapshot's words again for these inputs (a draw's user data, shader base and
    // readers), read as a materialization reads them; a reader wrapper that tells table words apart (TablePhase) is
    // refused (LastRevalidateRefused).
    public static bool Revalidate(ShaderResourcePlan plan, ResourceSnapshot snapshot, ResourceRuntimeInputs inputs)
    {
        _lastRevalidateRefused = inputs.TablePhase is not null || plan.MaterializationProgram is null;
        if (_lastRevalidateRefused)
        {
            return Fail();
        }

        var output = TakeOutput();
        try
        {
            return EvaluateInto(plan, inputs, output) && SameAsOutput(plan, snapshot, output);
        }
        finally
        {
            _programOutput = output;
        }
    }

    // A copy of an origin's readers for its draw's own values, one per thread and reader set; taken out of its slot while
    // in use, like the output (a guest read can revalidate another draw on this thread).
    [ThreadStatic]
    private static ResourceRuntimeInputs? _revalidationInputs;

    private static ResourceRuntimeInputs TakeRevalidationInputs(ResourceRuntimeInputs readers)
    {
        var inputs = _revalidationInputs;
        _revalidationInputs = null;
        return inputs is not null && inputs.SameReaders(readers) ? inputs : readers.CopyReaders();
    }

    [ThreadStatic]
    private static MaterializationProgram.Output? _programOutput;

    // Taken out of its slot while in use: a guest read can materialize another draw on this thread.
    private static MaterializationProgram.Output TakeOutput()
    {
        var output = _programOutput ?? new MaterializationProgram.Output();
        _programOutput = null;
        return output;
    }

    // The program's words as a full materialization would read them: written ranges in the table
    // and unusable image descriptors as zeros.
    private static bool EvaluateInto(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, MaterializationProgram.Output output) =>
        EvaluateInto(plan, inputs, output, record: false, out _);

    // With record, the proof of the evaluation's reads (null when refused, counted); previous, the proof it may keep or
    // share ranges with (MaterializationProgram.ReadProof.Build).
    private static bool EvaluateInto(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, MaterializationProgram.Output output, bool record,
        out MaterializationProgram.ReadProof? proof, MaterializationProgram.ReadProof? previous = null)
    {
        if (!plan.MaterializationProgram!.TryRunInto(plan, inputs, checked(plan.WrittenRangeCount * ShaderResourcePlan.WrittenRangeDwordCount), output,
                record, previous, out proof) ||
            SpeculativeReadRefused)
        {
            proof = null;
            return Fail();
        }

        if (record)
        {
            (proof is null ? _proofTorn : _proofRecorded).Increment();
        }

        return FinishOutput(plan, output);
    }

    // The written ranges in the table, normalized descriptors and unusable images cleared, as EvaluateInto leaves them.
    private static bool FinishOutput(ShaderResourcePlan plan, MaterializationProgram.Output output)
    {
        var table = output.TableWords;
        foreach (var range in output.RangeValues)
        {
            if (!plan.WrittenRangeSlotByHandle.TryGetValue(range.Handle, out var slot))
            {
                continue;
            }

            var offset = (int)slot;
            table[offset] = (uint)range.Base;
            table[offset + 1] = (uint)(range.Base >> 32);
            table[offset + 2] = (uint)Math.Min(range.Size, uint.MaxValue);
        }

        var info = plan.Info;
        if (plan.NormalizeBufferDescriptor is { } normalizeBuffer)
        {
            for (var index = 0; index < info.Buffers.Count; index++)
            {
                var words = output.Source(index);
                var normalized = normalizeBuffer(words);
                if (normalized.Length != words.Length) return Fail();
                normalized.CopyTo(words);
            }
        }

        for (var index = 0; index < info.Images.Count; index++)
        {
            var words = output.Source(info.Buffers.Count + index);
            if (plan.NormalizeImageDescriptor is { } normalizeImage)
            {
                var normalized = normalizeImage(words, plan.Stage, plan.Hash, "direct");
                if (normalized.Length != words.Length) return Fail();
                normalized.CopyTo(words);
            }

            if (!ValidImageDescriptor(words, info.Images[index].R128))
            {
                words.Clear();
            }
        }

        return true;
    }

    private static bool SameAsOutput(ShaderResourcePlan plan, ResourceSnapshot snapshot, MaterializationProgram.Output output)
    {
        var info = plan.Info;
        if (snapshot.Buffers.Length != info.Buffers.Count || snapshot.Images.Length != info.Images.Count || snapshot.Samplers.Length < info.Samplers.Count ||
            !snapshot.FlattenedResourceTable.AsSpan().SequenceEqual(output.TableWords) || !snapshot.DeviceAddressRanges.AsSpan().SequenceEqual(output.RangeValues) ||
            !SameHeaps(plan, snapshot.Heaps, output))
        {
            return Fail();
        }

        for (var index = 0; index < info.Buffers.Count; index++)
        {
            var words = output.Source(index);
            var cleared = words.Length == 4 && (words[3] >> 30) != 0;
            if (cleared ? snapshot.Buffers[index].AsSpan().ContainsAnyExcept(0u) : !snapshot.Buffers[index].AsSpan().SequenceEqual(words))
            {
                return Fail();
            }
        }

        var statistics = snapshot.MipStatistics;
        for (var index = 0; index < info.Images.Count; index++)
        {
            var words = output.Source(info.Buffers.Count + index);
            var known = snapshot.Images[index];
            if (statistics is null)
            {
                if (!known.AsSpan().SequenceEqual(words))
                {
                    return Fail();
                }

                continue;
            }

            if (known.Length != words.Length || !SameUnlessStatistics(known, words) ||
                (words.Length >= 7 && statistics[index] != ResourceSnapshot.MipStatisticsOf(words[5], words[6])))
            {
                return Fail();
            }
        }

        for (var index = 0; index < info.Samplers.Count; index++)
        {
            if (!snapshot.Samplers[index].AsSpan().SequenceEqual(output.Source(info.Buffers.Count + info.Images.Count + index)))
            {
                return Fail();
            }
        }

        return true;
    }

    // The first place SameAsOutput finds the output differ from the snapshot, with both words, for the verify's message.
    private static string OutputDifference(ShaderResourcePlan plan, ResourceSnapshot snapshot, MaterializationProgram.Output output)
    {
        static string Words(string what, int index, ReadOnlySpan<uint> known, ReadOnlySpan<uint> evaluated)
        {
            var length = Math.Min(known.Length, evaluated.Length);
            for (var word = 0; word < length; word++)
            {
                if (known[word] != evaluated[word])
                {
                    return FormattableString.Invariant($"{what}[{index}].word{word} snapshot=0x{known[word]:X8} evaluated=0x{evaluated[word]:X8}");
                }
            }

            return FormattableString.Invariant($"{what}[{index}] words snapshot={known.Length} evaluated={evaluated.Length}");
        }

        var info = plan.Info;
        if (snapshot.Buffers.Length != info.Buffers.Count || snapshot.Images.Length != info.Images.Count || snapshot.Samplers.Length < info.Samplers.Count)
        {
            return "shape";
        }

        if (!snapshot.FlattenedResourceTable.AsSpan().SequenceEqual(output.TableWords))
        {
            return Words("table", 0, snapshot.FlattenedResourceTable, output.TableWords);
        }

        if (!snapshot.DeviceAddressRanges.AsSpan().SequenceEqual(output.RangeValues))
        {
            return "ranges";
        }

        if (!SameHeaps(plan, snapshot.Heaps, output))
        {
            return "heaps";
        }

        for (var index = 0; index < info.Buffers.Count; index++)
        {
            var words = output.Source(index);
            var cleared = words.Length == 4 && (words[3] >> 30) != 0;
            if (cleared ? snapshot.Buffers[index].AsSpan().ContainsAnyExcept(0u) : !snapshot.Buffers[index].AsSpan().SequenceEqual(words))
            {
                return cleared ? FormattableString.Invariant($"buffer[{index}] cleared") : Words("buffer", index, snapshot.Buffers[index], words);
            }
        }

        for (var index = 0; index < info.Images.Count; index++)
        {
            var words = output.Source(info.Buffers.Count + index);
            if (!snapshot.Images[index].AsSpan().SequenceEqual(words))
            {
                return Words("image", index, snapshot.Images[index], words) + (snapshot.MipStatistics is null ? string.Empty : " (statistics)");
            }
        }

        for (var index = 0; index < info.Samplers.Count; index++)
        {
            var words = output.Source(info.Buffers.Count + info.Images.Count + index);
            if (!snapshot.Samplers[index].AsSpan().SequenceEqual(words))
            {
                return Words("sampler", index, snapshot.Samplers[index], words);
            }
        }

        return "other";
    }

    private static bool SameUnlessStatistics(ReadOnlySpan<uint> key, ReadOnlySpan<uint> current,
        uint ignoredEnableBits = ResourceSnapshot.MipStatisticsEnableWordMask)
    {
        for (var word = 0; word < current.Length; word++)
        {
            var mask = word == 5 ? ignoredEnableBits : word == 6 ? ResourceSnapshot.MipStatisticsSlotWordMask : 0u;
            if (((current[word] ^ key[word]) & ~mask) != 0)
            {
                return Fail();
            }
        }

        return true;
    }

    // The fast path evaluates only the planned ranges, so a program whose ranges the planner extends takes the full path.
    // One that reads heap records takes it where its materialization program evaluates the heap V#s with the rest.
    public static bool CanMaterializeFast(ShaderResourcePlan plan) =>
        plan.IndirectImages.Count == 0 && plan.BufferCandidateTables.Count == 0 &&
        !ExtendsPlannedRanges(plan) && plan.MaterializationProgram is { } program &&
        (plan.HeapRecordSources.Count == 0 || (program.EvaluatesHeaps && LiveSwitches.FastHeapPrograms.Value != 0));

    // Whether a plan that is not fast is materialized from its program all the same, in MaterializeSnapshot: the ranges the
    // planner adds are walked for the draw, everything else is the program's. Such a materialization reads the plan, the
    // draw's inputs and this thread's scratch, so it needs no lock, where a cached one needs the cache's.
    public static bool CanMaterializeUncached(ShaderResourcePlan plan) =>
        plan.IndirectImages.Count == 0 && plan.BufferCandidateTables.Count == 0 && plan.MaterializationProgram is not null &&
        (plan.HeapRecordSources.Count == 0 || LiveSwitches.FastHeapPrograms.Value != 0);

    // DeviceAddressRangePlanner.Evaluate adds the ranges of the shader function buffers, of the descriptor tables the shader
    // walks, of the device record counts and of the V#s left to the shader after the planned ones; a materialization program
    // evaluates the planned ranges only (DeviceAddressRangePlanner.Extend adds the rest).
    private static bool ExtendsPlannedRanges(ShaderResourcePlan plan) =>
        DeviceAddressRangePlanner.AddsInterpretedRanges(plan) || plan.DeviceRecordCounts is not null || plan.DeviceBindings is not null;

    // Materializes every draw from the plan's program: no cached snapshot to prove. The
    // specialization is a function of descriptor words only, so equal words reuse it.
    public static bool MaterializeFast(
        ShaderResourcePlan plan,
        ResourceRuntimeInputs inputs,
        ref ResourceSnapshot snapshot,
        ref ResourceSpecialization specialization,
        out ResourceMaterializationFailure failure) =>
        MaterializeFast(plan, inputs, ref snapshot, ref specialization, out failure, false, out _);

    // As above for a snapshot that is handed out and not kept (kept false): nothing will revalidate it, so it needs no proof.
    internal static bool MaterializeFast(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, ref ResourceSnapshot snapshot,
        ref ResourceSpecialization specialization, bool kept, out ResourceMaterializationFailure failure) =>
        MaterializeFast(plan, inputs, ref snapshot, ref specialization, out failure, false, out _, kept);

    // Only a ticket's program evaluation may decline a read. Discard its scratch before a
    // fallback, specialization or snapshot can interpret missing bytes as a valid descriptor.
    [ThreadStatic]
    private static SpeculativeRead _speculativeRead;
    private enum SpeculativeRead { None, Evaluating, Refused }
    // Guest callbacks can start a second materialization on this thread. Its reads have
    // their own success rules and cannot consume the outer ticket's refusal.
    internal readonly struct IndependentReads : IDisposable
    {
        private readonly SpeculativeRead _outer;
        public IndependentReads()
        {
            _outer = _speculativeRead;
            if (_outer != SpeculativeRead.None) _speculativeRead = SpeculativeRead.None;
        }
        public void Dispose()
        {
            if (_outer != SpeculativeRead.None) _speculativeRead = _outer;
        }
    }
    public static bool SpeculativeReadActive => _speculativeRead != SpeculativeRead.None;
    public static bool SpeculativeReadRefused => _speculativeRead == SpeculativeRead.Refused;

    public static bool TryRefuseSpeculativeRead()
    {
        if (_speculativeRead == SpeculativeRead.None) return Fail();
        _speculativeRead = SpeculativeRead.Refused;
        return true;
    }

    internal static bool MaterializeFast(ShaderResourcePlan plan, ResourceRuntimeInputs inputs,
        ref ResourceSnapshot snapshot, ref ResourceSpecialization specialization, out ResourceMaterializationFailure failure,
        bool allowReadRefusal, out bool refused, bool kept = true)
    {
        using var independent = new IndependentReads();
        using var totalProfile = ResourceMaterializationProfile.Measure(ResourceMaterializationProfile.Phase.Total);
        refused = false;
        failure = ResourceMaterializationFailure.Other;
        _lastFastOutcome = MaterializationTally.Outcome.FastFallback;
        if (plan.RequiresSpecializationMemory && inputs.ReadCleanMemory is null)
        {
            return Fail();
        }

        if (inputs.TablePhase is not null)
        {
            return MaterializeFastFromSnapshot(plan, inputs, ref snapshot, ref specialization, out failure);
        }

        if (plan.HeapRecordSources.Count != 0)
        {
            RuntimeValueEvaluator.LearnPendingDataOfProgram(plan, inputs);
        }

        var output = TakeOutput();
        try
        {
            var record = kept && ReadProofs != ReadProofMode.Off && plan.NormalizeImageDescriptor is null && inputs.CompareGuestWords is not null &&
                WantsReadProof(plan);
            bool evaluated;
            MaterializationProgram.ReadProof? proof;
            if (allowReadRefusal)
            {
                _speculativeRead = SpeculativeRead.Evaluating;
                try
                {
                    evaluated = EvaluateInto(plan, inputs, output, record, out proof);
                    refused = SpeculativeReadRefused;
                }
                finally
                {
                    _speculativeRead = SpeculativeRead.None;
                }
                if (refused) return Fail();
            }
            else
            {
                evaluated = EvaluateInto(plan, inputs, output, record, out proof);
            }
            if (!evaluated)
            {
                _programFallbacks.Increment();
                return MaterializeFastFromSnapshot(plan, inputs, ref snapshot, ref specialization, out failure);
            }

            _programRuns.Increment();
            _fastMaterializations.Increment();
            _lastFastOutcome = MaterializationTally.Outcome.FastMiss;
            if (!MaterializeFromOutput(plan, inputs, output, ref snapshot, ref specialization, out failure))
            {
                return false;
            }

            // The snapshot's origin holds these inputs' draw values and readers: the reads just made are its own.
            AttachProof(plan, snapshot, output, proof);

            return true;
        }
        finally
        {
            _programOutput = output;
        }
    }

    // previous: the snapshot a rebuild replaces; with a specialization memo hit, a buffer whose words it already holds
    // takes its array (published snapshots are never written, so equal words can share one).
    private static bool MaterializeFromOutput(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, MaterializationProgram.Output output,
        ref ResourceSnapshot snapshot, ref ResourceSpecialization specialization, out ResourceMaterializationFailure failure,
        ResourceSnapshot? previous = null)
    {
        var info = plan.Info;
        var bufferCount = info.Buffers.Count;
        var imageCount = info.Images.Count;
        var samplerCount = info.Samplers.Count;
        var memos = (SpecializationMemoTable?)Volatile.Read(ref plan.SpecializationMemos);
        SpecializationMemo? memo = null;
        var statisticsDiffer = false;
        if (memos is not null && TrySpecializationKeyHash(output, bufferCount, imageCount, samplerCount, out var hash))
        {
            for (var slot = NextSpecializationMemo(memos, hash, 0); slot >= 0; slot = NextSpecializationMemo(memos, hash, slot + 1))
            {
                if (Volatile.Read(ref memos.Entries[slot]) is { } entry && entry.Hash == hash &&
                    MatchesOutput(entry, output, bufferCount, imageCount, samplerCount, out statisticsDiffer) &&
                    (!statisticsDiffer || entry.StatisticsKeepGroups() || entry.Specialization.ImageDescriptorGroups.SequenceEqual(
                        OutputImageGroups(output, bufferCount, imageCount, entry.Specialization.Images, info.Images))))
                {
                    memo = entry;
                    break;
                }
            }
        }

        var buffers = new uint[bufferCount][];
        var held = memo is not null && previous is not null && previous.Buffers.Length == bufferCount ? previous.Buffers : null;
        var reusedDescriptors = 0;
        for (var index = 0; index < bufferCount; index++)
        {
            var words = output.Source(index);
            var zeroed = memo is not null && (words[3] >> 30) != 0;
            if (held is not null && held[index] is { } kept && kept.Length == words.Length &&
                (zeroed ? !kept.AsSpan().ContainsAnyExcept(0u) : kept.AsSpan().SequenceEqual(words)))
            {
                buffers[index] = kept;
                reusedDescriptors++;
                continue;
            }

            // The descriptors the memo was built with, when this draw's words are the same (an invalid one cleared).
            if (memo is not null && index < memo.Buffers.Length && memo.Buffers[index] is { } built && built.Length == words.Length &&
                (zeroed ? !built.AsSpan().ContainsAnyExcept(0u) : built.AsSpan().SequenceEqual(words)))
            {
                buffers[index] = built;
                reusedDescriptors++;
                continue;
            }

            buffers[index] = zeroed ? new uint[words.Length] : words.ToArray();
        }

        if (reusedDescriptors != 0) _fastBufferDescriptorsReused.Add(reusedDescriptors);

        uint[] table;
        var tableWords = output.TableWords;
        if (memo is not null && tableWords.Length != 0 && tableWords.SequenceEqual(memo.FlattenedTable))
        {
            table = memo.FlattenedTable;
            _fastTableWordsReused.Add(table.Length);
        }
        else
        {
            table = tableWords.ToArray();
        }
        var ranges = output.RangeValues.ToArray();
        var userData = inputs.UserData is uint[] array ? array : inputs.UserData.ToArray();
        var heaps = HeapsOf(plan, output, previous);
        if (memo is not null)
        {
            _fastSpecializationHits.Increment();
            _lastFastOutcome = MaterializationTally.Outcome.FastHit;
            uint[]? statistics = null;
            if (statisticsDiffer)
            {
                _fastStatisticsHits.Increment();
                statistics = new uint[imageCount];
                for (var index = 0; index < imageCount; index++)
                {
                    var words = output.Source(bufferCount + index);
                    statistics[index] = words.Length >= 7 ? ResourceSnapshot.MipStatisticsOf(words[5], words[6]) : ResourceSnapshot.NoMipStatistics;
                }
            }

            snapshot = new ResourceSnapshot
            {
                Buffers = buffers,
                Images = memo.Images,
                Samplers = memo.Samplers,
                FlattenedResourceTable = table,
                UserData = userData,
                DeviceAddressRanges = ranges,
                MipStatistics = statistics,
                Heaps = heaps,
                Origin = new FastOrigin(plan, inputs, memo.Specialization),
            };
            specialization = memo.Specialization;
            failure = ResourceMaterializationFailure.None;
            return true;
        }

        var images = new uint[imageCount][];
        for (var index = 0; index < imageCount; index++)
        {
            images[index] = output.Source(bufferCount + index).ToArray();
        }

        var samplers = new uint[samplerCount][];
        for (var index = 0; index < samplerCount; index++)
        {
            samplers[index] = output.Source(bufferCount + imageCount + index).ToArray();
        }

        var materialized = new MaterializedSnapshot { Buffers = buffers, Images = images, Samplers = samplers, FlattenedTable = table, UserData = userData, Heaps = heaps };
        return SpecializeAndRemember(plan, inputs, materialized, ranges, memos, ref snapshot, ref specialization, out failure);
    }

    private static List<uint> OutputImageGroups(MaterializationProgram.Output output, int bufferCount, int imageCount,
        IReadOnlyList<ImageSpecialization> views, IReadOnlyList<ImageResource> uses)
    {
        var images = new uint[imageCount][];
        for (var index = 0; index < imageCount; index++)
        {
            images[index] = output.Source(bufferCount + index).ToArray();
        }

        return DescriptorBindingAliases.Group(images, images.Length, views, uses);
    }

    // An exact descriptor hit needs neither the per-word mask nor a second equality check.
    // A changed descriptor can still match when only the recorded statistics differ.
    internal static bool MatchImageWords(ReadOnlySpan<uint> key, ReadOnlySpan<uint> current, uint ignoredEnableBits, out bool changed)
    {
        changed = !current.SequenceEqual(key);
        return !changed || (current.Length == key.Length && SameUnlessStatistics(key, current, ignoredEnableBits));
    }

    private static bool MatchesOutput(SpecializationMemo memo, MaterializationProgram.Output output, int bufferCount, int imageCount, int samplerCount,
        out bool statisticsDiffer)
    {
        statisticsDiffer = false;
        if (memo.KeyImages.Length != imageCount || memo.KeySamplers.Length != samplerCount || memo.KeyBuffers.Length != bufferCount * 2)
        {
            return Fail();
        }

        for (var index = 0; index < bufferCount; index++)
        {
            var words = output.Source(index);
            if (words.Length != 4 || BufferMemoKey(words) != memo.KeyBuffers[index * 2] || words[3] != memo.KeyBuffers[index * 2 + 1])
            {
                return Fail();
            }
        }

        for (var index = 0; index < samplerCount; index++)
        {
            if (!output.Source(bufferCount + imageCount + index).SequenceEqual(memo.KeySamplers[index]))
            {
                return Fail();
            }
        }

        for (var index = 0; index < imageCount; index++)
        {
            if (!MatchImageWords(memo.KeyImages[index], output.Source(bufferCount + index), ResourceSnapshot.MipStatisticsEnableWordMask, out var changed))
            {
                return Fail();
            }

            statisticsDiffer |= changed;
        }

        return true;
    }

    // The program failed for this draw: the general evaluator materializes it, still remembered.
    private static bool MaterializeFastFromSnapshot(
        ShaderResourcePlan plan,
        ResourceRuntimeInputs inputs,
        ref ResourceSnapshot snapshot,
        ref ResourceSpecialization specialization,
        out ResourceMaterializationFailure failure)
    {
        if (!MaterializeSnapshot(plan, inputs, captureSelectorDiagnostic: false, out var materialized, out var programRanges, out failure))
        {
            return Fail();
        }

        if (plan.NormalizeBufferDescriptor is { } normalize)
        {
            for (var index = 0; index < materialized.Buffers.Length; index++)
                materialized.Buffers[index] = normalize(materialized.Buffers[index]);
        }

        _fastMaterializations.Increment();
        var ranges = programRanges ?? DeviceAddressRangePlanner.Evaluate(plan, inputs);
        foreach (var range in ranges)
        {
            if (!plan.WrittenRangeSlotByHandle.TryGetValue(range.Handle, out var slot))
            {
                continue;
            }

            var offset = (int)slot;
            materialized.FlattenedTable[offset] = (uint)range.Base;
            materialized.FlattenedTable[offset + 1] = (uint)(range.Base >> 32);
            materialized.FlattenedTable[offset + 2] = (uint)Math.Min(range.Size, uint.MaxValue);
        }

        var memos = (SpecializationMemoTable?)Volatile.Read(ref plan.SpecializationMemos);
        SpecializationMemo? memo = null;
        var statisticsDiffer = false;
        if (memos is not null && TrySpecializationKeyHash(materialized, out var hash))
        {
            for (var slot = NextSpecializationMemo(memos, hash, 0); slot >= 0; slot = NextSpecializationMemo(memos, hash, slot + 1))
            {
                if (Volatile.Read(ref memos.Entries[slot]) is { } entry && entry.Hash == hash && MatchesMemo(entry, materialized, out statisticsDiffer) &&
                    (!statisticsDiffer || entry.StatisticsKeepGroups() || entry.Specialization.ImageDescriptorGroups.SequenceEqual(
                        DescriptorBindingAliases.Group(materialized.Images, materialized.Images.Length, entry.Specialization.Images, plan.Info.Images))))
                {
                    memo = entry;
                    break;
                }
            }
        }

        if (memo is not null)
        {
            foreach (var words in materialized.Buffers)
            {
                if ((words[3] >> 30) != 0)
                {
                    Array.Clear(words);
                }
            }

            _fastSpecializationHits.Increment();
            uint[]? statistics = null;
            if (statisticsDiffer)
            {
                _fastStatisticsHits.Increment();
                statistics = new uint[materialized.Images.Length];
                for (var index = 0; index < statistics.Length; index++)
                {
                    var words = materialized.Images[index];
                    statistics[index] = words.Length >= 7 ? ResourceSnapshot.MipStatisticsOf(words[5], words[6]) : ResourceSnapshot.NoMipStatistics;
                }
            }

            snapshot = new ResourceSnapshot
            {
                Buffers = materialized.Buffers,
                Images = memo.Images,
                Samplers = memo.Samplers,
                FlattenedResourceTable = materialized.FlattenedTable,
                UserData = materialized.UserData,
                DeviceAddressRanges = ranges,
                MipStatistics = statistics,
                Heaps = materialized.Heaps,
                Origin = new FastOrigin(plan, inputs, memo.Specialization),
            };
            specialization = memo.Specialization;
            failure = ResourceMaterializationFailure.None;
            return true;
        }

        return SpecializeAndRemember(plan, inputs, materialized, ranges, memos, ref snapshot, ref specialization, out failure);
    }

    private static bool SpecializeAndRemember(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, MaterializedSnapshot materialized,
        DeviceAddressRange[] ranges, SpecializationMemoTable? memos, ref ResourceSnapshot snapshot, ref ResourceSpecialization specialization,
        out ResourceMaterializationFailure failure)
    {
        var keyImages = new uint[materialized.Images.Length][];
        for (var index = 0; index < keyImages.Length; index++)
        {
            keyImages[index] = [.. materialized.Images[index]];
        }

        var keySamplers = new uint[materialized.Samplers.Length][];
        for (var index = 0; index < keySamplers.Length; index++)
        {
            keySamplers[index] = [.. materialized.Samplers[index]];
        }

        var keyBuffers = new uint[materialized.Buffers.Length * 2];
        var keyable = true;
        for (var index = 0; index < materialized.Buffers.Length; index++)
        {
            var words = materialized.Buffers[index];
            if (words.Length != 4)
            {
                keyable = false;
                break;
            }

            keyBuffers[index * 2] = BufferMemoKey(words);
            keyBuffers[index * 2 + 1] = words[3];
        }

        if (!BuildSpecialization(plan, materialized, out var nextSnapshot, out var nextSpecialization, out failure, null))
        {
            return Fail();
        }

        if (keyable)
        {
            memos ??= (SpecializationMemoTable?)Interlocked.CompareExchange(ref plan.SpecializationMemos, new SpecializationMemoTable(), null) ??
                (SpecializationMemoTable)plan.SpecializationMemos!;
            var hash = SpecializationKeyHash(keyImages, keySamplers, keyBuffers);
            var slot = (int)((uint)Interlocked.Increment(ref plan.NextSpecializationMemo) % SpecializationMemoEntries);
            nextSpecialization = ShareWithEarlier(memos, slot, nextSpecialization, nextSnapshot.Images, nextSnapshot.Samplers, keyImages, keySamplers);
            Volatile.Write(ref memos.Entries[slot], new SpecializationMemo
            {
                Hash = hash,
                KeyImages = keyImages,
                KeySamplers = keySamplers,
                KeyBuffers = keyBuffers,
                Buffers = nextSnapshot.Buffers,
                FlattenedTable = nextSnapshot.FlattenedTable,
                Images = nextSnapshot.Images,
                Samplers = nextSnapshot.Samplers,
                Specialization = nextSpecialization,
            });
            Volatile.Write(ref memos.Hashes[slot], hash);
        }

        snapshot = new ResourceSnapshot
        {
            Buffers = nextSnapshot.Buffers,
            Images = nextSnapshot.Images,
            Samplers = nextSnapshot.Samplers,
            FlattenedResourceTable = nextSnapshot.FlattenedTable,
            UserData = nextSnapshot.UserData,
            DeviceAddressRanges = ranges,
            Heaps = materialized.Heaps,
            Origin = new FastOrigin(plan, inputs, nextSpecialization),
        };
        specialization = nextSpecialization;
        failure = ResourceMaterializationFailure.None;
        return true;
    }

    private static bool MatchesMemo(SpecializationMemo memo, MaterializedSnapshot snapshot, out bool statisticsDiffer)
    {
        statisticsDiffer = false;
        if (memo.KeyImages.Length != snapshot.Images.Length || memo.KeySamplers.Length != snapshot.Samplers.Length ||
            memo.KeyBuffers.Length != snapshot.Buffers.Length * 2)
        {
            return Fail();
        }

        for (var index = 0; index < snapshot.Buffers.Length; index++)
        {
            var words = snapshot.Buffers[index];
            if (words.Length != 4 || BufferMemoKey(words) != memo.KeyBuffers[index * 2] || words[3] != memo.KeyBuffers[index * 2 + 1])
            {
                return Fail();
            }
        }

        for (var index = 0; index < snapshot.Samplers.Length; index++)
        {
            if (!snapshot.Samplers[index].AsSpan().SequenceEqual(memo.KeySamplers[index]))
            {
                return Fail();
            }
        }

        for (var index = 0; index < snapshot.Images.Length; index++)
        {
            var current = snapshot.Images[index];
            var key = memo.KeyImages[index];
            if (current.Length != key.Length)
            {
                return Fail();
            }

            for (var word = 0; word < current.Length; word++)
            {
                if (current[word] == key[word])
                {
                    continue;
                }

                var mask = word == 5 ? ResourceSnapshot.MipStatisticsEnableWordMask : word == 6 ? ResourceSnapshot.MipStatisticsSlotWordMask : 0u;
                if (((current[word] ^ key[word]) & ~mask) != 0)
                {
                    return Fail();
                }

                statisticsDiffer = true;
            }
        }

        return true;
    }

    // Evaluates only the flattened table, laid out as a full materialization lays it out
    // before specialization; the written device-address slots are left zero for the caller.
    public static bool TryEvaluateTable(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, out uint[] table)
    {
        var additionalTableWords = checked(plan.WrittenRangeCount * ShaderResourcePlan.WrittenRangeDwordCount);
        // Only this table-only caller can omit descriptor branch activity.
        if (RuntimeValueEvaluator.HasResourceStructure(plan) && plan.CompiledTableTransaction is { } transaction)
        {
            ResourceMaterializationCache.RecordEvaluationPath(plan, "compiled_table");
            return transaction.Evaluate(inputs, additionalTableWords, out _, out table);
        }
        return RuntimeValueEvaluator.EvaluateSources(plan, [], inputs, plan.CleanFlatSlots, evaluateTable: true,
            out _, out table, out _, additionalTableWords: additionalTableWords);
    }

    // ---- snapshot ----

    internal static Action<ShaderResourcePlan, ResourceRuntimeInputs, List<DescriptorWords>, uint[], DeviceAddressRange[]>? ProgramCheck;

    private static readonly ThreadCounter _programRuns = new();
    private static readonly ThreadCounter _programFallbacks = new();
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, long[]> _programIneligible = new();

    public static string TakeProgramReport()
    {
        var parts = new List<string>();
        foreach (var (reason, count) in _programIneligible)
        {
            var taken = Interlocked.Exchange(ref count[0], 0);
            if (taken != 0)
            {
                parts.Add(reason + ":" + taken.ToString(System.Globalization.CultureInfo.InvariantCulture));
            }
        }

        return FormattableString.Invariant($"program_runs={_programRuns.Take()} program_fallbacks={_programFallbacks.Take()} ") +
            "program_ineligible=" + string.Join(",", parts);
    }

    private static void NoteProgramIneligible(string reason) =>
        Interlocked.Increment(ref _programIneligible.GetOrAdd(reason, static _ => new long[1])[0]);

    private static bool MaterializeSnapshot(ShaderResourcePlan plan, ResourceRuntimeInputs inputs,
        bool captureSelectorDiagnostic, out MaterializedSnapshot snapshot, out DeviceAddressRange[]? ranges, out ResourceMaterializationFailure failure)
    {
        using var snapshotProfile = ResourceMaterializationProfile.Measure(ResourceMaterializationProfile.Phase.Snapshot);
        failure = ResourceMaterializationFailure.Other;
        snapshot = TakeMaterialized();
        ranges = null;
        if (plan.RequiresSpecializationMemory && inputs.ReadCleanMemory is null)
        {
            return Fail();
        }

        var additionalTableWords = checked(plan.WrittenRangeCount * ShaderResourcePlan.WrittenRangeDwordCount);
        List<DescriptorWords> values;
        uint[] table;
        bool[] activeSources = [];
        var program = inputs.TablePhase is null && !captureSelectorDiagnostic ? plan.MaterializationProgram : null;
        var spareValues = program is not null ? TakeSourceList() : null;
        if (program is not null && (ExtendsPlannedRanges(plan) || plan.HeapRecordSources.Count != 0))
        {
            RuntimeValueEvaluator.LearnPendingDataOfProgram(plan, inputs);
        }

        if (program is not null && program.TryRun(plan, inputs, additionalTableWords, out values, out table, out var programRanges, out activeSources, spareValues))
        {
            _programRuns.Increment();
            ranges = ExtendsPlannedRanges(plan) ? DeviceAddressRangePlanner.Extend(plan, inputs, programRanges) : programRanges;
            ProgramCheck?.Invoke(plan, inputs, values, table, ranges);
        }
        else
        {
            if (program is not null)
            {
                _programFallbacks.Increment();
            }
            else
            {
                NoteProgramIneligible(inputs.TablePhase is not null ? "table_phase" : captureSelectorDiagnostic ? "diagnostic" : plan.MaterializationProgramIneligibility);
            }
            if (!RuntimeValueEvaluator.EvaluateSources(plan, plan.MaterializationSources, inputs, plan.CleanFlatSlots,
                evaluateTable: true, out values, out table, out activeSources, additionalTableWords))
            {
                SpecializationFailed(DiagnoseSnapshotEvaluationFailure(plan, inputs, activeSources));
                return Fail();
            }
        }

        var cursor = 0;
        snapshot.Buffers = new uint[plan.Info.Buffers.Count][];
        for (var index = 0; index < snapshot.Buffers.Length; index++)
            snapshot.Buffers[index] = values[cursor++].Dwords;
        snapshot.FlattenedTable = table;
        snapshot.Images = new uint[plan.Info.Images.Count][];
        for (var imageIndex = 0; imageIndex < plan.Info.Images.Count; imageIndex++)
        {
            var image = plan.Info.Images[imageIndex];
            var source = plan.DescriptorSources[(int)image.Source];
            if (source.IndirectImage is { } indirect)
            {
                if (activeSources.Length != 0 && !activeSources[image.Source])
                {
                    snapshot.Images[imageIndex] = new uint[8];
                    continue;
                }
                var cleanInputs = inputs.WithReader(inputs.ReadCleanMemory);
                if (indirect.DirectCandidates is { } directCandidates)
                {
                    if (indirect.DirectTableSource is { } tableSource &&
                        RuntimeValueEvaluator.EvaluateSources(plan, [tableSource], cleanInputs, [], evaluateTable: false, out var recordTables, out _) &&
                        ScalarBufferSize(recordTables[0].Dwords) > indirect.DirectTableEnd)
                    {
                        // The table holds more records than are listed, and the shader may pick any of them. The heap reads
                        // the record it picks at run time; without one, a record past the listed ones reads as null.
                        if (plan.ReplanOversizedImageTables && !plan.NullIncompatibleImageCandidates)
                        {
                            failure = ResourceMaterializationFailure.OversizedImageTable;
                            return false;
                        }

                        if (Interlocked.Increment(ref LongRecordTableWarnings) <= 8)
                        {
                            Console.Error.WriteLine(
                                $"[SHADER][WARN] A table of records goes on past its {directCandidates.Count} candidates: hash=0x{plan.Hash:X16} " +
                                $"image={imageIndex} bytes={ScalarBufferSize(recordTables[0].Dwords)} listed={indirect.DirectTableEnd}; the later " +
                                "records' images read as null.");
                        }
                    }

                    // A counted loop reads only the records below its bound; the others stay null and unread. A bound
                    // the host cannot read leaves every record null, as the access read before it had candidates.
                    var reached = directCandidates.Select(_ => true).ToArray();
                    if (indirect.DirectLimitSource is { } limitSource)
                    {
                        var readable = RuntimeValueEvaluator.EvaluateSources(plan, [limitSource], cleanInputs, [], evaluateTable: false,
                            out var bounds, out _);
                        var bound = readable ? bounds[0].Dwords[0] : 0u;
                        if (readable && directCandidates[^1].Counter is { } lastCounter &&
                            CounterWithinLimit(lastCounter + 1, bound, indirect.DirectLimitInclusive, indirect.DirectLimitSigned) &&
                            Interlocked.Increment(ref LoopBoundWarnings) <= 8)
                        {
                            Console.Error.WriteLine(
                                $"[SHADER][WARN] A counted loop reads records past its {directCandidates.Count} candidates: hash=0x{plan.Hash:X16} " +
                                $"image={imageIndex} bound={bound}; the later records read the first record's image.");
                        }
                        for (var candidateIndex = 0; candidateIndex < reached.Length; candidateIndex++)
                        {
                            reached[candidateIndex] = directCandidates[candidateIndex].Counter is not { } counter ||
                                readable && CounterWithinLimit(counter, bound, indirect.DirectLimitInclusive, indirect.DirectLimitSigned);
                        }
                    }

                    var reachedSources = directCandidates.Where((_, candidateIndex) => reached[candidateIndex])
                        .Select(candidate => candidate.Source).ToArray();
                    List<DescriptorWords> reachedDescriptors;
                    if (indirect.DirectRecordsMayEnd)
                    {
                        if (!TryReadRecordsUpToTheEnd(plan, reachedSources, cleanInputs, out reachedDescriptors))
                            return false;
                    }
                    else if (!RuntimeValueEvaluator.EvaluateSources(plan, reachedSources, cleanInputs, [], evaluateTable: false,
                        out reachedDescriptors, out _))
                    {
                        return Fail();
                    }
                    var directTable = new IndirectImageTable
                    {
                        Resource = (uint)imageIndex,
                        LoopSelected = inputs.NullsOffClassLoopRecords && directCandidates.Any(candidate => candidate.Counter is not null),
                    };
                    var nextReached = 0;
                    for (var candidateIndex = 0; candidateIndex < directCandidates.Count; candidateIndex++)
                    {
                        var descriptor = DescriptorWords.Empty(8);
                        if (reached[candidateIndex])
                        {
                            descriptor = reachedDescriptors[nextReached++];
                            if (plan.NormalizeImageDescriptor is not null)
                                descriptor = new DescriptorWords(NormalizeImage(plan, descriptor.Dwords, "direct-candidate"));
                        }
                        if (!UsableTableCandidate(descriptor.Dwords, image))
                            descriptor = DescriptorWords.Empty(8);
                        var existing = directTable.Descriptors.FindIndex(candidate => candidate.SameAs(descriptor));
                        if (existing < 0)
                        {
                            existing = directTable.Descriptors.Count;
                            directTable.Descriptors.Add(descriptor);
                        }
                        directTable.Keys.Add(directCandidates[candidateIndex].Offset);
                        directTable.Candidates.Add((uint)existing);
                    }
                    snapshot.Images[imageIndex] = directTable.Descriptors[(int)directTable.Candidates[0]].Dwords;
                    if (KeepsTable(plan, directTable, imageIndex)) snapshot.IndirectImages.Add(directTable);
                    continue;
                }
                if (indirect.WaveIndexed is { } waveIndexed)
                {
                    if (!RuntimeValueEvaluator.EvaluateSources(plan, [indirect.HeapSource], cleanInputs, [], evaluateTable: false,
                        out var waveSources, out _))
                        return Fail();
                    if (!MaterializeWaveIndexedImage(plan, indirect, waveIndexed, waveSources[0], image, image.R128, inputs, out var waveTable, out failure))
                        return Fail();
                    snapshot.Images[imageIndex] = waveTable.Descriptors[(int)waveTable.Candidates[0]].Dwords;
                    if (KeepsTable(plan, waveTable, imageIndex))
                    {
                        waveTable.Resource = (uint)imageIndex;
                        snapshot.IndirectImages.Add(waveTable);
                    }
                    continue;
                }
                if (indirect.Dense)
                {
                    if (!RuntimeValueEvaluator.EvaluateSources(plan, [indirect.HeapSource], cleanInputs, [], evaluateTable: false,
                        out var denseSources, out _))
                        return false;
                    if (indirect.Bindless)
                    {
                        if (!MaterializeBindlessImage(indirect, denseSources[0], image.R128, inputs, out var bindless, out failure))
                            return false;
                        // The root binds a null texture of its class; the table names everything else.
                        bindless.Resource = (uint)imageIndex;
                        snapshot.Images[imageIndex] = new uint[8];
                        snapshot.BindlessImages.Add(bindless);
                        continue;
                    }

                    if (!MaterializeDenseIndirectImage(plan, indirect, denseSources[0], image, image.R128, inputs, out var denseTable, out failure))
                        return false;
                    // The first descriptor is the root: the first probed entry, or the null one a V# table leads with.
                    snapshot.Images[imageIndex] = denseTable.Descriptors[0].Dwords;
                    if (KeepsTable(plan, denseTable, imageIndex))
                    {
                        denseTable.Resource = (uint)imageIndex;
                        snapshot.IndirectImages.Add(denseTable);
                    }
                    continue;
                }
                IndirectImageTable indirectTable;
                if (!RuntimeValueEvaluator.EvaluateSources(plan, [indirect.MaterialSource, indirect.HeapSource], cleanInputs, [], evaluateTable: false, out var tables, out _) ||
                    !MaterializeIndirectImage(plan, indirect, tables[0], tables[1], image, inputs, captureSelectorDiagnostic, out indirectTable, out failure))
                {
                    if (!indirect.SharedSelector)
                    {
                        return Fail();
                    }

                    // The table is unreadable now: keep the null image this access read as before it had a table.
                    snapshot.Images[imageIndex] = new uint[8];
                    failure = ResourceMaterializationFailure.None;
                    continue;
                }

                snapshot.Images[imageIndex] = indirectTable.Descriptors[(int)indirectTable.Candidates[0]].Dwords;
                if (indirectTable.Descriptors.Count > 1 || (!indirect.SharedSelector && KeepsTable(plan, indirectTable, imageIndex)))
                {
                    indirectTable.Resource = (uint)imageIndex;
                    indirectTable.Shared = indirect.SharedSelector;
                    snapshot.IndirectImages.Add(indirectTable);
                }
            }
            else
            {
                var descriptor = new DescriptorWords(NormalizeImage(plan, values[cursor++].Dwords, "direct"));
                if (!ValidImageDescriptor(descriptor.Dwords, image.R128))
                {
                    TraceInvalidDescriptor(plan, imageIndex, descriptor.Dwords);
                    TraceZeroDescriptor(plan, imageIndex, image.Source, descriptor.Dwords, inputs,
                        activeSources.Length == 0 || activeSources[image.Source]);
                    descriptor = DescriptorWords.Empty(descriptor.DwordCount);
                }

                snapshot.Images[imageIndex] = descriptor.Dwords;
            }
        }

        FitSharedImageTables(plan, snapshot);
        snapshot.Samplers = new uint[plan.Info.Samplers.Count][];
        for (var index = 0; index < snapshot.Samplers.Length; index++)
            snapshot.Samplers[index] = values[cursor++].Dwords;

        // Bounded runtime V# tables: the whole table is read and validated before it is
        // published, so a single unreadable candidate leaves the previous snapshot intact.
        foreach (var candidatePlan in plan.BufferCandidateTables)
        {
            if (candidatePlan.SourceSrtResource == DescriptorConstants.NoIndex ||
                !RuntimeValueEvaluator.EvaluateSources(plan, [candidatePlan.SourceSrtResource], inputs, [], evaluateTable: false,
                    out var srtSources, out _) || srtSources.Count == 0)
            {
                return Fail();
            }

            if (!MaterializeBufferCandidateTable(plan, candidatePlan, srtSources[0], inputs, out var candidateTable))
            {
                return Fail();
            }

            snapshot.BufferCandidateTables.Add(candidateTable);
        }

        if (!TryEvaluateHeaps(plan, inputs, out snapshot.Heaps))
        {
            return Fail();
        }

        // One draw's user data is built for that draw and never written again, so the snapshot
        // can hold the array it was given; a copy only matters once the snapshot is cached,
        // and a cached one is handed out carrying the user data of the draw that reuses it.
        snapshot.UserData = inputs.UserData as uint[] ?? inputs.UserData.ToArray();
        // The snapshot holds the words' arrays; the list that carried them is done with.
        if (ReferenceEquals(values, spareValues))
        {
            ReturnSourceList(values);
        }

        return true;
    }

    // Reads every candidate the loop guard can select from the guest SRT, validates it and
    // records the run-time probe key (its base-address low dword) -> candidate mapping.
    // Distinct keys are required so the mapping is unambiguous; identical descriptors share
    // one candidate.
    private static bool MaterializeBufferCandidateTable(
        ShaderResourcePlan plan,
        BufferCandidateTablePlan table,
        DescriptorWords srt,
        ResourceRuntimeInputs inputs,
        out BufferCandidateTable result)
    {
        result = new BufferCandidateTable { MemoryIndex = table.MemoryIndices.Count != 0 ? table.MemoryIndices[0] : -1 };
        if (srt.DwordCount != 4)
        {
            return Fail();
        }

        int count;
        if (table.IsStaticallyBounded)
        {
            count = table.Count;
        }
        else
        {
            if (table.Limit is null)
            {
                return Fail();
            }

            using var scratch = RuntimeEvaluationScratch.Rent();
            var evaluator = new RuntimeValueEvaluator(scratch, plan, inputs);
            if (!evaluator.Evaluate(table.Limit, out var limit) || !table.TryResolveCount(limit, out count))
            {
                return Fail();
            }
        }

        if (count <= 0 || count > table.Cap)
        {
            return Fail();
        }

        var keyToCandidate = new Dictionary<uint, uint>();
        for (var index = 0; index < count; index++)
        {
            var offset = unchecked(table.MinOffset + (uint)index * table.CandidateSpacing);
            var words = new uint[4];
            if (!ReadScalarBuffer(srt.Dwords, offset, inputs, words)) return Fail();

            // A descriptor whose reserved bits are set is unbound and reads as zero.
            if ((words[3] >> 30) != 0)
            {
                Array.Clear(words);
            }

            var descriptor = new DescriptorWords(words);
            if (keyToCandidate.TryGetValue(words[0], out var existing))
            {
                // Two different descriptors sharing one probe key cannot be told apart at
                // run time; reject precisely instead of guessing.
                if (!result.Descriptors[(int)existing].SameAs(descriptor))
                {
                    return Fail();
                }

                continue;
            }

            var candidate = (uint)result.Descriptors.Count;
            result.Descriptors.Add(descriptor);
            keyToCandidate[words[0]] = candidate;
        }

        result.Keys = [.. keyToCandidate.Keys];
        result.Candidates = result.Keys.Select(key => keyToCandidate[key]).ToList();
        return true;
    }

    private static string DiagnoseSnapshotEvaluationFailure(
        ShaderResourcePlan plan,
        ResourceRuntimeInputs inputs,
        IReadOnlyList<bool> activeSources)
    {
        var cleanEvaluator = new RuntimeValueEvaluator(
            plan,
            inputs.WithReader(inputs.ReadCleanMemory));
        var evaluator = new RuntimeValueEvaluator(
            plan,
            inputs,
            plan.CleanFlatSlots,
            cleanEvaluator);

        foreach (var sourceIndex in plan.MaterializationSources)
        {
            if (sourceIndex >= plan.DescriptorSources.Count)
            {
                return $"descriptor source {sourceIndex} is outside the source table";
            }

            if (activeSources.Count != 0 && !activeSources[(int)sourceIndex])
            {
                continue;
            }

            var source = plan.DescriptorSources[(int)sourceIndex];
            for (var dword = 0; dword < source.Dwords.Length; dword++)
            {
                if (!evaluator.Evaluate(source.Dwords[dword], out _))
                {
                    return $"descriptor source {sourceIndex} dword {dword} cannot be evaluated: " +
                        DescribeEvaluationValue(plan, inputs, evaluator, source.Dwords[dword]);
                }
            }
        }

        foreach (var read in plan.TableReads)
        {
            var clean = read.FlatOffset < plan.CleanFlatSlots.Count &&
                plan.CleanFlatSlots[(int)read.FlatOffset] != 0;
            var selected = clean ? cleanEvaluator : evaluator;
            if (read.FlatOffset >= plan.TableReads.Count || !selected.Evaluate(read.Value, out _))
            {
                return $"resource table read {read.FlatOffset} cannot be evaluated: " +
                    DescribeEvaluationValue(plan, inputs, selected, read.Value);
            }
        }

        return "descriptor snapshot evaluation failed without an isolated source";
    }

    private static string DescribeEvaluationValue(
        ShaderResourcePlan plan,
        ResourceRuntimeInputs inputs,
        RuntimeValueEvaluator evaluator,
        ScalarValue value,
        int depth = 0)
    {
        if (depth >= 6)
        {
            return value.ToString();
        }

        if (value.Kind == ScalarValueKind.ResourceTableWord)
        {
            var slot = (int)value.Payload;
            if ((uint)slot < plan.TableReads.Count)
            {
                var read = plan.TableReads[slot];
                return $"table-slot={slot} flat={read.FlatOffset} value=" +
                    DescribeEvaluationValue(plan, inputs, evaluator, read.Value, depth + 1);
            }

            return $"table-slot={slot} (outside table)";
        }

        if (value.Kind is ScalarValueKind.ScalarAddressWord or ScalarValueKind.ScalarBufferWord &&
            value.MemoryIndex >= 0 && value.MemoryIndex < plan.Memory.Count)
        {
            var memory = plan.Memory[value.MemoryIndex];
            var detail = $"{value.Kind} memory={value.MemoryIndex} pc=0x{memory.Pc:X8} " +
                $"opcode={memory.Opcode} offset={memory.Offset} operands=[{string.Join(", ", value.Operands.Select(operand =>
                    DescribeEvaluationValue(plan, inputs, evaluator, operand, depth + 1)))}]";
            if (value.Operands.Length >= 2 && value.Operands[0].Operands.Length >= 2 &&
                evaluator.EvaluateWide(value.Operands[0].Operands[0], out var low) &&
                evaluator.EvaluateWide(value.Operands[0].Operands[1], out var high) &&
                evaluator.EvaluateWide(value.Operands[1], out var dynamicOffset))
            {
                var baseAddress = ((high << 32) | (uint)low) & AddressMask;
                var relative = (long)(int)memory.Offset + (uint)dynamicOffset;
                if (relative >= 0 && baseAddress <= AddressMask - (ulong)relative)
                {
                    var address = (baseAddress + (ulong)relative) & ~3ul;
                    var regular = inputs.ReadMemory is not null && inputs.ReadMemory(address, out _);
                    var clean = inputs.ReadCleanMemory is not null && inputs.ReadCleanMemory(address, out _);
                    detail += $" base=0x{baseAddress:X16} dynamic=0x{dynamicOffset:X} " +
                        $"address=0x{address:X16} readable={regular} clean={clean}";
                }
            }

            return detail;
        }

        if (value.Kind is ScalarValueKind.AddressHandle or ScalarValueKind.BufferHandle or
            ScalarValueKind.ImageHandle or ScalarValueKind.SamplerHandle)
        {
            return $"{value.Kind}[{string.Join(", ", value.Operands.Select(operand =>
                DescribeEvaluationValue(plan, inputs, evaluator, operand, depth + 1)))}]";
        }

        if (value.Kind is ScalarValueKind.Phi or ScalarValueKind.Select or ScalarValueKind.Operation)
        {
            return $"{value} operands=[{string.Join(", ", value.Operands.Select(operand =>
                DescribeEvaluationValue(plan, inputs, evaluator, operand, depth + 1)))}]";
        }

        return value.ToString();
    }

    private static readonly HashSet<(ulong Hash, int Image, string Words)> _gatherOn3DReports = new();

    // The hardware gathers 2D, cube and 2D-array images only, so a gather whose T# is 3D is a guest descriptor the instruction
    // does not describe; the translator emulates it. One line per distinct shader, image slot and T#.
    private static void ReportGatherOn3D(ShaderResourcePlan plan, int index, ImageResource instruction, ReadOnlySpan<uint> descriptor)
    {
        var words = string.Join(" ", descriptor[..Math.Min(8, descriptor.Length)].ToArray().Select(word => $"{word:X8}"));
        lock (_gatherOn3DReports)
        {
            if (!_gatherOn3DReports.Add((plan.Hash, index, words)))
            {
                return;
            }
        }

        Console.Error.WriteLine(
            $"[GPU][INFO] Gather on a 3D T#: hash=0x{plan.Hash:X16} stage={plan.Stage} image={index} instruction_dimension={instruction.Dimension} " +
            $"t_type={GuestImageFormat.ImageTypeOf(descriptor)} t_words={words}");
    }

    private static readonly HashSet<uint> NulledSampledFormats = new();

    // Whether a compare access reads a mipmapped image, and so compares in the shader (see BuildSpecialization).
    // SHARPEMU_TRACE_MIPMAPPED_COMPARE=1 names each such program and image once.
    private static readonly bool TracesMipmappedCompare = Environment.GetEnvironmentVariable("SHARPEMU_TRACE_MIPMAPPED_COMPARE") == "1";
    private static readonly HashSet<(ulong, int)> TracedMipmappedCompares = new();

    private static bool MipmappedCompare(ulong hash, int image, ReadOnlySpan<uint> descriptor)
    {
        if (!GuestImageFormat.IsMipmapped(descriptor))
        {
            return false;
        }

        if (TracesMipmappedCompare)
        {
            lock (TracedMipmappedCompares)
            {
                if (TracedMipmappedCompares.Add((hash, image)))
                {
                    Console.Error.WriteLine($"[SHADER][MIPMAPPED-COMPARE] hash=0x{hash:X16} image={image} words={string.Join(",", descriptor.ToArray().Select(word => $"{word:X8}"))}");
                }
            }
        }

        return true;
    }

    private static void ReportNulledSampledFormat(uint format)
    {
        lock (NulledSampledFormats)
        {
            if (NulledSampledFormats.Add(format))
            {
                Console.Error.WriteLine($"[GPU][WARN] A sampled image descriptor uses unsupported format {format}; it is bound as a null texture.");
            }
        }
    }

    private static readonly HashSet<(uint Format, bool Wide)> NulledAtomicFormats = new();

    private static void ReportNulledAtomicFormat(uint format, bool wide)
    {
        lock (NulledAtomicFormats)
        {
            if (NulledAtomicFormats.Add((format, wide)))
            {
                Console.Error.WriteLine(
                    $"[GPU][WARN] A {(wide ? 64 : 32)}-bit image atomic uses a descriptor of format {format}, which holds no texel of that width; it is bound as a null storage image.");
            }
        }
    }

    // Frontend-specific image conversion must precede validation, including indirect
    // candidates. AGC frontends have no hook and keep their exact existing words.
    private static uint[] NormalizeImage(ShaderResourcePlan plan, uint[] words, string source) =>
        plan.NormalizeImageDescriptor is { } normalize ? normalize(words, plan.Stage, plan.Hash, source) : words;

    private static bool NullImageDescriptor(ReadOnlySpan<uint> descriptor) =>
        descriptor[0] == 0 && (descriptor[1] & 0xFF) == 0;

    // Word 2 bit 31 is RESOURCE_LEVEL, which the hardware wants set: descriptors a title
    // builds itself (Demon's Souls' reflection-probe cubes) carry it, the driver's do not.
    private static bool ReservedImageBitsClear(ReadOnlySpan<uint> descriptor)
    {
        ReadOnlySpan<uint> reserved =
        [
            // GFX10/10.3 word 2 bit 31 is RESOURCE_LEVEL, not reserved.
            0x00000000u, 0x20000000u, 0x70003000u, 0x00000000u,
            0xe000e000u, 0xf9000000u, 0x00007b00u, 0x00000000u,
        ];
        for (var dword = 0; dword < reserved.Length; dword++)
        {
            if ((descriptor[dword] & reserved[dword]) != 0)
                return Fail();
        }
        return true;
    }

    // SHARPEMU_TRACE_NULL_DESCRIPTORS=1: an image whose descriptor holds something but reads as null
    // because the host rejects it (type, format or slice range), once per program and image, with its words.
    private static readonly bool TraceNullDescriptors =
        Environment.GetEnvironmentVariable("SHARPEMU_TRACE_NULL_DESCRIPTORS") == "1";

    private static readonly HashSet<(ulong, int)> TracedInvalidDescriptors = [];
    private static int LoopBoundWarnings;
    private static int LongRecordTableWarnings;
    private static readonly HashSet<ulong> TracedZeroNeighbourhoods = [];

    private static void TraceInvalidDescriptor(ShaderResourcePlan plan, int imageIndex, uint[] words)
    {
        if (!TraceNullDescriptors || words.All(word => word == 0))
        {
            return;
        }

        lock (TracedInvalidDescriptors)
        {
            if (!TracedInvalidDescriptors.Add((plan.Hash, imageIndex)))
            {
                return;
            }
        }

        Console.Error.WriteLine(
            $"[SHADER][INVALID-DESCRIPTOR] hash=0x{plan.Hash:X16} stage={plan.Stage} image={imageIndex} " +
            $"type={GuestImageFormat.ImageTypeOf(words)} format={GuestImageFormat.FormatOf(words)} words=" +
            string.Join(",", words.Select(word => word.ToString("X8", System.Globalization.CultureInfo.InvariantCulture))));
    }

    // SHARPEMU_TRACE_NULL_DESCRIPTORS=1 as well: an image whose descriptor is all zero, once per program and image,
    // with the guest addresses its descriptor was read from (none when it is user data).
    private static void TraceZeroDescriptor(ShaderResourcePlan plan, int imageIndex, uint source, uint[] words,
        ResourceRuntimeInputs inputs, bool active)
    {
        if (!TraceNullDescriptors || words.Any(word => word != 0))
        {
            return;
        }

        lock (TracedInvalidDescriptors)
        {
            if (!TracedInvalidDescriptors.Add((plan.Hash, imageIndex)))
            {
                return;
            }
        }

        var addresses = new List<ulong>();
        var reader = inputs.ReadMemory;
        bool Recording(ulong address, out uint word)
        {
            addresses.Add(address);
            word = 0;
            return reader is not null && reader(address, out word);
        }

        var again = RuntimeValueEvaluator.EvaluateSources(plan, [source], inputs.WithReader(Recording), [], evaluateTable: false,
            out var reevaluated, out _);
        var clean = inputs.ReadCleanMemory is not null && RuntimeValueEvaluator.EvaluateSources(plan, [source],
            inputs.WithReader(inputs.ReadCleanMemory), [], evaluateTable: false, out var cleanEvaluated, out _)
            ? string.Join(",", cleanEvaluated[0].Dwords.Select(word => word.ToString("X8", System.Globalization.CultureInfo.InvariantCulture)))
            : "unreadable";
        var dwordKinds = string.Join(",", plan.DescriptorSources[(int)source].Dwords.Select(dword => dword.Kind.ToString()).Distinct());
        Console.Error.WriteLine(
            $"[SHADER][ZERO-DESCRIPTOR] hash=0x{plan.Hash:X16} stage={plan.Stage} image={imageIndex} active={active} " +
            $"branches={plan.ResourceBranches.Count} kinds={dwordKinds} again=" +
            (again ? string.Join(",", reevaluated[0].Dwords.Select(word => word.ToString("X8", System.Globalization.CultureInfo.InvariantCulture))) : "failed") +
            $" clean={clean} reads=" +
            (addresses.Count == 0 ? "none" : string.Join(",", addresses.Distinct().Take(12).Select(address => $"0x{address:X}"))));
        if (addresses.Count == 0 || reader is null)
            return;

        // The descriptor's neighbourhood (a table of default textures, say) once per address, and whether the GPU
        // has writes pending over the descriptor and the pointer that named it.
        var descriptorAddress = addresses[^1] & ~0x1Ful;
        lock (TracedZeroNeighbourhoods)
        {
            if (!TracedZeroNeighbourhoods.Add(descriptorAddress))
                return;
        }

        var neighbourhood = new List<string>();
        for (var offset = -0x80L; offset < 0x80; offset += sizeof(uint))
        {
            var address = (ulong)((long)descriptorAddress + offset);
            neighbourhood.Add(reader(address, out var word) ? word.ToString("X8", System.Globalization.CultureInfo.InvariantCulture) : "--------");
        }

        Console.Error.WriteLine(
            $"[SHADER][ZERO-DESCRIPTOR] around=0x{descriptorAddress - 0x80:X} pending_descriptor={inputs.DataWritePending?.Invoke(descriptorAddress)} " +
            $"pending_pointer={inputs.DataWritePending?.Invoke(addresses[0])} words={string.Join(" ", neighbourhood)}");
    }

    internal static bool ValidImageDescriptor(ReadOnlySpan<uint> descriptor, bool r128)
    {
        var type = GuestImageFormat.ImageTypeOf(descriptor);
        var format = GuestImageFormat.FormatOf(descriptor);
        if (type < GuestImageFormat.ImageType1D || format == GuestImageFormat.Invalid || format > GuestImageFormat.MaxFormat)
        {
            return Fail();
        }

        if (r128 && type is not (GuestImageFormat.ImageType1D or GuestImageFormat.ImageType2D or GuestImageFormat.ImageType2DMsaa))
        {
            return Fail();
        }

        if (type is GuestImageFormat.ImageTypeCube or
            GuestImageFormat.ImageType1DArray or
            GuestImageFormat.ImageType2DArray or
            GuestImageFormat.ImageType2DMsaaArray)
        {
            var lastSlice = descriptor[4] & 0x1FFF;
            var baseSlice = (descriptor[4] >> 16) & 0x1FFF;
            if (baseSlice > lastSlice)
            {
                return Fail();
            }

        }

        if (type is GuestImageFormat.ImageType2DMsaa or GuestImageFormat.ImageType2DMsaaArray)
        {
            var baseLevel = (descriptor[3] >> 12) & 0xF;
            var fragments = (descriptor[3] >> 16) & 0xF;
            var maxMip = (descriptor[5] >> 4) & 0xF;
            return baseLevel == 0 && fragments is >= 1 and <= 3 && (r128 || maxMip == fragments);
        }

        return true;
    }

    // The instruction samples one kind of image. A descriptor of another kind (the default heap entry, or a key read from some
    // other field of the record) is not something it can sample, so a shared selector reads it as null.
    private static bool SamplesAs(ReadOnlySpan<uint> descriptor, ImageResource image)
    {
        var dimension = DescriptorDimension(descriptor, image);
        return dimension == image.Dimension ||
            image.Dimension is ImageDimension.Dim2D or ImageDimension.Dim2DArray &&
            dimension is ImageDimension.Dim2D or ImageDimension.Dim2DArray;
    }

    // The candidate whose class the most non-null candidates of the table share; the first such on a tie. A dense table has
    // up to 4096 candidates, so they are counted by class and not against each other.
    private static uint MostCommonCandidateClass(List<ImageSpecialization> images, MaterializedSnapshot snapshot, int rootIndex,
        uint first, bool separateSampledDimensions)
    {
        var classes = new Dictionary<CandidateClass, (int Count, uint First)>();
        for (var candidate = (int)first; candidate < images.Count; candidate++)
        {
            if (images[candidate].IndirectRoot == rootIndex && !NullImageDescriptor(snapshot.Images[candidate]))
            {
                var key = ClassOf(images[candidate], separateSampledDimensions);
                classes[key] = classes.TryGetValue(key, out var seen) ? (seen.Count + 1, seen.First) : (1, (uint)candidate);
            }
        }

        var best = (Count: 0, First: first);
        foreach (var found in classes.Values)
        {
            if (found.Count > best.Count || (found.Count == best.Count && found.First < best.First))
            {
                best = found;
            }
        }

        return best.First;
    }

    private readonly record struct CandidateClass(ImageNumericClass NumericClass, ImageDimension Dimension, uint MipCount,
        uint ConversionFormat, uint ShaderSwizzle, bool Cube);

    // Each sampled candidate has its own binding and coordinate width, so a 2D image and a 2D array are one class there.
    private static CandidateClass ClassOf(ImageSpecialization image, bool separateSampledDimensions) => new(
        image.NumericClass,
        separateSampledDimensions && !image.Cube && image.Dimension == ImageDimension.Dim2DArray ? ImageDimension.Dim2D : image.Dimension,
        image.MipCount, image.ConversionFormat, image.ShaderSwizzle, image.Cube);

    private static bool CompatibleCandidates(ImageSpecialization image, ImageSpecialization exemplar, bool separateSampledDimensions) =>
        ClassOf(image, separateSampledDimensions) == ClassOf(exemplar, separateSampledDimensions);

    private static bool UsableImageCandidate(ReadOnlySpan<uint> candidate, bool r128) =>
        !NullImageDescriptor(candidate) && ValidImageDescriptor(candidate, r128) && ReservedImageBitsClear(candidate) &&
        GuestImageFormat.SampledNumericClass(GuestImageFormat.FormatOf(candidate)) != ImageNumericClass.Unsupported;

    // A table candidate an access selects at run time. A DIM_CUBE access addresses a face,
    // which only a cube has: a table also holding 2D placeholders for unused slots (Demon's
    // Souls' reflection-probe heap) leaves those unreadable through it, so they bind null.
    private static bool UsableTableCandidate(ReadOnlySpan<uint> candidate, ImageResource image) =>
        UsableImageCandidate(candidate, image.R128) &&
        (!image.CubeAccess || GuestImageFormat.ImageTypeOf(candidate) == GuestImageFormat.ImageTypeCube);

    // The heap V#s the bindless heap records of a draw are read from, for the host's descriptor set 1. They are read for
    // every draw, also one whose other descriptors a cache entry still holds: a table the guest allocates per frame names
    // its heaps at another address each time.
    internal static bool TryEvaluateHeaps(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, out BindlessHeapDescriptor[] heaps)
    {
        heaps = [];
        if (plan.HeapRecordSources.Count == 0)
        {
            return true;
        }

        var heapSources = new uint[plan.HeapRecordSources.Count];
        for (var index = 0; index < heapSources.Length; index++)
            heapSources[index] = plan.HeapRecordSources[index].Source;
        if (!RuntimeValueEvaluator.EvaluateSources(plan, heapSources, inputs, [], evaluateTable: false, out var words, out _) ||
            words.Count != heapSources.Length)
        {
            return Fail();
        }

        heaps = new BindlessHeapDescriptor[words.Count];
        for (var index = 0; index < words.Count; index++)
        {
            if (words[index].DwordCount != 4)
            {
                return Fail();
            }

            heaps[index] = HeapOf(plan, index, words[index].Dwords);
        }

        return true;
    }

    private static BindlessHeapDescriptor HeapOf(ShaderResourcePlan plan, int index, ReadOnlySpan<uint> words)
    {
        var view = plan.HeapRecordSources[index];
        return BindlessHeapDescriptor.FromWords(view.Sampler, words, view.Immediate, view.R128) with
        {
            Demand = HeapViewDemand(plan.Hash, index),
            PointeeOffset = view.PointeeOffset,
        };
    }

    // TryEvaluateHeaps from the words the materialization program evaluated. The draws of a frame mostly read the same heaps,
    // so they share the array the plan's last one made (or the snapshot's a rebuild replaces); a published array is never
    // written.
    private static BindlessHeapDescriptor[] HeapsOf(ShaderResourcePlan plan, MaterializationProgram.Output output, ResourceSnapshot? previous)
    {
        if (plan.HeapRecordSources.Count == 0)
        {
            return [];
        }

        if (previous is not null && SameHeaps(plan, previous.Heaps, output))
        {
            return previous.Heaps;
        }

        if (Volatile.Read(ref plan.LastHeaps) is { } last && SameHeaps(plan, last, output))
        {
            return last;
        }

        var heaps = new BindlessHeapDescriptor[plan.HeapRecordSources.Count];
        for (var index = 0; index < heaps.Length; index++)
        {
            heaps[index] = HeapOf(plan, index, output.HeapWords(index));
        }

        Volatile.Write(ref plan.LastHeaps, heaps);
        return heaps;
    }

    private static bool SameHeaps(ShaderResourcePlan plan, BindlessHeapDescriptor[] heaps, MaterializationProgram.Output output)
    {
        if (heaps.Length != plan.HeapRecordSources.Count || heaps.Length != output.HeapCount)
        {
            return false;
        }

        for (var index = 0; index < heaps.Length; index++)
        {
            if (heaps[index] != HeapOf(plan, index, output.HeapWords(index)))
            {
                return false;
            }
        }

        return true;
    }

    // The key of a program's heap view (BindlessHeapDescriptor.Demand): its program hash and view number, never 0.
    internal static ulong HeapViewDemand(ulong programHash, int view)
    {
        var demand = programHash ^ ((ulong)(view + 1) * 0x9E3779B97F4A7C15UL);
        return demand == 0 ? 1 : demand;
    }

    // The numeric class of a bindless heap record the host can give a view without a conversion in the shader: a valid
    // sampled T# of a float, unsigned or signed format. Any other record is Unsupported; a freed record (0xFEFEFEFE
    // words) fails the reserved-bit check. The words of an R128 T# are its first four, the rest zero.
    public static ImageNumericClass HeapImageNumericClass(ReadOnlySpan<uint> words, bool r128 = false)
    {
        if (words.Length < 8 || !UsableImageCandidate(words, r128))
        {
            return ImageNumericClass.Unsupported;
        }

        var format = GuestImageFormat.FormatOf(words);
        var numericClass = GuestImageFormat.SampledNumericClass(format);
        return numericClass is ImageNumericClass.Float or ImageNumericClass.Uint or ImageNumericClass.Sint &&
            ImageConversionFormat(format) == GuestImageFormat.Invalid
            ? numericClass
            : ImageNumericClass.Unsupported;
    }

    private static ulong ScalarBufferSize(ReadOnlySpan<uint> descriptor)
    {
        var stride = (descriptor[1] >> 16) & 0x3FFF;
        return stride == 0 ? descriptor[2] : (ulong)stride * descriptor[2];
    }

    private static bool ReadScalarBuffer(ReadOnlySpan<uint> descriptor, ulong offset, ResourceRuntimeInputs inputs, Span<uint> words)
    {
        offset &= ~3ul;
        var size = ScalarBufferSize(descriptor);
        var address = ((descriptor[0] | ((ulong)descriptor[1] << 32)) & AddressMask & ~3ul) + offset;
        var bytes = (uint)words.Length * sizeof(uint);
        if (words.Length > 1 && offset + bytes <= size && address + bytes - 1 <= AddressMask &&
            BitConverter.IsLittleEndian && !SpeculativeReadActive && !inputs.ReadsClean && inputs.ReadCleanMemory is not null &&
            inputs.ReadResidentMemory is { } resident && resident(address, MemoryMarshal.AsBytes(words), clean: true))
        {
            return true;
        }

        // A partial descriptor reads zero past its end. A refused range can still be read one word at a time.
        for (var i = 0; i < words.Length; i++, offset += sizeof(uint), address += sizeof(uint))
        {
            if (offset + sizeof(uint) > size)
            {
                words[i..].Clear();
                break;
            }
            if (address > AddressMask) return Fail();
            if (inputs.ReadCleanMemory is not null && inputs.ReadCleanMemory(address, out words[i])) continue;
            if (inputs.ReadMemory is null || !inputs.ReadMemory(address, out words[i])) return Fail();
        }

        return true;
    }

    // Enumerates every material key that can pass the table's bounds and reads the
    // heap descriptor each selects; stale or invalid descriptors become null.
    private static bool MaterializeIndirectImage(
        ShaderResourcePlan plan,
        IndirectImageSelector indirect,
        DescriptorWords material,
        DescriptorWords heap,
        ImageResource image,
        ResourceRuntimeInputs inputs,
        bool captureSelectorDiagnostic,
        out IndirectImageTable result,
        out ResourceMaterializationFailure failure)
    {
        failure = ResourceMaterializationFailure.Other;
        result = new IndirectImageTable();
        if (material.DwordCount != 4 || heap.DwordCount != 4)
        {
            return Fail();
        }

        var materialStride = (material.Dwords[1] >> 16) & 0x3FFF;
        var period = 1ul << 32;
        var step = (ulong)BigInteger.GreatestCommonDivisor(indirect.SelectorStride, period);
        var residue = indirect.SelectorOffset % step;
        var size = ScalarBufferSize(material.Dwords);
        var limit = Math.Min(uint.MaxValue, size + 3);
        var probeCount = residue <= limit ? (limit - residue) / step + 1 : 0;
        uint[]? provenOffsets = null;
        var diagnostic = captureSelectorDiagnostic ? new IndirectSelectorDiagnostic() : null;
        if (indirect.SelectorValues is { } selectorValues)
        {
            var evaluated = selectorValues.TryEvaluate(plan, inputs, out var selectors, diagnostic);
            if (evaluated)
                provenOffsets = selectors.Select(selector => unchecked(selector * indirect.SelectorStride + indirect.SelectorOffset)).Distinct().ToArray();
            if (diagnostic is not null)
            {
                diagnostic.SelectionMode = evaluated ? "bounded" : "full_domain_evaluation_failed";
                diagnostic.SelectorIndices = selectors;
                diagnostic.ProvenOffsets = provenOffsets ?? [];
            }
        }
        var records = (ulong)material.Dwords[2];
        // A selector the shader clamps or masks reaches exactly selector * stride + offset for
        // selector in [0, bound]; that set is proven, so it replaces the exhaustive enumeration
        // of every residue + k * step (the product wraps modulo 2^32 for an unbounded selector).
        IEnumerable<ulong> offsets;
        if (provenOffsets is not null)
        {
            offsets = provenOffsets.Select(offset => (ulong)offset);
        }
        else if (indirect.SelectorBound is { } bound)
        {
            var last = (ulong)bound;
            if (last * indirect.SelectorStride + indirect.SelectorOffset <= uint.MaxValue)
            {
                last = indirect.SelectorOffset > limit ? 0 : Math.Min(last, (limit - indirect.SelectorOffset) / indirect.SelectorStride);
            }

            if (last + 1 > MaxIndirectImageProbes)
            {
                failure = ResourceMaterializationFailure.ImageCapacityExceeded;
                return Fail();
            }

            if (diagnostic is not null)
            {
                diagnostic.SelectionMode = "clamp_bounded";
            }

            offsets = Enumerable.Range(0, (int)last + 1)
                .Select(selector => unchecked((ulong)((uint)selector * indirect.SelectorStride + indirect.SelectorOffset)))
                .Distinct();
        }
        // A loop counter walks the table record by record: the keys are the ones its records hold, not every dword
        // the stride lattice reaches. Anything past the last record reads as zero, which is key 0.
        else if (indirect.SharedSelector && materialStride == indirect.SelectorStride && records <= MaxIndirectImageProbes)
        {
            offsets = Enumerable.Range(0, (int)records).Select(index => (ulong)unchecked(indirect.SelectorOffset + (uint)index * materialStride));
        }
        // SMEM takes a byte offset. A raw V# (or a differently strided view) still
        // reaches the offsets determined by the shader's arithmetic.
        else if (probeCount <= MaxIndirectImageProbes)
        {
            offsets = Enumerable.Range(0, (int)probeCount).Select(index => residue + (ulong)index * step);
        }
        else if (materialStride != indirect.SelectorStride || image.Written)
        {
            failure = ResourceMaterializationFailure.ImageCapacityExceeded;
            return Fail();
        }
        else if (plan.ReplanOversizedImageTables && !plan.NullIncompatibleImageCandidates)
        {
            // The heap can read the descriptor of the record each lane picks, which no binding enumeration can.
            failure = ResourceMaterializationFailure.OversizedImageTable;
            return false;
        }
        else
        {
            // A table this large cannot be enumerated into bindings. The access reads the null image, as a heap record at
            // an index the host cannot evaluate does (BindlessNullDescriptors), so the draw still runs instead of being
            // rejected (fatal with strict shaders): a pixel shader reads its terrain
            // material table through such a selector.
            result.Descriptors.Add(DescriptorWords.Empty(8));
            result.Candidates.Add(0);
            result.Keys.Add(0);
            failure = ResourceMaterializationFailure.None;
            return true;
        }

        var keys = new List<uint> { 0 };
        var seen = new HashSet<uint> { 0 };
        foreach (var offset in offsets)
        {
            uint key = 0;
            if (!ReadScalarBuffer(material.Dwords, offset + indirect.MaterialImmediate, inputs, new Span<uint>(ref key)))
                return Fail();

            if (seen.Add(key))
            {
                keys.Add(key);
                diagnostic?.KeyProbes.Add(new((uint)offset, key));
            }

        }

        var probed = new List<uint[]>(keys.Count);
        foreach (var key in keys)
        {
            var candidate = new uint[8];
            if (!ReadScalarBuffer(heap.Dwords, key << 5, inputs, candidate)) return Fail();

            candidate = NormalizeImage(plan, candidate, "indirect-heap");
            if (!UsableTableCandidate(candidate, image) || (indirect.SharedSelector && !SamplesAs(candidate, image)))
            {
                Array.Clear(candidate);
            }
            probed.Add(candidate);
        }

        if (!FinishIndirectImage(
                plan,
                probed,
                keys,
                out var table,
                out failure,
                keepFirstCandidates: indirect.SharedSelector))
        {
            return Fail();
        }

        table.MaterialDescriptor = material.Dwords;
        table.HeapDescriptor = heap.Dwords;
        table.SelectorStride = indirect.SelectorStride;
        table.SelectorOffset = indirect.SelectorOffset;
        table.SelectorDiagnostic = diagnostic;
        // A clamped or masked selector (SelectorBound) has an analysed range too: a candidate it reaches still fails.
        table.UnboundedSelector = indirect.SelectorValues is null && indirect.SelectorBound is null;
        result = table;
        return true;
    }

    private static bool MaterializeDenseIndirectImage(
        ShaderResourcePlan plan,
        IndirectImageSelector indirect,
        DescriptorWords heap,
        ImageResource image,
        bool r128,
        ResourceRuntimeInputs inputs,
        out IndirectImageTable result,
        out ResourceMaterializationFailure failure)
    {
        failure = ResourceMaterializationFailure.Other;
        result = new IndirectImageTable();
        if (heap.DwordCount != 2 || indirect.KeyBound == 0 || indirect.KeyBound > MaxIndirectImageProbes || inputs.ReadCleanMemory is null)
            return Fail();

        var baseAddress = (((ulong)heap.Dwords[1] << 32) | heap.Dwords[0]) & AddressMask;
        var probed = new List<uint[]>((int)indirect.KeyBound);
        for (uint key = 0; key < indirect.KeyBound; key++)
        {
            var candidate = new uint[8];
            var entry = (ulong)indirect.TableOffset + ((ulong)key << 5);
            for (uint dword = 0; dword < 8; dword++)
            {
                var relative = entry + dword * sizeof(uint);
                if (relative > AddressMask || baseAddress > AddressMask - relative ||
                    !inputs.ReadCleanMemory(baseAddress + relative, out candidate[dword]))
                    return Fail();
            }

            inputs.TraceImageCandidate?.Invoke(image.Source, key, baseAddress, baseAddress + entry, candidate);
            candidate = NormalizeImage(plan, candidate, "dense-heap");
            if (!UsableTableCandidate(candidate, image))
                Array.Clear(candidate);
            probed.Add(candidate);
        }

        // A fixed dense table keeps one binding per key, in key order: the shader indexes it directly, so no
        // descriptor is folded into an equal one and no key mapping is built.
        if (plan.FixedDenseStorageTables && image.ResourceClass == ImageResourceClass.Storage)
        {
            result.FixedDense = indirect;
            result.Descriptors = probed.Select(words => new DescriptorWords(words)).ToList();
            result.Candidates.Add(0);
            return true;
        }

        return FinishIndirectImage(
            plan,
            probed,
            Enumerable.Range(0, (int)indirect.KeyBound)
                .Select(index => unchecked(indirect.DynamicOffsetBase + ((uint)index << 5))),
            out result,
            out failure);
    }

    // A V#-described table a sampled access reads through a device table of texture handles:
    // every entry the V# reaches, each distinct usable descriptor once. Range checking is the
    // scalar load's: a dword past the V#'s size reads zero, so a partly covered entry keeps
    // only the dwords inside it, and a key past the last entry reads the null descriptor.
    private static bool MaterializeBindlessImage(
        IndirectImageSelector indirect,
        DescriptorWords heap,
        bool r128,
        ResourceRuntimeInputs inputs,
        out BindlessImageEntries result,
        out ResourceMaterializationFailure failure)
    {
        failure = ResourceMaterializationFailure.Other;
        result = new BindlessImageEntries();
        if (heap.DwordCount != 4 || inputs.ReadCleanMemory is null)
            return false;

        var words = heap.Dwords;
        var baseAddress = (((ulong)(words[1] & 0xFFFFu) << 32) | words[0]) & AddressMask;
        var stride = (words[1] >> 16) & 0x3FFFu;
        var size = stride == 0 ? words[2] : (ulong)stride * words[2];
        var recordStride = indirect.RecordStride;
        var entries = size > indirect.TableOffset ? (size - indirect.TableOffset + recordStride - 1) / recordStride : 0;
        if (indirect.KeyBound != 0)
            entries = Math.Min(entries, indirect.KeyBound);
        if (TraceBindlessTables)
        {
            Console.Error.WriteLine(
                $"[GPU][BINDLESS-TABLE] V#=[{string.Join(",", words.Select(word => word.ToString("X8")))}] size=0x{size:X} " +
                $"tableOffset=0x{indirect.TableOffset:X} recordStride={recordStride} keyBound={indirect.KeyBound} entries={entries}");
        }

        if (baseAddress > AddressMask - indirect.TableOffset)
            return false;
        var tableAddress = baseAddress + indirect.TableOffset;

        result.Address = tableAddress;
        result.DynamicOffsetBase = indirect.DynamicOffsetBase;
        result.RecordStride = recordStride;
        if (entries > MaxBindlessImageEntries)
        {
            // A V# reaching further than any device table (an unbounded one, say) names no
            // entries the host can enumerate: every key reads the null descriptor.
            result.Nulls[$"lie in a table larger than the {MaxBindlessImageEntries} entries a device handle table holds"] =
                (int)Math.Min(entries, int.MaxValue);
            return true;
        }

        // Every dword the scalar load can return: those whose four bytes lie inside the V#.
        var readableWords = entries == 0 ? 0 : (int)Math.Min((size - indirect.TableOffset) / sizeof(uint), int.MaxValue);
        var table = new uint[entries * 8];
        bool[]? unreadable = null;
        if (recordStride != 32)
        {
            unreadable = ReadRecordDescriptors(tableAddress, entries, recordStride, readableWords, table, inputs);
            readableWords = 0;
        }
        readableWords = Math.Min(readableWords, table.Length);
        if (readableWords != 0)
        {
            var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(table.AsSpan(0, readableWords));
            if (inputs.ReadResidentMemory is null || !inputs.ReadResidentMemory(tableAddress, bytes, true))
            {
                // Not resident as one run: the same dwords, one clean read each. An entry with
                // a dword the guest has not mapped, or the GPU has written, reads as null.
                unreadable = new bool[entries];
                for (var word = 0; word < readableWords; word++)
                {
                    if (!unreadable[word >> 3] &&
                        !TryReadCleanWord(tableAddress, (ulong)word * sizeof(uint), inputs, out table[word]))
                        unreadable[word >> 3] = true;
                }
            }
        }

        var memoKey = (tableAddress, entries, r128, indirect.DynamicOffsetBase, recordStride);
        var memoKept = entries >= BindlessMemoMinEntries || recordStride != 32;
        var memoized = unreadable is null && memoKept;
        if (unreadable is not null && memoKept) BindlessMemoUnread++;
        if (memoized)
        {
            lock (BindlessMemoGate)
            {
                var kept = BindlessMemos.TryGetValue(memoKey, out var memo);
                if (!kept) BindlessMemoAbsent++;
                else if (!memo!.Words.AsSpan().SequenceEqual(table)) BindlessMemoChanged++;
                else BindlessMemoHits++;
                if (kept && memo!.Words.AsSpan().SequenceEqual(table))
                {
                    result.Descriptors = memo.Descriptors;
                    result.Entries = memo.Entries;
                    result.Nulls = new Dictionary<string, int>(memo.Nulls);
                    result.Memo = memo;
                    return true;
                }
            }
        }

        var distinct = new Dictionary<ImageDescriptorKey, int>();
        var unreadableEntries = 0;
        result.Entries = new int[entries];
        for (var entry = 0; entry < result.Entries.Length; entry++)
        {
            var candidate = table.AsSpan(entry * 8, 8);
            if (unreadable?[entry] == true)
            {
                unreadableEntries++;
                result.Entries[entry] = BindlessImageTable.NullEntry;
                continue;
            }

            if (!UsableImageCandidate(candidate, r128))
            {
                result.Entries[entry] = BindlessImageTable.NullEntry;
                continue;
            }

            var key = new ImageDescriptorKey(candidate);
            if (!distinct.TryGetValue(key, out var index))
            {
                index = result.Descriptors.Count;
                distinct.Add(key, index);
                result.Descriptors.Add(candidate.ToArray());
            }

            result.Entries[entry] = index;
        }

        if (unreadableEntries != 0)
            result.Nulls["could not be read from guest memory"] = unreadableEntries;
        if (memoized)
        {
            var memo = new BindlessTableMemo
            {
                Words = table,
                Descriptors = result.Descriptors,
                Entries = result.Entries,
                Nulls = new Dictionary<string, int>(result.Nulls),
            };
            lock (BindlessMemoGate)
            {
                if (BindlessMemos.Remove(memoKey, out var replaced))
                    BindlessMemoWords -= replaced.Words.Length;
                while (BindlessMemos.Count != 0 &&
                    (BindlessMemos.Count >= BindlessMemoCapacity || BindlessMemoWords + table.Length > BindlessMemoWordBudget))
                {
                    var oldest = BindlessMemos.Keys.First();
                    BindlessMemoWords -= BindlessMemos[oldest].Words.Length;
                    BindlessMemos.Remove(oldest);
                }

                BindlessMemos[memoKey] = memo;
                BindlessMemoWords += table.Length;
            }

            result.Memo = memo;
        }

        return true;
    }

    // The descriptors of a V# table of records, one at the same offset in each: the records' bytes in one resident
    // read where they can be, one clean read a dword otherwise. A dword past the V# reads as zero, as the scalar
    // load returns it; the entries with a dword the guest has not mapped, or the GPU has written, come back marked.
    private static bool[]? ReadRecordDescriptors(ulong tableAddress, ulong entries, uint recordStride, int readableWords,
        uint[] table, ResourceRuntimeInputs inputs)
    {
        if (entries == 0)
            return null;

        var spanWords = (int)Math.Min(((entries - 1) * recordStride + 32) / sizeof(uint), int.MaxValue);
        var span = new uint[spanWords];
        var spanReadable = Math.Min(readableWords, spanWords);
        bool[]? unreadable = null;
        var resident = spanReadable != 0 && inputs.ReadResidentMemory is not null &&
            inputs.ReadResidentMemory(tableAddress, System.Runtime.InteropServices.MemoryMarshal.AsBytes(span.AsSpan(0, spanReadable)), true);
        for (var entry = 0; entry < (int)entries; entry++)
        {
            var first = (int)((ulong)entry * recordStride / sizeof(uint));
            for (var word = 0; word < 8; word++)
            {
                var at = first + word;
                if (at >= spanReadable)
                    continue;
                if (resident)
                {
                    table[entry * 8 + word] = span[at];
                }
                else if (!TryReadCleanWord(tableAddress, (ulong)at * sizeof(uint), inputs, out table[entry * 8 + word]))
                {
                    unreadable ??= new bool[entries];
                    unreadable[entry] = true;
                    break;
                }
            }
        }

        return unreadable;
    }

    private readonly record struct ImageDescriptorKey(ulong W01, ulong W23, ulong W45, ulong W67)
    {
        public ImageDescriptorKey(ReadOnlySpan<uint> words)
            : this(words[0] | ((ulong)words[1] << 32), words[2] | ((ulong)words[3] << 32),
                words[4] | ((ulong)words[5] << 32), words[6] | ((ulong)words[7] << 32))
        {
        }
    }

    private static bool MaterializeWaveIndexedImage(
        ShaderResourcePlan plan,
        IndirectImageSelector indirect,
        WaveIndexedImageSelector wave,
        DescriptorWords heap,
        ImageResource image,
        bool r128,
        ResourceRuntimeInputs inputs,
        out IndirectImageTable result,
        out ResourceMaterializationFailure failure)
    {
        failure = ResourceMaterializationFailure.Other;
        result = new IndirectImageTable();
        if (heap.DwordCount != 2 || inputs.ReadCleanMemory is null || wave.IndexStride == 0)
            return Fail();

        var baseAddress = (((ulong)heap.Dwords[1] << 32) | heap.Dwords[0]) & AddressMask;
        if (!TryReadCleanWord(baseAddress, wave.MaskOffset, inputs, out var activeMask))
            return Fail();

        var keys = new SortedSet<uint>();
        for (uint bit = 0; bit < 32; bit++)
        {
            if ((activeMask & (1u << (int)bit)) == 0)
                continue;
            var indexOffset = (ulong)wave.IndexTableOffset + (ulong)bit * wave.IndexStride;
            if (!TryReadCleanWord(baseAddress, indexOffset, inputs, out var key))
                return Fail();
            // VCmpxLeI32 0, key suppresses signed-negative indices before ReadFirstLane.
            if ((key & 0x8000_0000u) == 0)
                keys.Add(key);
        }

        var probed = new List<uint[]>(Math.Max(1, keys.Count));
        var offsets = new List<uint>(Math.Max(1, keys.Count));
        foreach (var key in keys)
        {
            var candidate = new uint[8];
            var descriptorOffset = (ulong)indirect.TableOffset + ((ulong)key << 5);
            for (uint dword = 0; dword < candidate.Length; dword++)
            {
                if (!TryReadCleanWord(baseAddress, descriptorOffset + dword * sizeof(uint), inputs, out candidate[dword]))
                    return Fail();
            }

            candidate = NormalizeImage(plan, candidate, "wave-heap");
            if (!UsableTableCandidate(candidate, image))
                Array.Clear(candidate);
            probed.Add(candidate);
            offsets.Add(unchecked(indirect.DynamicOffsetBase + (key << 5)));
        }

        if (probed.Count == 0)
        {
            probed.Add(new uint[8]);
            offsets.Add(0);
        }

        return FinishIndirectImage(plan, probed, offsets, out result, out failure);
    }

    private static bool TryReadCleanWord(ulong baseAddress, ulong offset, ResourceRuntimeInputs inputs, out uint word)
    {
        word = 0;
        return offset <= AddressMask && baseAddress <= AddressMask - offset &&
            inputs.ReadCleanMemory is not null && inputs.ReadCleanMemory(baseAddress + offset, out word);
    }

    private static bool FinishIndirectImage(
        ShaderResourcePlan plan,
        IReadOnlyList<uint[]> probed,
        IEnumerable<uint> keys,
        out IndirectImageTable result,
        out ResourceMaterializationFailure failure,
        bool keepFirstCandidates = false)
    {
        failure = ResourceMaterializationFailure.Other;
        result = new IndirectImageTable();
        using var keyEnumerator = keys.GetEnumerator();
        foreach (var candidate in probed)
        {
            keyEnumerator.MoveNext();
            var words = new DescriptorWords(candidate);
            var found = result.Descriptors.FindIndex(existing => existing.SameAs(words));
            if (found < 0)
            {
                // A table selected by a loop counter may name up to its largest layout (see FitSharedImageTables).
                var candidateLimit = ShaderResourceInfo.IndirectImageCandidateLimit(plan.BindlessHeap);
                if (result.Descriptors.Count >= (keepFirstCandidates ? MaxSharedCandidates + 1 : candidateLimit))
                {
                    if (keepFirstCandidates)
                    {
                        // The key is left out of the mapping and reads the first candidate, like any key the table lacks.
                        continue;
                    }

                    var distinct = probed.Select(words => string.Join(',', words)).Distinct().Count();
                    SpecializationFailed($"indirect image table of {probed.Count} entries holds about {distinct} distinct descriptors, " +
                        $"more than the {candidateLimit} candidates an access selects among");
                    failure = ResourceMaterializationFailure.ImageCapacityExceeded;
                    return Fail();
                }
                found = result.Descriptors.Count;
                result.Descriptors.Add(words);
            }
            result.Keys.Add(keyEnumerator.Current);
            result.Candidates.Add((uint)found);
        }
        return true;
    }

    // A table selected by a loop counter keeps every volume its records name: a volume left out reads the first candidate,
    // and its light goes missing wherever it covers the view. The plan's loop-selected tables share one layout, the most
    // candidates and keys any of them has needed so far, rounded up to powers of two and never shrinking: a view that
    // names another set of volumes does not compile another pipeline. A table that names more than the largest layout
    // keeps the volumes of its first records, and one that names fewer pads with null images; a key whose candidate was
    // dropped is left out of the mapping and reads the table's first candidate, like any key the table lacks.
    private static void FitSharedImageTables(ShaderResourcePlan plan, MaterializedSnapshot snapshot)
    {
        var shared = new List<int>();
        for (var index = 0; index < plan.Info.Images.Count; index++)
        {
            if (plan.DescriptorSources[(int)plan.Info.Images[index].Source].IndirectImage is { SharedSelector: true })
            {
                shared.Add(index);
            }
        }

        if (shared.Count == 0)
        {
            return;
        }

        var neededCandidates = 0;
        var neededKeys = 0;
        foreach (var table in snapshot.IndirectImages.Where(table => table.Shared))
        {
            neededCandidates = Math.Max(neededCandidates, table.Descriptors.Count - 1);
            neededKeys = Math.Max(neededKeys, table.Keys.Count);
        }

        var candidateCapacity = Grow(ref plan.SharedImageCandidates, SizeClass(neededCandidates, MinSharedCandidates, MaxSharedCandidates));
        var keyCapacity = Grow(ref plan.SharedImageKeys, SizeClass(neededKeys, MinSharedKeyCapacity, MaxSharedKeyCapacity));
        foreach (var resource in shared)
        {
            var table = snapshot.IndirectImages.Find(entry => entry.Resource == resource);
            if (table is null)
            {
                continue;
            }

            var extra = candidateCapacity;
            // Whatever reads the first candidate is the same as a key the mapping lacks, so only the others are kept.
            table.KeyCapacity = keyCapacity;
            var keys = new List<uint> { 0 };
            var candidates = new List<uint> { 0 };
            for (var index = 0; index < table.Keys.Count && keys.Count < keyCapacity; index++)
            {
                var candidate = table.Candidates[index];
                if (candidate != 0 && candidate <= extra)
                {
                    keys.Add(table.Keys[index]);
                    candidates.Add(candidate);
                }
            }

            table.Keys = keys;
            table.Candidates = candidates;
            if (table.Descriptors.Count > extra + 1)
            {
                table.Descriptors.RemoveRange(extra + 1, table.Descriptors.Count - extra - 1);
            }

            while (table.Descriptors.Count < extra + 1)
            {
                table.Descriptors.Add(DescriptorWords.Empty(8));
            }
        }
    }

    // The power of two that holds count, between minimum and maximum.
    private static int SizeClass(int count, int minimum, int maximum) =>
        Math.Clamp((int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(count, 1)), minimum, maximum);

    // Raises a plan's layout to size and returns the layout in force, which never shrinks.
    private static int Grow(ref int capacity, int size)
    {
        var current = Volatile.Read(ref capacity);
        while (current < size)
        {
            var seen = Interlocked.CompareExchange(ref capacity, size, current);
            if (seen == current)
            {
                return size;
            }

            current = seen;
        }

        return current;
    }

    // The words a table's key mapping reserves: a loop-selected table reserves its size class, so neither its search
    // depth nor the offsets of the tables after it move with each key.
    private static int MappingCapacity(IndirectImageTable table) =>
        Math.Max(table.Shared ? Math.Max(table.KeyCapacity, table.Keys.Count) : table.Keys.Count, MinimumMappingCapacity);

    // A table's key mapping takes at least this many entries. Its capacity sets the search's unrolled steps
    // (IndirectSearchIterations) and the flattened-table offsets of the tables after it (IndirectMappingOffset), both
    // part of the program's specialization, while the search itself stops at the entry count the mapping's first word
    // holds: a table that named 40 keys in one dispatch and 70 in the next keyed two programs (one title: a
    // 20-30 s compile each). Unused entries are never read past that count. SHARPEMU_INDIRECT_MAPPING_MIN=<n> sets it
    // (rounded up to a power of two; 1 keeps the key count, as before).
    internal static readonly int MinimumMappingCapacity = (int)BitOperations.RoundUpToPowerOf2((uint)Math.Clamp(
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_INDIRECT_MAPPING_MIN"), out var minimum) ? minimum : 128, 1, 4096));

    // The candidates after the first (the root's slot, which a key the table lacks reads) in the order of the properties
    // their specialization takes from their descriptors (null or not, image type, format, mipmapping, select), not of the keys that
    // named them first: the same textures named in another order specialize the program the same way (one title
    // 's shadow tables, whose depth and colour candidates traded places from one dispatch to the next, each order a new
    // 20-30 s pipeline). The mapping's candidate indices follow, so every key still reads its own texture. Candidates
    // with equal properties keep their order. A loop-selected table is sorted too, after FitSharedImageTables kept its
    // first records' candidates (its size and keys stay as fitted): the lights a loop names change from one dispatch to
    // the next, and their shadow maps traded places as well. SHARPEMU_INDIRECT_CANDIDATE_ORDER=0 keeps the order the
    // keys named them in.
    private static readonly bool CanonicalCandidateOrder =
        Environment.GetEnvironmentVariable("SHARPEMU_INDIRECT_CANDIDATE_ORDER") != "0";

    // An indirect image table binds as many candidates as the most any dispatch of its program has named, rounded up to a
    // power of two (at least MinIndirectTableCandidates, at most the candidate limit) and never shrinking, the rest null
    // T#s: how many textures a table names varies from one dispatch to the next (one title's shadow tables, the
    // lights in view), and every count was a program of its own, with the images of the tables after it moved along (a
    // 20-30 s compile each). Null candidates go last (CanonicalizeCandidateOrder) and take the table's class, so a table
    // naming fewer textures differs only in null slots, which ShaderProgramCache.ServesNullSlots lets the fuller program
    // serve. A loop-selected table keeps its shared layout (FitSharedImageTables). The host turns it on per plan
    // (ShaderResourcePlan.PadsIndirectTables); SHARPEMU_INDIRECT_TABLE_PAD=0 makes the default off, binding only the
    // candidates named.
    public static bool PadIndirectTablesDefault { get; } = Environment.GetEnvironmentVariable("SHARPEMU_INDIRECT_TABLE_PAD") != "0";

    internal const int MinIndirectTableCandidates = 4;

    // Gen5MslTranslator's IndexedCandidateMinimum: from this many candidates a table is one indexed access.
    internal const int IndexedTableCandidates = 8;

    internal const int LargeTableCandidates = 64;

    // A table that names one texture stays a table when its plan pads tables and an earlier dispatch made it one (its size
    // is set): it then lays out as before, its other candidates null, instead of collapsing to a plain image, which keyed
    // a program of its own. The key mapping needs two keys to search.
    private static bool KeepsTable(ShaderResourcePlan plan, IndirectImageTable table, int imageIndex)
    {
        if (table.Descriptors.Count > 1)
        {
            return true;
        }

        return plan.PadsIndirectTables && table.Keys.Count >= 2 && Volatile.Read(ref plan.IndirectTableCandidates) is { } capacities &&
            (uint)imageIndex < (uint)capacities.Length && Volatile.Read(ref capacities[imageIndex]) > 0;
    }

    internal static void PadIndirectTable(ShaderResourcePlan plan, IndirectImageTable table)
    {
        var capacities = Volatile.Read(ref plan.IndirectTableCandidates);
        if (capacities is null)
        {
            Interlocked.CompareExchange(ref plan.IndirectTableCandidates, new int[plan.Info.Images.Count], null);
            capacities = Volatile.Read(ref plan.IndirectTableCandidates)!;
        }

        if (table.Resource >= capacities.Length || table.Descriptors.Count == 0)
        {
            return;
        }

        var limit = ShaderResourceInfo.IndirectImageCandidateLimit(plan.BindlessHeap);
        // A table of IndexedTableCandidates or more is read through one indexed access (the MSL translator's
        // TryGroupImageCandidates), whose code does not grow with the table, so it starts at LargeTableCandidates instead of
        // growing through every power of two, each size a program of its own (a 20-40 s compile for one title's
        // lighting programs, five sizes on the way to 64). A smaller table keeps its short case chain.
        var minimum = table.Descriptors.Count >= IndexedTableCandidates ? Math.Min(LargeTableCandidates, limit) : MinIndirectTableCandidates;
        var capacity = Grow(ref capacities[table.Resource], SizeClass(table.Descriptors.Count, minimum, limit));
        var width = table.Descriptors[0].Dwords.Length;
        while (table.Descriptors.Count < capacity)
        {
            table.Descriptors.Add(DescriptorWords.Empty((uint)width));
        }
    }

    // A depth-compare table emulates the compare for every candidate when any candidate needs it (a mipmapped or colour
    // texture, MipmappedCompare and HasDepthEquivalent), as candidates of one table share the root's sampler: which of its
    // textures needed it varied from dispatch to dispatch and moved between slots, each pattern a program of its own. The
    // shader then compares texels itself for the table's depth textures too, on their colour views. Off by default
    // (SHARPEMU_INDIRECT_UNIFORM_COMPARE=1 turns it on): one aerial shot showed dark tiled bands
    // with it on, and whether a depth-rendered texture's colour view holds its depth there is not verified.
    private static readonly bool UniformTableCompare =
        Environment.GetEnvironmentVariable("SHARPEMU_INDIRECT_UNIFORM_COMPARE") == "1";

    internal static void UniformTableCompareEmulation(ShaderResourceInfo info, List<ImageSpecialization> images)
    {
        for (var root = 0; root < images.Count && root < info.Images.Count; root++)
        {
            if (images[root].IndirectRoot != root || images[root].BindlessSlot != DescriptorConstants.NoIndex ||
                !info.Images[root].DepthCompare)
            {
                continue;
            }

            var emulated = -1;
            for (var index = 0; index < images.Count; index++)
            {
                if (images[index].IndirectRoot == root)
                {
                    emulated = Math.Max(emulated, images[index].EmulatedCompareFunction);
                }
            }

            if (emulated < 0)
            {
                continue;
            }

            for (var index = 0; index < images.Count; index++)
            {
                if (images[index].IndirectRoot == root && images[index].EmulatedCompareFunction != emulated)
                {
                    images[index] = images[index] with { EmulatedCompareFunction = emulated };
                }
            }
        }
    }

    internal static void CanonicalizeCandidateOrder(IndirectImageTable table)
    {
        var count = table.Descriptors.Count;
        if (count < 3)
        {
            return;
        }

        // A null T# (a zero base address) specializes as no texture whatever type and format it carries, so null candidates go
        // last: a table that names fewer textures differs from one that named more only in null slots, which the program
        // cache serves with the program compiled for the fuller table (ShaderProgramCache.ServesNullSlots).
        // Among real candidates, those a compare access would test in the shader (no depth equivalent, mipmapped, or not a
        // 2D or 2D-array T#: the materializer's EmulatedCompareFunction rule) go after those it compares natively, so a
        // table whose count of such textures varies differs from the fullest one only in trailing slots that are null.
        static (bool Null, bool CompareInShader, uint Type, uint Format, bool Mipmapped, uint Select) KeyOf(DescriptorWords words)
        {
            if (words.Dwords.Length < 4)
            {
                return (true, false, 0, 0, false, 0);
            }

            var type = GuestImageFormat.ImageTypeOf(words.Dwords);
            var format = GuestImageFormat.FormatOf(words.Dwords);
            var mipmapped = GuestImageFormat.IsMipmapped(words.Dwords);
            var compareInShader = !GuestImageFormat.HasDepthEquivalent(format) || mipmapped || type is not (GuestImageFormat.ImageType2D or GuestImageFormat.ImageType2DArray);
            return (NullImageDescriptor(words.Dwords), compareInShader, type, format, mipmapped, words.Dwords[3] & 0xFFF);
        }

        var keys = new (bool Null, bool CompareInShader, uint Type, uint Format, bool Mipmapped, uint Select)[count];
        for (var index = 0; index < count; index++)
        {
            keys[index] = KeyOf(table.Descriptors[index]);
        }

        var order = new int[count - 1];
        for (var index = 0; index < order.Length; index++)
        {
            order[index] = index + 1;
        }

        Array.Sort(order, (left, right) =>
        {
            var compared = keys[left].CompareTo(keys[right]);
            return compared != 0 ? compared : left.CompareTo(right);
        });
        var sorted = true;
        for (var index = 0; index < order.Length && sorted; index++)
        {
            sorted = order[index] == index + 1;
        }

        if (sorted)
        {
            return;
        }

        var positionOf = new uint[count];
        var descriptors = new List<DescriptorWords>(count) { table.Descriptors[0] };
        for (var position = 0; position < order.Length; position++)
        {
            positionOf[order[position]] = (uint)(position + 1);
            descriptors.Add(table.Descriptors[order[position]]);
        }

        table.Descriptors = descriptors;
        for (var index = 0; index < table.Candidates.Count; index++)
        {
            table.Candidates[index] = positionOf[table.Candidates[index]];
        }
    }

    // ---- specialization ----

    // A sampled image an array instruction reads (its dimension, a cube one's too, is Dim2DArray) is compiled as an array
    // whatever its T# holds: a 2D texture or a null descriptor is bound as a one-layer array view, whose layer the
    // sampler clamps to its only one, as the hardware clamps the slice to the T#'s layers. The address operands are
    // those of an array read either way, so the LOD or mip after the slice is read where the instruction puts it, and a
    // pixel shader that reads both kinds of texture through one instruction compiles once.
    private static bool SampledArrayRead(ImageResource image) =>
        image.ResourceClass != ImageResourceClass.Storage && image.Dimension == ImageDimension.Dim2DArray;

    // A null texture reads zero through every component of its placeholder. Keep a volume sample's
    // coordinate count and binding type when the descriptor is absent, including on an untaken branch.
    // Queries can observe the shape, and a real 2D descriptor still needs its own view.
    private static ImageDimension NullImageDimension(ShaderResourcePlan plan, uint index, ImageResource image)
    {
        if (SampledArrayRead(image)) return ImageDimension.Dim2DArray;
        if (image.Dimension != ImageDimension.Dim3D || image.ResourceClass != ImageResourceClass.Sampled ||
            image.DepthCompare || image.Cube || plan.DescriptorSources[(int)image.Source].IndirectImage is not null)
            return ImageDimension.Dim2D;

        var sampled = false;
        for (var i = 0; i < plan.Memory.Count; i++)
        {
            var access = plan.Memory[i];
            if (access.Kind != MemoryResourceKind.Image || access.Resource != index) continue;
            if (access.ImageDimension != ImageDimension.Dim3D || !access.Opcode.StartsWith("ImageSample", StringComparison.Ordinal))
                return ImageDimension.Dim2D;
            sampled = true;
        }
        return sampled ? ImageDimension.Dim3D : ImageDimension.Dim2D;
    }

    private static ImageDimension DescriptorDimension(ReadOnlySpan<uint> descriptor, ImageResource image)
    {
        var dimension = DescriptorDimension(descriptor, image.Dimension);
        return dimension == ImageDimension.Dim2D && GuestImageFormat.ImageTypeOf(descriptor) == GuestImageFormat.ImageType2D &&
            SampledArrayRead(image)
            ? ImageDimension.Dim2DArray
            : dimension;
    }

    // The dimension a T# gives an access of the requested dimension, without the one-layer array view of
    // SampledArrayRead (a bindless table's classes, ClassifyBindlessImagesCore, keep their own dimension).
    private static ImageDimension DescriptorDimension(ReadOnlySpan<uint> descriptor, ImageDimension requested)
    {
        var isArray = requested is ImageDimension.Dim1DArray or ImageDimension.Dim2DArray or ImageDimension.Dim2DMsaaArray;
        return GuestImageFormat.ImageTypeOf(descriptor) switch
        {
            GuestImageFormat.ImageType1D => ImageDimension.Dim1D,
            GuestImageFormat.ImageType1DArray => isArray ? ImageDimension.Dim1DArray : ImageDimension.Dim1D,
            GuestImageFormat.ImageType3D => ImageDimension.Dim3D,
            GuestImageFormat.ImageTypeCube => ImageDimension.Dim2DArray,
            GuestImageFormat.ImageType2DArray => isArray ? ImageDimension.Dim2DArray : ImageDimension.Dim2D,
            GuestImageFormat.ImageType2DMsaaArray => isArray ? ImageDimension.Dim2DMsaaArray : ImageDimension.Dim2DMsaa,
            GuestImageFormat.ImageType2D => ImageDimension.Dim2D,
            GuestImageFormat.ImageType2DMsaa => ImageDimension.Dim2DMsaa,
            _ => ImageDimension.Unknown,
        };
    }

    private static uint ImageConversionFormat(uint format) =>
        GuestImageFormat.Remap(format) != format ? format : GuestImageFormat.Invalid;

    // True when DST_SEL reads each of the format's components from itself (X from X, ...).
    private static bool PackedComponentsUnswizzled(uint format, uint dstSelect)
    {
        if (!Gfx10UnifiedFormat.TryDecode(GuestImageFormat.Remap(format), out var dataFormat, out _))
        {
            return true;
        }

        var count = (int)Gfx10UnifiedFormat.ComponentCount(dataFormat);
        for (var component = 0; component < count; component++)
        {
            if (((dstSelect >> (3 * component)) & 7) != 4 + (uint)component)
            {
                return false;
            }
        }

        return true;
    }

    private static bool RequiresPointSampler(ImageNumericClass numericClass, uint conversionFormat) =>
        numericClass == ImageNumericClass.Sint || conversionFormat != GuestImageFormat.Invalid;

    // Each plan sampler's specialization, or an empty list when all are the default. The
    // LOD_BIAS itself is shader data (RuntimeSamplerBias). LOD_BIAS_SEC (bits 19:14) is scaled by the
    // T#'s PERF_MOD in a way the ISA does not specify; it is left out, a documented deviation
    // reported once, rather than stopping a title over a bias the ISA cannot pin down.
    private static bool SpecializeSamplers(ShaderResourceInfo info, MaterializedSnapshot snapshot, out List<SamplerSpecialization> samplers)
    {
        samplers = [];
        Span<SamplerSpecialization> specialized = info.Samplers.Count <= 64
            ? stackalloc SamplerSpecialization[info.Samplers.Count]
            : new SamplerSpecialization[info.Samplers.Count];
        var any = false;
        for (var index = 0; index < info.Samplers.Count && index < snapshot.Samplers.Length; index++)
        {
            var words = snapshot.Samplers[index];
            if (words.Length < 4)
            {
                continue;
            }

            var secondary = (words[2] >> 14) & 0x3F;
            if (secondary != 0)
            {
                ShaderCompilerWarnings.WarnOnce(
                    "lod-bias-sec",
                    $"A sampler sets LOD_BIAS_SEC 0x{secondary:X2}, whose PERF_MOD scaling is not modelled; it is ignored.");
            }

            const uint MirrorOnceBorder = 7;
            var axes = (words[0] & 0x7) == MirrorOnceBorder ? 1u : 0u;
            axes |= ((words[0] >> 3) & 0x7) == MirrorOnceBorder ? 2u : 0u;
            axes |= ((words[0] >> 6) & 0x7) == MirrorOnceBorder ? 4u : 0u;
            // A min/max filter mode reduces only a footprint of several texels: a point filter reads one.
            var reduction = (words[0] >> 29) & 0x3;
            var linear = ((words[2] >> 20) & 0x1) != 0 || ((words[2] >> 22) & 0x1) != 0;
            reduction = reduction is 1 or 2 && linear ? reduction : 0;
            specialized[index] = new SamplerSpecialization(
                RuntimeSamplerBias.FixedPoint(words), axes, axes != 0 ? words[3] >> 30 : 0, (words[0] & (1u << 20)) != 0,
                reduction, reduction != 0 && ((words[2] >> 26) & 0x3) == 2);
            any |= specialized[index] != default;
        }

        if (any)
        {
            samplers.AddRange(specialized);
        }

        return true;
    }

    internal static uint StorageMipCount(ImageResource image, ReadOnlySpan<uint> descriptor)
    {
        if (image.MipMode != ImageMipMode.DynamicStorage || NullImageDescriptor(descriptor))
        {
            return 1;
        }

        var baseLevel = (descriptor[3] >> 12) & 0xF;
        var last = (descriptor[3] >> 16) & 0xF;
        return baseLevel <= last ? last - baseLevel + 1 : 0;
    }

    private static bool Fail(string message)
    {
        SpecializationFailed(message);
        return Fail();
    }

    private static bool BuildSpecialization(
        ShaderResourcePlan plan,
        MaterializedSnapshot snapshot,
        out MaterializedSnapshot specializedSnapshot,
        out ResourceSpecialization specialization,
        out ResourceMaterializationFailure failure,
        Action<IndirectImageFailure>? captureIndirectImageFailure)
    {
        using var specializationProfile = ResourceMaterializationProfile.Measure(ResourceMaterializationProfile.Phase.Specialization);
        failure = ResourceMaterializationFailure.Other;
        specializedSnapshot = snapshot;
        // Read only on success, which assigns it at the end.
        specialization = null!;
        var info = plan.Info;
        var imageCount = info.Images.Count;
        var mappingWordCount = 0;
        foreach (var table in snapshot.IndirectImages)
        {
            // A fixed dense table has no key mapping: the shader computes the entry from the key, so its candidates stay in entry
            // order and at its own size.
            if (table.FixedDense is not null)
            {
                continue;
            }

            if (plan.PadsIndirectTables && !table.Shared)
            {
                PadIndirectTable(plan, table);
            }

            if (CanonicalCandidateOrder)
            {
                CanonicalizeCandidateOrder(table);
            }
        }

        foreach (var table in snapshot.IndirectImages)
        {
            if (table.Resource >= info.Images.Count || table.Descriptors.Count < 2)
            {
                return Fail("indirect image table has an invalid root or candidate count");
            }

            imageCount = checked(imageCount + table.Descriptors.Count - 1);
            if (table.FixedDense is null)
                mappingWordCount = checked(mappingWordCount + 1 + MappingCapacity(table) * 2);
        }

        foreach (var table in snapshot.BufferCandidateTables)
        {
            mappingWordCount = checked(mappingWordCount + 1 + table.Keys.Count * 2);
        }

        var bindlessTables = new List<BindlessClassification>(snapshot.BindlessImages.Count);
        foreach (var bindless in snapshot.BindlessImages)
        {
            if (bindless.Resource >= info.Images.Count)
            {
                return Fail("bindless image table has an invalid root");
            }

            var classified = ClassifyBindlessImages(plan, snapshot, bindless);
            bindlessTables.Add(classified);
            imageCount = checked(imageCount + classified.Variants.Count - 1);
            mappingWordCount = checked(mappingWordCount + BindlessMappingWords);
        }

        // Each draw owns these arrays. Only indirect candidates require a larger table.
        Array.Resize(ref snapshot.Images, imageCount);
        var mappingCursor = snapshot.FlattenedTable.Length;
        Array.Resize(ref snapshot.FlattenedTable, checked(mappingCursor + mappingWordCount));
        var imageCursor = info.Images.Count;
        var scratch = TakeSpecializationScratch();
        var images = scratch.Compact.Images;
        images.Clear();
        images.EnsureCapacity(imageCount);
        foreach (var image in info.Images)
        {
            images.Add(new ImageSpecialization(
                image.NumericClass, image.Dimension, image.MipCount, image.ConversionFormat, image.ShaderSwizzle,
                image.IndirectRoot, image.IndirectMappingOffset, image.IndirectSearchIterations, image.Cube, image.EmulatedCompareFunction));
        }

        foreach (var table in snapshot.IndirectImages)
        {
            var rootImage = images[(int)table.Resource];
            for (var candidate = 1; candidate < table.Descriptors.Count; candidate++)
            {
                images.Add(rootImage with { IndirectRoot = table.Resource });
                snapshot.Images[imageCursor++] = table.Descriptors[candidate].Dwords;
            }

            snapshot.Images[(int)table.Resource] = table.Descriptors[0].Dwords;
            if (table.FixedDense is { } dense)
            {
                images[(int)table.Resource] = rootImage with
                {
                    IndirectRoot = table.Resource,
                    IndirectMappingOffset = dense.DynamicOffsetBase,
                    IndirectSearchIterations = DescriptorConstants.DenseImageTable,
                };
                continue;
            }

            var mappingOffset = (uint)mappingCursor;
            images[(int)table.Resource] = rootImage with
            {
                IndirectRoot = table.Resource,
                IndirectMappingOffset = mappingOffset,
                IndirectSearchIterations = (uint)BitOperations.Log2((uint)MappingCapacity(table)) + 1,
            };
            mappingCursor += 1 + MappingCapacity(table) * 2;
            var order = Enumerable.Range(0, table.Keys.Count).OrderBy(index => table.Keys[index]).ToArray();
            snapshot.FlattenedTable[(int)mappingOffset] = (uint)table.Keys.Count;
            for (var entry = 0; entry < order.Length; entry++)
            {
                var source = order[entry];
                var offset = (int)mappingOffset + 1 + entry * 2;
                snapshot.FlattenedTable[offset] = table.Keys[source];
                snapshot.FlattenedTable[offset + 1] = table.Candidates[source];
            }

        }

        // A bindless table's variants follow the indirect candidates; each binds a null texture
        // of its class, and the flattened table carries the entry count and the key base.
        var bindlessOutputs = new BindlessImageTable[bindlessTables.Count];
        for (var slot = 0; slot < bindlessTables.Count; slot++)
        {
            var classified = bindlessTables[slot];
            var mappingOffset = (uint)mappingCursor;
            mappingCursor += BindlessMappingWords;
            snapshot.FlattenedTable[(int)mappingOffset] = (uint)classified.Entries.Length;
            snapshot.FlattenedTable[(int)mappingOffset + 1] = classified.DynamicOffsetBase;
            snapshot.FlattenedTable[(int)mappingOffset + 2] = classified.RecordStride;
            var variantImages = new uint[classified.Variants.Count];
            for (var variant = 0; variant < classified.Variants.Count; variant++)
            {
                var specialized = classified.Variants[variant] with
                {
                    IndirectRoot = classified.Resource,
                    IndirectMappingOffset = mappingOffset,
                    IndirectSearchIterations = 1,
                    BindlessTable = (uint)slot + 1,
                };
                if (variant == 0)
                {
                    variantImages[0] = classified.Resource;
                    images[(int)classified.Resource] = specialized;
                    snapshot.Images[(int)classified.Resource] = new uint[8];
                    continue;
                }

                variantImages[variant] = (uint)imageCursor;
                images.Add(specialized);
                snapshot.Images[imageCursor++] = new uint[8];
            }

            // The same table again is the same object, so the host keeps its device handles.
            BindlessImageTable? output = null;
            if (classified.Memoized)
            {
                lock (BindlessMemoGate)
                {
                    foreach (var previous in classified.Outputs)
                    {
                        if (previous.Slot == (uint)slot && ReferenceEquals(previous.Descriptors, classified.Descriptors) &&
                            previous.VariantImages.AsSpan().SequenceEqual(variantImages))
                        {
                            output = previous;
                            break;
                        }
                    }
                }
            }

            if (output is null)
            {
                output = new BindlessImageTable
                {
                    Slot = (uint)slot,
                    VariantImages = variantImages,
                    Descriptors = classified.Descriptors,
                    DescriptorVariants = classified.DescriptorVariants,
                    Entries = classified.Entries,
                    Address = classified.Address,
                };
                if (classified.Memoized)
                {
                    lock (BindlessMemoGate)
                    {
                        if (classified.Outputs.Count >= BindlessOutputsKept)
                            classified.Outputs.RemoveAt(0);
                        classified.Outputs.Add(output);
                    }
                }
            }

            bindlessOutputs[slot] = output;
        }

        snapshot.BindlessTables = bindlessOutputs;

        var buffers = scratch.Compact.Buffers;
        buffers.Clear();
        for (var index = 0; index < info.Buffers.Count; index++)
        {
            var descriptor = snapshot.Buffers[index];
            if (descriptor.Length != 4)
            {
                return Fail($"buffer descriptor {index} has invalid width");
            }

            var words = descriptor;
            if ((words[3] >> 30) != 0)
            {
                Array.Clear(words);
            }

            // A buffer whose format the shader reads at run time keeps the invalid format, whatever the dispatch binds.
            var formatted = info.Buffers[index].Formatted && !HasRuntimeFormat(info.Buffers[index], (words[3] >> 12) & 0x7F);
            var specialized = new BufferSpecialization(
                PortableBufferWord.PackedStride(words[1], words[3]),
                formatted ? (words[3] >> 12) & 0x7F : DescriptorConstants.InvalidFormat,
                formatted ? words[3] & 0xFFF : DescriptorConstants.IdentityDestinationSelect);
            buffers.Add(PortableBufferWord.Enabled
                ? PortableBufferWord.Normalize(specialized, info.Buffers[index], plan.RuntimeBufferFlags)
                : specialized);
        }

        if (PredictNullBufferFormats && plan.Stage != ShaderStage.Mesh)
        {
            PredictNullFormattedBuffers(info, snapshot.Buffers, buffers);
        }

        for (var index = 0; index < images.Count; index++)
        {
            var descriptor = snapshot.Images[index];
            var image = images[index];
            if (image.BindlessSlot != DescriptorConstants.NoIndex)
            {
                // Classified with its table.
                continue;
            }

            var baseIndex = index < info.Images.Count ? (uint)index : image.IndirectRoot;
            if (baseIndex >= info.Images.Count)
            {
                return Fail($"image resource {index} has an invalid root");
            }

            var baseImage = info.Images[(int)baseIndex];
            if (baseImage.ResourceClass == ImageResourceClass.None || (baseImage.Atomic && baseImage.ResourceClass != ImageResourceClass.Storage))
            {
                return Fail($"image resource {index} has an invalid class");
            }

            var mipCount = StorageMipCount(baseImage, descriptor);
            if (mipCount == 0)
            {
                return Fail($"storage image descriptor {index} has an invalid mip range");
            }

            image = image with { MipCount = mipCount };
            if (index < info.Images.Count && plan.DescriptorSources[(int)baseImage.Source].CallRecord is { } callRecord)
            {
                // A call record's image is resolved for each record by the host: the instruction names its class.
                images[index] = image with
                {
                    NumericClass = ImageNumericClass.Float,
                    Dimension = baseImage.Dimension,
                    Cube = callRecord.Cube,
                };
                continue;
            }

            if (index < info.Images.Count && plan.DescriptorSources[(int)baseImage.Source].Heap is { } heap)
            {
                // A heap image has no descriptor before the shader picks its record: the instruction names its class.
                images[index] = image with
                {
                    NumericClass = ImageNumericClass.Float,
                    Dimension = baseImage.Dimension,
                    Cube = heap.Cube,
                };
                continue;
            }

            if (NullImageDescriptor(descriptor))
            {
                images[index] = image with
                {
                    NumericClass = baseImage.Atomic64
                        ? ImageNumericClass.Uint64
                        : baseImage.Atomic ? ImageNumericClass.Uint : ImageNumericClass.Float,
                    Dimension = NullImageDimension(plan, baseIndex, baseImage),
                    Cube = false,
                };
                continue;
            }

            var dimension = DescriptorDimension(descriptor, baseImage);
            if (dimension == ImageDimension.Unknown)
            {
                return Fail(
                    $"image descriptor {index} has unsupported type {GuestImageFormat.ImageTypeOf(descriptor)}: " +
                    string.Join(",", descriptor.Select(word => $"{word:x8}")));
            }

            var format = GuestImageFormat.FormatOf(descriptor);
            // Integer image atomics (Add/Smax/And/...) only ever operate on a
            // 32-bit uint UAV. The float image atomics (Fmin/Fmax/Fcmpswap,
            // MIMG op 0x1D-0x1F) are lowered as a compare-and-swap loop on the
            // raw bit pattern (Gen5SpirvTranslator) and legitimately target a
            // 32-bit float-format UAV instead - null only formats that are
            // neither. Either way the storage view is R32_UINT, which needs a
            // 32-bit texel. An atomic on two data dwords works on a 64-bit texel,
            // which the 32_32 formats hold. An integer atomic on a direct R8_UINT
            // image is a byte read-modify-write through its storage view instead;
            // that lowering has no float atomics.
            var byteAtomic = baseImage.Atomic && !baseImage.Atomic64 && !baseImage.FloatAtomic &&
                format == GuestImageFormat.Format8Uint &&
                index < info.Images.Count && image.IndirectRoot == DescriptorConstants.NoIndex &&
                plan.DescriptorSources[(int)baseImage.Source].IndirectImage is null;
            if (baseImage.Atomic64
                ? !GuestImageFormat.IsAtomic64Format(format)
                : baseImage.Atomic && !byteAtomic && format is not (GuestImageFormat.Format32Uint or GuestImageFormat.Format32Sint) &&
                    (GuestImageFormat.SampledNumericClass(format) != ImageNumericClass.Float || !GuestImageFormat.Is32BitTexel(format)))
            {
                ReportNulledAtomicFormat(format, baseImage.Atomic64);
                Array.Clear(descriptor);
                images[index] = image with
                {
                    NumericClass = baseImage.Atomic64 ? ImageNumericClass.Uint64 : ImageNumericClass.Uint,
                    Dimension = SampledArrayRead(baseImage) ? ImageDimension.Dim2DArray : ImageDimension.Dim2D,
                    Cube = false,
                };
                continue;
            }

            var storage = baseImage.ResourceClass == ImageResourceClass.Storage;
            // Mip statistics eligibility is set in ApplyTo, not specialized (see there).
            // A packed 16-bit UNORM storage image (5_6_5, 1_5_5_5, 4_4_4_4) keeps its format as the conversion format and
            // is bound through an R16Uint view, which the shader packs and unpacks (upstream 40d6eee47e: Gen5SpirvTranslator,
            // and Gen5MslTranslator.PackedImages.cs). A byte atomic keeps Format8Uint and becomes a locked RMW.
            var conversionFormat = byteAtomic || (storage && !baseImage.Atomic && GuestImageFormat.IsPacked16Unorm(format))
                ? format
                : ImageConversionFormat(format);
            // A storage image with no conversion format takes its select from shader data (RuntimeImageSwizzle), so the
            // module keeps the identity select for every select bound.
            var runtimeSwizzle = storage && conversionFormat == GuestImageFormat.Invalid && info.UsesRuntimeImageSwizzles &&
                image.IndirectRoot == DescriptorConstants.NoIndex;
            var shaderSwizzle = runtimeSwizzle ? DescriptorConstants.IdentityImageSwizzle
                : storage || conversionFormat != GuestImageFormat.Invalid ? descriptor[3] & 0xFFF : image.ShaderSwizzle;
            // A sampled view applies the T# DST_SEL, which would permute a _PCK access's raw
            // components; storage and converted views are unswizzled.
            if (baseImage.Packed && !storage && conversionFormat == GuestImageFormat.Invalid &&
                !PackedComponentsUnswizzled(format, descriptor[3] & 0xFFF))
            {
                return Fail($"packed image descriptor {index} swizzles its format's components (DST_SEL 0x{descriptor[3] & 0xFFF:X3})");
            }

            var numericClass = GuestImageFormat.SampledNumericClass(format);
            // A signed-integer storage image the program only writes is compiled and viewed as the unsigned format of its
            // width (ImageRequestBuilders); a store to a narrow one clamps to the signed range first (ImageStoreWidth).
            // A compute shader can write a 16_SINT image. A 64-bit atomic views its texel as one unsigned integer whatever
            // the number type (below).
            var rawSintStorage = storage && numericClass == ImageNumericClass.Sint && baseImage.Written && !baseImage.Read && !baseImage.Atomic;
            if (storage)
            {
                if (numericClass == ImageNumericClass.Unsupported)
                {
                    return Fail($"storage image descriptor {index} uses unsupported format {format}");
                }

                // A write-only 32-bit sint image is stored as raw bits through its uint view;
                // every other sint storage image keeps its signed class (and *_SINT view).
                // Atomics use the uint view; float min/max compare-exchange its bits.
                if (rawSintStorage || baseImage.Atomic ||
                    GuestImageFormat.IsPacked16Unorm(conversionFormat))
                {
                    numericClass = ImageNumericClass.Uint;
                }

                if (baseImage.Atomic64)
                {
                    numericClass = ImageNumericClass.Uint64;
                }
            }
            else if (numericClass == ImageNumericClass.Unsupported)
            {
                if (baseImage.Packed)
                {
                    // The nulled view would hand a _PCK access a dummy texture's bits.
                    return Fail($"packed image descriptor {index} uses unsupported format {format}");
                }

                ReportNulledSampledFormat(format);
                Array.Clear(descriptor);
                images[index] = image with
                {
                    NumericClass = ImageNumericClass.Float,
                    Dimension = SampledArrayRead(baseImage) ? ImageDimension.Dim2DArray : ImageDimension.Dim2D,
                    Cube = false,
                };
                continue;
            }
            else if (baseImage.DepthCompare && numericClass != ImageNumericClass.Float)
            {
                return Fail($"sampled image descriptor {index} uses unsupported format {format}");
            }
            if (baseImage.Gather && baseImage.Dimension != ImageDimension.Dim3D && dimension == ImageDimension.Dim3D)
            {
                ReportGatherOn3D(plan, index, baseImage, descriptor);
            }

            images[index] = image with
            {
                Dimension = dimension,
                Cube = GuestImageFormat.ImageTypeOf(descriptor) == GuestImageFormat.ImageTypeCube,
                ConversionFormat = conversionFormat,
                ShaderSwizzle = shaderSwizzle,
                NumericClass = numericClass,
                // The shader compares (with the S# function it reads from shader data) for a colour view of a
                // compare pair, a non-depth format without a colour view or outside 2D/2D-array, and for a
                // depth-equivalent format that is mipmapped or not 2D/2D-array: a depth target is one level, so
                // a mipmapped surface's levels were written as colour, and a host depth twin of it never holds
                // them (Ghost of Tsushima's terrain culler compare-gathers its R32F depth pyramid per level).
                EmulatedCompareFunction = baseImage.NativeCompareView >= 0 ||
                    (!storage && baseImage.DepthCompare &&
                     (GuestImageFormat.HasDepthEquivalent(format)
                         ? MipmappedCompare(plan.Hash, index, descriptor) ||
                           dimension is not (ImageDimension.Dim2D or ImageDimension.Dim2DArray)
                         : baseImage.ColorCompareView < 0 ||
                           dimension is not (ImageDimension.Dim2D or ImageDimension.Dim2DArray)))
                    ? RuntimeDepthCompare.SamplerFunction : -1,
                PackedFormat = baseImage.Packed ? format : DescriptorConstants.InvalidFormat,
                RawFormat = baseImage.RawLoad ? format : 0,
            };
        }

        for (var rootIndex = 0; rootIndex < images.Count; rootIndex++)
        {
            var root = images[rootIndex];
            if (root.IndirectRoot != rootIndex || root.BindlessSlot != DescriptorConstants.NoIndex)
            {
                continue;
            }

            var keyCount = root.IndirectMappingOffset < snapshot.FlattenedTable.Length ? snapshot.FlattenedTable[(int)root.IndirectMappingOffset] : 0;
            var fixedDense = root.IndirectSearchIterations == DescriptorConstants.DenseImageTable;
            if (!fixedDense && (root.IndirectSearchIterations == 0 || keyCount < 2 ||
                (ulong)root.IndirectMappingOffset + 1 + (ulong)keyCount * 2 > (ulong)snapshot.FlattenedTable.Length))
            {
                return Fail("indirect image specialization has an invalid key mapping");
            }

            var exemplar = DescriptorConstants.NoIndex;
            var resourceCount = 0;
            for (var resource = 0; resource < images.Count; resource++)
            {
                if (images[resource].IndirectRoot != rootIndex)
                {
                    continue;
                }

                resourceCount++;
                if (exemplar == DescriptorConstants.NoIndex && !NullImageDescriptor(snapshot.Images[resource]))
                {
                    exemplar = (uint)resource;
                }
            }

            if (resourceCount < 2)
            {
                return Fail("indirect image specialization has fewer than two candidates");
            }

            // A table may hold nothing but null descriptors: a fixed dense one, or one kept at its size (KeepsTable) while none
            // of its records names a texture. Its root names the class then, a null image of the kind the access reads.
            exemplar = exemplar == DescriptorConstants.NoIndex ? (uint)rootIndex : exemplar;
            var separateSampledDimensions = info.Images[rootIndex].ResourceClass == ImageResourceClass.Sampled;
            exemplar = MostCommonCandidateClass(images, snapshot, rootIndex, exemplar, separateSampledDimensions);
            var imageClass = images[(int)exemplar];
            var capturedMismatch = false;
            var sharedSelector = plan.DescriptorSources[(int)info.Images[rootIndex].Source].IndirectImage is { SharedSelector: true };
            // A table the program cache could not read from the heap (NullIncompatibleImageCandidates) reads a candidate of
            // another class as null too.
            var nullIncompatible = plan.NullIncompatibleImageCandidates || sharedSelector;
            var rootTable = snapshot.IndirectImages.Find(table => table.Resource == rootIndex);
            var unboundedSelector = rootTable is { UnboundedSelector: true };
            // Demon's Souls' vertex program 0x536AAA4B8B5F3E90 walks up to its count of 160-byte volume records and
            // samples a texture each names; while a stage loads, one record named a texture of another class, and
            // the failed program stopped the GPU host. The other records keep their textures.
            // A host with the bindless heap fails instead, so the program cache replans the table with heap records
            // (ShaderResourcePlan.BindlessHeap); NullIncompatibleImageCandidates still nulls it if that cannot help.
            var offClassReadsNull = !plan.BindlessHeap && (unboundedSelector || rootTable is { LoopSelected: true });
            // A shader dump records the first mismatched candidate of a table, as it is before it reads as null.
            void CaptureMismatch(int candidate)
            {
                if (capturedMismatch)
                {
                    return;
                }

                capturedMismatch = true;
                if (captureIndirectImageFailure is not null)
                {
                    var table = snapshot.IndirectImages.Single(table => table.Resource == rootIndex);
                    captureIndirectImageFailure(new IndirectImageFailure(
                        info.Images[rootIndex].FirstUsePc, (uint)rootIndex, exemplar, (uint)candidate,
                        table.SelectorStride, table.SelectorOffset,
                        [.. table.MaterialDescriptor], [.. table.HeapDescriptor],
                        [.. table.Keys], [.. table.Candidates],
                        table.Descriptors.Select(words => words.Dwords.ToArray()).ToArray(),
                        snapshot.Images.Select(words => words.ToArray()).ToArray(),
                        [.. images], [.. snapshot.UserData])
                    {
                        SelectorDiagnostic = table.SelectorDiagnostic,
                        ScalarReads = plan.TableReads.Select(read =>
                        {
                            var access = plan.Memory[read.Value.MemoryIndex];
                            return new MaterializedScalarRead(access.Pc, access.ComponentIndex, read.FlatOffset,
                                snapshot.FlattenedTable[(int)read.FlatOffset]);
                        }).ToArray(),
                    });
                }
            }

            for (var candidate = 0; candidate < images.Count; candidate++)
            {
                var image = images[candidate];
                if (image.IndirectRoot != rootIndex)
                {
                    continue;
                }

                // The table binds one image class. A candidate of another class reads as null when
                // nothing shows a lane selects it, as a bindless table's entries the access does not
                // address do: a shared selector read such a table as null before it had one, and
                // GTA V's compute pass 0xD44EDA1B8D4FAA6B searches ten 2D array images and three
                // cubes through a selector with no analysed range. A candidate a bounded selector
                // reaches, or one whose bound could not be evaluated, still fails below, unless it is
                // a counted loop's record and the caller asked for those to read as null.
                if ((nullIncompatible || offClassReadsNull) && !NullImageDescriptor(snapshot.Images[candidate]) &&
                    !CompatibleCandidates(image, imageClass, separateSampledDimensions))
                {
                    CaptureMismatch(candidate);
                    Array.Clear(snapshot.Images[candidate]);
                }

                if (NullImageDescriptor(snapshot.Images[candidate]))
                {
                    image = image with
                    {
                        NumericClass = imageClass.NumericClass,
                        Dimension = imageClass.Dimension,
                        MipCount = imageClass.MipCount,
                        ConversionFormat = imageClass.ConversionFormat,
                        ShaderSwizzle = imageClass.ShaderSwizzle,
                        Cube = imageClass.Cube,
                        PackedFormat = imageClass.PackedFormat,
                    };
                    images[candidate] = image;
                }

                if (!CompatibleCandidates(image, imageClass, separateSampledDimensions))
                {
                    CaptureMismatch(candidate);
                    failure = ResourceMaterializationFailure.IncompatibleImageCandidates;
                    return Fail($"indirect image table at pc 0x{info.Images[rootIndex].FirstUsePc:x8} has incompatible candidates: exemplar={exemplar} candidate={candidate}");
                }
            }
        }

        IndirectImageLayout.Order(images, info.Images.Count, snapshot.Images, snapshot.FlattenedTable);
        if (UniformTableCompare)
        {
            UniformTableCompareEmulation(info, images);
        }

        if (!BuildSamplerPlan(info, images, out var samplerPlan))
        {
            return Fail("specialized sampler layout exceeds its resource limit");
        }

        Array.Resize(ref snapshot.Samplers, checked((int)samplerPlan.SamplerCount));
        for (var index = 0; index < info.Samplers.Count; index++)
        {
            var target = samplerPlan.PointSampler[index];
            if (target != DescriptorConstants.NoIndex && target >= info.Samplers.Count)
            {
                snapshot.Samplers[target] = snapshot.Samplers[index];
            }
        }

        // ApplyTo appends a depth-compare copy of every sampler shared by ordinary and
        // depth-reference sampling, after the point samplers; the snapshot needs the same words there.
        var compareUsage = new byte[snapshot.Samplers.Length];
        foreach (var pair in info.SampledPairs)
        {
            var image = info.Images[(int)pair.Image];
            var specialized = images[(int)pair.Image];
            var sampler = RequiresPointSampler(specialized.NumericClass, specialized.ConversionFormat)
                ? samplerPlan.PointSampler[pair.Sampler]
                : pair.Sampler;
            compareUsage[sampler] |= CompareSamplerUses(image, images, pair.Image);
        }

        for (var index = 0; index < snapshot.Samplers.Length && index < compareUsage.Length; index++)
        {
            if (compareUsage[index] == 3)
            {
                Array.Resize(ref snapshot.Samplers, snapshot.Samplers.Length + 1);
                snapshot.Samplers[^1] = snapshot.Samplers[index];
            }
        }


        // Bounded runtime V# candidates are appended after the plan's buffers; each draw
        // owns their words and the run-time key mapping sits in the flattened table.
        var baseBufferCount = buffers.Count;
        var bufferCursor = snapshot.Buffers.Length;
        var candidateTables = scratch.Compact.BufferCandidateTables;
        candidateTables.Clear();
        foreach (var table in snapshot.BufferCandidateTables)
        {
            if (table.Descriptors.Count == 0 || table.Keys.Count == 0)
            {
                return Fail("buffer candidate table has no candidates");
            }

            Array.Resize(ref snapshot.Buffers, bufferCursor + table.Descriptors.Count);
            for (var candidate = 0; candidate < table.Descriptors.Count; candidate++)
            {
                var words = table.Descriptors[candidate].Dwords;
                if ((words[3] >> 30) != 0)
                {
                    Array.Clear(words);
                }

                snapshot.Buffers[bufferCursor + candidate] = words;
                var specialized = new BufferSpecialization(
                    PortableBufferWord.PackedStride(words[1], words[3]), (words[3] >> 12) & 0x7F, words[3] & 0xFFF);
                buffers.Add(PortableBufferWord.Enabled ? PortableBufferWord.Normalize(specialized, null) : specialized);
            }

            var mappingOffset = (uint)mappingCursor;
            var order = Enumerable.Range(0, table.Keys.Count).OrderBy(index => table.Keys[index]).ToArray();
            snapshot.FlattenedTable[(int)mappingOffset] = (uint)table.Keys.Count;
            for (var entry = 0; entry < order.Length; entry++)
            {
                var source = order[entry];
                var offset = (int)mappingOffset + 1 + entry * 2;
                snapshot.FlattenedTable[offset] = table.Keys[source];
                snapshot.FlattenedTable[offset + 1] = table.Candidates[source];
            }

            mappingCursor += 1 + table.Keys.Count * 2;
            candidateTables.Add(new BufferCandidateTableSpecialization(
                (uint)bufferCursor, (uint)table.Descriptors.Count, mappingOffset,
                (uint)BitOperations.Log2((uint)table.Keys.Count) + 1));
            bufferCursor += table.Descriptors.Count;
        }

        if (!SpecializeSamplers(info, snapshot, out var samplers))
        {
            return false;
        }

        scratch.Compact.Fill(baseBufferCount, plan.StableImageBindings,
            plan.StableImageBindings || plan.FixedDenseStorageTables
                ? []
                : DescriptorBindingAliases.Group(snapshot.Images, snapshot.Images.Length, images, info.Images),
            plan.FixedDenseStorageTables || plan.ImageLimits.SeparatesSamplers(plan)
                ? []
                : DescriptorBindingAliases.Group(snapshot.Samplers, Math.Min(info.Samplers.Count, snapshot.Samplers.Length)),
            samplers);
        var built = IndexSampledTables(plan, scratch.Compact, snapshot, scratch);
        if (!ReferenceEquals(built, scratch.Compact))
            snapshot.CompactImageSpecialization = scratch.Compact.Clone();
        if (CanUseIndependentBindings(plan, built))
            UseIndependentBindings(plan, built);
        specialization = built.Clone();
        _spareSpecialization = scratch;
        specializedSnapshot = snapshot;
        return true;
    }

    // The flattened words a bindless table takes: its entry count and the key of entry zero.
    // The table's entry count, the key of its first entry and the bytes from one entry to the next.
    private const int BindlessMappingWords = 3;

    // The placements of one memoized table whose output tables are kept for reuse.
    private const int BindlessOutputsKept = 8;

    private sealed class BindlessClassification
    {
        public uint Resource;
        public uint DynamicOffsetBase;
        public uint RecordStride = 32;
        public ulong Address;
        public List<ImageSpecialization> Variants = [];
        public uint[][] Descriptors = [];
        public byte[] DescriptorVariants = [];
        public int[] Entries = [];
        // A memoized classification is shared by every draw that reads the same table words the same way;
        // an output table is reused when a draw places it the same. Programs that share a table (Ghost of
        // Tsushima's material programs, one table a texture) place it differently, so a few are kept.
        public bool Memoized;
        public readonly List<BindlessImageTable> Outputs = [];
    }

    private static readonly HashSet<(ulong Plan, uint Resource, string Reason)> ReportedBindlessNulls = [];

    // A descriptor the access cannot read reads as null, as it would through an unbound
    // descriptor; the first time a program meets each kind it is said so.
    private static void ReportBindlessNulls(ShaderResourcePlan plan, BindlessImageEntries table, string reason, int entries)
    {
        lock (ReportedBindlessNulls)
        {
            if (!ReportedBindlessNulls.Add((plan.Hash, table.Resource, reason)))
                return;
        }

        Console.Error.WriteLine(
            $"[GPU][WARN] Bindless image table at 0x{table.Address:X} (hash=0x{plan.Hash:X16} image={table.Resource} " +
            $"pc=0x{plan.Info.Images[(int)table.Resource].FirstUsePc:X}): {entries} entries {reason}; they read as null.");
    }

    // Sorts a bindless table's descriptors into the classes the access reads them through.
    // The class most entries use is variant 0 and the root; the others are variants a
    // per-entry id selects. A class the access cannot read through (another coordinate
    // shape, or one needing a different sampler) and classes past the variant limit become
    // null entries, said so once per program.
    private static BindlessClassification ClassifyBindlessImages(
        ShaderResourcePlan plan, MaterializedSnapshot snapshot, BindlessImageEntries table)
    {
        var info = plan.Info;
        var root = (int)table.Resource;
        var baseImage = info.Images[root];
        // A depth-compare access also classifies by this draw's sampler; anything else only by the plan and the words.
        var memo = baseImage.DepthCompare ? null : table.Memo;
        var access = (table.Resource, baseImage.Dimension, baseImage.ShaderSwizzle);
        if (memo is not null)
        {
            lock (BindlessMemoGate)
            {
                foreach (var known in memo.Classes)
                {
                    if (known.Access == access)
                    {
                        BindlessMemoClassHits++;
                        return known.Classification;
                    }
                }
            }
        }

        var classification = ClassifyBindlessImagesCore(plan, snapshot, table);
        if (memo is not null)
        {
            classification.Memoized = true;
            lock (BindlessMemoGate)
            {
                if (memo.Classes.Count >= 4)
                    memo.Classes.RemoveAt(0);
                memo.Classes.Add((access, classification));
            }
        }

        return classification;
    }

    private static BindlessClassification ClassifyBindlessImagesCore(
        ShaderResourcePlan plan, MaterializedSnapshot snapshot, BindlessImageEntries table)
    {
        var info = plan.Info;
        var root = (int)table.Resource;
        var baseImage = info.Images[root];
        var accessDimension = baseImage.Dimension == ImageDimension.Unknown ? ImageDimension.Dim2D : baseImage.Dimension;
        var rootSpecialization = new ImageSpecialization(
            ImageNumericClass.Float, ImageDimension.Dim2D, 1, GuestImageFormat.Invalid, baseImage.ShaderSwizzle,
            DescriptorConstants.NoIndex, 0, 0, false);

        var uses = new int[table.Descriptors.Count];
        foreach (var entry in table.Entries)
        {
            if (entry >= 0)
                uses[entry]++;
        }

        var classes = new List<ImageSpecialization>();
        var classOf = new int[table.Descriptors.Count];
        var rejected = new Dictionary<string, int>(table.Nulls);
        for (var index = 0; index < table.Descriptors.Count; index++)
        {
            var descriptor = table.Descriptors[index];
            var dimension = DescriptorDimension(descriptor, accessDimension);
            var format = GuestImageFormat.FormatOf(descriptor);
            var numericClass = GuestImageFormat.SampledNumericClass(format);
            var cube = GuestImageFormat.ImageTypeOf(descriptor) == GuestImageFormat.ImageTypeCube;
            string? reason = null;
            if (dimension == ImageDimension.Unknown)
                reason = $"hold image type {GuestImageFormat.ImageTypeOf(descriptor)}";
            else if (dimension != accessDimension &&
                     (cube || dimension is not (ImageDimension.Dim2D or ImageDimension.Dim2DArray) ||
                      accessDimension is not (ImageDimension.Dim2D or ImageDimension.Dim2DArray)))
                reason = $"are {(cube ? "cube" : dimension.ToString())} images a {accessDimension} access does not address";
            else if (baseImage.DepthCompare && numericClass != ImageNumericClass.Float)
                reason = $"use format {format}, which depth comparison cannot read";

            if (reason is not null)
            {
                classOf[index] = -1;
                rejected[reason] = rejected.GetValueOrDefault(reason) + uses[index];
                continue;
            }

            var conversionFormat = ImageConversionFormat(format);
            var specialization = rootSpecialization with
            {
                NumericClass = numericClass,
                Dimension = dimension,
                ConversionFormat = conversionFormat,
                ShaderSwizzle = conversionFormat != GuestImageFormat.Invalid ? descriptor[3] & 0xFFF : baseImage.ShaderSwizzle,
                Cube = cube,
                // The shader compares with the S# function it reads from shader data (RuntimeDepthCompare), as a direct
                // image does: a literal function here would never equal the CanonicalPrewarm record of the same draw.
                EmulatedCompareFunction = baseImage.DepthCompare &&
                    (!GuestImageFormat.HasDepthEquivalent(format) || GuestImageFormat.IsMipmapped(descriptor))
                    ? RuntimeDepthCompare.SamplerFunction
                    : -1,
            };
            var found = classes.IndexOf(specialization);
            if (found < 0)
            {
                found = classes.Count;
                classes.Add(specialization);
            }

            classOf[index] = found;
        }

        // Weigh each class by the entries that name it.
        var weights = new int[classes.Count];
        for (var index = 0; index < classOf.Length; index++)
        {
            if (classOf[index] >= 0)
                weights[classOf[index]] += uses[index];
        }

        var order = Enumerable.Range(0, classes.Count).OrderByDescending(index => weights[index]).ThenBy(index => index).ToList();
        var variants = new List<ImageSpecialization>();
        var variantOfClass = new int[classes.Count];
        Array.Fill(variantOfClass, -1);
        if (order.Count == 0)
        {
            // Nothing usable: the access reads the null texture an unbound descriptor binds.
            variants.Add(rootSpecialization);
        }

        foreach (var index in order)
        {
            var candidate = classes[index];
            if (variants.Count != 0)
            {
                var first = variants[0];
                string? reason = null;
                if (RequiresPointSampler(candidate.NumericClass, candidate.ConversionFormat) !=
                    RequiresPointSampler(first.NumericClass, first.ConversionFormat) ||
                    candidate.EmulatedCompareFunction != first.EmulatedCompareFunction)
                    reason = "need a different sampler than the table's most used class";
                else if (variants.Count == MaxBindlessImageVariants)
                    reason = $"are of a class past the {MaxBindlessImageVariants} one access switches over";
                if (reason is not null)
                {
                    rejected[reason] = rejected.GetValueOrDefault(reason) + weights[index];
                    continue;
                }
            }

            variantOfClass[index] = variants.Count;
            variants.Add(candidate);
        }

        foreach (var (reason, count) in rejected)
        {
            if (count != 0)
                ReportBindlessNulls(plan, table, reason, count);
        }

        // Keep the descriptors some variant reads, in their table order.
        var kept = new int[table.Descriptors.Count];
        var descriptors = new List<uint[]>();
        var descriptorVariants = new List<byte>();
        for (var index = 0; index < kept.Length; index++)
        {
            var variant = classOf[index] >= 0 ? variantOfClass[classOf[index]] : -1;
            if (variant < 0)
            {
                kept[index] = BindlessImageTable.NullEntry;
                continue;
            }

            kept[index] = descriptors.Count;
            descriptors.Add(table.Descriptors[index]);
            descriptorVariants.Add((byte)variant);
        }

        var entries = new int[table.Entries.Length];
        for (var entry = 0; entry < entries.Length; entry++)
        {
            var descriptor = table.Entries[entry];
            entries[entry] = descriptor >= 0 ? kept[descriptor] : BindlessImageTable.NullEntry;
        }

        return new BindlessClassification
        {
            Resource = table.Resource,
            DynamicOffsetBase = table.DynamicOffsetBase,
            RecordStride = table.RecordStride,
            Address = table.Address,
            Variants = variants,
            Descriptors = [.. descriptors],
            DescriptorVariants = [.. descriptorVariants],
            Entries = entries,
        };
    }

    private sealed class SamplerPlan
    {
        public uint[] PointSampler = [];
        public uint SamplerCount;
    }

    // A sampler that some pair uses with a point-only image needs a point-filtering
    // copy; when every pair does, the sampler itself switches.
    private static bool BuildSamplerPlan(ShaderResourceInfo info, IReadOnlyList<ImageSpecialization> images, out SamplerPlan plan)
    {
        plan = new SamplerPlan { PointSampler = new uint[info.Samplers.Count] };

        Array.Fill(plan.PointSampler, DescriptorConstants.NoIndex);
        plan.SamplerCount = (uint)info.Samplers.Count;
        var usage = new byte[info.Samplers.Count];
        foreach (var pair in info.SampledPairs)
        {
            if (pair.Image >= images.Count || pair.Sampler >= info.Samplers.Count)
            {
                return Fail();
            }

            var image = images[(int)pair.Image];
            usage[pair.Sampler] |= RequiresPointSampler(image.NumericClass, image.ConversionFormat) ? (byte)2 : (byte)1;
        }

        for (var index = 0; index < info.Samplers.Count; index++)
        {
            if ((usage[index] & 2) == 0)
            {
                continue;
            }

            if ((usage[index] & 1) == 0)
            {
                plan.PointSampler[index] = (uint)index;
            }
            else
            {
                plan.PointSampler[index] = plan.SamplerCount++;
            }
        }

        return true;
    }

    // Applies a specialization to the plan's tables: buffer strides and formats, image
    // classes and indirect candidates, point samplers and the sampler each access uses.
    public static bool RecordMipStatistics { get; set; }

    // Whether an image of this plan may record mip statistics. Eligibility only: the bound T#'s
    // MIP_STATS_ENABLE decides at run time, so it is not part of the specialization.
    private static bool RecordsMipStatistics(ShaderResourcePlan plan, ImageResourceClass resourceClass, uint bindlessSlot) =>
        RecordMipStatistics && plan.Stage == ShaderStage.Pixel &&
        resourceClass != ImageResourceClass.Storage && bindlessSlot == DescriptorConstants.NoIndex;

    /// <summary>
    /// Process-wide: plans evaluate through compiled resource transactions
    /// (CompiledResourceTransaction). The Metal backend turns it off and keeps the
    /// evaluator, whose table reads also learn GPU-written data words (DeviceDataLoads).
    /// </summary>
    public static bool CompiledTransactions { get; set; } = true;

    /// <summary>
    /// Process-wide: a materialisation whose descriptors match the plan's published guard
    /// reuses its specialization instead of building one. The Metal backend turns it off.
    /// </summary>
    public static bool SpecializationGuards { get; set; } = true;

    /// <summary>
    /// What ApplyTo refuses a specialization of the other stable image binding policy with: a recorded one (a prewarm
    /// record) made by a session whose host answered another stable image budget. The Metal prewarm counts such a
    /// compute record as stale, not failed.
    /// </summary>
    public const string ImageBindingPolicyMismatch = "shader image binding policy does not match the plan";

    // How ApplyTo's message starts for a specialization recorded before its plan bound a storage image table as a fixed
    // dense one (ShaderResourcePlan.FixedDenseStorageTables): a stale record, like one of another binding policy.
    public const string FixedStorageTableMissing = "shader resource specialization lacks the fixed storage image table";

    private static bool HasRuntimeFormat(BufferResource buffer, uint format) => buffer.FormatSlot >= 0 &&
        (!buffer.Written || format == 0 || Gfx10UnifiedFormat.TryDecodeBuffer(format, out _, out _));

    public static ResourceSpecialization CanonicalPrewarm(ShaderResourcePlan plan, ResourceSpecialization specialization)
    {
        var canonical = RuntimeImageSwizzle.Canonical(plan, specialization);
        canonical = RuntimeDepthCompare.Canonical(plan, canonical);
        // A record written with a run-time format baked in translates the module the session now uses.
        for (var index = 0; index < Math.Min(plan.Info.Buffers.Count, canonical.Buffers.Count); index++)
        {
            var unformatted = canonical.Buffers[index] with
            {
                DescriptorFormat = DescriptorConstants.InvalidFormat,
                DescriptorSwizzle = DescriptorConstants.IdentityDestinationSelect,
            };
            if (canonical.Buffers[index] == unformatted || !HasRuntimeFormat(plan.Info.Buffers[index], canonical.Buffers[index].DescriptorFormat))
                continue;
            if (ReferenceEquals(canonical, specialization)) canonical = canonical.Clone();
            canonical.Buffers[index] = unformatted;
        }
        if (CanUseIndependentBindings(plan, canonical))
        {
            canonical = canonical.Clone();
            UseIndependentBindings(plan, canonical);
        }
        // A record of a session that still keyed the program by its equal samplers.
        if (canonical.SamplerDescriptorGroups.Count != 0 && plan.ImageLimits.SeparatesSamplers(plan))
        {
            if (ReferenceEquals(canonical, specialization)) canonical = canonical.Clone();
            canonical.SamplerDescriptorGroups.Clear();
        }
        if (canonical.Images.Count > plan.Info.Images.Count &&
            !canonical.Images.Any(image => (image.IndirectMappingOffset & DescriptorConstants.IndirectMapPointer) != 0))
        {
            canonical = canonical.Clone();
            IndirectImageLayout.Order(canonical.Images, plan.Info.Images.Count, null, null);
        }
        // The scratch is this call's alone: what comes back may be one of its objects.
        return IndexSampledTables(plan, canonical, null, new SpecializationScratch());
    }

    private static bool CanUseIndependentBindings(ShaderResourcePlan plan, ResourceSpecialization specialization) =>
        (specialization.ImageDescriptorGroups.Count != 0 ||
         (plan.Stage != ShaderStage.Compute && specialization.SamplerDescriptorGroups.Count != 0)) &&
        plan.ImageLimits.FitsMaterialized(plan, specialization);

    private static void UseIndependentBindings(ShaderResourcePlan plan, ResourceSpecialization specialization)
    {
        specialization.ImageDescriptorGroups.Clear();
        // The graphics budget includes all point and comparison copies on both sides of the link.
        if (plan.Stage != ShaderStage.Compute) specialization.SamplerDescriptorGroups.Clear();
    }

    private static byte CompareSamplerUses(ImageResource image, List<ImageSpecialization> images, uint index)
    {
        if (!image.DepthCompare) return 1;
        byte uses = images[(int)index].EmulatedCompareFunction < 0 ? (byte)2 : (byte)1;
        if (images[(int)index].IndirectRoot == index)
        {
            foreach (var candidate in images)
                if (candidate.IndirectRoot == index)
                    uses |= candidate.EmulatedCompareFunction < 0 ? (byte)2 : (byte)1;
        }
        return uses;
    }

    public static bool PredictNullBufferFormats { get; set; }

    private static bool NullBufferDescriptor(ReadOnlySpan<uint> words) =>
        (words[0] == 0 && (words[1] & 0xFFFF) == 0) || words[2] == 0;

    // With prediction on, a buffer's specialization depends on whether its descriptor is null: a null one without a
    // format takes a sibling's, and a null one with a format lends none (PredictNullFormattedBuffers). The memo and
    // guard keys carry that bit, which the words they keep do not show (the record count is not among them).
    private static bool PredictsNullBuffer(ReadOnlySpan<uint> words) =>
        PredictNullBufferFormats && NullBufferDescriptor(words);

    private static uint BufferMemoKey(ReadOnlySpan<uint> words) =>
        (words[1] >> 16) | (PredictsNullBuffer(words) ? 1u << 16 : 0u);

    private static void PredictNullFormattedBuffers(ShaderResourceInfo info, uint[][] descriptors, List<BufferSpecialization> buffers)
    {
        var predicted = default(BufferSpecialization);
        var predictedCount = 0;
        for (var index = 0; index < buffers.Count; index++)
        {
            var candidate = buffers[index];
            if (!info.Buffers[index].Formatted || candidate.DescriptorFormat == DescriptorConstants.InvalidFormat ||
                NullBufferDescriptor(descriptors[index]))
            {
                continue;
            }

            var count = 0;
            for (var other = index; other < buffers.Count; other++)
            {
                if (buffers[other] == candidate && info.Buffers[other].Formatted && !NullBufferDescriptor(descriptors[other]))
                {
                    count++;
                }
            }

            if (count > predictedCount)
            {
                predicted = candidate;
                predictedCount = count;
            }
        }

        if (predictedCount == 0)
        {
            return;
        }

        for (var index = 0; index < buffers.Count; index++)
        {
            var buffer = info.Buffers[index];
            // A buffer with a run-time format word keeps the null descriptor's own specialization, whose accesses
            // convert through the bound word. The sibling's specialization reads zero from a null buffer only where both
            // its selectors and the null descriptor's own name zero or a memory component; a null descriptor selecting
            // ONE reads one.
            if (buffer.Formatted && buffers[index].DescriptorFormat == DescriptorConstants.InvalidFormat &&
                !HasRuntimeFormat(buffer, (descriptors[index][3] >> 12) & 0x7F) &&
                NullBufferDescriptor(descriptors[index]) && SelectsOnlyZeroOrXyz(predicted.DescriptorSwizzle, buffer.FormatLoadComponents) &&
                SelectsOnlyZeroOrXyz(buffers[index].DescriptorSwizzle, buffer.FormatLoadComponents))
            {
                buffers[index] = predicted;
            }
        }
    }

    private static bool SelectsOnlyZeroOrXyz(uint swizzle, uint components)
    {
        for (var component = 0; component < components; component++)
        {
            if (((swizzle >> (component * 3)) & 7) is not (0 or 4 or 5 or 6))
            {
                return Fail();
            }
        }

        return true;
    }

    public static SpecializedResourceInfo ApplyTo(ShaderResourcePlan plan, ResourceSpecialization specialization)
    {
        var source = plan.Info;
        if (plan.StableImageBindings != specialization.StableImageBindings ||
            (plan.StableImageBindings && specialization.ImageDescriptorGroups.Count != 0))
            throw new ResourcePlanException(ImageBindingPolicyMismatch);
        if (source.Buffers.Count != specialization.BaseBufferCount || source.Images.Count > specialization.Images.Count)
        {
            throw new ResourcePlanException(
                $"shader resource specialization does not match the plan: hash=0x{plan.Hash:X16} stage={plan.Stage} " +
                $"buffers={source.Buffers.Count}/{specialization.BaseBufferCount} images={source.Images.Count}/{specialization.Images.Count}");
        }

        if (plan.FixedDenseStorageTables)
        {
            for (var index = 0; index < source.Images.Count; index++)
            {
                if (plan.DescriptorSources[(int)source.Images[index].Source].IndirectImage is not { } table) continue;
                var root = specialization.Images[index];
                if (root.IndirectRoot != index || root.IndirectMappingOffset != table.DynamicOffsetBase ||
                    root.IndirectSearchIterations != DescriptorConstants.DenseImageTable ||
                    specialization.Images.Count(candidate => candidate.IndirectRoot == index) != table.KeyBound)
                    throw new ResourcePlanException($"{FixedStorageTableMissing} at pc 0x{source.Images[index].FirstUsePc:X}");
            }
        }

        var info = source.Clone();
        // A record made before portable buffers, or without them, still names its strides
        // and read formats: what portable buffers read at run time is left out here too.
        var portable = PortableBufferWord.Enabled;
        for (var index = 0; index < info.Buffers.Count; index++)
        {
            var specialized = portable
                ? PortableBufferWord.Normalize(specialization.Buffers[index], source.Buffers[index])
                : specialization.Buffers[index];
            info.Buffers[index].PackedStride = specialized.PackedStride;
            info.Buffers[index].DescriptorFormat = specialized.DescriptorFormat;
            info.Buffers[index].DescriptorSwizzle = specialized.DescriptorSwizzle;
        }

        // Candidate buffers follow the plan's buffers, one native binding each.
        for (var index = source.Buffers.Count; index < specialization.Buffers.Count; index++)
        {
            var specialized = portable ? PortableBufferWord.Normalize(specialization.Buffers[index], null) : specialization.Buffers[index];
            info.Buffers.Add(new BufferResource
            {
                Source = DescriptorConstants.NoIndex,
                Read = true,
                DescriptorFormat = specialized.DescriptorFormat,
                DescriptorSwizzle = specialized.DescriptorSwizzle,
            });
        }

        for (var index = 0; index < specialization.BufferCandidateTables.Count; index++)
        {
            var table = specialization.BufferCandidateTables[index];
            info.BufferCandidateTables.Add(new BufferCandidateTableInfo
            {
                FirstCandidate = table.FirstCandidate,
                CandidateCount = table.CandidateCount,
                MappingOffset = table.MappingOffset,
                SearchIterations = table.SearchIterations,
            });
        }

        for (var index = 0; index < specialization.Images.Count; index++)
        {
            var specialized = specialization.Images[index];
            if (index >= info.Images.Count)
            {
                if (specialized.IndirectRoot >= source.Images.Count)
                {
                    throw new ResourcePlanException($"shader resource specialization names an invalid indirect root: hash=0x{plan.Hash:X16} image={index}");
                }

                info.Images.Add(source.Images[(int)specialized.IndirectRoot].Clone());
            }

            var image = info.Images[index];
            image.NumericClass = specialized.NumericClass;
            image.Dimension = specialized.Dimension;
            image.MipCount = specialized.MipCount;
            image.ConversionFormat = specialized.ConversionFormat;
            // A byte RMW uses an ordinary unsigned storage view. Native image atomics require R32ui or R64ui.
            if (image.ConversionFormat == GuestImageFormat.Format8Uint) image.Atomic = false;
            image.ShaderSwizzle = specialized.ShaderSwizzle;
            image.IndirectRoot = specialized.IndirectRoot;
            image.IndirectMappingOffset = specialized.IndirectMappingOffset;
            image.IndirectSearchIterations = specialized.IndirectSearchIterations;
            image.Cube = specialized.Cube;
            image.EmulatedCompareFunction = specialized.EmulatedCompareFunction;
            image.PackedFormat = specialized.PackedFormat;
            image.RawFormat = specialized.RawFormat;
            image.BindlessSlot = specialized.BindlessSlot;
            if (image.Dimension is not (ImageDimension.Dim2D or ImageDimension.Dim2DArray))
            {
                image.ColorCompareView = -1;
                image.NativeCompareView = -1;
            }
            // Eligibility only, from the plan: whether a sample records is the bound T#'s
            // MIP_STATS_ENABLE, which the shader reads at run time from the image's field
            // (MipStatistics.ImageField), so it is not part of the specialization.
            image.MipStatistics = RecordsMipStatistics(plan, image.ResourceClass, image.BindlessSlot);
            if (specialized.EmulatedCompareFunction >= 0)
            {
                // The shader compares instead; the host keeps a color view and a plain sampler.
                image.DepthCompare = false;
            }

            image.IndirectResources = [];
        }

        for (var index = 0; index < info.Images.Count; index++)
        {
            var root = info.Images[index].IndirectRoot;
            if (root != DescriptorConstants.NoIndex)
            {
                info.Images[(int)root].IndirectResources.Add((uint)index);
            }
        }

        if (!BuildSamplerPlan(source, specialization.Images, out var samplerPlan))
        {
            throw new ResourcePlanException($"shader resource specialization exceeds the sampler limit: hash=0x{plan.Hash:X16}");
        }

        if (specialization.Samplers.Count != 0)
        {
            if (specialization.Samplers.Count != source.Samplers.Count)
            {
                throw new ResourcePlanException($"shader resource specialization does not match the plan's samplers: hash=0x{plan.Hash:X16}");
            }

            for (var index = 0; index < source.Samplers.Count; index++)
            {
                info.Samplers[index].LodBias = specialization.Samplers[index].LodBias;
                info.Samplers[index].MirrorOnceBorderAxes = specialization.Samplers[index].MirrorOnceBorderAxes;
                info.Samplers[index].BorderColorType = specialization.Samplers[index].BorderColorType;
                info.Samplers[index].ForceDegamma = specialization.Samplers[index].ForceDegamma;
                info.Samplers[index].Reduction = specialization.Samplers[index].Reduction;
                info.Samplers[index].ReductionAcrossLevels = specialization.Samplers[index].ReductionAcrossLevels;
            }
        }

        for (var index = 0; index < source.Samplers.Count; index++)
        {
            var target = samplerPlan.PointSampler[index];
            if (target == DescriptorConstants.NoIndex)
            {
                continue;
            }

            if (target == index)
            {
                info.Samplers[index].ForcePointFiltering = true;
            }
            else
            {
                var sampler = info.Samplers[index].Clone();
                sampler.ForcePointFiltering = true;
                info.Samplers.Add(sampler);
            }
        }

        foreach (var pair in info.SampledPairs)
        {
            var image = info.Images[(int)pair.Image];
            if (RequiresPointSampler(image.NumericClass, image.ConversionFormat))
            {
                pair.Sampler = samplerPlan.PointSampler[pair.Sampler];
            }
        }

        // A guest sampler can be shared by ordinary sampling and depth-reference
        // sampling. Vulkan bakes compareEnable into VkSampler, so those uses cannot
        // share one host sampler. Split only the mixed cases; compare-only samplers
        // can use their existing slot.
        var compareUsage = new byte[info.Samplers.Count];
        foreach (var pair in info.SampledPairs)
        {
            compareUsage[pair.Sampler] |= CompareSamplerUses(source.Images[(int)pair.Image], specialization.Images, pair.Image);
        }

        var compareSampler = new uint[info.Samplers.Count];
        Array.Fill(compareSampler, DescriptorConstants.NoIndex);
        for (var index = 0; index < compareUsage.Length; index++)
        {
            if ((compareUsage[index] & 2) == 0)
            {
                continue;
            }

            if ((compareUsage[index] & 1) == 0)
            {
                info.Samplers[index].DepthCompare = true;
                compareSampler[index] = (uint)index;
                continue;
            }

            var sampler = info.Samplers[index].Clone();
            sampler.DepthCompare = true;
            compareSampler[index] = (uint)info.Samplers.Count;
            info.Samplers.Add(sampler);
        }

        foreach (var pair in info.SampledPairs)
        {
            if (info.Images[(int)pair.Image].DepthCompare)
            {
                pair.Sampler = compareSampler[pair.Sampler];
            }
        }

        var samplerByMemory = new Dictionary<int, uint>();
        for (var index = 0; index < plan.Memory.Count; index++)
        {
            var memory = plan.Memory[index];
            if (memory.Kind != MemoryResourceKind.Image || memory.Resource >= info.Images.Count)
            {
                continue;
            }

            var image = info.Images[(int)memory.Resource];
            if (!memory.NeedsSampler || memory.Sampler >= source.Samplers.Count)
            {
                continue;
            }

            var sampler = memory.Sampler;
            if (RequiresPointSampler(image.NumericClass, image.ConversionFormat))
            {
                sampler = samplerPlan.PointSampler[sampler];
            }

            if (image.DepthCompare)
            {
                sampler = compareSampler[sampler];
            }

            if (sampler != memory.Sampler)
            {
                samplerByMemory[index] = sampler;
            }
        }

        DescriptorBindingAliases.Apply(info, source, specialization);
        return new SpecializedResourceInfo { Info = info, SamplerByMemoryIndex = samplerByMemory };
    }
}
