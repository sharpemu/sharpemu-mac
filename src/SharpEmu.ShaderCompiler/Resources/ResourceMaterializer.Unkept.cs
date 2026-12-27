// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.ShaderCompiler.Resources;

// What the materializations of a frame that repeats programs with ever new user data do again, or make and drop.
//
// A program that reads the bindless heap and whose heap V#s its materialization program does not evaluate cannot take the fast
// path (CanMaterializeFast; none could before MaterializationProgram.EvaluatesHeaps), so it goes through the cache; and when its
// user data names another record for every draw, the cache keeps none of its results (MaterializeUnrecorded). Each
// of those built the specialization from the descriptor words again, although only the buffers' addresses had changed: a
// tenth of the resolving thread's time where most programs are of that kind. The specialization reads no heap, so for a plan
// without image or buffer candidate tables it is the function of the descriptor words the fast path's memo already takes it
// for (SpecializationMemo), and the same memo serves here.
//
// Two differences keep the results what they were. A memo is taken only when every image word is equal, the mip statistics
// bits included: the full path hands out the draw's own words. And a key is remembered the second time it is seen, so a plan
// whose words never repeat copies no keys and fills no memo.
public static partial class ResourceMaterializer
{
    private const int VerifyMode = 2;
    private const int SeenSpecializationKeySlots = 16;

    private static readonly ThreadCounter _unkeptHits = new();
    private static readonly ThreadCounter _unkeptMisses = new();
    private static readonly ThreadCounter _unkeptRemembered = new();
    private static readonly ThreadCounter _unkeptVerified = new();
    private static readonly ThreadCounter _unkeptVerifyFailed = new();
    private static int _unkeptVerifyReports;

    internal static string TakeUnkeptReport() => FormattableString.Invariant(
        $"specialize_unkept=(hits={_unkeptHits.Take()},misses={_unkeptMisses.Take()},remembered={_unkeptRemembered.Take()},verified={_unkeptVerified.Take()},verify_failed={_unkeptVerifyFailed.Take()})");

    /// <summary>As <see cref="Materialize(ShaderResourcePlan, ResourceRuntimeInputs, ref ResourceSnapshot, ref ResourceSpecialization, out ResourceMaterializationFailure, Action{IndirectImageFailure}?)"/>,
    /// for a snapshot no cache keeps.</summary>
    internal static bool MaterializeUnkept(
        ShaderResourcePlan plan,
        ResourceRuntimeInputs inputs,
        ref ResourceSnapshot snapshot,
        ref ResourceSpecialization specialization,
        out ResourceMaterializationFailure failure) =>
        Materialize(plan, inputs, ref snapshot, ref specialization, out failure, captureIndirectImageFailure: null,
            remembers: LiveSwitches.SpecializationMemoUnkept.Value != 0 && !SpecializationGuards && MayRemember(plan));

    // Without the switch and the guards' own memo (tests).
    internal static bool MaterializeRemembering(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, ref ResourceSnapshot snapshot,
        ref ResourceSpecialization specialization, out ResourceMaterializationFailure failure) =>
        Materialize(plan, inputs, ref snapshot, ref specialization, out failure, captureIndirectImageFailure: null, remembers: MayRemember(plan));

    // A candidate table adds images, buffers or mapping words the key does not hold, and a host's image normalizer may answer
    // from more than the words.
    private static bool MayRemember(ShaderResourcePlan plan) =>
        plan.IndirectImages.Count == 0 && plan.BufferCandidateTables.Count == 0 && plan.NormalizeImageDescriptor is null;

    // The specialization of the materialized words, which are changed as BuildSpecialization changes them.
    private static bool SpecializeThroughMemo(ShaderResourcePlan plan, MaterializedSnapshot materialized,
        out ResourceSpecialization specialization, out ResourceMaterializationFailure failure)
    {
        if (materialized.IndirectImages.Count != 0 || materialized.BindlessImages.Count != 0 || materialized.BufferCandidateTables.Count != 0 ||
            !TrySpecializationKeyHash(materialized, out var hash))
        {
            return BuildSpecialization(plan, materialized, out _, out specialization, out failure, null);
        }

        var memos = (SpecializationMemoTable?)Volatile.Read(ref plan.SpecializationMemos);
        if (memos is not null && FindEqualMemo(memos, hash, materialized) is { } memo)
        {
            _unkeptHits.Increment();
            failure = ResourceMaterializationFailure.None;
            if (LiveSwitches.SpecializationMemoUnkept.Value == VerifyMode)
            {
                return VerifyRemembered(plan, memo, materialized, out specialization, out failure);
            }

            Take(memo, materialized);
            specialization = memo.Specialization;
            return true;
        }

        _unkeptMisses.Increment();
        if (!SeenBefore(plan, hash))
        {
            return BuildSpecialization(plan, materialized, out _, out specialization, out failure, null);
        }

        // Copied first: building clears descriptors it cannot use and grows the sampler array.
        var keyImages = CopyWords(materialized.Images);
        var keySamplers = CopyWords(materialized.Samplers);
        var keyBuffers = new uint[materialized.Buffers.Length * 2];
        for (var index = 0; index < materialized.Buffers.Length; index++)
        {
            var words = materialized.Buffers[index];
            keyBuffers[index * 2] = BufferMemoKey(words);
            keyBuffers[index * 2 + 1] = words[3];
        }

        if (!BuildSpecialization(plan, materialized, out _, out specialization, out failure, null))
        {
            return Fail();
        }

        _unkeptRemembered.Increment();
        memos ??= (SpecializationMemoTable?)Interlocked.CompareExchange(ref plan.SpecializationMemos, new SpecializationMemoTable(), null) ??
            (SpecializationMemoTable)plan.SpecializationMemos!;
        var slot = (int)((uint)Interlocked.Increment(ref plan.NextSpecializationMemo) % SpecializationMemoEntries);
        specialization = ShareWithEarlier(memos, slot, specialization, materialized.Images, materialized.Samplers, keyImages, keySamplers);
        Volatile.Write(ref memos.Entries[slot], new SpecializationMemo
        {
            Hash = hash,
            KeyImages = keyImages,
            KeySamplers = keySamplers,
            KeyBuffers = keyBuffers,
            Buffers = materialized.Buffers,
            FlattenedTable = materialized.FlattenedTable,
            Images = materialized.Images,
            Samplers = materialized.Samplers,
            Specialization = specialization,
        });
        Volatile.Write(ref memos.Hashes[slot], hash);
        return true;
    }

    private static SpecializationMemo? FindEqualMemo(SpecializationMemoTable memos, ulong hash, MaterializedSnapshot materialized)
    {
        for (var slot = NextSpecializationMemo(memos, hash, 0); slot >= 0; slot = NextSpecializationMemo(memos, hash, slot + 1))
        {
            if (Volatile.Read(ref memos.Entries[slot]) is { } entry && entry.Hash == hash &&
                MatchesMemo(entry, materialized, out var statisticsDiffer) && !statisticsDiffer)
            {
                return entry;
            }
        }

        return null;
    }

    // What BuildSpecialization leaves in the snapshot of a plan without candidate tables, but for the buffers' own words: the
    // images and samplers it specialized, and an invalid buffer descriptor cleared.
    private static void Take(SpecializationMemo memo, MaterializedSnapshot materialized)
    {
        foreach (var words in materialized.Buffers)
        {
            if ((words[3] >> 30) != 0)
            {
                Array.Clear(words);
            }
        }

        materialized.Images = memo.Images;
        materialized.Samplers = memo.Samplers;
    }

    // =verify: built again, and used; what the memo would have given is compared with it.
    private static bool VerifyRemembered(ShaderResourcePlan plan, SpecializationMemo memo, MaterializedSnapshot materialized,
        out ResourceSpecialization specialization, out ResourceMaterializationFailure failure)
    {
        if (!BuildSpecialization(plan, materialized, out _, out specialization, out failure, null))
        {
            return Fail();
        }

        _unkeptVerified.Increment();
        if (specialization.Equals(memo.Specialization) && SameWords(materialized.Images, memo.Images) && SameWords(materialized.Samplers, memo.Samplers) &&
            materialized.BindlessTables.Length == 0 && materialized.CompactImageSpecialization is null)
        {
            return true;
        }

        _unkeptVerifyFailed.Increment();
        if (Interlocked.Increment(ref _unkeptVerifyReports) <= 8)
        {
            Console.Error.WriteLine($"[SHADER][SPECIALIZE-UNKEPT] A remembered specialization differs from a new one: hash=0x{plan.Hash:X16} " +
                $"{specialization.DifferenceFrom(memo.Specialization) ?? "same specialization, other image or sampler words"}");
        }

        return true;
    }

    private static bool SameWords(uint[][] left, uint[][] right)
    {
        if (left.Length != right.Length) return false;
        for (var index = 0; index < left.Length; index++)
        {
            if (!left[index].AsSpan().SequenceEqual(right[index])) return false;
        }

        return true;
    }

    private static uint[][] CopyWords(uint[][] words)
    {
        var copy = new uint[words.Length][];
        for (var index = 0; index < copy.Length; index++) copy[index] = [.. words[index]];
        return copy;
    }

    // Racing threads at most remember a key a time later or twice.
    private static bool SeenBefore(ShaderResourcePlan plan, ulong hash)
    {
        var seen = Volatile.Read(ref plan.SeenSpecializationKeys);
        if (seen is null)
        {
            seen = new ulong[SeenSpecializationKeySlots];
            seen = Interlocked.CompareExchange(ref plan.SeenSpecializationKeys, seen, null) ?? seen;
        }

        ref var slot = ref seen[(hash ^ (hash >> 32)) & (SeenSpecializationKeySlots - 1)];
        if (Volatile.Read(ref slot) == hash) return true;
        Volatile.Write(ref slot, hash);
        return false;
    }

    // SHARPEMU_RESOURCE_READ_PROOF_ON_DEMAND. A read proof only saves time at a revalidation of its snapshot, and a snapshot
    // without one is evaluated in full there, which records one (ProofPath.None). Where every draw brings new user data,
    // nearly nothing is revalidated: 124,000 proofs recorded for 300 used in two seconds. So a materialization records one
    // while its plan's snapshots are asked for: each revalidation asks for the proofs of the plan's next few.
    private const int ReadProofDemand = 16;

    private static bool WantsReadProof(ShaderResourcePlan plan)
    {
        if (LiveSwitches.ReadProofOnDemand.Value == 0) return true;
        // Racing threads at most record one more or less.
        if (plan.ReadProofDemand > 0)
        {
            plan.ReadProofDemand--;
            return true;
        }

        _proofNotWanted.Increment();
        return false;
    }

    // SHARPEMU_MATERIALIZATION_SCRATCH: the object a materialization gathers its arrays in and the list its descriptor words
    // come in are done with when it returns, the arrays themselves are not. One of each per thread, out of its slot while in
    // use: a guest read can materialize another draw on this thread. One whose tables hold something is not taken back.
    [ThreadStatic]
    private static MaterializedSnapshot? _spareMaterialized;

    [ThreadStatic]
    private static List<DescriptorWords>? _spareSources;

    private static MaterializedSnapshot TakeMaterialized()
    {
        if (_spareMaterialized is not { } spare || LiveSwitches.MaterializationScratch.Value == 0) return new MaterializedSnapshot();
        _spareMaterialized = null;
        return spare;
    }

    private static void ReturnMaterialized(MaterializedSnapshot materialized)
    {
        if (materialized.IndirectImages.Count != 0 || materialized.BufferCandidateTables.Count != 0 || materialized.BindlessImages.Count != 0)
        {
            return;
        }

        materialized.Buffers = materialized.Images = materialized.Samplers = [];
        materialized.FlattenedTable = materialized.UserData = [];
        materialized.BindlessTables = [];
        materialized.Heaps = [];
        materialized.CompactImageSpecialization = null;
        _spareMaterialized = materialized;
    }

    private static List<DescriptorWords>? TakeSourceList()
    {
        var spare = LiveSwitches.MaterializationScratch.Value == 0 ? null : _spareSources ?? [];
        _spareSources = null;
        return spare;
    }

    private static void ReturnSourceList(List<DescriptorWords> values)
    {
        // The arrays are the snapshot's now; the list must not hold them for the next one.
        values.Clear();
        _spareSources = values;
    }
}
