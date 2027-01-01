// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Generic;
using System.Linq;
using SharpEmu.HLE.GpuMemory;

namespace SharpEmu.ShaderCompiler.Resources;

/// <summary>
/// The places a program reads through pointers and V#s that no range of its plan names, found for one dispatch by following
/// them on the CPU as the shader will.
/// </summary>
/// <remarks>
/// A range is planned from a base the draw's own values give. A program that walks a list - an array of pointers in its table,
/// a count beside it, an object behind each pointer with V#s of its own - reads places whose base is itself read at a loop's
/// index, and the plan says of them only that they are read. Whoever has to know whether a write can meet them then has to
/// assume it does: Ghost of Tsushima runs its two cloth programs in turn, some 25 times a frame, each dispatch over buffers of
/// its own and a list of colliders, and each was ordered behind the one before.
///
/// A pointer whose base is known but whose offset follows such a loop is one of them as well: its range is a window of the
/// address space, not what it reads.
///
/// The list is plain memory: every pointer the loop can select is one of a few, each loads from an address found the same way.
/// So the reads are kept here as roots with the way to each of them, and TryResolve gives every byte range they can reach. It
/// gives none at all when one of them cannot be followed: a pointer computed otherwise, a loop without a proven bound, a word
/// that cannot be read, or too many of them. What it gives is a superset: all arms of a branch, all rounds of a loop.
/// </remarks>
public sealed class FollowedReads
{
    // The most entries one root may have for a dispatch: beyond it the reads stay unknown.
    private const int MaxEntries = 256;
    private const int MaxRoots = 64;
    private const int MaxDepth = 4;
    private const int MaxLeaves = 64;
    private const ulong AddressMask = 0x0000_FFFF_FFFF_FFFFul;

    // The values an offset takes: listed ones, one the draw evaluates, or those of a counted loop.
    private sealed record OffsetSet(uint[]? Listed, ScalarValue? Value, DeviceAddressRangePlanner.CountedOffset? Loop)
    {
        // evaluated: what Value is for the dispatch (TryCount).
        internal uint At(ulong round, uint evaluated) => Listed is { } listed ? listed[(int)round] : Loop?.At(round) ?? evaluated;
    }

    private static bool TryCount(RuntimeValueEvaluator evaluator, OffsetSet offsets, out ulong rounds, out uint evaluated)
    {
        rounds = offsets.Listed is { } listed ? (ulong)listed.Length : 1;
        evaluated = 0;
        return (offsets.Value is not { } value || evaluator.Evaluate(value, out evaluated)) &&
            (offsets.Loop is not { } loop || loop.TryCount(evaluator, out rounds));
    }

    // Where words come from: values the draw evaluates, or consecutive words loaded through a pointer at an offset.
    private sealed record Leaf(ScalarValue[] Words, Pointers? Pointer, OffsetSet? Offsets, long Immediate);

    // The addresses one pointer can have. A program walks one list in several loops, each with an index of its own: they share
    // this, so that the list is read once for a dispatch.
    private sealed record Pointers(Leaf[] Leaves, int Index);

    // Words is two for a pointer, whose accesses reach [FirstByte, EndByte) from it at each of Offsets (null: at none), and
    // four for a V#, read whole.
    private sealed record Root(Leaf[] Leaves, int Words, long FirstByte, long EndByte, OffsetSet? Offsets);

    private readonly List<Root> _roots = [];
    private readonly List<Pointers> _pointers = [];

    private FollowedReads()
    {
    }

    public int RootCount => _roots.Count;

    /// <summary>The way to every read of the program that no planned range or bound buffer names; null when one cannot be followed.</summary>
    internal static FollowedReads? Plan(ShaderResourcePlan plan)
    {
        if (!plan.Info.UsesDeviceAddresses || plan.Info.WritesDeviceAddresses || plan.CallRecordCallees.Count != 0 ||
            plan.DeviceRecordCounts is not null || plan.DeviceBindings is not null || plan.Graph.Program.FunctionBufferAccesses.Count != 0)
        {
            return null;
        }

        var reads = new FollowedReads();
        foreach (var range in plan.DeviceAddressRanges)
        {
            if (range is { Plannable: true, Bounded: true })
            {
                continue; // Its range is what it reads.
            }

            if (range.Bounded)
            {
                if (range.EndByte <= range.FirstByte || !reads.TryAdd(plan, [range.BaseLow, range.BaseHigh], range.FirstByte, range.EndByte))
                {
                    return null;
                }

                continue;
            }

            foreach (var index in range.MemoryIndices)
            {
                var memory = plan.Memory[index];
                if (memory.Access != MemoryAccess.Read ||
                    !(memory.Kind == MemoryResourceKind.ScalarAddress || (memory.Kind == MemoryResourceKind.Global && !memory.AddressIsFull)))
                {
                    return null;
                }

                var at = (long)unchecked((int)memory.Offset);
                var bytes = Math.Max((memory.DataBits + 7) / 8, 1u) * Math.Max(memory.DataDwords, 1u);
                var offsets = plan.Accesses[index]?.Read is { Kind: ScalarValueKind.ScalarAddressWord, Operands.Length: >= 2 } read
                    ? PlanOffsets(plan, read.Operands[1])
                    : null;
                // Such a read adds 32 bits of offset to its base (DeviceAddressRangePlanner.WindowOffsetBytes): one that cannot be
                // listed stays in what is proven of it, or in the 4 GiB behind the base.
                var (low, high) = offsets is null ? DeviceAddressRangePlanner.OffsetInterval(plan, index) ?? (0, uint.MaxValue) : (0, 0);
                if (!reads.TryAdd(plan, [range.BaseLow, range.BaseHigh], at + low, at + high + bytes, offsets))
                {
                    return null;
                }
            }
        }

        var handles = new HashSet<ScalarValue>();
        for (var index = 0; index < plan.Memory.Count; index++)
        {
            var memory = plan.Memory[index];
            if (memory.PlanningOnly)
            {
                if (memory.Kind != MemoryResourceKind.ScalarAddress) return null;
                continue;
            }

            if (memory.Opcode is "ImageBvhIntersectRay" or "ImageBvh64IntersectRay" or "ImageBvh8IntersectRay")
            {
                return null;
            }

            if (!(memory.DeviceDescriptor || memory.BufferDescriptor is { Provenance: BufferDescriptorProvenance.Runtime }) ||
                plan.BufferCandidateTables.Any(candidates => candidates.MemoryIndices.Contains(index)))
            {
                continue;
            }

            if (memory.Access != MemoryAccess.Read ||
                plan.Accesses[index]?.Handle is not { Kind: ScalarValueKind.BufferHandle, Operands.Length: 4 } handle)
            {
                return null;
            }

            if (handles.Add(handle) && !reads.TryAdd(plan, handle.Operands, 0, 0))
            {
                return null;
            }
        }

        return reads._roots.Count == 0 ? null : reads;
    }

    private bool TryAdd(ShaderResourcePlan plan, ScalarValue[] words, long firstByte, long endByte, OffsetSet? offsets = null)
    {
        var leaves = new List<Leaf>();
        if (!TryFollow(plan, words, leaves, [], 0) || leaves.Count == 0)
        {
            return false;
        }

        var known = _roots.FindIndex(root => root.Words == words.Length && Same(plan, root.Leaves, leaves) &&
            (root.Offsets is { } others && offsets is { } own ? Same(plan, others, own) : ReferenceEquals(root.Offsets, offsets)));
        if (known >= 0)
        {
            var root = _roots[known];
            _roots[known] = root with { FirstByte = Math.Min(root.FirstByte, firstByte), EndByte = Math.Max(root.EndByte, endByte) };
            return true;
        }

        _roots.Add(new Root([.. leaves], words.Length, firstByte, endByte, offsets));
        return _roots.Count <= MaxRoots;
    }

    private static bool Same(ShaderResourcePlan plan, IReadOnlyList<Leaf> left, IReadOnlyList<Leaf> right)
    {
        if (left.Count != right.Count)
        {
            return false;
        }

        for (var index = 0; index < left.Count; index++)
        {
            var (a, b) = (left[index], right[index]);
            if (!ReferenceEquals(a.Pointer, b.Pointer) || a.Immediate != b.Immediate ||
                (a.Pointer is null ? !a.Words.Zip(b.Words).All(pair => SameValue(plan, pair.First, pair.Second)) : !Same(plan, a.Offsets!, b.Offsets!)))
            {
                return false;
            }
        }

        return true;
    }

    // Two loops with one start, step and limit take the same offsets, whatever runs in them.
    private static bool Same(ShaderResourcePlan plan, OffsetSet left, OffsetSet right) =>
        left.Loop is { } a && right.Loop is { } b
            ? a with { Limit = b.Limit } == b && SameValue(plan, a.Limit, b.Limit)
            : left.Value is { } value && right.Value is { } other ? SameValue(plan, value, other)
            : left.Listed is { } listed && right.Listed is { } others && listed.AsSpan().SequenceEqual(others);

    private static bool SameValue(ShaderResourcePlan plan, ScalarValue left, ScalarValue right) =>
        ReferenceEquals(left, right) || plan.Graph.Equivalent(left, right);

    // Every way the words can be made, over all arms of the phis between here and there.
    private bool TryFollow(
        ShaderResourcePlan plan, ScalarValue[] words, List<Leaf> leaves, HashSet<(ScalarValue, ScalarValue, ScalarValue?, ScalarValue?)> visited, int depth)
    {
        if (!visited.Add((words[0], words[1], words.ElementAtOrDefault(2), words.ElementAtOrDefault(3))))
        {
            return true; // Carried around a loop as it is.
        }

        if (leaves.Count == MaxLeaves || visited.Count > MaxLeaves * 4)
        {
            return false;
        }

        // The words of a path that does not run the access.
        if (words.Any(static word => word.IsUndefined))
        {
            return true;
        }

        if (words.All(word => DeviceAddressRangePlanner.IsDrawUniform(plan, word, []) &&
                plan.ValidateRuntimeValue(word, out var controlDependent) && !controlDependent))
        {
            leaves.Add(new Leaf([.. words], null, null, 0));
            return true;
        }

        if (words.FirstOrDefault(static word => word.Kind == ScalarValueKind.Phi) is { } phi)
        {
            // Phis of one block take the same arm; a word that is none holds the same value on all of them.
            if (words.Any(word => word.Kind == ScalarValueKind.Phi &&
                    (word.PhiBlock != phi.PhiBlock || !word.PhiPredecessors.AsSpan().SequenceEqual(phi.PhiPredecessors) ||
                     word.Operands.Length != phi.Operands.Length)))
            {
                return false;
            }

            for (var arm = 0; arm < phi.Operands.Length; arm++)
            {
                var taken = arm;
                if (!TryFollow(plan, [.. words.Select(word => word.Kind == ScalarValueKind.Phi ? word.Operands[taken] : word)], leaves, visited, depth))
                {
                    return false;
                }
            }

            return true;
        }

        if (depth == MaxDepth || !TryReadLoad(plan, words, out var pointer, out var offset, out var immediate) ||
            PlanOffsets(plan, offset) is not { } offsets)
        {
            return false;
        }

        var pointers = new List<Leaf>();
        if (!TryFollow(plan, pointer.Operands, pointers, [], depth + 1) || pointers.Count == 0)
        {
            return false;
        }

        var set = _pointers.Find(known => Same(plan, known.Leaves, pointers));
        if (set is null)
        {
            _pointers.Add(set = new Pointers([.. pointers], _pointers.Count));
        }

        leaves.Add(new Leaf([.. words], set, offsets, immediate));
        return true;
    }

    // Consecutive dwords of one load through a pointer.
    private static bool TryReadLoad(ShaderResourcePlan plan, ScalarValue[] words, out ScalarValue pointer, out ScalarValue offset, out long immediate)
    {
        pointer = offset = null!;
        immediate = 0;
        for (var word = 0; word < words.Length; word++)
        {
            if (words[word] is not { Kind: ScalarValueKind.ScalarAddressWord } read || (uint)read.MemoryIndex >= (uint)plan.Memory.Count ||
                read.Operands[0] is not { Kind: ScalarValueKind.AddressHandle, Operands.Length: 2 } handle ||
                plan.Memory[read.MemoryIndex] is not { Kind: MemoryResourceKind.ScalarAddress, DataBits: 32, DataDwords: 1 } memory)
            {
                return false;
            }

            var at = (long)unchecked((int)memory.Offset);
            if (word == 0)
            {
                (pointer, offset, immediate) = (handle, read.Operands[1], at);
            }
            else if (at != immediate + (word * sizeof(uint)) || !plan.Graph.Equivalent(pointer, handle) || !plan.Graph.Equivalent(offset, read.Operands[1]))
            {
                return false;
            }
        }

        return true;
    }

    private static OffsetSet? PlanOffsets(ShaderResourcePlan plan, ScalarValue offset)
    {
        if (DeviceAddressRangePlanner.IsDrawUniform(plan, offset, []) && plan.ValidateRuntimeValue(offset, out var controlDependent) && !controlDependent)
        {
            return new OffsetSet(null, offset, null);
        }

        var values = new HashSet<uint>();
        if (DeviceAddressRangePlanner.TryEnumerateValues(offset, values, [], plan.Graph) && values.Count != 0)
        {
            return new OffsetSet([.. values.Order()], null, null);
        }

        return DeviceAddressRangePlanner.TryPlanCountedOffset(plan, offset, out var loop, out _) ? new OffsetSet(null, null, loop) : null;
    }

    /// <summary>
    /// Adds every byte range the program's unplaced reads can reach for these inputs, merged. False, and nothing added, when a
    /// word on the way cannot be read. The reader decides which memory may be read: one that refuses words the GPU has yet to
    /// write makes the answer hold for the dispatch recorded next.
    /// </summary>
    public bool TryResolve(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, List<GuestSpan> reads)
    {
        using var scratch = RuntimeEvaluationScratch.Rent();
        var evaluator = new RuntimeValueEvaluator(scratch, plan, inputs);
        var found = _found ??= [];
        found.Clear();
        var entries = _entries ??= [];
        var addresses = _addresses ??= [];
        while (addresses.Count < _pointers.Count) addresses.Add([]);
        foreach (var known in addresses) known.Clear();
        foreach (var root in _roots)
        {
            entries.Clear();
            foreach (var leaf in root.Leaves)
            {
                if (!TryEvaluate(evaluator, leaf, root.Words, entries, addresses))
                {
                    return false;
                }
            }

            var single = 0u;
            var rounds = 1ul;
            if (root.Offsets is { } offsets && !TryCount(evaluator, offsets, out rounds, out single))
            {
                return false;
            }

            for (var at = 0; at < entries.Count; at += root.Words)
            {
                if (root.Words == 4)
                {
                    if (DeviceAddressRangePlanner.TryDescriptorSpan(entries[at], entries[at + 1], entries[at + 2], entries[at + 3], out var buffer))
                    {
                        found.Add(buffer);
                    }
                    else if (buffer.Address != 0 && buffer.Size != 0)
                    {
                        return false; // It runs past the end of the address space.
                    }

                    continue;
                }

                var address = ((entries[at + 1] << 32) | (uint)entries[at]) & AddressMask;
                if ((address & ~3ul) == 0)
                {
                    continue; // A null pointer: the path that reads through it does not run.
                }

                for (var round = 0ul; round < rounds; round++)
                {
                    var start = unchecked(address + (root.Offsets?.At(round, single) ?? 0) + (ulong)root.FirstByte) & AddressMask;
                    var size = (ulong)(root.EndByte - root.FirstByte) + (start & 3);
                    start &= ~3ul;
                    found.Add(new GuestSpan(start, Math.Min(size, AddressMask + 1 - start)));
                }
            }
        }

        Merge(found, reads);
        return true;
    }

    [ThreadStatic]
    private static List<GuestSpan>? _found;

    [ThreadStatic]
    private static List<ulong>? _entries;

    // The addresses each of _pointers was found to have, two words each; empty until it is asked for.
    [ThreadStatic]
    private static List<List<ulong>>? _addresses;

    private static bool TryEvaluate(RuntimeValueEvaluator evaluator, Leaf leaf, int count, List<ulong> entries, List<List<ulong>> addresses)
    {
        if (leaf.Pointer is null)
        {
            foreach (var word in leaf.Words)
            {
                if (!evaluator.EvaluateWide(word, out var value)) return false;
                entries.Add(value);
            }

            return true;
        }

        var pointers = addresses[leaf.Pointer.Index];
        if (pointers.Count == 0)
        {
            foreach (var source in leaf.Pointer.Leaves)
            {
                if (!TryEvaluate(evaluator, source, 2, pointers, addresses)) return false;
            }
        }

        var offsets = leaf.Offsets!;
        if (!TryCount(evaluator, offsets, out var rounds, out var single))
        {
            return false;
        }

        if (rounds * (ulong)(pointers.Count / 2) + (ulong)(entries.Count / count) > MaxEntries)
        {
            return false;
        }

        for (var pointer = 0; pointer < pointers.Count; pointer += 2)
        {
            for (var round = 0ul; round < rounds; round++)
            {
                var offset = offsets.At(round, single);
                for (var word = 0; word < count; word++)
                {
                    if (!evaluator.ReadRawWord(ScalarValueKind.ScalarAddressWord, pointers[pointer], pointers[pointer + 1], offset, 0,
                            leaf.Immediate + (word * sizeof(uint)), false, out var value, leaf.Words[word]))
                    {
                        return false;
                    }

                    entries.Add(value);
                }
            }
        }

        return true;
    }

    private static void Merge(List<GuestSpan> found, List<GuestSpan> reads)
    {
        found.Sort(static (left, right) => left.Address.CompareTo(right.Address));
        var first = reads.Count;
        foreach (var span in found)
        {
            if (reads.Count > first && reads[^1] is var last && span.Address <= last.Address + last.Size)
            {
                reads[^1] = last with { Size = Math.Max(last.Size, span.Address + span.Size - last.Address) };
            }
            else
            {
                reads.Add(span);
            }
        }
    }
}
