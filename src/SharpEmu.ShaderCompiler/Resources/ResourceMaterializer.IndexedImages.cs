// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.ShaderCompiler.Resources;

public static partial class ResourceMaterializer
{
    // Reserve the planner's bounded candidate slots when the device can bind them independently.
    // The guest key map stays compact. The module reads its location and length from the draw.
    // Returns source as it is, or the scratch's Indexed object with the reserved slots.
    private static ResourceSpecialization IndexSampledTables(ShaderResourcePlan plan, ResourceSpecialization source,
        MaterializedSnapshot? snapshot, SpecializationScratch scratch)
    {
        var info = plan.Info;
        if (!info.NonUniformImageIndexing || plan.ImageLimits.Resources == 0 ||
            plan.IndirectImages.Count == 0 || source.BufferCandidateTables.Count != 0 || source.Images.Count < info.Images.Count)
            return source;

        // Graphics stages share the set budget. Retain their actual slots and read the map offset and length per draw.
        var graphics = plan.Stage != ShaderStage.Compute;
        var graphicsCandidates = ClearedCandidateCounts(scratch, graphics ? info.Images.Count : 0);
        if (graphics)
        {
            for (var i = info.Images.Count; i < source.Images.Count; i++)
            {
                var root = source.Images[i].IndirectRoot;
                if (root >= graphicsCandidates.Length) return source;
                graphicsCandidates[(int)root]++;
            }
        }
        var roots = scratch.Roots;
        roots.Clear();
        var size = info.Images.Count;
        for (var i = 0; i < info.Images.Count; i++)
        {
            var image = info.Images[i];
            if (plan.DescriptorSources[(int)image.Source].IndirectImage is not { } selector) continue;
            if (image.ResourceClass != ImageResourceClass.Sampled || RecordsMipStatistics(plan, image.ResourceClass, source.Images[i].BindlessSlot) ||
                (source.Images[i].IndirectMappingOffset & DescriptorConstants.IndirectMapPointer) != 0)
                return source;
            var capacity = selector.SharedSelector ? MaxSharedCandidates + 1 : ShaderResourceInfo.MaxIndirectImageCandidates;
            if (selector.DirectCandidates is { } candidates) capacity = Math.Min(capacity, candidates.Count);
            if (graphics) capacity = 1 + graphicsCandidates[i];
            else if (capacity < 2) return source;
            roots.Add((i, capacity));
            size += capacity - 1;
        }
        if (roots.Count == 0) return source;
        if (size > plan.ImageLimits.Resources || (ulong)size > plan.ImageLimits.SampledImages + (ulong)plan.ImageLimits.StorageImages)
            return source;

        var result = scratch.Indexed;
        result.FillFrom(source, info.Images.Count, size);
        result.ImageDescriptorGroups.Clear();
        var words = snapshot == null ? null : new uint[size][];
        var original = snapshot?.FlattenedTable;
        var prefix = plan.FlattenedTableReservedCount;
        var table = original == null ? null : new uint[original.Length + roots.Count + 3];
        if (snapshot != null)
        {
            Array.Copy(snapshot.Images, words!, info.Images.Count);
            Array.Copy(original!, table!, prefix);
            Array.Copy(original!, prefix, table!, prefix + roots.Count, original!.Length - prefix);
        }

        var mappedCandidates = 0;
        for (var r = 0; r < roots.Count; r++)
        {
            var (root, capacity) = roots[r];
            var oldRoot = source.Images[root];
            var shape = oldRoot with { IndirectRoot = (uint)root, IndirectMappingOffset = 0, IndirectSearchIterations = 0 };
            result.Images[root] = shape with
            {
                IndirectMappingOffset = DescriptorConstants.IndirectMapPointer | (uint)(prefix + r),
                IndirectSearchIterations = 1,
            };

            // Keep the missing key at slot zero. Place other typed views at the end so their positions
            // do not move when the number of descriptors matching the root changes.
            var candidates = scratch.Candidates;
            candidates.Clear();
            var others = 0;
            for (var i = info.Images.Count; i < source.Images.Count; i++)
            {
                if (source.Images[i].IndirectRoot != root) continue;
                candidates.Add(i);
                if (source.Images[i] != shape) others++;
            }

            if (candidates.Count >= capacity) return source;
            mappedCandidates += candidates.Count;
            var start = result.Images.Count;
            var next = 1;
            var other = capacity - others;
            var slots = scratch.Slots;
            CollectionsMarshal.SetCount(slots, candidates.Count + 1);
            slots[0] = 0;
            for (var i = 1; i < capacity; i++)
            {
                result.Images.Add(shape);
                if (words != null) words[start + i - 1] = EmptyImageWords;
            }
            for (var i = 0; i < candidates.Count; i++)
            {
                var index = candidates[i];
                var item = source.Images[index];
                var slot = item == shape ? next++ : other++;
                slots[i + 1] = slot;
                result.Images[start + slot - 1] = item;
                if (words != null) words[start + slot - 1] = snapshot!.Images[index];
            }

            if (table == null) continue;
            var offset = table.Length - 3;
            if (oldRoot.IndirectRoot == root)
            {
                offset = checked((int)oldRoot.IndirectMappingOffset + roots.Count);
                var count = table[offset];
                for (var i = 0; i < count; i++)
                {
                    ref var slot = ref table[offset + 2 + 2 * i];
                    slot = (uint)slots[(int)slot];
                }
            }
            table[prefix + r] = (uint)offset;
        }

        if (mappedCandidates != source.Images.Count - info.Images.Count || !plan.ImageLimits.FitsMaterialized(plan, result)) return source;
        if (snapshot != null)
        {
            snapshot.Images = words!;
            snapshot.FlattenedTable = table!;
        }
        return result;
    }
}
