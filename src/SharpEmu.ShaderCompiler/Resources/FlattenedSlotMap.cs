// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections;
using System.Diagnostics.CodeAnalysis;

namespace SharpEmu.ShaderCompiler.Resources;

/// <summary>
/// The flattened table's slot of each memory index that reads from it, one word for every index up to the last such one.
/// Every plan and every compiled shader keeps this map, and most of a program's memory reads are in it: a dictionary took
/// four times the room. It does not change, so a plan's requests share the plan's own.
/// </summary>
internal sealed class FlattenedSlotMap : IReadOnlyDictionary<int, uint>
{
    private const uint None = uint.MaxValue;

    public static FlattenedSlotMap Empty { get; } = new([], 0);

    private readonly uint[] _slots;

    private FlattenedSlotMap(uint[] slots, int count)
    {
        _slots = slots;
        Count = count;
    }

    /// <summary>A memory index twice is an error, as it is for a dictionary.</summary>
    public static FlattenedSlotMap Create(List<(int MemoryIndex, uint Slot)> entries)
    {
        if (entries.Count == 0)
        {
            return Empty;
        }

        var last = 0;
        foreach (var (memoryIndex, _) in entries)
        {
            last = Math.Max(last, memoryIndex);
        }

        var slots = new uint[last + 1];
        Array.Fill(slots, None);
        foreach (var (memoryIndex, slot) in entries)
        {
            if (slots[memoryIndex] != None || slot == None)
            {
                throw new ArgumentException($"Memory index {memoryIndex} cannot take slot {slot}: it has {slots[memoryIndex]}.", nameof(entries));
            }

            slots[memoryIndex] = slot;
        }

        return new FlattenedSlotMap(slots, entries.Count);
    }

    public int Count { get; }

    public uint this[int key] => TryGetValue(key, out var slot) ? slot : throw new KeyNotFoundException($"Memory index {key} has no flattened slot.");

    public IEnumerable<int> Keys => this.Select(static entry => entry.Key);

    public IEnumerable<uint> Values => this.Select(static entry => entry.Value);

    public bool ContainsKey(int key) => TryGetValue(key, out _);

    public bool TryGetValue(int key, [MaybeNullWhen(false)] out uint value)
    {
        var slot = (uint)key < (uint)_slots.Length ? _slots[key] : None;
        value = slot == None ? 0 : slot;
        return slot != None;
    }

    /// <summary>In the order of the memory indices.</summary>
    public IEnumerator<KeyValuePair<int, uint>> GetEnumerator()
    {
        for (var index = 0; index < _slots.Length; index++)
        {
            if (_slots[index] != None)
            {
                yield return new KeyValuePair<int, uint>(index, _slots[index]);
            }
        }
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
}
