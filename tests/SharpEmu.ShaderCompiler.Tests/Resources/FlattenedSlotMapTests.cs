// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

public sealed class FlattenedSlotMapTests
{
    [Fact]
    public void ItAnswersAsADictionaryOfTheSameEntries()
    {
        List<(int MemoryIndex, uint Slot)> entries = [(7, 3), (0, 0), (12, 3), (5, 40)];
        var expected = entries.ToDictionary(static entry => entry.MemoryIndex, static entry => entry.Slot);
        var map = FlattenedSlotMap.Create(entries);

        Assert.Equal(expected.Count, map.Count);
        for (var index = -2; index < 16; index++)
        {
            Assert.Equal(expected.TryGetValue(index, out var slot), map.TryGetValue(index, out var found));
            Assert.Equal(slot, found);
            Assert.Equal(expected.ContainsKey(index), map.ContainsKey(index));
        }

        Assert.Equal(expected.OrderBy(static entry => entry.Key), map);
        Assert.Equal([0, 5, 7, 12], map.Keys);
        Assert.Equal([0u, 40u, 3u, 3u], map.Values);
        Assert.Equal(40u, map[5]);
        Assert.Throws<KeyNotFoundException>(() => map[6]);
        Assert.Throws<KeyNotFoundException>(() => map[-1]);
    }

    [Fact]
    public void NoEntriesShareOneMap()
    {
        Assert.Same(FlattenedSlotMap.Empty, FlattenedSlotMap.Create([]));
        Assert.Empty(FlattenedSlotMap.Empty);
        Assert.False(FlattenedSlotMap.Empty.TryGetValue(0, out _));
    }

    [Fact]
    public void AnIndexCannotBeGivenTwice() =>
        Assert.Throws<ArgumentException>(() => FlattenedSlotMap.Create([(4, 1), (4, 2)]));
}
