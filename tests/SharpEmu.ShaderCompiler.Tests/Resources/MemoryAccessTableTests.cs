// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

public sealed class MemoryAccessTableTests
{
    private static MemoryAccessInfo Entry(uint pc, uint component = 0) => new() { Pc = pc, ComponentIndex = component };

    // One table filled in program order (binary search) and one that starts with a late entry (dictionary).
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EveryEntryIsFoundAndNothingElse(bool unordered)
    {
        var table = new MemoryAccessTable();
        if (unordered) table.Add(Entry(0x1000));
        (uint Pc, uint Component)[] keys = [.. from pc in Enumerable.Range(1, 9) from component in Enumerable.Range(0, pc % 4 + 1)
                                               select ((uint)pc * 8, (uint)component)];
        var indices = keys.Select(key => table.Add(Entry(key.Pc, key.Component))).ToArray();

        for (var i = 0; i < keys.Length; i++)
        {
            Assert.True(table.TryGetIndex(keys[i].Pc, keys[i].Component, out var index));
            Assert.Equal(indices[i], index);
            Assert.Same(table[indices[i]], table.Find(keys[i].Pc, keys[i].Component));
        }

        Assert.Equal(unordered, table.TryGetIndex(0x1000, 0, out _));
        foreach (var (pc, component) in new[] { (0u, 0u), (4u, 0u), (8u, 2u), (12u, 0u), (72u, 2u), (80u, 0u), (uint.MaxValue, uint.MaxValue) })
        {
            Assert.False(table.TryGetIndex(pc, component, out _));
            Assert.Null(table.Find(pc, component));
        }

        Assert.False(new MemoryAccessTable().TryGetIndex(0, 0, out _));
    }

    [Fact]
    public void AnEntryAddedAgainReplacesTheEarlierOne()
    {
        var table = new MemoryAccessTable();
        table.Add(Entry(4));
        table.Add(Entry(8));
        var last = table.Add(Entry(8));

        Assert.True(table.TryGetIndex(8, 0, out var index));
        Assert.Equal(last, index);
        Assert.True(table.TryGetIndex(4, 0, out index));
        Assert.Equal(0, index);
    }

    // A large game's programs have 1.3 million accesses, one per dword of a scalar load.
    [Fact]
    public void AnAccessTakesAtMost64Bytes()
    {
        Entry(0);
        var before = GC.GetAllocatedBytesForCurrentThread();
        var entry = Entry(4);
        var bytes = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.InRange(bytes, 1, 64);
        GC.KeepAlive(entry);
    }

    [Fact]
    public void ANumberThatDoesNotFitItsFieldThrows()
    {
        Assert.Equal(255u, new MemoryAccessInfo { DataDwords = 255 }.DataDwords);
        Assert.Throws<OverflowException>(() => new MemoryAccessInfo { DataDwords = 256 });
        Assert.Throws<OverflowException>(() => new MemoryAccessInfo { ComponentIndex = 256 });
        Assert.Throws<OverflowException>(() => new MemoryAccessInfo { DataFormat = 256 });
    }

    // They share one word.
    [Fact]
    public void EachFactOfAnAccessIsItsOwn()
    {
        var facts = typeof(MemoryAccessInfo).GetProperties().Where(property => property.SetMethod is not null &&
            (property.PropertyType == typeof(bool) || property.PropertyType.IsEnum)).ToArray();
        Assert.Equal(18, facts.Count(property => property.PropertyType == typeof(bool)));
        foreach (var fact in facts)
        {
            object[] values = fact.PropertyType == typeof(bool) ? [true, false] : [.. Enum.GetValues(fact.PropertyType).Cast<object>().Reverse()];
            var entry = new MemoryAccessInfo { ImageClass = ImageResourceClass.Sampled, AddressSpace = FlatAddressSpace.Shared };
            var before = facts.ToDictionary(static other => other, other => other.GetValue(entry));
            foreach (var value in values)
            {
                fact.SetValue(entry, value);
                Assert.Equal(value, fact.GetValue(entry));
                Assert.All(facts.Where(other => other != fact), other => Assert.Equal(before[other], other.GetValue(entry)));
            }
        }
    }

    [Fact]
    public void AProgramsTableListsAScalarLoadByDword()
    {
        var table = MemoryAccessTable.Build(Program(ScalarLoad(0, 0, 4, 4), BufferLoad(8, 4), EndProgram(16)));

        Assert.Equal(5, table.Count);
        for (uint component = 0; component < 4; component++) Assert.Equal(component, table.Find(0, component)?.ComponentIndex);
        Assert.Equal(MemoryResourceKind.Buffer, table.Find(8)?.Kind);
        Assert.Null(table.Find(0, 4));
    }
}
