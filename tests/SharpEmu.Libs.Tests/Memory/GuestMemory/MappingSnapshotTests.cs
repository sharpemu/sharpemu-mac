// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using SharpEmu.HLE.Host;
using Xunit;
using static SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport;

namespace SharpEmu.Libs.Tests.Memory.GuestMemory;

/// <summary>
/// What the GPU worker's mapping stamp relies on (MetalRenderHost.MappingStamp.cs), asked of the real guest memory: it
/// keeps answers about a range for as long as <see cref="IGuestBackedSpace.BackingAliasSnapshot"/> is the same object.
/// A seeded walk maps, unmaps and protects pieces of a small arena and checks after every step.
/// </summary>
[Collection(GuestMemoryStateCollection.Name)]
public sealed class MappingSnapshotTests
{
    private const int Pieces = 12;
    private const int Steps = 1500;

    private enum Step
    {
        Map,
        Unmap,
        Protect,
    }

    private readonly record struct Probe(ulong Address, ulong Size);

    private readonly record struct Answer(bool Resolved, ulong Alias, bool Readable);

    [Theory]
    [InlineData(1)]
    [InlineData(0x5EED)]
    [InlineData(20261230)]
    public void SnapshotStandsForTheAnswersUntilTheMappingChanges(int seed)
    {
        if (!Supported) return;
        var host = HostViewMemory.Create();
        var piece = Math.Max(host.Granularity, 0x4000UL);
        // Every piece has two places in the backing of its own: neighbours that took the same kind are one run of the
        // backing and resolve across their edge, neighbours that did not are readable but have no single alias.
        using var memory = new PhysicalVirtualMemory(viewHost: host, backingBytes: Math.Max(BackingSize, 2 * Pieces * piece));
        Assert.True(memory.TryHoldRangeAtOrAbove(0x2_0000_0000, Pieces * piece, host.Granularity, out var arena));

        var probes = Probes(arena, piece);
        var random = new System.Random(seed);
        var mapped = new bool[Pieces];
        var snapshot = memory.BackingAliasSnapshot;
        Assert.NotNull(snapshot);
        var seen = new List<object> { snapshot };
        var answers = Ask(memory, probes);
        var done = new int[3];
        var resolved = 0;
        var unresolved = 0;
        var scattered = 0;

        for (var step = 0; step < Steps; step++)
        {
            var kind = (Step)random.Next(3);
            var first = random.Next(Pieces);
            var count = random.Next(1, Math.Min(4, Pieces - first) + 1);
            var address = arena + (ulong)first * piece;
            var size = (ulong)count * piece;
            var free = Enumerable.Range(first, count).All(index => !mapped[index]);
            var whole = Enumerable.Range(first, count).All(index => mapped[index]);
            var context = $"seed={seed} step={step} {kind} pieces=[{first},{first + count})";
            var succeeded = false;

            switch (kind)
            {
                case Step.Map:
                    var offset = (ulong)(first + random.Next(2) * Pieces) * piece;
                    succeeded = memory.TryMapBacked(address, size, offset, GuestPageProtection.Read | GuestPageProtection.Write, out var failure);
                    Assert.True(succeeded == free, $"{context}: map returned {succeeded} ({failure})");
                    if (succeeded) Array.Fill(mapped, true, first, count);
                    break;
                case Step.Unmap:
                    succeeded = memory.TryUnmapBacked(address, size);
                    Assert.True(succeeded == whole, $"{context}: unmap returned {succeeded}");
                    if (succeeded) Array.Fill(mapped, false, first, count);
                    break;
                default:
                    var protection = random.Next(3) switch
                    {
                        0 => GuestPageProtection.None,
                        1 => GuestPageProtection.Read,
                        _ => GuestPageProtection.Read | GuestPageProtection.Write,
                    };
                    succeeded = memory.TryProtect(address, size, protection);
                    context += $" {protection}";
                    if (whole) Assert.True(succeeded, $"{context}: protect of a mapped range failed");
                    break;
            }

            if (succeeded) done[(int)kind]++;

            var now = memory.BackingAliasSnapshot;
            Assert.NotNull(now);
            var next = Ask(memory, probes);
            var same = ReferenceEquals(now, snapshot);

            // 1. The same object gives the same answers.
            if (same) AssertSameAnswers(answers, next, probes, arena, $"{context}: same snapshot");

            // 2. A map or unmap publishes a new object, and a replaced object never comes back.
            if (kind != Step.Protect && succeeded) Assert.False(same, $"{context}: no new snapshot was published");
            if (!same)
            {
                Assert.False(seen.Exists(old => ReferenceEquals(old, now)), $"{context}: a replaced snapshot was published again");
                seen.Add(now);
            }

            // 3. What resolves is readable.
            for (var index = 0; index < probes.Count; index++)
            {
                if (next[index].Resolved)
                {
                    Assert.True(next[index].Readable, $"{context}: resolved but not readable: {Name(probes[index], arena)}");
                    resolved++;
                }
                else
                {
                    unresolved++;
                    if (next[index].Readable) scattered++;
                }
            }

            // 4. Protection is part of neither answer and publishes nothing. If this fails, revisit the mapping stamp.
            if (kind == Step.Protect)
            {
                Assert.True(same, $"{context}: a protection change published a new snapshot");
                AssertSameAnswers(answers, next, probes, arena, $"{context}: protection change");
            }

            snapshot = now;
            answers = next;
        }

        // The walk reached what it is about.
        Assert.All(done, count => Assert.True(count > Steps / 20, $"seed={seed}: a kind of step succeeded {count} times"));
        Assert.True(resolved > Steps, $"seed={seed}: resolved {resolved}");
        Assert.True(unresolved > Steps, $"seed={seed}: unresolved {unresolved}");
        Assert.True(scattered > 0, $"seed={seed}: no range was readable without one alias");
    }

    // Inside one piece, across each edge (two views, one view, or a hole on either side), exactly one piece, longer runs
    // that may hold a hole or start in one, and the whole arena.
    private static List<Probe> Probes(ulong arena, ulong piece)
    {
        var probes = new List<Probe>();
        for (var index = 0; index < Pieces; index++)
        {
            var start = arena + (ulong)index * piece;
            probes.Add(new Probe(start + 0x100, 0x200));
            probes.Add(new Probe(start, piece));
            if (index + 1 < Pieces)
            {
                probes.Add(new Probe(start + piece - 0x80, 0x100));
                probes.Add(new Probe(start, 2 * piece));
            }

            if (index + 4 <= Pieces) probes.Add(new Probe(start + 0x40, 3 * piece));
        }

        probes.Add(new Probe(arena, Pieces * piece));
        return probes;
    }

    private static Answer[] Ask(PhysicalVirtualMemory memory, List<Probe> probes)
    {
        var answers = new Answer[probes.Count];
        for (var index = 0; index < answers.Length; index++)
        {
            var (address, size) = probes[index];
            var resolved = memory.TryResolveBackingAliasSpan(address, size, out var alias);
            answers[index] = new Answer(resolved, alias, memory.CanRead(address, size));
        }

        return answers;
    }

    private static void AssertSameAnswers(Answer[] before, Answer[] after, List<Probe> probes, ulong arena, string context)
    {
        for (var index = 0; index < probes.Count; index++)
        {
            Assert.True(before[index] == after[index],
                $"{context}: {Name(probes[index], arena)} answered {before[index]}, now {after[index]}");
        }
    }

    private static string Name(Probe probe, ulong arena) => $"probe arena+0x{probe.Address - arena:X} size=0x{probe.Size:X}";
}
