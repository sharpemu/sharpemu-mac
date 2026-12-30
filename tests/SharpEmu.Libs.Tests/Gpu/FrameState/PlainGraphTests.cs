// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.FrameState;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.FrameState;

/// <summary>Plain state written and read by name (docs/macos/frame-replay.md): the same graph, or a refusal.</summary>
public sealed class PlainGraphTests
{
    private struct Pair
    {
        public uint First;
        public ulong Second;
    }

    private struct Named
    {
        public string Text;
        public int? Number;
    }

    private sealed class Part
    {
        public int Value;
        public Part? Next { get; set; }
    }

    private sealed class Owner
    {
        public readonly uint[] Words = [1, 2, 3];
        public Pair[] Pairs = [];
        public Part? One;
        public Part? Same;
        public Dictionary<ulong, List<Pair>> Lists = [];
        public SortedDictionary<int, string> Sorted = [];
        public HashSet<(int, byte)> Set = [];
        public Named Mixed;
        public ulong Property { get; private set; } = 7;
        public object? Anything;
        public Action? Work;

        public void SetProperty(ulong value) => Property = value;
    }

    private static readonly string[] All = ["Words", "Pairs", "One", "Same", "Lists", "Sorted", "Set", "Mixed", "Property"];

    private static Owner Copy(Owner from, params string[] names)
    {
        var bytes = new MemoryStream();
        new PlainGraph().WriteNamed(new BinaryWriter(bytes), from, names);
        bytes.Position = 0;
        var to = new Owner();
        var graph = new PlainGraph();
        graph.ReadNamed(new BinaryReader(bytes), to, names);
        Assert.Equal(bytes.Length, bytes.Position);
        Assert.Empty(graph.Notes);
        return to;
    }

    [Fact]
    public void AGraphComesBackAsItWas()
    {
        var from = new Owner
        {
            Pairs = [new Pair { First = 1, Second = ulong.MaxValue }, new Pair { First = 2 }],
            One = new Part { Value = 5 },
            Lists = { [9] = [new Pair { First = 3, Second = 4 }], [10] = [] },
            Sorted = { [2] = "two", [1] = "one" },
            Set = { (1, 2), (3, 4) },
            Mixed = new Named { Text = "text", Number = 11 },
        };
        from.Words[1] = 0xFFFF_FFFF;
        from.One.Next = from.One;
        from.Same = from.One;
        from.SetProperty(99);

        var to = Copy(from, All);

        Assert.Equal(from.Words, to.Words);
        Assert.Equal(from.Pairs, to.Pairs);
        Assert.Equal(5, to.One!.Value);
        // One object stays one object.
        Assert.Same(to.One, to.Same);
        Assert.Same(to.One, to.One.Next);
        Assert.Equal(from.Lists[9], to.Lists[9]);
        Assert.Empty(to.Lists[10]);
        Assert.Equal(from.Sorted, to.Sorted);
        Assert.Equal(from.Set, to.Set);
        Assert.Equal(("text", (int?)11), (to.Mixed.Text, to.Mixed.Number));
        Assert.Equal(99UL, to.Property);
    }

    [Fact]
    public void WhatIsNoPlainStateIsRefused()
    {
        Assert.Throws<NotSupportedException>(() => Copy(new Owner { Work = static () => { } }, "Work"));
        Assert.Throws<NotSupportedException>(() => Copy(new Owner { Anything = new Part() }, "Anything"));
        Assert.Throws<MissingFieldException>(() => Copy(new Owner(), "NotThere"));
    }

    [Fact]
    public void AFieldTheReaderDoesNotHaveIsRefusedAndOneTheRecordingLacksIsReported()
    {
        var bytes = new MemoryStream();
        new PlainGraph().WriteNamed(new BinaryWriter(bytes), new Part { Value = 3 }, ["Value"]);
        bytes.Position = 0;
        Assert.Contains("Record again", Assert.Throws<InvalidDataException>(
            () => new PlainGraph().ReadNamed(new BinaryReader(bytes), new Owner(), ["Words"])).Message);

        bytes.Position = 0;
        var graph = new PlainGraph();
        var part = new Part();
        graph.ReadNamed(new BinaryReader(bytes), part, ["Value", "Next"]);
        Assert.Equal(3, part.Value);
        Assert.Contains("Part.Next", Assert.Single(graph.Notes));
    }

    private struct Wide
    {
        public ulong Second;
        public uint First;
        public uint Later;
    }

    // Wide as an earlier build had it: the test gives its name in the recording the letters of the newer one.
    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    private struct Slim
    {
        public ulong Second;
        public uint First;
    }

    private sealed class Before
    {
        public Slim Value;
        public Dictionary<ulong, int> Map = [];
    }

    private sealed class After
    {
        public Wide Value;
        public Dictionary<ulong, long> Map = [];
    }

    // A recording is kept for months; the build that plays it has other fields by then.
    [Fact]
    public void AnOlderLayoutIsReadOnlyWhereItIsNamed()
    {
        var bytes = new MemoryStream();
        new PlainGraph().WriteNamed(new BinaryWriter(bytes), new Before { Value = new Slim { First = 1, Second = 2 }, Map = { [3] = 4 } }, ["Value"]);
        var name = bytes.GetBuffer().AsSpan().IndexOf("+Slim"u8);
        "+Wide"u8.CopyTo(bytes.GetBuffer().AsSpan(name));
        var map = new MemoryStream();
        new PlainGraph().WriteNamed(new BinaryWriter(map), new Before { Map = { [3] = 4 } }, ["Map"]);

        bytes.Position = map.Position = 0;
        Assert.Throws<InvalidDataException>(() => new PlainGraph().ReadNamed(new BinaryReader(bytes), new After(), ["Value"]));
        Assert.Throws<InvalidDataException>(() => new PlainGraph().ReadNamed(new BinaryReader(map), new After(), ["Map"]));

        bytes.Position = map.Position = 0;
        var to = new After { Value = new Wide { Later = 9 } };
        new PlainGraph().AllowShorter<Wide>(12).ReadNamed(new BinaryReader(bytes), to, ["Value"]);
        new PlainGraph().AllowFormer<Dictionary<ulong, int>, Dictionary<ulong, long>>(static was => was.ToDictionary(static e => e.Key, static e => (long)e.Value))
            .ReadNamed(new BinaryReader(map), to, ["Map"]);
        Assert.Equal((1u, 2UL, 0u), (to.Value.First, to.Value.Second, to.Value.Later));
        Assert.Equal(4L, Assert.Single(to.Map).Value);
    }
}
