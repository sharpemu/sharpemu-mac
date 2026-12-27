// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>MSL sources that wait outside the heap (MetalSourceSpill).</summary>
public sealed class MetalSourceSpillTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("sharpemu-spill-").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private static byte[] Bytes(int seed, int length)
    {
        var bytes = new byte[length];
        new Random(seed).NextBytes(bytes);
        return bytes;
    }

    [Fact]
    public void SourcesPutBySeveralThreadsComeBackWholeAndLeaveNoFile()
    {
        using var spill = new MetalSourceSpill(_folder);
        var places = new MetalSourceSpill.Place[64];
        Parallel.For(0, places.Length, index => places[index] = spill.Put(Bytes(index, 1000 + (index * 37)))!.Value);

        Assert.Empty(Directory.GetFileSystemEntries(_folder));
        Assert.Equal(0, spill.KeptBytes);
        Assert.Equal(places.Sum(static place => (long)place.Length), spill.FileBytes);
        Parallel.For(0, places.Length, index => Assert.Equal(Bytes(index, 1000 + (index * 37)), spill.Read(places[index])));
    }

    [Fact]
    public void TheFileStartsOverOnceNothingIsLeftInIt()
    {
        using var spill = new MetalSourceSpill(_folder);
        var first = spill.Put(Bytes(1, 500))!.Value;
        var second = spill.Put(Bytes(2, 500))!.Value;
        spill.Release(first);
        Assert.Equal(1000, spill.FileBytes);
        Assert.Equal(Bytes(2, 500), spill.Read(second));

        spill.Release(second);
        Assert.Equal(0, spill.FileBytes);
        var third = spill.Put(Bytes(3, 700))!.Value;
        Assert.Equal(0, third.Offset);
        Assert.Equal(Bytes(3, 700), spill.Read(third));
    }

    [Fact]
    public void PastTheLimitThereIsNoRoom()
    {
        using var spill = new MetalSourceSpill(_folder, limit: 1000);
        var first = spill.Put(Bytes(1, 900))!.Value;
        Assert.Null(spill.Put(Bytes(2, 200)));
        spill.Release(first);
        Assert.NotNull(spill.Put(Bytes(2, 200)));
    }

    [Fact]
    public void WithoutAFileTheyStayInMemory()
    {
        using var spill = new MetalSourceSpill(Path.Combine(_folder, "missing"));
        var place = spill.Put(Bytes(1, 300))!.Value;
        Assert.Equal(300, spill.KeptBytes);
        Assert.Equal(Bytes(1, 300), spill.Read(place));
        spill.Release(place);
        Assert.Equal(0, spill.KeptBytes);
    }
}
