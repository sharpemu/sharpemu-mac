// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// What each recorded compute came to, kept for the next start (ComputePrewarmIndex).
[Collection(TranslationDiskCacheCollection.Name)]
public sealed class ComputePrewarmIndexTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "SharpEmuTests", Guid.NewGuid().ToString("N"));

    public ComputePrewarmIndexTests() => Directory.CreateDirectory(_directory);

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    private string File_ => Path.Combine(_directory, ShaderPrewarmList.Stem + ComputePrewarmIndex.FileSuffix);

    internal static ComputePrewarmRecord Record(ulong hash, uint pushDataCursor = 0) => new()
    {
        Hash = hash,
        CodeSize = 4,
        Address = 0x1000,
        UserDataBase = 0,
        UserDataCount = 0,
        PushDataCursor = pushDataCursor,
        Info = new ComputeInputInfo { ThreadsX = 64, ThreadsY = 1, ThreadsZ = 1 },
        Specialization = new ResourceSpecialization(),
    };

    private static ComputePrewarmResult Result(byte value) =>
        new(new UInt128(value, 7), value, Convert.ToHexString(Enumerable.Repeat(value, 32).ToArray()));

    private ComputePrewarmIndex Written(params (ulong Hash, byte Value)[] entries)
    {
        var index = ComputePrewarmIndex.Open(_directory, "build-a");
        foreach (var (hash, value) in entries) index.Add(Record(hash), 0, Result(value));
        index.Flush();
        return index;
    }

    [Fact]
    public void TheNextStartFindsWhatEachRecordCameTo()
    {
        Written((0x10, 1), (0x20, 2));
        var next = ComputePrewarmIndex.Open(_directory, "build-a");
        next.Add(Record(0x30), 0, Result(3));
        next.Flush();

        var third = ComputePrewarmIndex.Open(_directory, "build-a");
        Assert.Equal(3, third.Count);
        Assert.True(third.TryGet(Record(0x20), out var result));
        Assert.Equal(Result(2), result);
        // Another specialization or cursor of the same program is another record.
        Assert.False(third.TryGet(Record(0x20, pushDataCursor: 4), out _));
    }

    [Fact]
    public void AnotherBuildStartsEmptyAndReplacesTheFile()
    {
        Written((0x10, 1));
        var other = ComputePrewarmIndex.Open(_directory, "build-b");
        Assert.Equal(0, other.Count);
        other.Add(Record(0x20), 0, Result(2));
        other.Flush();

        Assert.Equal(0, ComputePrewarmIndex.Open(_directory, "build-a").Count);
        Assert.Equal(1, ComputePrewarmIndex.Open(_directory, "build-b").Count);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(79)]
    public void ATornAppendLosesOnlyItsOwnEntry(int kept)
    {
        Written((0x10, 1), (0x20, 2));
        var length = new FileInfo(File_).Length;
        using (var file = new FileStream(File_, FileMode.Open)) file.SetLength(length - 80 + kept);

        var next = ComputePrewarmIndex.Open(_directory, "build-a");
        Assert.Equal(1, next.Count);
        next.Add(Record(0x30), 0, Result(3));
        next.Flush();
        Assert.Equal(2, ComputePrewarmIndex.Open(_directory, "build-a").Count);
    }

    [Fact]
    public void ADamagedEntryAndWhatFollowsItAreNotTaken()
    {
        Written((0x10, 1), (0x20, 2));
        var bytes = File.ReadAllBytes(File_);
        bytes[^40] ^= 1;
        File.WriteAllBytes(File_, bytes);
        var next = ComputePrewarmIndex.Open(_directory, "build-a");
        Assert.True(next.TryGet(Record(0x10), out _));
        Assert.False(next.TryGet(Record(0x20), out _));
    }

    // A program's learned device data loads are part of its plan: an entry from before them names another translation.
    [Fact]
    public void LoadsLearnedSinceMakeTheEntryStale()
    {
        const ulong hash = 0xE2E0_0000_0000_0001;
        var index = Written((hash, 1));
        Assert.True(index.TryGet(Record(hash), out _));
        DeviceDataLoads.Learn(hash, [3, 5]);
        Assert.False(index.TryGet(Record(hash), out _));

        index.Add(Record(hash), ComputePrewarmIndex.LearnedLoads(hash), Result(2));
        index.Flush();
        Assert.True(ComputePrewarmIndex.Open(_directory, "build-a").TryGet(Record(hash), out var result));
        Assert.Equal(Result(2), result);
    }

    [Fact]
    public void ADiscardedIndexIsGoneAndKeepsNothing()
    {
        var index = Written((0x10, 1));
        index.Discard();
        index.Add(Record(0x20), 0, Result(2));
        index.Flush();
        Assert.False(File.Exists(File_));
        Assert.Equal(0, index.Count);
    }

    // Any switch can decide a plan, so all of them are in the stamp but logs and paths, which differ from run to run.
    [Fact]
    public void TheStampHoldsEverySwitchButLogsAndPaths()
    {
        string With(string name, string value) => ComputePrewarmIndex.Stamp("host", new Hashtable { [name] = value });
        var plain = ComputePrewarmIndex.Stamp("host", new Hashtable());
        Assert.NotEqual(plain, With("SHARPEMU_BINDLESS_NULL", "0"));
        Assert.NotEqual(With("SHARPEMU_BINDLESS_NULL", "1"), With("SHARPEMU_BINDLESS_NULL", "0"));
        Assert.Equal(plain, With("SHARPEMU_LOG_AMM", "1"));
        Assert.Equal(plain, With("SHARPEMU_LIVE_CONTROL", "/tmp/live-h1.txt"));
        Assert.Equal(plain, With("HOME", "x"));
        Assert.NotEqual(plain, ComputePrewarmIndex.Stamp("another host", new Hashtable()));
    }
}
