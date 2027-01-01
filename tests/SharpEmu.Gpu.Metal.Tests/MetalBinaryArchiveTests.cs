// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.ShaderCompiler.Metal;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The title's binary archive: a library and a pipeline taken from it compute and draw
/// what the ones compiled from source do, a damaged or mismatched file is discarded
/// instead of used, what is written reads back, a segment is written without the pipelines
/// the archiver refuses and opened only when a pipeline of its shader pair asks. Device work
/// is behind the exclusive device gate.
/// </summary>
public sealed class MetalBinaryArchiveTests(ITestOutputHelper output) : IDisposable
{
    private const nuint PixelFormatRgba8Unorm = 70;
    private const nuint PixelFormatRgba8UnormSrgb = 71;
    private const nuint PixelFormatBgra8Unorm = 80;
    private const nuint PixelFormatRgba16Float = 115;
    private const int Side = 32;
    private const uint Threads = 256;
    private const long Budget = 64L << 20;

    private const string ComputeSource = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void gen5_cs(device uint* out [[buffer(0)]], uint id [[thread_position_in_grid]])
        {
            float x = float(id) * 0.37f;
            out[id] = as_type<uint>(sin(x) * float(id) + cos(x * 1.7f)) ^ (id * 2654435761u);
        }
        """;

    private const string VertexSource = """
        #include <metal_stdlib>
        using namespace metal;
        struct Gen5VsOut { float4 position [[position]]; float4 attr0 [[user(locn0)]]; };
        vertex Gen5VsOut gen5_vs(uint id [[vertex_id]])
        {
            const float2 corners[3] = { float2(-0.9f, -0.8f), float2(0.85f, -0.6f), float2(-0.2f, 0.9f) };
            Gen5VsOut out;
            out.position = float4(corners[id], 0.0f, 1.0f);
            out.attr0 = float4(corners[id] * 0.5f + 0.5f, 0.25f, 1.0f);
            return out;
        }
        """;

    private const string PixelSource = """
        #include <metal_stdlib>
        using namespace metal;
        struct Gen5PsIn { float4 position [[position]]; float4 attr0 [[user(locn0)]]; };
        fragment float4 gen5_ps(Gen5PsIn in [[stage_in]])
        {
            return float4(sin(in.attr0.xyz * 3.1f) * 0.5f + 0.5f, 1.0f);
        }
        """;

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    private readonly string _root = Path.Combine(Path.GetTempPath(), $"sharpemu-binary-archive-{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (System.IO.Directory.Exists(_root))
        {
            System.IO.Directory.Delete(_root, recursive: true);
        }
    }

    // A binary compiled in the safe math mode must not be served for the relaxed one.
    [Fact]
    public void TheMathModeIsPartOfTheLibraryKey()
    {
        var safe = MetalBinaryArchive.LibraryKey(ComputeSource, false, MslMathMode.Safe);
        var relaxed = MetalBinaryArchive.LibraryKey(ComputeSource, false, MslMathMode.Relaxed);
        Assert.NotEqual(safe, relaxed);
        Assert.Equal(relaxed, MetalBinaryArchive.LibraryKey(ComputeSource, false, MslMathMode.Relaxed));
        Assert.Equal(MetalBinaryArchive.LibraryKey(ComputeSource, false), MetalBinaryArchive.LibraryKey(ComputeSource, false, MslMathMode.Default));
    }

    [Fact]
    public void ALibraryAndComputePipelineFromTheArchiveComputeWhatTheCompiledOnesDo()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var key = MetalBinaryArchive.LibraryKey(ComputeSource, usesPerVertexInputs: false);
        var compiledLibrary = Compile(ComputeSource);
        var compiledFunction = Function(compiledLibrary, "gen5_cs");
        nint error = 0;
        var compiled = MetalNative.Send(device, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), compiledFunction, ref error);
        Assert.NotEqual(0, compiled);
        // A miss fails even though macOS's cache has this pipeline now: a state made with
        // the option below came from the archive.
        var emptyDescriptor = New("MTLBinaryArchiveDescriptor");
        var empty = MetalNative.Send(device, MetalNative.Selector("newBinaryArchiveWithDescriptor:error:"), emptyDescriptor, ref error);
        Assert.NotEqual(0, empty);
        Assert.Equal(0, NewComputeFromArchive(compiledFunction, empty));
        Release(empty, emptyDescriptor);
        using (var writing = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            Assert.Equal(0, writing.TryLoadLibrary(key));
            writing.CaptureCompute(key, compiledFunction);
            writing.Flush(wait: true);
            Assert.Equal(1, writing.Counters.LibrariesWritten);
        }

        using var reading = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        var storedLibrary = reading.TryLoadLibrary(key);
        Assert.NotEqual(0, storedLibrary);
        var storedFunction = Function(storedLibrary, "gen5_cs");
        var archive = reading.OpenLibraryArchive(key);
        Assert.NotEqual(0, archive);
        var stored = NewComputeFromArchive(storedFunction, archive);
        Assert.NotEqual(0, stored);

        var expected = RunCompute(compiled);
        var actual = RunCompute(stored);
        Assert.Contains(expected, static value => value != 0);
        Assert.Equal(expected, actual);
        Assert.Equal(1, reading.Counters.LibraryHits);
        Release(stored, archive, storedFunction, storedLibrary, compiled, compiledFunction, compiledLibrary);
    }

    [Fact]
    public void ARenderPipelineFromTheArchiveDrawsThePixelsTheCompiledOneDoes()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var vertexKey = MetalBinaryArchive.LibraryKey(VertexSource, usesPerVertexInputs: false);
        var pixelKey = MetalBinaryArchive.LibraryKey(PixelSource, usesPerVertexInputs: false);
        var vertexLibrary = Compile(VertexSource);
        var pixelLibrary = Compile(PixelSource);
        var descriptor = RenderDescriptor(Function(vertexLibrary, "gen5_vs"), Function(pixelLibrary, "gen5_ps"));
        var compiled = NewRender(descriptor, 0, 0);
        Assert.NotEqual(0, compiled);
        using (var writing = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            Assert.Equal(0, writing.AcquirePipelineArchives(vertexKey, pixelKey));
            writing.NoteRenderPipeline(descriptor, MetalBinaryArchive.PipelineKind.Render, vertexKey, pixelKey, missed: true);
            writing.Flush(wait: true);
            Assert.Equal(1, writing.Counters.PipelinesAdded);
            Assert.Equal(2, writing.Counters.LibrariesWritten);
        }

        using var reading = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        Assert.True(reading.WaitLoaded(TimeSpan.FromSeconds(10)));
        Assert.Equal(1, reading.Counters.LoadedSegments);
        // Listed, not opened: nothing is read into memory until a pipeline of the pair asks.
        Assert.Equal(0, reading.SegmentCounters.SegmentsOpened);
        var storedVertexLibrary = reading.TryLoadLibrary(vertexKey);
        var storedPixelLibrary = reading.TryLoadLibrary(pixelKey);
        Assert.NotEqual(0, storedVertexLibrary);
        Assert.NotEqual(0, storedPixelLibrary);
        var storedDescriptor = RenderDescriptor(Function(storedVertexLibrary, "gen5_vs"), Function(storedPixelLibrary, "gen5_ps"));
        Assert.Equal(0, reading.AcquirePipelineArchives(pixelKey, vertexKey));
        var archives = reading.AcquirePipelineArchives(vertexKey, pixelKey);
        Assert.NotEqual(0, archives);
        Assert.Equal(1, reading.SegmentCounters.SegmentsOpened);
        // A miss fails instead of compiling: the state below came from the segment.
        var stored = NewRender(storedDescriptor, archives, MetalBinaryArchive.FailOnBinaryArchiveMiss);
        Assert.NotEqual(0, stored);

        var expected = Draw(compiled);
        var actual = Draw(stored);
        Assert.Contains(expected, static value => value != 0);
        Assert.Contains(expected, static value => value == 0);
        Assert.Equal(expected, actual);
        Release(stored, archives, storedDescriptor, storedPixelLibrary, storedVertexLibrary, compiled, descriptor, pixelLibrary, vertexLibrary);
    }

    // The shader prewarm skips a compute whose file is written (MetalShaderPrewarm): only a
    // written file counts, in this session and the next.
    [Fact]
    public void AComputeLibraryIsStoredOnlyOnceItsFileIsWritten()
    {
        if (!RequireDevice()) return;
        var computeKey = MetalBinaryArchive.LibraryKey(ComputeSource, usesPerVertexInputs: false);
        var otherKey = MetalBinaryArchive.LibraryKey(ComputeSource + "\n// another\n", usesPerVertexInputs: false);
        using (var writing = MetalBinaryArchive.Open(_root, Device.Value, "translator-a", Budget))
        {
            Assert.False(writing.IsStored(computeKey));
            Assert.True(Store(writing, ComputeSource, "gen5_cs", Gen5MslStage.Compute, computeKey) > 0);
            Assert.True(writing.IsStored(computeKey));
            Assert.False(writing.IsStored(otherKey));
            Assert.False(writing.IsStored(default));
        }

        using var reading = MetalBinaryArchive.Open(_root, Device.Value, "translator-a", Budget);
        Assert.True(reading.IsStored(computeKey));
        Assert.False(reading.IsStored(otherKey));
    }

    [Fact]
    public void LibrariesStoredAloneDrawAndComputeWhatTheCompiledOnesDo()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var vertexKey = MetalBinaryArchive.LibraryKey(VertexSource, usesPerVertexInputs: false);
        var pixelKey = MetalBinaryArchive.LibraryKey(PixelSource, usesPerVertexInputs: false);
        var computeKey = MetalBinaryArchive.LibraryKey(ComputeSource, usesPerVertexInputs: false);
        var vertexLibrary = Compile(VertexSource);
        var pixelLibrary = Compile(PixelSource);
        var computeLibrary = Compile(ComputeSource);
        var descriptor = RenderDescriptor(Function(vertexLibrary, "gen5_vs"), Function(pixelLibrary, "gen5_ps"));
        var compiled = NewRender(descriptor, 0, 0);
        var computeFunction = Function(computeLibrary, "gen5_cs");
        nint error = 0;
        var compiledCompute = MetalNative.Send(device, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), computeFunction, ref error);
        Assert.NotEqual(0, compiled);
        Assert.NotEqual(0, compiledCompute);
        using (var writing = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            // The static precompile's paths: a vertex-only pipeline, a fragment behind a stub
            // vertex function made from its inputs, a compute pipeline; none is ever made.
            Assert.True(Store(writing, VertexSource, "gen5_vs", Gen5MslStage.Vertex, vertexKey) > 0);
            Assert.True(Store(writing, PixelSource, "gen5_ps", Gen5MslStage.Pixel, pixelKey) > 0);
            Assert.True(Store(writing, ComputeSource, "gen5_cs", Gen5MslStage.Compute, computeKey) > 0);
            // There already: not stored twice.
            Assert.Equal(-1, Store(writing, ComputeSource, "gen5_cs", Gen5MslStage.Compute, computeKey));
            Assert.Equal(3, writing.Stored.Libraries);
            Assert.True(writing.HasLibrary(vertexKey));
        }

        using var reading = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        var storedVertexLibrary = reading.TryLoadLibrary(vertexKey);
        var storedPixelLibrary = reading.TryLoadLibrary(pixelKey);
        var storedComputeLibrary = reading.TryLoadLibrary(computeKey);
        Assert.NotEqual(0, storedVertexLibrary);
        Assert.NotEqual(0, storedPixelLibrary);
        Assert.NotEqual(0, storedComputeLibrary);
        var storedDescriptor = RenderDescriptor(Function(storedVertexLibrary, "gen5_vs"), Function(storedPixelLibrary, "gen5_ps"));
        var stored = NewRender(storedDescriptor, 0, 0);
        Assert.NotEqual(0, stored);
        var storedFunction = Function(storedComputeLibrary, "gen5_cs");
        var storedCompute = MetalNative.Send(device, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), storedFunction, ref error);
        Assert.NotEqual(0, storedCompute);

        var expected = Draw(compiled);
        Assert.Contains(expected, static value => value != 0);
        Assert.Equal(expected, Draw(stored));
        Assert.Equal(RunCompute(compiledCompute), RunCompute(storedCompute));
        Assert.Equal(3, reading.Counters.LibraryHits);
        Release(storedCompute, storedFunction, stored, storedDescriptor, storedComputeLibrary, storedPixelLibrary, storedVertexLibrary,
            compiledCompute, computeFunction, compiled, descriptor, computeLibrary, pixelLibrary, vertexLibrary);
    }

    [Fact]
    public void ADamagedLibraryFileIsDeletedInsteadOfLoaded()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var key = MetalBinaryArchive.LibraryKey(ComputeSource, usesPerVertexInputs: false);
        WriteComputeLibrary(device, key);
        string path;
        using (var reading = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            path = Path.Combine(reading.LibraryDirectory, key.ToString("x32") + MetalBinaryArchive.Extension);
        }

        var bytes = File.ReadAllBytes(path);
        // Metal itself opens this one as a library: the AIR slice comes first and is whole.
        File.WriteAllBytes(path, bytes.AsSpan(0, bytes.Length / 2).ToArray());
        using (var truncated = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            Assert.Equal(0, truncated.TryLoadLibrary(key));
            Assert.Equal(1, truncated.Counters.Rejected);
            Assert.False(File.Exists(path));
        }

        WriteComputeLibrary(device, key);
        bytes = File.ReadAllBytes(path);
        bytes[bytes.Length / 3] ^= 0xFF;
        File.WriteAllBytes(path, bytes);
        using var flipped = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        Assert.Equal(0, flipped.TryLoadLibrary(key));
        Assert.Equal(1, flipped.Counters.Rejected);
        Assert.False(File.Exists(path));
    }

    [Fact]
    public void ASegmentOfAnotherTranslatorStillServesAPairWhoseShadersItDidNotChange()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var vertexKey = MetalBinaryArchive.LibraryKey(VertexSource, usesPerVertexInputs: false);
        var pixelKey = MetalBinaryArchive.LibraryKey(PixelSource, usesPerVertexInputs: false);
        var vertexLibrary = Compile(VertexSource);
        var pixelLibrary = Compile(PixelSource);
        var descriptor = RenderDescriptor(Function(vertexLibrary, "gen5_vs"), Function(pixelLibrary, "gen5_ps"));
        var compiled = NewRender(descriptor, 0, 0);
        Assert.NotEqual(0, compiled);
        using (var writing = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            writing.NoteRenderPipeline(descriptor, MetalBinaryArchive.PipelineKind.Render, vertexKey, pixelKey, missed: true);
            writing.Flush(wait: true);
        }

        // The pair is keyed by both shaders' MSL, so the new translator, which made the same
        // MSL for them, finds the old build's pipeline instead of compiling it again.
        using var reading = MetalBinaryArchive.Open(_root, device, "translator-b", Budget);
        Assert.True(reading.WaitLoaded(TimeSpan.FromSeconds(10)));
        Assert.Equal(1, reading.Counters.LoadedSegments);
        var archives = reading.AcquirePipelineArchives(vertexKey, pixelKey);
        Assert.NotEqual(0, archives);
        var stored = NewRender(descriptor, archives, MetalBinaryArchive.FailOnBinaryArchiveMiss);
        Assert.NotEqual(0, stored);
        Assert.Equal(Draw(compiled), Draw(stored));
        Release(stored, archives, compiled, descriptor, pixelLibrary, vertexLibrary);
    }

    [Fact]
    public void AnArchiveOfAnotherDeviceIsDiscardedAndAnotherTranslatorsSegmentKept()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var vertexLibrary = Compile(VertexSource);
        var pixelLibrary = Compile(PixelSource);
        var descriptor = RenderDescriptor(Function(vertexLibrary, "gen5_vs"), Function(pixelLibrary, "gen5_ps"));
        var other = Path.Combine(_root, "0123456789abcdef");
        string directory;
        using (var writing = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            directory = writing.Directory;
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            writing.NoteRenderPipeline(descriptor, MetalBinaryArchive.PipelineKind.Render, default, default, missed: true);
            writing.Flush(wait: true);
        }

        var segments = System.IO.Directory.GetFiles(directory, MetalBinaryArchive.SegmentPrefix + "*");
        Assert.Single(segments);
        // What another device, OS or format wrote sits next to this one's directory.
        System.IO.Directory.CreateDirectory(other);
        File.WriteAllBytes(Path.Combine(other, "stale" + MetalBinaryArchive.Extension), [1, 2, 3]);
        Backdate(other, MetalBinaryArchive.LiveWriteGrace + TimeSpan.FromMinutes(1));

        using var reading = MetalBinaryArchive.Open(_root, device, "translator-b", Budget);
        Assert.True(reading.WaitLoaded(TimeSpan.FromSeconds(10)));
        // Listed for the pairs it holds; the budget, not the stamp, decides when it goes.
        Assert.Equal(1, reading.Counters.LoadedSegments);
        Assert.True(File.Exists(segments[0]));
        Assert.False(System.IO.Directory.Exists(other));
        Release(descriptor, pixelLibrary, vertexLibrary);
    }

    /// <summary>
    /// Dispose returns only once no serialization of the archive runs, so its owner may remove
    /// the directory next: a directory removed under serializeToURL makes Metal retain a freed
    /// NSError (objc_retain in -[_MTLBinaryArchive airntSerializeToURL:options:error:]). Each
    /// serialization is held until Dispose has waited past its drain limit; the captures still
    /// queued are dropped, the one in flight and a library store on another thread are waited for.
    /// </summary>
    [Fact]
    public void DisposeReturnsOnlyOnceNoSerializationIsRunning()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var vertexLibrary = Compile(VertexSource);
        var pixelLibrary = Compile(PixelSource);
        var vertex = Function(vertexLibrary, "gen5_vs");
        var pixel = Function(pixelLibrary, "gen5_ps");
        var descriptors = new[] { PixelFormatRgba8Unorm, PixelFormatBgra8Unorm, PixelFormatRgba16Float, PixelFormatRgba8UnormSrgb }
            .Select(format => RenderDescriptor(vertex, pixel, format)).ToArray();
        var running = 0;
        var returned = 0;
        var startedAfterReturn = 0;
        var storeThread = 0;
        // Declared before the archive: its callbacks use them until its disposal has drained.
        using var writerIn = new ManualResetEventSlim(false);
        using var storeIn = new ManualResetEventSlim(false);
        using var release = new ManualResetEventSlim(false);
        var archive = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        try
        {
            Assert.True(archive.WaitLoaded(TimeSpan.FromSeconds(10)));
            archive.DrainLimit = TimeSpan.FromMilliseconds(200);
            archive.BeforeSerialize = _ =>
            {
                if (Volatile.Read(ref returned) != 0)
                {
                    Interlocked.Increment(ref startedAfterReturn);
                }

                Interlocked.Increment(ref running);
                (Environment.CurrentManagedThreadId == Volatile.Read(ref storeThread) ? storeIn : writerIn).Set();
                // Held until the test has seen Dispose wait past its drain limit.
                release.Wait();
                Interlocked.Decrement(ref running);
            };

            var store = Task.Factory.StartNew(() =>
            {
                Volatile.Write(ref storeThread, Environment.CurrentManagedThreadId);
                return archive.StoreLibrary(0x900, MetalBinaryArchive.PipelineKind.Render, descriptors[3]);
            }, TaskCreationOptions.LongRunning);
            for (var index = 0; index < 3; index++)
            {
                archive.NoteRenderPipeline(descriptors[index], MetalBinaryArchive.PipelineKind.Render,
                    (UInt128)(0x100 + index * 2), (UInt128)(0x101 + index * 2), missed: true);
            }

            Assert.True(writerIn.Wait(TimeSpan.FromSeconds(60)));
            Assert.True(storeIn.Wait(TimeSpan.FromSeconds(60)));
            var runningAtReturn = -1;
            var dispose = Task.Factory.StartNew(() =>
            {
                archive.Dispose();
                runningAtReturn = Volatile.Read(ref running);
                Volatile.Write(ref returned, 1);
            }, TaskCreationOptions.LongRunning);
            Assert.True(SpinWait.SpinUntil(() => archive.Closing, TimeSpan.FromSeconds(60)));
            // The drain limit starts when Closing is set, so this is past it; both serializations
            // are still held, and Dispose has not returned.
            Thread.Sleep(archive.DrainLimit + TimeSpan.FromMilliseconds(300));
            Assert.Equal(2, Volatile.Read(ref running));
            Assert.False(dispose.IsCompleted);
            release.Set();
            Assert.True(dispose.Wait(TimeSpan.FromSeconds(120)));
            Assert.Equal(0, runningAtReturn);
            Assert.True(store.IsCompleted);
            // The first capture was in flight past the limit; the two behind it are dropped.
            Assert.Equal(2, archive.CapturesSkippedAtClose);
            // What the owner does next, and nothing of the archive's runs after it.
            System.IO.Directory.Delete(_root, recursive: true);
            Thread.Sleep(200);
            Assert.Equal(0, Volatile.Read(ref startedAfterReturn));
        }
        finally
        {
            // A failed assertion above must not leave the fixture deleting the root under a
            // serialization: let the held ones go and wait for the archive.
            release.Set();
            archive.Dispose();
        }

        Release([.. descriptors, pixel, vertex, pixelLibrary, vertexLibrary]);
    }

    /// <summary>
    /// A start sweeps what an interrupted write left and what other builds or OSes wrote, but
    /// not what may belong to a live writer of another start: Metal's UUID.metallib, a .tmp,
    /// or another stamp's directory written within LiveWriteGrace.
    /// </summary>
    [Fact]
    public void AStartLeavesWhatALiveWriterMayOwn()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        string directory;
        using (var first = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            Assert.True(first.WaitLoaded(TimeSpan.FromSeconds(10)));
            directory = first.Directory;
        }

        var old = MetalBinaryArchive.LiveWriteGrace + TimeSpan.FromMinutes(1);
        var freshTemp = Path.Combine(directory, "libraries", "0F1E2D3C-4B5A-6978-8796-A5B4C3D2E1F0.metallib");
        var staleTemp = Path.Combine(directory, "libraries", "00000000-0000-0000-0000-000000000000.metallib");
        var freshPartial = Path.Combine(directory, "pipelines-x-00001.mtla.123.4.tmp");
        File.WriteAllBytes(freshTemp, [1]);
        File.WriteAllBytes(staleTemp, [1]);
        File.SetLastWriteTimeUtc(staleTemp, DateTime.UtcNow - old);
        File.WriteAllBytes(freshPartial, [1]);
        var liveOther = Path.Combine(_root, "fedcba9876543210");
        var staleOther = Path.Combine(_root, "0123456789abcdef");
        System.IO.Directory.CreateDirectory(Path.Combine(liveOther, "libraries"));
        File.WriteAllBytes(Path.Combine(liveOther, "libraries", "1" + MetalBinaryArchive.Extension), [1]);
        System.IO.Directory.CreateDirectory(staleOther);
        File.WriteAllBytes(Path.Combine(staleOther, "stale" + MetalBinaryArchive.Extension), [1]);
        Backdate(staleOther, old);
        // Another build's archive, open and idle for longer than the grace: its lease keeps it.
        var idleOther = Path.Combine(_root, "0011223344556677");
        System.IO.Directory.CreateDirectory(Path.Combine(idleOther, "libraries"));
        File.WriteAllBytes(Path.Combine(idleOther, "libraries", "1" + MetalBinaryArchive.Extension), [1]);
        var idleLease = new FileStream(Path.Combine(idleOther, MetalBinaryArchive.LeaseName), FileMode.OpenOrCreate, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        try
        {
            Backdate(idleOther, old);
            // This directory's own lease is held by an open archive however old the file is.
            var ownLease = Path.Combine(directory, MetalBinaryArchive.LeaseName);
            using var holder = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
            Assert.True(holder.WaitLoaded(TimeSpan.FromSeconds(10)));
            Assert.True(File.Exists(ownLease));
            File.SetLastWriteTimeUtc(ownLease, DateTime.UtcNow - old);

            using var second = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
            Assert.True(second.WaitLoaded(TimeSpan.FromSeconds(10)));
            Assert.True(File.Exists(freshTemp));
            Assert.True(File.Exists(freshPartial));
            Assert.False(File.Exists(staleTemp));
            Assert.True(File.Exists(ownLease));
            Assert.True(System.IO.Directory.Exists(liveOther));
            Assert.False(System.IO.Directory.Exists(staleOther));
            Assert.True(System.IO.Directory.Exists(idleOther));
        }
        finally
        {
            idleLease.Dispose();
        }

        // Closed: the next start takes it.
        using var third = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        Assert.True(third.WaitLoaded(TimeSpan.FromSeconds(10)));
        Assert.False(System.IO.Directory.Exists(idleOther));
    }

    // Sets the write time of a directory tree, files first, the way a writer long gone left it.
    private static void Backdate(string directory, TimeSpan age)
    {
        var when = DateTime.UtcNow - age;
        foreach (var file in System.IO.Directory.EnumerateFiles(directory, "*", SearchOption.AllDirectories))
        {
            File.SetLastWriteTimeUtc(file, when);
        }

        foreach (var child in System.IO.Directory.EnumerateDirectories(directory, "*", SearchOption.AllDirectories).Reverse())
        {
            System.IO.Directory.SetLastWriteTimeUtc(child, when);
        }

        System.IO.Directory.SetLastWriteTimeUtc(directory, when);
    }

    [Fact]
    public void AllTheSegmentsStayOnDiskAndOnlyTheOnesAskedForAreOpen()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var vertexLibrary = Compile(VertexSource);
        var pixelLibrary = Compile(PixelSource);
        var vertex = Function(vertexLibrary, "gen5_vs");
        var pixel = Function(pixelLibrary, "gen5_ps");
        var formats = new nuint[] { PixelFormatRgba8Unorm, PixelFormatBgra8Unorm, PixelFormatRgba16Float };
        var pairs = new (UInt128 Vertex, UInt128 Pixel)[] { (1, 2), (3, 4), (5, 6) };
        for (var index = 0; index < formats.Length; index++)
        {
            // One start, one segment, one pipeline: the segments are as old as the starts.
            using var writing = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            var descriptor = RenderDescriptor(vertex, pixel, formats[index]);
            writing.NoteRenderPipeline(descriptor, MetalBinaryArchive.PipelineKind.Render, pairs[index].Vertex, pairs[index].Pixel, missed: true);
            writing.Flush(wait: true);
            Assert.Equal(1, writing.Counters.PipelinesAdded);
            Release(descriptor);
        }

        using var reading = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        Assert.True(reading.WaitLoaded(TimeSpan.FromSeconds(10)));
        var segments = System.IO.Directory.GetFiles(reading.Directory, MetalBinaryArchive.SegmentPrefix + "*" + MetalBinaryArchive.Extension);
        Assert.Equal(3, segments.Length);
        var segmentBytes = new FileInfo(segments[0]).Length;
        // Room for one and a half segments: a second open closes the first.
        reading.ResidentLimit = segmentBytes + segmentBytes / 2;
        Assert.Equal(3, reading.Counters.LoadedSegments);
        Assert.Equal(0, reading.SegmentCounters.SegmentsOpened);
        Assert.Equal(0, reading.AcquirePipelineArchives(7, 8));

        var checkDescriptor = RenderDescriptor(vertex, pixel, formats[0]);
        var first = reading.AcquirePipelineArchives(pairs[0].Vertex, pairs[0].Pixel);
        Assert.NotEqual(0, first);
        Assert.Equal(1, reading.SegmentCounters.SegmentsOpened);
        // The pair's own segment has the pipeline; another pair's does not.
        Assert.NotEqual(0, NewRender(checkDescriptor, first, MetalBinaryArchive.FailOnBinaryArchiveMiss));
        var other = reading.AcquirePipelineArchives(pairs[1].Vertex, pairs[1].Pixel);
        Assert.NotEqual(0, other);
        Assert.Equal(2, reading.SegmentCounters.SegmentsOpened);
        Assert.Equal(0, NewRender(checkDescriptor, other, MetalBinaryArchive.FailOnBinaryArchiveMiss));
        // The first was closed for the second; asked again it is opened again, from its file.
        var again = reading.AcquirePipelineArchives(pairs[0].Vertex, pairs[0].Pixel);
        Assert.NotEqual(0, again);
        Assert.Equal(3, reading.SegmentCounters.SegmentsOpened);
        Assert.NotEqual(0, NewRender(checkDescriptor, again, MetalBinaryArchive.FailOnBinaryArchiveMiss));
        // Nothing was deleted for being past the limit.
        Assert.Equal(3, System.IO.Directory.GetFiles(reading.Directory, MetalBinaryArchive.SegmentPrefix + "*" + MetalBinaryArchive.Extension).Length);
        Release(again, other, first, checkDescriptor, pixel, vertex, pixelLibrary, vertexLibrary);
    }

    [Fact]
    public void ASegmentWithoutItsPairsListIsDiscarded()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var vertexLibrary = Compile(VertexSource);
        var pixelLibrary = Compile(PixelSource);
        var descriptor = RenderDescriptor(Function(vertexLibrary, "gen5_vs"), Function(pixelLibrary, "gen5_ps"));
        string path;
        using (var writing = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            writing.NoteRenderPipeline(descriptor, MetalBinaryArchive.PipelineKind.Render, 1, 2, missed: true);
            writing.Flush(wait: true);
            path = Assert.Single(System.IO.Directory.GetFiles(writing.Directory, MetalBinaryArchive.SegmentPrefix + "*"));
        }

        // The file as an earlier build left it: the archive and the trailer, no list.
        Assert.True(MetalBinaryArchive.TryReadPairs(path, out var pairs, out var length));
        Assert.Single(pairs);
        var bytes = File.ReadAllBytes(path);
        File.WriteAllBytes(path, bytes.AsSpan(0, (int)length - MetalBinaryArchive.TrailerBytes - 8 - 8).ToArray());
        MetalBinaryArchive.AppendTrailer(path);
        Assert.True(MetalBinaryArchive.TryVerify(path, out _));
        Assert.False(MetalBinaryArchive.TryReadPairs(path, out _, out _));

        using var reading = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        Assert.True(reading.WaitLoaded(TimeSpan.FromSeconds(10)));
        Assert.Equal(0, reading.Counters.LoadedSegments);
        Assert.Equal(1, reading.Counters.Rejected);
        Assert.False(File.Exists(path));
        Release(descriptor, pixelLibrary, vertexLibrary);
    }

    [Fact]
    public void APipelineTheSegmentHoldsAlreadyLeavesTheSegmentOpenAndWrittenOnce()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var vertexLibrary = Compile(VertexSource);
        var pixelLibrary = Compile(PixelSource);
        var vertex = Function(vertexLibrary, "gen5_vs");
        var pixel = Function(pixelLibrary, "gen5_ps");
        var first = RenderDescriptor(vertex, pixel, PixelFormatRgba8Unorm);
        var same = RenderDescriptor(vertex, pixel, PixelFormatRgba8Unorm);
        var next = RenderDescriptor(vertex, pixel, PixelFormatBgra8Unorm);
        using var writing = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
        writing.NoteRenderPipeline(first, MetalBinaryArchive.PipelineKind.Render, 1, 2, missed: true);
        writing.Flush(wait: true);
        var segment = Assert.Single(System.IO.Directory.GetFiles(writing.Directory, MetalBinaryArchive.SegmentPrefix + "*"));
        var written = File.ReadAllBytes(segment);
        // The archive is given what it holds: serializeToURL reports success and writes no file.
        writing.NoteRenderPipeline(same, MetalBinaryArchive.PipelineKind.Render, 1, 2, missed: true);
        writing.Flush(wait: true);
        Assert.Equal(written, File.ReadAllBytes(segment));
        // The segment was not closed by it: the next pipeline joins the first in its file.
        writing.NoteRenderPipeline(next, MetalBinaryArchive.PipelineKind.Render, 1, 2, missed: true);
        writing.Flush(wait: true);
        Assert.Equal(3, writing.Counters.PipelinesAdded);
        Assert.Equal(segment, Assert.Single(System.IO.Directory.GetFiles(writing.Directory, MetalBinaryArchive.SegmentPrefix + "*")));
        Assert.True(new FileInfo(segment).Length > written.Length);
        Assert.Empty(System.IO.Directory.GetFiles(writing.Directory, "*.tmp"));
        Release(next, same, first, pixel, vertex, pixelLibrary, vertexLibrary);
    }

    [Fact]
    public void ASegmentIsWrittenWithoutThePipelinesTheArchiverRefuses()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var vertexLibrary = Compile(VertexSource);
        var pixelLibrary = Compile(PixelSource);
        var vertex = Function(vertexLibrary, "gen5_vs");
        var pixel = Function(pixelLibrary, "gen5_ps");
        var formats = new nuint[] { PixelFormatRgba8Unorm, PixelFormatBgra8Unorm, PixelFormatRgba8UnormSrgb, PixelFormatRgba16Float };
        var descriptors = formats.Select(format => RenderDescriptor(vertex, pixel, format)).ToArray();
        using (var writing = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            writing.RefusedByArchiver = descriptor => descriptor == descriptors[2];
            foreach (var descriptor in descriptors)
            {
                writing.NoteRenderPipeline(descriptor, MetalBinaryArchive.PipelineKind.Render, 1, 2, missed: true);
            }

            writing.Flush(wait: true);
            Assert.Equal(4, writing.Counters.PipelinesAdded);
            Assert.Equal(1, writing.SegmentCounters.PipelinesRefused);
            Assert.Single(System.IO.Directory.GetFiles(writing.Directory, MetalBinaryArchive.SegmentPrefix + "*"));
        }

        using var reading = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        Assert.True(reading.WaitLoaded(TimeSpan.FromSeconds(10)));
        Assert.Equal(1, reading.Counters.LoadedSegments);
        var archives = reading.AcquirePipelineArchives(1, 2);
        Assert.NotEqual(0, archives);
        for (var index = 0; index < descriptors.Length; index++)
        {
            var state = NewRender(descriptors[index], archives, MetalBinaryArchive.FailOnBinaryArchiveMiss);
            // The refused one is the only one the segment does not have.
            Assert.Equal(index != 2, state != 0);
            Release(state);
        }

        Release(archives);
        Release(descriptors);
        Release(pixel, vertex, pixelLibrary, vertexLibrary);
    }

    // The archiver refused a whole segment of Black Myth: Wukong's gameplay pipelines though it took
    // every part of it, and the segment was dropped, so each run built those pipelines again. It
    // is written in pieces instead, each a segment of its own, and the next run finds them all.
    [Fact]
    public void ASegmentTheArchiverRefusesOnlyWholeIsWrittenInPiecesAndKeepsEveryPipeline()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var vertexLibrary = Compile(VertexSource);
        var pixelLibrary = Compile(PixelSource);
        var vertex = Function(vertexLibrary, "gen5_vs");
        var pixel = Function(pixelLibrary, "gen5_ps");
        var formats = new nuint[] { PixelFormatRgba8Unorm, PixelFormatBgra8Unorm, PixelFormatRgba8UnormSrgb, PixelFormatRgba16Float };
        var descriptors = formats.Select(format => RenderDescriptor(vertex, pixel, format)).ToArray();
        using (var writing = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            writing.RefusesArchivesOver = 2;
            foreach (var descriptor in descriptors)
            {
                writing.NoteRenderPipeline(descriptor, MetalBinaryArchive.PipelineKind.Render, 1, 2, missed: true);
            }

            writing.Flush(wait: true);
            Assert.Equal(4, writing.Counters.PipelinesAdded);
            Assert.Equal(0, writing.SegmentCounters.PipelinesRefused);
            Assert.Equal(2, System.IO.Directory.GetFiles(writing.Directory, MetalBinaryArchive.SegmentPrefix + "*").Length);
        }

        using var reading = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        Assert.True(reading.WaitLoaded(TimeSpan.FromSeconds(10)));
        Assert.Equal(2, reading.Counters.LoadedSegments);
        var archives = reading.AcquirePipelineArchives(1, 2);
        Assert.NotEqual(0, archives);
        foreach (var descriptor in descriptors)
        {
            var state = NewRender(descriptor, archives, MetalBinaryArchive.FailOnBinaryArchiveMiss);
            Assert.NotEqual(0, state);
            Release(state);
        }

        Release(archives);
        Release(descriptors);
        Release(pixel, vertex, pixelLibrary, vertexLibrary);
    }

    [Fact]
    public void ASegmentsTailListsItsPairsWithoutBeingTheOneThatIsChecked()
    {
        System.IO.Directory.CreateDirectory(_root);
        var path = Path.Combine(_root, "segment" + MetalBinaryArchive.Extension);
        var payload = new byte[4096];
        new Random(11).NextBytes(payload);
        File.WriteAllBytes(path, payload);
        Assert.False(MetalBinaryArchive.TryReadPairs(path, out _, out _));

        MetalBinaryArchive.AppendTrailer(path, [3UL, 1UL << 63, 7UL]);

        Assert.True(MetalBinaryArchive.TryVerify(path, out var length));
        Assert.True(MetalBinaryArchive.TryReadPairs(path, out var pairs, out var listedLength));
        Assert.Equal(length, listedLength);
        Assert.Equal([3UL, 1UL << 63, 7UL], pairs);
        Assert.Equal(payload, File.ReadAllBytes(path).AsSpan(0, payload.Length).ToArray());
        // Only opening the segment checks the whole file.
        var bytes = File.ReadAllBytes(path);
        bytes[100] ^= 1;
        File.WriteAllBytes(path, bytes);
        Assert.False(MetalBinaryArchive.TryVerify(path, out _));
        Assert.True(MetalBinaryArchive.TryReadPairs(path, out _, out _));
        File.WriteAllBytes(path, bytes.AsSpan(0, bytes.Length - 1).ToArray());
        Assert.False(MetalBinaryArchive.TryReadPairs(path, out _, out _));
        Assert.NotEqual(MetalBinaryArchive.PairKey(1, 2), MetalBinaryArchive.PairKey(2, 1));
    }

    [Fact]
    public void TheTrailerRoundTripsAndRejectsAnyChange()
    {
        System.IO.Directory.CreateDirectory(_root);
        var path = Path.Combine(_root, "payload" + MetalBinaryArchive.Extension);
        var payload = new byte[4096];
        new Random(7).NextBytes(payload);
        File.WriteAllBytes(path, payload);

        MetalBinaryArchive.AppendTrailer(path);

        Assert.True(MetalBinaryArchive.TryVerify(path, out var length));
        Assert.Equal(payload.Length + MetalBinaryArchive.TrailerBytes, length);
        Assert.Equal(payload, File.ReadAllBytes(path).AsSpan(0, payload.Length).ToArray());
        var bytes = File.ReadAllBytes(path);
        bytes[100] ^= 1;
        File.WriteAllBytes(path, bytes);
        Assert.False(MetalBinaryArchive.TryVerify(path, out _));
        File.WriteAllBytes(path, payload);
        Assert.False(MetalBinaryArchive.TryVerify(path, out _));
        File.WriteAllBytes(path, []);
        Assert.False(MetalBinaryArchive.TryVerify(path, out _));
    }

    [Fact]
    public void TheStubVertexFunctionOutputsTheFragmentsInterpolatedInputs()
    {
        const string fragment = """
            struct Gen5PsIn
            {
                float4 sharpemu_frag_coord [[position]];
                float4 attr0 [[user(locn0), flat]];
                vertex_value<float4> attr1 [[user(locn3)]];
                interpolant<float4, interpolation::perspective> attr2 [[user(locn4)]];
                uint4 attr5_v0 [[user(locn5_v0)]];
                half4 interp6_1 [[user(locn6_h1), center_no_perspective]];
                float3 sharpemu_vertex_w [[user(sharpemu_vertex_w), flat]];
                float3 sharpemu_bary_persp [[barycentric_coord, center_perspective]];
                bool sharpemu_front_facing [[front_facing]];
            };
            fragment Gen5PsOut gen5_ps(Gen5PsIn sharpemu_in [[stage_in]])
            """;
        var stub = MetalStaticPrecompile.StubVertexSource(fragment);
        Assert.NotNull(stub);
        Assert.Contains("float4 sharpemu_frag_coord [[position]];", stub);
        Assert.Contains("float4 attr0 [[user(locn0)]];", stub);
        Assert.Contains("float4 attr1 [[user(locn3)]];", stub);
        Assert.Contains("    float4 attr2 [[user(locn4)]];", stub);
        Assert.Contains("    uint4 attr5_v0 [[user(locn5_v0)]];", stub);
        Assert.Contains("    half4 interp6_1 [[user(locn6_h1)]];", stub);
        Assert.Contains("    float3 sharpemu_vertex_w [[user(sharpemu_vertex_w)]];", stub);
        Assert.DoesNotContain("barycentric", stub);
        Assert.DoesNotContain("front_facing", stub);
        Assert.Null(MetalStaticPrecompile.StubVertexSource("kernel void gen5_cs() {}"));
    }

    // A pipeline made only with the pixel library's LOD statistics counters is listed under
    // the counters' pair, while the library file keeps the key a library load asks for.
    [Fact]
    public void ThePixelLibraryOfAPipelineWithCountersIsStoredUnderItsOwnKey()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var vertexKey = MetalBinaryArchive.LibraryKey(VertexSource, usesPerVertexInputs: false);
        var pixelKey = MetalBinaryArchive.LibraryKey(PixelSource, usesPerVertexInputs: false);
        var countersKey = MetalBinaryArchive.LodStatisticsKey(pixelKey, counters: true);
        Assert.NotEqual(pixelKey, countersKey);
        var vertexLibrary = Compile(VertexSource);
        var pixelLibrary = Compile(PixelSource);
        var descriptor = RenderDescriptor(Function(vertexLibrary, "gen5_vs"), Function(pixelLibrary, "gen5_ps"));
        using (var writing = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            writing.NoteRenderPipeline(
                descriptor, MetalBinaryArchive.PipelineKind.Render, vertexKey, pixelKey, missed: true, pixelPairKey: countersKey);
            writing.Flush(wait: true);
            Assert.Equal(2, writing.Counters.LibrariesWritten);
        }

        using var reading = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        Assert.True(reading.WaitLoaded(TimeSpan.FromSeconds(10)));
        var storedPixelLibrary = reading.TryLoadLibrary(pixelKey);
        Assert.NotEqual(0, storedPixelLibrary);
        Assert.False(reading.HasLibrary(countersKey));
        Assert.Equal(0, reading.AcquirePipelineArchives(vertexKey, pixelKey));
        var archives = reading.AcquirePipelineArchives(vertexKey, countersKey);
        Assert.NotEqual(0, archives);
        Release(archives, storedPixelLibrary, descriptor, pixelLibrary, vertexLibrary);
    }

    // A file no start used (loaded, opened or written) for the unused age goes at the next
    // open, whatever wrote it; a used one stays.
    [Fact]
    public void AFileUnusedForTheUnusedAgeIsRemovedAtOpen()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var key = MetalBinaryArchive.LibraryKey(ComputeSource, usesPerVertexInputs: false);
        WriteComputeLibrary(device, key);
        string directory;
        string used;
        using (var archive = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
        {
            directory = archive.Directory;
            used = Path.Combine(archive.LibraryDirectory, key.ToString("x32", System.Globalization.CultureInfo.InvariantCulture) + ".mtla");
        }

        Assert.True(File.Exists(used));
        var unusedLibrary = Path.Combine(directory, "libraries", new string('a', 32) + ".mtla");
        var unusedSegment = Path.Combine(directory, "pipelines-0123456789abcdef-00000.mtla");
        File.Copy(used, unusedLibrary);
        File.Copy(used, unusedSegment);
        var old = DateTime.UtcNow - TimeSpan.FromDays(31);
        File.SetLastWriteTimeUtc(unusedLibrary, old);
        File.SetLastWriteTimeUtc(unusedSegment, old);
        File.SetLastWriteTimeUtc(used, DateTime.UtcNow - TimeSpan.FromDays(29));

        using var reopened = MetalBinaryArchive.Open(_root, device, "translator-a", Budget, TimeSpan.FromDays(30));
        Assert.False(File.Exists(unusedLibrary));
        Assert.False(File.Exists(unusedSegment));
        Assert.True(File.Exists(used));
        Assert.Equal(2, reopened.Removed.UnusedFiles);
        Assert.Equal(2 * new FileInfo(used).Length, reopened.Removed.UnusedBytes);
        Assert.True(reopened.IsStored(key));
    }

    // The archiver refuses a pair whose fragment reads an input as another type than the vertex function writes, so a
    // stub of float4 only kept such pixel programs out: they compiled again at each start. It compares them only when the
    // fragment has an effect: this pipeline has no colour attachment, hence the store to a buffer.
    [Theory]
    [InlineData("half4 value [[user(locn1_h1), center_no_perspective]];", "float4(in.value)")]
    [InlineData("uint4 value [[user(locn1), flat]];", "as_type<float4>(in.value)")]
    [InlineData("float3 value [[user(sharpemu_vertex_w), flat]];", "in.value.xyzz")]
    [InlineData("interpolant<float4, interpolation::perspective> value [[user(locn1)]];", "in.value.interpolate_at_center()")]
    public void APixelLibraryIsStoredAloneWhateverTypesItsInputsHave(string input, string read)
    {
        if (!RequireDevice()) return;
        var source = "#include <metal_stdlib>\nusing namespace metal;\nstruct Gen5PsIn\n{\n    float4 position [[position]];\n    " +
            input + "\n};\nfragment float4 gen5_ps(Gen5PsIn in [[stage_in]], device float4* kept [[buffer(0)]])\n{\n    kept[0] = " +
            read + ";\n    return kept[1];\n}\n";
        var key = MetalBinaryArchive.LibraryKey(source, usesPerVertexInputs: false);
        using (var writing = MetalBinaryArchive.Open(_root, Device.Value, "translator-a", Budget))
        {
            Assert.True(Store(writing, source, "gen5_ps", Gen5MslStage.Pixel, key) > 0);
        }

        using var reading = MetalBinaryArchive.Open(_root, Device.Value, "translator-a", Budget);
        var library = reading.TryLoadLibrary(key);
        Assert.NotEqual(0, library);
        MetalNative.SendVoid(library, MetalNative.Selector("release"));
    }

    // Loaded, a guess of this session is a file the archive keeps, and whoever stored it has counted it already.
    [Fact]
    public void AStoredLibraryTheGameLoadedIsCountedOnce()
    {
        if (!RequireDevice()) return;
        var key = MetalBinaryArchive.LibraryKey(PixelSource, usesPerVertexInputs: false);
        using var archive = MetalBinaryArchive.Open(_root, Device.Value, "translator-a", Budget);
        Assert.True(archive.WaitLoaded(TimeSpan.FromSeconds(10)));
        var bytes = Store(archive, PixelSource, "gen5_ps", Gen5MslStage.Pixel, key);
        Assert.True(bytes > 0);
        Assert.Equal(0, archive.KeptDiskBytes([]));

        var library = archive.TryLoadLibrary(key);
        Assert.NotEqual(0, library);
        MetalNative.SendVoid(library, MetalNative.Selector("release"));
        Assert.Equal(1, archive.StoredUsed);
        Assert.Equal(bytes, archive.KeptDiskBytes([]));
        Assert.Equal(0, archive.KeptDiskBytes([key]));
    }

    // The next session finds the guess unused, and counts it once: from then on it is a file like any other.
    [Fact]
    public void AGuessOfAnEarlierSessionTheGameLoadsIsCountedApart()
    {
        if (!RequireDevice()) return;
        var key = MetalBinaryArchive.LibraryKey(PixelSource, usesPerVertexInputs: false);
        using (var writing = MetalBinaryArchive.Open(_root, Device.Value, "translator-a", Budget))
        {
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            Assert.True(Store(writing, PixelSource, "gen5_ps", Gen5MslStage.Pixel, key) > 0);
            Assert.Equal((0, 0), (writing.StoredUsed, writing.EarlierStoredUsed));
        }

        using var archive = MetalBinaryArchive.Open(_root, Device.Value, "translator-a", Budget);
        Assert.True(archive.WaitLoaded(TimeSpan.FromSeconds(10)));
        for (var load = 0; load < 2; load++)
        {
            var library = archive.TryLoadLibrary(key);
            Assert.NotEqual(0, library);
            MetalNative.SendVoid(library, MetalNative.Selector("release"));
            Assert.Equal((0, 1), (archive.StoredUsed, archive.EarlierStoredUsed));
        }
    }

    // A library compiled from MSL that no pipeline is made from (a prewarm's, or a module the
    // game creates and never draws) is stored from its source once noted, after the delay a
    // pipeline has to store it first, and the next start loads it instead of compiling it.
    [Fact]
    public void ALibraryNoPipelineStoredIsStoredFromItsSourceAndLoadsAtTheNextOpen()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        var key = MetalBinaryArchive.LibraryKey(PixelSource, usesPerVertexInputs: false);
        var delay = MetalUnstoredLibraries.Delay;
        MetalUnstoredLibraries.Delay = TimeSpan.FromHours(1);
        try
        {
            using (var archive = MetalBinaryArchive.Open(_root, device, "translator-a", Budget))
            {
                Assert.False(archive.IsStored(key));
                MetalUnstoredLibraries.Note(archive, device, key, PixelSource, usesPerVertexInputs: false);
                MetalUnstoredLibraries.Drain(TimeSpan.FromHours(1));
                Assert.False(archive.IsStored(key));
                Assert.True(MetalUnstoredLibraries.Drain(TimeSpan.Zero) >= 1);
                Assert.True(archive.IsStored(key));
            }

            using var reopened = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
            var library = reopened.TryLoadLibrary(key);
            Assert.NotEqual(0, library);
            var function = Function(library, "gen5_ps");
            MetalNative.SendVoid(function, MetalNative.Selector("release"));
            MetalNative.SendVoid(library, MetalNative.Selector("release"));
        }
        finally
        {
            MetalUnstoredLibraries.Delay = delay;
        }
    }

    // A large source that waits for the driver held up all the others behind it, and every one kept its text meanwhile.
    [Fact]
    public void WhatWaitsToBeStoredTakesNoMemoryAndASmallOneDoesNotWaitForALargeOne()
    {
        if (!RequireDevice()) return;
        var filler = string.Concat(Enumerable.Range(0, MetalCompileScheduler.HeavySourceLength / 16).Select(static line => $"// line {line,8}\n"));
        var large = PixelSource + "\n" + filler;
        Assert.True(large.Length >= MetalCompileScheduler.HeavySourceLength);
        var largeKey = MetalBinaryArchive.LibraryKey(large, usesPerVertexInputs: false);
        var smallKey = MetalBinaryArchive.LibraryKey(PixelSource, usesPerVertexInputs: false);
        var delay = MetalUnstoredLibraries.Delay;
        MetalUnstoredLibraries.Delay = TimeSpan.FromHours(1);
        try
        {
            using var archive = MetalBinaryArchive.Open(_root, Device.Value, "translator-a", Budget);
            var guess = MetalCompileScheduler.Shared.EnterGuess(MetalCompileScheduler.HeavySourceLength, static () => false);
            Task<int> drain;
            try
            {
                MetalUnstoredLibraries.Note(archive, Device.Value, largeKey, large, usesPerVertexInputs: false);
                MetalUnstoredLibraries.Note(archive, Device.Value, smallKey, PixelSource, usesPerVertexInputs: false);
                Assert.True(MetalUnstoredLibraries.IsWaiting(largeKey) && MetalUnstoredLibraries.IsWaiting(smallKey));
                Assert.Equal(0, MetalUnstoredLibraries.Waiting.Bytes);

                drain = Task.Factory.StartNew(static () => MetalUnstoredLibraries.Drain(TimeSpan.Zero), TaskCreationOptions.LongRunning);
                Assert.True(SpinWait.SpinUntil(() => archive.IsStored(smallKey), TimeSpan.FromSeconds(30)));
                Assert.False(archive.IsStored(largeKey));
                Assert.False(drain.IsCompleted);
            }
            finally
            {
                guess.Dispose();
            }

            Assert.True(drain.Wait(TimeSpan.FromSeconds(60)));
            Assert.True(archive.IsStored(largeKey));
            Assert.False(MetalUnstoredLibraries.IsWaiting(largeKey) || MetalUnstoredLibraries.IsWaiting(smallKey));
        }
        finally
        {
            MetalUnstoredLibraries.Delay = delay;
        }
    }

    [Fact]
    public void ALibraryAPipelineStoredIsLetGoBeforeItIsDue()
    {
        if (!RequireDevice()) return;
        var key = MetalBinaryArchive.LibraryKey(PixelSource, usesPerVertexInputs: false);
        var delay = MetalUnstoredLibraries.Delay;
        MetalUnstoredLibraries.Delay = TimeSpan.FromHours(1);
        try
        {
            using var archive = MetalBinaryArchive.Open(_root, Device.Value, "translator-a", Budget);
            MetalUnstoredLibraries.Note(archive, Device.Value, key, PixelSource, usesPerVertexInputs: false);
            MetalUnstoredLibraries.Drain(TimeSpan.FromHours(1));
            Assert.True(MetalUnstoredLibraries.IsWaiting(key));

            Assert.True(Store(archive, PixelSource, "gen5_ps", Gen5MslStage.Pixel, key) > 0);
            // What the thread asks for while the guest is held.
            Assert.Equal(0, MetalUnstoredLibraries.Drain(TimeSpan.MaxValue));
            Assert.False(MetalUnstoredLibraries.IsWaiting(key));
        }
        finally
        {
            MetalUnstoredLibraries.Delay = delay;
        }
    }

    private static long Store(MetalBinaryArchive archive, string source, string entry, Gen5MslStage stage, UInt128 key)
    {
        var bytes = MetalStaticPrecompile.Store(archive, Device.Value, new Gen5MslShader(source, entry, stage, 1), key, out var error);
        Assert.True(error is null, error);
        return bytes;
    }

    private void WriteComputeLibrary(nint device, UInt128 key)
    {
        var library = Compile(ComputeSource);
        var function = Function(library, "gen5_cs");
        using var writing = MetalBinaryArchive.Open(_root, device, "translator-a", Budget);
        writing.CaptureCompute(key, function);
        writing.Flush(wait: true);
        Release(function, library);
    }

    // Metal keeps the folder it collects an archive in; a title's first run left thousands. A pipeline this process
    // built before the archive got it, which is how a title's arrive, is collected only while the archive is serialized.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NoArchiveLeavesItsScratchFolderBehind(bool builtBefore)
    {
        if (!RequireDevice()) return;
        // Shaders no process built before: Metal remembers across processes which pipelines it knows.
        var vertexSource = VertexSource.Replace("0.25f", $"0.{Random.Shared.Next(1_000_000, 10_000_000)}f", StringComparison.Ordinal);
        Assert.NotEqual(VertexSource, vertexSource);
        var library = Compile(ComputeSource);
        var function = Function(library, "gen5_cs");
        var vertexLibrary = Compile(vertexSource);
        var pixelLibrary = Compile(PixelSource);
        var descriptor = RenderDescriptor(Function(vertexLibrary, "gen5_vs"), Function(pixelLibrary, "gen5_ps"));
        var second = RenderDescriptor(Function(vertexLibrary, "gen5_vs"), Function(pixelLibrary, "gen5_ps"), PixelFormatBgra8Unorm);
        var vertexKey = MetalBinaryArchive.LibraryKey(vertexSource, usesPerVertexInputs: false);
        var pixelKey = MetalBinaryArchive.LibraryKey(PixelSource, usesPerVertexInputs: false);
        if (builtBefore)
        {
            foreach (var used in new[] { descriptor, second })
            {
                var state = NewRender(used, 0, 0);
                Assert.NotEqual(0, state);
                Release(state);
            }
        }

        var folders = new System.Collections.Concurrent.ConcurrentDictionary<string, byte>();
        MetalArchiverFolder.Found = folder => folders.TryAdd(folder, 0);
        try
        {
            // Released with a pipeline in it and never serialized.
            nint error = 0;
            var archiveDescriptor = New("MTLBinaryArchiveDescriptor");
            var dropped = MetalNative.Send(Device.Value, MetalNative.Selector("newBinaryArchiveWithDescriptor:error:"), archiveDescriptor, ref error);
            Assert.Null(MetalArchiverFolder.Of(dropped));
            MetalNative.Send(dropped, MetalNative.Selector("addRenderPipelineFunctionsWithDescriptor:error:"), descriptor, ref error);
            var folder = MetalArchiverFolder.Of(dropped);
            Assert.Equal(!builtBefore, folder is not null);
            folder = MetalArchiverFolder.ForSerializing(dropped);
            Assert.True(System.IO.Directory.Exists(folder), folder ?? "no folder");
            MetalArchiverFolder.Release(dropped);
            Assert.False(System.IO.Directory.Exists(folder), folder);

            using (var writing = MetalBinaryArchive.Open(_root, Device.Value, "translator-a", Budget))
            {
                Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
                writing.CaptureCompute(MetalBinaryArchive.LibraryKey(ComputeSource, usesPerVertexInputs: false), function);
                writing.NoteRenderPipeline(descriptor, MetalBinaryArchive.PipelineKind.Render, vertexKey, pixelKey, missed: true);
                writing.Flush(wait: true);
                // The segment stays open and collects its next pipeline in another folder.
                writing.NoteRenderPipeline(second, MetalBinaryArchive.PipelineKind.Render, vertexKey, pixelKey, missed: true);
                writing.Flush(wait: true);
                Assert.Equal(2, writing.Counters.PipelinesAdded);
                Assert.Equal(3, writing.Counters.LibrariesWritten);
            }

            // The dropped archive's, the compute library's, the render pipeline's (one archive for both
            // stages' library files) and the segment's two.
            Assert.Equal(5, folders.Count);
            Assert.Empty(folders.Keys.Where(System.IO.Directory.Exists));
            Release(archiveDescriptor);
        }
        finally
        {
            MetalArchiverFolder.Found = null;
        }

        using var reading = MetalBinaryArchive.Open(_root, Device.Value, "translator-a", Budget);
        Assert.True(reading.WaitLoaded(TimeSpan.FromSeconds(10)));
        var archives = reading.AcquirePipelineArchives(vertexKey, pixelKey);
        Assert.NotEqual(0, archives);
        foreach (var stored in new[] { descriptor, second })
        {
            var state = NewRender(stored, archives, MetalBinaryArchive.FailOnBinaryArchiveMiss);
            Assert.NotEqual(0, state);
            Release(state);
        }

        Release(archives, second, descriptor, function, library, vertexLibrary, pixelLibrary);
    }

    private static nint Compile(string source)
    {
        var library = MetalRenderHost.TryCompileLibrary(Device.Value, source, usesPerVertexInputs: false, out var error);
        Assert.True(library != 0, error);
        return library;
    }

    private static nint Function(nint library, string name)
    {
        var function = MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString(name));
        Assert.NotEqual(0, function);
        return function;
    }

    private static nint NewComputeFromArchive(nint function, nint archive)
    {
        var descriptor = New("MTLComputePipelineDescriptor");
        MetalNative.SendVoid(descriptor, MetalNative.Selector("setComputeFunction:"), function);
        MetalNative.SendVoid(
            descriptor,
            MetalNative.Selector("setBinaryArchives:"),
            MetalNative.Send(MetalNative.Class("NSArray"), MetalNative.Selector("arrayWithObject:"), archive));
        nint error = 0;
        var state = MetalNative.SendNewMeshPipeline(
            Device.Value,
            MetalNative.Selector("newComputePipelineStateWithDescriptor:options:reflection:error:"),
            descriptor,
            MetalBinaryArchive.FailOnBinaryArchiveMiss,
            0,
            ref error);
        MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
        return state;
    }

    private static nint RenderDescriptor(nint vertex, nint fragment, nuint format = PixelFormatRgba8Unorm)
    {
        var descriptor = New("MTLRenderPipelineDescriptor");
        MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexFunction:"), vertex);
        MetalNative.SendVoid(descriptor, MetalNative.Selector("setFragmentFunction:"), fragment);
        var attachment = MetalNative.SendAtIndex(
            MetalNative.Send(descriptor, MetalNative.Selector("colorAttachments")), MetalNative.Selector("objectAtIndexedSubscript:"), 0);
        MetalNative.SendVoidNUInt(attachment, MetalNative.Selector("setPixelFormat:"), format);
        return descriptor;
    }

    private static nint NewRender(nint descriptor, nint archives, nuint options)
    {
        MetalNative.SendVoid(descriptor, MetalNative.Selector("setBinaryArchives:"), archives);
        nint error = 0;
        var state = MetalNative.SendNewMeshPipeline(
            Device.Value,
            MetalNative.Selector("newRenderPipelineStateWithDescriptor:options:reflection:error:"),
            descriptor,
            options,
            0,
            ref error);
        MetalNative.SendVoid(descriptor, MetalNative.Selector("setBinaryArchives:"), 0);
        return state;
    }

    private static uint[] RunCompute(nint state)
    {
        var device = Device.Value;
        var queue = MetalQueue.Create(device);
        var buffer = MetalNative.SendNewBuffer(device, MetalNative.Selector("newBufferWithLength:options:"), Threads * sizeof(uint), 0);
        var commands = queue.NewCommandBuffer();
        var encoder = commands.ComputeEncoder();
        encoder.SetComputePipelineState(state);
        encoder.SetBuffer(MetalStage.Compute, buffer, 0, 0);
        encoder.DispatchThreads(
            new MtlSize { Width = Threads, Height = 1, Depth = 1 },
            new MtlSize { Width = 64, Height = 1, Depth = 1 });
        encoder.EndEncoding();
        commands.Commit();
        commands.WaitUntilCompleted();
        uint[] result;
        unsafe
        {
            result = new ReadOnlySpan<uint>((void*)MetalNative.Send(buffer, MetalNative.Selector("contents")), (int)Threads).ToArray();
        }

        Release(buffer);
        queue.Release();
        return result;
    }

    private static byte[] Draw(nint state)
    {
        var device = Device.Value;
        var queue = MetalQueue.Create(device);
        var textureDescriptor = MetalNative.SendTextureDescriptor(
            MetalNative.Class("MTLTextureDescriptor"),
            MetalNative.Selector("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
            PixelFormatRgba8Unorm,
            Side,
            Side,
            false);
        MetalNative.SendVoidNUInt(textureDescriptor, MetalNative.Selector("setUsage:"), 4 | 1);
        MetalNative.SendVoidNUInt(textureDescriptor, MetalNative.Selector("setStorageMode:"), 0);
        var texture = MetalNative.Send(device, MetalNative.Selector("newTextureWithDescriptor:"), textureDescriptor);
        var pass = MetalNative.Send(MetalNative.Class("MTLRenderPassDescriptor"), MetalNative.Selector("renderPassDescriptor"));
        var attachment = MetalNative.SendAtIndex(
            MetalNative.Send(pass, MetalNative.Selector("colorAttachments")), MetalNative.Selector("objectAtIndexedSubscript:"), 0);
        MetalNative.SendVoid(attachment, MetalNative.Selector("setTexture:"), texture);
        MetalNative.SendVoidNUInt(attachment, MetalNative.Selector("setLoadAction:"), 2);
        MetalNative.SendVoidClearColor(attachment, MetalNative.Selector("setClearColor:"), default);
        MetalNative.SendVoidNUInt(attachment, MetalNative.Selector("setStoreAction:"), 1);
        var commands = queue.NewCommandBuffer();
        var encoder = commands.RenderEncoder(pass);
        encoder.SetRenderPipelineState(state);
        encoder.DrawInstanced(3, 0, 3, 1);
        encoder.EndEncoding();
        commands.Commit();
        commands.WaitUntilCompleted();
        var pixels = new byte[Side * Side * 4];
        unsafe
        {
            fixed (byte* bytes = pixels)
            {
                SendGetBytes(
                    texture,
                    MetalNative.Selector("getBytes:bytesPerRow:fromRegion:mipmapLevel:"),
                    (nint)bytes,
                    Side * 4,
                    new MtlRegion { Width = Side, Height = Side, Depth = 1 },
                    0);
            }
        }

        Release(texture);
        queue.Release();
        return pixels;
    }

    private static nint New(string className) =>
        MetalNative.Send(MetalNative.Send(MetalNative.Class(className), MetalNative.Selector("alloc")), MetalNative.Selector("init"));

    private static void Release(params nint[] objects)
    {
        foreach (var value in objects)
        {
            if (value != 0)
            {
                MetalNative.SendVoid(value, MetalNative.Selector("release"));
            }
        }
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Archive pipelines are built on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static extern void SendGetBytes(
        nint receiver, nint selector, nint bytes, nuint bytesPerRow, MtlRegion region, nuint mipmapLevel);
}
