// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The pipeline classes Astro Bot's failed archive writes named (no fragment stage, mesh) are
/// stored and load at the next start, and a segment the archiver refuses whole says how its
/// recovery ended: rewritten fresh, in pieces, without refused pipelines, or not saved (the
/// earlier file kept). Device work is behind the exclusive device gate.
/// </summary>
public sealed class MetalBinaryArchiveUnpackableTests(ITestOutputHelper output) : IDisposable
{
    private const nuint PixelFormatRgba8Unorm = 70;
    private const nuint PixelFormatBgra8Unorm = 80;
    private const nuint PixelFormatRgba16Float = 115;
    private const nuint PixelFormatDepth32Float = 252;

    private const string Source = """
        #include <metal_stdlib>
        using namespace metal;
        struct Gen5VsOut { float4 position [[position]]; float4 attr0 [[user(locn0)]]; };
        vertex Gen5VsOut gen5_vs(uint id [[vertex_id]])
        {
            const float2 corners[3] = { float2(-0.9f, -0.8f), float2(0.85f, -0.6f), float2(-0.2f, 0.9f) };
            Gen5VsOut out;
            out.position = float4(corners[id], 0.5f, 1.0f);
            out.attr0 = float4(corners[id] * 0.5f + 0.5f, 0.25f, 1.0f);
            return out;
        }
        fragment float4 gen5_ps(Gen5VsOut in [[stage_in]])
        {
            return float4(sin(in.attr0.xyz * 3.1f) * 0.5f + 0.5f, 1.0f);
        }
        using Gen5Mesh = metal::mesh<Gen5VsOut, void, 3, 1, topology::triangle>;
        [[mesh]] void gen5_ms(Gen5Mesh out, uint tid [[thread_index_in_threadgroup]])
        {
            const float2 corners[3] = { float2(-0.9f, -0.8f), float2(0.85f, -0.6f), float2(-0.2f, 0.9f) };
            if (tid < 3)
            {
                Gen5VsOut v;
                v.position = float4(corners[tid], 0.5f, 1.0f);
                v.attr0 = float4(corners[tid], 0.0f, 1.0f);
                out.set_vertex(tid, v);
                out.set_index(tid, tid);
            }
            if (tid == 0) { out.set_primitive_count(1); }
        }
        """;

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    private readonly string _root = Path.Combine(Path.GetTempPath(), $"sharpemu-archive-unpackable-{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (System.IO.Directory.Exists(_root))
        {
            System.IO.Directory.Delete(_root, recursive: true);
        }
    }

    private const MetalBinaryArchive.PipelineKind RenderKind = MetalBinaryArchive.PipelineKind.Render;
    private const MetalBinaryArchive.PipelineKind MeshKind = MetalBinaryArchive.PipelineKind.Mesh;
    private const string Translator = "translator-a";
    private const long Budget = 64L << 20;
    private static readonly UInt128 VertexKey = 0x11;
    private static readonly UInt128 PixelKey = 0x22;
    private static readonly UInt128 MeshKey = 0x33;

    // One pipeline of the set: its stages by name (null: none) and its targets.
    private readonly record struct Shape(MetalBinaryArchive.PipelineKind Kind, string Stage, string? Pixel, nuint Color, nuint Depth)
    {
        public UInt128 StageKey => Kind == MeshKind ? MeshKey : VertexKey;
        public UInt128 PixelKeyOrNone => Pixel is null ? default : PixelKey;
    }

    // An ordinary pipeline, the same vertex function without a fragment stage (colour and
    // depth-only), and a mesh pipeline: the classes Astro Bot's failed archive writes named
    // ("expecting 'fragment' stage", "missing 'vertex' stage"). The archiver packs them all.
    private static readonly Shape[] MixedSet =
    [
        new(RenderKind, "gen5_vs", "gen5_ps", PixelFormatRgba8Unorm, 0),
        new(RenderKind, "gen5_vs", null, PixelFormatRgba8Unorm, 0),
        new(RenderKind, "gen5_vs", null, 0, PixelFormatDepth32Float),
        new(MeshKind, "gen5_ms", "gen5_ps", PixelFormatRgba8Unorm, 0),
        new(RenderKind, "gen5_vs", "gen5_ps", PixelFormatBgra8Unorm, PixelFormatDepth32Float),
        new(MeshKind, "gen5_ms", "gen5_ps", PixelFormatRgba16Float, 0),
    ];

    // Written over two flushes (the second serializes an archive serialized before), every
    // pipeline of the mixed set is made at the next start from library files and the segment
    // alone: no library compiled from MSL, no pipeline compiled (FailOnBinaryArchiveMiss).
    [Fact]
    public void EveryPipelineOfAMixedSetLoadsFromTheArchiveAtTheNextStartWithoutCompilingMsl()
    {
        if (!RequireDevice()) return;
        var library = Compile(Source);
        using (var writing = MetalBinaryArchive.Open(_root, Device.Value, Translator, Budget))
        {
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            Note(writing, library, MixedSet[..3]);
            Assert.True(writing.Flush(wait: true, Timeout.InfiniteTimeSpan));
            Note(writing, library, MixedSet[3..]);
            Assert.True(writing.Flush(wait: true, Timeout.InfiniteTimeSpan));
            Assert.Equal(MixedSet.Length, writing.Counters.PipelinesAdded);
            Assert.Equal(0, writing.SegmentCounters.PipelinesRefused);
            Assert.Equal((0L, 0L, 0L, 0L), writing.SegmentRecovery);
        }

        Release(library);
        Assert.Equal(MixedSet.Length, LoadFromArchive(MixedSet));
    }

    // The archiver refuses the segment whole once and takes the same pipelines in a fresh
    // archive: one line says so with the archiver's text, not as a warning, and nothing is lost.
    [Fact]
    public void ASegmentRewrittenFromAFreshArchiveSaysSoAndLosesNothing()
    {
        if (!RequireDevice()) return;
        var outcome = WriteWith(MixedSet, archive => archive.RefusesNextSegmentWrites = 1, out var recovery);
        Assert.Equal((1L, 0L, 0L, 0L), recovery);
        Assert.Equal(
            $"[METAL-V2][ARCHIVE] A pipeline segment could not be written whole (the archiver refused the archive whole (test)); " +
            $"rewritten from a fresh archive: {MixedSet.Length} pipelines saved, 0 not.",
            outcome);
        Assert.Equal(MixedSet.Length, LoadFromArchive(MixedSet));
    }

    [Fact]
    public void ASegmentWrittenInPiecesSaysSoAndLosesNothing()
    {
        if (!RequireDevice()) return;
        var outcome = WriteWith(MixedSet, archive => archive.RefusesArchivesOver = 2, out var recovery);
        Assert.Equal((0L, 1L, 0L, 0L), recovery);
        Assert.EndsWith($"; written in pieces: {MixedSet.Length} pipelines saved, 0 not.", outcome);
        Assert.DoesNotContain("[WARN]", outcome);
        Assert.Equal(MixedSet.Length, LoadFromArchive(MixedSet));
    }

    // A pipeline the archiver refuses alone is not persisted: counted lost, and a warning.
    [Fact]
    public void ARefusedPipelineIsCountedLostAndWarned()
    {
        if (!RequireDevice()) return;
        nint refused = 0;
        var outcome = WriteWith(MixedSet, archive => archive.RefusedByArchiver = descriptor =>
        {
            if (refused == 0)
            {
                refused = descriptor;
            }

            return descriptor == refused;
        }, out var recovery);
        Assert.Equal((0L, 0L, 0L, 1L), recovery);
        Assert.StartsWith("[METAL-V2][ARCHIVE][WARN] A pipeline segment could not be written whole (a pipeline was refused (test)); ", outcome);
        Assert.EndsWith($"written without the pipelines the archiver refuses alone: {MixedSet.Length - 1} pipelines saved, 1 not.", outcome);
        Assert.Equal(MixedSet.Length - 1, LoadFromArchive(MixedSet));
    }

    // Archiving it takes the compiler service, and every compile beside it, down: it is tried in one start, not in each.
    [Fact]
    public void APipelineTheCompilerCrashesOnIsNotArchivedByALaterStart()
    {
        if (!RequireDevice()) return;
        var library = Compile(Source);
        foreach (var known in (ReadOnlySpan<int>)[0, 1])
        {
            nint crashing = 0;
            var tried = 0;
            using var writing = MetalBinaryArchive.Open(_root, Device.Value, $"{Translator}-{known}", Budget);
            writing.CompilerLossForTest = descriptor =>
            {
                crashing = crashing == 0 ? descriptor : crashing;
                tried += descriptor == crashing ? 1 : 0;
                return known == 0 && descriptor == crashing ? MetalCompilerLoss.Crashes : MetalCompilerLoss.None;
            };
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            Note(writing, library, MixedSet);
            Assert.True(writing.Flush(wait: true, Timeout.InfiniteTimeSpan));
            Assert.Equal(MixedSet.Length - 1, writing.Counters.PipelinesAdded);
            Assert.Equal(known, writing.CapturesKnownToCrash);
            if (known == 0)
            {
                // Once for the segment; not again for its libraries.
                Assert.Equal(1, tried);
            }
        }

        Release(library);
        Assert.Single(System.IO.Directory.GetFiles(_root, MetalCrashingPipelines.FileName, SearchOption.AllDirectories));
    }

    // One the service went away on while macOS was short of memory: the next start archives it like the others, unless the
    // service goes away on it there too. Then no later one tries it.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void APipelineTheServiceWentAwayOnForNoKnownReasonIsTriedAgainByTheNextStart(bool again)
    {
        if (!RequireDevice()) return;
        var library = Compile(Source);
        for (var start = 0; start < 3; start++)
        {
            nint suspected = 0;
            using var writing = MetalBinaryArchive.Open(_root, Device.Value, $"{Translator}-{start}", Budget);
            writing.CompilerLossForTest = descriptor =>
            {
                suspected = suspected == 0 ? descriptor : suspected;
                return descriptor == suspected && (start == 0 || (again && start == 1)) ? MetalCompilerLoss.Unexplained : MetalCompilerLoss.None;
            };
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            Note(writing, library, MixedSet);
            Assert.True(writing.Flush(wait: true, Timeout.InfiniteTimeSpan));
            Assert.Equal(MixedSet.Length - (start == 0 || again ? 1 : 0), writing.Counters.PipelinesAdded);
            Assert.Equal(again && start == 2 ? 1 : 0, writing.CapturesKnownToCrash);
        }

        Release(library);
    }

    [Fact]
    public void ALibraryIsListedOnceTwoStartsLostTheServiceOnItOrOneHasProvenIt()
    {
        var directory = System.IO.Directory.CreateDirectory(_root).FullName;
        MetalCrashingPipelines Start() => new(directory);

        // A loss that has another explanation is this start's reason to leave the pipeline alone, and no later one's.
        var first = Start();
        Assert.False(first.Add(VertexKey, "suspected", MetalCompilerLoss.Unexplained));
        Assert.False(first.Add(VertexKey, "again in the same start", MetalCompilerLoss.Unexplained));
        Assert.False(first.Add(PixelKey, "suspected and then built", MetalCompilerLoss.Unexplained));
        Assert.True(first.Contains(VertexKey));
        Assert.False(first.IsListed(VertexKey));
        Assert.Equal(0, Start().Count);

        // The service answers for one of them in the second start, and goes away on the other again.
        var second = Start();
        Assert.False(second.Contains(VertexKey) || second.Contains(PixelKey));
        second.Clear(PixelKey);
        Assert.True(second.Add(VertexKey, "suspected twice", MetalCompilerLoss.Unexplained));
        Assert.True(second.IsListed(VertexKey));

        var third = Start();
        Assert.True(third.Contains(VertexKey) && third.IsListed(VertexKey));
        Assert.Equal(1, third.Count);
        // Cleared, so this loss is a first one again; and a proven one needs no second start.
        Assert.False(third.Add(PixelKey, "suspected anew", MetalCompilerLoss.Unexplained));
        Assert.True(third.Add(MeshKey, "proven", MetalCompilerLoss.Crashes));
        Assert.True(Start().Contains(MeshKey));
        Assert.False(Start().Contains(PixelKey));
    }

    [Fact]
    public void ALibraryTheCompilerCrashesOnIsKnownToALaterStart()
    {
        var directory = System.IO.Directory.CreateDirectory(_root).FullName;
        var crashing = new MetalCrashingPipelines(directory);
        Assert.False(crashing.Contains(VertexKey));
        crashing.Add(VertexKey, "Compute library\nof two lines", MetalCompilerLoss.Crashes);
        crashing.Add(VertexKey, "again", MetalCompilerLoss.Crashes);
        crashing.Add(default, "no key", MetalCompilerLoss.Crashes);
        crashing.Add(PixelKey, "no loss", MetalCompilerLoss.None);
        Assert.True(crashing.Contains(VertexKey));

        var later = new MetalCrashingPipelines(directory);
        Assert.Equal(1, later.Count);
        Assert.True(later.Contains(VertexKey));
        Assert.False(later.Contains(PixelKey));
        Assert.Single(File.ReadAllLines(Path.Combine(directory, MetalCrashingPipelines.FileName)));
    }

    // A write nothing of which is saved leaves the segment's earlier file in place: the
    // pipelines of the first flush still load at the next start, the second flush's are lost.
    [Fact]
    public void AFailedWriteKeepsTheEarlierFileAndCountsOnlyTheNewPipelinesLost()
    {
        if (!RequireDevice()) return;
        var library = Compile(Source);
        string? outcome;
        (long, long, long, long) recovery;
        using (var writing = MetalBinaryArchive.Open(_root, Device.Value, Translator, Budget))
        {
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            writing.PeriodicFlush = TimeSpan.MaxValue; // the writes counted are the ones asked for
            Note(writing, library, MixedSet[..3]);
            Assert.True(writing.Flush(wait: true, Timeout.InfiniteTimeSpan));
            writing.RefusedByArchiver = _ => true;
            Note(writing, library, MixedSet[3..]);
            Assert.True(writing.Flush(wait: true, Timeout.InfiniteTimeSpan));
            outcome = writing.LastRecoveryOutcome;
            recovery = writing.SegmentRecovery;
        }

        Release(library);
        output.WriteLine(outcome);
        Assert.Equal((0L, 0L, 1L, 3L), recovery);
        Assert.StartsWith("[METAL-V2][ARCHIVE][WARN] ", outcome);
        Assert.EndsWith("not saved: 3 of 6 pipelines are in no file (3 kept by the segment's earlier write).", outcome);
        Assert.Equal(3, LoadFromArchive(MixedSet));
    }

    private string WriteWith(Shape[] shapes, Action<MetalBinaryArchive> seam, out (long, long, long, long) recovery)
    {
        var library = Compile(Source);
        try
        {
            using var writing = MetalBinaryArchive.Open(_root, Device.Value, Translator, Budget);
            Assert.True(writing.WaitLoaded(TimeSpan.FromSeconds(10)));
            writing.PeriodicFlush = TimeSpan.MaxValue; // the writes counted are the ones asked for
            seam(writing);
            Note(writing, library, shapes);
            Assert.True(writing.Flush(wait: true, Timeout.InfiniteTimeSpan));
            recovery = writing.SegmentRecovery;
            output.WriteLine(writing.LastRecoveryOutcome);
            return Assert.IsType<string>(writing.LastRecoveryOutcome);
        }
        finally
        {
            Release(library);
        }
    }

    private static void Note(MetalBinaryArchive archive, nint library, Shape[] shapes)
    {
        foreach (var shape in shapes)
        {
            var descriptor = Descriptor(library, shape);
            archive.NoteRenderPipeline(descriptor, shape.Kind, shape.StageKey, shape.PixelKeyOrNone, missed: true);
            Release(descriptor);
        }
    }

    // A fresh start: each stage's library from its file (a miss would be compiled from MSL),
    // each pipeline from the segment of its pair or not at all. How many were made.
    private int LoadFromArchive(Shape[] shapes)
    {
        using var reading = MetalBinaryArchive.Open(_root, Device.Value, Translator, Budget);
        Assert.True(reading.WaitLoaded(TimeSpan.FromSeconds(10)));
        var libraries = new Dictionary<UInt128, nint>();
        nint LibraryOf(UInt128 key)
        {
            if (!libraries.TryGetValue(key, out var library))
            {
                library = reading.TryLoadLibrary(key);
                Assert.True(library != 0, $"library {key:x} was compiled from MSL, not loaded");
                libraries[key] = library;
            }

            return library;
        }

        var made = 0;
        foreach (var shape in shapes)
        {
            var stage = Function(LibraryOf(shape.StageKey), shape.Stage);
            var pixel = shape.Pixel is null ? 0 : Function(LibraryOf(PixelKey), shape.Pixel);
            var descriptor = Descriptor(shape, stage, pixel);
            var archives = reading.AcquirePipelineArchives(shape.StageKey, shape.PixelKeyOrNone);
            nint state = 0;
            if (archives != 0)
            {
                MetalNative.SendVoid(descriptor, MetalNative.Selector("setBinaryArchives:"), archives);
                nint error = 0;
                state = MetalNative.SendNewMeshPipeline(
                    Device.Value,
                    MetalNative.Selector(shape.Kind == MeshKind
                        ? "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:"
                        : "newRenderPipelineStateWithDescriptor:options:reflection:error:"),
                    descriptor,
                    MetalBinaryArchive.FailOnBinaryArchiveMiss,
                    0,
                    ref error);
                output.WriteLine($"{shape}: {(state != 0 ? "from the archive" : MetalNative.DescribeError(error))}");
            }

            made += state != 0 ? 1 : 0;
            Release(state, archives, descriptor, pixel, stage);
        }

        Assert.Equal((0, 0), (reading.Counters.LibraryMisses, reading.Counters.Rejected));
        foreach (var library in libraries.Values)
        {
            Release(library);
        }

        return made;
    }

    private static nint Descriptor(nint library, Shape shape)
    {
        var stage = Function(library, shape.Stage);
        var pixel = shape.Pixel is null ? 0 : Function(library, shape.Pixel);
        var descriptor = Descriptor(shape, stage, pixel);
        Release(pixel, stage);
        return descriptor;
    }

    private static nint Descriptor(Shape shape, nint stage, nint pixel) =>
        shape.Kind == MeshKind ? Mesh(stage, pixel, shape.Color, shape.Depth) : Render(stage, pixel, shape.Color, shape.Depth);

    private static nint Render(nint vertex, nint fragment, nuint color, nuint depth)
    {
        var descriptor = New("MTLRenderPipelineDescriptor");
        MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexFunction:"), vertex);
        if (fragment != 0)
        {
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setFragmentFunction:"), fragment);
        }

        if (color != 0)
        {
            var attachment = MetalNative.SendAtIndex(
                MetalNative.Send(descriptor, MetalNative.Selector("colorAttachments")), MetalNative.Selector("objectAtIndexedSubscript:"), 0);
            MetalNative.SendVoidNUInt(attachment, MetalNative.Selector("setPixelFormat:"), color);
        }

        if (depth != 0)
        {
            MetalNative.SendVoidNUInt(descriptor, MetalNative.Selector("setDepthAttachmentPixelFormat:"), depth);
        }

        return descriptor;
    }

    private static nint Mesh(nint mesh, nint fragment, nuint color, nuint depth)
    {
        var descriptor = New("MTLMeshRenderPipelineDescriptor");
        MetalNative.SendVoid(descriptor, MetalNative.Selector("setMeshFunction:"), mesh);
        if (fragment != 0)
        {
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setFragmentFunction:"), fragment);
        }

        if (color != 0)
        {
            var attachment = MetalNative.SendAtIndex(
                MetalNative.Send(descriptor, MetalNative.Selector("colorAttachments")), MetalNative.Selector("objectAtIndexedSubscript:"), 0);
            MetalNative.SendVoidNUInt(attachment, MetalNative.Selector("setPixelFormat:"), color);
        }

        if (depth != 0)
        {
            MetalNative.SendVoidNUInt(descriptor, MetalNative.Selector("setDepthAttachmentPixelFormat:"), depth);
        }

        return descriptor;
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
}
