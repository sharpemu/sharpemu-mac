// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Tests.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// What the verify modes of the take repair and the resolve delta compare with, and what either does when the program cache
// state moves while it reads. A stage is planted that wrongly answers "current": its read proof is another draw's, whose words
// did not move, while its own descriptor was written.
public sealed partial class KeptStageInputsTests
{
    private static uint MovedBuffer => unchecked((uint)(StreamBase + 0x900));

    private sealed class ProofMode : IDisposable
    {
        private readonly ResourceMaterializer.ReadProofMode _saved = ResourceMaterializer.ReadProofs;

        public ProofMode() => ResourceMaterializer.ReadProofs = ResourceMaterializer.ReadProofMode.On;

        public void Dispose() => ResourceMaterializer.ReadProofs = _saved;
    }

    private sealed class DeltaMode : IDisposable
    {
        private readonly ResolveDelta.DeltaMode _saved = ResolveDelta.Mode;

        public DeltaMode(ResolveDelta.DeltaMode mode) => ResolveDelta.Mode = mode;

        public void Dispose() => ResolveDelta.Mode = _saved;
    }

    // Draw jobs over the tables of TableShapeCache, each submitted right after the one before it.
    private sealed class DeltaDraws : IDisposable
    {
        private readonly RecordingRenderHost _host = new();
        private readonly RenderExecutor _executor;
        private readonly ParallelProgramPrefetch _prefetch;
        private readonly RegisterBanks _banks;
        private readonly object _queue = new();

        public DeltaDraws(ShaderPipelineCache cache, RegisterBanks banks)
        {
            DrawToATarget(banks);
            _banks = banks;
            _executor = new RenderExecutor(_host, cache);
            _prefetch = new ParallelProgramPrefetch(_executor, _host, new RefusingHost());
            _ = ResolveDelta.TakeReport();
            _ = GpuFatal.TakeSpeculativeVerifyFailures();
        }

        public ParallelProgramPrefetch.Job Draw()
        {
            var job = _prefetch.SubmitDrawAhead(_banks.Snapshot(), 0, 0, source: new DrawJobSource(_queue, 7));
            Assert.True(Task.Run(_prefetch.WaitIdle).Wait(TimeSpan.FromSeconds(20)));
            return job;
        }

        public GraphicsPrograms Own(ParallelProgramPrefetch.Job job) => _executor.ResolveGraphicsPrograms(job.Banks, in job.Inputs);

        public void Dispose() => _prefetch.Dispose();
    }

    // The pixel stage of programs answers "current" from here on, whatever its descriptor (ShapeDescriptor(0)) holds, and the
    // descriptor is written.
    private void PlantStalePixelStage(ShaderPipelineCache cache, GraphicsPrograms programs)
    {
        // Another draw of the same program, kept by the memo at its second miss at the latest. The memo's hit on it evaluates its
        // stage again and records what it read.
        PointPixelAt(ShapeDescriptor(1));
        _ = Programs(cache, pixelActive: true);
        var other = Programs(cache, pixelActive: true);
        Assert.Same(other, Programs(cache, pixelActive: true));
        var proof = ResourceMaterializer.ReadProofOf(other.PixelInput.Stage.Resources);
        Assert.NotNull(proof);
        PointPixelAt(ShapeDescriptor(0));
        ResourceMaterializer.SetReadProofForTest(programs.PixelInput.Stage.Resources, proof);
        _guest.WriteWords(ShapeDescriptor(0), PipelineTestGuest.BufferDescriptor(StreamBase + 0x900, 16, 4, Format32x4Float));
    }

    private static void AssertHolds(GraphicsPrograms programs, uint buffer) =>
        Assert.Contains(programs.PixelInput.Stage.Resources.Buffers, words => words[0] == buffer);

    // warm: the memo holds the draw's key, with the planted stage. Otherwise the key is new to it.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TakeRepair_VerifyCatchesAStaleStage(bool warm)
    {
        using var proofs = new ProofMode();
        using var repair = new RepairMode(2);
        _guest.Host.ComparesGuestWords = true;
        using var draw = Refused(TakeRefusedFor.OwnershipAhead, out var cache, admitSeen: false);
        var stale = draw.Job.Programs!;
        PlantStalePixelStage(cache, stale);
        if (warm)
        {
            // The draw's usual resolution is fooled as the repair is.
            Assert.Same(stale, draw.Own());
        }
        else
        {
            cache.ResolveMemoMode = ResolveMemoMode.On;
        }

        var failure = Assert.ThrowsAny<Exception>(draw.Take);
        Assert.Contains("[GPU][TAKE_REPAIR] verify mismatch", failure.Message);
        AssertHolds(stale, ShapeBuffer(0));
        var report = draw.Report();
        Assert.Equal((1, 1, 0, 0), (CountOf(report, "repaired"), CountOf(report, "verified"), CountOf(report, "verify_raced"), CountOf(report, "verify_replanned")));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ResolveDelta_VerifyCatchesAStaleStage(bool warm)
    {
        using var proofs = new ProofMode();
        using var mode = new DeltaMode(ResolveDelta.DeltaMode.Verify);
        _guest.Host.ComparesGuestWords = true;
        var cache = TableShapeCache(ResolveMemoMode.On);
        cache.ResolveMemoAdmitSeen = false;
        PointAtTables(AttributeTable, BufferTable);
        PointPixelAt(ShapeDescriptor(0));
        using var draws = new DeltaDraws(cache, _banks);
        var first = draws.Draw();
        Assert.Equal(1, first.State);
        PlantStalePixelStage(cache, first.Programs!);
        if (warm)
        {
            Assert.Same(first.Programs, draws.Own(first));
        }
        else
        {
            cache.ResolveMemoMode = ResolveMemoMode.On;
        }

        // PlantStalePixelStage left the words as they were and their stamp moved: the same draw again.
        var second = draws.Draw();
        Assert.Equal(first.Index, second.DeltaOf);
        var report = ResolveDelta.TakeReport();
        Assert.Equal((1, 1, 0, 0), (CountOf(report, "taken"), CountOf(report, "verified"), CountOf(report, "verify_raced"), CountOf(report, "verify_replanned")));
        Assert.Equal(1, GpuFatal.TakeSpeculativeVerifyFailures());
        // Abandoned: the draw is resolved on the worker.
        Assert.Equal(2, second.State);
    }

    // The reference reads for itself, and the memo, its shapes and what the next store would keep are as without it.
    [Fact]
    public void TheVerifyReference_EvaluatesFromTheRegistersAndLeavesTheMemoAsItWas()
    {
        using var proofs = new ProofMode();
        _guest.Host.ComparesGuestWords = true;
        var cache = TableShapeCache(ResolveMemoMode.On);
        TableDraw(cache, AttributeTable, BufferTable, 0);
        var held = TableDraw(cache, AttributeTable, BufferTable, 0);
        PlantStalePixelStage(cache, held);
        Shapes();
        var reference = Reference(cache);
        AssertHolds(reference, MovedBuffer);
        Assert.NotNull(GraphicsProgramsComparer.Difference(held, reference));
        // A key the memo has not seen is not kept.
        PointPixelAt(ShapeDescriptor(2));
        AssertHolds(Reference(cache), ShapeBuffer(2));
        Assert.Contains("taken=0,kept=0,", Shapes());
        // The next draw with that key misses the memo and takes the first draw's shape, as if there had been no reference.
        AssertHolds(Programs(cache, pixelActive: true), ShapeBuffer(2));
        Assert.Contains("taken=1,", Shapes());
        PointPixelAt(ShapeDescriptor(0));
        Assert.Same(held, Programs(cache, pixelActive: true));
    }

    private GraphicsPrograms Reference(ShaderPipelineCache cache) =>
        cache.GetReferenceGraphicsPrograms(_banks, [], pixelActive: true, depthBound: false, depthAspectBound: false, stencilAspectBound: false,
            triangleList: false, startInstanceUserData: -1, baseVertexUserData: -1, new DrawSampleShading(false, 0, _banks.Context.QuadDropOf(1)));

    // A shader registered (the program state moves) behind the first read of the vertex tables or of the pixel stage's
    // descriptor. Returns whether that read came.
    private Func<bool> RegisterBehindARead(bool tables)
    {
        var fired = 0;
        // A stage's words are read one by one or as the block they lie in.
        var line = (tables ? BufferTable : ShapeDescriptor(0)) >> 6;
        void Fire(ulong address)
        {
            if (address >> 6 == line && Interlocked.Exchange(ref fired, 1) == 0)
            {
                ShaderHeaderRegistry.NoteRegistration();
            }
        }

        _guest.Host.ResidentRead = Fire;
        _guest.Host.WordRead = (address, word) =>
        {
            Fire(address);
            return word;
        };
        return () => Volatile.Read(ref fired) != 0;
    }

    [Theory]
    [InlineData(true, 1)]
    [InlineData(false, 1)]
    [InlineData(true, 2)]
    [InlineData(false, 2)]
    public void TakeRepair_RefusesAProgramStateThatMovesWhileItReads(bool tables, int mode)
    {
        using var repair = new RepairMode(mode);
        using var draw = Refused(TakeRefusedFor.OwnershipAhead, out var cache);
        Assert.Equal(cache.ProgramState, draw.Job.ProgramState);
        var fired = RegisterBehindARead(tables);
        Assert.Null(draw.Take());
        Assert.True(fired());
        var report = draw.Report();
        Assert.Equal((0, 1, 0), (CountOf(report, "repaired"), CountOf(report, "program_state"), CountOf(report, "replanned")));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ResolveDelta_RefusesAProgramStateThatMovesWhileItReads(bool tables)
    {
        using var mode = new DeltaMode(ResolveDelta.DeltaMode.On);
        var cache = TableShapeCache(ResolveMemoMode.On);
        PointAtTables(AttributeTable, BufferTable);
        PointPixelAt(ShapeDescriptor(0));
        using var draws = new DeltaDraws(cache, _banks);
        var first = draws.Draw();
        Assert.Equal(1, first.State);
        _banks.MarkWritten(1u << (int)RegisterStamp.PixelUserData);
        var fired = RegisterBehindARead(tables);
        // Nothing moved before the second draw, so the resolver's comparison of the two jobs' states passes: the refusal is the
        // delta's own.
        Assert.Equal(first.ProgramState, cache.ProgramState);
        var second = draws.Draw();
        Assert.Equal(first.Index, second.DeltaOf);
        Assert.True(fired());
        var report = ResolveDelta.TakeReport();
        Assert.Equal((0, 1), (CountOf(report, "taken"), CountOf(report, "program_state")));
        Assert.Equal(1, second.State);
    }
}
