// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// What a draw answered from the resolve memo or from its registers' shape leaves out (SHARPEMU_RESOLVE_LEAN_TAKES), and that
// the header records and the code its answer rests on are still checked for every draw.
public sealed partial class KeptStageInputsTests
{
    // Also for tests that count on no full resolution: 1 keeps them from being verified when the suite runs under verify.
    private static void WithLeanTakes(int value, Action body)
    {
        var saved = LiveSwitches.ResolveLeanTakes.Value;
        LiveSwitches.ResolveLeanTakes.SetNow(value);
        try
        {
            body();
        }
        finally
        {
            LiveSwitches.ResolveLeanTakes.SetNow(saved);
        }
    }

    // Rewritten where it is, with no registration: the header records are the same.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LeanTakes_AMemoHitComparesTheCodeOfEveryDraw(bool vertex) => WithLeanTakes(1, () =>
    {
        _guest.RegisterProgram(VertexAddress, VertexHeader, [0xBF800000, 0xBF810000], UserDataBlock, Semantics, 2);
        var cache = MemoCache(ResolveMemoMode.On);
        UseLoadingPixelProgram(Descriptor);
        var first = Programs(cache, pixelActive: true);
        Assert.Same(first, Programs(cache, pixelActive: true));
        Assert.Same(first, Programs(cache, pixelActive: true));
        Report();
        _guest.WriteWords(vertex ? VertexAddress : LoadingPixelAddress, 0xBF800001, 0xBF810000);
        var changed = Programs(cache, pixelActive: true);
        var report = Report();
        Assert.NotSame(first, changed);
        Assert.Contains("identity=1", report);
        Assert.NotEqual(vertex ? first.Vertex : first.Pixel, vertex ? changed.Vertex : changed.Pixel);
    });

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LeanTakes_AShapeComparesTheCodeOfEveryDraw(bool vertex) => WithLeanTakes(1, () =>
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        var first = ShapeDraw(cache, 0, 0);
        ShapeDraw(cache, 1, 1);
        Shapes();
        _guest.WriteWords(vertex ? LoadingVertexAddress : LoadingPixelAddress, 0xBF800000, 0xBF810000);
        PointVertexAt(ShapeDescriptor(2));
        PointPixelAt(ShapeDescriptor(2));
        var changed = Programs(cache, pixelActive: true);
        var report = Shapes();
        Assert.Contains("taken=0,", report);
        Assert.Contains("(new=0,stale=0,header=1,", report);
        Assert.NotEqual(vertex ? first.Vertex : first.Pixel, vertex ? changed.Vertex : changed.Pixel);
    });

    // A program entry was replaced, or a plan refused, somewhere in the cache: what was picked before may be picked otherwise.
    [Fact]
    public void LeanTakes_AMemoHitIsNotTakenOverAProgramCacheThatChanged() => WithLeanTakes(1, () =>
    {
        var cache = MemoCache(ResolveMemoMode.On);
        UseLoadingPixelProgram(Descriptor);
        var first = Programs(cache, pixelActive: true);
        Assert.Same(first, Programs(cache, pixelActive: true));
        Report();
        MoveContentEpoch(cache);
        var again = Programs(cache, pixelActive: true);
        Assert.NotSame(first, again);
        Assert.Contains("epoch=1,", Report());
        Assert.Same(again, Programs(cache, pixelActive: true));
    });

    [Fact]
    public void LeanTakes_AShapeIsNotTakenOverAProgramCacheThatChanged() => WithLeanTakes(1, () =>
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        ShapeDraw(cache, 0, 0);
        ShapeDraw(cache, 1, 1);
        Assert.Contains("taken=1,", Shapes());
        MoveContentEpoch(cache);
        ShapeDraw(cache, 2, 2);
        var report = Shapes();
        Assert.Contains("taken=0,kept=1,", report);
        Assert.Contains("stale=1,", report);
        ShapeDraw(cache, 3, 3);
        Assert.Contains("taken=1,", Shapes());
    });

    private static void MoveContentEpoch(ShaderPipelineCache cache)
    {
        var epoch = typeof(ShaderProgramCache).GetField("_contentEpoch", BindingFlags.Instance | BindingFlags.NonPublic)!;
        epoch.SetValue(cache.Programs, cache.Programs.ContentEpoch + 1);
    }

    // The same code under a new header record that says otherwise how its inputs are interpolated: only the record tells.
    [Fact]
    public void LeanTakes_AShapeIsNotTakenOverANewHeaderRecordOfTheSameCode() => WithLeanTakes(1, () =>
    {
        const ulong PixelSemantics = PipelineTestGuest.MemoryBase + 0x9300;
        uint[] code = [0xF4080000, 0xFA000000, 0xE0000000, 0x80000000, 0xBF810000];
        var cache = ShapeCache(ResolveMemoMode.On);
        _guest.WriteWords(PixelSemantics, 0);
        _guest.RegisterProgram(LoadingPixelAddress, LoadingPixelHeader, code, PixelUserDataBlock, PixelSemantics, 1);
        WriteContext(ContextRegisterOffset.SpiPsInControl, 1);
        Assert.Equal(0u, ShapeDraw(cache, 0, 0).PixelInput.CustomInterpolationMask);
        Assert.Equal(0u, ShapeDraw(cache, 1, 1).PixelInput.CustomInterpolationMask);
        Assert.Contains("taken=1,", Shapes());

        _guest.WriteWords(PixelSemantics, 1u << 24);
        _guest.RegisterProgram(LoadingPixelAddress, LoadingPixelHeader, code, PixelUserDataBlock, PixelSemantics, 1);
        Assert.Equal(1u, ShapeDraw(cache, 2, 2).PixelInput.CustomInterpolationMask);
        var report = Shapes();
        Assert.Contains("taken=0,", report);
        Assert.Contains("header=1,", report);
        Assert.Equal(1u, ShapeDraw(cache, 3, 3).PixelInput.CustomInterpolationMask);
        Assert.Contains("taken=1,", Shapes());
    });

    // The first draw with a key is answered without the memo keeping it: neither stage records a read proof. The second is kept
    // with one, and the memo answers the third by it and sees a word change.
    [Theory]
    [InlineData(1)]
    [InlineData(0)]
    public void LeanTakes_OnlyAShapedAnswerTheMemoKeepsIsMadeToBeRevalidated(int lean) => WithLeanTakes(lean, () =>
    {
        var onDemand = LiveSwitches.ReadProofOnDemand.Value;
        LiveSwitches.ReadProofOnDemand.SetNow(0);
        using var restore = new Restore(() => LiveSwitches.ReadProofOnDemand.SetNow(onDemand));
        _guest.Host.ComparesGuestWords = true;
        var cache = ShapeCache(ResolveMemoMode.On);
        ShapeDraw(cache, 0, 0);
        Shapes();
        var unkept = ShapeDraw(cache, 1, 1);
        Assert.Equal((lean == 0, lean == 0), Proofs(unkept));
        Assert.Contains(lean == 0 ? "unproved=0," : "unproved=1,", Shapes());
        var kept = ShapeDraw(cache, 1, 1);
        var report = Shapes();
        Assert.Contains("taken=1,", report);
        Assert.Contains("unproved=0,", report);
        Assert.Equal((true, true), Proofs(kept));
        Assert.Null(GraphicsProgramsComparer.Difference(unkept, kept));
        Assert.Same(kept, ShapeDraw(cache, 1, 1));
        _guest.WriteWords(ShapeDescriptor(1), PipelineTestGuest.BufferDescriptor(StreamBase + 0x900, 16, 4, Format32x4Float));
        var changed = Programs(cache, pixelActive: true);
        Assert.Contains(changed.PixelInput.Stage.Resources.Buffers, words => words[0] == unchecked((uint)(StreamBase + 0x900)));
    });

    // verify answers every take both ways and stops at a wrong one, with the memo's and the shapes' own verify off. The fault
    // is planted in what the take hands out: a field no guest memory explains.
    [Fact]
    public void LeanTakes_VerifyPassesRightAnswersAndStopsAtAWrongMemoHit() => WithLeanTakes(2, () =>
    {
        var cache = MemoCache(ResolveMemoMode.On);
        UseLoadingPixelProgram(Descriptor);
        var first = Programs(cache, pixelActive: true);
        Report();
        Assert.Same(first, Programs(cache, pixelActive: true));
        Assert.Contains("verify_checked=1,", Report());

        PlantFault(first);
        AssertVerifyStops(() => Programs(cache, pixelActive: true));
    });

    [Fact]
    public void LeanTakes_VerifyPassesRightAnswersAndStopsAtAWrongShape() => WithLeanTakes(2, () =>
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        ShapeDraw(cache, 0, 0);
        ShapeDraw(cache, 1, 1);
        Assert.Contains("taken=1,", Shapes());
        Assert.Contains("verify_checked=1,", Report());

        var memo = Assert.IsType<GraphicsResolveMemo>(typeof(ShaderPipelineCache)
            .GetField("_resolveMemo", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(cache));
        PlantFault(memo.Shapes.Find(memo.RegisterHash, memo.RegisterKey)!.Template);
        AssertVerifyStops(() => ShapeDraw(cache, 2, 2));
    });

    private static (bool Vertex, bool Pixel) Proofs(GraphicsPrograms programs) =>
        (ResourceMaterializer.ReadProofOf(programs.VertexInput.Stage.Resources) is not null,
            ResourceMaterializer.ReadProofOf(programs.PixelInput.Stage.Resources) is not null);

    private sealed class Restore(Action action) : IDisposable
    {
        public void Dispose() => action();
    }

    private static void PlantFault(GraphicsPrograms programs)
    {
        var field = typeof(GraphicsPrograms).GetProperty(nameof(GraphicsPrograms.DisableBlending))!;
        field.SetValue(programs, !programs.DisableBlending);
    }

    private static void AssertVerifyStops(Action draw)
    {
        var failed = VerifyFailedCount();
        GpuFatal.TakeSpeculativeVerifyFailures();
        var thrown = Assert.Throws<GpuFatal.AbandonedWorkException>(() => GpuFatal.Speculatively(() =>
        {
            draw();
            return 0;
        }));
        Assert.Contains("[GPU][RESOLVE_MEMO] verify mismatch", thrown.Message);
        var counted = VerifyFailedCount();
        GraphicsResolveMemo.ForgetVerifyFailureForTest();
        Assert.Equal(failed + 1, counted);
        Assert.Equal(1, GpuFatal.TakeSpeculativeVerifyFailures());
    }
}
