// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// SHARPEMU_TAKE_REPAIR over the real pipeline cache: a draw's job is resolved, guest memory moves (or not), the take refuses the
// job, and what the repair gives is what the draw's own resolution gives at that moment.
public sealed partial class KeptStageInputsTests
{
    public enum TakeRefusedFor
    {
        // The host's answers, for a job that looked ahead and for one that did not.
        OwnershipAhead,
        Ownership,
        ImageEffect,
        CollectEffect,
    }

    private sealed class RefusingHost : IConcurrentResolveHost
    {
        internal bool Current = true;
        public bool AllowsCallerResolution => false;
        public bool PrefetchedDrawsCrossDispatches => true;
        public void BeginConcurrentResolve() { }
        public object EndConcurrentResolve() => this;
        public bool IsStillCurrent(object assumptions) => Current;
    }

    // What ProgramInputsOf needs of the banks for a draw with a pixel stage.
    private static void DrawToATarget(RegisterBanks banks)
    {
        var targets = RenderExecutorFixtures.Banks().Context;
        banks.Context.ColorTargets[0] = targets.ColorTargets[0];
        banks.Context.RenderTargetMask = targets.RenderTargetMask;
        banks.Context.ShaderInterface.ColorShaderMask = 0xF;
        banks.Context.ScreenViewport.Primary = targets.ScreenViewport.Primary;
        banks.MarkWritten(RegisterStamps.AllBits);
    }

    // A draw over the tables of TableShapeCache whose job is resolved, and refused at its take for the given reason.
    private sealed class RefusedDraw : IDisposable
    {
        private readonly RefusingHost _concurrent = new();
        private readonly RecordingRenderHost _host = new();
        private readonly RenderExecutor _executor;
        private readonly ParallelProgramPrefetch _prefetch;
        private readonly RegisterBanks _banks;
        private readonly GraphicsProgramInputs _inputs;
        private readonly TakeRefusedFor _reason;

        public RefusedDraw(ShaderPipelineCache cache, RegisterBanks banks, TakeRefusedFor reason)
        {
            DrawToATarget(banks);
            _reason = reason;
            _executor = new RenderExecutor(_host, cache);
            _prefetch = new ParallelProgramPrefetch(_executor, _host, _concurrent)
            {
                LookaheadMode = ParallelProgramPrefetch.DrawLookaheadMode.On,
            };
            _banks = banks.Snapshot();
            _inputs = RenderExecutor.ProgramInputsOf(_banks, _host.FormatSupport, _host.Fatal);
            Assert.True(_inputs.PixelActive);
            Job = _prefetch.SubmitDrawAhead(_banks, 0, reason == TakeRefusedFor.Ownership ? 0 : 1);
            _prefetch.WaitIdle();
            Assert.Equal(1, Job.State);
            _ = _prefetch.TakeRepairReport();
        }

        public ParallelProgramPrefetch.Job Job { get; }

        public GraphicsPrograms? Take()
        {
            switch (_reason)
            {
                case TakeRefusedFor.ImageEffect:
                    _prefetch.NoteDispatchEffect(DispatchEffectKind.ImageCopy);
                    break;
                case TakeRefusedFor.CollectEffect:
                    _prefetch.NoteCollect(effect: true);
                    break;
                default:
                    _concurrent.Current = false;
                    break;
            }

            _prefetch.AdvanceGate(1);
            _prefetch.Current = Job;
            return _prefetch.TryTakeGraphics(_banks, in _inputs, out var programs, DrawTakePath.Indexed) ? programs : null;
        }

        public GraphicsPrograms Own() => _executor.ResolveGraphicsPrograms(_banks, in _inputs);

        public string Report() => _prefetch.TakeRepairReport();

        public void Dispose() => _prefetch.Dispose();
    }

    // admitSeen false: the memo keeps the job's resolution under the draw's key at once.
    private RefusedDraw Refused(TakeRefusedFor reason, out ShaderPipelineCache cache, bool admitSeen = true)
    {
        cache = TableShapeCache(ResolveMemoMode.On);
        cache.ResolveMemoAdmitSeen = admitSeen;
        PointAtTables(AttributeTable, BufferTable);
        PointPixelAt(ShapeDescriptor(0));
        return new RefusedDraw(cache, _banks, reason);
    }

    private static int CountOf(string report, string name) =>
        int.Parse(Regex.Match(report, $@"\b{name}=(\d+)").Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);

    private sealed class RepairMode : IDisposable
    {
        private readonly int _saved = LiveSwitches.TakeRepair.Value;

        public RepairMode(int mode) => LiveSwitches.TakeRepair.SetNow(mode);

        public void Dispose() => LiveSwitches.TakeRepair.SetNow(_saved);
    }

    public static TheoryData<TakeRefusedFor, int> RepairedReasons
    {
        get
        {
            var data = new TheoryData<TakeRefusedFor, int>();
            foreach (var reason in Enum.GetValues<TakeRefusedFor>())
            {
                data.Add(reason, 1);
                data.Add(reason, 2);
            }

            return data;
        }
    }

    // Nothing moved after all: the job's own programs, and the draw's resolution gives the same.
    [Theory]
    [MemberData(nameof(RepairedReasons))]
    public void TakeRepair_HandsOutTheJobsProgramsWhenNothingItReadMoved(TakeRefusedFor reason, int mode)
    {
        using var repair = new RepairMode(mode);
        using var draw = Refused(reason, out _);
        var programs = draw.Take();
        Assert.Same(draw.Job.Programs, programs);
        Assert.Null(GraphicsProgramsComparer.Difference(programs!, draw.Own()));
        var report = draw.Report();
        Assert.Equal((1, 1, mode == 2 ? 1 : 0, 0), (CountOf(report, "repaired"), CountOf(report, "unchanged"), CountOf(report, "verified"), CountOf(report, "verify_raced")));
        var name = reason switch { TakeRefusedFor.ImageEffect => "effects", TakeRefusedFor.CollectEffect => "gc_effects", _ => "ownership" };
        Assert.EndsWith($"draw_takes_refused=({name}=(indexed=1))", report);
    }

    // The descriptor the pixel stage loads and the stream of the vertex tables were written after the job read them.
    [Theory]
    [MemberData(nameof(RepairedReasons))]
    public void TakeRepair_ReadsWhatMovedAgain(TakeRefusedFor reason, int mode)
    {
        using var repair = new RepairMode(mode);
        using var draw = Refused(reason, out _);
        var before = draw.Job.Programs!;
        AssertStream(before, 0);
        _guest.WriteWords(ShapeDescriptor(0), PipelineTestGuest.BufferDescriptor(StreamBase + 0x900, 16, 4, Format32x4Float));
        WriteStream(AttributeTable, BufferTable, 2, records: 9);
        var programs = draw.Take();
        Assert.NotNull(programs);
        Assert.Contains(programs.PixelInput.Stage.Resources.Buffers, words => words[0] == unchecked((uint)(StreamBase + 0x900)));
        AssertStream(programs, 2, records: 9);
        Assert.Null(GraphicsProgramsComparer.Difference(programs, draw.Own()));
        // The job's own are as they were: another draw may hold them.
        AssertStream(before, 0);
        Assert.Contains(before.PixelInput.Stage.Resources.Buffers, words => words[0] == ShapeBuffer(0));
        var report = draw.Report();
        Assert.Equal((1, 0), (CountOf(report, "repaired"), CountOf(report, "unchanged")));
    }

    // Only the stage whose words moved is made again.
    [Fact]
    public void TakeRepair_KeepsTheStageThatDidNotMove()
    {
        using var repair = new RepairMode(1);
        using var draw = Refused(TakeRefusedFor.OwnershipAhead, out _);
        _guest.WriteWords(ShapeDescriptor(0), PipelineTestGuest.BufferDescriptor(StreamBase + 0x900, 16, 4, Format32x4Float));
        var programs = draw.Take();
        Assert.NotNull(programs);
        Assert.Same(draw.Job.Programs!.VertexInput, programs.VertexInput);
        Assert.NotSame(draw.Job.Programs!.PixelInput, programs.PixelInput);
    }

    public static TheoryData<string> LeftToTheDraw => ["replanned", "identity", "specialization", "layout", "tables"];

    // What asks for another program, or cannot be read without waiting, is left to the draw's own resolution.
    [Theory]
    [MemberData(nameof(LeftToTheDraw))]
    public void TakeRepair_LeavesWhatItCannotMakeFromTheJobToTheDraw(string why)
    {
        using var repair = new RepairMode(1);
        using var draw = Refused(TakeRefusedFor.OwnershipAhead, out _);
        switch (why)
        {
            case "replanned":
                ShaderHeaderRegistry.NoteRegistration();
                break;
            case "identity":
                _guest.WriteWords(LoadingPixelAddress, 0xBF800000, 0xBF810000);
                break;
            case "specialization":
                _guest.WriteWords(ShapeDescriptor(0), PipelineTestGuest.BufferDescriptor(StreamBase, 32, 4, Format32x4Float));
                break;
            case "layout":
                WriteStream(AttributeTable, BufferTable, 0, stride: 32);
                break;
            default:
                // A pending GPU write came to own the table.
                _guest.Host.GpuOwned = (BufferTable, 4);
                break;
        }

        Assert.Null(draw.Take());
        var report = draw.Report();
        Assert.Equal((0, 1), (CountOf(report, "repaired"), CountOf(Regex.Match(report, @"refused_by=\([^)]*\)").Value, why)));
        // The job's programs would have been the wrong ones, but for the owner, whose bytes nobody wrote here.
        if (why is "identity" or "specialization" or "layout")
        {
            Assert.NotNull(GraphicsProgramsComparer.Difference(draw.Job.Programs!, draw.Own()));
        }
    }
}
