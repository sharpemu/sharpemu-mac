// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The ResolveClasses variation (SHARPEMU_DS_DRAW_BENCH_VARIATION=ResolveClasses): what the resolving thread spends on the same
/// draws answered in each way it has. The draws' registers are captured from one round of the worker and resolved again on a
/// thread of their own, as ParallelProgramPrefetch resolves them (inputs, resolution inside the host's concurrent-read scope;
/// no binding packets), by a program cache of their own:
/// <list type="bullet">
/// <item>delta: each from the draw before it (ShaderPipelineCache.TryResolveGraphicsDelta);</item>
/// <item>words: a key the resolve memo holds, with the constants V# of both stages' tables written anew before every pass;</item>
/// <item>shape: a user data word no key has, answered from the registers' shape;</item>
/// <item>hit: a key the memo holds, nothing written.</item>
/// </list>
/// "grouped" resolves them in the stream's order, one program's draws after another's; "mixed" takes a draw of each program in
/// turn, as a title's memo takes come, which are not next to a draw with their registers. Time is the thread's own CPU time;
/// its instructions hardly move with what else the machine runs. A sample is ClassPasses passes over the draws: one round of
/// the read-proof back-off. Rounds run the classes forwards, then backwards.
/// SHARPEMU_DS_DRAW_BENCH_CLASS_SWITCH=name: each class also with that live switch at 0.
/// </summary>
public sealed partial class DsDrawCostBenchTests
{
    private sealed record ResolveClassDraws(uint[] Words, int Run, ulong[] VertexDescriptors, ulong[] PixelDescriptors, ulong[] Copies);

    private enum ResolveClass { Delta, Words, Shape, Hit }

    private sealed record ResolveArm(ResolveClass Class, bool Mixed, bool Proofs, int Switch)
    {
        public readonly List<double> Microseconds = [];
        public readonly List<double> Instructions = [];
        public readonly List<double> Cycles = [];
        public double Bytes;
        public string Memo = "";

        public string Name(string? live) => $"{Class.ToString().ToLowerInvariant()}{(Class == ResolveClass.Delta ? "" : Mixed ? " mixed" : " grouped")}" +
            $"{(Proofs ? "" : ", no read proofs")}{(live is null ? "" : $", {live}={Switch}")}";
    }

    private delegate void KeepDeltaBase(ResolveDeltaBase last, long index, GraphicsPrograms programs, in GraphicsProgramInputs inputs,
        ProgramStateStamp state, bool delta);

    private const int ClassPasses = 18;

    private object MeasureResolveClasses(SceneRig rig, ResolveClassDraws stream, int draws, int warm, int rounds)
    {
        var host = rig.Host;
        var translation = TranslationField.GetValue(host)!;
        var liveExecutor = (RenderExecutor)TranslationExecutor.GetValue(translation)!;
        var renderHost = (IRenderHost)ExecutorHost.GetValue(liveExecutor)!;
        var liveContext = (CpuContext)TranslationContext.GetValue(translation)!;
        var capture = new CapturingPrefetch(liveExecutor.Prefetch ?? throw new InvalidOperationException("The bench needs the parallel resolver.")) { Jobs = [] };
        liveExecutor.Prefetch = capture;
        host.CommandStream.EnqueueGraphics(rig.Memory.Upload<uint>(stream.Words, 256), (uint)stream.Words.Length, 3_000_000, null);
        rig.RecordPending();
        rig.Drain();
        liveExecutor.Prefetch = capture.Inner;
        // The first is the draw that sets the targets.
        Assert.Equal(draws + 1, capture.Jobs.Count);
        var jobs = capture.Jobs.Skip(1).ToArray();
        var programs = (draws + stream.Run - 1) / stream.Run;
        var mixed = Enumerable.Range(0, draws).OrderBy(draw => draw % stream.Run).ThenBy(draw => draw / stream.Run).Select(draw => jobs[draw]).ToArray();

        var context = new CpuContext(liveContext.Memory, liveContext.TargetGeneration);
        var provider = (IShaderPipelineProvider)Activator.CreateInstance(PipelineCacheType, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
            null, [context, (IShaderPipelineHost)host, GuestGpu.Current, CreateHeaderRegistry.Invoke(null, [context])!], null)!;
        var executor = new RenderExecutor(renderHost, provider);
        var keep = typeof(ResolveDeltaBase).GetMethod("Keep", BindingFlags.Instance | BindingFlags.NonPublic)!.CreateDelegate<KeepDeltaBase>();
        var memoReport = MemoType.GetMethod("TakeReport", BindingFlags.Static | BindingFlags.Public)!.CreateDelegate<Func<string>>();
        var last = new ResolveDeltaBase();
        var stamp = 0u;
        var copy = 0;

        void Resolve(ResolveClass kind, CapturedJob[] order)
        {
            for (var index = 0; index < order.Length; index++)
            {
                var job = order[index];
                host.BeginConcurrentResolve();
                GraphicsPrograms? resolved = null;
                if (kind == ResolveClass.Delta && index % stream.Run != 0)
                {
                    var state = executor.ProgramState;
                    resolved = provider.TryResolveGraphicsDelta(job.Banks, last, out var refusal) ??
                        throw new InvalidOperationException($"Draw {index} is no delta: {refusal}.");
                    keep(last, index, resolved, last.Inputs, state, true);
                }
                else
                {
                    var inputs = RenderExecutor.ProgramInputsOf(job.Banks, renderHost.FormatSupport, renderHost.Fatal, job.Inputs.Indexed,
                        job.Inputs.StartInstanceUserData);
                    var state = executor.ProgramState;
                    resolved = executor.ResolveGraphicsPrograms(job.Banks, in inputs);
                    if (kind == ResolveClass.Delta) keep(last, index, resolved, in inputs, state, false);
                }

                if (!resolved.Available) throw new InvalidOperationException($"Draw {index} has no programs.");
                host.ReleaseConcurrentAssumptions(host.EndConcurrentResolve());
            }
        }

        // What the class's draws find changed since the last pass.
        void Prepare(ResolveClass kind)
        {
            if (kind == ResolveClass.Words)
            {
                var low = Descriptors.Lo(stream.Copies[++copy % stream.Copies.Length]);
                foreach (var address in stream.VertexDescriptors) rig.Memory.Write32(address, low);
                foreach (var address in stream.PixelDescriptors) rig.Memory.Write32(address, low);
            }
            else if (kind == ResolveClass.Shape)
            {
                // s3 of the pixel stage, which its program does not read.
                foreach (var job in jobs) job.Banks.Shader.Pixel.UserScalars.Values[3] = ++stamp;
            }
        }

        Assert.All(stream.Copies, address => Assert.Equal(Descriptors.Hi(stream.Copies[0]), Descriptors.Hi(address)));
        var live = Environment.GetEnvironmentVariable("SHARPEMU_DS_DRAW_BENCH_CLASS_SWITCH");
        var property = live is null ? null : LiveSwitches.Find(live) ?? throw new InvalidOperationException($"{live} is no live switch.");
        ResolveArm[] classes =
        [
            new(ResolveClass.Delta, false, true, 1), new(ResolveClass.Words, false, true, 1), new(ResolveClass.Shape, false, true, 1),
            new(ResolveClass.Hit, false, true, 1), new(ResolveClass.Words, true, true, 1), new(ResolveClass.Shape, true, true, 1),
            new(ResolveClass.Hit, true, true, 1), new(ResolveClass.Words, true, false, 1), new(ResolveClass.Shape, true, false, 1),
        ];
        ResolveArm[] arms = property is null ? classes : [.. classes.Where(arm => arm.Proofs).SelectMany(arm => new[] { new ResolveArm(arm.Class, arm.Mixed, true, 0), arm })];
        // For a profile of one class: SHARPEMU_DS_DRAW_BENCH_CLASSES=words mixed.
        if (Environment.GetEnvironmentVariable("SHARPEMU_DS_DRAW_BENCH_CLASSES") is { } named)
        {
            arms = [.. arms.Where(arm => arm.Name(null) == named)];
            Assert.NotEmpty(arms);
        }

        var proofs = ResourceMaterializer.ReadProofs;
        var saved = property?.Value ?? 0;
        Exception? failure = null;
        void Run()
        {
            try
            {
                for (var round = 0; round < warm + rounds; round++)
                for (var step = 0; step < arms.Length * 2; step++)
                {
                    var arm = arms[step < arms.Length ? step : (arms.Length * 2) - 1 - step];
                    var order = arm.Mixed ? mixed : jobs;
                    property?.SetNow(arm.Switch);
                    ResourceMaterializer.ReadProofs = arm.Proofs ? ResourceMaterializer.ReadProofMode.On : ResourceMaterializer.ReadProofMode.Off;
                    // Into the class's steady state: the memo's entries revalidated after another class, or churning.
                    if (arm.Class != ResolveClass.Shape)
                    {
                        foreach (var job in jobs) job.Banks.Shader.Pixel.UserScalars.Values[3] = 0;
                    }

                    for (var pass = 0; pass < (round == 0 ? ClassPasses : 4); pass++)
                    {
                        Prepare(arm.Class);
                        Resolve(arm.Class, order);
                    }

                    _ = memoReport();
                    double nanoseconds = 0, instructions = 0, cycles = 0, bytes = 0;
                    for (var pass = 0; pass < ClassPasses; pass++)
                    {
                        Prepare(arm.Class);
                        var allocated = GC.GetAllocatedBytesForCurrentThread();
                        var before = GameDispatchCostBenchTests.ThreadCounts();
                        var started = ThreadCpuNanoseconds();
                        Resolve(arm.Class, order);
                        nanoseconds += ThreadCpuNanoseconds() - started;
                        var after = GameDispatchCostBenchTests.ThreadCounts();
                        instructions += after.Instructions - before.Instructions;
                        cycles += after.Cycles - before.Cycles;
                        bytes += GC.GetAllocatedBytesForCurrentThread() - allocated;
                    }

                    if (round < warm) continue;
                    var resolved = (double)(ClassPasses * draws);
                    arm.Microseconds.Add(nanoseconds / 1000 / resolved);
                    arm.Instructions.Add(instructions / resolved);
                    arm.Cycles.Add(cycles / resolved);
                    arm.Bytes += bytes / resolved;
                    arm.Memo = System.Text.RegularExpressions.Regex.Replace(memoReport(), @"[a-z_]+=0[,)]|\w+=\(\)", "");
                }
            }
            catch (Exception exception)
            {
                failure = exception;
            }
        }

        try
        {
            Assert.True(HostHelperThread.Start("SharpEmu resolve class bench", 16 * 1024 * 1024, Run).Join(TimeSpan.FromMinutes(20)));
        }
        finally
        {
            ResourceMaterializer.ReadProofs = proofs;
            property?.SetNow(saved);
        }

        if (failure is not null) throw new InvalidOperationException("The resolve class bench failed.", failure);
        static double At(List<double> values, double part) => values.Order().ElementAt((int)((values.Count - 1) * part));
        foreach (var arm in arms)
        {
            Output.WriteLine($"{arm.Name(live),-48} cpu median {At(arm.Microseconds, 0.5):F3} us/draw (p25 {At(arm.Microseconds, 0.25):F3}, p75 {At(arm.Microseconds, 0.75):F3}); " +
                $"instructions {At(arm.Instructions, 0.5):F0} (p25 {At(arm.Instructions, 0.25):F0}, p75 {At(arm.Instructions, 0.75):F0}), cycles {At(arm.Cycles, 0.5):F0}; " +
                $"{arm.Bytes / arm.Microseconds.Count:F0} B/draw; last sample {arm.Memo}");
        }

        return new
        {
            variation = nameof(Variation.ResolveClasses),
            draws,
            programs,
            samples = rounds * 2,
            arms = arms.Select(arm => new
            {
                name = arm.Name(live),
                cpuMedianMicroseconds = At(arm.Microseconds, 0.5),
                cpuP25Microseconds = At(arm.Microseconds, 0.25),
                cpuP75Microseconds = At(arm.Microseconds, 0.75),
                instructionsMedian = At(arm.Instructions, 0.5),
                cyclesMedian = At(arm.Cycles, 0.5),
                bytes = arm.Bytes / arm.Microseconds.Count,
            }).ToArray(),
        };
    }
}
