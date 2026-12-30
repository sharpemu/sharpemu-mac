// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using static SharpEmu.Gpu.Metal.Tests.Scenes.DsShapedPrograms;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The Shaders variation (SHARPEMU_DS_DRAW_BENCH_VARIATION=Shaders): consecutive draws change the programs, the material and
/// the mesh while the pass's targets stand, in the proportions a Demon's Souls frame has them. Three draws of four set another
/// pixel program, one in five another blend state, one in fourteen another depth state for the same depth target, one in
/// twenty a program that also stores to an image at its own pixel. The programs' data fits the 32 push data words, so the
/// draws are kept as recipes and come again every round.
/// _SWITCH=NAME[,NAME] measures the rounds in ABBA order with those live switches at 0 and at 1; without it, once as they are.
/// </summary>
public sealed partial class DsDrawCostBenchTests
{
    private const int ShaderVariants = 8;
    private const uint Format32UInt = 20;

    // TablePixel for a draw with SPI_PS_INPUT_ENA 0x302: v2, v3 hold the fragment's position on entry. The pixel's number goes
    // to the R32_UINT image whose T# the pointer in s[2:3] names, at the pixel itself: whichever draw stores it, the same.
    private static uint[] StoringTablePixel(int targets) =>
    [
        0x7E3C0F02,                // v_cvt_u32_f32_e32 v30, v2
        0x7E3E0F03,                // v_cvt_u32_f32_e32 v31, v3
        0x34403E86,                // v_lshlrev_b32_e32 v32, 6, v31
        0x4A40411E,                // v_add_nc_u32_e32 v32, v30, v32
        0xF40C1201, 0xFA000000,    // s_load_dwordx8 s[72:79], s[2:3], 0x0
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0xF0201108, 0x0012201E,    // image_store v32, v[30:31], s[72:79] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        .. TablePixel(targets, textures: 4),
    ];

    private uint[] ShaderStream(SceneRig rig, int drawCount, ulong[][] targets, ulong[] depths,
        (ulong Table, ulong Indices, ulong Arguments)[] meshes, ulong[] materials, out ulong stored)
    {
        var pm4 = new ScenePm4();
        var passLength = (drawCount + Passes - 1) / Passes;
        for (var set = 0; set < TargetSets; set++)
        {
            depths[set] = rig.Memory.Allocate(TargetSize * TargetSize * 4 + 0x10000, 0x10000);
            rig.Memory.Write<float>(depths[set], [.. Enumerable.Repeat(1f, (int)(TargetSize * TargetSize))]);
        }

        stored = Texels(rig, TargetSize, TargetSize, 1, 4, static (_, _, _) => 0);
        var storedDescriptor = rig.Memory.Upload<uint>(Descriptors.Texture(stored, Format32UInt, TargetSize, TargetSize), 256);
        var vertexPrograms = Enumerable.Range(0, 3).Select(count => rig.Program(WithNops(DeltaVertex, count))).ToArray();
        var pixelPrograms = new[] { 5, 6 }.Select(attachments => Enumerable.Range(0, ShaderVariants)
            .Select(count => rig.Program(WithNops(TablePixel(attachments, textures: 4), count))).ToArray()).ToArray();
        var storingPrograms = new[] { 5, 6 }.Select(attachments => rig.Program(StoringTablePixel(attachments))).ToArray();
        var constants = Enumerable.Range(0, 16).Select(_ => rig.Memory.Upload<float>([0.0625f, 0, 0, 0, 0, 0, 0, 0], 256)).ToArray();
        // LESS_EQUAL with writes, LESS_EQUAL without, ALWAYS without: all pass at the depth the meshes have.
        uint[] depthControls =
        [
            2u | 4u | ((uint)CompareFunc.LessEqual << 4), 2u | ((uint)CompareFunc.LessEqual << 4), 2u | ((uint)CompareFunc.Always << 4),
        ];
        var stores = false;
        for (var draw = 0; draw < drawCount; draw++)
        {
            var pass = draw / passLength;
            var inPass = draw % passLength;
            var attachments = pass % 2 == 0 ? 5 : 6;
            var set = pass % TargetSets;
            var mesh = meshes[(draw * 5 + pass) % Meshes];
            var material = materials[(draw * 3 + pass) % Materials];
            SceneState state;
            if (inPass == 0)
            {
                state = new SceneState(TargetSize, TargetSize)
                    .DepthTarget(depths[set], TargetSize, TargetSize, zFormat: 3)
                    .DepthControl(test: true, write: true, CompareFunc.LessEqual);
                for (var slot = 0u; slot < attachments; slot++)
                    state.ColorTarget(slot, targets[set][slot], TargetSize, TargetSize, format: 14, numberType: 7);
                var mask = (1u << (attachments * 4)) - 1;
                state.Context[Cx.CbTargetMask] = mask;
                state.Context[Cx.CbShaderMask] = mask;
                state.Context[Cx.SpiShaderColFormat] = 0x99999999u & mask;
                pm4.Event(ScenePm4.EventCsPartialFlush);
                stores = false;
            }
            else
            {
                state = new SceneState(TargetSize, TargetSize);
                state.Context.Clear();
                state.Uconfig.Clear();
                state.Shader.Clear();
                if (inPass % 14 == 13) state.Context[Cx.DbDepthControl] = depthControls[(inPass / 14 + 1) % depthControls.Length];
            }

            // Add over a blend factor of one, or the source alone: another pipeline either way.
            if (inPass % 5 == 4) state.Context[Cx.CbBlend0Control] = inPass % 10 == 4 ? (1u << 30) | 1u | (1u << 8) : 0u;
            var storing = inPass % 20 == 10;
            if (storing != stores)
            {
                state.Context[Cx.SpiPsInputEna] = state.Context[Cx.SpiPsInputAddr] = storing ? 0x302u : 0x2u;
                stores = storing;
            }

            var pixelProgram = storing ? storingPrograms[attachments - 5] : pixelPrograms[attachments - 5][(draw - (draw / 4)) % ShaderVariants];
            uint[] vertexData = [Descriptors.Lo(mesh.Table), Descriptors.Hi(mesh.Table)];
            uint[] pixelData = [Descriptors.Lo(material), Descriptors.Hi(material),
                storing ? Descriptors.Lo(storedDescriptor) : 0, storing ? Descriptors.Hi(storedDescriptor) : 0,
                .. Descriptors.Buffer(constants[draw % constants.Length], 16, 2)];
            state.VertexShader(vertexPrograms[(draw / 3) % vertexPrograms.Length], vertexData).PixelShader(pixelProgram, pixelData).Emit(pm4);
            pm4.NumInstances(1);
            pm4.IndexType(0);
            pm4.DrawIndexed(mesh.Indices, 6, 6);
        }

        return pm4.ToArray();
    }

    private object MeasureShaders(SceneRig rig, uint[] words, int draws, int warm, int rounds, ulong[] targets, ulong stored)
    {
        var address = rig.Memory.Upload<uint>(words, 256);
        var switches = (Environment.GetEnvironmentVariable("SHARPEMU_DS_DRAW_BENCH_SWITCH") ?? "")
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(name => LiveSwitches.Find(name) ?? throw new InvalidOperationException($"No live switch {name}.")).ToArray();
        var saved = switches.Select(static entry => entry.Value).ToArray();
        string[] arms = switches.Length == 0 ? ["as set"] : ["off", "on"];
        var cpu = arms.Select(_ => new List<double>()).ToArray();
        var instructions = arms.Select(_ => new List<double>()).ToArray();
        var cycles = arms.Select(_ => new List<double>()).ToArray();
        var allocated = new long[arms.Length];
        var checksums = new ulong[arms.Length];
        var reports = arms.Select(_ => new Dictionary<string, long>()).ToArray();
        ulong submission = 2_000_000;
        var coloured = 0L;
        var storedWords = 0L;
        ulong Checksum()
        {
            var checksum = 0xCBF29CE484222325UL;
            foreach (var target in targets)
            foreach (var word in MemoryMarshal.Cast<byte, uint>(rig.ReadImage(target, TargetSize, TargetSize, 16)))
            {
                checksum = (checksum ^ word) * 0x100000001B3UL;
                coloured += word != 0 ? 1 : 0;
            }

            foreach (var word in MemoryMarshal.Cast<byte, uint>(rig.ReadImage(stored, TargetSize, TargetSize)))
            {
                checksum = (checksum ^ word) * 0x100000001B3UL;
                storedWords += word != 0 ? 1 : 0;
            }

            return checksum;
        }

        try
        {
            for (var round = 0; round < warm + (rounds * arms.Length); round++)
            {
                var arm = arms.Length == 1 ? 0 : (round % 4) is 0 or 3 ? 0 : 1;
                foreach (var entry in switches) entry.SetNow(arm);
                _ = RenderRecorderStatistics.TakeInPlaceReport();
                rig.Host.CommandStream.EnqueueGraphics(address, (uint)words.Length, ++submission, null);
                // Time for the resolvers; spent awake, as the worker's core is at its clock in game.
                var ready = Stopwatch.GetTimestamp() + (Stopwatch.Frequency / 100);
                while (Stopwatch.GetTimestamp() < ready) Thread.SpinWait(20);
                var bytes = GC.GetAllocatedBytesForCurrentThread();
                var before = GameDispatchCostBenchTests.ThreadCounts();
                var started = ThreadCpuNanoseconds();
                rig.RecordPending();
                var elapsed = ThreadCpuNanoseconds() - started;
                var after = GameDispatchCostBenchTests.ThreadCounts();
                bytes = GC.GetAllocatedBytesForCurrentThread() - bytes;
                rig.Drain();
                _ = rig.Host.ReadAndResetPerfCounters();
                if (round < warm) continue;
                cpu[arm].Add(elapsed / 1e3 / draws);
                instructions[arm].Add((after.Instructions - before.Instructions) / (double)draws);
                cycles[arm].Add((after.Cycles - before.Cycles) / (double)draws);
                allocated[arm] += bytes;
                foreach (Match match in Regex.Matches(RenderRecorderStatistics.TakeInPlaceReport(), @"([a-z_]+)=(\d+)"))
                    reports[arm][match.Groups[1].Value] = reports[arm].GetValueOrDefault(match.Groups[1].Value) + long.Parse(match.Groups[2].Value);
                if (round >= warm + ((rounds - 1) * arms.Length)) checksums[arm] = Checksum();
            }
        }
        finally
        {
            for (var index = 0; index < switches.Length; index++) switches[index].SetNow(saved[index]);
        }

        static double At(List<double> values, int quarter) => values.Order().ElementAt(values.Count * quarter / 4);
        for (var arm = 0; arm < arms.Length; arm++)
        {
            Output.WriteLine($"Shaders, {string.Join("+", switches.Select(static entry => entry.Name))} {arms[arm]}: " +
                $"instructions {At(instructions[arm], 2):F0} (p25 {At(instructions[arm], 1):F0}), cycles {At(cycles[arm], 2):F0}, thread cpu median {At(cpu[arm], 2):F3} us/draw, p25 {At(cpu[arm], 1):F3}; " +
                $"{allocated[arm] / (double)(cpu[arm].Count * draws):F1} B/draw; checksum {checksums[arm]:X16}; per round " +
                string.Join(" ", reports[arm].Where(static pair => pair.Value != 0).Select(pair => $"{pair.Key}={pair.Value / (double)cpu[arm].Count:F1}")));
        }

        if (arms.Length == 2)
        {
            // Each round against the one beside it: what the two arms share (load, clock, tiering) drops out.
            var pairs = instructions[0].Zip(instructions[1], static (off, on) => on - off).ToList();
            var times = cpu[0].Zip(cpu[1], static (off, on) => on - off).ToList();
            Output.WriteLine($"on less off, by pairs of rounds: instructions median {At(pairs, 2):F0} (p25 {At(pairs, 1):F0}, p75 {At(pairs, 3):F0}), " +
                $"thread cpu median {At(times, 2):F3} us/draw (p25 {At(times, 1):F3}, p75 {At(times, 3):F3})");
        }

        Output.WriteLine($"{coloured} target words and {storedWords} stored words are not 0");
        Assert.NotEqual(0, coloured);
        Assert.NotEqual(0, storedWords);
        Assert.Single(checksums.Distinct());
        return new
        {
            variation = nameof(Variation.Shaders),
            items = draws,
            rounds,
            arms = arms.Select((name, arm) => new
            {
                arm = name,
                switches = switches.Select(static entry => entry.Name).ToArray(),
                cpuMedianMicroseconds = At(cpu[arm], 2),
                cpuP25Microseconds = At(cpu[arm], 1),
                instructionsMedian = At(instructions[arm], 2),
                cyclesMedian = At(cycles[arm], 2),
                allocatedBytesPerItem = allocated[arm] / (double)(cpu[arm].Count * draws),
                counters = reports[arm],
            }).ToArray(),
            checksum = $"{checksums[0]:X16}",
        };
    }
}
