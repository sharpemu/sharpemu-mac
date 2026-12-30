// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// What one dispatch costs the thread that records it, on dispatches shaped like an open-world title's: of the 3,900 a
/// frame it records, each binds on average 8.0 read-only buffers, 1.4 written ones, 0.27 storage images and some ten
/// sampled ones (two in three of them empty slots), and seven in ten read through a guest pointer. Descriptors come from a
/// table of the dispatch's own, runs of four dispatches share a program, a command buffer holds about seventy, and every
/// round binds other buffers than the one before, so nothing is answered by repeating the last binding.
/// The scene records on the test's thread, so its CPU time is the worker's; the program resolver keeps its own threads.
/// </summary>
public sealed class GameDispatchCostBenchTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Rgba8 = 56;
    private const uint Rgba32F = 77;
    private const uint Edge = 8;
    private const int Records = 64;
    private const int Run = 4;

    private static readonly MethodInfo ReadBindingCounters =
        typeof(MetalRenderHost).GetMethod("TakeReadBindingCounters", BindingFlags.Instance | BindingFlags.NonPublic)!;

    [DllImport("libSystem.dylib")]
    private static extern ulong clock_gettime_nsec_np(int clockId);

    [DllImport("libSystem.dylib")]
    private static extern unsafe int thread_selfcounts(int type, ulong* counts, nint bytes);

    // Instructions and cycles of this thread so far: unlike its CPU time, the first hardly moves with what else the machine
    // runs, the other cores' share of the caches and the clock.
    internal static unsafe (ulong Instructions, ulong Cycles) ThreadCounts()
    {
        var counts = stackalloc ulong[2];
        return thread_selfcounts(1, counts, 16) == 0 ? (counts[0], counts[1]) : default;
    }

    // CLOCK_THREAD_CPUTIME_ID.
    private static ulong ThreadCpuNanoseconds() => clock_gettime_nsec_np(16);

    /// <summary>The slots of a program and how many of twenty runs use one like it.</summary>
    internal sealed record Shape(string Name, int Weight, int Reads, int Writes, int Textures, int Empty, int Storage, bool Pointer, bool Indirect);

    internal static readonly Shape[] Shapes =
    [
        new("small", 8, Reads: 3, Writes: 1, Textures: 0, Empty: 0, Storage: 0, Pointer: true, Indirect: false),
        new("buffers", 4, Reads: 12, Writes: 2, Textures: 0, Empty: 0, Storage: 0, Pointer: true, Indirect: true),
        new("textures", 4, Reads: 14, Writes: 1, Textures: 12, Empty: 28, Storage: 0, Pointer: false, Indirect: false),
        new("images", 2, Reads: 9, Writes: 1, Textures: 8, Empty: 12, Storage: 1, Pointer: true, Indirect: false),
        new("stores", 2, Reads: 5, Writes: 3, Textures: 2, Empty: 0, Storage: 1, Pointer: true, Indirect: true),
    ];

    // WRITE_DATA of one dword to memory, confirmed.
    private static void WriteData(ScenePm4 pm4, ulong address, uint value) =>
        pm4.Packet(0x37, (5u << 8) | (1u << 20), Descriptors.Lo(address), Descriptors.Hi(address), value);

    // s[0:1] the table: V#s of the reads, then of the writes (16 bytes each), T#s (32 bytes each), one S#; s[2:3] a guest
    // pointer. Each value read is added to v1, which every written buffer and image takes. 64 threads, v0 the lane.
    internal static uint[] Program(Shape shape, int salt)
    {
        var code = new List<uint>
        {
            0x7E0202FFu, (uint)salt,   // v_mov_b32_e32 v1, salt
            0x340A0082u,               // v_lshlrev_b32_e32 v5, 2, v0
            0x360C0087u,               // v_and_b32_e32 v6, 7, v0
            0x2C0E0083u,               // v_lshrrev_b32_e32 v7, 3, v0
            0x7E1002F0u,               // v_mov_b32_e32 v8, 0.5
            0x7E1202F0u,               // v_mov_b32_e32 v9, 0.5
        };
        const uint waitScalar = 0xBF8CC07Fu;
        const uint waitVector = 0xBF8C3F70u;
        void Load(uint opcode, uint destination, uint offset)
        {
            code.Add(opcode | (destination << 6));
            code.Add(0xFA000000u | offset);
        }

        var offset = 0u;
        for (var buffer = 0; buffer < shape.Reads; buffer++, offset += 16)
        {
            Load(0xF4080000u, 8, offset);              // s_load_dwordx4 s[8:11], s[0:1], offset
            code.Add(waitScalar);
            code.AddRange([0xE0302000u, 0x80020200u]); // buffer_load_dword v2, v0, s[8:11], 0 idxen
            code.Add(waitVector);
            code.Add(0x4A020501u);                     // v_add_nc_u32_e32 v1, v1, v2
        }

        var writes = offset;
        offset += (uint)shape.Writes * 16;
        var textures = offset = (offset + 31) & ~31u;
        var sampler = textures + (uint)(shape.Textures + shape.Empty + shape.Storage) * 32;
        if (shape.Textures + shape.Empty != 0)
        {
            Load(0xF4080000u, 20, sampler);            // s_load_dwordx4 s[20:23], s[0:1], sampler
        }

        for (var texture = 0; texture < shape.Textures + shape.Empty; texture++, offset += 32)
        {
            Load(0xF40C0000u, 12, offset);             // s_load_dwordx8 s[12:19], s[0:1], offset
            code.Add(waitScalar);
            code.AddRange([0xF09C0108u, 0x00A30208u]); // image_sample_lz v2, v[8:9], s[12:19], s[20:23] dmask:0x1 dim:2D
            code.Add(waitVector);
            code.Add(0x4A020501u);                     // v_add_nc_u32_e32 v1, v1, v2
        }

        if (shape.Pointer)
        {
            code.AddRange([0xDC308000u, 0x02020005u]); // global_load_dword v2, v5, s[2:3]
            code.Add(waitVector);
            code.Add(0x4A020501u);                     // v_add_nc_u32_e32 v1, v1, v2
        }

        for (var buffer = 0; buffer < shape.Writes; buffer++)
        {
            Load(0xF4080000u, 8, writes + (uint)buffer * 16);
            code.Add(waitScalar);
            code.AddRange([0xE0702000u, 0x80020100u]); // buffer_store_dword v1, v0, s[8:11], 0 idxen
        }

        for (var image = 0; image < shape.Storage; image++, offset += 32)
        {
            Load(0xF40C0000u, 12, offset);
            code.Add(waitScalar);
            code.AddRange([0xF0201108u, 0x00030106u]); // image_store v1, v[6:7], s[12:19] dmask:0x1 dim:2D unorm
        }

        code.Add(0xBF810000u);
        return [.. code];
    }

    // SHARPEMU_GAME_DISPATCH_BENCH_OUTPUT=<path>: worker microseconds per dispatch over _ROUNDS (60) rounds of _DISPATCHES
    // (2800) after _WARM (24), of the shapes in _SHAPES (a comma list; all by default), with a checksum of everything stored.
    // SHARPEMU_SCENE_MEMORY_MB=1024 at least. Compare builds by running their benches in turn.
    [Fact]
    public void MeasureGameShapedDispatchesWhenRequested()
    {
        var path = Environment.GetEnvironmentVariable("SHARPEMU_GAME_DISPATCH_BENCH_OUTPUT");
        if (path is null) return;
        Environment.SetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE", "1");
        // On a thread with a class of its own, as a title's worker: on an efficiency core a dispatch takes twice as long.
        Exception? failure = null;
        var worker = SharpEmu.HLE.Host.HostHelperThread.Start("dispatch bench", 16 * 1024 * 1024, () => failure = Record.Exception(() => Measure(path)),
            SharpEmu.HLE.Host.HostThreadQos.UserInteractive);
        Assert.True(worker.Join(TimeSpan.FromMinutes(20)));
        if (failure is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(failure);
    }

    private void Measure(string path)
    {
        static int Setting(string name, int fallback) =>
            int.TryParse(Environment.GetEnvironmentVariable($"SHARPEMU_GAME_DISPATCH_BENCH_{name}"), out var value) && value > 0 ? value : fallback;
        var dispatches = Setting("DISPATCHES", 2800);
        var rounds = Setting("ROUNDS", 60);
        var warm = Setting("WARM", 24);
        var perCommit = Setting("PER_COMMIT", 70);
        var variants = Setting("VARIANTS", 4);
        var programsPerShape = Setting("PROGRAMS", 12);
        var names = Environment.GetEnvironmentVariable("SHARPEMU_GAME_DISPATCH_BENCH_SHAPES")?.Split(',');
        var shapes = Shapes.Where(shape => names is null || names.Contains(shape.Name)).ToArray();
        using var rig = CreateRig();
        Assert.NotNull(rig);

        var random = new Random(20261228);
        uint[] Words(int count) => Enumerable.Range(0, count).Select(_ => (uint)random.Next(1 << 20)).ToArray();
        // Read ranges spread over a few hundred megabytes, as a title's arenas are; textures and stored images on their own pages.
        var reads = Enumerable.Range(0, 6000).Select(index =>
        {
            var at = rig.Memory.Allocate(index % 16 == 0 ? 0x40000UL : 0x1000UL, 256);
            rig.Memory.Write<uint>(at, Words(Records));
            return at;
        }).ToArray();
        ulong Texels(uint bytesPerTexel)
        {
            var at = rig.Memory.Allocate(0x10000, 0x10000);
            rig.Memory.Write<uint>(at, Words((int)(SceneDraws.LinearPitchBytes(Edge, bytesPerTexel) / 4 * Edge)));
            return at;
        }

        var textures = Enumerable.Range(0, 384).Select(_ => Texels(4)).ToArray();
        var stored = Enumerable.Range(0, 256).Select(_ => Texels(16)).ToArray();
        var order = shapes.SelectMany((shape, index) => Enumerable.Repeat(index, shape.Weight)).OrderBy(_ => random.Next()).ToArray();
        var programs = shapes.Select(shape => Enumerable.Range(0, programsPerShape).Select(salt => rig.Program(Program(shape, salt + 1))).ToArray()).ToArray();
        var groupsAt = rig.Memory.Upload<uint>([1, 1, 1, 0], 256);
        var written = new List<ulong>();
        // Ranges of their own over the read arenas, more than the read-only memo holds: about one read in twelve of the title's
        // is not in it. And megabyte ranges to write, whose pages no image owns.
        var spread = Enumerable.Range(0, 24).Select(_ =>
        {
            var at = rig.Memory.Allocate(0x40_0000, 0x10000);
            rig.Memory.Write<uint>(at, Words(0x10_0000));
            return at;
        }).ToArray();
        var arenas = Enumerable.Range(0, 48).Select(_ => rig.Memory.Allocate(0x20_0000, 0x10000)).ToArray();
        written.AddRange(arenas);
        var labels = rig.Memory.Allocate(0x1_0000, 0x1000);
        var spreadReads = 0;
        // The V#s of those reads, by variant: each round gives them other ranges, as a title's tables name other memory every frame.
        var moved = Enumerable.Range(0, variants).Select(_ => new List<(int Dispatch, int Word)>()).ToArray();
        var tables = Enumerable.Range(0, variants).Select(_ => new List<ulong>()).ToArray();
        var streams = new List<(ulong Address, uint Length)[]>();
        for (var variant = 0; variant < variants; variant++)
        {
            var slices = new List<(ulong, uint)>();
            var pm4 = new ScenePm4();
            for (var dispatch = 0; dispatch < dispatches; dispatch++)
            {
                var run = dispatch / Run;
                var kind = order[run % order.Length];
                var shape = shapes[kind];
                var table = new List<uint>();
                for (var buffer = 0; buffer < shape.Reads; buffer++)
                {
                    // Half of what a dispatch reads is shared by its run (constants), half its own.
                    var of = buffer % 2 == 0 ? run * 31 + buffer : dispatch * 13 + buffer * 7 + variant * 1009;
                    if (buffer == shape.Reads - 1 && dispatch % 3 != 0)
                    {
                        var at = spreadReads++;
                        moved[variant].Add((dispatch, table.Count));
                        table.AddRange(Descriptors.Buffer(spread[at % spread.Length] + (ulong)(at / spread.Length % 16000) * 256, 4, Records, 20));
                        continue;
                    }

                    table.AddRange(Descriptors.Buffer(reads[of % reads.Length], 4, Records, 20));
                }

                for (var buffer = 0; buffer < shape.Writes; buffer++)
                {
                    if (buffer == 0 && dispatch % 4 == 1)
                    {
                        table.AddRange(Descriptors.Buffer(arenas[dispatch / 4 % arenas.Length], 4, 0x20_0000 / 4, 20));
                        continue;
                    }

                    var at = rig.Memory.Upload<uint>(new uint[Records], 256);
                    written.Add(at);
                    table.AddRange(Descriptors.Buffer(at, 4, Records, 20));
                }

                while (table.Count % 8 != 0) table.Add(0);
                for (var texture = 0; texture < shape.Textures; texture++)
                    table.AddRange(Descriptors.Texture(textures[(dispatch * 5 + texture * 3 + variant * 17) % textures.Length], Rgba8, Edge, Edge));
                table.AddRange(new uint[shape.Empty * 8]);
                for (var image = 0; image < shape.Storage; image++)
                    table.AddRange(Descriptors.Texture(stored[(dispatch + image) % stored.Length], Rgba32F, Edge, Edge));
                table.AddRange(Descriptors.Sampler());
                var address = rig.Memory.Upload<uint>([.. table], 256);
                tables[variant].Add(address);
                var pointer = reads[(dispatch * 3 + variant) % reads.Length];
                var state = new SceneState(1, 1);
                state.Context.Clear();
                state.Uconfig.Clear();
                state.ComputeShader(programs[kind][run % programsPerShape], Records, 1, 1,
                    [Descriptors.Lo(address), Descriptors.Hi(address), Descriptors.Lo(pointer), Descriptors.Hi(pointer)], true, false, false, 0, 0);
                state.Emit(pm4);
                if (shape.Indirect)
                {
                    pm4.DispatchIndirect(groupsAt);
                }
                else
                {
                    pm4.DispatchDirect(1, 1, 1);
                }

                if (dispatch % 24 == 23) pm4.Event(ScenePm4.EventCsPartialFlush);
                if (dispatch % 24 == 11) WriteData(pm4, labels + (ulong)(dispatch / 24 % 2048) * 32, (uint)dispatch);
                if (dispatch % perCommit == perCommit - 1 || dispatch == dispatches - 1)
                {
                    var words = pm4.ToArray();
                    slices.Add((rig.Memory.Upload<uint>(words, 256), (uint)words.Length));
                    pm4 = new ScenePm4();
                }
            }

            streams.Add([.. slices]);
        }

        ulong submission = 1000;
        var arms = EncodeArms.Requested(variants, warm);
        var cpu = new List<double>();
        var instructionCounts = new List<double>();
        var cycleCounts = new List<double>();
        var textureWords = Words(16);
        long allocated = 0;
        var metered = 0UL;
        for (var round = 0; round < warm + rounds; round++)
        {
            if (round == warm) _ = ReadBindingCounters.Invoke(rig.Host, null);
            var bytes = GC.GetAllocatedBytesForCurrentThread();
            foreach (var (dispatch, word) in moved[round % variants])
            {
                var at = spreadReads++;
                rig.Memory.Write<uint>(tables[round % variants][dispatch] + (ulong)word * 4,
                    Descriptors.Buffer(spread[at % spread.Length] + (ulong)(at / spread.Length % 16000) * 256, 4, Records, 20));
            }

            foreach (var (address, length) in streams[round % variants])
            {
                rig.Host.CommandStream.EnqueueGraphics(address, length, ++submission, null);
            }

            // The resolver threads get ahead, as they do in a title, whose stream is queued long before it is recorded.
            Thread.Sleep(5);
            arms?.Begin(rig.Host, round);
            // Only the worker's own steps count: between two of them the rig yields for as long as the queue needs, which a
            // title's worker does not.
            ulong instructions = 0, cycles = 0, spent = 0;
            var steps = 0UL;
            void Meter(Action step)
            {
                var (instructionsBefore, cyclesBefore) = ThreadCounts();
                var started = ThreadCpuNanoseconds();
                step();
                spent += ThreadCpuNanoseconds() - started;
                var (instructionsAfter, cyclesAfter) = ThreadCounts();
                instructions += instructionsAfter - instructionsBefore;
                cycles += cyclesAfter - cyclesBefore;
                steps++;
            }

            rig.RecordPending(Meter);
            Meter(() => rig.Host.FlushCommandBuffer());
            // The meter's own system calls, which every empty step of the loop pays, are no part of a dispatch.
            var (measuredInstructions, measuredCycles, measuredSpent, measuredSteps) = (instructions, cycles, spent, steps);
            for (var empty = 0; empty < 256; empty++) Meter(static () => { });
            instructions = measuredInstructions - ((instructions - measuredInstructions) * measuredSteps / 256);
            cycles = measuredCycles - ((cycles - measuredCycles) * measuredSteps / 256);
            spent = measuredSpent - ((spent - measuredSpent) * measuredSteps / 256);
            if (round >= warm) metered += measuredSteps;
            bytes = GC.GetAllocatedBytesForCurrentThread() - bytes;
            rig.Drain();
            arms?.End(round, spent / 1e6, instructions);
            // The guest writes a few textures between frames: their next use uploads them, and moves what the memos stand on.
            for (var texture = 0; texture < 8; texture++)
            {
                rig.Memory.Write<uint>(textures[(round * 8 + texture) % textures.Length], textureWords);
            }

            if (round < warm) continue;
            instructionCounts.Add(instructions / (double)dispatches);
            cycleCounts.Add(cycles / (double)dispatches);
            cpu.Add(spent / 1e3 / dispatches);
            allocated += bytes;
        }

        var bindings = (string)ReadBindingCounters.Invoke(rig.Host, null)!;
        var checksum = 0xCBF29CE484222325UL;
        foreach (var at in written.Concat(stored))
        {
            foreach (var word in rig.Read<uint>(at, Records)) checksum = (checksum ^ word) * 0x100000001B3UL;
        }

        Assert.Empty(rig.Fatals);
        cpu.Sort();
        instructionCounts.Sort();
        cycleCounts.Sort();
        var median = cpu[cpu.Count / 2];
        foreach (var arm in arms?.Report() ?? []) Output.WriteLine(arm);
        Output.WriteLine($"worker cpu {median:F3} us/dispatch, p25 {cpu[cpu.Count / 4]:F3}, min {cpu[0]:F3}; {allocated / (double)(rounds * dispatches):F0} B; checksum {checksum:X16}");
        File.WriteAllText(path, JsonSerializer.Serialize(new
        {
            arch = RuntimeInformation.ProcessArchitecture.ToString(),
            dispatches,
            rounds,
            cpuMedianMicroseconds = median,
            cpuP25Microseconds = cpu[cpu.Count / 4],
            cpuMinMicroseconds = cpu[0],
            instructionsMedian = instructionCounts[instructionCounts.Count / 2],
            cyclesMedian = cycleCounts[cycleCounts.Count / 2],
            allocatedBytesPerDispatch = allocated / (double)(rounds * dispatches),
            checksum = $"{checksum:X16}",
            stepsPerRound = metered / (ulong)rounds,
            bindings,
        }, new JsonSerializerOptions { WriteIndented = true }));
    }
}
