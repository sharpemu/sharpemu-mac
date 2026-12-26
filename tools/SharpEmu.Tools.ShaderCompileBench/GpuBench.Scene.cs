// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

// mode=scene: compute programs that read their buffers through V#s loaded at run time (device-address loads), as many small
// dispatches one after another in a serial encoder - the shape one title records its skinning in, where the time of a
// dispatch is the latency of one dependent chain of loads and not throughput. The inputs are laid out by hand per program
// (Scenes): an instance table, a table of V#s, a mesh header behind each, and a device-address table of entries= ranges.
//   only=<hash prefix> dispatches=64 groups=1,5,12 entries=22000 index=8192,262144 (granules the table's index may have)
//   alts=<name>:<dir>  another translation of the same program (<index>.metal, dumpmsl=); check=1 compares what they store
internal static unsafe partial class GpuBench
{
    private sealed record Scene(uint InstanceStride, Func<uint, (uint Offset, uint Value)[]> Instance, (uint Offset, uint Value)[] Header,
        (int Slot, uint Value)[] User, int InstanceSlot, int[] DescriptorBuffers, int[] OnesBuffers, int CodeSlot = -1);

    private const uint One16 = 0x3C003C00u;

    private static readonly Dictionary<ulong, Scene> Scenes = new()
    {
        [0x62BEB7503135530A] = new(0x150, i => [(288, 2 * i), (224, 2 * i + 1), (228, 0), (232, 0), (236, 512), (324, i * 64)],
            [(88, 4096), (92, 4), (68, 0x8000), (16, 0x1000), (20, 0x2000)], [(10, 48), (12, 12)], 4, [1], []),
        [0xE223142E96665D2A] = new(0x150, i => [(288, 2 * i), (240, i * 64), (244, i * 64)],
            [(84, 4096 << 8)], [(10, 24)], 4, [1], []),
        [0x8A0639B4EE49244D] = new(0x150, i =>
            [(264, 0), (268, 4096), (288, 2 * i), (224, 2 * i + 1), (228, 0), (232, 0), (240, 512), (296, 0), (84, 0x00080808), (272, i * 512), (284, One16),
                (80, 0), (200, 0x3F800000), (88, 0), (92, One16)],
            [(88, 64 << 16), (72, 0x3000), (76, 0x4000), (124, 1), (64, 0x5000), (68, 0x8000), (16, 0x1000), (20, 0x2000), (8, 0x6000), (48, 0x7000), (96, One16)],
            [(4, 0x3A83126F), (17, 16), (23, 48), (25, 48), (27, 16), (33, 16)], 5, [1], [2], CodeSlot: 6),
    };

    public static int RunScene(string dir, Func<string, string, string> arg)
    {
        _arg = arg;
        MetalGpuBackend.Register();
        MetalRenderHost.ApplyTranslationSwitches();
        _device = MetalNative.MTLCreateSystemDefaultDevice();
        _queue = MetalNative.Send(_device, MetalNative.Selector("newCommandQueue"));
        _synth = new Synth(_device, pattern: true);
        var only = Arg("only", "").Split(',', StringSplitOptions.RemoveEmptyEntries).Select(static text => text.ToUpperInvariant()).ToArray();
        var items = LoadItems(dir, ["cs"], only).GroupBy(static item => item.Hash).Select(static group => group.First()).Where(static item => Scenes.ContainsKey(item.Hash)).ToList();
        if (Arg("dumpmsl", "") is { Length: > 0 } dump)
        {
            Directory.CreateDirectory(dump);
            foreach (var item in items)
            {
                File.WriteAllText(Path.Combine(dump, $"{item.Index}.metal"), item.Source);
            }

            File.WriteAllLines(Path.Combine(dump, "index.txt"), items.Select(static item => $"{item.Index} {item.Kind} {item.Hash:X16}"));
            if (Arg("dumponly", "0") == "1")
            {
                return 0;
            }
        }

        var variants = new List<Variant> { Variants()["base"] };
        foreach (var alt in Arg("alts", "").Split(',', StringSplitOptions.RemoveEmptyEntries))
        {
            var split = alt.IndexOf(':');
            var directory = alt[(split + 1)..];
            variants.Add(new Variant(alt[..split], "none", item => File.Exists(AltFile(directory, item)), _ => throw new InvalidOperationException(), _ => { })
                { AltDirectory = directory });
        }

        var dispatches = Int("dispatches", 64);
        var indexes = Arg("index", "8192").Split(',').Select(static text => int.Parse(text, CultureInfo.InvariantCulture)).ToArray();
        var groups = Arg("groups", "1,5,12").Split(',').Select(static text => uint.Parse(text, CultureInfo.InvariantCulture)).ToArray();
        var reps = Int("reps", 15);
        foreach (var item in items)
        {
            var built = CompileItem(item, variants, 4);
            foreach (var b in built.Where(static b => b.State == 0 && b.Notes != "n/a"))
            {
                Console.WriteLine($"{item.Id} {b.Variant.Name}: {b.Error}");
            }

            var live = built.Where(static b => b.State != 0).ToList();
            var memory = new SceneMemory(Scenes[item.Hash], dispatches, Int("entries", 22000), Int("seed", 1));
            var cases = (from b in live from granules in indexes from g in groups select (Built: b, Granules: granules, Groups: g)).ToList();
            var arguments = indexes.ToDictionary(static granules => granules, granules => memory.Arguments(item.Shader, granules));
            var samples = cases.ToDictionary(static c => c, static _ => new List<double>());
            var outputs = new Dictionary<(Built, int, uint), string>();
            for (var round = 0; round < reps + 4; round++)
            {
                for (var at = 0; at < cases.Count; at++)
                {
                    var run = cases[(at + round) % cases.Count];
                    if (round == 0 && Arg("check", "0") == "1")
                    {
                        _synth.ResetOutputs();
                    }

                    var micros = RunSceneOnce(item, run.Built, arguments[run.Granules], memory, run.Groups);
                    if (round == 0 && Arg("check", "0") == "1")
                    {
                        outputs[run] = _synth.OutputHash();
                    }

                    if (round >= 4)
                    {
                        samples[run].Add(micros / dispatches);
                    }
                }
            }

            foreach (var run in cases)
            {
                var list = samples[run];
                list.Sort();
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"{item.Hash:X16} {run.Built.Variant.Name,-10} index={run.Granules,-7} groups={run.Groups,-3} us/dispatch={list[list.Count / 2],7:F2} min={list[0],7:F2} " +
                    $"max_threads={run.Built.MaxThreads} compile_ms={run.Built.CompileMs:F0} out={outputs.GetValueOrDefault(run, "-")}"));
            }
        }

        return 0;
    }

    private static double RunSceneOnce(Item item, Built b, nint[] arguments, SceneMemory memory, uint groups)
    {
        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            var commands = MetalNative.Send(_queue, MetalNative.Selector("commandBuffer"));
            var encoder = MetalNative.Send(commands, MetalNative.Selector("computeCommandEncoder"));
            MetalNative.SendVoid(encoder, MetalNative.Selector("setComputePipelineState:"), b.State);
            var resources = _synth.Resources();
            fixed (nint* handles = resources)
            {
                MetalNative.SendUseResources(encoder, MetalNative.Selector("useResources:count:usage:"), handles, (nuint)resources.Length, UsageRead | UsageWrite);
            }

            var size = new MtlSize { Width = Math.Max(item.Shader.ThreadgroupSizeX, 1u), Height = Math.Max(item.Shader.ThreadgroupSizeY, 1u), Depth = Math.Max(item.Shader.ThreadgroupSizeZ, 1u) };
            var setBuffer = MetalNative.Selector("setBuffer:offset:atIndex:");
            for (var index = 0; index < arguments.Length; index++)
            {
                MetalNative.SendSetBuffer(encoder, setBuffer, arguments[index], 0, 0);
                MetalNative.SendSetBuffer(encoder, setBuffer, memory.User[index], 0, 1);
                MetalNative.SendDispatch(encoder, MetalNative.Selector("dispatchThreadgroups:threadsPerThreadgroup:"), new MtlSize { Width = groups, Height = 1, Depth = 1 }, size);
            }

            MetalNative.SendVoid(encoder, MetalNative.Selector("endEncoding"));
            MetalNative.SendVoid(commands, MetalNative.Selector("commit"));
            MetalNative.SendVoid(commands, MetalNative.Selector("waitUntilCompleted"));
            if (MetalNative.SendUInteger(commands, MetalNative.Selector("status")) != 4)
            {
                throw new InvalidOperationException(MetalNative.DescribeError(MetalNative.Send(commands, MetalNative.Selector("error"))));
            }

            return (MetalNative.SendDouble(commands, MetalNative.Selector("GPUEndTime")) - MetalNative.SendDouble(commands, MetalNative.Selector("GPUStartTime"))) * 1e6;
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }

    // Guest memory behind a device-address table of many ranges, with two V#s per instance: a raw one over a mesh header and a
    // 16-bit formatted one over a list of bone indices, each in a range of its own.
    private sealed class SceneMemory
    {
        private const ulong PageBytes = 16384;
        private const ulong SliceBytes = 256 << 10;
        private readonly Scene _scene;
        private readonly nint _instances, _descriptors, _ones, _guest;
        private readonly List<(ulong FirstPage, ulong PageCount, ulong Base)> _entries = [];
        private readonly ulong _code;

        public nint[] User { get; }

        public SceneMemory(Scene scene, int instances, int entries, int seed)
        {
            _scene = scene;
            var random = new Random(seed);
            var slices = (uint)(2 * instances + 1);
            _instances = _synth.Buffer((uint)instances * scene.InstanceStride + 4096, false);
            _descriptors = _synth.Buffer(3 << 20, false);
            _ones = _synth.Buffer(1 << 20, false);
            _guest = _synth.Buffer((uint)(slices * SliceBytes + (64 << 20)), false);
            Words(_ones).Fill(uint.MaxValue);
            var guest = Words(_guest);
            for (var word = 0; word < guest.Length; word++)
            {
                guest[word] = (uint)random.Next(1, 8) | ((uint)random.Next(1, 8) << 16);
            }

            // Guest ranges of 16 KiB to 1 MiB with gaps; the slices the V#s name sit in ranges spread evenly among them.
            var guestAddress = MetalNative.SendGpuAddress(_guest, MetalNative.Selector("gpuAddress"));
            var addresses = new ulong[slices];
            var page = 0x80_0000_0000UL / PageBytes;
            var slice = 0U;
            for (var entry = 0; entry < entries; entry++)
            {
                if (slice < slices && entry >= (long)slice * entries / slices)
                {
                    addresses[slice] = page * PageBytes;
                    _entries.Add((page, SliceBytes / PageBytes, guestAddress + slice * SliceBytes));
                    page += SliceBytes / PageBytes;
                    slice++;
                }
                else
                {
                    var pages = (ulong)random.Next(1, 65);
                    _entries.Add((page, pages, guestAddress + slices * SliceBytes + (ulong)random.Next(0, 2048) * PageBytes));
                    page += pages;
                }

                page += (ulong)random.Next(0, 5);
            }

            // The address space reaches as far up as the title's does.
            _entries.Add((0xC8_4000_0000UL / PageBytes, 64, guestAddress));
            _entries.Insert(0, (0x10_0000_0000UL / PageBytes, 64, guestAddress));
            _code = addresses[^1];
            var table = Words(_descriptors);
            for (var instance = 0U; instance < instances; instance++)
            {
                WriteDescriptor(table[(int)(8 * instance)..], addresses[2 * instance], 0, (uint)SliceBytes, (3u << 28) | (20u << 12) | 0xFACu);
                WriteDescriptor(table[(int)(8 * instance + 4)..], addresses[2 * instance + 1], 2, (uint)SliceBytes / 2, (11u << 12) | 0xFACu);
                foreach (var (offset, value) in scene.Header)
                {
                    guest[(int)((2 * instance * SliceBytes + offset) / 4)] = value;
                }

                foreach (var (offset, value) in scene.Instance(instance))
                {
                    Words(_instances)[(int)((instance * scene.InstanceStride + offset) / 4)] = value;
                }
            }

            User = new nint[instances];
            for (var instance = 0; instance < instances; instance++)
            {
                User[instance] = _synth.Buffer(4096, false);
                var words = Words(User[instance]);
                foreach (var (slot, value) in scene.User)
                {
                    words[slot] = value;
                }

                words[scene.InstanceSlot] = (uint)instance;
                if (scene.CodeSlot >= 0)
                {
                    words[scene.CodeSlot] = (uint)_code;
                    words[scene.CodeSlot + 1] = (uint)(_code >> 32);
                }
            }
        }

        private static Span<uint> Words(nint buffer) =>
            new((void*)MetalNative.Send(buffer, MetalNative.Selector("contents")), (int)(MetalNative.SendUInteger(buffer, MetalNative.Selector("length")) / 4));

        private static void WriteDescriptor(Span<uint> words, ulong address, uint stride, uint records, uint word3)
        {
            words[0] = (uint)address;
            words[1] = (uint)(address >> 32) | (stride << 16);
            words[2] = records;
            words[3] = word3;
        }

        // One argument buffer per dispatch, over a table whose index has at most this many granules.
        public nint[] Arguments(Gen5MslShader shader, int granules)
        {
            var index = MetalDeviceAddressIndex.Build(_entries, granules);
            var table = _synth.Buffer((uint)(_entries.Count * 24 + index.Length * 4), false);
            var bytes = MemoryMarshal.AsBytes(Words(table));
            for (var entry = 0; entry < _entries.Count; entry++)
            {
                BinaryPrimitives.WriteUInt64LittleEndian(bytes[(entry * 24)..], _entries[entry].FirstPage);
                BinaryPrimitives.WriteUInt64LittleEndian(bytes[(entry * 24 + 8)..], _entries[entry].PageCount);
                BinaryPrimitives.WriteUInt64LittleEndian(bytes[(entry * 24 + 16)..], _entries[entry].Base);
            }

            MemoryMarshal.AsBytes(index.AsSpan()).CopyTo(bytes[(_entries.Count * 24)..]);
            var gpu = static (nint handle) => MetalNative.SendGpuAddress(handle, MetalNative.Selector("gpuAddress"));
            var result = new nint[User.Length];
            for (var dispatch = 0; dispatch < result.Length; dispatch++)
            {
                var buffer = result[dispatch] = ArgumentBuffer(shader);
                var span = MemoryMarshal.AsBytes(Words(buffer));
                foreach (var field in shader.ArgumentLayout!.Fields)
                {
                    var at = span.Slice((int)field.ByteOffset, (int)field.ByteSize);
                    if (field.FieldKind == MslArgumentFieldKind.BufferPointers)
                    {
                        foreach (var (slot, handle) in _scene.DescriptorBuffers.Select(slot => (slot, _descriptors)).Append((0, _instances)).Concat(_scene.OnesBuffers.Select(slot => (slot, _ones))))
                        {
                            BinaryPrimitives.WriteUInt64LittleEndian(at[(slot * 8)..], gpu(handle));
                        }
                    }
                    else if (field.FieldKind == MslArgumentFieldKind.BufferByteCounts)
                    {
                        foreach (var (slot, handle) in _scene.DescriptorBuffers.Select(slot => (slot, _descriptors)).Append((0, _instances)).Concat(_scene.OnesBuffers.Select(slot => (slot, _ones))))
                        {
                            BinaryPrimitives.WriteUInt32LittleEndian(at[(slot * 4)..], (uint)MetalNative.SendUInteger(handle, MetalNative.Selector("length")));
                        }
                    }
                    else if (field.Kind == DescriptorBindingKind.DeviceAddressPageTable)
                    {
                        if (field.FieldKind == MslArgumentFieldKind.Pointer)
                        {
                            BinaryPrimitives.WriteUInt64LittleEndian(at, gpu(table));
                        }
                        else
                        {
                            BinaryPrimitives.WriteUInt32LittleEndian(at, (uint)_entries.Count | MetalDeviceAddressIndex.IndexedFlag);
                        }
                    }
                    else if (field.Kind == DescriptorBindingKind.ShaderData && field.FieldKind == MslArgumentFieldKind.Pointer)
                    {
                        BinaryPrimitives.WriteUInt64LittleEndian(at, gpu(User[dispatch]));
                    }
                }
            }

            return result;
        }
    }
}
