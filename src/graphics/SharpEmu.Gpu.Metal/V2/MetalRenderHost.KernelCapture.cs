// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// Kernel capture, a diagnostic off by default: one in-game dispatch of a chosen compute program, dumped whole so
// tools/kernel-bench can replay it on the same inputs and compare its outputs byte for byte (docs/macos/configuration.md).
// - SHARPEMU_DIAG_KERNEL_CAPTURE=<hash prefix,...>: hex prefixes of the compute programs to capture (VertexHash, X16).
// - SHARPEMU_DIAG_KERNEL_CAPTURE_DIR=<dir>: where captures go (default ~/.sharpemu/kernel-captures), one directory per
//   dispatch, <hash16>-<n>: manifest.json, kernel.metal (the MSL the game compiled), arguments.bin (the stage's argument
//   buffer as bound), push.bin, r<k>.in/.out (buffer regions), t<k>.in/.out (textures, every slice and level), b<k>.bin.
//   An .out file is written only when the dispatch changed the bytes.
// - SHARPEMU_DIAG_KERNEL_CAPTURE_AFTER_S=<seconds> (default 0): no capture before the GPU host has run this long.
// - SHARPEMU_DIAG_KERNEL_CAPTURE_COUNT=<n> (default 1): dispatches per program; _SKIP=<n> (default 0) skips that many first.
// - SHARPEMU_DIAG_KERNEL_CAPTURE_MAX_MB=<n> (default 600): a capture past this size is dropped with a message.
// A captured dispatch waits for the GPU before and after it (the inputs are what the GPU sees where the dispatch sits),
// so a run with captures is not a timing run. What the capture cannot reproduce is refused with a [KERNEL-CAPTURE] line
// rather than written incomplete: staged label reads, device-address programs, bindless tables, texture buffers,
// multisampled or combined depth-stencil textures, unknown pixel formats.
internal sealed partial class MetalRenderHost
{
    private sealed class KernelCaptureSettings
    {
        public required string[] Prefixes;
        public required string Directory;
        public double AfterSeconds;
        public int PerProgram = 1;
        public int Skip;
        public long MaxBytes = 600L << 20;

        public static KernelCaptureSettings? FromEnvironment()
        {
            var list = Environment.GetEnvironmentVariable("SHARPEMU_DIAG_KERNEL_CAPTURE");
            if (string.IsNullOrWhiteSpace(list))
            {
                return null;
            }

            var prefixes = list.Split([',', ';'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Select(prefix => prefix.Replace("0x", "", StringComparison.OrdinalIgnoreCase).ToUpperInvariant())
                .Where(prefix => prefix.Length != 0)
                .ToArray();
            var directory = Environment.GetEnvironmentVariable("SHARPEMU_DIAG_KERNEL_CAPTURE_DIR");
            if (string.IsNullOrWhiteSpace(directory))
            {
                directory = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".sharpemu", "kernel-captures");
            }

            static double Number(string name, double fallback) =>
                double.TryParse(Environment.GetEnvironmentVariable(name), NumberStyles.Float, CultureInfo.InvariantCulture, out var value)
                    ? value
                    : fallback;

            return new KernelCaptureSettings
            {
                Prefixes = prefixes,
                Directory = directory,
                AfterSeconds = Number("SHARPEMU_DIAG_KERNEL_CAPTURE_AFTER_S", 0),
                PerProgram = (int)Number("SHARPEMU_DIAG_KERNEL_CAPTURE_COUNT", 1),
                Skip = (int)Number("SHARPEMU_DIAG_KERNEL_CAPTURE_SKIP", 0),
                MaxBytes = (long)Number("SHARPEMU_DIAG_KERNEL_CAPTURE_MAX_MB", 600) << 20,
            };
        }

        public bool Matches(ulong hash)
        {
            var text = hash.ToString("X16", CultureInfo.InvariantCulture);
            foreach (var prefix in Prefixes)
            {
                if (text.StartsWith(prefix, StringComparison.Ordinal))
                {
                    return true;
                }
            }

            return false;
        }
    }

    private static readonly KernelCaptureSettings? KernelCaptureConfig = KernelCaptureSettings.FromEnvironment();
    private static readonly long KernelCaptureEpoch = System.Diagnostics.Stopwatch.GetTimestamp();
    private readonly Dictionary<ulong, int> _kernelCaptureSeen = new();
    private readonly HashSet<string> _kernelCaptureRefusals = new();

    private sealed class CapturedRegion
    {
        public nint Buffer;
        public ulong Offset;
        public ulong Length;
        public byte[] In = [];
        public bool Compare = true;
    }

    private sealed class CapturedTexture
    {
        public nint Handle;
        public ulong Type, Format, Width, Height, Depth, ArrayLength, Levels, Usage;
        public nint Root;
        public List<(ulong Slice, ulong Level, ulong Offset, ulong RowBytes, ulong ImageBytes, ulong W, ulong H, ulong D, ulong Plane)> Parts = [];
        public ulong Bytes;
        public byte[] In = [];
    }

    private sealed class KernelCaptureState
    {
        public required MetalPipelineEntry Entry;
        public required string Directory;
        public uint GroupsX, GroupsY, GroupsZ;
        public bool Indirect;
        public byte[] Arguments = [];
        public byte[] Push = [];
        public readonly List<CapturedRegion> Regions = [];
        public readonly List<CapturedTexture> Textures = [];
        public readonly List<byte[]> Blobs = [];
        public readonly List<string> Samplers = [];
        public readonly List<string> Fields = [];
        public string Source = string.Empty;
        public string Constants = string.Empty;
    }

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static partial float KernelCaptureSendFloat(nint receiver, nint selector);

    private static ulong KernelCaptureValue(nint receiver, string selector) =>
        (ulong)MetalV2Native.SendValue(receiver, MetalNative.Selector(selector));

    private void KernelCaptureRefuse(ulong hash, string reason)
    {
        if (_kernelCaptureRefusals.Add($"{hash:X16}:{reason}"))
        {
            Console.Error.WriteLine($"[KERNEL-CAPTURE] refused hash=0x{hash:X16}: {reason}");
        }
    }

    /// <summary>Before a dispatch is encoded: waits for the GPU and reads every input the dispatch binds, when the
    /// bound program is one SHARPEMU_DIAG_KERNEL_CAPTURE asks for. Null otherwise (the normal case: one static check).</summary>
    private KernelCaptureState? KernelCaptureBegin(uint groupsX, uint groupsY, uint groupsZ, MetalGuestRange indirect)
    {
        if (KernelCaptureConfig is not { } config || _pendingComputePipeline is not { } entry || !config.Matches(entry.VertexHash))
        {
            return null;
        }

        var seconds = System.Diagnostics.Stopwatch.GetElapsedTime(KernelCaptureEpoch).TotalSeconds;
        if (seconds < config.AfterSeconds)
        {
            return null;
        }

        var hash = entry.VertexHash;
        _kernelCaptureSeen.TryGetValue(hash, out var seen);
        if (seen >= config.Skip + config.PerProgram)
        {
            return null;
        }

        _kernelCaptureSeen[hash] = seen + 1;
        if (seen < config.Skip)
        {
            return null;
        }

        var stage = _bufferWordComputeStage;
        var plan = _lastPlans[StageCompute];
        if (stage is null || !ReferenceEquals(_bufferWordComputeEntry, entry) || plan is null ||
            !_stageArgumentValid[StageCompute] || !ReferenceEquals(stage.Program.Bindings, _lastPlanLayouts[StageCompute]))
        {
            KernelCaptureRefuse(hash, "the committed compute stage is not this dispatch's");
            _kernelCaptureSeen[hash] = seen;
            return null;
        }

        if (_labelStagedPending.Count != 0 || entry.PersistentThreads)
        {
            KernelCaptureRefuse(hash, _labelStagedPending.Count != 0 ? "staged label reads" : "persistent threads");
            return null;
        }

        FlushAndWaitForGpu();
        var capture = new KernelCaptureState
        {
            Entry = entry,
            Directory = Path.Combine(config.Directory, $"{hash:X16}-{seen - config.Skip}"),
            GroupsX = groupsX,
            GroupsY = groupsY,
            GroupsZ = groupsZ,
            Indirect = indirect.IsValid,
        };
        if (indirect.IsValid)
        {
            var words = KernelCaptureReadBuffer(indirect.Buffer, indirect.Offset, 12);
            capture.GroupsX = BinaryPrimitives.ReadUInt32LittleEndian(words);
            capture.GroupsY = BinaryPrimitives.ReadUInt32LittleEndian(words.AsSpan(4));
            capture.GroupsZ = BinaryPrimitives.ReadUInt32LittleEndian(words.AsSpan(8));
        }

        capture.Arguments = KernelCaptureReadBuffer(
            _stageArgumentBuffers[StageCompute], _stageArgumentOffsets[StageCompute], Math.Max(plan.Layout.ByteSize, 16u));
        if (_hasPushData && (_preparedStageMask & (1 << StageCompute)) != 0)
        {
            capture.Push = KernelCaptureReadBuffer(_pushBuffer, _pushOffset, (ulong)PushData.ByteSize);
        }

        var description = entry.ComputeDescription;
        if (description is null)
        {
            KernelCaptureRefuse(hash, "no compute description");
            return null;
        }

        var module = RequireModule(description.Program);
        var shader = module.Compiled.AcquireShader();
        capture.Source = shader.Source;
        capture.Constants = string.Join(",", shader.BufferWordConstants.Select(constant =>
            $"{constant.Index}={(constant.Dword < (uint)stage.ShaderData.Length ? stage.ShaderData[constant.Dword] : 0u)}"));

        var error = KernelCaptureFields(capture, stage, plan);
        if (error is not null)
        {
            KernelCaptureRefuse(hash, error);
            return null;
        }

        foreach (var region in capture.Regions)
        {
            region.In = KernelCaptureReadBuffer(region.Buffer, region.Offset, region.Length);
        }

        foreach (var texture in capture.Textures)
        {
            texture.In = KernelCaptureReadTexture(texture);
        }

        return capture;
    }

    // The argument buffer's fields: the resources behind every pointer, texture and sampler it holds.
    private string? KernelCaptureFields(KernelCaptureState capture, MetalStageBindings stage, ArgumentPlan plan)
    {
        var textureIds = new Dictionary<ulong, nint>();
        for (var index = 0; index < stage.ImageCount; index++)
        {
            if (stage.Textures[index] != 0)
            {
                textureIds[stage.TextureIds[index]] = stage.Textures[index];
            }

            if (stage.MipTextures.Length > index && stage.MipTextures[index] is { } mips)
            {
                for (var mip = 0; mip < mips.Length; mip++)
                {
                    textureIds[stage.MipTextureIds[index]![mip]] = mips[mip];
                }
            }
        }

        var textureIndex = new Dictionary<nint, int>();
        var samplerIndex = new Dictionary<ulong, int>();
        var bufferElements = new List<(int Field, int Element, nint Buffer, ulong Offset, ulong Length)>();
        var json = new StringBuilder();
        for (var fieldIndex = 0; fieldIndex < plan.Fields.Length; fieldIndex++)
        {
            var field = plan.Fields[fieldIndex];
            var elements = new List<string>();
            switch (field.FieldKind)
            {
                case MslArgumentFieldKind.BufferPointers:
                    var pointers = BufferFieldCount(field, stage, sizeof(ulong), (int)field.ByteSize);
                    for (var index = 0; index < pointers; index++)
                    {
                        var range = stage.Buffers[index];
                        var length = stage.BufferLengths[index];
                        if (!range.IsValid || length == 0)
                        {
                            elements.Add("null");
                            continue;
                        }

                        bufferElements.Add((fieldIndex, index, range.Buffer, range.Offset, length));
                        elements.Add($"{{\"buffer\":{bufferElements.Count - 1}}}");
                    }

                    break;
                case MslArgumentFieldKind.Textures:
                    for (var index = 0; index < field.Count; index++)
                    {
                        var id = BinaryPrimitives.ReadUInt64LittleEndian(capture.Arguments.AsSpan((int)field.ByteOffset + (index * 8)));
                        if (id == 0)
                        {
                            elements.Add("null");
                            continue;
                        }

                        if (!textureIds.TryGetValue(id, out var handle))
                        {
                            return $"texture field {field.Name}[{index}] holds a resource id no binding has (a dummy?)";
                        }

                        var root = handle;
                        while (MetalNative.Send(root, SelKernelCaptureParent) is var parent && parent != 0)
                        {
                            root = parent;
                        }

                        if (!textureIndex.TryGetValue(root, out var position))
                        {
                            var texture = KernelCaptureDescribeTexture(root, out var refusal);
                            if (texture is null)
                            {
                                return $"texture field {field.Name}[{index}]: {refusal}";
                            }

                            position = capture.Textures.Count;
                            capture.Textures.Add(texture);
                            textureIndex[root] = position;
                        }

                        // A view (a mip, a format reinterpretation, the stencil of a depth-stencil texture) is made
                        // again on the replayed root, so views of one texture alias as in the game.
                        // A root made with a swizzle (MTLTextureDescriptor.swizzle) is replayed with it, through a view.
                        elements.Add(handle == root && (KernelCaptureValue(handle, "swizzle") & 0xFFFFFFFF) == 0x05040302
                            ? $"{{\"texture\":{position}}}"
                            : $"{{\"texture\":{position},\"view\":[{KernelCaptureValue(handle, "pixelFormat")},{KernelCaptureValue(handle, "textureType")}," +
                              $"{KernelCaptureValue(handle, "parentRelativeLevel")},{KernelCaptureValue(handle, "mipmapLevelCount")}," +
                              $"{KernelCaptureValue(handle, "parentRelativeSlice")},{KernelCaptureViewSlices(handle)}," +
                              $"{KernelCaptureValue(handle, "swizzle") & 0xFFFFFFFF}]}}");
                    }

                    break;
                case MslArgumentFieldKind.Samplers:
                    for (var index = 0; index < field.Count; index++)
                    {
                        var id = BinaryPrimitives.ReadUInt64LittleEndian(capture.Arguments.AsSpan((int)field.ByteOffset + (index * 8)));
                        if (id == 0)
                        {
                            elements.Add("null");
                            continue;
                        }

                        if (!samplerIndex.TryGetValue(id, out var position))
                        {
                            var found = false;
                            foreach (var (key, value) in _samplers)
                            {
                                if (value.ResourceId == id)
                                {
                                    capture.Samplers.Add(KernelCaptureDescribeSampler(key));
                                    found = true;
                                    break;
                                }
                            }

                            if (!found)
                            {
                                return $"sampler field {field.Name}[{index}] holds an id no cached sampler has";
                            }

                            position = capture.Samplers.Count - 1;
                            samplerIndex[id] = position;
                        }

                        elements.Add($"{{\"sampler\":{position}}}");
                    }

                    break;
                case MslArgumentFieldKind.Pointer:
                    switch (field.Kind)
                    {
                        case DescriptorBindingKind.FlattenedResourceTable:
                        {
                            var table = stage.StageResources.Resources.FlattenedResourceTable;
                            var words = Math.Max((uint)table.Length, stage.Program.FlattenedTableMinimumWords);
                            var bytes = new byte[Math.Max(words * 4, 16)];
                            MemoryMarshal.AsBytes(table.AsSpan()).CopyTo(bytes);
                            capture.Blobs.Add(bytes);
                            elements.Add($"{{\"blob\":{capture.Blobs.Count - 1},\"compare\":false}}");
                            break;
                        }
                        case DescriptorBindingKind.ShaderData:
                        {
                            var count = (int)stage.Program.Bindings!.ShaderDataDwordCount;
                            var bytes = new byte[Math.Max(count * 4, 16)];
                            MemoryMarshal.AsBytes(stage.ShaderData.AsSpan(0, count)).CopyTo(bytes);
                            capture.Blobs.Add(bytes);
                            elements.Add($"{{\"blob\":{capture.Blobs.Count - 1},\"compare\":false}}");
                            break;
                        }
                        case DescriptorBindingKind.GlobalDataShare:
                            bufferElements.Add((fieldIndex, 0, _guestMemory.GdsBuffer, 0, MetalGuestMemory.GdsBytes));
                            elements.Add($"{{\"buffer\":{bufferElements.Count - 1}}}");
                            break;
                        case DescriptorBindingKind.DeviceAddressPageTable:
                        {
                            // The table the replay builds: the pages of the ranges the host resolved for this program
                            // (16 KiB pages, overlapping ranges merged), each a buffer element so it aliases bindings of
                            // the same memory. A program reaching past them reads differently and the replay says so.
                            var pages = new List<(ulong First, ulong End)>();
                            for (var index = 0; index < stage.DeviceRangeCount; index++)
                            {
                                var (rangeBase, rangeSize) = stage.DeviceRanges[index];
                                if (rangeSize != 0)
                                {
                                    pages.Add((rangeBase >> 14, (rangeBase + rangeSize + 0x3FFF) >> 14));
                                }
                            }

                            pages.Sort();
                            var merged = new List<(ulong First, ulong End)>();
                            foreach (var page in pages)
                            {
                                if (merged.Count != 0 && page.First <= merged[^1].End)
                                {
                                    merged[^1] = (merged[^1].First, Math.Max(merged[^1].End, page.End));
                                }
                                else
                                {
                                    merged.Add(page);
                                }
                            }

                            var table = new List<string>();
                            foreach (var (first, end) in merged)
                            {
                                var resolved = _guestMemory.Resolve(first << 14, (end - first) << 14);
                                if (!resolved.IsValid)
                                {
                                    return $"device range 0x{first << 14:X}+0x{(end - first) << 14:X} does not resolve";
                                }

                                bufferElements.Add((fieldIndex, table.Count, resolved.Buffer, resolved.Offset, (end - first) << 14));
                                table.Add($"{{\"firstPage\":{first},\"pageCount\":{end - first},\"buffer\":{bufferElements.Count - 1}}}");
                            }

                            elements.Add($"{{\"addressTable\":[{string.Join(",", table)}]}}");
                            break;
                        }
                        case DescriptorBindingKind.FaultBuffer:
                            capture.Blobs.Add(new byte[4096]);
                            elements.Add($"{{\"blob\":{capture.Blobs.Count - 1},\"compare\":false}}");
                            break;
                        default:
                            return $"pointer field {field.Name} of kind {field.Kind} is not captured";
                    }

                    break;
                case MslArgumentFieldKind.PairLocks:
                    // The shared sequence-lock table (even words when idle) and the GWS words after it, as they are.
                    bufferElements.Add((fieldIndex, 0, _guestMemory.PairLockTable, 0,
                        (ulong)Gen5MslArgumentLayout.PairLockTableWords * sizeof(uint)));
                    elements.Add($"{{\"buffer\":{bufferElements.Count - 1}}}");
                    break;
                case MslArgumentFieldKind.StepReport:
                    capture.Blobs.Add(new byte[4096]);
                    elements.Add($"{{\"blob\":{capture.Blobs.Count - 1},\"compare\":false}}");
                    break;
                case MslArgumentFieldKind.BufferByteCounts:
                case MslArgumentFieldKind.Word:
                    break;
                default:
                    return $"field {field.Name} of kind {field.FieldKind} is not captured";
            }

            json.Append(json.Length == 0 ? "" : ",\n  ").Append(CultureInfo.InvariantCulture,
                $"{{\"name\":\"{field.Name}\",\"fieldKind\":\"{field.FieldKind}\",\"kind\":\"{field.Kind}\",\"id\":{field.FirstId}," +
                $"\"offset\":{field.ByteOffset},\"size\":{field.ByteSize},\"count\":{field.Count},\"elements\":[{string.Join(",", elements)}]}}");
        }

        // Buffer elements of one Metal buffer that overlap or touch share one region, so the replay aliases them as the
        // game does (a buffer bound twice, a read range inside a written one).
        var order = bufferElements.Select((element, index) => (element, index))
            .OrderBy(item => item.element.Buffer).ThenBy(item => item.element.Offset).ToList();
        var regionOf = new int[bufferElements.Count];
        CapturedRegion? current = null;
        foreach (var (element, index) in order)
        {
            if (current is null || current.Buffer != element.Buffer || element.Offset > current.Offset + current.Length)
            {
                current = new CapturedRegion { Buffer = element.Buffer, Offset = element.Offset & ~255UL, Length = 0 };
                current.Length = element.Offset + element.Length - current.Offset;
                capture.Regions.Add(current);
            }
            else
            {
                current.Length = Math.Max(current.Length, element.Offset + element.Length - current.Offset);
            }

            regionOf[index] = capture.Regions.Count - 1;
        }

        var buffers = new StringBuilder();
        for (var index = 0; index < bufferElements.Count; index++)
        {
            var region = capture.Regions[regionOf[index]];
            buffers.Append(index == 0 ? "" : ",").Append(CultureInfo.InvariantCulture,
                $"{{\"region\":{regionOf[index]},\"offset\":{bufferElements[index].Offset - region.Offset},\"length\":{bufferElements[index].Length}}}");
        }

        capture.Fields.Add(json.ToString());
        capture.Fields.Add(buffers.ToString());
        return null;
    }

    private static readonly nint SelKernelCaptureParent = MetalNative.Selector("parentTexture");

    // A view's slices: array elements (times six for cubes), one for 2D and 3D.
    private static ulong KernelCaptureViewSlices(nint view) => KernelCaptureValue(view, "textureType") switch
    {
        5 => 6UL,
        6 => 6 * KernelCaptureValue(view, "arrayLength"),
        7 => 1UL,
        _ => KernelCaptureValue(view, "arrayLength"),
    };

    private static CapturedTexture? KernelCaptureDescribeTexture(nint handle, out string refusal)
    {
        refusal = string.Empty;
        var texture = new CapturedTexture
        {
            Handle = handle,
            Type = KernelCaptureValue(handle, "textureType"),
            Format = KernelCaptureValue(handle, "pixelFormat"),
            Width = KernelCaptureValue(handle, "width"),
            Height = KernelCaptureValue(handle, "height"),
            Depth = KernelCaptureValue(handle, "depth"),
            ArrayLength = KernelCaptureValue(handle, "arrayLength"),
            Levels = KernelCaptureValue(handle, "mipmapLevelCount"),
            Usage = KernelCaptureValue(handle, "usage"),
        };
        var root = handle;
        while (MetalNative.Send(root, SelKernelCaptureParent) is var parent && parent != 0)
        {
            root = parent;
        }

        texture.Root = root;
        // MTLTextureType: 2D multisample 4, 2D multisample array 8, texture buffer 9.
        if (texture.Type is 4 or 8 or 9)
        {
            refusal = $"texture type {texture.Type} is not captured";
            return null;
        }

        // Depth32Float_Stencil8 (260) is read and written one plane at a time: depth (blit option 1), then stencil (2).
        var planes = texture.Format == 260 ? new[] { (Plane: 1UL, Bytes: 4UL, Side: 1UL), (Plane: 2UL, Bytes: 1UL, Side: 1UL) } : null;
        var (blockBytes, blockSide) = KernelCaptureBlock(texture.Format);
        if (blockBytes == 0 && planes is null)
        {
            refusal = $"pixel format {texture.Format} is not captured";
            return null;
        }

        planes ??= [(0UL, blockBytes, blockSide)];

        // Cube (5) and cube array (6) keep six slices per element.
        var slices = texture.Type switch { 5 => 6UL, 6 => 6 * texture.ArrayLength, 7 => 1UL, _ => texture.ArrayLength };
        ulong offset = 0;
        foreach (var (plane, planeBytes, side) in planes)
        {
            for (ulong level = 0; level < texture.Levels; level++)
            {
                var w = Math.Max(texture.Width >> (int)level, 1);
                var h = Math.Max(texture.Height >> (int)level, 1);
                var d = texture.Type == 7 ? Math.Max(texture.Depth >> (int)level, 1) : 1;
                var rowBytes = (w + side - 1) / side * planeBytes;
                var imageBytes = rowBytes * ((h + side - 1) / side);
                for (ulong slice = 0; slice < slices; slice++)
                {
                    texture.Parts.Add((slice, level, offset, rowBytes, imageBytes, w, h, d, plane));
                    offset += imageBytes * d;
                }
            }
        }

        texture.Bytes = offset;
        return texture;
    }

    // Bytes per texel (or per 4x4 block, side 4) of the formats a capture reads back; zero for the rest. Values are
    // MTLPixelFormat's.
    private static (ulong Bytes, ulong Side) KernelCaptureBlock(ulong format) => format switch
    {
        1 or 10 or 11 or 12 or 13 or 14 => (1, 1),
        20 or 22 or 23 or 24 or 25 or 30 or 31 or 32 or 33 or 34 or 40 or 41 or 42 or 43 => (2, 1),
        53 or 54 or 55 or 60 or 62 or 63 or 64 or 65 or 70 or 71 or 72 or 73 or 74 or 80 or 81 or 90 or 91 or 92 or 93 or 94 => (4, 1),
        103 or 104 or 105 or 110 or 112 or 113 or 114 or 115 => (8, 1),
        123 or 124 or 125 => (16, 1),
        130 or 131 or 140 or 141 => (8, 4),
        132 or 133 or 134 or 135 or 142 or 143 or 150 or 151 or 152 or 153 => (16, 4),
        250 => (2, 1),
        252 => (4, 1),
        253 => (1, 1),
        _ => (0, 0),
    };

    private string KernelCaptureDescribeSampler((uint, uint, uint, uint, bool) key)
    {
        var words = new SamplerDescriptorWords(new uint[] { key.Item1, key.Item2, key.Item3, key.Item4 });
        var descriptor = NewSamplerDescriptor(in words, key.Item5);
        try
        {
            return
                $"{{\"words\":[{key.Item1},{key.Item2},{key.Item3},{key.Item4}],\"integerView\":{(key.Item5 ? "true" : "false")}," +
                $"\"minFilter\":{KernelCaptureValue(descriptor, "minFilter")},\"magFilter\":{KernelCaptureValue(descriptor, "magFilter")}," +
                $"\"mipFilter\":{KernelCaptureValue(descriptor, "mipFilter")},\"sAddressMode\":{KernelCaptureValue(descriptor, "sAddressMode")}," +
                $"\"tAddressMode\":{KernelCaptureValue(descriptor, "tAddressMode")},\"rAddressMode\":{KernelCaptureValue(descriptor, "rAddressMode")}," +
                $"\"maxAnisotropy\":{KernelCaptureValue(descriptor, "maxAnisotropy")},\"compareFunction\":{KernelCaptureValue(descriptor, "compareFunction")}," +
                $"\"borderColor\":{KernelCaptureValue(descriptor, "borderColor")}," +
                $"\"normalizedCoordinates\":{(MetalNative.SendBool(descriptor, MetalNative.Selector("normalizedCoordinates")) ? "true" : "false")}," +
                $"\"lodMinClamp\":{KernelCaptureSendFloat(descriptor, MetalNative.Selector("lodMinClamp")).ToString("R", CultureInfo.InvariantCulture)}," +
                $"\"lodMaxClamp\":{KernelCaptureSendFloat(descriptor, MetalNative.Selector("lodMaxClamp")).ToString("R", CultureInfo.InvariantCulture)}}}";
        }
        finally
        {
            MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
        }
    }

    private unsafe byte[] KernelCaptureReadBuffer(nint buffer, ulong offset, ulong length)
    {
        var bytes = new byte[length];
        var contents = MetalNative.Send(buffer, MetalNative.Selector("contents"));
        if (contents != 0)
        {
            new ReadOnlySpan<byte>((byte*)contents + offset, (int)length).CopyTo(bytes);
            return bytes;
        }

        // A private buffer: through a shared one.
        var staging = MetalNative.SendNewBuffer(_device, MetalNative.Selector("newBufferWithLength:options:"), (nuint)Math.Max(length, 16), 0);
        var commandBuffer = MetalNative.Send(_queue, MetalNative.Selector("commandBuffer"));
        var blit = MetalNative.Send(commandBuffer, MetalNative.Selector("blitCommandEncoder"));
        MetalNative.SendCopyBuffer(blit, MetalNative.Selector("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"),
            buffer, (nuint)offset, staging, 0, (nuint)length);
        MetalNative.SendVoid(blit, MetalNative.Selector("endEncoding"));
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("commit"));
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("waitUntilCompleted"));
        new ReadOnlySpan<byte>((byte*)MetalNative.Send(staging, MetalNative.Selector("contents")), (int)length).CopyTo(bytes);
        MetalNative.SendVoid(staging, MetalNative.Selector("release"));
        return bytes;
    }

    private unsafe byte[] KernelCaptureReadTexture(CapturedTexture texture)
    {
        var bytes = new byte[texture.Bytes];
        var staging = MetalNative.SendNewBuffer(
            _device, MetalNative.Selector("newBufferWithLength:options:"), (nuint)Math.Max(texture.Bytes, 16), 0);
        var commandBuffer = MetalNative.Send(_queue, MetalNative.Selector("commandBuffer"));
        var blit = MetalNative.Send(commandBuffer, MetalNative.Selector("blitCommandEncoder"));
        var select = MetalNative.Selector(
            "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:");
        foreach (var part in texture.Parts)
        {
            MetalNative.SendCopyTextureToBufferOptions(blit, select, texture.Handle, (nuint)part.Slice, (nuint)part.Level, default,
                new MtlSize { Width = (nuint)part.W, Height = (nuint)part.H, Depth = (nuint)part.D },
                staging, (nuint)part.Offset, (nuint)part.RowBytes, (nuint)part.ImageBytes, (nuint)part.Plane);
        }

        MetalNative.SendVoid(blit, MetalNative.Selector("endEncoding"));
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("commit"));
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("waitUntilCompleted"));
        new ReadOnlySpan<byte>((byte*)MetalNative.Send(staging, MetalNative.Selector("contents")), bytes.Length).CopyTo(bytes);
        MetalNative.SendVoid(staging, MetalNative.Selector("release"));
        return bytes;
    }

    /// <summary>After the dispatch is encoded: waits for it, reads the outputs and writes the capture.</summary>
    private void KernelCaptureEnd(KernelCaptureState? capture)
    {
        if (capture is null)
        {
            return;
        }

        FlushAndWaitForGpu();
        var hash = capture.Entry.VertexHash;
        var argumentsAfter = KernelCaptureReadBuffer(
            _stageArgumentBuffers[StageCompute], _stageArgumentOffsets[StageCompute], (ulong)capture.Arguments.Length);
        var total = capture.Arguments.LongLength + capture.Push.LongLength +
            capture.Regions.Sum(region => (long)region.Length) + capture.Textures.Sum(texture => (long)texture.Bytes);
        if (total > KernelCaptureConfig!.MaxBytes)
        {
            KernelCaptureRefuse(hash, $"{total >> 20} MiB of inputs is past SHARPEMU_DIAG_KERNEL_CAPTURE_MAX_MB");
            return;
        }

        Directory.CreateDirectory(capture.Directory);
        var written = new StringBuilder();
        var regions = new List<string>();
        for (var index = 0; index < capture.Regions.Count; index++)
        {
            var region = capture.Regions[index];
            var after = KernelCaptureReadBuffer(region.Buffer, region.Offset, region.Length);
            File.WriteAllBytes(Path.Combine(capture.Directory, $"r{index}.in"), region.In);
            var changed = !after.AsSpan().SequenceEqual(region.In);
            if (changed)
            {
                File.WriteAllBytes(Path.Combine(capture.Directory, $"r{index}.out"), after);
                written.Append(CultureInfo.InvariantCulture, $" r{index}");
            }

            regions.Add(string.Create(CultureInfo.InvariantCulture,
                $"{{\"file\":\"r{index}\",\"length\":{region.Length},\"buffer\":\"0x{region.Buffer:X}\",\"bufferOffset\":{region.Offset},\"changed\":{(changed ? "true" : "false")}}}"));
        }

        var textures = new List<string>();
        for (var index = 0; index < capture.Textures.Count; index++)
        {
            var texture = capture.Textures[index];
            var after = KernelCaptureReadTexture(texture);
            File.WriteAllBytes(Path.Combine(capture.Directory, $"t{index}.in"), texture.In);
            var changed = !after.AsSpan().SequenceEqual(texture.In);
            if (changed)
            {
                File.WriteAllBytes(Path.Combine(capture.Directory, $"t{index}.out"), after);
                written.Append(CultureInfo.InvariantCulture, $" t{index}");
            }

            var aliases = capture.Textures.Where(other => other != texture && other.Root == texture.Root).Count();
            textures.Add(
                $"{{\"file\":\"t{index}\",\"type\":{texture.Type},\"format\":{texture.Format},\"width\":{texture.Width},\"height\":{texture.Height}," +
                $"\"depth\":{texture.Depth},\"arrayLength\":{texture.ArrayLength},\"levels\":{texture.Levels},\"usage\":{texture.Usage}," +
                $"\"root\":\"0x{texture.Root:X}\",\"aliases\":{aliases},\"changed\":{(changed ? "true" : "false")},\"parts\":[" +
                string.Join(",", texture.Parts.Select(part =>
                    $"[{part.Slice},{part.Level},{part.Offset},{part.RowBytes},{part.ImageBytes},{part.W},{part.H},{part.D},{part.Plane}]")) + "]}");
        }

        for (var index = 0; index < capture.Blobs.Count; index++)
        {
            File.WriteAllBytes(Path.Combine(capture.Directory, $"b{index}.bin"), capture.Blobs[index]);
        }

        File.WriteAllBytes(Path.Combine(capture.Directory, "arguments.bin"), capture.Arguments);
        File.WriteAllBytes(Path.Combine(capture.Directory, "push.bin"), capture.Push);
        File.WriteAllText(Path.Combine(capture.Directory, "kernel.metal"), capture.Source);
        var threads = capture.Entry.ThreadsPerThreadgroup;
        var argumentsStable = argumentsAfter.AsSpan().SequenceEqual(capture.Arguments);
        var manifest =
            $"{{\"hash\":\"{hash:X16}\",\"groups\":[{capture.GroupsX},{capture.GroupsY},{capture.GroupsZ}],\"indirect\":{(capture.Indirect ? "true" : "false")}," +
            $"\"threads\":[{threads.Width},{threads.Height},{threads.Depth}],\"bufferWordConstants\":\"{capture.Constants}\"," +
            $"\"argumentsStable\":{(argumentsStable ? "true" : "false")},\"hasPush\":{(capture.Push.Length != 0 ? "true" : "false")},\n" +
            $" \"fields\":[\n  {capture.Fields[0]}],\n \"buffers\":[{capture.Fields[1]}],\n \"regions\":[{string.Join(",", regions)}],\n" +
            $" \"textures\":[\n  {string.Join(",\n  ", textures)}],\n \"samplers\":[{string.Join(",", capture.Samplers)}],\n" +
            $" \"blobs\":{capture.Blobs.Count}}}\n";
        using (JsonDocument.Parse(manifest))
        {
            // A manifest the replay cannot parse is a bug here, not there.
        }

        File.WriteAllText(Path.Combine(capture.Directory, "manifest.json"), manifest);
        Console.Error.WriteLine(
            $"[KERNEL-CAPTURE] hash=0x{hash:X16} dir={capture.Directory} groups={capture.GroupsX}x{capture.GroupsY}x{capture.GroupsZ} " +
            $"regions={capture.Regions.Count} textures={capture.Textures.Count} samplers={capture.Samplers.Count} bytes={total} " +
            $"written=[{written.ToString().Trim()}]{(argumentsStable ? "" : " ARGUMENTS-CHANGED (capture not exact)")}");
    }
}
