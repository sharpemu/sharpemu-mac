// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using ImageResourceClass = SharpEmu.Libs.Gpu.Rendering.ImageResourceClass;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

/// <summary>
/// Overlap-marked dispatches that read places the recorder does not know: textures of the bindless heap and buffers behind
/// pointers nothing bounds (DispatchChain.KeepsOverlap, SHARPEMU_DISPATCH_OVERLAP_HEAP).
/// </summary>
[Collection(SchedulingStateCollection.Name)]
public sealed class DispatchChainHeapTests : IDisposable
{
    private const ulong BufferA = RecordingRenderHost.MemoryBase + 0x70_0000;
    private const ulong BufferB = RecordingRenderHost.MemoryBase + 0x71_0000;
    private const ulong CountTable = RecordingRenderHost.MemoryBase + 0x72_0000;
    // 256x256 texels of 4 bytes in 64 KiB blocks.
    private const ulong ImageA = 0x1_7000_0000;
    private const ulong ImageB = 0x1_7100_0000;
    private const ulong ImageBytes = 256 * 256 * 4;
    private const int Flat = 1;
    private const int Volume = 2;

    private readonly HeapTextureSpans _heap = new();
    private readonly RecordingRenderHost _host;
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();
    private readonly (LiveSwitch Switch, int Value)[] _saved =
        [.. new[]
        {
            LiveSwitches.OverlapBuffersApart, LiveSwitches.OverlapSameProgram, LiveSwitches.OverlapHeap,
            LiveSwitches.OverlapSameOutputs, LiveSwitches.OverlapSharedArena, LiveSwitches.OverlapIndirectStep, LiveSwitches.OverlapStepInPlace, LiveSwitches.OverlapStepWindows,
        }.Select(static live => (live, live.Value))];
    private ulong _submit;

    public DispatchChainHeapTests()
    {
        _host = new RecordingRenderHost { DeferBarriers = true, Heap = _heap };
        _executor = new RenderExecutor(_host, _pipelines);
        LiveSwitches.OverlapBuffersApart.SetNow(0);
        LiveSwitches.OverlapSameProgram.SetNow(0);
        LiveSwitches.OverlapHeap.SetNow(1);
        LiveSwitches.OverlapSameOutputs.SetNow(0);
        LiveSwitches.OverlapSharedArena.SetNow(0);
        LiveSwitches.OverlapIndirectStep.SetNow(0);
    }

    public void Dispose()
    {
        foreach (var (live, value) in _saved)
        {
            live.SetNow(value);
        }

        _fatal.Dispose();
    }

    private static BufferResourceInfo Written => new(false, true, false, false, false, 4);

    private static BufferResourceInfo Read => new(true, false, false, false, false, 4);

    private sealed record Use(BufferResourceInfo? Access = null, uint[]? Buffer = null, ulong Store = 0, ulong Sample = 0, uint[]? Heap = null)
    {
        public bool ReadsHeap { get; init; }

        // Loads through V#s of its own, with no range in the snapshot.
        public bool OwnDescriptors { get; init; }

        public DeviceAddressRange[] Ranges { get; init; } = [];

        public ulong Hash { get; init; }

        public ulong Arguments { get; init; }
    }

    private void Dispatch(Use use, bool marked = true)
    {
        List<ImageResource> shapes = [];
        List<ImageResourceInfo> images = [];
        List<uint[]> words = [];
        foreach (var (address, store) in new[] { (use.Store, true), (use.Sample, false) })
        {
            if (address != 0)
            {
                shapes.Add(new ImageResource
                {
                    Read = !store,
                    ResourceClass = store ? SharpEmu.ShaderCompiler.Resources.ImageResourceClass.Storage : SharpEmu.ShaderCompiler.Resources.ImageResourceClass.Sampled,
                    NumericClass = ImageNumericClass.Float,
                    Dimension = ImageDimension.Dim2D,
                    Written = store,
                });
                images.Add(new ImageResourceInfo(store ? ImageResourceClass.Storage : ImageResourceClass.Sampled, store));
                words.Add(RegisterWords.Texture(address, GuestPixelFormat.Bits11_11_10Float, 256, 256, tile: GuestTileMode.RenderTarget));
            }
        }

        var program = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute,
            Hash = use.Hash,
            Buffers = use.Access is { } access ? [access] : [],
            Images = [.. images],
            Resources = new SpecializedResourceInfo { Info = new ShaderResourceInfo { Images = shapes } },
            Bindings = new BindingLayout { UsesBindlessHeap = use.ReadsHeap, HeapViewCount = use.ReadsHeap ? 1u : 0u },
            HeapImageArrays = use.Heap,
            UsesDeviceAddresses = use.OwnDescriptors || use.Ranges.Length != 0,
        };
        _pipelines.Compute = ComputeProgram(new ShaderStageResources(program, new ResourceSnapshot
        {
            Buffers = use.Buffer is { } buffer ? [buffer] : [],
            Images = [.. words],
            DeviceAddressRanges = use.Ranges,
        }));
        _executor.Dispatch(++_submit, Banks(), 1, 1, 1, 0x41 | (marked ? RenderExecutor.DispatchMayOverlapBit : 0),
            indirectArgumentsAddress: use.Arguments);
    }

    private static Use HeapReader(ulong store = 0, uint arrays = 1u << Flat) => new(Store: store, Heap: [arrays]) { ReadsHeap = true };

    private void AssertOverlaps(params bool[] expected) => Assert.Equal(expected, _host.DispatchOverlaps);

    // The rule this is about: a heap reader runs beside a writer of an image no heap texture lies over, and is ordered after the
    // writer of one it can sample, on both sides. =0 is the order before.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AHeapReaderIsOrderedOnlyAgainstWritesUnderAHeapTexture(bool enabled)
    {
        LiveSwitches.OverlapHeap.SetNow(enabled ? 1 : 0);
        var texture = 0;
        _heap.Set(ref texture, Flat, new GuestSpan(ImageA, ImageBytes), inPlace: false);
        Dispatch(new Use(Store: ImageB));
        Dispatch(HeapReader());
        Dispatch(new Use(Store: ImageB));
        Dispatch(new Use(Store: ImageA));
        Dispatch(HeapReader());
        Dispatch(HeapReader());

        AssertOverlaps(enabled ? [true, true, true, false, false, true] : [true, false, false, true, false, false]);
    }

    [Theory]
    [InlineData(ImageA + ImageBytes, true)]
    [InlineData(ImageA + ImageBytes - 1, false)]
    [InlineData(ImageA - ImageBytes, true)]
    [InlineData(ImageA - ImageBytes + 1, false)]
    public void OnlySharedBytesMeet(ulong textureAt, bool overlaps)
    {
        var texture = 0;
        _heap.Set(ref texture, Flat, new GuestSpan(textureAt, ImageBytes), inPlace: false);
        Dispatch(new Use(Store: ImageA));
        Dispatch(HeapReader());

        AssertOverlaps(true, overlaps);
    }

    // A texture of an array the program does not read cannot reach it; a program whose arrays are not known reads any.
    [Theory]
    [InlineData(1u << Flat, false)]
    [InlineData(1u << Volume, true)]
    [InlineData(uint.MaxValue, false)]
    [InlineData(null, false)]
    public void OnlyTheArraysTheProgramReadsCount(uint? arrays, bool overlaps)
    {
        var texture = 0;
        _heap.Set(ref texture, Flat, new GuestSpan(ImageA, ImageBytes), inPlace: false);
        Dispatch(new Use(Store: ImageA));
        Dispatch(new Use(Heap: arrays is { } mask ? [0, mask] : null) { ReadsHeap = true });

        AssertOverlaps(true, overlaps);
    }

    // The heap is asked at the reader: a texture that came in while its bindings were prepared counts.
    [Fact]
    public void ATextureThatJoinsTheHeapBetweenTwoDispatchesIsSeen()
    {
        Dispatch(new Use(Store: ImageA));
        Dispatch(HeapReader());
        var texture = 0;
        _heap.Set(ref texture, Flat, new GuestSpan(ImageA, ImageBytes), inPlace: false);
        Dispatch(HeapReader());

        AssertOverlaps(true, true, false);
    }

    // The reader in front ran with the texture the heap has let go of since, or shows under another address now: a write of
    // its bytes waits for it. A reader the change came before does not hold the write up.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ATextureThatLeftTheHeapStillCountsForTheReadersBefore(bool moved)
    {
        var texture = 0;
        _heap.Set(ref texture, Flat, new GuestSpan(ImageA, ImageBytes), inPlace: false);
        Dispatch(HeapReader());
        if (moved)
        {
            _heap.Set(ref texture, Flat, new GuestSpan(ImageB, ImageBytes), inPlace: false);
        }
        else
        {
            _heap.Remove(ref texture);
        }

        Dispatch(new Use(Store: ImageA));
        Dispatch(HeapReader());
        Dispatch(new Use(Store: ImageA));

        AssertOverlaps(true, false, true, true);
    }

    // More textures replaced within one group than are remembered: nothing is known of what its readers read.
    [Fact]
    public void ASceneChangeOrdersTheWritesBehindAHeapReader()
    {
        Dispatch(HeapReader());
        for (var index = 0; index <= HeapTextureSpans.KeptRemovals; index++)
        {
            var texture = 0;
            _heap.Set(ref texture, Flat, new GuestSpan(ImageB, ImageBytes), inPlace: false);
            _heap.Remove(ref texture);
        }

        Dispatch(new Use(Store: ImageA));

        AssertOverlaps(true, false);
    }

    // A buffer written over a heap texture: one with storage of its own takes the bytes in a copy that orders itself; one that
    // reads the guest bytes has to wait, and the write for it.
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void ABufferWrittenUnderATextureThatReadsTheGuestBytesIsOrdered(bool inPlace, bool writerFirst)
    {
        var texture = 0;
        _heap.Set(ref texture, Flat, new GuestSpan(BufferA, 0x1000), inPlace);
        var writer = new Use(Written, BufferDescriptor(BufferA + 0x800, 4, 16));
        Dispatch(new Use(Written, BufferDescriptor(BufferB, 4, 16)));
        Dispatch(writerFirst ? writer : HeapReader());
        Dispatch(writerFirst ? HeapReader() : writer);

        AssertOverlaps(true, true, !inPlace);
    }

    [Fact]
    public void AnInPlaceTextureThatLeftTheHeapStillCountsForTheReadersBefore()
    {
        var texture = 0;
        _heap.Set(ref texture, Flat, new GuestSpan(BufferA, 0x1000), inPlace: true);
        Dispatch(HeapReader());
        _heap.Remove(ref texture);
        Dispatch(new Use(Written, BufferDescriptor(BufferA, 4, 16)));
        Dispatch(HeapReader());

        AssertOverlaps(true, false, true);
    }

    // The buffers a group wrote before are not asked about again for each reader, until a texture in place comes or goes.
    [Fact]
    public void ATextureThatComesToLieInPlaceOverAnEarlierWriteIsSeen()
    {
        var elsewhere = 0;
        var texture = 0;
        _heap.Set(ref elsewhere, Flat, new GuestSpan(BufferB, 0x1000), inPlace: true);
        Dispatch(new Use(Written, BufferDescriptor(BufferA, 4, 16)));
        Dispatch(HeapReader());
        Dispatch(HeapReader());
        _heap.Set(ref texture, Flat, new GuestSpan(BufferA, 0x1000), inPlace: true);
        Dispatch(HeapReader());

        AssertOverlaps(true, true, true, false);
    }

    // Nor are those found apart from one reader's arrays taken as apart from another's; and a reader is not held up for an array
    // only one before it reads.
    [Fact]
    public void EarlierWritesAreComparedWithTheArraysOfEachReader()
    {
        var elsewhere = 0;
        var texture = 0;
        _heap.Set(ref elsewhere, Flat, new GuestSpan(BufferB, 0x1000), inPlace: true);
        _heap.Set(ref texture, Volume, new GuestSpan(BufferA, 0x1000), inPlace: true);
        Dispatch(new Use(Written, BufferDescriptor(BufferA, 4, 16)));
        Dispatch(HeapReader());
        Dispatch(HeapReader(arrays: 1u << Volume));

        AssertOverlaps(true, true, false);
    }

    // The second dispatch writes under a texture of an array it reads itself, which is no matter between dispatches.
    [Theory]
    [InlineData(1u << Flat, true)]
    [InlineData(1u << Volume, false)]
    public void AWriteUnderAnArrayOnlyAnEarlierReaderReadsDoesNotOrderTheNextReader(uint arrays, bool overlaps)
    {
        var texture = 0;
        _heap.Set(ref texture, Volume, new GuestSpan(BufferA, 0x1000), inPlace: true);
        Dispatch(new Use(Written, BufferDescriptor(BufferB, 4, 16)));
        Dispatch(new Use(Written, BufferDescriptor(BufferA, 4, 16), Heap: [(1u << Flat) | (1u << Volume)]) { ReadsHeap = true });
        Dispatch(HeapReader(arrays: arrays));

        AssertOverlaps(true, true, overlaps);
    }

    // What the heap does not explain is compared as for any other program: its bound buffers and images.
    [Fact]
    public void AHeapReadersOwnAccessesAreCompared()
    {
        Dispatch(new Use(Written, BufferDescriptor(BufferA, 4, 16)));
        Dispatch(new Use(Read, BufferDescriptor(BufferA + 0x10, 4, 4)) { ReadsHeap = true });
        Dispatch(new Use(Store: ImageA));
        Dispatch(new Use(Sample: ImageA) { ReadsHeap = true });
        Dispatch(new Use(Written, BufferDescriptor(BufferB, 4, 16)) { ReadsHeap = true });
        Dispatch(new Use(Read, BufferDescriptor(BufferB, 4, 16)));

        AssertOverlaps(true, false, true, false, true, false);
    }

    // Stays as it was: what no list of accesses covers.
    [Theory]
    [InlineData("callees")]
    [InlineData("shared-data")]
    [InlineData("unplanned-store")]
    [InlineData("unplanned-written-range")]
    // A range that is only read, of a program that also stores where no range says.
    [InlineData("unplanned-read-and-store")]
    [InlineData("no-view")]
    public void AHeapReaderWithOtherUnknownAccessesIsOrdered(string kind)
    {
        var layout = kind == "shared-data"
            ? new BindingLayout
            {
                UsesBindlessHeap = true, HeapViewCount = 1,
                Descriptors = [new DescriptorBinding(DescriptorBindingKind.GlobalDataShare, [])],
            }
            : new BindingLayout { UsesBindlessHeap = true, HeapViewCount = kind == "no-view" ? 0u : 1u };
        var program = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute,
            Bindings = layout,
            UsesDeviceAddresses = kind.StartsWith("unplanned", StringComparison.Ordinal),
            WritesDeviceAddresses = kind is "unplanned-store" or "unplanned-read-and-store",
        };
        var stage = new ShaderStageResources(program, new ResourceSnapshot
        {
            DeviceAddressRanges = kind is "unplanned-written-range" or "unplanned-read-and-store"
                ? [new DeviceAddressRange(0, 0, 0, Planned: false, Written: kind == "unplanned-written-range")] : [],
        })
        {
            CallRecordRanges = kind == "callees" ? [new DeviceAddressRange(0, BufferB, 16, Planned: true, Written: false)] : [],
        };
        Dispatch(new Use(Store: ImageA));
        _pipelines.Compute = ComputeProgram(stage);
        _executor.Dispatch(++_submit, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit);
        Dispatch(new Use(Store: ImageB));

        AssertOverlaps(true, false, false);
    }

    // A host that does not say what its heap holds.
    [Fact]
    public void WithoutAHeapToAskAHeapReaderIsOrdered()
    {
        var host = new RecordingRenderHost { DeferBarriers = true };
        var executor = new RenderExecutor(host, _pipelines);
        var program = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute, Bindings = new BindingLayout { UsesBindlessHeap = true, HeapViewCount = 1 },
        };
        _pipelines.Compute = ComputeProgram(new ShaderStageResources(program, new ResourceSnapshot()));
        executor.Dispatch(1, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit);
        executor.Dispatch(2, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit);

        Assert.Equal([false, false], host.DispatchOverlaps);
    }

    // A read through a pointer nothing bounds, by a heap reader or not: any buffer write may be what it reads, on either side,
    // an image write is not (a written image has storage of its own).
    [Theory]
    [InlineData("own-descriptors", true)]
    [InlineData("own-descriptors", false)]
    [InlineData("unplanned-range", true)]
    [InlineData("unplanned-range", false)]
    public void AReadOfAnUnknownBufferIsOrderedAgainstBufferWritesOnly(string kind, bool enabled)
    {
        LiveSwitches.OverlapHeap.SetNow(enabled ? 1 : 0);
        var reader = kind == "own-descriptors"
            ? new Use { ReadsHeap = true, OwnDescriptors = true }
            : new Use { Ranges = [new DeviceAddressRange(0, 0, 0, Planned: false, Written: false)] };
        Dispatch(new Use(Store: ImageA));
        Dispatch(reader);
        Dispatch(new Use(Store: ImageB));
        Dispatch(new Use(Read, BufferDescriptor(BufferA, 4, 16)));
        Dispatch(new Use(Written, BufferDescriptor(BufferB, 4, 16)));
        Dispatch(reader);
        Dispatch(reader);

        AssertOverlaps(enabled ? [true, true, true, true, false, false, true] : [true, false, false, true, true, false, false]);
    }

    // SHARPEMU_DISPATCH_OVERLAP_SAME_OUTPUTS: the materials of one lighting step write one and the same image and buffers.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void DispatchesWithTheSameOutputsAreAlternativesOfOneStep(bool enabled)
    {
        LiveSwitches.OverlapSameOutputs.SetNow(enabled ? 1 : 0);
        // The output is itself in the heap: a later pass samples it.
        var texture = 0;
        _heap.Set(ref texture, Flat, new GuestSpan(ImageA, ImageBytes), inPlace: false);
        Use material(ulong hash, ulong image, ulong buffer) =>
            new(Written, BufferDescriptor(buffer, 4, 16), Store: image) { ReadsHeap = true, OwnDescriptors = true, Hash = hash };
        Dispatch(material(1, ImageA, BufferA));
        Dispatch(material(2, ImageA, BufferA));
        Dispatch(material(3, ImageA, BufferA));
        // Another buffer, or another image, is another step.
        Dispatch(material(4, ImageA, BufferB));
        Dispatch(material(5, ImageB, BufferB));
        Dispatch(material(6, ImageB, BufferB));

        AssertOverlaps(true, enabled, enabled, false, false, enabled);
    }

    // One that reads an output it writes may be the next step over it, and one without an image may work in an arena.
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void OutputsThatAreReadOrHaveNoImageAreNoAlternatives(bool readsIt, bool noImage)
    {
        LiveSwitches.OverlapSameOutputs.SetNow(1);
        var texture = 0;
        _heap.Set(ref texture, Flat, new GuestSpan(ImageA, ImageBytes), inPlace: false);
        var use = new Use(readsIt ? new BufferResourceInfo(true, true, false, false, false, 4) : Written, BufferDescriptor(BufferA, 4, 16),
            Store: noImage ? 0 : ImageA) { ReadsHeap = true, OwnDescriptors = true };
        Dispatch(use);
        Dispatch(use);

        AssertOverlaps(true, false);
    }

    // SHARPEMU_DISPATCH_OVERLAP_INDIRECT_STEP: one program per material, each with its counts in one table, all filling the
    // same array; their pointers may point anywhere.
    private static Use Material(ulong hash, ulong counts, ulong output = BufferA, uint stride = 4, BufferResourceInfo? access = null, ulong image = 0) =>
        new(access ?? Written, BufferDescriptor(output, stride, 16), Store: image) { ReadsHeap = true, OwnDescriptors = true, Hash = hash, Arguments = counts };

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheProgramsOfOneIndirectStepRunBesideEachOther(bool enabled)
    {
        LiveSwitches.OverlapIndirectStep.SetNow(enabled ? 1 : 0);
        Dispatch(Material(1, CountTable));
        Dispatch(Material(2, CountTable + 0x60));
        Dispatch(Material(3, CountTable + 0x100));
        // Without a buffer, an image is enough.
        Dispatch(new Use(Store: ImageA) { ReadsHeap = true, OwnDescriptors = true, Hash = 4, Arguments = CountTable + 0x120 });
        // The next guest barrier ends the row.
        Dispatch(Material(5, CountTable), marked: false);
        Dispatch(Material(6, CountTable + 0x60));

        AssertOverlaps(true, enabled, enabled, false, false, enabled);
    }

    [Fact]
    public void AnImageAmongTheOutputsOfAStepIsOneOfThem()
    {
        LiveSwitches.OverlapIndirectStep.SetNow(1);
        var texture = 0;
        _heap.Set(ref texture, Flat, new GuestSpan(ImageA, ImageBytes), inPlace: false);
        Dispatch(Material(1, CountTable, image: ImageA));
        Dispatch(Material(2, CountTable + 0x20, image: ImageA));
        Dispatch(Material(3, CountTable + 0x40, image: ImageB));

        AssertOverlaps(true, true, false);
    }

    // The report counts the pairs of the rule, and those of them that rest on no program of the step sampling its own output.
    [Theory]
    [InlineData(Flat, 1)]
    [InlineData(Volume, 0)]
    public void TheReportCountsAStepsPairsAndThoseWithAnOutputInTheHeap(int array, int inHeap)
    {
        LiveSwitches.OverlapIndirectStep.SetNow(1);
        var texture = 0;
        _heap.Set(ref texture, array, new GuestSpan(ImageA, ImageBytes), inPlace: false);
        DispatchChainTally.TakeOverlapReport();
        Dispatch(Material(1, CountTable));
        Dispatch(Material(2, CountTable + 0x60));
        Dispatch(new Use(Store: ImageA, Heap: [1u << Flat]) { ReadsHeap = true, OwnDescriptors = true, Hash = 3, Arguments = CountTable }, marked: false);
        Dispatch(new Use(Store: ImageA, Heap: [1u << Flat]) { ReadsHeap = true, OwnDescriptors = true, Hash = 4, Arguments = CountTable + 0x60 });

        AssertOverlaps(true, true, false, true);
        Assert.Contains($"indirect_step:{1 + inHeap},indirect_step_heap:{inHeap}]", DispatchChainTally.TakeOverlapReport());
    }

    // What makes the second dispatch another step, or no step at all: each alone keeps the order.
    public enum NoStep
    {
        AnotherTable,
        CountsKnown,
        AnotherOutput,
        ReadsTheOutput,
        RawBuffer,
        CountsWrittenByTheRow,
    }

    [Theory]
    [InlineData(NoStep.AnotherTable)]
    [InlineData(NoStep.CountsKnown)]
    [InlineData(NoStep.AnotherOutput)]
    [InlineData(NoStep.ReadsTheOutput)]
    [InlineData(NoStep.RawBuffer)]
    [InlineData(NoStep.CountsWrittenByTheRow)]
    public void ADispatchThatIsNoAlternativeIsStillOrdered(NoStep reason)
    {
        LiveSwitches.OverlapIndirectStep.SetNow(1);
        var readWrite = new BufferResourceInfo(true, true, false, false, false, 4);
        var (first, second) = reason switch
        {
            NoStep.AnotherTable => (Material(1, CountTable), Material(2, CountTable + DispatchChain.StepTableBytes + 0x20)),
            NoStep.CountsKnown => (Material(1, 0), Material(2, 0)),
            NoStep.AnotherOutput => (Material(1, CountTable), Material(2, CountTable + 0x20, output: BufferB)),
            NoStep.ReadsTheOutput => (Material(1, CountTable, access: readWrite), Material(2, CountTable + 0x20, access: readWrite)),
            NoStep.RawBuffer => (Material(1, CountTable, stride: 0), Material(2, CountTable + 0x20, stride: 0)),
            _ => (Material(1, BufferA + 0x20), Material(2, BufferA)),
        };
        Dispatch(first);
        Dispatch(second);

        AssertOverlaps(true, false);
    }

    // A program of the row that also reads its output through a second descriptor, or as a texture, is compared as ever.
    [Fact]
    public void AStepDoesNotHideAKnownReadOfItsImage()
    {
        LiveSwitches.OverlapIndirectStep.SetNow(1);
        Dispatch(new Use(Store: ImageA) { Arguments = CountTable, Hash = 1 });
        Dispatch(new Use(Store: ImageA, Sample: ImageA) { Arguments = CountTable + 0x20, Hash = 2 });

        AssertOverlaps(true, false);
    }

    private static Use WithPointer(Use use) => use with
    {
        OwnDescriptors = false,
        ReadsHeap = false,
        // The planner's 16 MiB for a pointer whose offset nothing bounds: what it may reach beyond them is everything.
        Ranges = [new DeviceAddressRange(0, 0x3_0000_0000, DeviceAddressRangePlanner.MaxRangeBytes, Planned: true, Written: false)],
    };

    // A pointer with a planned range and no bound reaches the row's outputs like one without a range does. Only between the
    // programs of the row: what comes before it, after it, or fills other arrays is ordered for the same reach.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheUnprovenReachOfAStepsPointersDoesNotOrderIt(bool enabled)
    {
        LiveSwitches.OverlapIndirectStep.SetNow(1);
        LiveSwitches.OverlapStepWindows.SetNow(enabled ? 1 : 0);
        Dispatch(new Use(Written, BufferDescriptor(BufferB, 4, 16)) { Hash = 9 });
        Dispatch(WithPointer(Material(1, CountTable)));
        Dispatch(WithPointer(Material(2, CountTable + 0x20)));
        Dispatch(WithPointer(Material(3, CountTable + 0x40)));
        // Other arrays.
        Dispatch(WithPointer(Material(4, CountTable + 0x60, output: BufferB)));
        // Reads the row's arrays behind it, through a pointer.
        Dispatch(WithPointer(new Use(Read, BufferDescriptor(BufferB + 0x1000, 4, 4)) { Hash = 5 }));
        // Fills what the reader before may read.
        Dispatch(new Use(Written, BufferDescriptor(BufferA, 4, 16)) { Hash = 6 });
        // The first of a row, behind another program's pointer.
        Dispatch(WithPointer(new Use(Read, BufferDescriptor(BufferB, 4, 4)) { Hash = 7 }), marked: false);
        Dispatch(new Use(Written, BufferDescriptor(BufferA, 4, 16)) { Hash = 8, Arguments = CountTable });

        AssertOverlaps(true, false, enabled, enabled, false, false, false, false, false);
    }

    // Where every program of the row reads back the image it writes, each updates its own work items: beside each other. A
    // guest barrier, another table, and a program after the row that only reads the image still order.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AStepWhoseProgramsAllUpdateItsImageRunsBesideEachOther(bool enabled)
    {
        LiveSwitches.OverlapIndirectStep.SetNow(1);
        LiveSwitches.OverlapStepInPlace.SetNow(enabled ? 1 : 0);
        Use Update(ulong hash, ulong arguments) => new(Store: ImageA, Sample: ImageA) { Arguments = arguments, Hash = hash };
        Dispatch(Update(1, CountTable));
        Dispatch(Update(2, CountTable + 0x20));
        Dispatch(Update(3, CountTable + 0x40));
        Dispatch(Update(4, CountTable + 0x60), marked: false);
        Dispatch(Update(5, CountTable + 0x60 + DispatchChain.StepTableBytes + 0x20));
        Dispatch(new Use(Store: ImageB, Sample: ImageA) { Arguments = CountTable + 0x60 + DispatchChain.StepTableBytes + 0x40, Hash = 6 });

        AssertOverlaps(true, enabled, enabled, false, false, false);
    }

    // A program that runs again over the image it updates is a pass that needs the one before, a mip chain or a filter: it is
    // ordered, whether it follows itself or another program of the row. The next program is beside it again.
    [Fact]
    public void ARepeatOfAProgramThatUpdatesTheStepsImageIsOrdered()
    {
        LiveSwitches.OverlapIndirectStep.SetNow(1);
        LiveSwitches.OverlapStepInPlace.SetNow(1);
        LiveSwitches.OverlapSameProgram.SetNow(1);
        Use Update(ulong hash, ulong arguments) => new(Store: ImageA, Sample: ImageA) { Arguments = arguments, Hash = hash };
        Dispatch(Update(1, CountTable));
        Dispatch(Update(1, CountTable + 0x20));
        Dispatch(Update(2, CountTable + 0x40));
        Dispatch(Update(1, CountTable + 0x60));
        Dispatch(Update(3, CountTable + 0x80));

        AssertOverlaps(true, false, true, false, true);
    }

    // One program of the row that only writes the image, or updates another one too, is no part of it.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnUpdatingStepTakesNoProgramThatOnlyWrites(bool onlyWritesFirst)
    {
        LiveSwitches.OverlapIndirectStep.SetNow(1);
        LiveSwitches.OverlapStepInPlace.SetNow(1);
        var writes = new Use(Store: ImageA) { Arguments = CountTable, Hash = 1 };
        var updates = new Use(Store: ImageA, Sample: ImageA) { Arguments = CountTable + 0x20, Hash = 2 };
        Dispatch(onlyWritesFirst ? writes : updates);
        Dispatch(onlyWritesFirst ? updates : writes);

        AssertOverlaps(true, false);
    }

    // A bound read of the shared output is a known access, compared as ever.
    [Fact]
    public void AKnownReadOfTheOutputsIsStillOrdered()
    {
        LiveSwitches.OverlapSameOutputs.SetNow(1);
        Dispatch(new Use(Store: ImageA));
        Dispatch(new Use(Store: ImageA, Sample: ImageA));

        AssertOverlaps(true, false);
    }

    // SHARPEMU_DISPATCH_OVERLAP_SHARED_ARENA: both read and write one large span, each at an offset of its own.
    [Theory]
    [InlineData(1u << 18, true, true)]
    [InlineData(1u << 18, false, false)]
    [InlineData(1u << 10, true, false)]
    public void WorkersOfOneArenaStayBesideEachOther(uint words, bool enabled, bool overlaps)
    {
        LiveSwitches.OverlapSharedArena.SetNow(enabled ? 1 : 0);
        var arena = BufferDescriptor(BufferA, 4, words);
        var worker = new BufferResourceInfo(true, true, false, false, false, 4);
        Dispatch(new Use(worker, arena));
        Dispatch(new Use(worker, arena));
        // Only fills it: the next worker writes it too.
        Dispatch(new Use(Written, arena));
        Dispatch(new Use(worker, arena));
        // Only reads it, or a part of it.
        Dispatch(new Use(Read, arena));
        Dispatch(new Use(worker, arena));
        Dispatch(new Use(Read, BufferDescriptor(BufferA + 0x20, 4, 4)));

        AssertOverlaps(true, overlaps, overlaps, overlaps, false, false, false);
    }

    // The indirect arguments of a heap reader are known now, and the emulator's to order.
    [Fact]
    public void AHeapReadersIndirectArgumentsAreCompared()
    {
        LiveSwitches.OverlapSameProgram.SetNow(1);
        Dispatch(new Use(Written, BufferDescriptor(BufferA, 4, 16)) { ReadsHeap = true, Hash = 7 });
        Dispatch(new Use(Written, BufferDescriptor(BufferA, 4, 16)) { ReadsHeap = true, Hash = 7, Arguments = BufferB });
        Dispatch(new Use(Written, BufferDescriptor(BufferA, 4, 16)) { ReadsHeap = true, Hash = 7, Arguments = BufferA });

        AssertOverlaps(true, true, false);
    }

    [Fact]
    public void TheReportCountsWhatWasFreedAndNamesTheOrderedPairs()
    {
        var saved = DispatchChainTally.TracesOverlaps;
        DispatchChainTally.TracesOverlaps = true;
        try
        {
            _ = DispatchChainTally.TakeOverlapReport();
            var texture = 0;
            _heap.Set(ref texture, Flat, new GuestSpan(ImageA, ImageBytes), inPlace: false);
            Dispatch(new Use(Store: ImageB) { Hash = 0x10 });
            Dispatch(HeapReader() with { Hash = 0x11 });
            Dispatch(new Use(Store: ImageA) { Hash = 0x12 });
            Dispatch(HeapReader() with { Hash = 0x13 });
            var pairs = DispatchChainTally.TakeTrace();
            var report = DispatchChainTally.TakeOverlapReport();

            Assert.Contains("heap_raw:1,heap_war:1,heap_apart:1,reads_apart:0,same_outputs:0,arena:0,hidden_reads:0,indirect_step:0,indirect_step_heap:0]", report);
            Assert.Contains("overlap_ordered=[hazard:2,unknown:0]", report);
            Assert.Contains($"[GPU][OVERLAP] 1 cause=HeapReadAfterWrite before=0x{0x12:X16} after=0x{0x13:X16} span=0x0+0x0 other=0x{ImageA:X}+0x{ImageBytes:X}", pairs);
        }
        finally
        {
            DispatchChainTally.TracesOverlaps = saved;
        }
    }
}

public sealed class HeapTextureSpansTests
{
    [Fact]
    public void AnAnswerFollowsEveryChangeOverItsBytes()
    {
        var heap = new HeapTextureSpans();
        var written = new GuestSpan(0x1_0000, 0x1_0000);
        Assert.False(heap.Meets(uint.MaxValue, written, heap.Removals));
        var first = 0;
        var second = 0;
        heap.Set(ref first, 3, new GuestSpan(0x1_FFFF, 1), inPlace: false);
        heap.Set(ref second, 5, new GuestSpan(0x2_0000, 0x1000), inPlace: false);
        Assert.True(heap.Meets(1u << 3, written, heap.Removals));
        Assert.False(heap.Meets(1u << 5, written, heap.Removals));
        heap.Set(ref second, 5, new GuestSpan(0x1_8000, 0x1000), inPlace: false);
        Assert.True(heap.Meets(1u << 5, written, heap.Removals));
        var before = heap.Removals;
        heap.Remove(ref first);
        heap.Remove(ref second);
        Assert.Equal(0, heap.Count);
        Assert.False(heap.Meets(uint.MaxValue, written, heap.Removals));
        Assert.True(heap.Meets(1u << 3, written, before));
        Assert.True(heap.Meets(1u << 5, written, before));
        Assert.False(heap.Meets(1u << 4, written, before));
    }

    // The same texture noted again is no change: a dispatch behind it is not held up.
    [Fact]
    public void NotingTheSameTextureAgainRemovesNothing()
    {
        var heap = new HeapTextureSpans();
        var texture = 0;
        heap.Set(ref texture, 1, new GuestSpan(0x1000, 0x1000), inPlace: false);
        heap.Set(ref texture, 1, new GuestSpan(0x1000, 0x1000), inPlace: false);
        Assert.Equal(0, heap.Removals);
        heap.Set(ref texture, 1, new GuestSpan(0x1000, 0x1000), inPlace: true);
        Assert.Equal(1, heap.Removals);
        Assert.True(heap.MeetsInPlace(1u << 1, new GuestSpan(0x1FFF, 1), heap.Removals));
    }

    [Fact]
    public void AnswersMatchAWalkOverAllTextures()
    {
        var random = new System.Random(7);
        var heap = new HeapTextureSpans();
        var handles = new int[700];
        var held = new (int Slot, GuestSpan Span, bool InPlace)?[700];
        for (var step = 0; step < 30_000; step++)
        {
            var index = random.Next(handles.Length);
            if (random.Next(3) == 0)
            {
                heap.Remove(ref handles[index]);
                held[index] = null;
            }
            else
            {
                var texture = (Slot: random.Next(8), Span: new GuestSpan((ulong)random.Next(1, 4000) * 0x100, (ulong)random.Next(1, 40) * 0x100), InPlace: random.Next(20) == 0);
                heap.Set(ref handles[index], texture.Slot, texture.Span, texture.InPlace);
                held[index] = texture;
            }

            var span = new GuestSpan((ulong)random.Next(1, 100) * 0x1000, (ulong)random.Next(1, 4) * 0x400);
            var arrays = (uint)random.Next(1, 256);
            bool over((int Slot, GuestSpan Span, bool InPlace)? texture) => texture is { } other && ((arrays >> other.Slot) & 1) != 0 &&
                other.Span.Address < span.End && span.Address < other.Span.End;
            Assert.Equal(held.Any(over), heap.Meets(arrays, span, heap.Removals));
            Assert.Equal(held.Any(texture => over(texture) && texture!.Value.InPlace), heap.MeetsInPlace(arrays, span, heap.Removals));
        }

        Assert.Equal(held.Count(static texture => texture is not null), heap.Count);
    }

    // The buffers a pass writes are asked about for every dispatch: the textures that read guest bytes are walked once for each,
    // and again once such a texture over those bytes came, went or changed, and not for one elsewhere or with storage of its own.
    [Fact]
    public void AnInPlaceAnswerHoldsUntilATextureOverItsBytesChanges()
    {
        var heap = new HeapTextureSpans();
        int over = 0, beside = 0, own = 0, other = 0;
        var written = new GuestSpan(0x8000, 0x1000);
        heap.Set(ref beside, 0, new GuestSpan(0x1000, 0x1000), inPlace: true);
        _ = heap.TakeScans();
        for (var asked = 0; asked < 5; asked++)
        {
            Assert.False(heap.MeetsInPlace(uint.MaxValue, written, heap.Removals));
        }

        Assert.Equal(1, heap.TakeScans());
        heap.Set(ref own, 2, new GuestSpan(0x8000, 0x1000), inPlace: false);
        heap.Set(ref other, 3, new GuestSpan(0x9000, 0x1000), inPlace: true);
        Assert.False(heap.MeetsInPlace(uint.MaxValue, written, heap.Removals));
        Assert.Equal(0, heap.TakeScans());

        heap.Set(ref over, 4, new GuestSpan(0x8800, 0x100), inPlace: true);
        Assert.True(heap.MeetsInPlace(1u << 4, written, heap.Removals));
        Assert.False(heap.MeetsInPlace(1u << 3, written, heap.Removals));
        heap.Set(ref over, 3, new GuestSpan(0x8800, 0x100), inPlace: true);
        Assert.False(heap.MeetsInPlace(1u << 4, written, heap.Removals));
        Assert.True(heap.MeetsInPlace(1u << 3, written, heap.Removals));

        // The last of them takes the place of one that goes, and is still found where it lies.
        heap.Remove(ref beside);
        Assert.True(heap.MeetsInPlace(1u << 3, written, heap.Removals));
        Assert.True(heap.MeetsInPlace(1u << 3, new GuestSpan(0x9000, 1), heap.Removals));
        heap.Remove(ref over);
        Assert.False(heap.MeetsInPlace(uint.MaxValue, written, heap.Removals));
        heap.Remove(ref other);
        Assert.False(heap.HoldsInPlace(heap.Removals));
    }
}

public sealed class OverlapSpansTests
{
    [Fact]
    public void TheSetAnswersAsAListDoesAndKeepsEachSpanOnce()
    {
        var random = new System.Random(3);
        var set = new OverlapSpans();
        for (var round = 0; round < 40; round++)
        {
            var list = new List<(GuestSpan Span, ulong Program, ulong Tag)>();
            for (var added = random.Next(300); added > 0; added--)
            {
                var entry = (new GuestSpan((ulong)random.Next(200) * 0x10, (ulong)random.Next(4) * 0x18), (ulong)random.Next(3), (ulong)random.Next(2));
                set.Add(entry.Item1, entry.Item2, entry.Item3);
                if (entry.Item1.Size != 0)
                {
                    list.Add(entry);
                }
            }

            Assert.Equal(list.Distinct().Count(), set.Count);
            for (var asked = 0; asked < 200; asked++)
            {
                var span = new GuestSpan((ulong)random.Next(3300), (ulong)random.Next(1, 40));
                var program = (ulong)random.Next(3);
                bool meets((GuestSpan Span, ulong Program, ulong Tag) entry) => entry.Span.Address < span.End && span.Address < entry.Span.End;
                Assert.Equal(list.Any(meets), set.Meets(span));
                Assert.Equal(list.Any(entry => meets(entry) && (program == 0 || entry.Program != program)), set.MeetsOtherProgram([span], program));
                var found = 0;
                for (var index = set.Find(span, 0); index >= 0; index = set.Find(span, index + 1))
                {
                    found++;
                }

                Assert.Equal(list.Distinct().Count(meets), found);
            }

            set.Clear();
            Assert.Equal(0, set.Count);
            Assert.False(set.Meets(new GuestSpan(0, ulong.MaxValue)));
        }
    }
}
