// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Silk.NET.Vulkan;
using Xunit;
using SharpEmu.Gpu.Vulkan.Presentation;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// A compiled shader with no payload unless a real module was produced; the host counts it either way.
internal sealed class FakeCompiledShader(ShaderCompileRequest request, byte[]? spirv = null) : IGuestCompiledShader
{
    public ShaderCompileRequest Request => request;

    public byte[] Spirv => spirv ?? [];

    public byte[] Payload => Spirv;

    public string PayloadFileExtension => "fake";

    public uint? InputLocationMask { get; init; }
}

// Counts modules and pipelines; every guest read comes straight from the fake memory.
internal class FakePipelineHost(ICpuMemory memory) : IShaderPipelineHost
{
    private ulong _nextHandle = 1;

    public int ImageNormalizations { get; private set; }

    // Null as on a host whose shaders load no data words themselves (DeviceDataLoads).
    public Func<ulong, bool>? DataWritePending { get; set; }

    public uint[] NormalizeImageDescriptor(IShaderFrontend frontend, ReadOnlySpan<uint> words,
        ShaderStage stage, ulong shaderHash, string source)
    {
        ImageNormalizations++;
        return frontend.NormalizeImageForResolution(words, stage, shaderHash, source, true);
    }

    public List<(ShaderStage Stage, ulong Hash, ulong ProgramId)> Modules { get; } = new();

    public List<IGuestCompiledShader> CompiledShaders { get; } = new();

    public List<GraphicsPipelineDescription> GraphicsPipelines { get; } = new();

    public List<ComputePipelineDescription> ComputePipelines { get; } = new();

    public GpuSampleCount NoAttachmentSampleCounts { get; set; } = GpuSampleCount.Count1Bit | GpuSampleCount.Count4Bit;

    public uint MaxPushDescriptors => 32;

    public StableImageDescriptorLimits ComputeImageDescriptorLimits { get; set; }

    public StableImageDescriptorLimits GraphicsImageDescriptorLimits { get; set; }

    public bool ComputeWave64Supported => true;

    public uint MaxComputeSharedMemoryBytes { get; set; } = ShaderCompileRequest.OfflineComputeSharedMemoryBytes;

    public bool GraphicsSubgroupOperationsEnabled => true;

    public bool SharedInt64AtomicsEnabled => false;

    public bool SupportsBindlessHeap { get; set; }

    public bool RuntimeCallRecordsSupported { get; set; }

    public bool CallMarksSupported { get; set; }

    public long CallMarkSnapshots { get; set; }

    public Dictionary<uint, long> MarkedBits { get; } = [];

    public long CallMarkedAt(uint bit) => MarkedBits.GetValueOrDefault(bit);

    public bool ImageInt64AtomicsEnabled { get; set; }
    public bool MeshShadersSupported { get; set; }

    public MeshShaderLimits MeshLimits { get; set; }
    public uint MeshSubgroupSize { get; set; } = 32;

    public bool TableBlocks { get; set; }

    public bool ShaderSignedZeroInfNanPreserveFloat32Supported { get; set; }

    public bool ShaderStencilExportSupported { get; set; }

    public ShaderPrewarmList? ShaderPrewarm { get; set; }

    public GraphicsPrewarmList? GraphicsPrewarm { get; set; }

    public List<(ulong Module, ulong Identity)> RecordedVertexPrograms { get; } = new();

    public void VertexProgramRecorded(ulong module, ulong prewarmIdentity) => RecordedVertexPrograms.Add((module, prewarmIdentity));

    // Off as on Metal (IShaderPipelineHost.RuntimeImageSwizzlesSupported); a test of the Vulkan plan turns it on.
    public bool RuntimeImageSwizzlesSupported { get; set; }

    public bool NonUniformSampledImageIndexingEnabled { get; set; }

    public bool PixelSubgroupArithmetic { get; set; }

    public RenderHostLimits Limits => new(16384, 16384, 16384, 16384);

    public bool TryResolveColorOutput(uint dataFormat, uint numberType, uint componentSwap, out Gen5PixelOutputKind outputKind, out Gen5ColorComponentMapping componentMapping)
    {
        outputKind = Gen5PixelOutputKind.Float;
        componentMapping = ColorComponentMapping;
        return true;
    }

    public Gen5ColorComponentMapping ColorComponentMapping { get; set; }

    public bool SupportsDualSourceBlend { get; set; }

    public bool TryReadGuestWord(ulong address, out uint word)
    {
        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        if (!memory.TryRead(address, bytes))
        {
            word = 0;
            return false;
        }

        word = BinaryPrimitives.ReadUInt32LittleEndian(bytes);
        if (WordRead is { } transform)
        {
            word = transform(address, word);
        }

        return true;
    }

    // The word a read answers in place of the one in memory, as a guest store landing between two reads would.
    public Func<ulong, uint, uint>? WordRead { get; set; }

    // Addresses whose clean reads are refused, as for bytes a GPU image or buffer may still own.
    public Func<ulong, bool>? RefuseCleanRead { get; set; }

    public bool TryReadCleanGuestWord(ulong address, out uint word)
    {
        if (RefuseCleanRead?.Invoke(address) == true)
        {
            word = 0;
            return false;
        }

        return TryReadGuestWord(address, out word);
    }

    // Off by default: with resident reads the resource cache starts serving hits.
    public bool ResidentReads { get; set; }

    // A range the test names here stands for bytes the GPU still owns.
    public (ulong Address, ulong Size) GpuOwned { get; set; }

    public bool TryReadResidentGuestBytes(ulong address, Span<byte> destination, bool clean)
    {
        if (!(ResidentReadsEnabled || ResidentReads && !CpuWriteNeedsGpuData(address, (ulong)destination.Length)) ||
            !memory.TryRead(address, destination))
        {
            return false;
        }

        ResidentRead?.Invoke(address);
        return true;
    }

    // Off by default: with it (set before the cache is made) evaluations record read proofs, compared with memory as it lies.
    public bool ComparesGuestWords { get; set; }

    public bool TryCompareGuestWords(ReadOnlySpan<ulong> addresses, ReadOnlySpan<int> lengths, ReadOnlySpan<byte> recorded)
    {
        for (var index = 0; index < addresses.Length; index++)
        {
            var bytes = new byte[lengths[index]];
            if (!memory.TryRead(addresses[index], bytes) || !recorded[..bytes.Length].SequenceEqual(bytes))
            {
                return false;
            }

            recorded = recorded[bytes.Length..];
        }

        return true;
    }

    // Told of each resident read answered, before its caller goes on: what the test stores here lands behind the read.
    public Action<ulong>? ResidentRead { get; set; }

    // A pending known write the test names here; a read it covers whole is served from it.
    public (ulong Address, uint[] Words) Shadow { get; set; }

    // It answers peeks and posts kernel writes, so dispatches are evaluated; a test sets false for a host that cannot.
    public bool ConsumesKernelPredictions { get; set; } = true;

    public bool TryPeekResidentGuestBytes(ulong address, Span<byte> destination)
    {
        var (shadowAddress, words) = Shadow;
        var shadowBytes = words is null ? 0ul : (ulong)words.Length * sizeof(uint);
        if (shadowBytes != 0 && address >= shadowAddress && address + (ulong)destination.Length <= shadowAddress + shadowBytes)
        {
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan()).Slice((int)(address - shadowAddress), destination.Length).CopyTo(destination);
            return true;
        }

        return TryReadResidentGuestBytes(address, destination, clean: false);
    }

    public bool CpuWriteNeedsGpuData(ulong address, ulong size) =>
        GpuOwned.Size != 0 && address + size > GpuOwned.Address && address < GpuOwned.Address + GpuOwned.Size;

    // Null keeps every evaluated dispatch on the GPU.
    public FakeKernelWriteStream? KernelWriteStream { get; set; }

    public KernelWriteRefusal TryPostKernelWrite(ulong address, ReadOnlySpan<uint> words) =>
        KernelWriteStream is { } stream ? KernelWritePolicy.TryPost(stream, address, words) : KernelWriteRefusal.Unsupported;

    public ulong CreateShaderModule(IGuestCompiledShader shader, ShaderStage stage, ulong hash, ulong programId)
    {
        Modules.Add((stage, hash, programId));
        CompiledShaders.Add(shader);
        return _nextHandle++;
    }

    public PipelineHandle CreateGraphicsPipeline(GraphicsPipelineDescription description)
    {
        GraphicsPipelines.Add(description);
        var handle = _nextHandle++;
        return new PipelineHandle(handle, handle, UsesPushDescriptors: true);
    }

    public PipelineHandle CreateComputePipeline(ComputePipelineDescription description)
    {
        ComputePipelines.Add(description);
        var handle = _nextHandle++;
        return new PipelineHandle(handle, handle, UsesPushDescriptors: true);
    }

    // How many times each program reports "still compiling" before it is handed over,
    // standing in for the host shader compiler running on a worker thread.
    public Dictionary<ulong, int> PendingComputeCompiles { get; } = new();

    public bool CompilesComputePipelinesAsynchronously { get; set; }

    // Whether TryStartComputePipeline starts a compile (true) or leaves the start to TryCreateComputePipeline (false),
    // and the descriptions it was asked to start.
    public bool StartsComputePipelines { get; set; }

    public List<ComputePipelineDescription> ComputePipelineStarts { get; } = new();

    public bool TryStartComputePipeline(ComputePipelineDescription description)
    {
        if (!StartsComputePipelines)
        {
            return false;
        }

        ComputePipelineStarts.Add(description);
        return true;
    }

    // Answers resident reads from the fake memory, as a host whose GPU owns nothing does.
    public bool ResidentReadsEnabled { get; set; }

    public bool TryCreateComputePipeline(ComputePipelineDescription description, out PipelineHandle handle)
    {
        handle = default;
        if (PendingComputeCompiles.TryGetValue(description.Program.Id, out var remaining) && remaining > 0)
        {
            PendingComputeCompiles[description.Program.Id] = remaining - 1;
            return false;
        }

        handle = CreateComputePipeline(description);
        return true;
    }

    // How many requests for graphics pipelines report "still compiling" before one is handed over, and the description
    // each request named.
    public int PendingGraphicsCompiles { get; set; }

    public List<GraphicsPipelineDescription> GraphicsPipelineRequests { get; } = new();

    public int GraphicsCompileRequests => GraphicsPipelineRequests.Count;

    // Whether a draw that must have its pipeline waits in WaitForGraphicsPipeline (IShaderPipelineHost.WaitsForGraphicsPipelines).
    public bool WaitsForGraphicsPipelines { get; set; }

    // Pipelines started ahead of their draw, with the draw's distance, and what the host says it knows of one.
    public List<(GraphicsPipelineDescription Description, int Distance)> AheadPipelines { get; } = new();

    public Func<GraphicsPipelineKey, int, PipelineAheadResult?>? KnownAhead { get; set; }

    public PipelineAheadResult? KnownGraphicsPipeline(GraphicsPipelineKey key, int distance) => KnownAhead?.Invoke(key, distance);

    public bool StartGraphicsPipelineAhead(GraphicsPipelineDescription description, int distance)
    {
        AheadPipelines.Add((description, distance));
        return true;
    }

    public bool TryCreateGraphicsPipeline(GraphicsPipelineDescription description, out PipelineHandle handle)
    {
        GraphicsPipelineRequests.Add(description);
        handle = default;
        if (PendingGraphicsCompiles > 0)
        {
            PendingGraphicsCompiles--;
            return false;
        }

        handle = CreateGraphicsPipeline(description);
        return true;
    }

    // The descriptions a caller waited for, outside the pipeline cache's lock.
    public List<GraphicsPipelineDescription> GraphicsPipelineWaits { get; } = new();

    public void WaitForGraphicsPipeline(GraphicsPipelineDescription description) => GraphicsPipelineWaits.Add(description);
}

// Remembers every request; compiles nothing unless a module factory was given.
internal sealed class FakeShaderCompiler(Func<ShaderCompileRequest, byte[]>? compile = null) : IGuestGpuBackend
{
    private static Exception Unsupported() => new NotSupportedException("The fake compiler does not implement this call.");

    public List<ShaderCompileRequest> Requests { get; } = new();

    public string? Rejection { get; set; }

    // The params a compiled pixel program is said to read (IGuestCompiledShader.InputLocationMask).
    public Func<ShaderCompileRequest, uint?>? InputLocations { get; set; }

    public List<FakeCompiledShader> Shaders { get; } = new();

    public int Compilations { get; private set; }

    public string BackendName => "Fake";

    // Stands in for a backend with mesh pipelines (Metal v2); Vulkan leaves it false.
    public bool SupportsPrimitiveShaderMeshPipelines { get; set; }
    public bool LinkedShaderCallsSupported { get; set; } = true;


    public bool TryCompileProgram(ShaderCompileRequest request, out IGuestCompiledShader? shader, out string error)
    {
        Requests.Add(request);
        if (Rejection is { } rejection)
        {
            shader = null;
            error = rejection;
            return false;
        }
        var compiled = new FakeCompiledShader(request, compile?.Invoke(request)) { InputLocationMask = InputLocations?.Invoke(request) };
        Shaders.Add(compiled);
        shader = compiled;
        error = string.Empty;
        return true;
    }

    public void CountShaderCompilation() => Compilations++;

    // The two fixed stages a tessellated draw adds; the fake host only counts their modules.
    public (IGuestCompiledShader Vertex, IGuestCompiledShader Control) CompileTessellationBridge(BindingLayout layout, Gen5TessellationDomain domain) =>
        (new FakeCompiledShader(null!), new FakeCompiledShader(null!));

    public IGuestCompiledShader GetDepthOnlyFragmentShader() => throw Unsupported();

    public void EnsureStarted(uint width, uint height) => throw Unsupported();




    public void HideSplashScreen() => throw Unsupported();

    public void Submit(byte[] bgraFrame, uint width, uint height) => throw Unsupported();

    public void SubmitGuestDraw(GuestDrawKind drawKind, uint width, uint height) => throw Unsupported();

    public bool TrySubmitGuestImage(int videoOutHandle, int displayBufferIndex, ulong address, uint width, uint height, uint pitchInPixel, ulong flipRequestId) => throw Unsupported();

    public void SubmitCommandStream(ICpuMemory memory, uint queue, ulong address, uint dwordCount, ulong submissionId, object? geometrySnapshots) => throw Unsupported();

    public IdleOutcome SubmitDone(ICpuMemory memory) => throw Unsupported();

    public void RegisterKnownDisplayBuffer(ulong address, uint guestFormat) => throw Unsupported();

    public bool IsGpuGuestImageAvailable(ulong address, uint format, uint numberType) => false;

    public (long Draws, double DrawMs, long Pipelines, long ShaderCompilations) ReadAndResetPerfCounters() => throw Unsupported();

    public void RequestClose() => throw Unsupported();
}

// A command stream in miniature: queued items run in order, and a queued store lands when its turn comes.
internal sealed class FakeKernelWriteStream(ICpuMemory memory) : IKernelWriteStream
{
    private sealed record Item(string Name, ulong Address, ulong Size, bool GpuWrite, byte[]? Store);

    private readonly List<Item> _queued = new();

    public List<string> Ran { get; } = new();

    public bool OnStreamThread { get; set; } = true;

    public bool InCrossQueueOrderWindow { get; set; }

    public (ulong Address, ulong Size) ImageBytes { get; set; }

    public (ulong Address, ulong Size) SurfaceMetadata { get; set; }

    public void QueueGpuWrite(string name, ulong address, ulong size) => _queued.Add(new Item(name, address, size, true, null));

    public void QueueGpuRead(string name, ulong address, ulong size) => _queued.Add(new Item(name, address, size, false, null));

    public void RunAll()
    {
        foreach (var item in _queued)
        {
            Ran.Add(item.Name);
            if (item.Store is { } store)
            {
                Assert.True(memory.TryWrite(item.Address, store));
            }
        }

        _queued.Clear();
    }

    public bool HasPendingPublication(ulong address, ulong size) => false;

    public bool HasPendingRange(ulong address, ulong size) => false;

    public bool HasPendingGpuWrite(ulong address, ulong size) =>
        _queued.Any(item => item.GpuWrite && address < item.Address + item.Size && item.Address < address + size);

    public bool HasImageBytes(ulong address, ulong size) =>
        ImageBytes.Size != 0 && address < ImageBytes.Address + ImageBytes.Size && ImageBytes.Address < address + size;

    public bool HasSurfaceMetadata(ulong address, ulong size) =>
        SurfaceMetadata.Size != 0 && address < SurfaceMetadata.Address + SurfaceMetadata.Size && SurfaceMetadata.Address < address + size;

    public void PostWrite(ulong address, ReadOnlySpan<byte> data) => _queued.Add(new Item("store", address, (ulong)data.Length, false, data.ToArray()));
}

// Guest memory with registered shader code and headers, and the caches over it.
internal sealed class PipelineTestGuest
{
    public const ulong MemoryBase = 0x1_0000_0000;
    public const int MemorySize = 0x10_0000;
    public const ulong HeaderBytes = 0x60;
    private const ulong ShaderSizeOffset = 0x44;
    private const ulong UserDataOffset = 0x08;
    private const ulong InputSemanticsOffset = 0x30;
    private const ulong InputSemanticsCountOffset = 0x50;

    public static readonly uint[] EndProgram = [0xBF810000];

    // buffer_load_format_x v0, off, s[0:3], 0 then s_endpgm: one formatted buffer from the user data.
    public static readonly uint[] FormatLoadProgram = [0xE0000000, 0x80000000, 0xBF810000];

    // buffer_store_format_x v0, off, s[0:3], 0 then s_endpgm: a formatted store keeps its buffer's format in the module, so
    // two formats are two specializations (a compute formatted load reads its format at run time).
    public static readonly uint[] FormatStoreProgram = [0xE0100000, 0x80000000, 0xBF810000];

    private readonly Dictionary<ulong, ulong> _headers = new();
    private readonly Dictionary<ulong, (ulong ContinuationAddress, ulong ContinuationHeaderAddress)> _fused = new();

    public PipelineTestGuest(Func<ShaderCompileRequest, byte[]>? compile = null)
    {
        Memory = new FakeCpuMemory(MemoryBase, MemorySize);
        Context = new CpuContext(Memory, Generation.Gen5);
        Host = new FakePipelineHost(Memory);
        Compiler = new FakeShaderCompiler(compile);
        // The fixture captures a header when it is looked up, so tests may still edit it after registering the program.
        // A fused program's continuation is captured the same way.
        Registry = new ShaderHeaderRegistry(Context, code => _headers.TryGetValue(code, out var header) ? Snapshot(header) : null,
            code => _fused.TryGetValue(code, out var fused) ? FusedParts(fused.ContinuationAddress, fused.ContinuationHeaderAddress) : null);
        Programs = new ShaderProgramCache(Context, Compiler, Host);
    }

    public FakeCpuMemory Memory { get; }

    // The descriptor snapshot of the header at the address, as the create export captures it.
    public ShaderDescriptorSnapshot? Snapshot(ulong headerAddress) =>
        ShaderDescriptorSnapshot.TryCapture(Memory, headerAddress, out var snapshot) ? snapshot : null;

    // The continuation's size and scratch as the AGC fuse captures them; an unreadable header leaves both empty, which the
    // registry refuses loudly.
    private FusedProgramParts FusedParts(ulong continuationAddress, ulong continuationHeaderAddress) =>
        Snapshot(continuationHeaderAddress) is { } continuation
            ? new FusedProgramParts(continuationAddress, continuation.CodeSizeBytes, continuation.ScratchDwords)
            : new FusedProgramParts(continuationAddress, 0, null);

    public CpuContext Context { get; }

    public FakePipelineHost Host { get; }

    public FakeShaderCompiler Compiler { get; }

    public ShaderHeaderRegistry Registry { get; }

    public ShaderProgramCache Programs { get; }

    // Writes the code and a header that names its size; extra header fields are optional.
    public void RegisterProgram(ulong codeAddress, ulong headerAddress, uint[] words, ulong userDataAddress = 0, ulong inputSemanticsAddress = 0, uint inputSemanticsCount = 0)
    {
        var code = new byte[words.Length * sizeof(uint)];
        for (var index = 0; index < words.Length; index++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(code.AsSpan(index * sizeof(uint)), words[index]);
        }

        Write(codeAddress, code);
        var header = new byte[HeaderBytes];
        BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan((int)ShaderSizeOffset), (uint)code.Length);
        BinaryPrimitives.WriteUInt64LittleEndian(header.AsSpan((int)UserDataOffset), userDataAddress);
        BinaryPrimitives.WriteUInt64LittleEndian(header.AsSpan((int)InputSemanticsOffset), inputSemanticsAddress);
        BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan((int)InputSemanticsCountOffset), inputSemanticsCount);
        Write(headerAddress, header);
        _headers[codeAddress] = headerAddress;
        ShaderHeaderRegistry.NoteRegistration();
    }

    // Two registered code objects joined the way sceAgcFuseShaderHalves joins them: the
    // entry ends in S_SETPC_B64 and the decoder continues at the continuation.
    public void RegisterFusedProgram(ulong entryAddress, ulong entryHeaderAddress, uint[] entryWords,
        ulong continuationAddress, ulong continuationHeaderAddress, uint[] continuationWords, ulong entryUserDataAddress = 0)
    {
        RegisterProgram(entryAddress, entryHeaderAddress, entryWords, entryUserDataAddress);
        RegisterProgram(continuationAddress, continuationHeaderAddress, continuationWords);
        _fused[entryAddress] = (continuationAddress, continuationHeaderAddress);
        Gen5ShaderTranslator.RegisterFusedProgram(Context, entryAddress, entryHeaderAddress,
            continuationAddress, continuationHeaderAddress);
    }

    public void Write(ulong address, byte[] bytes)
    {
        if (!Memory.TryWrite(address, bytes))
        {
            throw new InvalidOperationException($"The fake memory cannot take {bytes.Length} bytes at 0x{address:X}.");
        }
    }

    public void WriteWords(ulong address, params uint[] words)
    {
        var bytes = new byte[words.Length * sizeof(uint)];
        for (var index = 0; index < words.Length; index++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(index * sizeof(uint)), words[index]);
        }

        Write(address, bytes);
    }

    public ShaderSource Source(ulong codeAddress, ShaderStage stage, uint[] userData, uint userDataBase = 0)
    {
        var registered = Registry.Require(codeAddress, stage.ToString().ToLowerInvariant());
        var hash = ShaderIdentity.Compute(Memory, codeAddress, registered.CodeRanges, stage.ToString());
        return new ShaderSource(registered, hash, userData, userDataBase, stage);
    }

    public static StageCompileOptions ComputeOptions(uint threadsX = 64) => new()
    {
        ComputeInfo = new ComputeInputInfo { ThreadsX = threadsX, ThreadsY = 1, ThreadsZ = 1, WaveSize = 32, GroupIdX = true, ThreadIdCount = 1 },
    };

    // The four words of a raw buffer descriptor with the given format and record count.
    public static uint[] BufferDescriptor(ulong address, uint stride, uint records, uint format) =>
    [
        (uint)address,
        (uint)((address >> 32) & 0xFFFF) | (stride << 16),
        records,
        (4u | (5u << 3) | (6u << 6) | (7u << 9)) | (format << 12),
    ];
}
