// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using ResourceSnapshot = SharpEmu.ShaderCompiler.Resources.ResourceSnapshot;

namespace SharpEmu.Libs.Gpu.Rendering;

public enum ShaderStageKind
{
    Unknown,
    Vertex,
    Pixel,
    Compute,
    Mesh,
    TessellationEvaluation,
}

public enum ImageResourceClass : byte
{
    None,
    Sampled,
    Storage,
}

// How a compiled program uses one buffer resource.
public readonly record struct BufferResourceInfo(
    bool Read,
    bool Written,
    bool Atomic,
    bool Formatted,
    bool Scalar,
    uint MaxByteExtent,
    // The specialization's packed stride word (BufferResource.PackedStride): the executor matches a known write's
    // descriptor against it. Zero for a program the SPIR-V translator compiled with strides in shader data.
    uint PackedStride = 0,
    // Every access the program makes through the buffer is an atomic (BufferResource.PlainAccess unset).
    bool AtomicOnly = false);

// How a compiled program uses one image resource. OwnPixel: a pixel program only loads and stores it at the fragment's
// own pixel (Gen5OwnPixelImageAnalysis).
public readonly record struct ImageResourceInfo(ImageResourceClass Class, bool Written, bool OwnPixel = false);

// The immutable part of a compiled program the executor and the hosts read.
/// <summary>A record table read through bound buffer <see cref="BufferIndex"/>: a V# at <see cref="FirstImmediate"/> in each
/// <see cref="RecordStride"/>-byte record (ShaderProgramInfo.RecordTableSources).</summary>
public readonly record struct RecordTableSource(int BufferIndex, uint RecordStride, long FirstImmediate);

public class ShaderProgramInfo
{
    public const int NoScalarRegister = -1;

    public ShaderStageKind Stage { get; init; }
    public int TessellationFactorBuffer { get; init; } = -1;
    public bool UsesTessellationLocalDataRing { get; init; }
    public ulong Hash { get; init; }
    public Pipelines.IShaderFrontend? Frontend { get; init; }
    public uint UserDataBase { get; init; }
    public uint UserDataCount { get; init; }
    internal Gen5ComputeSystemRegisters? ComputeSystemRegisters { get; init; }
    internal ShaderResourcePlan? Plan { get; init; }

    // What the permutation is compiled for (ProgramPermutation.Specialization). A draw with null image slots may have been handed
    // it with another specialization of its own (ShaderProgramCache.ServesNullSlots).
    internal ResourceSpecialization? Specialization { get; init; }
    public uint ParameterExportMask { get; init; }
    public uint? InputLocationMask { get; init; }
    internal bool PixelProvokingVertexLast { get; init; }
    // Four component bits per color target (MRT0 in the low nibble) the pixel program exports.
    public uint PixelColorExportMasks { get; init; } = uint.MaxValue;
    public int VertexOffsetScalarRegister { get; init; } = NoScalarRegister;
    public int InstanceOffsetScalarRegister { get; init; } = NoScalarRegister;
    public bool UsesDeviceAddresses { get; init; }
    public bool DeviceAddressReadsBounded { get; init; }

    // A store or an atomic through the device-address page table: the draw writes memory
    // no host-side range bounds, unlike a program that only reads through it.
    public bool WritesDeviceAddresses { get; init; }

    // See ShaderResourcePlan.DeviceAddressReadsWindowed.
    public bool DeviceAddressReadsWindowed { get; init; }

    public ulong DeviceAddressWindowBytes { get; init; }

    // The dword every invocation stores when the whole program is 'index, v_mov constant, one
    // buffer store, end' (AGC's constant fill kernels); null for any other program.
    public uint? ConstantStoreValue { get; init; }
    public bool HasBitwiseExclusiveOr { get; init; }
    public Pipelines.ConstantFill? ConstantFill { get; init; }
    public Pipelines.BoundedFill? BoundedFill { get; init; }
    public Pipelines.ImageFill? ImageFill { get; init; }
    internal Pipelines.HtileMaskShader? HtileMaskShader { get; init; }
    public Pipelines.BoundedCopy? BoundedCopy { get; init; }
    public Pipelines.HtileMaskedFill? HtileMaskedFill { get; init; }
    public bool StoresUniformValues { get; init; }

    /// <summary>
    /// The image arrays the program reads each of its heap views through (a bit per BindlessHeap image slot), in the order of
    /// the snapshot's heaps: a texture of another array cannot reach it. Null when it reads no image from the heap.
    /// </summary>
    public uint[]? HeapImageArrays { get; init; }

    /// <summary>
    /// The sampler arrays the program reads each of its heap views through (a bit per BindlessHeap slot), in the order of
    /// HeapImageArrays. Null when it reads no sampler from the heap.
    /// </summary>
    public uint[]? HeapSamplerArrays { get; init; }

    public BufferResourceInfo[] Buffers { get; init; } = [];

    /// <summary>
    /// The record tables the program's device-descriptor stores take their V#s from, when every one of its device-descriptor
    /// tables is such a table read through a buffer the program binds: per table that buffer's index (in <see cref="Buffers"/>
    /// and the snapshot's), the record stride and the V#'s byte offset in a record. The buffers the records describe are
    /// then all those stores can reach (the Metal host's record-table reach). Null otherwise.
    /// </summary>
    public RecordTableSource[]? RecordTableSources { get; init; }

    /// <summary>
    /// How many of the snapshot's device-address ranges are the plan's address handles: an unplanned written range past
    /// them is the one a device-descriptor table that could not be evaluated adds (DeviceAddressRangePlanner.Evaluate).
    /// -1 when unknown.
    /// </summary>
    public int DeviceAddressHandleCount { get; init; } = -1;

    /// <summary>
    /// Every device-memory store of the program goes through a device-descriptor table the planner evaluates for each
    /// dispatch (no address handle is written, no store has another V# source, no shader call can reach unseen code). Its
    /// stores then land only in the buffers the evaluated tables add as written ranges; a dispatch whose tables add none
    /// (every V# null or empty: the hardware drops those stores) writes no guest memory, though the program writes device
    /// addresses (ShaderProgramCache.DeviceWritesOnlyThroughTables).
    /// </summary>
    public bool DeviceWritesOnlyThroughTables { get; init; }

    /// <summary>
    /// By the index of the buffer in <see cref="Buffers"/>: the bytes the program can store through it, where all its stores
    /// have constant offsets (FixedBufferStores); null where they may land anywhere in the buffer, or when no buffer has any.
    /// </summary>
    public FixedBufferStores.Run[]?[]? FixedStores { get; init; }

    // Whether no permutation of the program can store in guest memory (ShaderProgramCache.StoresNoGuestMemory); false when
    // unknown. Internal, so not a part of the permutation's name (GraphicsPrewarmList).
    internal bool StoresNoGuestMemory { get; init; }

    // Whether any buffer is written (BufferResourceInfo.Written), found once: the executor asks
    // several times a draw, and most programs write none.
    public bool WritesAnyBuffer
    {
        get
        {
            var known = Volatile.Read(ref _writesAnyBuffer);
            if (known == 0)
            {
                known = Array.Exists(Buffers, static buffer => buffer.Written) ? 2 : 1;
                Volatile.Write(ref _writesAnyBuffer, known);
            }

            return known == 2;
        }
    }

    private int _writesAnyBuffer;

    public ImageResourceInfo[] Images { get; init; } = [];

    // Whether any storage image is written, found once as WritesAnyBuffer is: asked several times a draw.
    public bool WritesAnyStorageImage
    {
        get
        {
            var known = Volatile.Read(ref _writesAnyStorageImage);
            if (known == 0)
            {
                known = Array.Exists(Images, static image => image.Class == ImageResourceClass.Storage && image.Written) ? 2 : 1;
                Volatile.Write(ref _writesAnyStorageImage, known);
            }

            return known == 2;
        }
    }

    private int _writesAnyStorageImage;

    /// <summary>
    /// Whether the host knows a dispatch of the program by what it does and may do, or note, it without running it: a fill, a
    /// copy, a clear. A method, so not a part of the permutation's name (GraphicsPrewarmList).
    /// </summary>
    public bool MayRunOnHost() =>
        ConstantStoreValue is not null || ConstantFill is not null || BoundedFill is not null || ImageFill is not null ||
        BoundedCopy is not null || HtileMaskShader is not null || HtileMaskedFill is not null;

    // Whether all the program does with the global data share is append to its counters: each ds_append adds to one as a whole
    // and gives back what it held. Found once. Internal, so not a part of the permutation's name (GraphicsPrewarmList).
    internal bool OnlyAppendsToGlobalDataShare
    {
        get
        {
            var known = Volatile.Read(ref _onlyAppendsToGlobalDataShare);
            if (known == 0)
            {
                known = 1;
                for (var index = 0; Plan is { } plan && index < plan.Memory.Count; index++)
                {
                    if (plan.Memory[index].Kind == MemoryResourceKind.GlobalDataShare)
                    {
                        known = 2;
                        if (plan.Memory[index].Opcode != "DsAppend")
                        {
                            known = 1;
                            break;
                        }
                    }
                }

                Volatile.Write(ref _onlyAppendsToGlobalDataShare, known);
            }

            return known == 2;
        }
    }

    private int _onlyAppendsToGlobalDataShare;

    // Whether the program reads buffers through V#s it loads itself (MemoryAccess.DeviceDescriptor), which no snapshot names;
    // found once. Internal, so not a part of the permutation's name (GraphicsPrewarmList).
    internal bool LoadsThroughOwnDescriptors
    {
        get
        {
            var known = Volatile.Read(ref _loadsThroughOwnDescriptors);
            if (known == 0)
            {
                known = 1;
                for (var index = 0; Plan is { } plan && index < plan.Memory.Count; index++)
                {
                    if (plan.Memory[index].DeviceDescriptor)
                    {
                        known = 2;
                        break;
                    }
                }

                Volatile.Write(ref _loadsThroughOwnDescriptors, known);
            }

            return known == 2;
        }
    }

    private int _loadsThroughOwnDescriptors;

    // Whether its groups keep their local data share in a buffer the host sizes by the group count; found once, as the
    // executor and the recorder ask for every dispatch. Internal, so not a part of the permutation's name (GraphicsPrewarmList).
    internal bool SpillsLocalDataShare
    {
        get
        {
            var known = Volatile.Read(ref _spillsLocalDataShare);
            if (known == 0)
            {
                known = Bindings?.Find(ShaderCompiler.Resources.DescriptorBindingKind.LocalDataShareSpill) is not null ? 2 : 1;
                Volatile.Write(ref _spillsLocalDataShare, known);
            }

            return known == 2;
        }
    }

    private int _spillsLocalDataShare;

    private object? _hostPlan;

    /// <summary>What the host that binds the program keeps with it (MetalRenderHost.ProgramPlan.cs), or null. Methods, so not
    /// a part of the permutation's name (GraphicsPrewarmList).</summary>
    public object? GetHostPlan() => Volatile.Read(ref _hostPlan);

    /// <summary>Keeps the host's plan; the last one kept stands.</summary>
    public void KeepHostPlan(object plan) => Volatile.Write(ref _hostPlan, plan);

    public int SamplerCount { get; init; }
    public uint WaveSize { get; init; } = 64;
    public uint ScratchDwords { get; init; }

    // The components the vertex program fetches per attribute location; zero when it fetches none.
    public byte[] VertexFetchComponents { get; init; } = new byte[VertexInputInfo.MaxBuffers];

    // The specialized resources and the binding layout the module was compiled against.
    public SpecializedResourceInfo? Resources { get; init; }
    public BindingLayout? Bindings { get; init; }

    // The words a host pads the flattened resource table it binds to (IGuestCompiledShader).
    public uint FlattenedTableMinimumWords { get; init; }

    // What the host resolves for each record of each callee, by callee slot, when the program reads its records'
    // descriptors at run time (ShaderCompileRequest.CallRecordCallees).
    public IReadOnlyList<CallRecordCallee> CallRecordCallees { get; init; } = [];

    // A task-launched mesh program: its pipelines take the task stage, specialized with these values.
    public MeshTaskLaunchInfo? MeshTask { get; init; }
}

// Null RequestedGeneration means the requested link is still pending: its exact layout identity is known, but no
// linked generation exists yet. "link", "permutation" and "pipeline" name the work that forced the fallback.
public sealed record LinkedCompileFallback(ulong CallerHash, long? RequestedGeneration, long ServedGeneration,
    string RequestedLibrary, string ServedLibrary, string Reason);

internal sealed record TessellationBufferRanges(GuestSpan Factors, GuestSpan Indices, GuestSpan LocalData);

// One shader stage bound to a draw or dispatch: its program, the resources it reads and its code base.
public readonly record struct ShaderStageResources(ShaderProgramInfo? Program, ResourceSnapshot Resources, ulong ShaderBase = 0)
{
    public bool IsValid => Program is not null;

    // Per-resolution provenance of a compile fallback (ShaderProgramCache). It is never stored on a shared module.
    public LinkedCompileFallback? CompileFallback { get; init; }

    public DispatchThreadLimits? ThreadLimits { get; init; }

    // The thread limits come from GPU memory (ComputeInputInfo.IndirectThreadCounts); the host writes none.
    public bool GpuThreadLimits { get; init; }

    public MeshDrawParameters? MeshDraw { get; init; }

    // The draw's VGT_OBJECT_ID, for a pixel program that writes the ObjPrimID output.
    public uint ObjectId { get; init; }

    // The draw's ContextRegisters.QuadCoverage, for a pixel program that drops the pixels it leaves out.
    public uint QuadCoverage { get; init; }

    public uint[]? TessellationData { get; init; }

    internal TessellationBufferRanges? TessellationBuffers { get; init; }

    public void WriteTessellationData(Span<uint> shaderData)
    {
        if (Program?.Bindings is not { UsesTessellationData: true } layout) return;
        if (TessellationData is not { Length: (int)Gen5TessellationData.DwordCount } data ||
            shaderData.Length != layout.ShaderDataDwordCount)
        {
            throw GpuFatal.Fatal("The tessellation stage has missing runtime data or invalid shader data.");
        }

        data.CopyTo(shaderData[(int)layout.TessellationDataDword..]);
    }

    // The distinct nonzero arguments of this dispatch's call records (ShaderCallLibrary.Arguments): the module compares a
    // site's argument relative to them, so one module serves every position of the tables.
    public ulong[]? CallArguments { get; init; }

    // The addresses of this dispatch's callees (Gen5ShaderCallLinker.CallTargets): the module tests records against them,
    // so one module serves every placement of the functions.
    public ulong[]? CallTargets { get; init; }

    // Every (target, argument) record of this dispatch's call tables when its program reads its records' descriptors at
    // run time (ShaderProgramInfo.CallRecordCallees).
    public (ulong Target, ulong Argument)[]? CallRecords { get; init; }

    // The buffers those records' callees compute V#s for from their arguments (CallRecordBufferWords), which the host makes
    // resident with the dispatch's other device-address ranges.
    public DeviceAddressRange[]? CallRecordRanges { get; init; }

    public void WriteDispatchThreadLimits(Span<uint> shaderData)
    {
        if (Program?.Bindings is not { UsesDispatchThreadLimits: true } layout || GpuThreadLimits) return;
        if (ThreadLimits is not { } limits || shaderData.Length != layout.ShaderDataDwordCount)
        {
            throw GpuFatal.Fatal("The compute dispatch has missing thread limits or invalid shader data.");
        }

        var offset = (int)layout.DispatchThreadLimitsDword;
        shaderData[offset] = limits.X;
        shaderData[offset + 1] = limits.Y;
        shaderData[offset + 2] = limits.Z;
    }

    public void WriteCallData(Span<uint> shaderData)
    {
        if (Program?.Bindings is not { } layout || layout.CallArgumentCount == 0 && layout.CallTargetCount == 0) return;
        if (shaderData.Length != layout.ShaderDataDwordCount || (CallArguments?.Length ?? 0) != layout.CallArgumentCount ||
            (CallTargets?.Length ?? 0) != layout.CallTargetCount)
        {
            throw GpuFatal.Fatal("The linked shader call has invalid shader data.");
        }

        WriteAddresses(shaderData, (int)layout.CallArgumentsDword, CallArguments);
        WriteAddresses(shaderData, (int)layout.CallTargetsDword, CallTargets);

        static void WriteAddresses(Span<uint> data, int offset, ReadOnlySpan<ulong> addresses)
        {
            foreach (var address in addresses)
            {
                data[offset++] = (uint)address;
                data[offset++] = (uint)(address >> 32);
            }
        }
    }

    public void WriteQuadCoverage(Span<uint> shaderData)
    {
        if (Program?.Bindings is not { UsesQuadCoverage: true } layout) return;
        if (shaderData.Length != layout.ShaderDataDwordCount)
        {
            throw GpuFatal.Fatal("The pixel stage has invalid shader data for its quad coverage.");
        }

        shaderData[(int)layout.QuadCoverageDword()] = QuadCoverage;
    }

    public void WriteObjectId(Span<uint> shaderData)
    {
        if (Program?.Bindings is not { UsesObjectId: true } layout) return;
        if (shaderData.Length != layout.ShaderDataDwordCount)
        {
            throw GpuFatal.Fatal("The pixel stage has invalid shader data for its object id.");
        }

        shaderData[(int)layout.ObjectIdDword()] = ObjectId;
    }

    public void WriteMeshDrawParameters(Span<uint> shaderData)
    {
        if (Program?.Bindings is not { UsesMeshDrawParameters: true } layout) return;
        if (MeshDraw is not { } draw || shaderData.Length != layout.ShaderDataDwordCount)
        {
            throw GpuFatal.Fatal("The mesh draw has missing parameters or invalid shader data.");
        }

        var offset = (int)layout.MeshDrawParametersDword;
        shaderData[offset] = draw.VertexCount;
        shaderData[offset + 1] = draw.FirstVertex;
        shaderData[offset + 2] = draw.FirstInstance;
        shaderData[offset + 3] = draw.IndexElementSize;
        shaderData[offset + 4] = (uint)draw.IndexAddress;
        shaderData[offset + 5] = (uint)(draw.IndexAddress >> 32);
        shaderData[offset + 6] = draw.PackedInstanceCount;
        if (layout.UsesMeshLocalDataPool) shaderData[(int)layout.MeshLocalDataPoolDword()] = draw.LocalDataPool;
    }
}

public readonly record struct DispatchThreadLimits(uint X, uint Y, uint Z)
{
    // A thread-unit indirect dispatch the GPU resolves (IRenderHost.TryDispatchThreadsIndirect)
    // has no counts on the CPU: zero on every axis, which a dispatch with counts the CPU read
    // never reaches the host with (RenderExecutor skips it). The GPU writes the real limits.
    public bool FromIndirectArguments => X == 0 && Y == 0 && Z == 0;
}

public readonly record struct MeshDrawParameters(
    uint VertexCount,
    uint FirstVertex,
    uint FirstInstance,
    uint IndexElementSize,
    ulong IndexAddress,
    uint PackedInstanceCount = 0)
{
    public uint LocalDataPool { get; init; }
}

// The vertex buffer words of one fetch slot as the vertex program declares them.
public readonly record struct VertexInputBuffer(ulong Address, uint Stride, uint RecordCount, bool PerInstance = false)
{
    public ulong Size => Stride != 0 ? (ulong)Stride * RecordCount : RecordCount;
}

// One attribute of the vertex tables: its buffer words, the registers it fills and its buffer slot.
public readonly record struct VertexAttributeResource(
    BufferDescriptorWords Descriptor,
    int RegisterStart,
    int RegisterCount,
    int AttributeId,
    uint FetchIndex,
    int BufferIndex,
    uint OffsetBytes);

// The viewport transform a vertex program applies when clipping is off, and the guest's
// clip-space conventions a host may have to apply in the program.
public readonly record struct ClipSpaceTransform(
    bool Enabled,
    float ScaleX,
    float ScaleY,
    float OffsetX,
    float OffsetY,
    float HalfExtentX,
    float HalfExtentY)
{
    // PA_CL_CLIP_CNTL.DX_CLIP_SPACE_DEF clear: the program's z runs over [-w, w].
    public bool DepthNegativeOneToOne { get; init; }

    // The host viewport maps +y down the target: the clip-disabled viewport always, else a
    // positive guest y scale. A host whose clip space is y-up negates the position's y then.
    public bool PositionYDown { get; init; }

    // A negative guest x scale: the host viewport keeps a positive width and the program
    // negates the position's x.
    public bool PositionXMirror { get; init; }

    // The guest depth planes the host clamps instead of clipping, which the program clips.
    public SharpEmu.ShaderCompiler.ShaderDepthPlanes DepthPlanes { get; init; }

    // PA_CL_VTE_CNTL.VTX_XY_FMT / VTX_Z_FMT: the exported x and y, or z, are already divided
    // by w. VTX_W0_FMT clear: the exported w is 1 / w.
    public bool XyPreDivided { get; init; }
    public bool ZPreDivided { get; init; }
    public bool WReciprocal { get; init; }

    // The enabled user clip planes (PA_CL_UCP_n, four floats each), clipped in the program;
    // UCP_CULL_ONLY_ENA culls with them instead.
    public float[]? UserClipPlanes { get; init; }
    public bool UserClipPlanesCullOnly { get; init; }

    // The program maps depth onto the host's viewport range: z' = z * DepthScale + w * DepthOffset.
    public bool DepthRemap { get; init; }
    public float DepthScale { get; init; }
    public float DepthOffset { get; init; }
}

public sealed class VertexInputInfo
{
    public Pipelines.TessellationPipelineStages? Tessellation { get; init; }
    public const int MaxBuffers = 32;

    public VertexInputBuffer[] Buffers { get => _buffers; init => _buffers = value; }
    public VertexAttributeResource[] Attributes { get => _attributes; init => _attributes = value; }
    private VertexInputBuffer[] _buffers = [];
    private VertexAttributeResource[] _attributes = [];
    public bool FetchEmbedded { get; init; }
    public int FetchAttributeRegister { get; init; }
    public int FetchBufferRegister { get; init; }
    public bool IeeeMode { get; set; }
    public uint FloatMode { get; set; } = SharpEmu.ShaderCompiler.ShaderCompileRequest.DefaultFloatMode;
    public bool Dx10Clamp { get; set; } = true;
    public uint ScratchDwords { get; init; }
    public uint PositionExportControl { get; init; }
    public ClipSpaceTransform ClipSpace { get; init; }
    public int StartInstanceUserData { get; set; } = -1;
    public int BaseVertexUserData { get; set; } = -1;
    public ShaderStageResources Stage { get => _stage; set => _stage = value; }

    // The stage where it is: Stage hands out a copy of its 152 bytes, which the draw path cannot afford at every look.
    // It shows what Stage is set to afterwards.
    internal ref readonly ShaderStageResources StageRef => ref _stage;
    private ShaderStageResources _stage;

    public VertexInputInfo WithoutStage()
    {
        var copy = (VertexInputInfo)MemberwiseClone();
        copy.Stage = default;
        return copy;
    }

    internal VertexInputInfo CopyWithStage(in ShaderStageResources stage)
    {
        var copy = (VertexInputInfo)MemberwiseClone();
        copy.Stage = stage;
        return copy;
    }

    // The same stage inputs over what another draw's vertex tables hold.
    internal VertexInputInfo CopyWithTables(VertexAttributeResource[] attributes, VertexInputBuffer[] buffers, in ShaderStageResources stage)
    {
        var copy = CopyWithStage(stage);
        copy._attributes = attributes;
        copy._buffers = buffers;
        return copy;
    }
}

public sealed record MeshDrawConfiguration
{
    public GuestGeometryConfiguration Geometry { get; init; } = new();
    public MeshExecutionLimits Execution { get; init; } = new();
}

public readonly record struct MeshExecutionLimits
{
    public uint DeviceSubgroupLaneCount { get; init; }
    public uint MaxGroupCountX { get; init; }
    public uint MaxGroupCountY { get; init; }
    public uint MaxGroupTotalCount { get; init; }
}

public readonly record struct GuestGeometryConfiguration
{
    public uint ThreadsPerGroup { get; init; }
    public bool InputTriangleStrip { get; init; }
    public bool InputPointList { get; init; }
    public bool InputLineList { get; init; }
    public uint InputPrimitiveCountPerWorkgroup { get; init; }
    public uint InputVertexCountPerWorkgroup { get; init; }
    public uint OutputVertexCapacity { get; init; }
    public uint OutputPrimitiveCapacity { get; init; }
    public uint ProvokingVertex { get; init; }
    public uint WaveSize { get; init; }
    public bool IeeeMode { get; init; }
    public uint ScratchDwords { get; init; }
    public uint LocalDataShareDwords { get; init; }
    public uint? ExportRingItemSize { get; init; }
    public uint PositionExportControl { get; init; }
    public ClipSpaceTransform ClipSpace { get; init; }
    // The program is launched by the task stage (MeshTaskLaunch): it reads its draw parameters from the task payload.
    public bool TaskLaunched { get; init; }
    public bool TaskIndexed { get; init; }
    // The vertices and primitives of a group whose triangles share vertices; 0 when sharing does not make groups larger.
    public uint SharedVertexCapacity { get; init; }
    public uint SharedPrimitiveCapacity { get; init; }
}

// What the task stage of a task-launched mesh program is specialized with.
public readonly record struct MeshTaskLaunchInfo(uint PrimitivesPerGroup, bool PointList, bool PackInstances = false, bool Indexed = false);

public sealed class PixelInputInfo
{
    public const int InterpolatorCount = 32;
    public const int TargetCount = 8;
    public const uint NoPerspectiveCenterRegister = uint.MaxValue;

    public uint InputCount { get; init; }
    public uint SystemInputBase { get; init; }
    public uint CustomInterpolationMask { get; init; }
    public uint PerspectiveCenterRegister { get; init; } = NoPerspectiveCenterRegister;
    // Each instance still owns its default arrays, made on first read: the resolver sets all
    // three for every draw, and initializers allocated them only to be replaced.
    public uint[] InterpolatorSettings { get => _interpolatorSettings ??= new uint[InterpolatorCount]; init => _interpolatorSettings = value; }
    public byte[] TargetOutputModes { get => _targetOutputModes ??= new byte[TargetCount]; init => _targetOutputModes = value; }
    public ColorComponentMap[] TargetExportMappings { get => _targetExportMappings ??= new ColorComponentMap[TargetCount]; init => _targetExportMappings = value; }
    private uint[]? _interpolatorSettings;
    private byte[]? _targetOutputModes;
    private ColorComponentMap[]? _targetExportMappings;
    // SPI_PS_IN_CONTROL.PS_W32_EN (bit 15).
    public bool GuestWave32 { get; set; }
    // SPI_SHADER_COL_FORMAT of each EXP target.
    public byte[] TargetExportFormats { get => _targetExportFormats ??= new byte[TargetCount]; init => _targetExportFormats = value; }
    private byte[]? _targetExportFormats;
    public bool IeeeMode { get; set; }
    // Whether the program reads an input whose value follows the order of the primitive's vertices: a flat, per-vertex or
    // barycentric one (Gen5PixelInputMapping.ReadsVertexOrder). Set by the resolver for last-provoking draws; true (the
    // safe answer: the host's last-provoking rewrite may change the draw) where it was not worked out.
    // Internal: not part of the prewarm record schema (ShaderPrewarmList.SchemaText reads public properties) or of a
    // resolution's compared fields; the resolve memo keys already carry the provoking-vertex mode (KeptGraphicsFlags).
    internal bool ReadsVertexOrder { get; set; } = true;
    public uint FloatMode { get; set; } = SharpEmu.ShaderCompiler.ShaderCompileRequest.DefaultFloatMode;
    public bool Dx10Clamp { get; set; } = true;
    public uint ScratchDwords { get; init; }
    public bool PositionX { get; init; }
    public bool PositionY { get; init; }
    public bool PositionZ { get; init; }
    public bool PositionW { get; init; }
    public bool FrontFace { get; init; }
    // SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS for a program that reads FRONT_FACE: the register holds an integer mask (all bits
    // for a front face, zero for a back face) instead of +1.0 or -1.0.
    public bool FrontFaceAllBits { get; init; }
    // Both front-face settings occupy the historical front-face byte of a prewarm record and one static key word.
    internal byte FrontFaceFlags
    {
        get => (byte)((FrontFace ? 1 : 0) | (FrontFaceAllBits ? 2 : 0));
        init
        {
            FrontFace = (value & 1) != 0;
            FrontFaceAllBits = (value & 2) != 0;
        }
    }
    public bool NoPerspective { get; init; }
    public bool KillEnable { get; init; }
    public bool DepthExportEnable { get; init; }
    // The fork's DB_SHADER_CONTROL.STENCIL_EXPORT_ENABLE gated by a bound stencil aspect (the Metal translator's
    // PixelStencilExportEnable), and upstream's STENCIL_REF export gated by a stencil-bound draw on a host with shader stencil
    // export (PixelStencilRefExportEnable). Both read the same register bit.
    public bool StencilExportEnable { get; init; }
    public bool StencilRefExportEnable { get; init; }
    // What the program drops for the draw's quad mask, without QuadDrop.OnlyTests (EarlyDepth holds what follows from it). It
    // shares the byte of the export enables and is internal, so saved records and their schema keep their form. A graphics
    // prewarm record (JSON) names it only when it is set.
    [System.Text.Json.Serialization.JsonInclude]
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingDefault)]
    internal QuadDrop QuadDrop { get; init; }
    internal byte DepthStencilExportFlags
    {
        get => (byte)((DepthExportEnable ? 1 : 0) | (StencilRefExportEnable ? 2 : 0) | (int)QuadDrop << 2);
        init
        {
            DepthExportEnable = (value & 1) != 0;
            StencilRefExportEnable = (value & 2) != 0;
            QuadDrop = (QuadDrop)(value >> 2);
        }
    }
    public bool SampleMaskExportEnable { get; init; }
    // Whether the program's own output decides which samples of a pixel it covers. A method: ShaderPrewarmList's schema reads the
    // public properties.
    public bool WritesSampleMask() => SampleMaskExportEnable || QuadDrop.HasFlag(QuadDrop.Samples);
    // SPI_SHADER_Z_FORMAT; null when the registers name no format.
    public SharpEmu.ShaderCompiler.Gen5ColorExportFormat? DepthExportFormat { get; init; }
    public bool SampleShading { get; init; }
    public bool EarlyDepth { get; init; }
    public bool ExecuteOnNoop { get; init; }
    public ShaderStageResources Stage { get => _stage; set => _stage = value; }

    // The stage where it is: Stage hands out a copy of its 152 bytes, which the draw path cannot afford at every look.
    // It shows what Stage is set to afterwards.
    internal ref readonly ShaderStageResources StageRef => ref _stage;
    private ShaderStageResources _stage;

    public bool PositionXY => PositionX && PositionY;

    public PixelInputInfo WithoutStage()
    {
        var copy = (PixelInputInfo)MemberwiseClone();
        copy.Stage = default;
        return copy;
    }

    // A refreshed input shares the template's arrays and changes only its stage. Cloned whole, not field by field: a field
    // added later is carried along instead of going back to its default.
    internal PixelInputInfo CopyWithStage(in ShaderStageResources stage)
    {
        var copy = (PixelInputInfo)MemberwiseClone();
        copy.Stage = stage;
        return copy;
    }
}

public sealed class ComputeInputInfo
{
    public uint ThreadsX { get; init; }
    public uint ThreadsY { get; init; }
    public uint ThreadsZ { get; init; }
    public bool DispatchThreadDimensions { get; init; }
    // The thread counts are in GPU memory: the GPU writes the thread limits (IRenderHost.PrepareThreadDispatch).
    public bool IndirectThreadCounts { get; init; }
    public uint DispatchThreadsX { get; set; }
    public uint DispatchThreadsY { get; set; }
    public uint DispatchThreadsZ { get; set; }
    public bool GroupIdX { get; init; }
    public bool GroupIdY { get; init; }
    public bool GroupIdZ { get; init; }
    public int ThreadIdCount { get; init; }
    public bool ThreadGroupSizeEnabled { get; init; }
    public uint WaveSize { get; init; } = 64;
    public uint LocalDataShareDwords { get; init; }
    public bool IeeeMode { get; set; }
    public uint FloatMode { get; set; } = SharpEmu.ShaderCompiler.ShaderCompileRequest.DefaultFloatMode;
    public bool Dx10Clamp { get; set; } = true;
    public uint ScratchDwords { get; init; }
    public bool NeedsLocalDataShareBarriers { get; init; }
    public int WorkgroupRegister { get; init; }
    public ShaderStageResources Stage { get => _stage; set => _stage = value; }

    // The stage where it is: Stage hands out a copy of its 152 bytes, which the draw path cannot afford at every look.
    // It shows what Stage is set to afterwards.
    internal ref readonly ShaderStageResources StageRef => ref _stage;
    private ShaderStageResources _stage;
}

// The four buffer resource words as the guest writes them.
public readonly record struct BufferDescriptorWords(uint Word0, uint Word1, uint Word2, uint Word3)
{
    public const uint Format32UInt = 20;
    public const uint Format32x4UInt = 75;

    public static BufferDescriptorWords From(ReadOnlySpan<uint> words) => new(words[0], words[1], words[2], words[3]);

    public ulong Address => (Word0 | ((ulong)Word1 << 32)) & 0xFFFF_FFFF_FFFFul;
    public uint Stride => (Word1 >> 16) & 0x3FFF;
    public bool SwizzleEnabled => (Word1 >> 31) != 0;
    public uint RecordCount => Word2;
    public byte DestinationSelectX => (byte)(Word3 & 0x7);
    public byte DestinationSelectY => (byte)((Word3 >> 3) & 0x7);
    public byte DestinationSelectZ => (byte)((Word3 >> 6) & 0x7);
    public byte DestinationSelectW => (byte)((Word3 >> 9) & 0x7);
    public uint DestinationSelectXY => Word3 & 0x3F;
    public uint DestinationSelectXYZ => Word3 & 0x1FF;
    public uint DestinationSelectXYZW => Word3 & 0xFFF;
    public uint IndexStride => (Word3 >> 21) & 0x3;
    public bool AddThreadId => ((Word3 >> 23) & 0x1) != 0;
    public uint Format => (Word3 >> 12) & 0x7F;
    public uint OutOfBounds => (Word3 >> 28) & 0x3;
    public uint Type => (Word3 >> 30) & 0x3;

    public uint PackedStride =>
        Stride | ((SwizzleEnabled ? 1u : 0u) << 14) | (IndexStride << 16) | ((AddThreadId ? 1u : 0u) << 20);

    // The words with the 48-bit base replaced; the high address bits keep their other fields.
    public BufferDescriptorWords WithAddress(ulong address) =>
        this with { Word0 = (uint)address, Word1 = (Word1 & 0xFFFF_0000u) | (uint)((address >> 32) & 0xFFFFu) };

    public void CopyTo(Span<uint> words)
    {
        words[0] = Word0;
        words[1] = Word1;
        words[2] = Word2;
        words[3] = Word3;
    }

    // The byte footprint the records cover; null when it overflows.
    //
    // A swizzled V# (SWIZZLE_ENABLE with a nonzero stride, the rule the shader translators
    // apply too) counts num_records in records of stride bytes but does not lay them out
    // one after another: index_stride records share each row of dwords, one dword of each
    // in turn (RDNA2 ISA 8.1.5, a four-byte element on gfx10). Its footprint runs to one
    // past the last byte of record records - 1 at offset stride - 1, which is
    // sharpemu_swizzled_footprint in the Metal translator's buffer_offset_prelude.msl.
    public ulong? Footprint()
    {
        ulong records = RecordCount;
        ulong stride = Stride;
        if (SwizzleEnabled && stride != 0)
        {
            if (records == 0)
            {
                return 0;
            }

            // records < 2^32, stride < 2^14 and index_stride <= 64: no overflow.
            var indexStride = 8ul << (int)IndexStride;
            var last = records - 1;
            var end = stride - 1;
            return (((last / indexStride) * stride) + (end & ~3ul)) * indexStride + ((last % indexStride) * 4) + (end & 3) + 1;
        }

        if (stride != 0 && records > ulong.MaxValue / stride)
        {
            return null;
        }

        return stride == 0 ? records : records * stride;
    }
}
