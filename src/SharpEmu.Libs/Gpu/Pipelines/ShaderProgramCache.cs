// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using SharpEmu.Logging;
using ImageResourceClass = SharpEmu.Libs.Gpu.Rendering.ImageResourceClass;
using ResourceSnapshot = SharpEmu.ShaderCompiler.Resources.ResourceSnapshot;

namespace SharpEmu.Libs.Gpu.Pipelines;

// One program as a draw names it: the registered code, its identity and the user data of the draw.
public sealed record ShaderSource(RegisteredShader Registered, ulong Hash, uint[] UserData, uint UserDataBase, ShaderStage Stage)
{
    // Registers inside the user-data range that are system values, not uniform user data.
    public ulong ExcludedUserDataRegisters { get; init; }

    public ulong Address => Registered.CodeAddress;

    public uint CodeSize => Registered.TotalCodeSizeBytes;

    public ulong ContinuationAddressOffset => Registered.IsFused
        ? unchecked(Registered.ContinuationAddress - Address)
        : 0;

    public string Label => Stage switch
    {
        ShaderStage.Vertex => "vertex",
        ShaderStage.Pixel => "pixel",
        ShaderStage.Mesh => "mesh",
        ShaderStage.TessellationEvaluation => "domain",
        _ => "compute",
    };
}

// The stage-specific compile inputs one lookup carries beside its static key.
public sealed class StageCompileOptions
{
    public VertexInputInfo? VertexInfo { get; set; }
    public int RequiredVertexOutputCount { get; set; }

    // The parameter locations the paired pixel program reads as packed FP16 pairs
    // (ShaderCompileRequest.PackedParameterMask); the vertex or mesh stage exports them packed.
    public uint PackedParameterMask { get; set; }

    // The output locations the paired pixel program reads, for ShaderStage.Mesh and for a vertex
    // program run as an amplified primitive shader (ShaderCompileRequest.MeshOutputLocationMask),
    // and the draw configuration of the ShaderStage.Mesh workgroup.
    public uint? MeshOutputLocationMask { get; set; }
    public MeshDrawConfiguration? MeshInfo { get; set; }

    // Set when the draw selected the NGG primitive-shader stage and the backend can run it
    // as a workgroup; the emitter then compiles the merged ES/GS stage instead of a plain
    // vertex shader.
    public Gen5NggStageInfo? PrimitiveShader { get; set; }

    // The params the paired pixel program reads per vertex from the primitive shader's mesh
    // primitives (ShaderCompileRequest.MeshPerVertexParameterMask), and the pixel side of it.
    public uint MeshPerVertexParameterMask { get; set; }
    public bool PerVertexInputsFromPrimitive { get; set; }

    // The host interpolants that replace the paired pixel program's hand interpolations of
    // its per-vertex inputs (ShaderCompileRequest.VertexInterpolants), and the pixel side of it.
    public IReadOnlyList<uint> VertexInterpolants { get; set; } = [];
    public bool ManualInterpolation { get; set; }
    public PixelInputInfo? PixelInfo { get; set; }
    public IReadOnlyList<Gen5PixelOutputBinding> PixelOutputs { get; set; } = [];
    public uint PixelInputEnable { get; set; }
    public uint PixelInputAddress { get; set; }
    // The draw's color attachments hold fewer samples than it rasterizes: the program shades once per pixel.
    public bool PixelPerPixelSampleInputs { get; set; }
    // The sample-0 interpolation of the draw's sample inputs (PixelSampleZero); zero reads them at the pixel center.
    public ulong PixelSampleZeroState { get; set; }
    internal bool PixelProvokingVertexLast { get; set; }
    public ComputeInputInfo? ComputeInfo { get; set; }
    public Gen5ComputeSystemRegisters? ComputeSystemRegisters { get; set; }

    // The dispatch whose GPU-loaded record counts a footprint proof bounds (DeviceRecordCountPlan), or null.
    public DispatchBufferFootprint.Dispatch? ComputeDispatch { get; set; }

    // False on the copy a program whose record counts cannot be proven for its descriptors is planned again with.
    public bool DeviceRecordCounts { get; private set; } = true;

    public StageCompileOptions WithoutDeviceRecordCounts()
    {
        var copy = (StageCompileOptions)MemberwiseClone();
        copy.DeviceRecordCounts = false;
        copy.Reusable = false;
        return copy;
    }

    // The stage of a tessellated draw this program runs as (ShaderCompileRequest.Tessellation):
    // the hull kernel for a compute lookup, the domain program for a vertex one.
    public Gen5TessellationLaunch? Tessellation { get; set; }

    // A natively tessellated draw's domain configuration (the request's TessellationInfo), and the
    // merged local/hull program a host with a tessellator runs as its hull stage.
    public Gen5TessellationInfo? TessellationInfo { get; set; }
    public Gen5TessellationHullInfo? TessellationHull { get; set; }

    // A resolver refills one reusable instance for every lookup of a stage instead of
    // allocating one per draw; whatever keeps options past the lookup (a new entry, a
    // compile, the corpus) takes Detached(), which copies a reusable instance.
    internal bool Reusable { get; private set; }

    internal static StageCompileOptions CreateReusable() => new() { Reusable = true };

    internal StageCompileOptions Detached()
    {
        if (!Reusable)
        {
            return this;
        }

        var copy = (StageCompileOptions)MemberwiseClone();
        copy.Reusable = false;
        return copy;
    }
}

// The key of a program entry: what the emitter reads besides the resource specialization.
public sealed class ProgramKey : IEquatable<ProgramKey>
{
    public ProgramKey(ShaderStage stage, ulong hash, uint userDataCount, uint codeSize,
        ulong continuationAddressOffset, uint[] staticState)
    {
        Stage = stage;
        Hash = hash;
        UserDataCount = userDataCount;
        CodeSize = codeSize;
        ContinuationAddressOffset = continuationAddressOffset;
        StaticState = staticState;
    }

    public ShaderStage Stage { get; }
    public ulong Hash { get; }
    public uint UserDataCount { get; }
    public uint CodeSize { get; }
    public ulong ContinuationAddressOffset { get; }
    public uint[] StaticState { get; }

    public bool Equals(ProgramKey? other) =>
        other is not null && Stage == other.Stage && Hash == other.Hash && UserDataCount == other.UserDataCount &&
        CodeSize == other.CodeSize && ContinuationAddressOffset == other.ContinuationAddressOffset &&
        StaticState.AsSpan().SequenceEqual(other.StaticState);

    public override bool Equals(object? obj) => Equals(obj as ProgramKey);

    // Same-shape variants share a bucket; equality does the one exact comparison of the state words.
    public override int GetHashCode() =>
        HashCode.Combine(Stage, Hash, UserDataCount, CodeSize, ContinuationAddressOffset, StaticState.Length);
}

// A program key as a lookup sees it: the static state words stay in the caller's list, so a draw
// that finds its program does not build a key object or copy the words.
internal readonly ref struct ProgramKeyProbe(ShaderStage stage, ulong hash, uint userDataCount, uint codeSize,
    ulong continuationAddressOffset, ReadOnlySpan<uint> staticState)
{
    public readonly ShaderStage Stage = stage;
    public readonly ulong Hash = hash;
    public readonly uint UserDataCount = userDataCount;
    public readonly uint CodeSize = codeSize;
    public readonly ulong ContinuationAddressOffset = continuationAddressOffset;
    public readonly ReadOnlySpan<uint> StaticState = staticState;
}

internal sealed class ProgramKeyComparer : IEqualityComparer<ProgramKey>, IAlternateEqualityComparer<ProgramKeyProbe, ProgramKey>
{
    public static readonly ProgramKeyComparer Instance = new();

    public bool Equals(ProgramKey? x, ProgramKey? y) => x is null ? y is null : x.Equals(y);

    public int GetHashCode(ProgramKey key) => key.GetHashCode();

    public bool Equals(ProgramKeyProbe alternate, ProgramKey key) =>
        alternate.Stage == key.Stage && alternate.Hash == key.Hash && alternate.UserDataCount == key.UserDataCount &&
        alternate.CodeSize == key.CodeSize && alternate.ContinuationAddressOffset == key.ContinuationAddressOffset &&
        alternate.StaticState.SequenceEqual(key.StaticState);

    // The same value as ProgramKey.GetHashCode.
    public int GetHashCode(ProgramKeyProbe alternate) =>
        HashCode.Combine(alternate.Stage, alternate.Hash, alternate.UserDataCount, alternate.CodeSize,
            alternate.ContinuationAddressOffset, alternate.StaticState.Length);

    public ProgramKey Create(ProgramKeyProbe alternate) =>
        new(alternate.Stage, alternate.Hash, alternate.UserDataCount, alternate.CodeSize,
            alternate.ContinuationAddressOffset, alternate.StaticState.ToArray());
}

// One compiled module of a program entry for one specialization and push-data start.
internal sealed class ProgramPermutation
{
    public required ShaderResourcePlan Plan { get; init; }
    public required ResourceSpecialization Specialization { get; init; }
    public required ShaderProgramInfo Program { get; init; }
    public required ShaderProgram Handle { get; init; }

    public BindingLayout Bindings => Program.Bindings!;
}

// One decoded program with its resource plan and every permutation compiled from it.
internal sealed class ProgramSourceEntry
{
    // What this program was planned into again, once it had learned device data loads (ShaderProgramCache.CompleteProgram).
    private ProgramSourceEntry? _replannedAs;

    /// <summary>The entry this program goes on with: itself, or what it was planned into again, however often.</summary>
    public ProgramSourceEntry Newest
    {
        get
        {
            var newest = this;
            while (Volatile.Read(ref newest._replannedAs) is { } next)
            {
                newest = next;
            }

            return newest;
        }
    }

    public void ReplaceWith(ProgramSourceEntry replanned) => Volatile.Write(ref _replannedAs, replanned);

    // Replaced once when an indirect image table proves too large to bind (see PreferHeapRecords).
    public required ShaderResourcePlan Plan { get; set; }

    // Plans this program again with heap records by the policy that produced Plan: CreateEntry's, or a link's with its call records.
    public Func<ShaderSource, StageCompileOptions, ShaderResourcePlan>? ReplanWithHeapRecords { get; init; }

    // A heap-record plan of this program gained no heap record: the program is not planned again for it.
    public bool HeapRecordReplanDeclined { get; set; }

    // The image layout of this graphics program's first indexed table (ResourceMaterializer.IndexSampledTables). A draw that
    // needs another layout replans the program to heap records, since every new candidate count would compile a module.
    public ImageSpecialization[]? IndexedImageLayout;
    public required Gen5ShaderProgram Program { get; init; }
    public PreparedComputeProgram? Prepared { get; init; }
    public required bool HasBitwiseExclusiveOr { get; init; }
    public required bool HasShaderCalls { get; init; }

    // Linked with run-time record arguments: one copy of each callee per site (ShaderCallEntryControl.RuntimeArgument), whose
    // addresses the dispatch pushes in this order.
    public bool RuntimeCallRecords { get; init; }
    public ulong[] CallTargets { get; init; } = [];

    // The order of its link among all linked programs: a newer program of a caller replaces an older one as its fallback.
    public long Generation { get; init; }
    public string LibraryIdentity { get; init; } = string.Empty;

    // With RuntimeCallRecords, the hash of the code linked for each of CallTargets, and each site's callees with their code.
    public byte[][] CallTargetCodes { get; init; } = [];
    public Dictionary<uint, UnitedCallee[]>? RuntimeCallees { get; init; }
    public LinkedShaderPrewarm? LinkedPrewarm { get; init; }

    // With RuntimeCallRecords, the permutation whose pipeline was still compiling at this program's last full resolution, with
    // that resolution's stage resources (RuntimePipelineReady polls it with them, as it polls older compiles). Null once it is
    // ready. See SkipPendingPass.
    public (ShaderProgram Handle, ShaderStageResources Stage)? PendingPipeline { get; set; }
    public ConstantFill? ConstantFill { get; init; }
    public BoundedFill? BoundedFill { get; init; }
    public ImageFill? ImageFill { get; init; }
    public HtileMaskShader? HtileMaskShader { get; init; }
    public BoundedCopy? BoundedCopy { get; init; }
    public HtileMaskedFill? HtileMaskedFill { get; init; }
    public bool StoresUniformValues { get; init; }
    public EmbeddedVertexFetchPlan? EmbeddedFetch { get; init; }
    public ShaderVertexInput[] VertexInputs { get; init; } = [];
    // How many device data loads the plan was extracted with, and the registry generation
    // last seen to agree with it (DeviceDataLoads).
    public int DeviceDataLoadCount { get; init; }
    public int DeviceDataGeneration { get; set; }

    private ProgramPermutation[] _permutations = [];

    public IReadOnlyList<ProgramPermutation> Permutations => Volatile.Read(ref _permutations);

    // The permutations as an array: a foreach over the list interface allocates an enumerator, per stage per draw.
    internal ProgramPermutation[] PermutationArray => Volatile.Read(ref _permutations);

    public ProgramPermutation? LastPermutation;

    // The permutations compiled from a replaced plan belong to a layout no draw can use again.
    public void ClearPermutations()
    {
        Volatile.Write(ref _permutations, []);
        Volatile.Write(ref _refusals, []);
    }

    // The permutations the translator refused, with why. Translating again gives the same answer and takes tens of
    // milliseconds, at every draw or dispatch that is left out for it.
    private (ResourceSpecialization Specialization, uint PushDataCursor, string Message)[] _refusals = [];

    public string? FindRefusal(ResourceSpecialization specialization, uint pushDataCursor)
    {
        foreach (var refusal in Volatile.Read(ref _refusals))
        {
            if (refusal.PushDataCursor == pushDataCursor && refusal.Specialization.Equals(specialization))
            {
                return refusal.Message;
            }
        }

        return null;
    }

    public void AddRefusal(ResourceSpecialization specialization, uint pushDataCursor, string message) =>
        Volatile.Write(ref _refusals, [.. _refusals, (specialization, pushDataCursor, message)]);

    public void AddPermutation(ProgramPermutation permutation)
    {
        var current = _permutations;
        var grown = new ProgramPermutation[current.Length + 1];
        current.CopyTo(grown, 0);
        grown[^1] = permutation;
        Volatile.Write(ref _permutations, grown);
    }
}

// The outputs a program's exports to the auxiliary position targets (13 to 15) write, as upstream's
// Gen5SpirvTranslator.ScanAuxPositionOutputs reads them. SharpEmu.Libs references no backend emitter, so the scan runs
// over the shared position-export decoder (MeshAuxiliaryOutputs.DecodePositionExport), which also names the viewport index.
internal readonly record struct AuxiliaryPositionOutputs(bool PointSize, bool Layer, bool Viewport, uint ClipCount, uint CullCount)
{
    // The output storage these take per vertex: output memory packs the clip and the cull distances four to a
    // location, as drivers do.
    public uint VertexLocations => (PointSize ? 1u : 0u) + (ClipCount + 3) / 4 + (CullCount + 3) / 4;
    // The interface locations these take per vertex, which count against the output component limit: each distance array
    // element occupies one location, as the point size does.
    public uint InterfaceLocations => (PointSize ? 1u : 0u) + ClipCount + CullCount;
    // Mesh staging: a primitive takes its layer and viewport index from its provoking vertex, so each vertex keeps
    // that packed word in workgroup memory.
    public uint SharedWordsPerVertex => Layer || Viewport ? 1u : 0u;

    public static AuxiliaryPositionOutputs Scan(Gen5ShaderProgram program, uint control)
    {
        var (pointSize, layer, viewport, clip, cull) = (false, false, false, 0u, 0u);
        foreach (var instruction in program.Instructions)
        {
            if (instruction.Control is not Gen5ExportControl { Target: >= 13 and < 16 } export) continue;
            for (var component = 0u; component < 4; component++)
            {
                if ((export.EnableMask & (1u << (int)component)) == 0) continue;
                var output = MeshAuxiliaryOutputs.DecodePositionExport(control, export.Target - 12, component);
                pointSize |= output.PointSize;
                layer |= output.Layer;
                viewport |= output.Viewport;
                if (output.ClipDistance != uint.MaxValue) clip = Math.Max(clip, output.ClipDistance + 1);
                if (output.CullDistance != uint.MaxValue) cull = Math.Max(cull, output.CullDistance + 1);
            }
        }

        return new(pointSize, layer, viewport, clip, cull);
    }
}

// Programs keyed by identity and static state; each draw materializes its resources and reuses
// the permutation whose specialization and push-data start match, else compiles one more.
internal sealed partial class ShaderProgramCache
{
    private readonly ImageDescriptorTrace _imageDescriptorTrace = new();
    private const uint MaxInstructionScan = 16384;

    private readonly CpuContext _context;
    private readonly Func<ulong, ulong, bool> _isRangeMapped;
    private readonly IGuestGpuBackend _compiler;
    private readonly IShaderPipelineHost _host;
    private readonly System.Collections.Concurrent.ConcurrentDictionary<ProgramKey, ProgramSourceEntry> _programs = new(ProgramKeyComparer.Instance);
    private readonly Dictionary<(ProgramKey Key, string Library), ProgramSourceEntry> _linkedPrograms = new();
    // The pixel stage of a draw that has none but drops pixels of its quads: a program that ends at once.
    internal static readonly ShaderSource EmptyPixel = new(new RegisteredShader(0, 0, sizeof(uint), 0, 0, 0, 0), 0xBF81_0000, [], 0, ShaderStage.Pixel);
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(ulong Hash, uint CodeSize, ulong ContinuationAddressOffset), Gen5ShaderProgram> _decoded = new()
    {
        [(EmptyPixel.Hash, EmptyPixel.CodeSize, 0)] = new(0, [new(0, Gen5ShaderEncoding.Sopp, "SEndpgm", [0xBF81_0000], [], [], null)]),
    };
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(ulong Hash, uint CodeSize, ulong ContinuationAddressOffset), ShaderCodeCapture> _codeCaptures = new();
    private readonly object _gate = new();
    [ThreadStatic]
    private static List<uint>? _threadStaticState;
    private static readonly bool MaterializationCacheEnabled = Environment.GetEnvironmentVariable("SHARPEMU_RESOURCE_CACHE") != "0";

    // Programs whose resource plan was refused, with the device data loads it was planned under: planning
    // one again costs as much as the first time (a scalar graph, its disk cache key, the resource walk)
    // and refuses it the same way, so its dispatches are skipped at once until those loads change.
    private readonly Dictionary<ProgramKey, (string Message, int DeviceDataLoads)> _rejectedPlans = new(ProgramKeyComparer.Instance);

    // A program whose materialization binds 64 or more images is
    // planned again with heap records, once. A large indirect image table is enumerated, read and bound again at every
    // draw or dispatch (a ray tracer's material table thousands of times a frame), while a heap record reads its
    // descriptor at run time through descriptor set 1 and the heap view resolves each record once.
    private static readonly int DefaultHeapRecordTableImages =
        Environment.GetEnvironmentVariable("SHARPEMU_HEAP_RECORD_TABLE_IMAGES") == "0" ? 0 : 64;
    internal int HeapRecordTableImages { get; set; } = DefaultHeapRecordTableImages;
    public static long HeapRecordTableReplans;

    // Linking a program with a large hit-group table and planning it takes seconds (about 3 s for a table of 1,381
    // records), and a game that streams callees rebuilds its tables as it plays. With DeferLinking, TryGetProgram
    // links a new layout on a worker and reports the program as not ready, so its dispatches are skipped as they are
    // while its module compiles; each program links one layout at a time.
    public bool DeferLinking { get; init; }

    // While the newest program of a runtime-record caller compiles and an older ready program serves its dispatches, a
    // dispatch whose resolution selects the permutation still compiling (PendingPermutationServes) polls that compile and,
    // while it still compiles, serves the fallback without the newest program's record ranges and stage resources, which
    // the fallback would discard: it resolves its own. On by default; SHARPEMU_PENDING_PASS_SKIP=0, or any value but 1,
    // turns it off.
    // PendingPassSkips counts the dispatches it served.
    internal bool SkipPendingPass { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_PENDING_PASS_SKIP") is null or "" or "1";
    internal long PendingPassSkips { get; private set; }

    // The pending-pass skip is decided before the newest program's targets, records and linked materialization. When that
    // program has exactly one permutation and it is the one still compiling, every selection serves the fallback: the same
    // selection polls that compile, and a new one cannot compile while the stage's linked module compiles
    // (TryCreateComputePipeline admits one at a time) and is served by the fallback meanwhile. So the compile is polled
    // first, exactly as the late check polls it, and while it still compiles the fallback serves without the
    // materialization the late check would have discarded. A new specialization's translation then starts at the first
    // full resolution after the compile, not before it; what is served is unchanged. SHARPEMU_PENDING_PASS_EARLY=0 leaves
    // the decision to the late check.
    internal bool SkipPendingPassEarly { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_PENDING_PASS_EARLY") != "0";
    internal long PendingPassEarlySkips { get; private set; }

    // Whether a layout starts its push data where BindingLayout.Allocate would start it at this cursor.
    private static bool StartsAt(BindingLayout layout, uint pushDataCursor) => layout.PushDataStartDword == layout.PushStartFor(pushDataCursor);

    // Whether the stage step serves this permutation for the push-data cursor and specialization (it takes the first that does).
    internal static bool Selects(ProgramPermutation candidate, uint pushDataCursor, ResourceSpecialization specialization) =>
        StartsAt(candidate.Bindings, pushDataCursor) && candidate.Specialization.Equals(specialization);

    // SHARPEMU_VERTEX_PUSH_AT_TOP (on by default; =0 turns it off): a graphics pipeline's pixel stage takes the push
    // range first, and its vertex or mesh stage takes the top of the rest (PushData.TopFor), not the place after the
    // pixel stage's data. The vertex module then reads its push data at one place for every pixel stage it is paired
    // with, so one translation and one pre-rasterization part serve every pairing; a stage whose data does not fit
    // beside the pixel stage's uses the shader data block.
    internal static readonly bool VertexPushAtTop = Environment.GetEnvironmentVariable("SHARPEMU_VERTEX_PUSH_AT_TOP") != "0";

    private static bool PushDataAtTop(ShaderStage stage) => VertexPushAtTop && stage is ShaderStage.Vertex or ShaderStage.Mesh;

    // Whether the stage step would select the pending permutation: then it would poll that compile and, while it compiles,
    // serve the caller's fallback. Any other selection, or none, is left to the stage step.
    internal static bool PendingPermutationServes(IReadOnlyList<ProgramPermutation> permutations, ShaderProgram pending,
        uint pushDataCursor, ResourceSpecialization specialization)
    {
        foreach (var candidate in permutations)
        {
            if (Selects(candidate, pushDataCursor, specialization)) return candidate.Handle.Id == pending.Id;
        }

        return false;
    }
    private readonly Dictionary<ulong, ((ProgramKey Key, string Library) LinkedKey, Task<ProgramSourceEntry?> Link)> _pendingLinks = new();

    // Callers whose callees cannot read their records at run time: they link a copy per record.
    private readonly HashSet<ulong> _perRecordCallers = [];

    // A caller linked with run-time call records keeps dispatching the newest of its programs whose pipeline is ready while a
    // newer one links, translates or compiles, with each dispatch's own records: a record whose callee that program lacks
    // returns from its call at once (ShaderCallFaultControl.ReturnPc), so only those hits go unshaded until the newer one is
    // ready, instead of every dispatch of the caller being skipped.
    private readonly Dictionary<ProgramKey, ProgramSourceEntry> _runtimeFallbacks = new(ProgramKeyComparer.Instance);

    // The programs of each runtime-record caller whose pipeline was still compiling when the caller moved on to a newer one;
    // each dispatch of the caller polls them, and one that is ready serves until a newer one is.
    private readonly Dictionary<ProgramKey, List<(ProgramSourceEntry Entry, ShaderProgram Handle, ShaderStageResources Stage)>> _runtimeCompiles =
        new(ProgramKeyComparer.Instance);

    // The callees each runtime-record caller's sites have named so far (ShaderCallLibrary.Unite), and the ones an earlier
    // session kept for it (ShaderCallUnionStore).
    private readonly Dictionary<ProgramKey, Dictionary<uint, Dictionary<ulong, UnitedCallee>>> _calleeUnions =
        new(ProgramKeyComparer.Instance);
    private readonly Dictionary<ProgramKey, Dictionary<uint, Dictionary<ulong, UnitedCallee>>> _keptCallees =
        new(ProgramKeyComparer.Instance);
    private ShaderCallUnionStore? _callUnionStore;

    // The callees each runtime-record caller's calls reach (ShaderCalleeTiers), when the host marks calls; without marks a
    // caller links every callee its tables name.
    private readonly Dictionary<ProgramKey, ShaderCalleeTiers> _calleeTiers = new(ProgramKeyComparer.Instance);
    // The callers whose first calls to callees their program lacked have been logged ([CALLEE_TIERS]).
    private readonly HashSet<ulong> _calleeTierReports = [];

    // The linked programs and the call-linking state above belong to the thread holding this lock. It is taken before _gate
    // and never inside it: a link, a pipeline poll and a fallback's recursion happen under it, a permutation compile does not.
    private readonly object _callGate = new();

    private bool CalleeTiering => _host.CallMarksSupported;

    private const int MaxUnitedCallees = 192;

    private static long _linkGenerations;

    // Starts or polls the compute pipeline of a program for the stage it was prepared with and reports whether it is ready
    // (ShaderPipelineCache.TryCreateComputePipeline).
    public Func<ShaderProgram, ShaderStageResources, ComputeInputInfo, bool>? TryComputePipeline { get; set; }

    // A linked compute program's translation takes up to a second or two, and its module then compiles for minutes while
    // its dispatches are skipped. With DeferLinking the translation runs on a worker too, one at a time per program like
    // its link, so the command stream does not stop for it.
    private readonly Dictionary<ulong, PendingTranslation> _pendingTranslations = new();

    private sealed record DeferredTranslation(SpecializedResourceInfo Resources, BindingLayout Layout, ShaderCompileRequest Request,
        bool Translated, IGuestCompiledShader? Compiled, string Error);

    private sealed record PendingTranslation(ProgramSourceEntry Entry, ShaderResourcePlan Plan, ResourceSpecialization Specialization,
        uint PushDataCursor, Task<DeferredTranslation> Translation);
    // Draws that re-bind unchanged resources reuse the last materialization.
    // SHARPEMU_RESOURCE_CACHE_BYPASS=<hash>[,...] (diagnostic): those programs materialize every draw, the rest use the cache.
    private static readonly HashSet<ulong> CacheBypassed =
        (Environment.GetEnvironmentVariable("SHARPEMU_RESOURCE_CACHE_BYPASS") ?? string.Empty)
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(text => ulong.TryParse(text, System.Globalization.NumberStyles.HexNumber, null, out var hash) ? hash : 0)
            .Where(hash => hash != 0).ToHashSet();

    // A program whose user data holds a pointer into the AMM area materializes every time. One title backs that
    // area piece by piece (thousands of AllocatePaForPrt / UnmapToPrt while it loads) and keeps the tables its dispatches
    // read there; a cache hit validated through the resident-bytes reader handed back a table's previous contents
    // (a garbage storage buffer base and a fatal bind), which the full walk reads correctly.
    // Only in a title that uses AMM: in another the addresses are its own (GuestVaHole moves whole arenas there).
    // SHARPEMU_RESOURCE_CACHE_AMM=1 caches them anyway, for A/B comparisons.
    private static readonly bool CacheAmmTables = Environment.GetEnvironmentVariable("SHARPEMU_RESOURCE_CACHE_AMM") == "1";
    private static long _ammTableBypasses;

    /// <summary>Materializations that skipped the cache for a pointer into the AMM area since the last take (the PERF line).</summary>
    internal static long TakeAmmTableBypasses() => Interlocked.Exchange(ref _ammTableBypasses, 0);

    internal static bool PointsIntoAmmArea(IReadOnlyList<uint> userData)
    {
        if (CacheAmmTables || !SharpEmu.Libs.Ampr.AmprExports.AmmAreaInUse)
        {
            return false;
        }

        for (var index = 0; index + 1 < userData.Count; index++)
        {
            var address = userData[index] | ((ulong)userData[index + 1] << 32);
            if (address >= SharpEmu.Libs.Ampr.AmprExports.AmmAreaStart && address < SharpEmu.Libs.Ampr.AmprExports.AmmMultimapAreaEnd)
            {
                Interlocked.Increment(ref _ammTableBypasses);
                return true;
            }
        }

        return false;
    }

    // The fork resolves draws and dispatches one at a time (ShaderPipelineCache._resolveGate), so one cache serves them all.
    // SHARPEMU_RESOURCE_CACHE=0 materializes every draw, for A/B comparisons.
    // SHARPEMU_RESOURCE_CACHE_KEYS=<n> sets the keys per generation (SHARPEMU_RESOURCE_CACHE_MB the bytes).
    private readonly ResourceMaterializationCache? _materializations =
        !MaterializationCacheEnabled ? null
        : int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_RESOURCE_CACHE_KEYS"), out var keys) && keys > 0 ? new(keys, limitChurn: CacheChurnLimited)
        : new(limitChurn: CacheChurnLimited);

    // The cache's churn limit (ResourceMaterializationCache limitChurn): a key's first sighting is
    // walked without recording and an entry found stale again and again is bypassed for a while, so
    // bindings that come out new on every draw (Ghost of Tsushima's GPU-built draw lists) stop paying
    // for entries no draw uses again. Ghost at the gorge 10.48 -> 10.99 median fps (got-ch-*).
    // SHARPEMU_RESOURCE_CACHE_CHURN=0 keeps every walk recorded and stored.
    private static readonly bool CacheChurnLimited = Environment.GetEnvironmentVariable("SHARPEMU_RESOURCE_CACHE_CHURN") != "0";
    private ulong _nextProgramId;

    private static List<uint> StaticState => _threadStaticState ??= new List<uint>(StageStaticKey.MaxWords);

    public ResourceMaterializationCache? Materializations => _materializations;

    // Bumped whenever a program entry is replaced (a re-plan) or a plan refused: a lookup made before may find another
    // entry now (ShaderPipelineCache's resolve memo).
    private long _contentEpoch;

    internal long ContentEpoch => Interlocked.Read(ref _contentEpoch);

    // Lookups that linked shader calls or ran a runtime fallback, which a resolve memo hit could not repeat.
    private long _linkedLookups;

    internal long LinkedLookups => Interlocked.Read(ref _linkedLookups);

    // A lookup made now logs or traces what it reads, which a resolve memo hit would skip.
    internal bool TracesLookups =>
        _spirvDumpEnabled || ReadLog is not null || Diagnostics.GpuReadTrace.Enabled || SharpEmu.Libs.Gpu.Images.ImageClearTrace.Enabled ||
        RenderTrace.Enabled;

    // The shared tier's gate (ShaderPipelineCache): a memo hit with resolver shards, and a kept dispatch, revalidate
    // outside it, and a snapshot of the materialization cache (not single-threaded: lookups fill and refresh its entries)
    // is revalidated under it. Null for a cache without that tier.
    internal object? MaterializationGate { get; set; }

    private static long _materializationGateTakes;

    internal static long TakeMaterializationGateTakes() => Interlocked.Exchange(ref _materializationGateTakes, 0);

    private bool RevalidateMaterialization(ResourceSnapshot snapshot)
    {
        // A snapshot no cache keeps has no entry to compare: asking for one is not worth the shared tier.
        if (Materializations is not { } materializations || snapshot.Origin is null)
        {
            return false;
        }

        if (MaterializationGate is not { } gate)
        {
            return materializations.Revalidate(snapshot, _readResidentGuestBytes);
        }

        Interlocked.Increment(ref _materializationGateTakes);
        lock (gate)
        {
            return materializations.Revalidate(snapshot, _readResidentGuestBytes);
        }
    }

    // As MaterializingShader names them. Made once: this runs for every kept draw.
    private static readonly string[] StageNames = Enum.GetNames<ShaderStageKind>();

    public bool Revalidate(in ShaderStageResources stage)
    {
        if (stage.Program is null)
        {
            return false;
        }

        using var kept = HLE.GuestMemory.GuestReadContext.EnterKeptStage(StageNames[(int)stage.Program.Stage]);
        var started = MaterializationTally.StartTiming();
        bool? fast;
        try
        {
            fast = ResourceMaterializer.RevalidateFast(stage.Resources);
        }
        catch (ResourceMaterializer.ReadProofMismatchException mismatch)
        {
            throw GpuFatal.VerifyFailed(DescribeMismatch(mismatch));
        }

        var current = fast ?? RevalidateMaterialization(stage.Resources);
        var outcome = current ? MaterializationTally.Outcome.KeptRevalidated
            : fast is not null && ResourceMaterializer.LastRevalidateRefused ? MaterializationTally.Outcome.RevalidateRefused
            : MaterializationTally.Outcome.KeptStale;
        MaterializationTally.Note(outcome, MaterializationTally.ElapsedTicks(started), stage.Resources);
        return current;
    }

    // A read-proof verify mismatch with what the host says of the differing word's address, printed with it.
    private string DescribeMismatch(ResourceMaterializer.ReadProofMismatchException mismatch)
    {
        if (mismatch.Address is not { } address)
        {
            return mismatch.Message;
        }

        var host = $"[SHADER][READ_PROOF] mismatch word 0x{address:X}: {_host.DescribeCleanRead(address)}";
        Console.Error.WriteLine(host);
        return mismatch.Message + " " + host;
    }

    // Revalidate; and with rebuild, a fast stage whose own draw values evaluate to other descriptor words gets the stage
    // a lookup of that draw makes now (ResourceMaterializer.RevalidateOrRebuildFast): the same program, since the
    // specialization that picks its permutation is unchanged, and the snapshot materialized from that one evaluation.
    // The caller has established that everything else the lookup reads is unchanged (ShaderPipelineCache's memo).
    public ResourceMaterializer.FastRevalidation RevalidateOrRebuild(in ShaderStageResources stage, bool rebuild, out ShaderStageResources rebuilt)
    {
        rebuilt = stage;
        if (!rebuild || stage.Program is null)
        {
            return Revalidate(stage) ? ResourceMaterializer.FastRevalidation.Current : ResourceMaterializer.FastRevalidation.Stale;
        }

        using var kept = HLE.GuestMemory.GuestReadContext.EnterKeptStage(StageNames[(int)stage.Program.Stage]);
        var started = MaterializationTally.StartTiming();
        ResourceMaterializer.FastRevalidation fast;
        ResourceSnapshot? snapshot;
        try
        {
            fast = ResourceMaterializer.RevalidateOrRebuildFast(stage.Resources, stage.Program.Specialization, out snapshot);
        }
        catch (ResourceMaterializer.ReadProofMismatchException mismatch)
        {
            throw GpuFatal.VerifyFailed(DescribeMismatch(mismatch));
        }

        if (fast == ResourceMaterializer.FastRevalidation.NotFast)
        {
            // A cached materialization: revalidated as before, never rebuilt here.
            var current = RevalidateMaterialization(stage.Resources);
            MaterializationTally.Note(current ? MaterializationTally.Outcome.KeptRevalidated : MaterializationTally.Outcome.KeptStale,
                MaterializationTally.ElapsedTicks(started), stage.Resources);
            return current ? ResourceMaterializer.FastRevalidation.Current : ResourceMaterializer.FastRevalidation.NotFast;
        }

        var outcome = fast switch
        {
            ResourceMaterializer.FastRevalidation.Current => MaterializationTally.Outcome.KeptRevalidated,
            ResourceMaterializer.FastRevalidation.Rebuilt => ResourceMaterializer.LastFastOutcome,
            _ => ResourceMaterializer.LastRevalidateRefused ? MaterializationTally.Outcome.RevalidateRefused : MaterializationTally.Outcome.KeptStale,
        };
        MaterializationTally.Note(outcome, MaterializationTally.ElapsedTicks(started), snapshot ?? stage.Resources);
        if (fast == ResourceMaterializer.FastRevalidation.Rebuilt)
        {
            rebuilt = stage with { Resources = snapshot! };
        }

        return fast;
    }

    // RevalidateOrRebuild for a draw that differs from the stage's in its user data words, as many as before
    // (ShaderPipelineCache.TryResolveGraphicsDelta): the stage a lookup of that draw makes, or null with the reason.
    // The entry is not asked for what it is waiting to learn: the program cache state is the one the stage was made under.
    internal ShaderStageResources? RebuildFor(in ShaderStageResources stage, uint[] userData, out ResolveDeltaRefusal refusal)
    {
        refusal = ResolveDeltaRefusal.Count;
        using var kept = HLE.GuestMemory.GuestReadContext.EnterKeptStage(StageNames[(int)stage.Program!.Stage]);
        var started = MaterializationTally.StartTiming();
        var fast = ResourceMaterializer.RebuildFast(stage.Resources, stage.Program.Specialization, userData, _bindingWritePending, out var snapshot);
        if (fast != ResourceMaterializer.FastRevalidation.Rebuilt)
        {
            MaterializationTally.Note(ResourceMaterializer.LastRevalidateRefused ? MaterializationTally.Outcome.RevalidateRefused : MaterializationTally.Outcome.KeptStale,
                MaterializationTally.ElapsedTicks(started), stage.Resources);
            refusal = DeltaRefusalOf(fast);
            return null;
        }

        MaterializationTally.Note(ResourceMaterializer.LastFastOutcome, MaterializationTally.ElapsedTicks(started), snapshot!);
        if (ReachesHeapRecords(stage, snapshot!))
        {
            refusal = ResolveDeltaRefusal.HeapRecords;
            return null;
        }

        return stage with { Resources = snapshot! };
    }

    // WantsHeapRecords for a program that was not asked yet, since the stage's snapshot named too few images and this one does not.
    internal bool ReachesHeapRecords(in ShaderStageResources stage, ResourceSnapshot snapshot) =>
        ResourceMaterializer.FastPlanOf(stage.Resources) is { PreferredHeapRecords: false } plan && HeapRecordTableImages > 0 &&
        snapshot.Images.Length >= HeapRecordTableImages && _host.SupportsBindlessHeap &&
        NamedImages(plan, stage.Resources) < HeapRecordTableImages && NamedImages(plan, snapshot) >= HeapRecordTableImages;

    internal static ResolveDeltaRefusal DeltaRefusalOf(ResourceMaterializer.FastRevalidation fast) =>
        fast == ResourceMaterializer.FastRevalidation.NotFast ? ResolveDeltaRefusal.NotFast
        : ResourceMaterializer.LastRebuildRefusal switch
        {
            ResourceMaterializer.RebuildRefusal.Refused => ResolveDeltaRefusal.NotFast,
            ResourceMaterializer.RebuildRefusal.Failed => ResolveDeltaRefusal.Failed,
            ResourceMaterializer.RebuildRefusal.Specialization => ResolveDeltaRefusal.Specialization,
            ResourceMaterializer.RebuildRefusal.NullSlot => ResolveDeltaRefusal.NullSlot,
            _ => ResolveDeltaRefusal.Evaluate,
        };

    // Read once: the draw path asked the environment on every draw and dispatch
    // (~4 % of the Demon's Souls render thread) for a debug dump that is almost never on.
    // A counted loop's record whose texture is of another class than its table's reads as null: the program is not
    // rejected (a strict rejection stops the GPU host). SHARPEMU_LOOP_IMAGE_OFF_CLASS_NULL=0 rejects it again.
    private static readonly bool NullsOffClassLoopRecords =
        Environment.GetEnvironmentVariable("SHARPEMU_LOOP_IMAGE_OFF_CLASS_NULL") != "0";

    private readonly bool _spirvDumpEnabled = string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_DUMP_SPIRV"), "1", StringComparison.Ordinal);

    private readonly GuestWordReader _readGuestWord;
    private readonly GuestWordReadsPreparer? _prepareGuestWordReads;
    private readonly GuestWordReader _readCleanGuestWord;
    private readonly ResidentGuestBytesReader _readResidentGuestBytes;
    private readonly ResidentGuestBytesReader? _prefetchResidentGuestBytes;
    private readonly ResidentGuestBytesComparer? _compareResidentGuestBytes;
    private readonly GuestWordsComparer? _compareGuestWords;
    private readonly Func<bool>? _readsSuperseded;

    // The functions the call tables name, decoded once while their code stays the same.
    private readonly ShaderFunctionCache _functions;

    // Call-library reuse (SHARPEMU_CALL_LIBRARY_REUSE), on by default. Null on a cache made without its initializers.
    private ShaderCallLibraryMemo? _libraryMemo = ShaderCallLibraryMemo.Enabled ? new() : null;

    private static readonly bool PrefetchEnabled = Environment.GetEnvironmentVariable("SHARPEMU_RESOURCE_PREFETCH") != "0";

    // An image or sampler descriptor loaded at an index the host cannot evaluate (a bindless heap entry) reads as a null
    // descriptor, so the draw or dispatch that uses it still runs. SHARPEMU_BINDLESS_NULL=0 skips that work instead; it is
    // read whenever a program is planned.
    private static bool BindlessNullDescriptors => Environment.GetEnvironmentVariable("SHARPEMU_BINDLESS_NULL") != "0";

    // On a host that reads call records at run time (descriptor set 1), a linked program keeps one copy of each callee per
    // call site and reads its records' images and samplers at run time, so tables that gain or lose records, or move their
    // arguments, link to the same program; only a new callee links a new one. SHARPEMU_RUNTIME_CALL_RECORDS=0 links a copy
    // per record instead.
    private static readonly bool RuntimeCallRecordsDisabled = Environment.GetEnvironmentVariable("SHARPEMU_RUNTIME_CALL_RECORDS") == "0";

    private bool RuntimeCallRecords => _host.RuntimeCallRecordsSupported && !RuntimeCallRecordsDisabled;

    public ShaderProgramCache(CpuContext context, IGuestGpuBackend compiler, IShaderPipelineHost host)
    {
        _context = context;
        _isRangeMapped = context.Memory.CanRead;
        _compiler = compiler;
        _host = host;
        _readGuestWord = ReadGuestWord;
        _prepareGuestWordReads = host.PreparesGuestWordReads ? PrepareGuestWordReads : null;
        _levelReader = host as MaterializationProgram.ILevelReader;
        _readCleanGuestWord = ReadCleanGuestWord;
        _readResidentGuestBytes = ReadResidentGuestBytes;
        _prefetchResidentGuestBytes = PrefetchEnabled ? _readResidentGuestBytes : null;
        _compareResidentGuestBytes = ResourceMaterializationCache.InPlaceValidateEnabled ? CompareResidentGuestBytes : null;
        _compareGuestWords = host.ComparesGuestWords ? CompareGuestWords : null;
        _readsSuperseded = host.ComparesGuestWords ? host.ConcurrentReadsSuperseded : null;
        _dataWritePending = host.DataWritePending;
        _bindingWritePending = host.BindingWritePending;
        _functions = new ShaderFunctionCache(_readResidentGuestBytes);
    }

    // Where the preparation running now logs what it reads of guest memory, for a dispatch
    // that may run again without preparing again (ComputeProgramRetry); null logs nothing.
    // Bound to the thread that set it: with resolver shards, other threads read guest words through this cache's readers
    // (a memo hit's revalidation, an unshared rebinding) while the worker logs a retry's reads, and those are not the
    // retry's. With one thread, the log as it always was.
    internal GuestReadLog? ReadLog
    {
        get => _readLog is { } log && _readLogThread == Environment.CurrentManagedThreadId ? log : null;
        set
        {
            _readLogThread = value is null ? 0 : Environment.CurrentManagedThreadId;
            _readLog = value;
        }
    }

    private GuestReadLog? _readLog;
    private int _readLogThread;

    private bool ReadGuestWord(ulong address, out uint word)
    {
        var read = _host.TryReadGuestWord(address, out word);
        ReadLog?.Word(address, read, word);
        return read;
    }

    private bool ReadCleanGuestWord(ulong address, out uint word)
    {
        var read = _host.TryReadCleanGuestWord(address, out word);
        ReadLog?.Word(address, read, word);
        return read;
    }

    private bool ReadResidentGuestBytes(ulong address, Span<byte> destination, bool clean)
    {
        var read = _host.TryReadResidentGuestBytes(address, destination, clean);
        ReadLog?.Bytes(address, read, destination);
        return read;
    }

    // A preparation that logs its reads for a retry (ReadLog) logs the bytes it validates, so it
    // reads them.
    private bool CompareResidentGuestBytes(ReadOnlySpan<ulong> addresses, ReadOnlySpan<int> lengths, ReadOnlySpan<int> offsets,
        ReadOnlySpan<byte> recorded) =>
        ReadLog is null && _host.TryCompareResidentGuestBytes(addresses, lengths, offsets, recorded);

    // A revalidation's proof of its reads (ResourceMaterializer.ReadProofs): refused while lookups log or trace what they
    // read, since a proved evaluation reads nothing word by word.
    private bool CompareGuestWords(ReadOnlySpan<ulong> addresses, ReadOnlySpan<int> lengths, ReadOnlySpan<byte> recorded) =>
        !TracesLookups && _host.TryCompareGuestWords(addresses, lengths, recorded);

    private readonly Func<ulong, bool>? _dataWritePending;
    private readonly Func<ulong, bool>? _bindingWritePending;
    private ResourceRuntimeInputs? _inputs;
    // The shader the reused inputs' image-candidate trace attributes candidates to.
    private ulong _materializingHash;

    private ImageDescriptorNormalizer? ImageNormalizer(IShaderFrontend? frontend)
    {
        if (frontend?.NormalizeImageDescriptor is not { } normalizer)
        {
            return null;
        }

        return frontend.RequiresOrderedImagePreparation
            ? (words, stage, hash, source) => _host.NormalizeImageDescriptor(frontend, words, stage, hash, source)
            : normalizer;
    }

    public int ProgramCount => _programs.Count;

    public IEnumerable<ProgramSourceEntry> Entries
    {
        get
        {
            lock (_callGate)
            {
                return [.. _programs.Values, .. _linkedPrograms.Values];
            }
        }
    }

    private readonly Dictionary<(BindingLayout Layout, Gen5TessellationDomain Domain), (ShaderProgram Vertex, ShaderProgram Control)> _tessellationBridges = [];

    // The fixed-function control stage beside a domain stage, and the vertex stage a tessellated pipeline requires.
    public (ShaderProgram Vertex, ShaderProgram Control) GetTessellationBridge(BindingLayout layout, Gen5TessellationDomain domain)
    {
        if (_tessellationBridges.TryGetValue((layout, domain), out var bridge)) return bridge;
        var shaders = _compiler.CompileTessellationBridge(layout, domain);
        ShaderProgram Create(IGuestCompiledShader shader, ShaderStage stage)
        {
            var id = Interlocked.Increment(ref _nextProgramId);
            return new(id, _host.CreateShaderModule(shader, stage, 0, id));
        }

        bridge = (Create(shaders.Vertex, ShaderStage.Vertex), Create(shaders.Control, ShaderStage.TessellationEvaluation));
        _tessellationBridges.Add((layout, domain), bridge);
        return bridge;
    }

    // The decoded instructions of a program, shared by every static variant of the same code.
    public Gen5ShaderProgram Decode(ShaderSource source)
    {
        var key = (source.Hash, source.CodeSize, source.ContinuationAddressOffset);
        if (_decoded.TryGetValue(key, out var decoded))
        {
            return decoded;
        }

        var program = DecodeCore(source, key);
        _decoded.TryAdd(key, program);
        return program;
    }

    private Gen5ShaderProgram DecodeCore(ShaderSource source, (ulong Hash, uint CodeSize, ulong ContinuationAddressOffset) key)
    {
        using var decodeScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.ProgramDecode);
        var recording = _host.ShaderPrewarm is not null || _host.GraphicsPrewarm is not null || ShaderCorpus.Enabled
            ? new RecordingCpuMemory(_context.Memory)
            : null;
        var context = recording is null ? _context : new CpuContext(recording, _context.TargetGeneration);
        Gen5ShaderProgram program;
        var decoded = source.Registered.Frontend is { } frontend
            ? frontend.TryDecode(context, source.Registered, source.Stage, out program, out var error)
            : Gen5ShaderTranslator.TryDecodeProgram(context, source.Address, out program, out error);
        if (!decoded)
        {
            if (recording is not null && ShaderCorpus.Enabled)
            {
                ShaderCorpus.RecordDecodeFailure(source, CaptureCode(source, recording), error, CorpusHostFlags(null));
            }

            var userData = source.Registered.Frontend is null ? "" : $" user_data=[{string.Join(',', source.UserData.Select(word => word.ToString("X8")))}]";
            throw GpuFatal.Fatal($"The shader program cannot be decoded: stage={source.Label} hash=0x{source.Hash:X16} shader=0x{source.Address:X16} error={error}.{userData}");
        }

        if (recording is not null)
        {
            var capture = CaptureCode(source, recording);
            _codeCaptures[key] = capture;
            if (source.Registered.Frontend is null)
            {
                ReleaseUnusedInstructions(program, capture);
            }
        }

        return program;
    }

    // A program whose code is captured drops its instructions while nobody reads them (Gen5InstructionStore). One with shader
    // calls keeps them: its link plans are kept by the instruction list (ShaderCallLibrary.SitePlans, ShaderCallLibraryMemo).
    internal static void ReleaseUnusedInstructions(Gen5ShaderProgram program, ShaderCodeCapture code)
    {
        if (!program.Instructions.Any(static instruction => instruction.Opcode == "SSwappcB64"))
        {
            program.DecodeAgainWith(() => Gen5ShaderTranslator.TryDecodeProgram(code.CreateContext(), code.Address, out var again, out var error)
                ? again.Instructions
                : throw new InvalidOperationException($"The captured shader program cannot be decoded again: hash=0x{code.Hash:X16} error={error}."));
        }
    }

    private ShaderCodeCapture CaptureCode(ShaderSource source, RecordingCpuMemory recording)
    {
        var external = source.Registered.Frontend;
        return new ShaderCodeCapture
        {
            Hash = source.Hash,
            CodeSize = source.CodeSize,
            Address = source.Address,
            Generation = _context.TargetGeneration,
            Fused = external is null && Gen5ShaderTranslator.TryGetFusedProgramParts(
                _context, source.Address, out var entryHeader, out var continuation, out var continuationHeader)
                ? new FusedCodeParts(entryHeader, continuation, continuationHeader)
                {
                    Descriptor = Gen5ShaderTranslator.TryGetFusedProgramDescriptor(_context, source.Address, out var descriptor)
                        ? descriptor
                        : null,
                }
                : null,
            Ranges = recording.TakeRanges(),
            FrontendDomain = external?.CacheDomain ?? 0,
            FrontendUserData = external is null ? [] : source.Registered.FrontendUserData.ToArray(),
            FrontendContinuationOffset = external is null ? 0 : source.ContinuationAddressOffset,
            FrontendEntryCodeSize = external is not null && source.Registered.IsFused ? source.Registered.CodeSizeBytes : 0,
        };
    }

    // The host answers the request builder reads, kept with a corpus record so a replay builds the same request.
    private ShaderCorpusHostFlags CorpusHostFlags(StageCompileOptions? options) => new()
    {
        GraphicsSubgroupOperations = _host.GraphicsSubgroupOperationsEnabled,
        SharedInt64Atomics = _host.SharedInt64AtomicsEnabled,
        SignedZeroInfNanPreserve = _host.ShaderSignedZeroInfNanPreserveFloat32Supported,
        ClipDistance = _host.ClipDistanceEnabled,
        PerVertexPixelInputs = _host.PerVertexPixelInputsSupported,
        MipStatisticsSubgroupReduction = _host.MipStatisticsSubgroupReduction,
        ExecGuardElision = _host.ExecGuardElisionEnabled,
        ComputeWave64SubgroupNative = _host.ComputeWave64SubgroupNative,
        ComputeRunsOn32LaneSubgroups = options?.ComputeInfo is { } compute && _host.ComputeRunsOn32LaneSubgroups(compute),
        DrawParameters = _host.ShaderDrawParametersSupported,
        RuntimeImageSwizzles = _host.RuntimeImageSwizzlesSupported,
        ComputeImageLimits = _host.ComputeImageDescriptorLimits,
        GraphicsImageLimits = _host.GraphicsImageDescriptorLimits,
        PixelSubgroupArithmetic = _host.PixelSubgroupArithmetic,
        NonUniformSampledImageIndexing = _host.NonUniformSampledImageIndexingEnabled,
        BindlessHeap = _host.SupportsBindlessHeap,
    };

    // What the code bytes held when they failed, and any command-processor write into
    // them: code that is not code yet was read before whatever moves it into place.
    private string DescribeCode(ulong address)
    {
        var bytes = new byte[16];
        var words = _context.Memory.TryRead(address, bytes)
            ? string.Join(' ', Enumerable.Range(0, 4).Select(index =>
                System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(index * 4)).ToString("X8")))
            : "unreadable";
        var writes = GpuCommands.CommandProcessorWriteHistory.Find(address, 0x10000);
        return $" words=[{words}] cp_writes={writes.Count}" +
            string.Concat(writes.TakeLast(3).Select(write =>
                $" [{write.Kind} q={write.QueueId} 0x{write.Address:X}+0x{write.Size:X} deferred={write.Deferred}]"));
    }

    internal (ShaderProgram Handle, ShaderProgramInfo Program) CompilePrewarmStage(ShaderSource source, StageCompileOptions options,
        ResourceSpecialization specialization, uint pushDataCursor)
    {
        var entry = CreateEntry(source, options);
        specialization = ResourceMaterializer.CanonicalPrewarm(entry.Plan, specialization);
        var permutation = CompilePermutation(source, options, entry, specialization, pushDataCursor, KeyFor(source, options),
            sourceWasCached: false, snapshot: null!);
        return (permutation.Handle, permutation.Program);
    }

    // Links a program with shader calls before it returns.
    public ShaderProgram GetOrCompile(ShaderSource source, StageCompileOptions options, ref uint pushDataCursor, out ShaderStageResources stage)
    {
        try
        {
            return GetOrCompileCore(source, options, ref pushDataCursor, out stage, deferLinking: false);
        }
        catch (ShaderProgramRejectedException exception)
        {
            throw GpuFatal.Fatal(exception.Message);
        }
    }

    // False with no rejection while the program's link runs on a worker (DeferLinking).
    public bool TryGetProgram(ShaderSource source, StageCompileOptions options, bool strictShaders,
        ref uint pushDataCursor, out ShaderProgram program, out ShaderStageResources stage, out string rejection)
    {
        rejection = string.Empty;
        try
        {
            program = GetOrCompileCore(source, options, ref pushDataCursor, out stage, DeferLinking);
            return true;
        }
        catch (ShaderProgramPendingException)
        {
            program = default;
            stage = default;
            return false;
        }
        catch (ShaderProgramRejectedException exception)
        {
            if (strictShaders)
            {
                if (_speculative)
                {
                    throw new GpuCommands.SerialResolveRequiredException("speculative strict rejection");
                }

                throw GpuFatal.Fatal(exception.Message);
            }

            program = default;
            stage = default;
            rejection = exception.Message;
            return false;
        }
    }

    private sealed class ShaderProgramRejectedException(string message) : Exception(message);

    private sealed class ShaderProgramPendingException() : Exception("The linked program is still being prepared.");

    // A kept compute program (KeptComputeProgram) hands its entry in again at every dispatch. The entry it was planned into
    // again only went into the table, so the kept one was planned again at each of them, until its identity recheck looked the
    // program up (up to 63 dispatches later): a title whose programs learned loads while it ran made some 400 plans a frame
    // where 100 were due. SHARPEMU_REPLANNED_PROGRAMS_KEPT=0 keeps the old entry again.
    internal static bool KeepsReplannedPrograms { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_REPLANNED_PROGRAMS_KEPT") != "0";

    [ThreadStatic]
    private static ProgramSourceEntry? _lastEntry;

    // A speculative resolve (a compute ticket worker) never raises a fatal, compiles or links: where the command thread would,
    // it asks for the serial resolve instead, so a ticket made from bytes the guest is still writing only costs its refusal.
    [ThreadStatic]
    private static bool _speculative;

    internal static bool SpeculativeResolve
    {
        get => _speculative;
        set => _speculative = value;
    }

    internal static ProgramSourceEntry? LastEntry => _lastEntry;

    // Why a cached entry's program for new user data had to be made under the shared tier (TryCompleteProgramUnshared).
    internal enum UnsharedRefusal
    {
        DeviceData,   // a device data load since the plan was made: it is planned again (CompleteProgram)
        Linked,       // shader calls or run-time call records: linking reads and fills the call caches
        Traced,       // the lookup logs or traces its reads (TracesLookups)
        NotFast,      // the plan materializes through the materialization cache, which only the shared tier uses
        Failed,       // the fast materialization failed: the shared tier reports it
        Permutation,  // no permutation of this specialization yet: translation
        Recheck,      // the periodic identity recheck of a rebound program (ShaderPipelineCache.IdentityRecheckPeriod)
        RecordCounts, // device record counts that cannot be proven for the descriptors: replanned (CompleteProgram)
        HeapRecords,  // the snapshot binds enough images for the plan to be made again with heap records (CompleteProgram)
        Count,
    }

    internal static readonly string[] UnsharedRefusalNames = ["device_data", "linked", "traced", "not_fast", "failed", "permutation", "recheck", "record_counts", "heap_records"];

    // This thread's runtime inputs for unshared lookups, with the cache whose readers they hold. A fast snapshot keeps the
    // inputs object and copies the draw values it was evaluated with (ResourceMaterializer.FastOrigin), as for _inputs.
    [ThreadStatic]
    private static ShaderProgramCache? t_unsharedInputsOwner;
    [ThreadStatic]
    private static ResourceRuntimeInputs? t_unsharedInputs;

    // The entry's program reads its call tables at every use: shader calls this backend links, or runtime call records
    // (calls a backend without linking skips read none).
    internal bool ReadsCallTables(ProgramSourceEntry entry) =>
        (entry.HasShaderCalls && _compiler.LinkedShaderCallsSupported) || entry.RuntimeCallRecords;

    // Whether TryCompleteProgramUnshared can complete the entry's program at all, whatever the user data.
    internal bool CompletesUnshared(ProgramSourceEntry entry) =>
        !ReadsCallTables(entry) &&
        (ResourceMaterializer.CanMaterializeFast(entry.Plan) || ResourceMaterializer.CanMaterializeUncached(entry.Plan));

    // Whether a materialization of the plan binds enough named images for the program to be planned again with heap records.
    private bool WantsHeapRecords(ProgramSourceEntry entry, ShaderResourcePlan plan, ResourceSnapshot snapshot) =>
        HeapRecordTableImages > 0 && snapshot.Images.Length >= HeapRecordTableImages && _host.SupportsBindlessHeap &&
        !plan.PreferredHeapRecords && !entry.HeapRecordReplanDeclined &&
        (NamedImages(plan, snapshot) >= HeapRecordTableImages || HasLargeTable(plan));

    // A compute program whose table has more slots than that goes to heap records at once, however few of them name an image
    // yet. An open-world title's lighting programs select from 256 shadow maps: the first scene had a handful, the second
    // filled the table, and 190 programs of three to four megabytes each, seven seconds a compile, were compiled a second time
    // while the game stood. A smaller table, and a graphics program's, waits until it is full enough: reading the heap costs a
    // draw more than its bindings. SHARPEMU_HEAP_TABLES_AT_ONCE=0 lets the large ones wait as well.
    private bool HasLargeTable(ShaderResourcePlan plan) =>
        HeapTablesAtOnce && plan.Stage == ShaderStage.Compute && plan.LargestIndirectTable > HeapRecordTableImages;

    internal bool HeapTablesAtOnce { get; set; } = Environment.GetEnvironmentVariable("SHARPEMU_HEAP_TABLES_AT_ONCE") != "0";

    // CompleteProgram for a cached entry, off the shared tier: only where it reads nothing that tier owns and fills
    // nothing in it, that is a plan its program materializes, with no shader calls, nothing traced, no replan pending and a
    // permutation of the specialization already made. A plan that is not fast goes around the materialization cache, which
    // is the shared tier's: a materialization of its own is what the cache compares its answers with. Anything else is refused (refusal), and the caller makes the lookup under the
    // shared tier, where CompleteProgram does all of it as before. The same inputs, readers, tally and permutation choice
    // as CompleteProgram; the inputs object is this thread's own instead of the shared one.
    // kept: whether the stage may be revalidated later, for which its materialization records a read proof.
    internal bool TryCompleteProgramUnshared(ProgramSourceEntry entry, ShaderSource source, StageCompileOptions options, ref uint pushDataCursor,
        out ShaderProgram program, out ShaderStageResources stage, out UnsharedRefusal refusal, bool kept = true)
    {
        program = default;
        stage = default;
        refusal = UnsharedRefusal.Count;
        if (_dataWritePending is not null && entry.DeviceDataGeneration != DeviceDataLoads.Generation)
        {
            refusal = UnsharedRefusal.DeviceData;
            return false;
        }

        if (ReadsCallTables(entry))
        {
            refusal = UnsharedRefusal.Linked;
            return false;
        }

        if (TracesLookups)
        {
            refusal = UnsharedRefusal.Traced;
            return false;
        }

        // One read of the plan: a concurrent heap-record replan replaces entry.Plan, and the permutation must come from
        // the plan that materialized this snapshot.
        var plan = entry.Plan;
        var fast = ResourceMaterializer.CanMaterializeFast(plan);
        if (!fast && !ResourceMaterializer.CanMaterializeUncached(plan))
        {
            refusal = UnsharedRefusal.NotFast;
            return false;
        }

        if (!ReferenceEquals(t_unsharedInputsOwner, this) || t_unsharedInputs is null)
        {
            t_unsharedInputsOwner = this;
            t_unsharedInputs = new ResourceRuntimeInputs
            {
                ReadMemory = _readGuestWord,
                PrepareWordReads = _prepareGuestWordReads,
                ReadCleanMemory = _readCleanGuestWord,
                TraceImageCandidate = null,
                ReadResidentMemory = _prefetchResidentGuestBytes,
                CompareResidentMemory = _compareResidentGuestBytes,
                CompareGuestWords = _compareGuestWords,
                ReadsSuperseded = _readsSuperseded,
                DataWritePending = _dataWritePending,
                NullsOffClassLoopRecords = NullsOffClassLoopRecords,
                IsRangeMapped = _isRangeMapped,
            };
        }

        var inputs = t_unsharedInputs;
        inputs.UserData = source.UserData;
        inputs.ShaderBase = source.Address;
        inputs.ComputeState = ComputeStateOf(source, options);
        if (plan.DeviceRecordCounts is { } counts && !counts.SupportsDescriptors(plan, inputs))
        {
            // CompleteProgram plans the program again without device record counts, under the shared tier.
            refusal = UnsharedRefusal.RecordCounts;
            return false;
        }

        ResourceSnapshot snapshot = null!;
        ResourceSpecialization specialization = null!;
        MaterializingShader.Set(source.Hash, source.Stage);
        bool materialized;
        MaterializationTally.Outcome outcome;
        long started;
        using (RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.ResourceMaterialization))
        {
            started = MaterializationTally.StartTiming();
            _host.BeginGuestWordReads();
            try
            {
                if (_bindingWritePending is not null) DeviceBindingPlan.LearnPending(plan, inputs, _bindingWritePending);
                if (fast)
                {
                    materialized = ResourceMaterializer.MaterializeFast(plan, inputs, ref snapshot, ref specialization, kept, out _);
                    outcome = ResourceMaterializer.LastFastOutcome;
                }
                else
                {
                    materialized = ResourceMaterializer.MaterializeUnkept(plan, inputs, ref snapshot, ref specialization, out _);
                    outcome = MaterializationTally.Outcome.Full;
                }
            }
            catch (ResourcePlanException) when (!fast)
            {
                // The shared tier makes the lookup again and reports it as it always has.
                materialized = false;
                outcome = MaterializationTally.Outcome.Failed;
            }
            finally
            {
                _host.EndGuestWordReads();
                MaterializingShader.Hash = 0;
            }
        }

        if (!materialized)
        {
            refusal = UnsharedRefusal.Failed;
            return false;
        }

        if (WantsHeapRecords(entry, plan, snapshot))
        {
            refusal = UnsharedRefusal.HeapRecords;
            return false;
        }

        snapshot = snapshot.WithUserData(source.UserData);
        var permutation = Volatile.Read(ref entry.LastPermutation) is { } last && ReferenceEquals(last.Plan, plan) &&
            ReferenceEquals(last.Specialization, specialization) && StartsAt(last.Bindings, pushDataCursor)
            ? last
            : FindPermutation(entry, plan, specialization, pushDataCursor, snapshot);
        if (permutation is null)
        {
            refusal = UnsharedRefusal.Permutation;
            return false;
        }

        MaterializationTally.Note(outcome, MaterializationTally.ElapsedTicks(started), snapshot);
        _lastEntry = entry;
        if (ReferenceEquals(permutation.Specialization, specialization))
        {
            Volatile.Write(ref entry.LastPermutation, permutation);
        }

        stage = CreateStageResources(permutation.Program, snapshot, source, options, [], [], null, null);
        permutation.Bindings.AdvancePushData(ref pushDataCursor);
        program = permutation.Handle;
        return true;
    }

    internal bool TryGetProgramForEntry(ProgramSourceEntry entry, ShaderSource source, StageCompileOptions options, bool strictShaders,
        ref uint pushDataCursor, out ShaderProgram program, out ShaderStageResources stage, out string rejection)
    {
        rejection = string.Empty;
        try
        {
            program = CompleteProgram(entry, sourceWasCached: true, key: null, source, options, ref pushDataCursor, out stage, DeferLinking);
            return true;
        }
        catch (ShaderProgramPendingException)
        {
            program = default;
            stage = default;
            return false;
        }
        catch (ShaderProgramRejectedException exception)
        {
            if (strictShaders)
            {
                if (_speculative)
                {
                    throw new GpuCommands.SerialResolveRequiredException("speculative strict rejection");
                }

                throw GpuFatal.Fatal(exception.Message);
            }

            program = default;
            stage = default;
            rejection = exception.Message;
            return false;
        }
    }

    // A draw or dispatch never skips because its program's link or translation still runs on a worker (DeferLinking): it
    // waits for that work with the guest clock held and resolves again, as if it translated and linked it in the
    // dispatch path. A runtime-record caller with an older ready program is served by it without a wait (the cache
    // reports such a caller ready with its fallback), and a refused program keeps its rejection. A speculative resolve
    // never waits: it never links (SerialResolveRequiredException) and its refusals are not pending work.
    public bool TryGetProgramForOperation(ShaderSource source, StageCompileOptions options, bool strictShaders,
        ref uint pushDataCursor, out ShaderProgram program, out ShaderStageResources stage, out string rejection)
    {
        var cursor = pushDataCursor;
        var idleRetries = 0;
        for (var attempt = 0; ; attempt++)
        {
            if (TryGetProgram(source, options, strictShaders, ref pushDataCursor, out program, out stage, out rejection))
                return true;
            if (rejection.Length != 0 || attempt == MaxPendingAttempts || !WaitOrRetry(source, ref idleRetries))
                return false;
            pushDataCursor = cursor;
        }
    }

    internal bool TryGetProgramForEntryForOperation(ProgramSourceEntry entry, ShaderSource source, StageCompileOptions options,
        bool strictShaders, ref uint pushDataCursor, out ShaderProgram program, out ShaderStageResources stage, out string rejection)
    {
        var cursor = pushDataCursor;
        var idleRetries = 0;
        for (var attempt = 0; ; attempt++)
        {
            if (TryGetProgramForEntry(entry, source, options, strictShaders, ref pushDataCursor, out program, out stage, out rejection))
                return true;
            if (rejection.Length != 0 || attempt == MaxPendingAttempts || !WaitOrRetry(source, ref idleRetries))
                return false;
            pushDataCursor = cursor;
        }
    }

    // A link resolves into a translation, and a caller refused run-time records links a copy per record: a few rounds.
    private const int MaxPendingAttempts = 8;

    // Waits for the worker's link or translation of this program. Without one, only a caller that was just refused run-time
    // records resolves once more: it reported pending before starting its link of a copy per record, which the next resolve
    // starts and the loop then waits for. Any other pending program without work (a runtime-record caller whose newest
    // module still compiles and whose ready program cannot serve this operation) is skipped as before. False for a
    // speculative resolve.
    private bool WaitOrRetry(ShaderSource source, ref int idleRetries)
    {
        if (_speculative)
            return false;
        if (WaitForPendingWork(source))
            return true;
        bool relinks;
        lock (_callGate)
        {
            relinks = _perRecordCallers.Contains(source.Hash);
        }

        return relinks && ++idleRetries == 1;
    }

    // The wait cannot deadlock, because the work it waits for never waits for this thread:
    // - Locks: this thread holds none of this cache's locks while it waits. A pending resolve leaves _callGate and _gate as
    //   its exception unwinds; the link is read under _callGate and the translation under _gate (the locks that guard
    //   them), and both are waited on outside the locks.
    // - The worker runs on HostWorkScheduler.Shared and uses only what was captured before it started. A link takes the caller,
    //   its callee library and the library's code, which this thread read before the link started. A translation takes
    //   the plan, the specialization and the compile request, generates SPIR-V and uses the translation disk cache, which
    //   holds no lock across a translation (a join waits only for another translation of the same key). Neither reads
    //   guest memory or needs command-thread, render-thread or guest-thread work, and neither takes a lock a caller of
    //   this cache can hold.
    // - The guest clock: only guest audio outputs block while it is held (GuestClockHold.WaitWhilePaused), and the
    //   worker never does.
    // - Task.WaitAny neither runs the task inline on this thread nor throws for a failed task. The scheduler has more
    //   threads than any of its users takes, and the only wait inside a job is for another one that runs, so the worker
    //   always gets a thread.
    private bool WaitForPendingWork(ShaderSource source) => WaitForPendingWork(source, Timeout.Infinite);

    // The same wait for at most boundMilliseconds (Timeout.Infinite: unbounded). The pipeline cache holds a dispatch through
    // this form (ShaderPipelineCache.HoldPendingPreparation, bounded by SHARPEMU_LINKED_COMPILE_WAIT_MS): with the guest clock
    // held and the wait counted, as an operation lookup waits. True when there was work to wait for, finished or not.
    internal bool WaitForPendingWork(ShaderSource source, int boundMilliseconds)
    {
        Task? work = null;
        lock (_callGate)
        {
            if (_pendingLinks.TryGetValue(source.Hash, out var link))
                work = link.Link;
        }

        if (work is null)
        {
            lock (_gate)
            {
                if (_pendingTranslations.TryGetValue(source.Hash, out var translation))
                    work = translation.Translation;
            }
        }

        if (work is null)
            return false;
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        // The dispatch waits for the worker's link or translation as it waits for a pipeline compile (HostCompileStall).
        using (GuestClockHold.Scope.Begin())
        using (HostCompileStall.Shared.Begin())
        {
            // A failed link or translation is reported by the next resolve, as it is without the wait. On the window's
            // thread the window keeps reading its messages meanwhile. Timeout.Infinite is Timeout.InfiniteTimeSpan here.
            _ = HostWindowPump.Wait(work, TimeSpan.FromMilliseconds(boundMilliseconds));
        }

        var waited = System.Diagnostics.Stopwatch.GetTimestamp() - started;
        UnavailableProgramTally.NoteWait(source.Stage, source.Hash, waited);
        return true;
    }

    // With runtimeFallback, the caller's dispatch runs that ready program of it (see _runtimeFallbacks). With preparation, it
    // continues from the caller's own preparation (CallDispatchPreparation) instead of redoing it.
    private ShaderProgram GetOrCompileCore(ShaderSource source, StageCompileOptions options, ref uint pushDataCursor, out ShaderStageResources stage,
        bool deferLinking, ProgramSourceEntry? runtimeFallback = null, CallDispatchPreparation? preparation = null)
    {
        var key = preparation?.Key;
        var entry = preparation?.Entry;
        if (preparation is null)
        {
            using (RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.ProgramCacheLookup))
            {
                entry = FindEntry(source, options, out key);
            }
        }

        var sourceWasCached = entry is not null;
        if (RenderTrace.Enabled && RenderTrace.Pipeline())
        {
            RenderTrace.Write($"ProgramCache lookup stage={source.Label} hash=0x{source.Hash:X16} cached={entry is not null} permutations={entry?.Permutations.Count ?? 0}");
        }

        if (entry is null)
        {
            // The stream waits while its program is planned: the guest clock stands still, and the draw waits as it waits
            // for a pipeline compile.
            using var clockHold = _speculative ? default : GuestClockHold.Scope.Begin();
            using var stall = _speculative ? default : HostCompileStall.Shared.Begin();
            lock (_gate)
            {
                entry = FindEntry(source, options, out key);
                sourceWasCached = entry is not null;
                if (entry is null)
                {
                    var deviceDataLoads = DeviceDataLoads.CountFor(source.Hash);
                    try
                    {
                        entry = CreateEntry(source, options.Detached());
                    }
                    catch (ShaderProgramRejectedException exception)
                    {
                        BuildStaticState(source.Stage, options);
                        _rejectedPlans[BuildProgramKey(source)] = (exception.Message, deviceDataLoads);
                        Interlocked.Increment(ref _contentEpoch);
                        throw;
                    }

                    BuildStaticState(source.Stage, options);
                    key = BuildProgramKey(source);
                    _programs.TryAdd(key, entry);
                    ShaderCacheCounters.CountProgram();
                }
            }
        }

        return CompleteProgram(entry, sourceWasCached, key, source, options, ref pushDataCursor, out stage, deferLinking, runtimeFallback, preparation);
    }

    // The program of this source and static state, else null; a plan refused under the device data loads that hold now
    // is refused again at once.
    private ProgramSourceEntry? FindEntry(ShaderSource source, StageCompileOptions options, out ProgramKey? key)
    {
        BuildStaticState(source.Stage, options);
        var probe = new ProgramKeyProbe(source.Stage, source.Hash, (uint)source.UserData.Length, source.CodeSize,
            source.ContinuationAddressOffset, CollectionsMarshal.AsSpan(StaticState));
        if (_programs.GetAlternateLookup<ProgramKeyProbe>().TryGetValue(probe, out var found, out var entry))
        {
            key = found;
            return entry;
        }

        key = null;
        if (_rejectedPlans.Count != 0 &&
            _rejectedPlans.GetAlternateLookup<ProgramKeyProbe>().TryGetValue(probe, out var rejected) &&
            rejected.DeviceDataLoads == DeviceDataLoads.CountFor(source.Hash))
        {
            throw new ShaderProgramRejectedException(rejected.Message);
        }

        return null;
    }

    private ShaderProgram CompleteProgram(ProgramSourceEntry entry, bool sourceWasCached, ProgramKey? key, ShaderSource source, StageCompileOptions options,
        ref uint pushDataCursor, out ShaderStageResources stage, bool deferLinking, ProgramSourceEntry? runtimeFallback = null,
        CallDispatchPreparation? preparation = null, bool replanRetry = false)
    {
        if (KeepsReplannedPrograms)
        {
            entry = entry.Newest;
        }

        if (_dataWritePending is not null && entry.DeviceDataGeneration != DeviceDataLoads.Generation)
        {
            // An earlier bind learned that the GPU writes data words this plan flattened: the
            // program is planned again with them left to the device, and compiles fresh
            // permutations under new ids. Recorded work keeps the pipelines it already holds.
            var generation = DeviceDataLoads.Generation;
            if (DeviceDataLoads.CountFor(source.Hash) != entry.DeviceDataLoadCount)
            {
                ProgramSourceEntry? replanned = null;
                try
                {
                    replanned = CreateEntry(source, options.Detached());
                }
                catch (ShaderProgramRejectedException)
                {
                    // The flattened plan stays; it only costs the wait it always did.
                }

                if (replanned is not null)
                {
                    entry.ReplaceWith(replanned);
                    entry = replanned;
                    BuildStaticState(source.Stage, options);
                    key = BuildProgramKey(source);
                    _programs[key] = entry;
                    Interlocked.Increment(ref _contentEpoch);
                    DeviceDataLoads.CountReplan();
                }
            }

            entry.DeviceDataGeneration = generation;
        }

        // The entry a replan retry materializes again (canRetryReplan below).
        var sourceEntry = entry;
        if (runtimeFallback is null)
        {
            _lastEntry = entry;
        }

        // One inputs object refilled per lookup: the materialization reads it during the call
        // and keeps nothing of it (a miss copies what its entry needs). Lookups run one at a time
        // (ShaderPipelineCache._resolveGate); an unshared lookup uses its thread's own (TryCompleteProgramUnshared).
        var inputs = _inputs ??= new ResourceRuntimeInputs
        {
            ReadMemory = _readGuestWord,
            PrepareWordReads = _prepareGuestWordReads,
            ReadCleanMemory = _readCleanGuestWord,
            TraceImageCandidate = SharpEmu.Libs.Gpu.Images.ImageClearTrace.Enabled
                ? (descriptorSource, candidateKey, heap, address, words) =>
                    _imageDescriptorTrace.RecordCandidate(_materializingHash, descriptorSource, candidateKey, heap, address, words.Span)
                : null,
            ReadResidentMemory = _prefetchResidentGuestBytes,
            CompareResidentMemory = _compareResidentGuestBytes,
            CompareGuestWords = _compareGuestWords,
            ReadsSuperseded = _readsSuperseded,
            DataWritePending = _dataWritePending,
            NullsOffClassLoopRecords = NullsOffClassLoopRecords,
            IsRangeMapped = _isRangeMapped,
        };
        _materializingHash = source.Hash;
        var callPreparation = preparation;
        if (preparation is { } prepared)
        {
            // A ready fallback continues from its caller's preparation (CallDispatchPreparation): the same inputs.
            inputs = prepared.Inputs;
        }
        else
        {
            inputs.UserData = source.UserData;
            inputs.ShaderBase = source.Address;
            inputs.ComputeState = ComputeStateOf(source, options);
        }

        // The plan this lookup materializes with; a heap-record replan below replaces it (and entry.Plan) once.
        var materializedPlan = entry.Plan;
        if (materializedPlan.DeviceRecordCounts is { } counts && !counts.SupportsDescriptors(materializedPlan, inputs))
        {
            if (_speculative)
            {
                throw new GpuCommands.SerialResolveRequiredException("speculative device record fallback");
            }

            // The plan's GPU-loaded record counts cannot be proven for these descriptors: the program planned without them.
            var handle = GetOrCompileCore(source, options.WithoutDeviceRecordCounts(), ref pushDataCursor, out stage, deferLinking);
            if (runtimeFallback is null)
            {
                _lastEntry = entry;
            }

            return handle;
        }

        // A speculative resolve (a ticket worker) leaves every program with calls to the command thread.
        if (entry.HasShaderCalls && _speculative)
        {
            throw new GpuCommands.SerialResolveRequiredException("speculative shader calls");
        }

        // A backend that cannot link compiles the caller alone, as every backend did before
        // linking existed: its S_SWAPPC_B64 calls are skipped rather than the program refused.
        var hasShaderCalls = entry.HasShaderCalls && _compiler.LinkedShaderCallsSupported;
        if (hasShaderCalls || entry.RuntimeCallRecords || runtimeFallback is not null)
        {
            Interlocked.Increment(ref _linkedLookups);
        }

        // Both are assigned by the materialization that follows; a failed one throws.
        ResourceSnapshot snapshot = preparation?.Snapshot!;
        ResourceSpecialization specialization = preparation?.Specialization!;
        var captureIndirectImageFailure = _spirvDumpEnabled ? ShaderPermutationDump.CreateFailureCapture(source) : null;
        if (Diagnostics.GpuReadTrace.Enabled)
        {
            Diagnostics.GpuReadTrace.CurrentShader = source.Hash;
            Diagnostics.GpuReadTrace.CurrentStage = source.Label;
        }

        MaterializingShader.Set(source.Hash, source.Stage);
        if (preparation is null)
        {
            using (RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.ResourceMaterialization))
            {
                // Failure capture needs the full walk, so a dump run bypasses the cache.
                ResourceMaterializationFailure materializationFailure;
                var started = MaterializationTally.StartTiming();
                bool materialized;
                MaterializationTally.Outcome outcome;
                _host.BeginGuestWordReads();
                try
                {
                    if (_bindingWritePending is not null) DeviceBindingPlan.LearnPending(materializedPlan, inputs, _bindingWritePending);
                    if (captureIndirectImageFailure is null && ResourceMaterializer.CanMaterializeFast(materializedPlan))
                    {
                        materialized = ResourceMaterializer.MaterializeFast(materializedPlan, inputs, ref snapshot, ref specialization, out materializationFailure);
                        outcome = ResourceMaterializer.LastFastOutcome;
                    }
                    else if (_materializations is { } materializations && captureIndirectImageFailure is null &&
                        !CacheBypassed.Contains(materializedPlan.Hash) && !PointsIntoAmmArea(inputs.UserData))
                    {
                        materialized = materializations.Materialize(materializedPlan, inputs, _readResidentGuestBytes, ref snapshot, ref specialization,
                            out materializationFailure);
                        outcome = MaterializationTally.FromCache(materializations.LastOutcome);
                    }
                    else
                    {
                        materialized = ResourceMaterializer.Materialize(materializedPlan, inputs, ref snapshot, ref specialization, out materializationFailure,
                            captureIndirectImageFailure);
                        outcome = MaterializationTally.Outcome.Full;
                    }

                    if (!materialized &&
                        (materializationFailure is ResourceMaterializationFailure.IncompatibleImageCandidates or ResourceMaterializationFailure.ImageCapacityExceeded
                            or ResourceMaterializationFailure.OversizedImageTable ||
                         materializedPlan.IndirectImages.Count != 0) &&
                        PreferHeapRecords(source, options, entry,
                            materializationFailure is ResourceMaterializationFailure.IncompatibleImageCandidates or ResourceMaterializationFailure.ImageCapacityExceeded
                                or ResourceMaterializationFailure.OversizedImageTable
                                ? "its image table selects more images than a draw can bind"
                                : "its image table cannot be enumerated on the host"))
                    {
                        // The table binds every image it can select, and this one either exceeds what a draw may bind or
                        // probes past the guest's mapped records. The heap records of the new plan read their descriptors
                        // at run time instead.
                        outcome = MaterializationTally.Outcome.Full;
                        materialized = ResourceMaterializer.Materialize(materializedPlan = entry.Plan, inputs, ref snapshot, ref specialization,
                            out materializationFailure, captureIndirectImageFailure);
                    }

                    if (!materialized && materializationFailure is ResourceMaterializationFailure.IncompatibleImageCandidates
                            or ResourceMaterializationFailure.OversizedImageTable &&
                        !entry.Plan.NullIncompatibleImageCandidates)
                    {
                        // No heap record serves the table, and an image of another kind cannot share its binding. That image
                        // reads as null, as main read a candidate it could not use, so the operation still runs instead of
                        // being skipped every time the table selects it.
                        Console.Error.WriteLine(
                            $"[GPU][INFO] Shader reads the images of another kind in its image table as null: stage={source.Label} " +
                            $"hash=0x{source.Hash:X16} shader=0x{source.Address:X16}.");
                        materializedPlan = entry.Plan;
                        materializedPlan.NullIncompatibleImageCandidates = true;
                        outcome = MaterializationTally.Outcome.Full;
                        materialized = ResourceMaterializer.Materialize(materializedPlan, inputs, ref snapshot, ref specialization, out materializationFailure,
                            captureIndirectImageFailure);
                    }

                    if (materialized && WantsHeapRecords(entry, entry.Plan, snapshot) &&
                        PreferHeapRecords(source, options, entry, $"its image tables bind {snapshot.Images.Length} images at every use"))
                    {
                        Interlocked.Increment(ref HeapRecordTableReplans);
                        outcome = MaterializationTally.Outcome.Full;
                        materialized = ResourceMaterializer.Materialize(materializedPlan = entry.Plan, inputs, ref snapshot, ref specialization,
                            out materializationFailure, captureIndirectImageFailure);
                    }

                    if (materialized && source.Stage != ShaderStage.Compute && snapshot.CompactImageSpecialization is not null &&
                        !entry.Plan.PreferredHeapRecords && !entry.HeapRecordReplanDeclined && IndexedLayoutChanged(entry, specialization) &&
                        PreferHeapRecords(source, options, entry, "its image table layout changes between draws"))
                    {
                        outcome = MaterializationTally.Outcome.Full;
                        materialized = ResourceMaterializer.Materialize(materializedPlan = entry.Plan, inputs, ref snapshot, ref specialization,
                            out materializationFailure, captureIndirectImageFailure);
                    }
                }
                finally
                {
                    _host.EndGuestWordReads();
                }

                MaterializationTally.Note(materialized ? outcome : MaterializationTally.Outcome.Failed,
                    MaterializationTally.ElapsedTicks(started), materialized ? snapshot : null);
                if (!materialized)
                {
                    if (_speculative)
                    {
                        throw new GpuCommands.SerialResolveRequiredException("speculative materialization failure");
                    }

                    // Keep the draw's pointer inputs with the failure. A later draw or a
                    // shader dump made at compilation may carry entirely different user data.
                    Console.Error.WriteLine($"[GPU][RESOURCE_FAILURE_INPUTS] stage={source.Label} hash=0x{source.Hash:X16} " +
                        $"shader=0x{source.Address:X16} code_bytes={source.CodeSize} user_data_base={source.UserDataBase} " +
                        $"user_data=[{string.Join(",", source.UserData.Select(word => $"{word:X8}"))}]");
                    if (GpuCommands.GpuResourceOrigin.Enabled)
                        GpuCommands.GpuResourceOrigin.ReportFailure(source, _host.TryReadResidentGuestBytes, Console.Error);
                    if (materializationFailure == ResourceMaterializationFailure.Other)
                        ReportRefusedReads(materializedPlan, inputs, source);
                    var message = $"The shader resources could not be materialized: stage={source.Label} hash=0x{source.Hash:X16} shader=0x{source.Address:X16} reason={materializationFailure} trail={ResourceMaterializer.FailureTrail()}.";
                    if (materializationFailure is ResourceMaterializationFailure.IncompatibleImageCandidates or ResourceMaterializationFailure.ImageCapacityExceeded
                        or ResourceMaterializationFailure.OversizedImageTable)
                        throw new ShaderProgramRejectedException(message);
                    throw GpuFatal.Fatal(message);
                }
            }
        }
        else
        {
            CallDispatchReuses++;
        }

        // A cached materialization is shared with draws that differ in user-data words its
        // plan never reads, so the words the binding layout hands the shader come from here.
        snapshot = snapshot.WithUserData(source.UserData);

        ulong[] callArguments = [];
        ulong[] callTargets = [];
        (ulong Target, ulong Argument)[]? callRecords = null;
        DeviceAddressRange[]? callRecordRanges = null;
        if (hasShaderCalls)
        {
            ShaderResourcePlan? failedLinkedPlan = null;
            var captureLinkedImages = CompiledShaderDump.ShouldWrite(source.Address, source.Hash);
            var programKey = key ??= KeyFor(source, options);
            lock (_callGate)
            {
                try
                {
                    var caller = entry.Program with { Address = source.Address };
                    // Tables and function code are read like the caller's code: a stale image over reused memory must not hide them.
                    var runtimeRecords = runtimeFallback is not null || (RuntimeCallRecords && !_perRecordCallers.Contains(source.Hash));
                    var library = preparation?.Library ?? (_libraryMemo is { } readMemo
                        ? readMemo.Read(caller, entry.Plan.Memory, snapshot, _readGuestWord, _functions, runtimeRecords, source.UserDataBase,
                            _readResidentGuestBytes)
                        : ShaderCallLibrary.Read(caller, entry.Plan.Memory, snapshot, _readGuestWord, _functions, runtimeRecords,
                            source.UserDataBase, _readResidentGuestBytes));
                    if (runtimeRecords && preparation is null)
                    {
                        if (!_calleeUnions.TryGetValue(programKey, out var union))
                        {
                            var kept = (_callUnionStore ??= ShaderCallUnionStore.Open(_host.LinkedProgramCacheDirectory)).Load(programKey.Stage, programKey.Hash);
                            _keptCallees.Add(programKey, kept);
                            union = kept.ToDictionary(static site => site.Key, static site => new Dictionary<ulong, UnitedCallee>(site.Value));
                            _calleeUnions.Add(programKey, union);
                            if (CalleeTiering)
                            {
                                _calleeTiers.Add(programKey, new ShaderCalleeTiers(kept));
                            }
                        }

                        bool unionChanged;
                        try
                        {
                            library = _libraryMemo is { } uniteMemo
                                ? uniteMemo.Unite(library, caller.Address, union, MaxUnitedCallees, out unionChanged)
                                : library.Unite(caller.Address, union, MaxUnitedCallees, out unionChanged);
                        }
                        catch
                        {
                            // A failed unite may have changed the union, so no earlier scan of it stands.
                            if (_calleeTiers.TryGetValue(programKey, out var failedTiers)) failedTiers.NoteUnionChanged();
                            throw;
                        }

                        if (unionChanged && _calleeTiers.TryGetValue(programKey, out var changedTiers)) changedTiers.NoteUnionChanged();
                        if (runtimeFallback is null && ReuseCallDispatch && captureIndirectImageFailure is null && !captureLinkedImages)
                        {
                            callPreparation = new(programKey, entry, inputs, snapshot, specialization, library);
                        }

                        if (_calleeTiers.TryGetValue(programKey, out var tiers))
                        {
                            if (runtimeFallback is null)
                            {
                                if (tiers.Observe(library, programKey.Hash, _host) != 0 && _calleeTierReports.Add(programKey.Hash))
                                {
                                    // Diagnostic only: until the program that holds them is ready, these calls keep returning
                                    // at once (call marks) and the caller's dispatches run without the callees' effects.
                                    Console.Error.WriteLine($"[GPU][INFO][CALLEE_TIERS] stage={source.Label} hash=0x{programKey.Hash:X16}: " +
                                        $"calls reached {tiers.Called} callee(s) the caller's linked program lacks; they returned at once " +
                                        "and the caller is linked again with them once its calls settle. Logged once per caller.");
                                }

                                var chosen = tiers.Choose(union, FallbackGeneration(programKey), _host.CallMarkSnapshots);
                                library = _libraryMemo is { } chosenMemo
                                    ? chosenMemo.WithSiteCallees(library, caller.Address, chosen)
                                    : library.WithSiteCallees(caller.Address, chosen);
                            }
                        }
                        else if (runtimeFallback is null && !_runtimeFallbacks.ContainsKey(programKey))
                        {
                            // A caller with no ready program first links the callees an earlier session kept for it, whose pipeline
                            // the linked cache holds, or none, so its dispatches run within seconds instead of being skipped until
                            // the driver has compiled the callees' code.
                            library = _libraryMemo is { } keptMemo
                                ? keptMemo.WithSiteCallees(library, caller.Address, _keptCallees[programKey])
                                : library.WithSiteCallees(caller.Address, _keptCallees[programKey]);
                        }
                    }

                    var linkedKey = (programKey, library.LayoutIdentity);
                    var linked = runtimeFallback;
                    if (linked is null && !_linkedPrograms.TryGetValue(linkedKey, out linked))
                    {
                        var waveSize = source.Stage == ShaderStage.Mesh
                            ? options.MeshInfo!.Geometry.WaveSize : options.ComputeInfo?.WaveSize ?? 32u;
                        if (deferLinking && !captureLinkedImages)
                        {
                            try
                            {
                                linked = TakeDeferredLink(linkedKey, caller, library, source, waveSize, runtimeRecords);
                            }
                            catch (ShaderProgramPendingException) when (runtimeRecords && _runtimeFallbacks.TryGetValue(programKey, out var ready))
                            {
                                return GetOrCompileFallback(source, options, ref pushDataCursor, out stage, deferLinking, ready,
                                    null, library.LayoutIdentity, "link", callPreparation);
                            }
                        }
                        else
                        {
                            linked = LinkProgram(caller, library, source.Stage, source.Hash, source.UserDataBase, (uint)source.UserData.Length,
                                waveSize, captureLinkedImages ? plan => failedLinkedPlan = plan : null, runtimeRecords, runtimeRecords && CalleeTiering,
                                _host.SupportsBindlessHeap, _host.ShaderPrewarm is not null, source.Registered.Frontend, PrefersHeapRecords(source)) ??
                                RefuseRuntimeCallRecords(source.Hash);
                            failedLinkedPlan = null;
                        }

                        _linkedPrograms.Add(linkedKey, linked);
                    }

                    entry = linked;
                    if (runtimeFallback is null && linked.RuntimeCallRecords && _calleeTiers.TryGetValue(programKey, out var linkedTiers))
                    {
                        linkedTiers.LinkedGeneration = linked.Generation;
                    }

                    if (runtimeFallback is null && SkipPendingPassEarly && SkipPendingPass &&
                        linked.RuntimeCallRecords && linked.PendingPipeline is { } earlyPending && linked.Permutations.Count == 1 &&
                        linked.Permutations[0].Handle.Id == earlyPending.Handle.Id &&
                        _runtimeFallbacks.TryGetValue(programKey, out var earlyFallback) && !ReferenceEquals(earlyFallback, linked))
                    {
                        if (RuntimePipelineReady(programKey, linked, earlyPending.Handle, earlyPending.Stage, options, null))
                        {
                            linked.PendingPipeline = null;
                        }
                        // The poll can promote an older compile that finished meanwhile; the fallback it leaves serves.
                        else if (_runtimeFallbacks.TryGetValue(programKey, out var earlyServing) && !ReferenceEquals(earlyServing, linked))
                        {
                            PendingPassSkips++;
                            PendingPassEarlySkips++;
                            return GetOrCompileFallback(source, options, ref pushDataCursor, out stage, deferLinking, earlyServing,
                                linked.Generation, linked.LibraryIdentity, "pipeline", callPreparation);
                        }
                    }

                    callArguments = library.Arguments;
                    if (linked.RuntimeCallRecords)
                    {
                        (callTargets, callRecords, var unservedCopy) = CurrentTargets(linked, library);
                        if (unservedCopy && runtimeFallback is null && _calleeTiers.TryGetValue(programKey, out var unservedTiers))
                        {
                            unservedTiers.NoteUnservedCopy(_host.CallMarkSnapshots);
                        }
                    }
                    else
                    {
                        callTargets = Gen5ShaderCallLinker.CallTargets(library.Calls);
                    }

                    materializedPlan = entry.Plan;
                    if (!linked.RuntimeCallRecords && materializedPlan.Graph.CallArgumentRegisters != 0 &&
                        materializedPlan.Graph.CallArgumentRegisters != library.Arguments.Length * 2)
                        throw new InvalidOperationException("The linked plan reads a different number of call arguments than the tables hold.");
                    var linkedInputs = materializedPlan.Graph.CallArgumentRegisters != 0
                        ? inputs.WithCallArguments(source.UserDataBase, library.Arguments) : inputs;
                    // A linked plan holds every record's resources; the cache revalidates their reads instead of walking them again.
                    var linkedMaterialized = Materializations is { } linkedMaterializations && captureIndirectImageFailure is null
                        ? linkedMaterializations.Materialize(materializedPlan, linkedInputs, _readResidentGuestBytes, ref snapshot, ref specialization, out _)
                        : ResourceMaterializer.Materialize(materializedPlan, linkedInputs, ref snapshot, ref specialization);
                    if (!linkedMaterialized)
                        throw new InvalidOperationException("The linked shader resources could not be materialized.");
                    // As for the caller: a cached materialization may hold another draw's user-data words.
                    if (linkedInputs.UserData is uint[] linkedUserData)
                        snapshot = snapshot.WithUserData(linkedUserData);
                    if (runtimeFallback is null && linked.PendingPipeline is { } pending && SkipPendingPass &&
                        PendingPermutationServes(linked.Permutations, pending.Handle, pushDataCursor, specialization) &&
                        _runtimeFallbacks.TryGetValue(programKey, out var fallbackBefore) && !ReferenceEquals(fallbackBefore, linked))
                    {
                        if (RuntimePipelineReady(programKey, linked, pending.Handle, pending.Stage, options, null))
                        {
                            linked.PendingPipeline = null;
                        }
                        // The poll can promote an older compile that finished meanwhile; the fallback it leaves serves, as after
                        // the stage step's own poll.
                        else if (_runtimeFallbacks.TryGetValue(programKey, out var servingWhilePending) && !ReferenceEquals(servingWhilePending, linked))
                        {
                            PendingPassSkips++;
                            return GetOrCompileFallback(source, options, ref pushDataCursor, out stage, deferLinking, servingWhilePending,
                                linked.Generation, linked.LibraryIdentity, "pipeline", callPreparation);
                        }
                    }

                    if (linked.RuntimeCallRecords)
                        (callRecords, callRecordRanges) = CallRecordRanges(materializedPlan, callRecords!, callTargets, linkedInputs, source.UserDataBase);
                }
                catch (Exception exception) when (exception is InvalidOperationException or ResourcePlanException)
                {
                    if (failedLinkedPlan is not null) ShaderImageDescriptorDump.Write(source, failedLinkedPlan, inputs);
                    if (CompiledShaderDump.ShouldWrite(source.Address, source.Hash))
                        ShaderCallDump.Write(CompiledShaderDump.GetBasePath(source.Label, source.Address, source.Hash),
                            entry.Program, snapshot, entry.Plan.Memory, _host.TryReadCleanGuestWord, exception as ShaderFunctionReadException);
                    var readState = exception is ShaderFunctionReadException failedRead ? _host.DescribeCleanRead(failedRead.Address) : "";
                    throw new ShaderProgramRejectedException($"The shader call library cannot be linked: hash=0x{source.Hash:X16} error={exception.Message}" +
                        (readState.Length != 0 ? $" read_state: {readState}" : ""));
                }
            }
        }

        MaterializingShader.Hash = 0;
        _imageDescriptorTrace.Record(source, materializedPlan, snapshot);
        var canRetryReplan = preparation is null && !replanRetry;
        var permutation = Volatile.Read(ref entry.LastPermutation) is { } last && ReferenceEquals(last.Plan, materializedPlan) &&
            ReferenceEquals(last.Specialization, specialization) && StartsAt(last.Bindings, pushDataCursor)
            ? last
            : FindPermutation(entry, materializedPlan, specialization, pushDataCursor, snapshot);
        if (permutation is null)
        {
            // A ready program serves while this one is prepared; it is never translated again for another specialization.
            if (runtimeFallback is not null)
                throw new ShaderProgramPendingException();
            if (_speculative)
                throw new GpuCommands.SerialResolveRequiredException("speculative permutation compile");
            try
            {
                // Layout, translation and module of a new permutation: the guest clock stands still while the stream waits.
                using var clockHold = GuestClockHold.Scope.Begin();
                permutation = MakePermutation(source, options, entry, materializedPlan, specialization, pushDataCursor, key, sourceWasCached,
                    snapshot, deferTranslation: hasShaderCalls && deferLinking, mayReplan: canRetryReplan);
            }
            catch (ShaderProgramPendingException) when (entry.RuntimeCallRecords)
            {
                var ready = ReadyFallback(key!, entry);
                if (ready is null)
                    throw;
                return GetOrCompileFallback(source, options, ref pushDataCursor, out stage, deferLinking, ready,
                    entry.Generation, entry.LibraryIdentity, "permutation", callPreparation);
            }
        }
        else if (RenderTrace.Enabled && RenderTrace.Pipeline())
        {
            RenderTrace.Write($"ProgramCache hit stage={source.Label} hash=0x{source.Hash:X16} id=0x{permutation.Handle.Id:X16}");
        }

        // A concurrent replan may have replaced the plan that materialized this snapshot. The plan changes only once.
        if (canRetryReplan && (permutation is null || !ReferenceEquals(materializedPlan, entry.Plan)))
        {
            return CompleteProgram(sourceEntry, sourceWasCached, key, source, options, ref pushDataCursor, out stage, deferLinking,
                runtimeFallback, preparation, replanRetry: true);
        }

        if (permutation is null)
            throw new ShaderProgramPendingException();

        if (ReferenceEquals(permutation.Specialization, specialization))
        {
            Volatile.Write(ref entry.LastPermutation, permutation);
        }

        stage = CreateStageResources(permutation.Program, snapshot, source, options, callArguments, callTargets, callRecords, callRecordRanges);
        if (entry.RuntimeCallRecords)
        {
            lock (_callGate)
            {
                var pipelineReady = RuntimePipelineReady(key!, entry, permutation.Handle, stage, options, runtimeFallback);
                if (runtimeFallback is null)
                {
                    entry.PendingPipeline = pipelineReady ? null : (permutation.Handle, stage);
                }

                if (!pipelineReady)
                {
                    if (runtimeFallback is not null)
                        throw new ShaderProgramPendingException();
                    if (ReadyFallback(key!, entry) is { } ready)
                        return GetOrCompileFallback(source, options, ref pushDataCursor, out stage, deferLinking, ready,
                            entry.Generation, entry.LibraryIdentity, "pipeline", callPreparation);
                }
            }
        }

        permutation.Bindings.AdvancePushData(ref pushDataCursor);
        return permutation.Handle;
    }

    // The permutation another thread added meanwhile, else one compiled under _gate; a deferred translation of a compute
    // program with shader calls leaves the program pending until its worker is done.
    private ProgramPermutation? MakePermutation(ShaderSource source, StageCompileOptions options, ProgramSourceEntry entry,
        ShaderResourcePlan materializedPlan, ResourceSpecialization specialization, uint pushDataCursor, ProgramKey? key, bool sourceWasCached,
        ResourceSnapshot snapshot, bool deferTranslation, bool mayReplan)
    {
        if (ShaderPipelineCache.t_resolveWork == ShaderPipelineCache.ResolveWork.None)
        {
            ShaderPipelineCache.t_resolveWork = ShaderPipelineCache.ResolveWork.Permutation;
        }

        lock (_gate)
        {
            // The specialization belongs to the snapshot's plan. Rematerialize it before compiling against the new plan.
            if (!ReferenceEquals(materializedPlan, entry.Plan))
            {
                return null;
            }

            if (FindPermutation(entry, materializedPlan, specialization, pushDataCursor, snapshot) is { } found)
            {
                return found;
            }

            // The caller materializes again with the new plan.
            if (mayReplan && ReadBufferFlags(source, options.Detached(), entry, specialization))
            {
                return null;
            }

            if (entry.FindRefusal(specialization, pushDataCursor) is { } refused)
            {
                throw new ShaderProgramRejectedException(refused);
            }

            var programKey = key ?? KeyFor(source, options);
            if (TraceVariants && entry.PermutationArray.Length != 0)
            {
                TraceNewVariant(source, entry, specialization, snapshot);
            }

            ProgramPermutation permutation;
            if (deferTranslation && source.Stage == ShaderStage.Compute && !CompiledShaderDump.ShouldWrite(source.Address, source.Hash))
            {
                permutation = TakeDeferredPermutation(source, options.Detached(), entry, specialization, pushDataCursor, programKey, sourceWasCached, snapshot);
            }
            else
            {
                // The draw waits while its permutation is translated, as it waits for a pipeline compile.
                using var stall = HostCompileStall.Shared.Begin();
                try
                {
                    permutation = CompilePermutation(source, options.Detached(), entry, specialization, pushDataCursor, programKey, sourceWasCached, snapshot);
                }
                catch (ShaderProgramRejectedException exception)
                {
                    entry.AddRefusal(specialization, pushDataCursor, exception.Message);
                    throw;
                }
            }

            entry.AddPermutation(permutation);
            ShaderCacheCounters.CountPermutation();
            if (RenderTrace.Enabled && RenderTrace.Pipeline())
            {
                RenderTrace.Write($"ProgramCache insert stage={source.Label} hash=0x{source.Hash:X16} id=0x{permutation.Handle.Id:X16} permutation={entry.Permutations.Count - 1}");
            }

            return permutation;
        }
    }

    // SHARPEMU_TRACE_VARIANTS=1 (diagnostic): a program that takes another specialization than any of its permutations logs
    // what the new one differs in from the closest of them (the fewest differing fields), field by field, with whether the
    // differing image slots hold null T#s: [SHADER][VARIANT]. Up to 400 lines.
    private static readonly bool TraceVariants = Environment.GetEnvironmentVariable("SHARPEMU_TRACE_VARIANTS") == "1";
    private static int _tracedVariants;

    private static void TraceNewVariant(ShaderSource source, ProgramSourceEntry entry, ResourceSpecialization specialization,
        ResourceSnapshot snapshot)
    {
        if (Interlocked.Increment(ref _tracedVariants) > 400)
        {
            return;
        }

        List<string>? closest = null;
        ulong closestId = 0;
        foreach (var candidate in entry.PermutationArray)
        {
            var differences = DescribeDifferences(candidate.Specialization, specialization, snapshot.Images);
            if (closest is null || differences.Count < closest.Count)
            {
                closest = differences;
                closestId = candidate.Handle.Id;
            }
        }

        Console.Error.WriteLine($"[SHADER][VARIANT] stage={source.Label} hash=0x{source.Hash:X16} permutations={entry.PermutationArray.Length} " +
            $"closest={closestId} differences={closest?.Count ?? 0}: {string.Join(" ", closest?.Take(8) ?? [])}");
    }

    internal static List<string> DescribeDifferences(ResourceSpecialization have, ResourceSpecialization want, uint[][] images)
    {
        var differences = new List<string>();
        if (have.BaseBufferCount != want.BaseBufferCount) differences.Add($"base_buffers={have.BaseBufferCount}/{want.BaseBufferCount}");
        if (have.StableImageBindings != want.StableImageBindings) differences.Add($"stable={have.StableImageBindings}/{want.StableImageBindings}");
        if (have.Images.Count != want.Images.Count) differences.Add($"images={have.Images.Count}/{want.Images.Count}");
        for (var index = 0; index < Math.Min(have.Images.Count, want.Images.Count); index++)
        {
            var a = have.Images[index];
            var b = want.Images[index];
            if (a == b)
            {
                continue;
            }

            var fields = new List<string>();
            if (a.NumericClass != b.NumericClass) fields.Add($"class:{a.NumericClass}/{b.NumericClass}");
            if (a.Dimension != b.Dimension) fields.Add($"dim:{a.Dimension}/{b.Dimension}");
            if (a.MipCount != b.MipCount) fields.Add($"mips:{a.MipCount}/{b.MipCount}");
            if (a.ConversionFormat != b.ConversionFormat) fields.Add($"conv:{a.ConversionFormat}/{b.ConversionFormat}");
            if (a.ShaderSwizzle != b.ShaderSwizzle) fields.Add($"swz:{a.ShaderSwizzle:X}/{b.ShaderSwizzle:X}");
            if (a.IndirectRoot != b.IndirectRoot) fields.Add($"root:{a.IndirectRoot}/{b.IndirectRoot}");
            if (a.IndirectMappingOffset != b.IndirectMappingOffset) fields.Add($"map:{a.IndirectMappingOffset}/{b.IndirectMappingOffset}");
            if (a.IndirectSearchIterations != b.IndirectSearchIterations) fields.Add($"steps:{a.IndirectSearchIterations}/{b.IndirectSearchIterations}");
            if (a.Cube != b.Cube) fields.Add($"cube:{a.Cube}/{b.Cube}");
            if (a.EmulatedCompareFunction != b.EmulatedCompareFunction) fields.Add($"cmp:{a.EmulatedCompareFunction}/{b.EmulatedCompareFunction}");
            if (a.PackedFormat != b.PackedFormat) fields.Add($"packed:{a.PackedFormat}/{b.PackedFormat}");
            if (a.BindlessTable != b.BindlessTable) fields.Add($"bindless:{a.BindlessTable}/{b.BindlessTable}");
            var isNull = index < images.Length && NullImageDescriptor(images[index]);
            differences.Add($"img{index}{(isNull ? "(null)" : "")}[{string.Join(',', fields)}]");
        }

        if (!have.Buffers.SequenceEqual(want.Buffers)) differences.Add("buffers");
        if (!have.BufferCandidateTables.SequenceEqual(want.BufferCandidateTables)) differences.Add("candidate_tables");
        if (!have.ImageDescriptorGroups.SequenceEqual(want.ImageDescriptorGroups)) differences.Add("image_groups");
        if (!have.SamplerDescriptorGroups.SequenceEqual(want.SamplerDescriptorGroups)) differences.Add("sampler_groups");
        if (!have.Samplers.SequenceEqual(want.Samplers)) differences.Add("samplers");
        return differences;
    }

    private ProgramKey KeyFor(ShaderSource source, StageCompileOptions options)
    {
        BuildStaticState(source.Stage, options);
        return BuildProgramKey(source);
    }

    // The components a program's parameter exports write at one location, as an EXP enable mask.
    private static uint ExportedComponents(Gen5ShaderProgram program, uint location) =>
        program.Instructions.Select(instruction => instruction.Control).OfType<Gen5ExportControl>()
            .Where(export => export.Target == 32 + location).Aggregate(0u, (mask, export) => mask | export.EnableMask);

    private static ProgramPermutation? FindPermutation(ProgramSourceEntry entry, ShaderResourcePlan plan,
        ResourceSpecialization specialization, uint pushDataCursor, ResourceSnapshot snapshot)
    {
        using (RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.ProgramPermutationLookup))
        {
            var candidates = entry.PermutationArray;
            foreach (var candidate in candidates)
            {
                if (ReferenceEquals(candidate.Plan, plan) && Selects(candidate, pushDataCursor, specialization))
                {
                    return candidate;
                }
            }

            if (NullSlotsTakeAnyPermutation)
            {
                foreach (var candidate in candidates)
                {
                    if (StartsAt(candidate.Bindings, pushDataCursor) && ServesNullSlots(candidate.Specialization, specialization, snapshot.Images))
                    {
                        Interlocked.Increment(ref _nullSlotPermutations);
                        return candidate;
                    }
                }
            }
        }

        return null;
    }

    // A draw whose image slots hold null T#s (a zero base address: a texture not streamed in yet, an unused material slot)
    // takes a permutation that differs from its specialization only in those slots' image class, shape and compare
    // emulation: a null slot reads zero whatever the program declares, and its placeholder is built from the program's
    // own declaration (ImageRequestBuilders.NullTextureResolution). A null slot specializes as a 2D float image, so a
    // program whose slots were null in one draw and held a uint, volume or compare-emulated texture in the next keyed a
    // new program for every pattern of null slots (one title: a 20-30 s compile each, every run). Mip counts,
    // formats, tables and everything outside the images still have to match. SHARPEMU_NULL_SLOT_PERMUTATIONS=0 keys a
    // program for every null pattern again.
    internal static bool NullSlotsTakeAnyPermutation { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_NULL_SLOT_PERMUTATIONS") != "0";

    private static long _nullSlotPermutations;

    internal static long TakeNullSlotPermutations() => Interlocked.Exchange(ref _nullSlotPermutations, 0);

    // A T# with no memory: a zero base address (ResourceMaterializer.NullImageDescriptor's rule), bound as a placeholder of
    // the class and shape its program declares.
    private static bool NullImageDescriptor(uint[] descriptor) =>
        descriptor.Length >= 2 && descriptor[0] == 0 && (descriptor[1] & 0xFF) == 0;

    internal static bool ServesNullSlots(ResourceSpecialization have, ResourceSpecialization want, uint[][] images)
    {
        if (have.BaseBufferCount != want.BaseBufferCount || have.StableImageBindings != want.StableImageBindings ||
            have.Images.Count != want.Images.Count || !have.Buffers.SequenceEqual(want.Buffers) ||
            !have.BufferCandidateTables.SequenceEqual(want.BufferCandidateTables) ||
            !have.ImageDescriptorGroups.SequenceEqual(want.ImageDescriptorGroups) ||
            !have.SamplerDescriptorGroups.SequenceEqual(want.SamplerDescriptorGroups) || !have.Samplers.SequenceEqual(want.Samplers))
        {
            return false;
        }

        var differs = false;
        for (var index = 0; index < have.Images.Count; index++)
        {
            var served = have.Images[index];
            var wanted = want.Images[index];
            if (served == wanted)
            {
                continue;
            }

            if (index >= images.Length || !NullImageDescriptor(images[index]) ||
                served with
                {
                    NumericClass = wanted.NumericClass, Dimension = wanted.Dimension, Cube = wanted.Cube,
                    ShaderSwizzle = wanted.ShaderSwizzle, EmulatedCompareFunction = wanted.EmulatedCompareFunction,
                } != wanted)
            {
                return false;
            }

            differs = true;
        }

        return differs;
    }

    private ProgramSourceEntry? ReadyFallback(ProgramKey key, ProgramSourceEntry entry)
    {
        lock (_callGate)
        {
            return _runtimeFallbacks.TryGetValue(key, out var ready) && !ReferenceEquals(ready, entry) ? ready : null;
        }
    }

    // A recursive GetOrCompileCore that serves a ready program; its stage names the fallback (CompileFallback).
    private ShaderProgram GetOrCompileFallback(ShaderSource source, StageCompileOptions options, ref uint pushDataCursor,
        out ShaderStageResources stage, bool deferLinking, ProgramSourceEntry fallback,
        long? requestedGeneration, string requestedLibrary, string reason, CallDispatchPreparation? preparation)
    {
        var handle = GetOrCompileCore(source, options, ref pushDataCursor, out stage, deferLinking, fallback, preparation);
        var selection = new LinkedCompileFallback(source.Hash, requestedGeneration, fallback.Generation,
            requestedLibrary, fallback.LibraryIdentity, reason);
        stage = stage with { CompileFallback = selection };
        return handle;
    }

    // The key of the entry the static state was just built for.
    private ProgramKey BuildProgramKey(ShaderSource source) =>
        new(source.Stage, source.Hash, (uint)source.UserData.Length, source.CodeSize,
            source.ContinuationAddressOffset, StaticState.ToArray());

    // On the way to a fatal only: walks the failed plan again on the full path, with readers that note each guest read
    // they refuse (no resident or compare readers, so every word goes through them), and reports the refusals and
    // whether the walk succeeds now (a refusal that has since cleared: GPU work landing in between).
    private void ReportRefusedReads(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, ShaderSource source)
    {
        var refused = new List<string>();
        var reads = 0;
        GuestWordReader? Noting(GuestWordReader? reader, string name) => reader is null
            ? null
            : (ulong address, out uint word) =>
            {
                reads++;
                var read = reader(address, out word);
                if (!read && refused.Count < 24)
                {
                    refused.Add($"{name}:0x{address:X}");
                }

                return read;
            };

        var noting = new ResourceRuntimeInputs
        {
            ReadMemory = Noting(inputs.ReadMemory, "word"),
            ReadCleanMemory = Noting(inputs.ReadCleanMemory, "clean"),
            IsRangeMapped = inputs.IsRangeMapped,
            ReadsClean = inputs.ReadsClean,
            DataWritePending = inputs.DataWritePending,
            NullsOffClassLoopRecords = inputs.NullsOffClassLoopRecords,
            UserData = inputs.UserData,
            ShaderBase = inputs.ShaderBase,
            ComputeState = inputs.ComputeState,
        };
        string outcome;
        _host.BeginGuestWordReads();
        try
        {
            ResourceSnapshot snapshot = null!;
            ResourceSpecialization specialization = null!;
            outcome = ResourceMaterializer.Materialize(plan, noting, ref snapshot, ref specialization, out var failure)
                ? "materialized"
                : failure.ToString();
        }
        catch (Exception exception)
        {
            outcome = exception.GetType().Name;
        }
        finally
        {
            _host.EndGuestWordReads();
        }

        Console.Error.WriteLine($"[GPU][RESOURCE_FAILURE_READS] stage={source.Label} hash=0x{source.Hash:X16} again={outcome} " +
            $"reads={reads} refused=[{string.Join(' ', refused)}]");
    }

    // The compute selector state of a compute stage's inputs, with the dispatch its record counts are proven against.
    private static ComputeSelectorState? ComputeStateOf(ShaderSource source, StageCompileOptions options) =>
        source.Stage == ShaderStage.Compute && options.ComputeInfo is { } computeState
            ? new ComputeSelectorState(computeState.WaveSize, Math.Max(computeState.ThreadsX, 1),
                Math.Max(computeState.ThreadsY, 1), Math.Max(computeState.ThreadsZ, 1), computeState.DispatchThreadDimensions,
                computeState.LocalDataShareDwords, computeState.ThreadIdCount)
            {
                Dispatch = options.ComputeDispatch,
                DeviceCountProof = DeviceRecordCountPlan.Enabled,
            }
            : null;

    // With runtimeRecords, a program whose callees cannot read their records at run time is refused (null), and its caller
    // links a copy per record from then on (RefuseRuntimeCallRecords).
    private ProgramSourceEntry? LinkProgram(Gen5ShaderProgram caller, ShaderCallLibrary library, ShaderStage stage, ulong hash,
        uint userDataBase, uint userDataCount, uint waveSize, Action<ShaderResourcePlan>? beforeResourceTracking, bool runtimeRecords = false,
        bool callMarks = false, bool bindlessHeap = false, bool capturePrewarm = false, IShaderFrontend? frontend = null,
        bool preferHeapRecords = false)
    {
        Gen5ShaderProgram program;
        ShaderResourcePlan plan;
        Func<ShaderSource, StageCompileOptions, ShaderResourcePlan> replan;
        try
        {
            program = runtimeRecords
                ? ShaderCallLibrary.LinkLeavingOutUnlinkable(caller, ref library, failure => ReportLeftOutCallee(hash, failure))
                : Gen5ShaderCallLinker.Link(caller, library.Calls, runtimeRecords);
            var linkedProgram = program;
            ShaderResourcePlan Extract(bool heapRecords, Action<ShaderResourcePlan>? beforeTracking)
            {
                var linked = WithHostPolicy(ShaderResourcePlan.Extract(linkedProgram, stage, hash, userDataBase, userDataCount,
                    beforeResourceTracking: beforeTracking, waveSize: waveSize, bindlessNullDescriptors: BindlessNullDescriptors,
                    bindlessHeap: bindlessHeap, callRecords: runtimeRecords, callMarks: callMarks,
                    normalizeBufferDescriptor: frontend?.NormalizeBufferDescriptor,
                    normalizeImageDescriptor: ImageNormalizer(frontend),
                    imageNormalizationVersion: frontend?.ImageNormalizationVersion,
                    runtimeImageSwizzles: RuntimeImageSwizzles(_host),
                    preferHeapRecords: heapRecords));
                // Whoever asked for the plan here writes evidence of a library that cannot be linked, and reads every binding.
                if (beforeTracking is null) linked.ReleasePlanningTables();
                else linked.Graph.ReleasePlanningTables();
                return linked;
            }

            replan = (_, _) => Extract(heapRecords: true, beforeTracking: null);
            try
            {
                plan = Extract(preferHeapRecords, beforeResourceTracking);
            }
            catch (ResourcePlanException) when (preferHeapRecords)
            {
                // Only the heap attempt falls back, as CreateEntry's does; the plan without it refuses call records as before.
                plan = Extract(heapRecords: false, beforeResourceTracking);
            }
        }
        catch (Exception exception) when (runtimeRecords && exception is InvalidOperationException or ResourcePlanException)
        {
            Console.Error.WriteLine($"[GPU][WARN][LINKED_PROGRAM] Run-time call records refused, the caller links a copy per record: " +
                $"hash=0x{hash:X16} error={exception.Message}");
            return null;
        }

        ulong[] callTargets = runtimeRecords ? Gen5ShaderCallLinker.CallTargets(program) : [];
        return new ProgramSourceEntry { Program = program, Plan = plan, ReplanWithHeapRecords = replan, RuntimeCallRecords = runtimeRecords,
            CallTargets = callTargets,
            CallTargetCodes = [.. callTargets.Select(address => library.CodeHashes[address])],
            RuntimeCallees = runtimeRecords ? library.SiteCallees() : null,
            LinkedPrewarm = capturePrewarm && stage == ShaderStage.Compute
                ? LinkedShaderPrewarm.Capture(library, runtimeRecords, callMarks, bindlessHeap) : null,
            Generation = Interlocked.Increment(ref _linkGenerations),
            LibraryIdentity = library.LayoutIdentity,
            HasShaderCalls = program.Instructions.Any(instruction => instruction.Opcode == "SSwappcB64"),
            HasBitwiseExclusiveOr = program.Instructions.Any(instruction => instruction.Opcode.Contains("Xor", StringComparison.Ordinal)) };
    }

    private static int _leftOutCalleeReports;

    private static void ReportLeftOutCallee(ulong hash, ShaderCallLinkException failure)
    {
        if (Interlocked.Increment(ref _leftOutCalleeReports) <= 16)
        {
            Console.Error.WriteLine($"[GPU][WARN][LINKED_PROGRAM] A callee cannot be linked and is left out; its calls return at once: " +
                $"hash=0x{hash:X16} {failure.Message}");
        }
    }

    // The program linked for linkedKey once its worker is done; until then the program is pending. A finished link of
    // the program's earlier layout is kept, as the game can return to that table, and a failed one is rejected as a
    // link on the command stream would be.
    // The buffers each record's callee computes a V# for from its argument; the host resolves the rest (PrepareCallRecords).
    // The memory each record's callee reads through its buffers, and the records left: a record whose buffer descriptor
    // describes no buffer is left out, so its call returns at once instead of reading through it.
    private static ((ulong Target, ulong Argument)[] Records, DeviceAddressRange[] Ranges) CallRecordRanges(ShaderResourcePlan plan,
        (ulong Target, ulong Argument)[] records, ulong[] callTargets, ResourceRuntimeInputs inputs, uint userDataBase)
    {
        if (!plan.CallRecordCallees.Any(static callee => callee.BufferWords.Length != 0))
        {
            return (records, []);
        }

        var slotOf = new Dictionary<ulong, int>(callTargets.Length);
        for (var slot = 0; slot < callTargets.Length; slot++)
        {
            slotOf.TryAdd(callTargets[slot], slot);
        }

        var ranges = new List<DeviceAddressRange>();
        var kept = new List<(ulong Target, ulong Argument)>(records.Length);
        foreach (var record in records)
        {
            var first = ranges.Count;
            if (slotOf.TryGetValue(record.Target, out var slot) &&
                (!CallRecordPlanner.AddRecordRanges(plan, slot, record.Argument, inputs, userDataBase, ranges) ||
                 ranges.Skip(first).Any(static range =>
                     ClassifyRecordBuffer(range.Base, range.Size, range.Written) == RecordBuffer.LeaveRecordOut)))
            {
                ranges.RemoveRange(first, ranges.Count - first);
                if (_invalidRecordReports++ < 8)
                {
                    Console.Error.WriteLine($"[GPU][WARN][LINKED_PROGRAM] A call record's buffer describes no buffer; its call returns at once: " +
                        $"hash=0x{plan.Hash:X16} target=0x{record.Target:X} argument=0x{record.Argument:X}.");
                }

                continue;
            }

            for (var index = ranges.Count - 1; index >= first; index--)
            {
                if (ClassifyRecordBuffer(ranges[index].Base, ranges[index].Size, ranges[index].Written) != RecordBuffer.Resident)
                {
                    ranges.RemoveAt(index);
                }
            }

            kept.Add(record);
        }

        return (kept.Count == records.Length ? records : [.. kept], [.. ranges]);
    }

    private static int _invalidRecordReports;

    // A record names a buffer of at most 4 GiB inside the address space the device-address cache maps (PageOwnerTable). Other
    // words in its place (material constants, say, on a record whose callee does not read the buffer) describe no buffer.
    internal static bool DescribesRecordBuffer(ulong address, ulong size) =>
        size <= 1UL << 32 && address < Buffers.PageOwnerTable.AddressSpaceSize &&
        size <= Buffers.PageOwnerTable.AddressSpaceSize - address;

    internal enum RecordBuffer
    {
        Resident,
        NotResident,
        LeaveRecordOut,
    }

    // What a buffer a callee reads through its record's argument needs at a dispatch. A buffer is made resident. Words that
    // describe no buffer are not, and a read through them returns zeros, as through any page the cache does not hold; when the
    // callee writes the buffer, its record is left out instead (its call returns at once), so no store lands through them.
    internal static RecordBuffer ClassifyRecordBuffer(ulong address, ulong size, bool written) =>
        address == 0 || size == 0 ? RecordBuffer.NotResident
        : DescribesRecordBuffer(address, size) ? RecordBuffer.Resident
        : written ? RecordBuffer.LeaveRecordOut
        : RecordBuffer.NotResident;

    // Whether a runtime-record program's pipeline is ready for this compute dispatch; its compile starts or is polled here, and a
    // ready program becomes the caller's fallback. Without a pipeline host every pipeline counts as ready.
    private bool RuntimePipelineReady(ProgramKey key, ProgramSourceEntry entry, ShaderProgram handle, ShaderStageResources stage,
        StageCompileOptions options, ProgramSourceEntry? runtimeFallback)
    {
        if (TryComputePipeline is not { } tryPipeline || options.ComputeInfo is not { } input)
        {
            return true;
        }

        if (runtimeFallback is not null)
        {
            return tryPipeline(handle, stage, input);
        }

        // Older programs whose compile finished meanwhile serve while this one compiles.
        _runtimeCompiles.TryGetValue(key, out var compiles);
        if (compiles is not null)
        {
            for (var index = compiles.Count - 1; index >= 0; index--)
            {
                var (older, olderHandle, olderStage) = compiles[index];
                if (ReferenceEquals(older, entry))
                {
                    continue;
                }

                if (FallbackGeneration(key) >= older.Generation)
                {
                    compiles.RemoveAt(index);
                }
                else if (tryPipeline(olderHandle, olderStage, input))
                {
                    PromoteRuntimeFallback(key, older);
                    compiles.RemoveAt(index);
                }
            }
        }

        if (tryPipeline(handle, stage, input))
        {
            PromoteRuntimeFallback(key, entry);
            compiles?.RemoveAll(compile => ReferenceEquals(compile.Entry, entry));
            return true;
        }

        if (compiles is null)
        {
            compiles = [];
            _runtimeCompiles.Add(key, compiles);
        }

        if (!compiles.Any(compile => ReferenceEquals(compile.Entry, entry) && compile.Handle.Id == handle.Id))
        {
            compiles.Add((entry, handle, stage));
            if (compiles.Count > 4)
            {
                compiles.RemoveAt(0);
            }
        }

        return false;
    }

    private long FallbackGeneration(ProgramKey key) => _runtimeFallbacks.TryGetValue(key, out var ready) ? ready.Generation : -1;

    // A newer program than the caller's fallback becomes it.
    private void PromoteRuntimeFallback(ProgramKey key, ProgramSourceEntry entry)
    {
        if (FallbackGeneration(key) >= entry.Generation)
        {
            return;
        }

        _runtimeFallbacks[key] = entry;
        if (entry.CallTargets.Length != 0 && entry.RuntimeCallees is { } callees)
        {
            (_callUnionStore ??= ShaderCallUnionStore.Open(_host.LinkedProgramCacheDirectory)).Save(key.Stage, key.Hash, callees);
        }
    }

    // The address each callee slot of a runtime-record program serves at this dispatch, and the records it serves. A slot serves
    // the address it was linked with while that address holds the code linked for it, else an address the tables name with
    // that code at one of the slot's sites (the game loaded the function elsewhere, as it does in another session), else none
    // (ulong.MaxValue matches no call). A record no slot serves returns at once and never runs the code that used to be at
    // its address. UnservedCopy is whether the tables name code the program holds at an address no slot serves.
    private static (ulong[] Targets, (ulong Target, ulong Argument)[] Records, bool UnservedCopy) CurrentTargets(ProgramSourceEntry program,
        ShaderCallLibrary library)
    {
        const ulong NoTarget = ulong.MaxValue;
        var targets = new ulong[program.CallTargets.Length];
        var served = new HashSet<ulong>();
        var unserved = false;
        for (var slot = 0; slot < targets.Length; slot++)
        {
            var address = program.CallTargets[slot];
            var same = slot < program.CallTargetCodes.Length && library.CurrentCodeHashes.TryGetValue(address, out var code) &&
                code.AsSpan().SequenceEqual(program.CallTargetCodes[slot]);
            targets[slot] = same && served.Add(address) ? address : NoTarget;
            unserved |= targets[slot] == NoTarget;
        }

        if (unserved)
        {
            var slotSites = new Dictionary<ulong, HashSet<uint>>();
            foreach (var (pc, callees) in program.RuntimeCallees ?? [])
            {
                foreach (var callee in callees)
                {
                    if (!slotSites.TryGetValue(callee.Target.Address, out var sites))
                    {
                        slotSites.Add(callee.Target.Address, sites = []);
                    }

                    sites.Add(pc);
                }
            }

            var byCode = new Dictionary<string, List<ulong>>();
            foreach (var (address, code) in library.CurrentCodeHashes)
            {
                if (!served.Contains(address))
                {
                    var key = ShaderCallLibrary.CodeKey(code);
                    if (!byCode.TryGetValue(key, out var addresses))
                    {
                        byCode.Add(key, addresses = []);
                    }

                    addresses.Add(address);
                }
            }

            for (var slot = 0; slot < targets.Length; slot++)
            {
                if (targets[slot] != NoTarget || slot >= program.CallTargetCodes.Length ||
                    !byCode.TryGetValue(ShaderCallLibrary.CodeKey(program.CallTargetCodes[slot]), out var candidates))
                {
                    continue;
                }

                var sites = slotSites.GetValueOrDefault(program.CallTargets[slot]) ?? [];
                var best = NoTarget;
                var bestSites = 0;
                foreach (var candidate in candidates)
                {
                    var shared = served.Contains(candidate) || !library.CurrentSites.TryGetValue(candidate, out var namedAt)
                        ? 0 : namedAt.Count(sites.Contains);
                    if (shared > bestSites)
                    {
                        (best, bestSites) = (candidate, shared);
                    }
                }

                if (best != NoTarget)
                {
                    targets[slot] = best;
                    served.Add(best);
                }
            }
        }

        var codes = program.CallTargetCodes.Select(ShaderCallLibrary.CodeKey).ToHashSet();
        var unservedCopy = library.CurrentCodeHashes.Any(named =>
            !served.Contains(named.Key) && codes.Contains(ShaderCallLibrary.CodeKey(named.Value)));
        return (targets, [.. library.Records.Where(record => served.Contains(record.Target))], unservedCopy);
    }

    // A caller whose callees cannot read their records at run time skips this dispatch and links a copy per record next.
    private ProgramSourceEntry RefuseRuntimeCallRecords(ulong hash)
    {
        _perRecordCallers.Add(hash);
        throw new ShaderProgramPendingException();
    }

    private ProgramSourceEntry TakeDeferredLink((ProgramKey Key, string Library) linkedKey, Gen5ShaderProgram caller,
        ShaderCallLibrary library, ShaderSource source, uint waveSize, bool runtimeRecords)
    {
        if (_pendingLinks.TryGetValue(source.Hash, out var pending))
        {
            if (!pending.Link.IsCompleted)
            {
                throw new ShaderProgramPendingException();
            }

            _pendingLinks.Remove(source.Hash);
            var linked = pending.Link.GetAwaiter().GetResult() ?? RefuseRuntimeCallRecords(source.Hash);
            if (pending.LinkedKey.Equals(linkedKey))
            {
                return linked;
            }

            _linkedPrograms.TryAdd(pending.LinkedKey, linked);
        }

        var (stage, hash, userDataBase, userDataCount) = (source.Stage, source.Hash, source.UserDataBase, (uint)source.UserData.Length);
        var callMarks = runtimeRecords && CalleeTiering;
        var bindlessHeap = _host.SupportsBindlessHeap;
        var capturePrewarm = _host.ShaderPrewarm is not null;
        var frontend = source.Registered.Frontend;
        var preferHeapRecords = PrefersHeapRecords(source);
        _pendingLinks.Add(source.Hash, (linkedKey, HostWorkScheduler.Shared.Run(() =>
            LinkProgram(caller, library, stage, hash, userDataBase, userDataCount, waveSize, null, runtimeRecords, callMarks, bindlessHeap,
                capturePrewarm, frontend, preferHeapRecords))));
        throw new ShaderProgramPendingException();
    }

    private static ShaderStageResources CreateStageResources(
        ShaderProgramInfo program, ResourceSnapshot snapshot, ShaderSource source, StageCompileOptions options, ulong[] callArguments,
        ulong[] callTargets, (ulong Target, ulong Argument)[]? callRecords, DeviceAddressRange[]? callRecordRanges)
    {
        using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.ProgramResourceAssembly);
        return new(program, snapshot, source.Address)
        {
            CallArguments = callArguments,
            CallTargets = callTargets,
            CallRecords = callRecords,
            CallRecordRanges = callRecordRanges,
            ThreadLimits = source.Stage == ShaderStage.Compute &&
                options.ComputeInfo is { DispatchThreadDimensions: true, IndirectThreadCounts: false } compute
                ? new DispatchThreadLimits(compute.DispatchThreadsX, compute.DispatchThreadsY, compute.DispatchThreadsZ)
                : null,
            GpuThreadLimits = source.Stage == ShaderStage.Compute && options.ComputeInfo is { IndirectThreadCounts: true },
        };
    }

    // Marks the static state of a pixel program translated to shade once per pixel (mixed attachment samples).
    private const uint PerPixelSampleInputsIdentity = 0x5050534Du;
    private const uint SampleZeroIdentity = 0x535A4C30u;
    private const uint LastProvokingVertexIdentity = 0x50564C31u;
    // Marks the static state of an amplified primitive shader that outputs only the params its pixel program reads.
    private const uint MeshOutputsIdentity = 0x4D4F5554u;

    private static void BuildStaticState(ShaderStage stage, StageCompileOptions options) => BuildStaticState(stage, options, StaticState);

    // Into a list of the caller's: the prewarm builds its own.
    private static void BuildStaticState(ShaderStage stage, StageCompileOptions options, List<uint> state)
    {
        switch (stage)
        {
            case ShaderStage.Vertex:
                StageStaticKey.Build(options.VertexInfo ?? throw new ArgumentException("The vertex lookup has no vertex input info."),
                    options.RequiredVertexOutputCount, options.PrimitiveShader, state);
                state.Add(options.MeshPerVertexParameterMask);
                state.Add((uint)options.VertexInterpolants.Count);
                // Indexed: a foreach over the interface boxed an enumerator on every draw.
                for (var index = 0; index < options.VertexInterpolants.Count; index++)
                {
                    state.Add(options.VertexInterpolants[index]);
                }

                AddTessellationState(options.Tessellation, state);
                // Last, and only when set: everything before it is length-prefixed, and keys without packed
                // interpolants or a pruned amplified mesh stay what they were. The masks come from the paired
                // pixel shader, so one vertex shader can be built for several.
                if (options.MeshOutputLocationMask is { } meshOutputs)
                {
                    state.Add(MeshOutputsIdentity);
                    state.Add(meshOutputs);
                }

                if (options.PackedParameterMask != 0) state.Add(options.PackedParameterMask);
                break;
            case ShaderStage.TessellationEvaluation:
                StageStaticKey.Build(options.VertexInfo ?? throw new ArgumentException("The vertex lookup has no vertex input info."), options.RequiredVertexOutputCount, state);
                if (options.PackedParameterMask != 0) state.Add(options.PackedParameterMask);
                break;
            case ShaderStage.Pixel:
                StageStaticKey.Build(options.PixelInfo ?? throw new ArgumentException("The pixel lookup has no pixel input info."), state);
                state.Add((options.PerVertexInputsFromPrimitive ? 1u : 0u) | (options.ManualInterpolation ? 2u : 0u));
                if (options.ManualInterpolation)
                {
                    state.Add(options.PixelInputAddress);
                    if (!Gen5ManualInterpolation.Precise) state.Add(Gen5ManualInterpolation.CacheIdentity);
                }
                for (var index = 0; index < options.PixelOutputs.Count; index++)
                {
                    var output = options.PixelOutputs[index];
                    state.Add(output.GuestSlot);
                    state.Add(output.HostLocation);
                    state.Add(output.ExportTarget);
                    // The object id shares the word of the flags, so a program without one keeps the key it had.
                    state.Add(output.BlendSourceIndex | (output.ClampToUnit ? 0x100u : 0u) | (output.DualSourceAlpha ? 0x200u : 0u) |
                        ((uint)output.ObjectId << 10));
                    state.Add(output.ExportFormat is { } format ? (uint)format : uint.MaxValue);
                }
                if (options.PixelPerPixelSampleInputs) state.Add(PerPixelSampleInputsIdentity);
                if (options.PixelSampleZeroState != 0)
                {
                    state.Add(SampleZeroIdentity);
                    state.Add((uint)options.PixelSampleZeroState);
                    state.Add((uint)(options.PixelSampleZeroState >> 32));
                }
                if (options.PixelProvokingVertexLast) state.Add(LastProvokingVertexIdentity);
                break;
            case ShaderStage.Mesh:
                StageStaticKey.Build(options.MeshInfo ?? throw new ArgumentException("The mesh lookup has no mesh input info."), options.RequiredVertexOutputCount, state);
                state.Add(options.MeshOutputLocationMask.HasValue ? 1u : 0u);
                state.Add(options.MeshOutputLocationMask.GetValueOrDefault());
                if (options.PackedParameterMask != 0) state.Add(options.PackedParameterMask);
                break;
            default:
                StageStaticKey.Build(options.ComputeInfo ?? throw new ArgumentException("The compute lookup has no compute input info."), state);
                AddTessellationState(options.Tessellation, state);
                if (ScalarDataReadPolicy.Enabled) state.Add(ScalarDataReadPolicy.CacheIdentity);
                if (DeviceRecordCountPlan.Enabled && options.DeviceRecordCounts) state.Add(DeviceRecordCountPlan.CacheIdentity);
                break;
        }

        if (options.TessellationInfo is { } tessellationInfo)
        {
            state.Add((uint)tessellationInfo.Domain);
            state.Add((uint)tessellationInfo.Spacing);
            state.Add(tessellationInfo.PointMode ? 1u : 0);
            state.Add(tessellationInfo.Clockwise ? 1u : 0);
        }

        if (options.TessellationHull is { } hull)
        {
            state.Add(hull.InputControlPoints);
            state.Add(hull.OutputControlPoints);
            state.Add(hull.PatchesPerGroup);
            state.Add(hull.HullEntryPc);
        }
    }

    // The images a materialization binds, without the null candidates that only pad its tables (ResourceMaterializer.PadIndirectTable).
    private static int NamedImages(ShaderResourcePlan plan, ResourceSnapshot snapshot) =>
        plan.PadsIndirectTables ? snapshot.Images.Count(static image => !NullImageDescriptor(image)) : snapshot.Images.Length;

    // The materialization policies the host sets on the plans it materializes.
    private static ShaderResourcePlan WithHostPolicy(ShaderResourcePlan plan)
    {
        plan.PadsIndirectTables = ResourceMaterializer.PadIndirectTablesDefault;
        return plan;
    }

    private ShaderResourcePlan ExtractPlan(ShaderSource source, StageCompileOptions options, Gen5ShaderProgram program,
        EmbeddedVertexFetchPlan? fetch, bool preferHeapRecords, bool dumpPlanning)
    {
        var plan = WithHostPolicy(ShaderResourcePlan.Extract(program, source.Stage, source.Hash, source.UserDataBase, (uint)source.UserData.Length,
            fetch?.Loads.Select(load => load.Pc).ToHashSet(),
            beforeResourceTracking: dumpPlanning ? resourcePlan => ShaderPlanningDump.WriteGraph(source, resourcePlan) : null,
            // Resource planning must use the guest wave size of shader compilation: graphics
            // stages compile as wave32 (see the compile request); compute follows the dispatch.
            waveSize: source.Stage switch
            {
                ShaderStage.Mesh => options.MeshInfo!.Geometry.WaveSize,
                ShaderStage.Compute => options.ComputeInfo?.WaveSize ?? 64u,
                _ => 32u,
            },
            excludedUserDataRegisters: source.ExcludedUserDataRegisters,
            dynamicUserData: options.VertexInfo?.StartInstanceUserData ?? -1,
            bindlessNullDescriptors: BindlessNullDescriptors, bindlessHeap: _host.SupportsBindlessHeap,
            stableImageLimits: StableImageLimits(_host, source.Stage),
            deviceRecordCounts: DeviceRecordCountPlan.Enabled && options.DeviceRecordCounts,
            normalizeBufferDescriptor: source.Registered.Frontend?.NormalizeBufferDescriptor,
            normalizeImageDescriptor: ImageNormalizer(source.Registered.Frontend),
            imageNormalizationVersion: source.Registered.Frontend?.ImageNormalizationVersion,
            runtimeImageSwizzles: RuntimeImageSwizzles(_host),
            preferHeapRecords: preferHeapRecords));
        // An image table too large to enumerate is replanned with heap records (see PreferHeapRecords) before it reads as null.
        plan.ReplanOversizedImageTables = _host.SupportsBindlessHeap;
        plan.ReleasePlanningTables();
        return plan;
    }

    // Whether this draw's indexed image layout differs from the first one the program used; the first draw records its own.
    private static bool IndexedLayoutChanged(ProgramSourceEntry entry, ResourceSpecialization specialization)
    {
        var layout = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(specialization.Images);
        if (Volatile.Read(ref entry.IndexedImageLayout) is { } first) return !first.AsSpan().SequenceEqual(layout);
        Interlocked.CompareExchange(ref entry.IndexedImageLayout, layout.ToArray(), null);
        return false;
    }

    // A program an earlier session had to replan (PreferHeapRecords) is planned so from the start, as its prewarm record is.
    private bool PrefersHeapRecords(ShaderSource source) =>
        _host.SupportsBindlessHeap &&
        (HeapTablesPreferred || _host.ShaderPrewarm?.PrefersHeapRecords(source.Hash, source.CodeSize, source.ContinuationAddressOffset) == true);

    // SHARPEMU_PREFER_HEAP_TABLES=1 (experiment, off by default): every program is planned with heap records first, as one
    // whose table proved too large is, so the images an indirect table selects from a heap are read at run time through
    // the bindless heap's class arrays instead of bound as candidates the program is specialized on: which textures a
    // table names (one title's light and shadow tables: their count, order and compare kind) then no longer keys
    // a program. A heap element reads null until a completed submission resolves it.
    internal static bool HeapTablesPreferred { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_PREFER_HEAP_TABLES") == "1";

    // An indirect image table binds every image it can select, and this program's selects more than a draw may bind. Plans
    // it again so the sampled images the bindless heap can serve are heap records, read at run time through descriptor set 1,
    // instead of table candidates. Only a program that gains a heap record changes; the permutations compiled from the old
    // plan belong to a layout no draw can use again. Returns whether the plan was replaced, by this thread or another.
    private bool PreferHeapRecords(ShaderSource source, StageCompileOptions options, ProgramSourceEntry entry,
        string? reason = "its image table selects more images than a draw can bind")
    {
        if (!_host.SupportsBindlessHeap)
        {
            return false;
        }

        lock (_gate)
        {
            if (entry.Plan.PreferredHeapRecords)
            {
                // Another thread replanned this program meanwhile; the caller materializes with its plan.
                return true;
            }

            ShaderResourcePlan plan;
            try
            {
                if (entry.ReplanWithHeapRecords is not { } replan)
                {
                    entry.HeapRecordReplanDeclined = true;
                    return false;
                }

                plan = replan(source, options);
            }
            catch (ResourcePlanException)
            {
                entry.HeapRecordReplanDeclined = true;
                return false;
            }

            if (!plan.Info.UsesBindlessHeap || plan.HeapRecords.Count <= entry.Plan.HeapRecords.Count)
            {
                entry.HeapRecordReplanDeclined = true;
                return false;
            }

            // No reason: a prediction, not a draw's or dispatch's program (TryPredictSpecialization).
            if (reason is not null)
            {
                Console.Error.WriteLine(
                    $"[GPU][INFO] Shader reads its image descriptors from the bindless heap at run time: stage={source.Label} hash=0x{source.Hash:X16} " +
                    $"shader=0x{source.Address:X16} ({reason}).");
            }

            entry.Plan = plan;
            entry.ClearPermutations();
            return true;
        }
    }

    // So many patterns of a program's flags are compiled each for itself, before it reads them.
    internal const int BufferFlagPatterns = 2;

    // The programs this session found to need it; an earlier session's are in the prewarm list.
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(ulong Hash, uint CodeSize, ulong ContinuationAddressOffset), byte> _bufferFlagPrograms = new();
    private static long _bufferFlagReplans;

    internal static long BufferFlagReplans => Interlocked.Read(ref _bufferFlagReplans);

    private bool ReadsBufferFlags(ShaderSource source) =>
        source.Stage == ShaderStage.Compute && PortableBufferWord.RuntimeFlagsEnabled &&
        (_bufferFlagPrograms.ContainsKey((source.Hash, source.CodeSize, source.ContinuationAddressOffset)) ||
         _host.ShaderPrewarm?.ReadsBufferFlags(source.Hash, source.CodeSize, source.ContinuationAddressOffset) == true);

    // A compute program a title runs over buffers of every layout it has (one skins meshes from up to eight streams, each
    // swizzled or not, with or without the thread id) was compiled again for each pattern of their flags: 87 modules of one
    // program, 534 of 48, each a wait the first time a mesh needs it. From the third pattern on the program reads the flags
    // from its shader data, as it does the strides. Plans it again so; whether the plan was replaced. Called under _gate.
    private bool ReadBufferFlags(ShaderSource source, StageCompileOptions options, ProgramSourceEntry entry, ResourceSpecialization specialization)
    {
        if (!PortableBufferWord.RuntimeFlagsEnabled || source.Stage != ShaderStage.Compute || entry.Plan.RuntimeBufferFlags || entry.HasShaderCalls ||
            entry.RuntimeCallRecords ||
            entry.PermutationArray.Count(known => known.Specialization.DiffersOnlyInBufferPlacement(specialization)) < BufferFlagPatterns)
        {
            return false;
        }

        ShaderResourcePlan plan;
        try
        {
            plan = ExtractPlan(source, options, entry.Program, fetch: null, entry.Plan.PreferredHeapRecords, dumpPlanning: false);
        }
        catch (ResourcePlanException)
        {
            return false;
        }

        plan.RuntimeBufferFlags = true;
        plan.NullIncompatibleImageCandidates = entry.Plan.NullIncompatibleImageCandidates;
        _bufferFlagPrograms.TryAdd((source.Hash, source.CodeSize, source.ContinuationAddressOffset), 0);
        Interlocked.Increment(ref _bufferFlagReplans);
        Console.Error.WriteLine(
            $"[GPU][INFO] Shader reads at run time how its buffers place their records: stage={source.Label} hash=0x{source.Hash:X16} " +
            $"shader=0x{source.Address:X16} buffers={plan.Info.Buffers.Count}.");
        entry.Plan = plan;
        entry.ClearPermutations();
        return true;
    }

    private static void AddTessellationState(Gen5TessellationLaunch? tessellation, List<uint> state)
    {
        if (tessellation is null)
        {
            state.Add(0);
            return;
        }

        state.Add(1u + (uint)tessellation.Role);
        state.Add(tessellation.PatchesPerGroup);
        state.Add(tessellation.ControlPoints);
        state.Add(tessellation.OffchipBlockBytes);
        state.Add(tessellation.FactorBytesPerPatch);
        state.Add((uint)tessellation.Partition | (tessellation.OutputClockwise ? 0x100u : 0u));
        state.Add(tessellation.MaxFactor);
    }

    private PreparedComputeProgram? TakePrepared(ShaderSource source, StageCompileOptions options, bool preferHeapRecords) =>
        source.Stage == ShaderStage.Compute && source.Registered.Frontend is null && options.TessellationHull is null &&
        _host.ShaderPrewarm is { } prewarm
            ? prewarm.Prepared.Take(KeyFor(source, options), source.UserDataBase, preferHeapRecords)
            : null;

    // Programs decoded and planned, and how long that took on the threads that needed them (programs_planned=n/ms).
    private static readonly ThreadCounter _plannedPrograms = new();
    private static readonly ThreadCounter _planningTicks = new();

    internal static string TakePlanningReport() => string.Create(System.Globalization.CultureInfo.InvariantCulture,
        $"programs_planned={_plannedPrograms.Take()}/{_planningTicks.Take() * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F1}");

    private ProgramSourceEntry CreateEntry(ShaderSource source, StageCompileOptions options)
    {
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        ShaderPipelineCache.t_resolveWork = ShaderPipelineCache.ResolveWork.Program;
        try
        {
            return PlanEntry(source, options);
        }
        finally
        {
            _plannedPrograms.Increment();
            _planningTicks.Add(System.Diagnostics.Stopwatch.GetTimestamp() - started);
        }
    }

    private ProgramSourceEntry PlanEntry(ShaderSource source, StageCompileOptions options)
    {
        using var planningScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.ProgramPlanning);
        var program = Decode(source);
        if (ShaderCorpus.Enabled && _codeCaptures.TryGetValue((source.Hash, source.CodeSize, source.ContinuationAddressOffset), out var corpusCode))
        {
            ShaderCorpus.RecordPlan(source, options, corpusCode, CorpusHostFlags(options));
        }

        if (options.TessellationHull is not null && source.Registered.Frontend is null)
        {
            program = program.FusedContinuationPc is null
                ? Gen5TessellationLowering.PrepareCombinedHull(program)
                : Gen5TessellationLowering.PrepareMergedHull(program,
                    checked(source.UserDataBase + (uint)source.UserData.Length - 2));
        }

        var dumpPlanning = CompiledShaderDump.ShouldWrite(source.Address, source.Hash);
        if (dumpPlanning) ShaderPlanningDump.WriteInput(source, program);
        EmbeddedVertexFetchPlan? fetch = null;
        ShaderVertexInput[] vertexInputs = [];
        if (source.Stage == ShaderStage.Vertex && options.VertexInfo is { FetchEmbedded: true } vertexInfo &&
            ShaderCompileRequest.AllowsEmbeddedVertexFetch(program, options.PrimitiveShader, options.MeshPerVertexParameterMask))
        {
            (fetch, vertexInputs, program) = PrepareEmbeddedFetch(program, vertexInfo, source.UserDataBase,
                (uint)source.UserData.Length, source.Hash, source.Address);
        }

        var preferHeapRecords = PrefersHeapRecords(source);
        var prepared = dumpPlanning ? null : TakePrepared(source, options, preferHeapRecords);
        ShaderResourcePlan plan;
        var deviceDataLoads = DeviceDataLoads.CountFor(source.Hash);
        var deviceDataGeneration = DeviceDataLoads.Generation;
        try
        {
            try
            {
                if (prepared is not null)
                {
                    program = prepared.Program;
                    // The prewarm extracts without a host. Without its policy the slots a table reserves count as images it
                    // names (NamedImages), and a program that reads three textures is replanned with heap records.
                    plan = WithHostPolicy(prepared.Plan);
                    plan.ReplanOversizedImageTables = _host.SupportsBindlessHeap;
                }
                else
                {
                    plan = ExtractPlan(source, options, program, fetch, preferHeapRecords, dumpPlanning);
                }
            }
            catch (ResourcePlanException) when (preferHeapRecords)
            {
                plan = ExtractPlan(source, options, program, fetch, preferHeapRecords: false, dumpPlanning);
            }
        }
        catch (ResourcePlanException exception)
        {
            if (dumpPlanning) ShaderPlanningDump.WriteFailure(source, exception.Message);
            throw new ShaderProgramRejectedException($"The shader resource plan is invalid: stage={source.Label} hash=0x{source.Hash:X16} shader=0x{source.Address:X16} error={exception.Message}.");
        }

        plan.RuntimeBufferFlags = ReadsBufferFlags(source);
        if (plan.NullBindlessDescriptorPcs.Count != 0)
        {
            Console.Error.WriteLine(
                $"[GPU][WARN] Bindless descriptors read as null: stage={source.Label} hash=0x{source.Hash:X16} shader=0x{source.Address:X16} " +
                $"pcs={string.Join(',', plan.NullBindlessDescriptorPcs.Select(pc => $"0x{pc:X}"))}");
        }

        var exclusiveOr = false;
        foreach (var instruction in program.Instructions)
        {
            exclusiveOr |= instruction.Opcode.Contains("Xor", StringComparison.Ordinal);
        }

        return new ProgramSourceEntry
        {
            Plan = plan,
            DeviceDataLoadCount = deviceDataLoads,
            DeviceDataGeneration = deviceDataGeneration,
            ReplanWithHeapRecords = (replanSource, replanOptions) =>
                ExtractPlan(replanSource, replanOptions, program, fetch, preferHeapRecords: true, dumpPlanning: false),
            Program = program,
            Prepared = prepared,
            HasBitwiseExclusiveOr = exclusiveOr,
            HasShaderCalls = program.Instructions.Any(instruction => instruction.Opcode == "SSwappcB64"),
            ConstantFill = source.Stage == ShaderStage.Compute ? ConstantFillDetector.Detect(program) : null,
            BoundedFill = source.Stage == ShaderStage.Compute ? BoundedFillDetector.Detect(program) : null,
            ImageFill = source.Stage == ShaderStage.Compute ? ImageFillDetector.Detect(program) : null,
            HtileMaskShader = source.Stage == ShaderStage.Compute && source.Registered.Frontend is null ? HtileMaskShader.Detect(program) : null,
            BoundedCopy = source.Stage == ShaderStage.Compute ? BoundedFillDetector.DetectCopy(program, source.Hash) : null,
            HtileMaskedFill = source.Stage == ShaderStage.Compute ? HtileMaskedFillDetector.Detect(program) : null,
            StoresUniformValues = source.Stage == ShaderStage.Compute && GuardedStoreDetector.StoresOnlyUniformValues(program),
            EmbeddedFetch = fetch,
            VertexInputs = vertexInputs,
        };
    }

    // The embedded vertex fetch of a vertex program: its plan, the fixed-function inputs it becomes, and the program
    // without the table loads they replace. The graphics prewarm prepares a recorded program the same way.
    private static (EmbeddedVertexFetchPlan Fetch, ShaderVertexInput[] Inputs, Gen5ShaderProgram Program) PrepareEmbeddedFetch(
        Gen5ShaderProgram program, VertexInputInfo info, uint userDataBase, uint userDataCount, ulong hash, ulong address)
    {
        var fetch = EmbeddedVertexFetchDetector.Detect(program, (int)userDataBase + info.FetchAttributeRegister,
            (int)userDataBase + info.FetchBufferRegister, userDataBase, userDataCount, waveSize: 32);
        return (fetch, BuildVertexInputs(fetch, info, hash, address), fetch.RemoveReplacedTableLoads(program));
    }

    // One fixed-function input per fetched attribute; later loads of the same attribute alias the first.
    private static ShaderVertexInput[] BuildVertexInputs(EmbeddedVertexFetchPlan fetch, VertexInputInfo info, ulong hash, ulong address)
    {
        var inputs = new List<ShaderVertexInput>();
        var inputByLocation = new Dictionary<int, int>();
        foreach (var load in fetch.Loads)
        {
            var location = -1;
            if ((uint)load.AttributeId < (uint)info.Attributes.Length &&
                info.Attributes[load.AttributeId].AttributeId == load.AttributeId)
            {
                location = load.AttributeId;
            }

            if (location < 0)
            {
                for (var index = 0; index < info.Attributes.Length; index++)
                {
                    if (info.Attributes[index].AttributeId == load.AttributeId &&
                        info.Attributes[index].RegisterCount >= load.Components)
                    {
                        location = index;
                        break;
                    }
                }
            }

            if (location < 0)
            {
                for (var index = 0; index < info.Attributes.Length; index++)
                {
                    if (info.Attributes[index].AttributeId == load.AttributeId)
                    {
                        location = index;
                        break;
                    }
                }
            }

            if (location < 0)
            {
                throw GpuFatal.Fatal(
                    $"The vertex program fetches an attribute the tables do not declare: hash=0x{hash:X16} shader=0x{address:X16} attribute={load.AttributeId} pc=0x{load.Pc:X}.");
            }

            var attribute = info.Attributes[location];
            var numberFormat = 0u;
            if (Gfx10UnifiedFormat.TryDecodeBuffer(attribute.Descriptor.Format, out _, out var decodedNumberFormat))
            {
                numberFormat = decodedNumberFormat;
            }

            var requiredComponents = 0u;
            var destinationSelect = attribute.Descriptor.DestinationSelectXYZW;
            for (uint component = 0; component < load.Components; component++)
            {
                var selector = (destinationSelect >> (int)(component * 3)) & 0x7u;
                if (selector is >= 4u and <= 7u)
                {
                    requiredComponents = Math.Max(requiredComponents, selector - 3u);
                    continue;
                }

                if (selector is 0u or 1u)
                {
                    continue;
                }

                throw GpuFatal.Fatal(
                    $"The vertex program uses an unsupported attribute destination selector: hash=0x{hash:X16} shader=0x{address:X16} attribute={load.AttributeId} pc=0x{load.Pc:X} component={component} selector={selector}.");
            }

            if (requiredComponents == 0)
            {
                throw GpuFatal.Fatal(
                    $"The vertex program fetches an attribute without a memory component: hash=0x{hash:X16} shader=0x{address:X16} attribute={load.AttributeId} pc=0x{load.Pc:X}.");
            }

            if (inputByLocation.TryGetValue(location, out var existingIndex))
            {
                var existing = inputs[existingIndex];
                ((List<uint>)existing.AliasPcs).Add(load.Pc);
                inputs[existingIndex] = existing with
                {
                    FetchComponentCount = Math.Max(existing.FetchComponentCount, load.Components),
                    ComponentCount = Math.Max(existing.ComponentCount, requiredComponents),
                };
                continue;
            }

            var aliasPcs = new List<uint>();
            inputByLocation.Add(location, inputs.Count);
            inputs.Add(new ShaderVertexInput(
                load.Pc,
                (uint)location,
                load.Components,
                requiredComponents,
                numberFormat,
                destinationSelect,
                attribute.FetchIndex != 0,
                aliasPcs));
        }

        return inputs.ToArray();
    }

    // The permutation a worker translated for this program, once it is done; until then the program is pending. A
    // translation for a layout or specialization the program has since left is dropped, and the current one starts.
    private ProgramPermutation TakeDeferredPermutation(ShaderSource source, StageCompileOptions options, ProgramSourceEntry entry,
        ResourceSpecialization specialization, uint pushDataCursor, ProgramKey key, bool sourceWasCached, ResourceSnapshot snapshot)
    {
        var plan = entry.Plan;
        if (_pendingTranslations.TryGetValue(source.Hash, out var pending))
        {
            if (!pending.Translation.IsCompleted)
            {
                throw new ShaderProgramPendingException();
            }

            _pendingTranslations.Remove(source.Hash);
            if (ReferenceEquals(pending.Entry, entry) && ReferenceEquals(pending.Plan, plan) && pending.Specialization.Equals(specialization) &&
                pending.PushDataCursor == pushDataCursor)
            {
                DeferredTranslation translation;
                try
                {
                    translation = pending.Translation.GetAwaiter().GetResult();
                }
                catch (ResourcePlanException exception)
                {
                    throw GpuFatal.Fatal($"The shader binding layout is invalid: stage={source.Label} hash=0x{source.Hash:X16} error={exception.Message}.");
                }

                return CompilePermutation(source, options, entry, specialization, pushDataCursor, key, sourceWasCached, snapshot, translation);
            }
        }

        var (program, compiler) = (entry.Program, _compiler);
        var (userDataBase, userDataCount) = (source.UserDataBase, (uint)source.UserData.Length);
        var current = options.ComputeInfo!;
        // The fields the request and the layout read, taken now: the dispatch may change its info once it moves on.
        var info = new ComputeInputInfo
        {
            ThreadsX = current.ThreadsX,
            ThreadsY = current.ThreadsY,
            ThreadsZ = current.ThreadsZ,
            DispatchThreadDimensions = current.DispatchThreadDimensions,
            WaveSize = current.WaveSize,
            LocalDataShareDwords = current.LocalDataShareDwords,
            IeeeMode = current.IeeeMode,
            ScratchDwords = current.ScratchDwords,
        };
        var systemRegisters = options.ComputeSystemRegisters;
        var (sharedInt64Atomics, execGuardElision, signedZeroInfNanPreserve, wave64Native, imageInt64Atomics) =
            (_host.SharedInt64AtomicsEnabled, _host.ExecGuardElisionEnabled, _host.ShaderSignedZeroInfNanPreserveFloat32Supported,
                _host.ComputeWave64SubgroupNative, _host.ImageInt64AtomicsEnabled);
        var bufferInt64Atomics = _host.BufferInt64AtomicsEnabled;
        var robustBufferAccess2 = _host.RobustBufferAccess2Enabled;
        var nativeFloat16 = _host.NativeFloat16Conversions;
        var fmaFloat16 = _host.SupportsFmaFloat16;
        var subgroupVotesAsBallots = _host.SubgroupVotesAsBallots;
        var nonUniformImages = _host.NonUniformSampledImageIndexingEnabled;
        var roundingModeRte = _host.ShaderRoundingModeRteFloat32Supported;
        var subgroup32 = _host.ComputeRunsOn32LaneSubgroups(current);
        var usesBufferLengths = source.Registered.Frontend?.RequiresExplicitBufferLengths ?? false;
        var tessellationHull = options.TessellationHull;
        var tessellationLaunch = options.Tessellation;
        var usesTessellationData = options.TessellationInfo is not null || tessellationHull is not null;
        var tableBlocks = UsesComputeTableBlock(plan, _host.TableBlocks);
        _pendingTranslations[source.Hash] = new(entry, plan, specialization, pushDataCursor, HostWorkScheduler.Shared.Run(() =>
        {
            var resources = ResourceMaterializer.ApplyTo(plan, specialization);
            var layout = AllocateLayout(program, plan, resources, userDataBase, userDataCount, pushDataCursor, info.DispatchThreadDimensions,
                usesBufferLengths: usesBufferLengths, usesTessellationData: usesTessellationData, tableBlocks: tableBlocks,
                usesLocalDataShareSpill: SpillsLocalDataShare(info, tessellationHull, _host.MaxComputeSharedMemoryBytes));
            var request = BuildComputeRequest(plan, resources, layout, info, systemRegisters, sharedInt64Atomics, execGuardElision,
                signedZeroInfNanPreserve, wave64Native, subgroup32, imageInt64Atomics, tessellation: tessellationLaunch,
                bufferInt64Atomics: bufferInt64Atomics, robustBufferAccess2: robustBufferAccess2, nativeFloat16Conversions: nativeFloat16,
                tessellationHull: tessellationHull, maxComputeSharedMemoryBytes: _host.MaxComputeSharedMemoryBytes,
                subgroupVotesAsBallots: subgroupVotesAsBallots, nonUniformSampledImageIndexing: nonUniformImages,
                roundingModeRteFloat32: roundingModeRte, fmaFloat16: fmaFloat16);
            var translated = TranslationDiskCache.TryTranslate(compiler, request,
                TranslationDiskCache.Key(key, userDataBase, specialization, pushDataCursor, request), out var compiled, out var error);
            return new DeferredTranslation(resources, layout, request, translated, compiled, error);
        }));
        throw new ShaderProgramPendingException();
    }

    // A native compute program with a full-range V# can require more bytes than a Vulkan storage descriptor can expose.
    // Use device addresses for that program's bindings. Ordinary compute keeps its descriptor bindings.
    private static bool UsesComputeTableBlock(ShaderResourcePlan plan, bool supported)
    {
        if (!supported || plan.NormalizeBufferDescriptor is not null)
        {
            return false;
        }

        foreach (var buffer in plan.Info.Buffers)
        {
            var recordCount = plan.DescriptorSources[(int)buffer.Source].Dwords[2];
            if (recordCount is { IsConstant: true, ConstantU32: uint.MaxValue })
            {
                return true;
            }
        }

        return false;
    }

    // The heap arrays each view of a program is read through (ShaderProgramInfo.HeapImageArrays), as the emitters pick them:
    // the array of the image's class, and the layered one beside it for a read that falls back to it (a volume read of a
    // record that holds a 2D texture, a size query encoded 1D).
    internal static uint[]? FindHeapImageArrays(ShaderCompileRequest request)
    {
        if (request.HeapImageByMemoryIndex.Count == 0)
        {
            return null;
        }

        var arrays = new uint[request.Bindings.HeapViewCount];
        foreach (var (memoryIndex, use) in request.HeapImageByMemoryIndex)
        {
            var resource = request.Memory[memoryIndex].Resource;
            var slot = resource < (uint)request.Resources.Info.Images.Count &&
                ImageDescriptorBinding.ForImage(request.Resources.Info.Images[(int)resource]) is { } kind
                    ? BindlessHeap.ImageSlot(kind)
                    : -1;
            if ((uint)use.View >= (uint)arrays.Length)
            {
                return null;
            }

            // An access whose array is not known may read any.
            arrays[use.View] |= slot < 0
                ? uint.MaxValue
                : (1u << slot) | (slot == BindlessHeap.VolumeSlot || slot == BindlessHeap.OneDimensionalSlot ? 1u << BindlessHeap.VolumeLayerSlot : 0);
        }

        return arrays;
    }

    // The sampler arrays each view of a program is read through (ShaderProgramInfo.HeapSamplerArrays), as the emitters pick
    // them: the comparison array for an image the program compares with, the plain one for any other.
    internal static uint[]? FindHeapSamplerArrays(ShaderCompileRequest request)
    {
        if (request.HeapSamplerByMemoryIndex.Count == 0)
        {
            return null;
        }

        var arrays = new uint[request.Bindings.HeapViewCount];
        foreach (var (memoryIndex, use) in request.HeapSamplerByMemoryIndex)
        {
            var resource = request.Memory[memoryIndex].Resource;
            if ((uint)use.View >= (uint)arrays.Length || resource >= (uint)request.Resources.Info.Images.Count)
            {
                return null;
            }

            arrays[use.View] |= 1u << (request.Resources.Info.Images[(int)resource].DepthCompare
                ? BindlessHeap.CompareSamplerSlot
                : BindlessHeap.SamplerSlot);
        }

        return arrays;
    }

    // The record tables a plan's device-descriptor stores read their V#s from (ShaderProgramInfo.RecordTableSources): only
    // when every table is a record table whose four V# words are, word for word, the descriptor of one buffer the program
    // binds (at the snapshot index that buffer's source has), and no device-descriptor store has another source.
    internal static RecordTableSource[]? FindRecordTableSources(ShaderResourcePlan plan)
    {
        var tables = plan.DeviceDescriptorTables;
        if (tables.Count == 0 || plan.UnplannedDeviceDescriptorWrites)
        {
            return null;
        }

        var sources = new RecordTableSource[tables.Count];
        for (var index = 0; index < tables.Count; index++)
        {
            var table = tables[index];
            if (table.RecordTable is not { Operands.Length: 4 } handle || table.RecordStride == 0 || table.FirstImmediate < 0)
            {
                return null;
            }

            var found = -1;
            var buffers = plan.Info.Buffers;
            for (var buffer = 0; buffer < buffers.Count && found < 0; buffer++)
            {
                if (buffers[buffer].Source != buffer || buffer >= plan.DescriptorSources.Count)
                {
                    continue;
                }

                var words = plan.DescriptorSources[buffer].Dwords;
                if (words.Length >= 4 && plan.Graph.Equivalent(words[0], handle.Operands[0]) &&
                    plan.Graph.Equivalent(words[1], handle.Operands[1]) && plan.Graph.Equivalent(words[2], handle.Operands[2]) &&
                    plan.Graph.Equivalent(words[3], handle.Operands[3]))
                {
                    found = buffer;
                }
            }

            if (found < 0)
            {
                return null;
            }

            sources[index] = new RecordTableSource(found, table.RecordStride, table.FirstImmediate);
        }

        return sources;
    }

    // ShaderProgramInfo.DeviceWritesOnlyThroughTables: the plan has device-descriptor tables and none of their stores is
    // unplanned; no callee or function buffer adds V#s of its own; no address handle is written; every device store (a
    // FLAT store outside guest memory writes none) is a device-descriptor one; and no shader call reaches unseen code.
    internal static bool DeviceWritesOnlyThroughTables(ShaderResourcePlan plan) =>
        plan.DeviceDescriptorTables.Count != 0 && !plan.UnplannedDeviceDescriptorWrites &&
        plan.CallRecordCallees.Count == 0 && plan.Graph.Program.FunctionBufferAccesses.Count == 0 &&
        plan.DeviceAddressRanges.All(static range => !range.Written) &&
        plan.Memory.Entries.Select((memory, index) => !memory.DeviceWrite || memory.OutsideGuestMemory || memory.DeviceDescriptor ||
            // A run-time V# is planned as a table too (DeviceAddressRangePlanner.PlanDescriptorTables), unless its count is
            // loaded on the GPU: that one's range is the dispatch's footprint.
            (memory.BufferDescriptor is { Provenance: BufferDescriptorProvenance.Runtime } &&
                plan.DeviceRecordCounts?.Contains(index) != true)).All(static planned => planned) &&
        !plan.Graph.Program.Instructions.Any(static instruction => instruction.Control is SharpEmu.ShaderCompiler.ShaderCallFaultControl);

    // ShaderProgramInfo.StoresNoGuestMemory: no instruction of the code stores or updates memory but in its own scratch and
    // the group's shared memory, and no call reaches code the plan does not have. Taken from the decoded accesses, so it
    // holds for every permutation, whatever branches one of them leaves out.
    internal static bool StoresNoGuestMemory(ShaderResourcePlan plan) =>
        plan.CallRecordCallees.Count == 0 && plan.CallRecords.Count == 0 && plan.Graph.Program.FunctionBufferAccesses.Count == 0 &&
        plan.Memory.Entries.All(static memory => memory.Access is MemoryAccess.None or MemoryAccess.Read ||
            memory.Kind is MemoryResourceKind.LocalDataShare or MemoryResourceKind.Scratch) &&
        !plan.Graph.Program.Instructions.Any(static instruction => instruction.Control is SharpEmu.ShaderCompiler.ShaderCallFaultControl);

    // ShaderProgramInfo.FixedStores, for a permutation whose buffers are the plan's, one for one.
    internal static FixedBufferStores.Run[]?[]? FindFixedStores(ShaderResourcePlan plan, ShaderResourceInfo permutation)
    {
        if (permutation.Buffers.Count != plan.Info.Buffers.Count)
        {
            return null;
        }

        for (var index = 0; index < permutation.Buffers.Count; index++)
        {
            if (permutation.Buffers[index].Source != plan.Info.Buffers[index].Source)
            {
                return null;
            }
        }

        return FixedBufferStores.Find(plan);
    }

    // Table blocks are for graphics stages: compute programs that read their buffers through them gave wrong results
    // or stalled, so compute programs keep descriptor buffer bindings.
    private bool UsesTableBlocks(ShaderStage stage) => UsesTableBlocks(_host, stage);

    private static bool UsesTableBlocks(IShaderPipelineHost host, ShaderStage stage) =>
        host.TableBlocks && stage is not (ShaderStage.Compute or ShaderStage.Mesh);

    // The task stage's payload words (upstream's SpirvMeshTask.PayloadWordCount and IndexedPayloadWordCount; Libs does not
    // reference the Vulkan compiler).
    private const uint MeshTaskPayloadWords = 4;
    private const uint MeshTaskIndexedPayloadWords = 7;
    private readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, byte> _degenerateCullingReported = new();

    private ProgramPermutation CompilePermutation(
        ShaderSource source,
        StageCompileOptions options,
        ProgramSourceEntry entry,
        ResourceSpecialization specialization,
        uint pushDataCursor,
        ProgramKey key,
        bool sourceWasCached,
        ResourceSnapshot snapshot,
        DeferredTranslation? deferred = null)
    {
        if (ShaderCorpus.Enabled && _codeCaptures.TryGetValue((source.Hash, source.CodeSize, source.ContinuationAddressOffset), out var corpusCode))
        {
            ShaderCorpus.RecordCompile(source, options, corpusCode, CorpusHostFlags(options), specialization, pushDataCursor);
        }

        var program = entry.Program;
        var plan = entry.Plan;
        SpecializedResourceInfo resources;
        BindingLayout layout;
        if (deferred is not null)
        {
            (resources, layout) = (deferred.Resources, deferred.Layout);
        }
        else
        {
            try
            {
                using var layoutScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.ProgramLayoutRequest);
                resources = ResourceMaterializer.ApplyTo(plan, specialization);
                layout = AllocateLayout(program, plan, resources, source.UserDataBase, (uint)source.UserData.Length, pushDataCursor,
                    source.Stage == ShaderStage.Compute && options.ComputeInfo!.DispatchThreadDimensions,
                    usesMeshDrawParameters: source.Stage == ShaderStage.Mesh, pushDataAtTop: PushDataAtTop(source.Stage),
                    tableBlocks: source.Stage == ShaderStage.Compute ? UsesComputeTableBlock(plan, _host.TableBlocks) : UsesTableBlocks(_host, source.Stage),
                    usesBufferLengths: source.Registered.Frontend?.RequiresExplicitBufferLengths ?? false,
                    usesTessellationData: options.TessellationInfo is not null || options.TessellationHull is not null,
                    usesObjectId: source.Stage == ShaderStage.Pixel && options.PixelOutputs.Any(static output => output.ObjectId != Gen5PixelObjectId.None),
                    usesQuadCoverage: options.PixelInfo is { QuadDrop: not QuadDrop.None },
                    usesLocalDataShareSpill: source.Stage == ShaderStage.Compute &&
                        SpillsLocalDataShare(options.ComputeInfo!, options.TessellationHull, _host.MaxComputeSharedMemoryBytes),
                    usesMeshLocalDataPool: UsesMeshLocalDataPool(_host, options.MeshInfo));
            }
            catch (ResourcePlanException exception)
            {
                throw GpuFatal.Fatal($"The shader binding layout is invalid: stage={source.Label} hash=0x{source.Hash:X16} error={exception.Message}.");
            }
        }

        ShaderCompileRequest request;
        using (RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.ProgramLayoutRequest))
        {
            request = deferred?.Request ?? BuildRequest(source, options, entry, resources, layout);
        }
        if (request.Mesh is { } mesh)
        {
            var limits = _host.MeshLimits;
            var parameterLocations = MeshShaderConfiguration.ParameterLocations(request);
            var parameterCount = parameterLocations.Length;
            var outputs = AuxiliaryPositionOutputs.Scan(request.Program, request.PositionExportControl);
            if (outputs.ClipCount > limits.MaxClipDistances || outputs.CullCount > limits.MaxCullDistances ||
                outputs.ClipCount + outputs.CullCount > limits.MaxCombinedClipAndCullDistances)
                throw new ShaderProgramRejectedException($"The mesh output exceeds a device distance limit: " +
                    $"clip={outputs.ClipCount}/{limits.MaxClipDistances} cull={outputs.CullCount}/{limits.MaxCullDistances} " +
                    $"combined={outputs.ClipCount + outputs.CullCount}/{limits.MaxCombinedClipAndCullDistances}.");
            var payloadBytes = MeshPayloadBytes(mesh);
            var sharedBytes = MeshDrawPlanner.SharedMemoryBytes(mesh.LocalDataShareDwords, mesh.OutputVertexCapacity, outputs.SharedWordsPerVertex);
            if (sharedBytes > limits.MaxSharedMemoryBytes || sharedBytes + payloadBytes > limits.MaxPayloadAndSharedMemoryBytes)
                throw new ShaderProgramRejectedException($"The mesh program exceeds device shared memory limits: bytes={sharedBytes} " +
                    $"payload={payloadBytes} shared_limit={limits.MaxSharedMemoryBytes} payload_shared_limit={limits.MaxPayloadAndSharedMemoryBytes}.");
            // The interface locations the module declares: position, the point size and each clip and cull distance element
            // per vertex, then CullPrimitive (unless the request culls with degenerate triangles), layer and viewport index
            // per primitive when written. No parameter location may lie past the limit either. The output memory below
            // packs the distances instead (AuxiliaryPositionOutputs.VertexLocations).
            var outputLocations = Math.Max(parameterCount + 1 + (int)outputs.InterfaceLocations +
                (mesh.CullsByDegenerateIndices ? 0 : 1) + (outputs.Layer ? 1 : 0) + (outputs.Viewport ? 1 : 0),
                parameterCount == 0 ? 0 : (int)parameterLocations[^1] + 1);
            if ((ulong)outputLocations * 4 > limits.MaxOutputComponents)
                throw new ShaderProgramRejectedException($"The mesh output exceeds the device component limit: " +
                    $"components={outputLocations * 4} limit={limits.MaxOutputComponents}.");
            // BuildMeshRequest already dropped the per-primitive cull output when the program did not fit with it (culled
            // primitives made degenerate instead): a Vulkan mesh shader reserves its whole declared output.
            var outputBytes = MeshOutputBytes(request, limits);
            if (outputBytes > limits.MaxOutputMemoryBytes || outputBytes + payloadBytes > limits.MaxPayloadAndOutputMemoryBytes)
                throw new ShaderProgramRejectedException($"The mesh output exceeds device memory limits: bytes={outputBytes} payload={payloadBytes} " +
                    $"output_limit={limits.MaxOutputMemoryBytes} payload_output_limit={limits.MaxPayloadAndOutputMemoryBytes} " +
                    $"vertices={mesh.OutputVertexCapacity} primitives={mesh.OutputPrimitiveCapacity} parameters={parameterCount} " +
                    $"auxiliary_locations={outputs.VertexLocations} layer={outputs.Layer} viewport={outputs.Viewport} " +
                    $"degenerate_culling={mesh.CullsByDegenerateIndices} hash=0x{source.Hash:X16} shader=0x{source.Address:X16} " +
                    $"input_primitives={mesh.InputPrimitiveCountPerWorkgroup} input_vertices={mesh.InputVertexCountPerWorkgroup} " +
                    $"lds_dwords={mesh.LocalDataShareDwords} point_size={outputs.PointSize} clip={outputs.ClipCount} cull={outputs.CullCount} " +
                    $"parameter_components=[{string.Join(' ', parameterLocations.Select(location => $"{location}:{ExportedComponents(request.Program, location):X}"))}].");
            // Reported once a program fits only without its cull output, and only when it does fit that way.
            if (mesh.CullsByDegenerateIndices && _degenerateCullingReported.TryAdd(source.Hash, 0))
            {
                var cullOutputBytes = (mesh with { CullsByDegenerateIndices = false }).OutputMemoryBytes(parameterCount,
                    limits.OutputPerVertexGranularity, limits.OutputPerPrimitiveGranularity, outputs.VertexLocations, outputs.Layer,
                    outputs.Viewport);
                Console.Error.WriteLine($"[GPU][INFO] The mesh program culls by degenerate indices to fit the device's output memory: " +
                    $"hash=0x{source.Hash:X16} bytes={cullOutputBytes} degenerate_bytes={outputBytes} output_limit={limits.MaxOutputMemoryBytes}.");
            }
        }
        var permutationDump = ShaderPermutationDump.WriteInputs(
            source, key, sourceWasCached, _programs.Keys, entry.Permutations,
            specialization, request, pushDataCursor, _nextProgramId + 1);
        IGuestCompiledShader? compiled;
        string error;
        bool translated;
        if (deferred is not null)
        {
            (translated, compiled, error) = (deferred.Translated, deferred.Compiled, deferred.Error);
        }
        else
        {
            using (RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.ProgramTranslation))
            {
                var translationKey = entry.Prepared is { } prepared && ReferenceEquals(prepared.Plan, plan)
                    ? prepared.TakeTranslationKey(specialization, layout.AllocationCursor, options.ComputeSystemRegisters)
                    : null;
                translated = TranslationDiskCache.TryTranslate(_compiler, request,
                    translationKey ?? TranslationDiskCache.Key(key, source.UserDataBase, specialization, layout.AllocationCursor, request),
                    out compiled, out error);
            }
        }

        if (!translated || compiled is null)
        {
            ShaderCallDump.Write(permutationDump, program, snapshot, plan.Memory, _host.TryReadCleanGuestWord);
            throw new ShaderProgramRejectedException($"The shader program cannot be compiled: stage={source.Label} hash=0x{source.Hash:X16} shader=0x{source.Address:X16} error={error}{DescribeCode(source.Address)}.");
        }

        ShaderCacheCounters.CountCompile();
        if (SharpEmu.HLE.BranchPathCounters.Enabled && request.PixelSampleZeroState != 0)
            SharpEmu.HLE.BranchPathCounters.Add(SharpEmu.HLE.BranchPathCounters.Path.SampleZeroPrograms);
        if (RenderPhaseProfile.Enabled && request.Mesh is not null && compiled.PayloadFileExtension == "spv")
        {
            var payload = compiled.Payload;
            var barriers = 0;
            var loops = 0;
            var elections = 0;
            var atomicOrs = 0;
            var loads = 0;
            var stores = 0;
            var instructions = 0;
            var functionInstructions = 0;
            var beforeFirstLoop = 0;
            var insideFunction = false;
            for (var offset = 20; offset < payload.Length;)
            {
                var instruction = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(offset));
                var wordCount = (int)(instruction >> 16);
                if (wordCount == 0 || wordCount > (payload.Length - offset) / 4) break;
                instructions++;
                // SPIR-V opcode numbers: Libs does not reference the Vulkan shader compiler.
                switch (instruction & 0xffff)
                {
                    case 54: insideFunction = true; break; // OpFunction
                    case 56: insideFunction = false; break; // OpFunctionEnd
                    case 224: barriers++; break; // OpControlBarrier
                    case 246: // OpLoopMerge
                        if (loops == 0) beforeFirstLoop = functionInstructions;
                        loops++;
                        break;
                    case 333: elections++; break; // OpGroupNonUniformElect
                    case 241: atomicOrs++; break; // OpAtomicOr
                    case 61: loads++; break; // OpLoad
                    case 62: stores++; break; // OpStore
                }
                if (insideFunction) functionInstructions++;
                offset += wordCount * 4;
            }
            Console.Error.WriteLine($"[PERF][MESH_COMPILE] hash=0x{source.Hash:X16} bytes={payload.Length} " +
                $"static_barriers={barriers} static_loops={loops} static_elections={elections} static_atomic_or={atomicOrs} " +
                $"static_instructions={instructions} static_loads={loads} static_stores={stores} " +
                $"static_before_first_loop={beforeFirstLoop} " +
                $"bound_format_specialization=enabled buffer_formats={string.Join(',', resources.Info.Buffers.Select(buffer => buffer.DescriptorFormat))}");
        }
        if (resources.Info.UsesDeviceAddresses)
        {
            ShaderCacheCounters.CountDeviceAddressProgram();
            if (VideoOut.BufferUploadProfile.Enabled || SharpEmu.HLE.GpuMemory.GuestGpuMemoryHook.TraceEnabled)
            {
                var accesses = plan.Memory.Entries.Where(memory => !memory.PlanningOnly &&
                    memory.Kind is MemoryResourceKind.ScalarAddress or MemoryResourceKind.Flat or MemoryResourceKind.Global).ToArray();
                var instructions = accesses.Select(memory => $"0x{memory.Pc:X}:{memory.Kind}:{memory.Access}").Distinct().ToArray();
                Console.Error.WriteLine($"[PERF][DEVICE_ADDRESS_PROGRAM] stage={source.Stage} hash=0x{source.Hash:X16} " +
                    $"address=0x{source.Address:X16} accesses={accesses.Length} " +
                    $"bounded_ranges={plan.DeviceAddressRanges.Count(range => range.Bounded && range.Plannable)} " +
                    $"unbounded_ranges={plan.DeviceAddressRanges.Count(range => !range.Bounded || !range.Plannable)} " +
                    $"instructions={string.Join(',', instructions.Take(32))} omitted={Math.Max(0, instructions.Length - 32)}");
            }
        }

        if (!layout.UsesPushData)
        {
            ShaderCacheCounters.CountShaderDataFallback();
        }

        _compiler.CountShaderCompilation();
        // Payload is made on each read (the Metal one encodes the whole source), so only
        // for a dump that is on.
        if (permutationDump is not null)
        {
            ShaderPermutationDump.WriteModule(permutationDump, compiled.Payload, compiled.PayloadFileExtension);
        }

        CompiledShaderDump.Write(source.Label, source.Address, source.Hash, compiled, program);
        var id = Interlocked.Increment(ref _nextProgramId);
        var module = _host.CreateShaderModule(compiled, source.Stage, source.Hash, id);
        var info = CreateProgramInfo(source, entry, resources, specialization, layout, request, compiled.InputLocationMask, compiled.FlattenedTableMinimumWords);
        if (source.Stage != ShaderStage.Compute &&
            _host.GraphicsPrewarm is { } graphicsPrewarm &&
            _codeCaptures.TryGetValue((source.Hash, source.CodeSize, source.ContinuationAddressOffset), out var graphicsCapture))
        {
            graphicsPrewarm.Record(
                graphicsCapture,
                ShaderCorpus.Create(source, options, graphicsCapture, CorpusHostFlags(options), specialization, pushDataCursor));
        }

        if (source.Stage == ShaderStage.Pixel)
        {
            _host.PixelProgramCreated(info, module);
            // A host with its own graphics prewarm list (GraphicsPrewarm) records there; a pixel program built with the
            // fork's per-vertex inputs is not one the record's options reproduce.
            if (_host.GraphicsPrewarm is null && _host.ShaderPrewarm is { } pixelPrewarm && options.PixelInfo is { } pixelInfo &&
                !entry.HasShaderCalls && !options.PerVertexInputsFromPrimitive && !options.ManualInterpolation &&
                _codeCaptures.TryGetValue((source.Hash, source.CodeSize, source.ContinuationAddressOffset), out var pixelCapture))
            {
                var pixelRecord = new PixelPrewarmRecord
                {
                    Hash = source.Hash,
                    CodeSize = source.CodeSize,
                    Address = pixelCapture.Address,
                    ContinuationAddressOffset = source.ContinuationAddressOffset,
                    UserDataBase = source.UserDataBase,
                    UserDataCount = (uint)source.UserData.Length,
                    PushDataCursor = pushDataCursor,
                    Info = pixelInfo,
                    Outputs = [.. options.PixelOutputs],
                    InputEnable = options.PixelInputEnable,
                    InputAddress = options.PixelInputAddress,
                    PerPixelSampleInputs = options.PixelPerPixelSampleInputs,
                    SampleZeroState = options.PixelSampleZeroState,
                    ProvokingVertexLast = options.PixelProvokingVertexLast,
                    Specialization = (snapshot?.CompactImageSpecialization ?? specialization).Clone(),
                    DeviceRecordCounts = plan.DeviceRecordCounts is not null,
                    PreferHeapRecords = plan.PreferredHeapRecords,
                };
                pixelPrewarm.RecordPixel(pixelCapture, pixelRecord);
            }
        }

        // Vertex and mesh programs, for the graphics prewarm; the host records their parts' states under the identity. The
        // part of a task-launched mesh program also takes the generic task stage, which its record determines (TaskLaunch).
        // As for pixel programs, not on a host with its own graphics prewarm list, and not with the fork's vertex options the
        // record does not carry (primitive shader, interpolants, tessellation).
        if (source.Stage is ShaderStage.Vertex or ShaderStage.Mesh && _host.GraphicsPrewarm is null && _host.ShaderPrewarm is { } vertexPrewarm &&
            !entry.HasShaderCalls && options.PrimitiveShader is null && options.VertexInterpolants.Count == 0 &&
            options.MeshPerVertexParameterMask == 0 && options.Tessellation is null && options.TessellationInfo is null &&
            _codeCaptures.TryGetValue((source.Hash, source.CodeSize, source.ContinuationAddressOffset), out var vertexCapture))
        {
            var identity = vertexPrewarm.RecordVertex(vertexCapture, new VertexPrewarmRecord
            {
                Mesh = source.Stage == ShaderStage.Mesh,
                Hash = source.Hash,
                CodeSize = source.CodeSize,
                Address = vertexCapture.Address,
                ContinuationAddressOffset = source.ContinuationAddressOffset,
                UserDataBase = source.UserDataBase,
                UserDataCount = (uint)source.UserData.Length,
                PushDataCursor = layout.AllocationCursor,
                VertexInfo = options.VertexInfo,
                MeshInfo = options.MeshInfo,
                RequiredVertexOutputCount = options.RequiredVertexOutputCount,
                PackedParameterMask = options.PackedParameterMask,
                MeshOutputLocationMask = options.MeshOutputLocationMask,
                Specialization = (snapshot?.CompactImageSpecialization ?? specialization).Clone(),
                DeviceRecordCounts = plan.DeviceRecordCounts is not null,
                PreferHeapRecords = plan.PreferredHeapRecords,
            });
            _host.VertexProgramRecorded(module, identity);
        }

        if (source.Stage == ShaderStage.Compute && options.TessellationHull is null &&
            _host.ShaderPrewarm is { } prewarm &&
            (!Gen5ShaderCallLinker.IsLinked(program) || entry.LinkedPrewarm is not null) &&
            _codeCaptures.TryGetValue((source.Hash, source.CodeSize, source.ContinuationAddressOffset), out var capture))
        {
            prewarm.RecordCompute(capture, new ComputePrewarmRecord
            {
                Hash = source.Hash,
                CodeSize = source.CodeSize,
                Address = capture.Address,
                ContinuationAddressOffset = source.ContinuationAddressOffset,
                UserDataBase = source.UserDataBase,
                UserDataCount = (uint)source.UserData.Length,
                PushDataCursor = pushDataCursor,
                Info = options.ComputeInfo!,
                SystemRegisters = options.ComputeSystemRegisters,
                Specialization = (snapshot?.CompactImageSpecialization ?? specialization).Clone(),
                Linked = entry.LinkedPrewarm,
                DeviceRecordCounts = plan.DeviceRecordCounts is not null,
                PreferHeapRecords = plan.PreferredHeapRecords,
            });
        }

        // A host with its own graphics prewarm list (Metal, GraphicsPrewarm above) records its stages there; the upstream
        // stage records do not carry the fork's vertex options (primitive shader, interpolants, tessellation launch).
        if (source.Stage is ShaderStage.Vertex or ShaderStage.Pixel && options.TessellationInfo is null && options.Tessellation is null &&
            !entry.HasShaderCalls && _host.GraphicsPrewarm is null &&
            _host.ShaderPrewarm is { } stagePrewarm &&
            _programs.TryGetValue(key, out var canonical) && ReferenceEquals(canonical, entry) &&
            _codeCaptures.TryGetValue((source.Hash, source.CodeSize, source.ContinuationAddressOffset), out var stageCapture))
        {
            stagePrewarm.RecordStage(stageCapture, module, new StagePrewarmRecord
            {
                Stage = source.Stage,
                CodeKey = stageCapture.Key,
                Registered = source.Registered with
                {
                    CodeAddress = stageCapture.Address,
                    ContinuationAddress = source.Registered.IsFused ? stageCapture.Address + source.ContinuationAddressOffset : 0,
                },
                Hash = source.Hash,
                UserDataBase = source.UserDataBase,
                UserDataCount = (uint)source.UserData.Length,
                PushDataCursor = pushDataCursor,
                Options = options,
                Specialization = snapshot?.CompactImageSpecialization ?? specialization,
                PreferHeapRecords = plan.PreferredHeapRecords,
            });
        }

        return new ProgramPermutation
        {
            Plan = plan,
            Specialization = specialization,
            Program = info,
            Handle = new ShaderProgram(id, module),
        };
    }

    // The vertex or domain request of a program; the prewarm (TryCompileVertexPrewarm) builds the same one.
    private static ShaderCompileRequest BuildVertexRequest(IShaderPipelineHost host, ShaderResourcePlan plan,
        SpecializedResourceInfo resources, BindingLayout layout, StageCompileOptions options, ShaderVertexInput[] vertexInputs,
        bool tessellationEvaluation = false)
    {
        var info = options.VertexInfo!;
        return new ShaderCompileRequest(plan, resources, layout)
        {
            WaveSize = 32,
            TraceDeviceAddressFaults = SharpEmu.HLE.GpuMemory.GuestGpuMemoryHook.TraceEnabled && plan.Info.UsesDeviceAddresses,
            IeeeMode = info.IeeeMode,
            FloatMode = info.FloatMode,
            Dx10Clamp = info.Dx10Clamp,
            ScratchDwords = info.ScratchDwords,
            EnableGraphicsSubgroupOperations = !tessellationEvaluation && host.GraphicsSubgroupOperationsEnabled,
            SupportsSharedInt64Atomics = host.SharedInt64AtomicsEnabled,
            SupportsImageInt64Atomics = host.ImageInt64AtomicsEnabled,
            SupportsBufferInt64Atomics = host.BufferInt64AtomicsEnabled,
            SupportsShaderDeviceClock = host.ShaderDeviceClockEnabled,
            SupportsNonUniformSampledImageIndexing = host.NonUniformSampledImageIndexingEnabled,
            ShaderSignedZeroInfNanPreserveFloat32Supported = host.ShaderSignedZeroInfNanPreserveFloat32Supported,
            ShaderRoundingModeRteFloat32Supported = host.ShaderRoundingModeRteFloat32Supported,
            RobustBufferAccess2 = host.RobustBufferAccess2Enabled,
            NativeFloat16Conversions = host.NativeFloat16Conversions,
            SupportsFmaFloat16 = host.SupportsFmaFloat16,
            SubgroupVotesAsBallots = host.SubgroupVotesAsBallots,
            RequiredVertexOutputCount = options.RequiredVertexOutputCount,
            PrimitiveShader = options.PrimitiveShader,
            PackedParameterMask = options.PackedParameterMask,
            Tessellation = options.Tessellation,
            TessellationInfo = options.TessellationInfo,
            MeshPerVertexParameterMask = options.MeshPerVertexParameterMask,
            MeshOutputLocationMask = options.MeshOutputLocationMask,
            VertexInterpolants = options.VertexInterpolants,
            VertexInputs = vertexInputs,
            PositionExportControl = info.PositionExportControl,
            SupportsClipDistance = host.ClipDistanceEnabled,
            SupportsDrawParameters = host.ShaderDrawParametersSupported,
            StartInstanceUserData = info.StartInstanceUserData,
            BaseVertexUserData = info.BaseVertexUserData,
            ClipSpace = ToShaderClipSpace(info.ClipSpace),
        };
    }

    // The mesh request of a program; the prewarm (TryCompileVertexPrewarm) builds the same one. A program whose outputs
    // do not fit the device's output memory with a CullPrimitiveEXT output culls with degenerate triangles instead (the
    // limit check then judges that form); every program that fits keeps its translation.
    private static ShaderCompileRequest BuildMeshRequest(IShaderPipelineHost host, ShaderResourcePlan plan,
        SpecializedResourceInfo resources, BindingLayout layout, StageCompileOptions options)
    {
        var request = BuildMeshRequest(host, plan, resources, layout, options, degenerateCulledPrimitives: false);
        var limits = host.MeshLimits;
        return limits.OutputPerVertexGranularity == 0 || limits.OutputPerPrimitiveGranularity == 0 || MeshOutputsFit(request, limits)
            ? request
            : BuildMeshRequest(host, plan, resources, layout, options, degenerateCulledPrimitives: true);
    }

    // The output storage of a mesh request as the device limit counts it (MeshShaderConfiguration.OutputMemoryBytes).
    private static ulong MeshOutputBytes(ShaderCompileRequest request, MeshShaderLimits limits)
    {
        var outputs = AuxiliaryPositionOutputs.Scan(request.Program, request.PositionExportControl);
        return request.Mesh!.Value.OutputMemoryBytes(MeshShaderConfiguration.ParameterLocations(request).Length,
            limits.OutputPerVertexGranularity, limits.OutputPerPrimitiveGranularity, outputs.VertexLocations, outputs.Layer, outputs.Viewport);
    }

    private static bool UsesMeshLocalDataPool(IShaderPipelineHost host, MeshDrawConfiguration? mesh) =>
        mesh is not null && host.MeshLimits.FastSharedMemoryBytes is var fast and not 0 && mesh.Geometry.LocalDataShareDwords * sizeof(uint) is var bytes &&
        bytes > fast && bytes <= MeshLocalDataPool.SlotBytes;

    private static uint MeshPayloadBytes(MeshShaderConfiguration mesh) =>
        !mesh.TaskLaunched ? 0u : (mesh.TaskIndexed ? MeshTaskIndexedPayloadWords : MeshTaskPayloadWords) * 4;

    private static bool MeshOutputsFit(ShaderCompileRequest request, MeshShaderLimits limits)
    {
        var bytes = MeshOutputBytes(request, limits);
        return bytes <= limits.MaxOutputMemoryBytes &&
            bytes + MeshPayloadBytes(request.Mesh!.Value) <= limits.MaxPayloadAndOutputMemoryBytes;
    }

    private static ShaderCompileRequest BuildMeshRequest(IShaderPipelineHost host, ShaderResourcePlan plan,
        SpecializedResourceInfo resources, BindingLayout layout, StageCompileOptions options, bool degenerateCulledPrimitives)
    {
        var info = options.MeshInfo!;
        return new ShaderCompileRequest(plan, resources, layout)
        {
            WaveSize = info.Geometry.WaveSize,
            TraceDeviceAddressFaults = SharpEmu.HLE.GpuMemory.GuestGpuMemoryHook.TraceEnabled && plan.Info.UsesDeviceAddresses,
            IeeeMode = info.Geometry.IeeeMode,
            ScratchDwords = info.Geometry.ScratchDwords,
            EnableGraphicsSubgroupOperations = host.GraphicsSubgroupOperationsEnabled,
            SupportsImageInt64Atomics = host.ImageInt64AtomicsEnabled,
            SupportsBufferInt64Atomics = host.BufferInt64AtomicsEnabled,
            SupportsShaderDeviceClock = host.ShaderDeviceClockEnabled,
            SupportsNonUniformSampledImageIndexing = host.NonUniformSampledImageIndexingEnabled,
            RobustBufferAccess2 = host.RobustBufferAccess2Enabled,
            NativeFloat16Conversions = host.NativeFloat16Conversions,
            SupportsFmaFloat16 = host.SupportsFmaFloat16,
            SubgroupVotesAsBallots = host.SubgroupVotesAsBallots,
            RequiredVertexOutputCount = options.RequiredVertexOutputCount,
            PositionExportControl = info.Geometry.PositionExportControl,
            PackedParameterMask = options.PackedParameterMask,
            MeshOutputLocationMask = options.MeshOutputLocationMask,
            ClipSpace = ToShaderClipSpace(info.Geometry.ClipSpace),
            LocalSizeX = info.Geometry.ThreadsPerGroup,
            Mesh = new MeshShaderConfiguration(info.Geometry.OutputVertexCapacity, info.Geometry.OutputPrimitiveCapacity,
                info.Geometry.ProvokingVertex, info.Geometry.InputPrimitiveCountPerWorkgroup, info.Geometry.InputVertexCountPerWorkgroup,
                info.Geometry.LocalDataShareDwords, info.Geometry.InputTriangleStrip, info.Execution.DeviceSubgroupLaneCount,
                info.Geometry.InputPointList, info.Geometry.InputLineList, TaskLaunched: info.Geometry.TaskLaunched,
                CullsByDegenerateIndices: degenerateCulledPrimitives,
                ExportRingItemSize: info.Geometry.ExportRingItemSize.GetValueOrDefault(4u),
                TaskIndexed: info.Geometry.TaskIndexed,
                IndexGroups: MeshIndexGroups.Enabled && !info.Geometry.TaskLaunched && !info.Geometry.InputTriangleStrip &&
                    !info.Geometry.InputPointList && !info.Geometry.InputLineList),
        };
    }

    // The pixel request of a program; the prewarm (TryCompilePixelPrewarm) builds the same one.
    private static ShaderCompileRequest BuildPixelRequest(IShaderPipelineHost host, ShaderResourcePlan plan,
        SpecializedResourceInfo resources, BindingLayout layout, StageCompileOptions options)
    {
        var info = options.PixelInfo!;
        var interpolators = new uint[info.InputCount];
        Array.Copy(info.InterpolatorSettings, interpolators, interpolators.Length);
        return new ShaderCompileRequest(plan, resources, layout)
        {
            WaveSize = 32,
            TraceDeviceAddressFaults = SharpEmu.HLE.GpuMemory.GuestGpuMemoryHook.TraceEnabled && plan.Info.UsesDeviceAddresses,
            IeeeMode = info.IeeeMode,
            FloatMode = info.FloatMode,
            Dx10Clamp = info.Dx10Clamp,
            PixelGuestWave32 = info.GuestWave32,
            ScratchDwords = info.ScratchDwords,
            EnableGraphicsSubgroupOperations = host.GraphicsSubgroupOperationsEnabled,
            SupportsSharedInt64Atomics = host.SharedInt64AtomicsEnabled,
            SupportsImageInt64Atomics = host.ImageInt64AtomicsEnabled,
            SupportsBufferInt64Atomics = host.BufferInt64AtomicsEnabled,
            SupportsShaderDeviceClock = host.ShaderDeviceClockEnabled,
            SupportsNonUniformSampledImageIndexing = host.NonUniformSampledImageIndexingEnabled,
            ShaderSignedZeroInfNanPreserveFloat32Supported = host.ShaderSignedZeroInfNanPreserveFloat32Supported,
            ShaderRoundingModeRteFloat32Supported = host.ShaderRoundingModeRteFloat32Supported,
            RobustBufferAccess2 = host.RobustBufferAccess2Enabled,
            NativeFloat16Conversions = host.NativeFloat16Conversions,
            SupportsFmaFloat16 = host.SupportsFmaFloat16,
            SubgroupVotesAsBallots = host.SubgroupVotesAsBallots,
            PixelOutputs = options.PixelOutputs,
            PixelDepthExportEnable = info.DepthExportEnable,
            PixelDepthExportFormat = info.DepthExportFormat,
            PixelStencilExportEnable = info.StencilExportEnable,
            PixelStencilRefExportEnable = info.StencilRefExportEnable,
            SupportsShaderStencilExport = host.ShaderStencilExportSupported,
            PixelSampleMaskExportEnable = info.SampleMaskExportEnable,
            PixelEarlyDepth = info.EarlyDepth,
            PixelQuadSamples = info.QuadDrop.HasFlag(QuadDrop.Samples),
            PixelInputEnable = options.PixelInputEnable,
            PixelPerPixelSampleInputs = options.PixelPerPixelSampleInputs,
            PixelSampleZeroState = options.PixelSampleZeroState,
            PixelProvokingVertexLast = options.PixelProvokingVertexLast,
            PixelFrontFaceAllBits = info.FrontFaceAllBits,
            PixelCustomInterpolationMask = info.CustomInterpolationMask,
            SupportsPerVertexPixelInputs = host.PerVertexPixelInputsSupported,
            PixelPerVertexInputsFromPrimitive = options.PerVertexInputsFromPrimitive,
            PixelManualInterpolation = options.ManualInterpolation,
            PixelInputAddress = options.PixelInputAddress,
            PixelInputCntl = interpolators,
            MipStatisticsSubgroupReduction = host.MipStatisticsSubgroupReduction,
            SubgroupArithmetic = host.PixelSubgroupArithmetic,
            FragmentSubgroupQuad = host.FragmentSubgroupQuad,
        };
    }

    private ShaderCompileRequest BuildRequest(
        ShaderSource source,
        StageCompileOptions options,
        ProgramSourceEntry entry,
        SpecializedResourceInfo resources,
        BindingLayout layout)
    {
        var sharedInt64Atomics = _host.SharedInt64AtomicsEnabled;
        var imageInt64Atomics = _host.ImageInt64AtomicsEnabled;
        var bufferInt64Atomics = _host.BufferInt64AtomicsEnabled;
        var shaderDeviceClock = _host.ShaderDeviceClockEnabled;
        var signedZeroInfNanPreserve = _host.ShaderSignedZeroInfNanPreserveFloat32Supported;
        switch (source.Stage)
        {
            case ShaderStage.Vertex:
            case ShaderStage.TessellationEvaluation:
                return BuildVertexRequest(_host, entry.Plan, resources, layout, options, entry.VertexInputs,
                    tessellationEvaluation: source.Stage == ShaderStage.TessellationEvaluation);

            case ShaderStage.Pixel:
                return BuildPixelRequest(_host, entry.Plan, resources, layout, options);

            case ShaderStage.Mesh:
                return BuildMeshRequest(_host, entry.Plan, resources, layout, options);

            default:
                return BuildComputeRequest(entry.Plan, resources, layout, options.ComputeInfo!, options.ComputeSystemRegisters,
                    sharedInt64Atomics, _host.ExecGuardElisionEnabled, signedZeroInfNanPreserve, _host.ComputeWave64SubgroupNative,
                    _host.ComputeRunsOn32LaneSubgroups(options.ComputeInfo!), imageInt64Atomics, shaderDeviceClock,
                    bufferInt64Atomics, _host.RobustBufferAccess2Enabled, _host.NativeFloat16Conversions, options.Tessellation,
                    options.TessellationHull,
                    _host.MaxComputeSharedMemoryBytes, _host.SubgroupVotesAsBallots, _host.NonUniformSampledImageIndexingEnabled,
                    _host.ShaderRoundingModeRteFloat32Supported, _host.SupportsFmaFloat16);
        }
    }

    // The program's half of the guest viewport transform and clip-space conventions.
    private static ShaderClipSpaceTransform ToShaderClipSpace(in ClipSpaceTransform clipSpace) =>
        new(
            clipSpace.Enabled,
            clipSpace.ScaleX,
            clipSpace.ScaleY,
            clipSpace.OffsetX,
            clipSpace.OffsetY,
            clipSpace.HalfExtentX,
            clipSpace.HalfExtentY)
        {
            DepthNegativeOneToOne = clipSpace.DepthNegativeOneToOne,
            PositionYDown = clipSpace.PositionYDown,
            PositionXMirror = clipSpace.PositionXMirror,
            DepthPlanes = clipSpace.DepthPlanes,
            UserClipPlanes = clipSpace.UserClipPlanes,
            UserClipPlanesCullOnly = clipSpace.UserClipPlanesCullOnly,
            XyPreDivided = clipSpace.XyPreDivided,
            ZPreDivided = clipSpace.ZPreDivided,
            WReciprocal = clipSpace.WReciprocal,
            DepthRemap = clipSpace.DepthRemap,
            DepthScale = clipSpace.DepthScale,
            DepthOffset = clipSpace.DepthOffset,
        };
    // The budget within which a program's images bind one per slot, whatever descriptors a draw repeats (StableImageBindings).
    // Storage image selects as shader data (RuntimeImageSwizzle, SHARPEMU_RUNTIME_IMAGE_SWIZZLE) only where the host's
    // translator implements them (IShaderPipelineHost.RuntimeImageSwizzlesSupported); elsewhere the select stays in the
    // specialization as before.
    private static bool RuntimeImageSwizzles(IShaderPipelineHost host) => host.RuntimeImageSwizzlesSupported && RuntimeImageSwizzle.Enabled;

    private static StableImageDescriptorLimits StableImageLimits(IShaderPipelineHost host, ShaderStage stage) =>
        stage == ShaderStage.Compute ? host.ComputeImageDescriptorLimits : host.GraphicsImageDescriptorLimits;

    private static BindingLayout AllocateLayout(Gen5ShaderProgram program, ShaderResourcePlan plan, SpecializedResourceInfo resources,
        uint userDataBase, uint userDataCount, uint pushDataCursor, bool usesDispatchThreadLimits, bool usesMeshDrawParameters = false,
        bool pushDataAtTop = false, bool usesBufferLengths = false, bool usesTessellationData = false, bool tableBlocks = false,
        bool usesObjectId = false, bool usesLocalDataShareSpill = false, bool usesMeshLocalDataPool = false,
        bool usesQuadCoverage = false) =>
        BindingLayout.Allocate(
            resources.Info,
            BindingLayout.CollectUserDataRegisters(program, userDataBase, userDataCount, plan.Graph.ExcludedUserDataRegisters),
            BindingLayout.UsesGlobalDataShare(program),
            ShaderCompileRequest.RequiresFlattenedTable(plan, resources),
            BindingLayout.ReadsShaderBase(program),
            pushDataCursor,
            usesDispatchThreadLimits: usesDispatchThreadLimits,
            usesMeshDrawParameters: usesMeshDrawParameters,
            callArgumentCount: BindingLayout.CountCallArguments(program),
            callTargetCount: BindingLayout.CountCallTargets(program),
            pushDataAtTop: pushDataAtTop,
            usesBufferLengths: usesBufferLengths,
            usesTessellationData: usesTessellationData, tableBlock: tableBlocks, usesObjectId: usesObjectId,
            usesLocalDataShareSpill: usesLocalDataShareSpill, usesMeshLocalDataPool: usesMeshLocalDataPool, usesQuadCoverage: usesQuadCoverage);

    // A compute program whose LDS does not fit the device's shared memory keeps it in device memory (LocalDataShareSpill).
    // A merged hull program keeps its LDS ring path. What a backend's own wave emulation adds to shared memory is not
    // counted here (upstream asks its SPIR-V translator, ComputeLdsSpills, for its wave64 exchange words): this library
    // knows no backend, and MSL exchanges between the simdgroups of a wave another way. A translator whose extra words do
    // not fit beside the LDS refuses the program.
    private static bool SpillsLocalDataShare(ComputeInputInfo info, Gen5TessellationHullInfo? tessellationHull, uint maxComputeSharedMemoryBytes) =>
        tessellationHull is null && LocalDataShareSpill.Required(info.LocalDataShareDwords, maxComputeSharedMemoryBytes);

    private static ShaderCompileRequest BuildComputeRequest(ShaderResourcePlan plan, SpecializedResourceInfo resources, BindingLayout layout,
        ComputeInputInfo info, Gen5ComputeSystemRegisters? systemRegisters, bool sharedInt64Atomics, bool execGuardElision,
        bool signedZeroInfNanPreserve, bool hostWave64Supported = false, bool hostComputeSubgroup32 = false,
        bool imageInt64Atomics = false, bool shaderDeviceClock = false, bool bufferInt64Atomics = false,
        bool robustBufferAccess2 = false, bool nativeFloat16Conversions = false, Gen5TessellationLaunch? tessellation = null,
        Gen5TessellationHullInfo? tessellationHull = null,
        uint maxComputeSharedMemoryBytes = ShaderCompileRequest.OfflineComputeSharedMemoryBytes, bool subgroupVotesAsBallots = false,
        bool nonUniformSampledImageIndexing = false, bool roundingModeRteFloat32 = false, bool fmaFloat16 = false) =>
        new(plan, resources, layout)
        {
            Tessellation = tessellation,
            WaveSize = info.WaveSize,
            TessellationHull = tessellationHull,
            CooperativeWave64Workgroup = tessellationHull is not null,
            HostWave64Supported = info.WaveSize == 64 && hostWave64Supported,
            HostComputeSubgroup32 = info.WaveSize == 64 && !hostWave64Supported && hostComputeSubgroup32,
            MaxComputeSharedMemoryBytes = maxComputeSharedMemoryBytes,
            EnableExecGuardElision = info.WaveSize != 64 || execGuardElision,
            IeeeMode = info.IeeeMode,
            FloatMode = info.FloatMode,
            Dx10Clamp = info.Dx10Clamp,
            TraceDeviceAddressFaults = SharpEmu.HLE.GpuMemory.GuestGpuMemoryHook.TraceEnabled && plan.Info.UsesDeviceAddresses,
            ScratchDwords = info.ScratchDwords,
            SupportsSharedInt64Atomics = sharedInt64Atomics,
            SupportsImageInt64Atomics = imageInt64Atomics,
            SupportsBufferInt64Atomics = bufferInt64Atomics,
            SupportsShaderDeviceClock = shaderDeviceClock,
            SupportsNonUniformSampledImageIndexing = nonUniformSampledImageIndexing,
            ShaderSignedZeroInfNanPreserveFloat32Supported = signedZeroInfNanPreserve,
            ShaderRoundingModeRteFloat32Supported = roundingModeRteFloat32,
            RobustBufferAccess2 = robustBufferAccess2,
            NativeFloat16Conversions = nativeFloat16Conversions,
            SupportsFmaFloat16 = fmaFloat16,
            SubgroupVotesAsBallots = subgroupVotesAsBallots,
            ComputeSystemRegisters = systemRegisters,
            LocalDataShareDwords = info.LocalDataShareDwords,
            LocalSizeX = Math.Max(info.ThreadsX, 1),
            LocalSizeY = Math.Max(info.ThreadsY, 1),
            LocalSizeZ = Math.Max(info.ThreadsZ, 1),
        };

    // Rebuilds the compile request of a corpus record through the same plan, layout and request builders
    // a live draw uses, over the recorded code bytes instead of guest memory.
    internal static bool TryBuildCorpusRequest(ShaderCorpusRecord record, out ShaderCompileRequest? request, out string error)
    {
        request = null;
        error = string.Empty;
        var previousThrowOnFatal = GpuFatal.ThrowOnFatal;
        GpuFatal.ThrowOnFatal = true;
        try
        {
            var context = record.Code.CreateContext();
            if (record.Options is not { } options)
            {
                return Gen5ShaderTranslator.TryDecodeProgram(context, record.Code.Address, out _, out error);
            }

            var cache = new ShaderProgramCache(context, null!, new CorpusReplayHost(record.Host));
            var source = record.CreateSource();
            var entry = cache.CreateEntry(source, options);
            if (record.Specialization is not { } specialization)
            {
                return true;
            }

            var resources = ResourceMaterializer.ApplyTo(entry.Plan, specialization);
            var layout = AllocateLayout(entry.Program, entry.Plan, resources, source.UserDataBase, (uint)source.UserData.Length,
                record.PushDataCursor, source.Stage == ShaderStage.Compute && options.ComputeInfo!.DispatchThreadDimensions,
                usesObjectId: source.Stage == ShaderStage.Pixel && options.PixelOutputs.Any(static output => output.ObjectId != Gen5PixelObjectId.None),
                usesQuadCoverage: options.PixelInfo is { QuadDrop: not QuadDrop.None },
                usesLocalDataShareSpill: source.Stage == ShaderStage.Compute &&
                    SpillsLocalDataShare(options.ComputeInfo!, options.TessellationHull, cache._host.MaxComputeSharedMemoryBytes));
            request = cache.BuildRequest(source, options, entry, resources, layout);
            return true;
        }
        catch (Exception exception) when (exception is ShaderProgramRejectedException or GpuFatal.AbandonedWorkException or ResourcePlanException)
        {
            error = exception.Message;
            return false;
        }
        finally
        {
            GpuFatal.ThrowOnFatal = previousThrowOnFatal;
        }
    }

    /// <summary>
    /// The specialization the record's plan has before any draw binds its resources: what a
    /// precompile of a program the game has not used yet compiles against.
    /// </summary>
    internal static bool TryPredictSpecialization(ShaderCorpusRecord record, out ResourceSpecialization? specialization, out string error) =>
        TryPredictSpecialization(record, out specialization, out _, out error);

    /// <summary>As above, with the options the plan was made under, which a compute record keeps beside its specialization
    /// (ComputePrewarmRecord): a prewarm that plans the program without them translates another one.</summary>
    internal static bool TryPredictSpecialization(ShaderCorpusRecord record, out ResourceSpecialization? specialization,
        out (bool DeviceRecordCounts, bool PreferHeapRecords) planned, out string error)
    {
        specialization = null;
        planned = default;
        // A graphics record has no place for the heap plan, so its program is predicted under the plan it is translated with.
        if (!TryPlan(record, out var plan, out error, asDispatched: record.Stage == ShaderStage.Compute))
        {
            return false;
        }

        // The plan's image binding policy (StableImageBindings): ApplyTo refuses a specialization of the other one.
        specialization = ResourceSpecialization.Predict(plan!);
        planned = (plan!.DeviceRecordCounts is not null, plan.PreferredHeapRecords);
        return true;
    }

    /// <summary>
    /// The record as a run would plan it after a wait for one of its buffer words (DeviceBindingPlan), with what was learned in
    /// <paramref name="words"/>; null words when the program has none to learn.
    /// </summary>
    internal static bool TryLearnBindings(ShaderCorpusRecord record, out ShaderCorpusRecord learned, out string? words, out string error)
    {
        learned = record;
        words = null;
        if (!TryPlan(record, out var plan, out error)) return false;
        if (plan!.DeviceBindingCandidates is not { } candidates) return true;
        DeviceDataLoads.Learn(plan.Hash, [.. candidates.Words.SelectMany(static word => word.MemoryIndices)]);
        if (!TryPlan(record, out var replanned, out error)) return false;
        learned = record with { Specialization = ResourceSpecialization.Default(replanned!.Info, replanned.StableImageBindings) };
        words = $"{string.Join(" ", candidates.Words.Select(static word => $"+0x{word.Offset:X}"))}: {replanned.DeviceBindings?.Count ?? 0} accesses left to the shader, " +
            $"{plan.TableReads.Count} -> {replanned.TableReads.Count} words with the host, {replanned.DeviceBindingCandidates?.Words.Count ?? 0} still to learn";
        return true;
    }

    /// <summary>The resource tables of the record's plan.</summary>
    internal static bool TryPlanResources(ShaderCorpusRecord record, out ShaderResourceInfo? info, out string error)
    {
        info = TryPlan(record, out var plan, out error) ? plan!.Info : null;
        return info is not null;
    }

    // asDispatched: the plan the program's first dispatch ends with, where the program alone decides that it is planned again.
    internal static bool TryPlan(ShaderCorpusRecord record, out ShaderResourcePlan? plan, out string error, bool asDispatched = false)
    {
        plan = null;
        error = string.Empty;
        var previousThrowOnFatal = GpuFatal.ThrowOnFatal;
        GpuFatal.ThrowOnFatal = true;
        try
        {
            if (record.Options is not { } options)
            {
                error = "the record has no stage inputs";
                return false;
            }

            var cache = new ShaderProgramCache(record.Code.CreateContext(), null!, new CorpusReplayHost(record.Host));
            var source = record.CreateSource();
            var entry = cache.CreateEntry(source, options);
            // Every use of a program binds its own images and what its tables select besides, so one that has enough of its own
            // reaches HeapRecordTableImages at its first. A table that selects few would keep the program below it; which it
            // selects is not known here, and a table is there because it selects many.
            if (asDispatched && cache.HeapRecordTableImages > 0 && !entry.Plan.PreferredHeapRecords &&
                (entry.Plan.IndirectImages.Count != 0 || entry.Plan.Info.Images.Count >= cache.HeapRecordTableImages))
            {
                _ = cache.PreferHeapRecords(source, options, entry, reason: null);
            }

            plan = entry.Plan;
            return true;
        }
        catch (Exception exception) when (exception is ShaderProgramRejectedException or GpuFatal.AbandonedWorkException or
                                              ResourcePlanException or InvalidOperationException or ArgumentException)
        {
            error = exception.Message;
            return false;
        }
        finally
        {
            GpuFatal.ThrowOnFatal = previousThrowOnFatal;
        }
    }

    // Answers the host queries a request is built from with what the capturing host answered.
    private sealed class CorpusReplayHost(ShaderCorpusHostFlags flags) : IShaderPipelineHost
    {
        public uint MaxPushDescriptors => 0;
        public bool ComputeWave64Supported => false;
        public bool ComputeWave64SubgroupNative => flags.ComputeWave64SubgroupNative;
        public bool ComputeRunsOn32LaneSubgroups(ComputeInputInfo input) => flags.ComputeRunsOn32LaneSubgroups;
        public bool MipStatisticsSubgroupReduction => flags.MipStatisticsSubgroupReduction;
        public bool GraphicsSubgroupOperationsEnabled => flags.GraphicsSubgroupOperations;
        public bool SharedInt64AtomicsEnabled => flags.SharedInt64Atomics;
        public bool ShaderSignedZeroInfNanPreserveFloat32Supported => flags.SignedZeroInfNanPreserve;
        public bool ExecGuardElisionEnabled => flags.ExecGuardElision;
        public bool PerVertexPixelInputsSupported => flags.PerVertexPixelInputs;
        public bool ClipDistanceEnabled => flags.ClipDistance;
        public bool ShaderDrawParametersSupported => flags.DrawParameters;
        public bool RuntimeImageSwizzlesSupported => flags.RuntimeImageSwizzles;
        public StableImageDescriptorLimits ComputeImageDescriptorLimits => flags.ComputeImageLimits;
        public StableImageDescriptorLimits GraphicsImageDescriptorLimits => flags.GraphicsImageLimits;
        public bool PixelSubgroupArithmetic => flags.PixelSubgroupArithmetic;
        public bool NonUniformSampledImageIndexingEnabled => flags.NonUniformSampledImageIndexing;
        public bool SupportsBindlessHeap => flags.BindlessHeap ?? false;
        public RenderHostLimits Limits => default;
        public GpuSampleCount NoAttachmentSampleCounts => default;

        public bool TryResolveColorOutput(uint dataFormat, uint numberType, uint componentSwap, out Gen5PixelOutputKind outputKind, out Gen5ColorComponentMapping componentMapping) =>
            throw new NotSupportedException();

        public bool TryReadGuestWord(ulong address, out uint word) =>
            throw new NotSupportedException();

        public bool TryReadCleanGuestWord(ulong address, out uint word) =>
            throw new NotSupportedException();

        public ulong CreateShaderModule(IGuestCompiledShader shader, ShaderStage stage, ulong hash, ulong programId) =>
            throw new NotSupportedException();

        public PipelineHandle CreateGraphicsPipeline(GraphicsPipelineDescription description) =>
            throw new NotSupportedException();

        public PipelineHandle CreateComputePipeline(ComputePipelineDescription description) =>
            throw new NotSupportedException();
    }

    internal static bool TryCompilePrewarm(ComputePrewarmRecord record, ShaderCodeCapture code, IGuestGpuBackend compiler,
        bool sharedInt64Atomics, bool execGuardElision, bool signedZeroInfNanPreserve, out IGuestCompiledShader? compiled,
        out BindingLayout? layout, out string error, bool hostWave64Supported = false, bool hostComputeSubgroup32 = false,
        bool imageInt64Atomics = false, bool shaderDeviceClock = false, bool bindlessHeap = false,
        StableImageDescriptorLimits stableImageLimits = default, bool bufferInt64Atomics = false, bool robustBufferAccess2 = false,
        bool nativeFloat16Conversions = false, bool tableBlocks = false, Func<ulong, IShaderFrontend?>? frontendOf = null,
        bool runtimeImageSwizzles = false,
        uint maxComputeSharedMemoryBytes = ShaderCompileRequest.OfflineComputeSharedMemoryBytes, bool subgroupVotesAsBallots = false,
        bool nonUniformSampledImageIndexing = false, bool roundingModeRteFloat32 = false, bool fmaFloat16 = false,
        PreparedComputePrograms? prepared = null, PrewarmTranslation? translation = null)
    {
        compiled = null;
        layout = null;
        try
        {
            var clock = Stopwatch.GetTimestamp();
            IShaderFrontend? frontend = null;
            Gen5ShaderProgram program;
            if (code.FrontendDomain != 0)
            {
                frontend = frontendOf?.Invoke(code.FrontendDomain);
                if (frontend is null)
                {
                    error = $"The shader frontend 0x{code.FrontendDomain:X16} is not registered.";
                    return false;
                }

                var shader = new RegisteredShader(code.Address, 0, code.CodeSize, 0, 0, 0, 0)
                {
                    Frontend = frontend,
                    FrontendUserData = code.FrontendUserData,
                };
                if (!frontend.TryDecode(code.CreateContext(), shader, ShaderStage.Compute, out program, out error))
                {
                    return false;
                }
            }
            else if (!Gen5ShaderTranslator.TryDecodeProgram(code.CreateContext(), code.Address, out program, out error))
            {
                return false;
            }

            var linked = record.Linked;
            if (linked is not null)
            {
                if (linked.BindlessHeap != bindlessHeap)
                    throw new InvalidOperationException("The linked prewarm binding policy differs from the host.");
                program = linked.Link(program);
            }
            else if (frontend is null)
            {
                ReleaseUnusedInstructions(program, code);
            }

            if (program.Instructions.Any(instruction => instruction.Opcode == "SSwappcB64"))
                throw new InvalidOperationException("The prewarm program has unresolved shader calls.");
            clock = PrewarmStageClock.Add(PrewarmStageKind.Decode, clock);
            var plan = ShaderResourcePlan.Extract(program, ShaderStage.Compute, record.Hash, record.UserDataBase, record.UserDataCount,
                waveSize: record.Info.WaveSize, bindlessNullDescriptors: BindlessNullDescriptors, bindlessHeap: bindlessHeap,
                // Match LinkProgram's extraction policy; linked plans currently do not use stable image tables.
                stableImageLimits: linked is null ? stableImageLimits : default,
                callRecords: linked?.RuntimeRecords ?? false, callMarks: linked?.CallMarks ?? false,
                deviceRecordCounts: record.DeviceRecordCounts,
                runtimeImageSwizzles: runtimeImageSwizzles && RuntimeImageSwizzle.Enabled,
                normalizeBufferDescriptor: frontend?.NormalizeBufferDescriptor,
                normalizeImageDescriptor: frontend?.NormalizeImageDescriptor,
                imageNormalizationVersion: frontend?.ImageNormalizationVersion,
                preferHeapRecords: record.PreferHeapRecords);
            clock = PrewarmStageClock.Add(PrewarmStageKind.Plan, clock);
            // A record's storage image selects as the session keeps them (RuntimeImageSwizzle.Canonical).
            var specialization = ResourceMaterializer.CanonicalPrewarm(plan, record.Specialization);
            var resources = ResourceMaterializer.ApplyTo(plan, specialization);
            layout = AllocateLayout(program, plan, resources, record.UserDataBase, record.UserDataCount, record.PushDataCursor,
                record.Info.DispatchThreadDimensions, usesBufferLengths: frontend?.RequiresExplicitBufferLengths ?? false,
                tableBlocks: UsesComputeTableBlock(plan, tableBlocks),
                usesLocalDataShareSpill: SpillsLocalDataShare(record.Info, null, maxComputeSharedMemoryBytes));
            var request = BuildComputeRequest(plan, resources, layout, record.Info, record.SystemRegisters,
                sharedInt64Atomics, execGuardElision, signedZeroInfNanPreserve, hostWave64Supported, hostComputeSubgroup32,
                imageInt64Atomics, shaderDeviceClock, bufferInt64Atomics, robustBufferAccess2, nativeFloat16Conversions,
                maxComputeSharedMemoryBytes: maxComputeSharedMemoryBytes, subgroupVotesAsBallots: subgroupVotesAsBallots,
                nonUniformSampledImageIndexing: nonUniformSampledImageIndexing, roundingModeRteFloat32: roundingModeRteFloat32,
                fmaFloat16: fmaFloat16);
            clock = PrewarmStageClock.Add(PrewarmStageKind.Specialize, clock);
            // A linked record compiles without the translation cache. Its session looks the program up under the caller's
            // key, which carries the caller's device record count option; the record keeps only whether the linked plan has
            // counts (it never does), so a store under the key rebuilt below would never be read.
            if (record.Linked is not null)
            {
                return compiler.TryCompileProgram(request, out compiled, out error) && compiled is not null;
            }

            // A plain record translates through the translation cache under the key its session's translation has
            // (BuildProgramKey: the compute static state of its input, with the device record counts it was planned with;
            // CompilePermutation adds its user data, specialization and push data cursor), so the next prewarm of this build,
            // and the session's request for the variant, take the SPIR-V from disk instead of translating it again (seconds
            // each for the largest programs).
            var options = new StageCompileOptions { ComputeInfo = record.Info, ComputeSystemRegisters = record.SystemRegisters };
            if (!record.DeviceRecordCounts && DeviceRecordCountPlan.Create(plan.Graph, ShaderStage.Compute) is not null)
            {
                options = options.WithoutDeviceRecordCounts();
            }

            var state = new List<uint>();
            BuildStaticState(ShaderStage.Compute, options, state);
            var key = new ProgramKey(ShaderStage.Compute, record.Hash, record.UserDataCount, record.CodeSize,
                record.ContinuationAddressOffset, [.. state]);
            var translationKey = TranslationDiskCache.Key(key, record.UserDataBase, specialization, record.PushDataCursor, request);
            clock = PrewarmStageClock.Add(PrewarmStageKind.Key, clock);
            if (translation is not null)
            {
                translation.Key = translationKey;
            }

            if (translation is { PlanOnly: true } && translationKey is not null && TranslationDiskCache.Holds(translationKey))
            {
                error = string.Empty;
            }
            else
            {
                var translated = TranslationDiskCache.TryTranslate(compiler, request, translationKey, out compiled, out error);
                PrewarmStageClock.Add(PrewarmStageKind.Translate, clock);
                if (!translated || compiled is null)
                {
                    return false;
                }
            }

            if (translationKey is not null && frontend is null && (!record.DeviceRecordCounts || DeviceRecordCountPlan.Enabled) && !TranslationDiskCache.AddressInKey)
            {
                prepared?.Add(key, record.UserDataBase, record.PreferHeapRecords, program, plan, specialization,
                    record.PushDataCursor, record.SystemRegisters, translationKey);
            }

            return true;
        }
        catch (Exception exception)
        {
            error = exception.Message;
            return false;
        }
    }

    private static bool TryDecodeGraphicsPrewarm(ShaderCodeCapture code, ShaderStage stage, Func<ulong, IShaderFrontend?>? frontendOf,
        out Gen5ShaderProgram program, out IShaderFrontend? frontend, out string error)
    {
        frontend = null;
        if (code.FrontendDomain == 0)
        {
            if (!Gen5ShaderTranslator.TryDecodeProgram(code.CreateContext(), code.Address, out program, out error))
            {
                return false;
            }

            ReleaseUnusedInstructions(program, code);
            return true;
        }

        frontend = frontendOf?.Invoke(code.FrontendDomain);
        if (frontend is null)
        {
            program = default!;
            error = $"The shader frontend 0x{code.FrontendDomain:X16} is not registered.";
            return false;
        }

        var continuation = code.FrontendContinuationOffset == 0 ? 0 : unchecked(code.Address + code.FrontendContinuationOffset);
        var entrySize = code.FrontendEntryCodeSize;
        if (entrySize == 0)
        {
            entrySize = code.CodeSize;
            if (continuation != 0)
            {
                foreach (var range in code.Ranges)
                {
                    if (code.Address >= range.Address && code.Address - range.Address < (ulong)range.Bytes.Length)
                    {
                        entrySize = Math.Min(entrySize, (uint)((ulong)range.Bytes.Length - (code.Address - range.Address)));
                        break;
                    }
                }

                if (continuation > code.Address)
                {
                    entrySize = (uint)Math.Min(entrySize, continuation - code.Address);
                }
            }
        }

        var shader = new RegisteredShader(code.Address, 0, entrySize, 0, 0, continuation, checked(code.CodeSize - entrySize))
        {
            Frontend = frontend,
            FrontendUserData = code.FrontendUserData,
        };
        return frontend.TryDecode(code.CreateContext(), shader, stage, out program, out error);
    }

    private static SpecializedResourceInfo? GraphicsPrewarmResources(ShaderResourcePlan plan, ResourceSpecialization recorded,
        out ResourceSpecialization specialization)
    {
        specialization = ResourceMaterializer.CanonicalPrewarm(plan, recorded);
        if (plan.StableImageBindings != specialization.StableImageBindings ||
            plan.Info.Buffers.Count != specialization.BaseBufferCount || plan.Info.Images.Count > specialization.Images.Count)
        {
            return null;
        }

        return ResourceMaterializer.ApplyTo(plan, specialization);
    }

    // A recorded pixel program translated again as its session translated it (CreateEntry, then the specialized
    // translation through the translation cache); the caller compiles its pixel library.
    internal static bool TryCompilePixelPrewarm(PixelPrewarmRecord record, ShaderCodeCapture code, IGuestGpuBackend compiler,
        IShaderPipelineHost host, out IGuestCompiledShader? compiled, out BindingLayout? layout, out string error, out bool stale,
        Func<ulong, IShaderFrontend?>? frontendOf = null)
    {
        compiled = null;
        layout = null;
        stale = false;
        try
        {
            if (!TryDecodeGraphicsPrewarm(code, ShaderStage.Pixel, frontendOf, out var program, out var frontend, out error))
            {
                return false;
            }

            if (program.Instructions.Any(static instruction => instruction.Opcode == "SSwappcB64"))
            {
                error = "the recorded pixel program has shader calls";
                return false;
            }

            var plan = ShaderResourcePlan.Extract(program, ShaderStage.Pixel, record.Hash, record.UserDataBase, record.UserDataCount,
                waveSize: 32, bindlessNullDescriptors: BindlessNullDescriptors, bindlessHeap: host.SupportsBindlessHeap,
                stableImageLimits: host.GraphicsImageDescriptorLimits,
                deviceRecordCounts: DeviceRecordCountPlan.Enabled && record.DeviceRecordCounts,
                runtimeImageSwizzles: RuntimeImageSwizzles(host),
                normalizeBufferDescriptor: frontend?.NormalizeBufferDescriptor,
                normalizeImageDescriptor: frontend?.NormalizeImageDescriptor,
                imageNormalizationVersion: frontend?.ImageNormalizationVersion,
                preferHeapRecords: record.PreferHeapRecords);
            if (GraphicsPrewarmResources(plan, record.Specialization, out var specialization) is not { } resources)
            {
                stale = true;
                return false;
            }

            layout = AllocateLayout(program, plan, resources, record.UserDataBase, record.UserDataCount, record.PushDataCursor, false,
                usesBufferLengths: frontend?.RequiresExplicitBufferLengths ?? false,
                tableBlocks: UsesTableBlocks(host, ShaderStage.Pixel),
                usesObjectId: record.Outputs.Any(static output => output.ObjectId != Gen5PixelObjectId.None),
                usesQuadCoverage: record.Info.QuadDrop != QuadDrop.None);
            var options = new StageCompileOptions
            {
                PixelInfo = record.Info,
                PixelOutputs = record.Outputs,
                PixelInputEnable = record.InputEnable,
                PixelInputAddress = record.InputAddress,
                PixelPerPixelSampleInputs = record.PerPixelSampleInputs,
                PixelSampleZeroState = record.SampleZeroState,
                PixelProvokingVertexLast = record.ProvokingVertexLast,
            };
            var request = BuildPixelRequest(host, plan, resources, layout, options);
            var state = new List<uint>();
            BuildStaticState(ShaderStage.Pixel, options, state);
            var key = new ProgramKey(ShaderStage.Pixel, record.Hash, record.UserDataCount, record.CodeSize,
                record.ContinuationAddressOffset, [.. state]);
            return TranslationDiskCache.TryTranslate(compiler, request,
                    TranslationDiskCache.Key(key, record.UserDataBase, specialization, record.PushDataCursor, request),
                    out compiled, out error) && compiled is not null;
        }
        catch (Exception exception)
        {
            error = exception.Message;
            return false;
        }
    }

    // A recorded vertex or mesh program translated again as its session translated it (CreateEntry, then the specialized
    // translation through the translation cache), with the task launch of a task-launched mesh program; the caller compiles
    // its pre-rasterization libraries.
    internal static bool TryCompileVertexPrewarm(VertexPrewarmRecord record, ShaderCodeCapture code, IGuestGpuBackend compiler,
        IShaderPipelineHost host, out IGuestCompiledShader? compiled, out BindingLayout? layout, out MeshTaskLaunchInfo? task,
        out string error, out bool stale, Func<ulong, IShaderFrontend?>? frontendOf = null)
    {
        compiled = null;
        layout = null;
        task = null;
        stale = false;
        try
        {
            var stage = record.Mesh ? ShaderStage.Mesh : ShaderStage.Vertex;
            if (!TryDecodeGraphicsPrewarm(code, stage, frontendOf, out var program, out var frontend, out error))
            {
                return false;
            }

            if (program.Instructions.Any(static instruction => instruction.Opcode == "SSwappcB64"))
            {
                error = "the recorded vertex program has shader calls";
                return false;
            }

            var options = new StageCompileOptions
            {
                VertexInfo = record.VertexInfo,
                MeshInfo = record.MeshInfo,
                RequiredVertexOutputCount = record.RequiredVertexOutputCount,
                PackedParameterMask = record.PackedParameterMask,
                MeshOutputLocationMask = record.MeshOutputLocationMask,
            };
            EmbeddedVertexFetchPlan? fetch = null;
            ShaderVertexInput[] vertexInputs = [];
            if (!record.Mesh && record.VertexInfo is { FetchEmbedded: true } vertexInfo)
            {
                (fetch, vertexInputs, program) = PrepareEmbeddedFetch(program, vertexInfo, record.UserDataBase, record.UserDataCount,
                    record.Hash, record.Address);
            }

            var plan = ShaderResourcePlan.Extract(program, stage, record.Hash, record.UserDataBase, record.UserDataCount,
                fetch?.Loads.Select(load => load.Pc).ToHashSet(), waveSize: record.Mesh ? record.MeshInfo!.Geometry.WaveSize : 32u,
                dynamicUserData: record.VertexInfo?.StartInstanceUserData ?? -1,
                bindlessNullDescriptors: BindlessNullDescriptors, bindlessHeap: host.SupportsBindlessHeap,
                stableImageLimits: host.GraphicsImageDescriptorLimits,
                deviceRecordCounts: DeviceRecordCountPlan.Enabled && record.DeviceRecordCounts,
                runtimeImageSwizzles: RuntimeImageSwizzles(host),
                normalizeBufferDescriptor: frontend?.NormalizeBufferDescriptor,
                normalizeImageDescriptor: frontend?.NormalizeImageDescriptor,
                imageNormalizationVersion: frontend?.ImageNormalizationVersion,
                preferHeapRecords: record.PreferHeapRecords);
            if (GraphicsPrewarmResources(plan, record.Specialization, out var specialization) is not { } resources)
            {
                stale = true;
                return false;
            }

            layout = AllocateLayout(program, plan, resources, record.UserDataBase, record.UserDataCount, record.PushDataCursor, false,
                usesMeshDrawParameters: record.Mesh, pushDataAtTop: PushDataAtTop(stage), tableBlocks: UsesTableBlocks(host, stage),
                usesBufferLengths: frontend?.RequiresExplicitBufferLengths ?? false, usesMeshLocalDataPool: UsesMeshLocalDataPool(host, record.MeshInfo));
            var request = record.Mesh
                ? BuildMeshRequest(host, plan, resources, layout, options)
                : BuildVertexRequest(host, plan, resources, layout, options, vertexInputs);
            task = TaskLaunch(request);
            var state = new List<uint>();
            BuildStaticState(stage, options, state);
            var key = new ProgramKey(stage, record.Hash, record.UserDataCount, record.CodeSize, record.ContinuationAddressOffset,
                [.. state]);
            return TranslationDiskCache.TryTranslate(compiler, request,
                    TranslationDiskCache.Key(key, record.UserDataBase, specialization, layout.AllocationCursor, request),
                    out compiled, out error) && compiled is not null;
        }
        catch (Exception exception)
        {
            error = exception.Message;
            return false;
        }
    }

    // A fill kernel computes its thread index, moves one constant into a VGPR and stores it once.
    internal static uint? FindConstantStoreValue(Gen5ShaderProgram program)
    {
        var constants = new Dictionary<uint, uint>();
        uint? stored = null;
        foreach (var instruction in program.Instructions)
        {
            switch (instruction.Opcode)
            {
                case "SEndpgm" or "SWaitcnt" or "SNop" or "SInstPrefetch":
                    continue;
                case "VLshlAddU32" or "VMadU32U24" or "VAddU32" or "VAddI32" or "VAddNcU32" or "VLshlrevB32":
                    // Index arithmetic; a register it writes is no longer a known constant.
                    foreach (var destination in instruction.Destinations)
                    {
                        if (destination.Kind == Gen5OperandKind.VectorRegister) constants.Remove(destination.Value);
                    }

                    continue;
                case "VMovB32":
                {
                    if (instruction.Destinations.Count != 1 || instruction.Destinations[0].Kind != Gen5OperandKind.VectorRegister ||
                        instruction.Sources.Count != 1 || !TryDecodeIntegerConstant(instruction.Sources[0], out var value))
                    {
                        return null;
                    }

                    constants[instruction.Destinations[0].Value] = value;
                    continue;
                }

                case "BufferStoreFormatX" or "BufferStoreDword":
                {
                    if (stored.HasValue || instruction.Control is not Gen5BufferMemoryControl control ||
                        !constants.TryGetValue(control.VectorData, out var value))
                    {
                        return null;
                    }

                    stored = value;
                    continue;
                }

                default:
                    return null;
            }
        }

        return stored;
    }

    private static bool TryDecodeIntegerConstant(Gen5Operand operand, out uint value)
    {
        value = 0;
        if (operand.Kind == Gen5OperandKind.LiteralConstant)
        {
            value = operand.Value;
            return true;
        }

        if (operand.Kind != Gen5OperandKind.EncodedConstant)
        {
            return false;
        }

        // Inline integers: 128..192 are 0..64, 193..208 are -1..-16.
        if (operand.Value is >= 128 and <= 192)
        {
            value = operand.Value - 128;
            return true;
        }

        if (operand.Value is >= 193 and <= 208)
        {
            value = unchecked((uint)(192 - (int)operand.Value));
            return true;
        }

        return false;
    }

    private static ShaderProgramInfo CreateProgramInfo(
        ShaderSource source,
        ProgramSourceEntry entry,
        SpecializedResourceInfo resources,
        ResourceSpecialization specialization,
        BindingLayout layout,
        ShaderCompileRequest request, uint? inputLocationMask, uint flattenedTableMinimumWords = 0)
    {
        var info = resources.Info;
        var buffers = new BufferResourceInfo[info.Buffers.Count];
        for (var index = 0; index < buffers.Length; index++)
        {
            var buffer = info.Buffers[index];
            buffers[index] = new BufferResourceInfo(buffer.Read, buffer.Written, buffer.Atomic, buffer.Formatted, buffer.Scalar, buffer.MaxByteExtent, buffer.PackedStride,
                AtomicOnly: buffer.Atomic && !buffer.PlainAccess);
        }

        var images = new ImageResourceInfo[info.Images.Count];
        // The images the translator puts in a raster order group (Gen5MslTranslator.RasterOrdered): the same predicate.
        var ownPixel = source.Stage == ShaderStage.Pixel ? ShaderCompiler.Ir.Gen5OwnPixelImageAnalysis.RasterOrderedImages(request) : null;
        for (var index = 0; index < images.Length; index++)
        {
            var image = info.Images[index];
            var resourceClass = image.ResourceClass switch
            {
                ShaderCompiler.Resources.ImageResourceClass.Sampled => ImageResourceClass.Sampled,
                ShaderCompiler.Resources.ImageResourceClass.Storage => ImageResourceClass.Storage,
                _ => ImageResourceClass.None,
            };
            images[index] = new ImageResourceInfo(resourceClass, image.Written, ownPixel is not null && index < ownPixel.Length && ownPixel[index]);
        }

        var fetchComponents = new byte[VertexInputInfo.MaxBuffers];
        foreach (var input in entry.VertexInputs)
        {
            if (input.Location < (uint)fetchComponents.Length)
            {
                fetchComponents[input.Location] = (byte)input.ComponentCount;
            }
        }

        return new ShaderProgramInfo
        {
            Specialization = specialization,
            Stage = source.Stage switch
            {
                ShaderStage.Vertex => ShaderStageKind.Vertex,
                ShaderStage.Pixel => ShaderStageKind.Pixel,
                ShaderStage.Mesh => ShaderStageKind.Mesh,
                ShaderStage.TessellationEvaluation => ShaderStageKind.TessellationEvaluation,
                _ => ShaderStageKind.Compute,
            },
            Hash = source.Hash,
            Frontend = source.Registered.Frontend,
            TessellationFactorBuffer = request.TessellationHull is { } hull
                ? checked((int)Gen5TessellationLowering.FindFactorBuffer(entry.Plan, hull.HullEntryPc)) : -1,
            UsesTessellationLocalDataRing = request.TessellationHull is not null && entry.Program.TessellationRegisters.LocalDataRing,
            UserDataBase = source.UserDataBase,
            UserDataCount = (uint)source.UserData.Length,
            ParameterExportMask = entry.Program.ParameterExportMask,
            InputLocationMask = inputLocationMask,
            PixelProvokingVertexLast = request.PixelProvokingVertexLast,
            PixelColorExportMasks = entry.Program.PixelColorExportMasks,
            VertexOffsetScalarRegister = entry.EmbeddedFetch?.VertexOffsetScalarRegister ?? ShaderProgramInfo.NoScalarRegister,
            InstanceOffsetScalarRegister = entry.EmbeddedFetch?.InstanceOffsetScalarRegister ?? ShaderProgramInfo.NoScalarRegister,
            UsesDeviceAddresses = info.UsesDeviceAddresses,
            WritesDeviceAddresses = info.WritesDeviceAddresses,
            DeviceAddressReadsBounded = entry.Plan.DeviceAddressReadsBounded,
            DeviceAddressReadsWindowed = entry.Plan.DeviceAddressReadsWindowed,
            DeviceAddressWindowBytes = entry.Plan.DeviceAddressWindowBytes,
            HeapImageArrays = FindHeapImageArrays(request),
            HeapSamplerArrays = FindHeapSamplerArrays(request),
            RecordTableSources = FindRecordTableSources(entry.Plan),
            DeviceAddressHandleCount = entry.Plan.DeviceAddressRanges.Count,
            DeviceWritesOnlyThroughTables = DeviceWritesOnlyThroughTables(entry.Plan),
            StoresNoGuestMemory = StoresNoGuestMemory(entry.Plan),
            FixedStores = FindFixedStores(entry.Plan, info),
            ConstantStoreValue = FindConstantStoreValue(entry.Program),
            HasBitwiseExclusiveOr = entry.HasBitwiseExclusiveOr,
            ConstantFill = entry.ConstantFill,
            BoundedFill = entry.BoundedFill,
            ImageFill = entry.ImageFill,
            HtileMaskShader = entry.HtileMaskShader,
            BoundedCopy = entry.BoundedCopy,
            HtileMaskedFill = entry.HtileMaskedFill,
            StoresUniformValues = entry.StoresUniformValues,
            Buffers = buffers,
            Images = images,
            SamplerCount = info.Samplers.Count,
            WaveSize = request.WaveSize,
            ScratchDwords = request.ScratchDwords,
            VertexFetchComponents = fetchComponents,
            Resources = resources,
            ComputeSystemRegisters = request.ComputeSystemRegisters,
            Plan = entry.Plan,
            Bindings = layout,
            CallRecordCallees = request.CallRecordCallees,
            FlattenedTableMinimumWords = flattenedTableMinimumWords,
            MeshTask = TaskLaunch(request),
        };
    }

    // What a task-launched mesh program's pipelines specialize the generic task stage with; the prewarm takes the same.
    internal static MeshTaskLaunchInfo? TaskLaunch(ShaderCompileRequest request) => request.Mesh is { TaskLaunched: true } mesh
        ? new MeshTaskLaunchInfo(mesh.InputPrimitiveCountPerWorkgroup, mesh.InputPointList,
            MeshInstancePacking.Enabled && !mesh.InputTriangleStrip && !mesh.InputLineList, mesh.TaskIndexed)
        : null;
}

// Writes each compiled module and its decoded listing when the dump switch is on.
internal static class CompiledShaderDump
{
    internal static bool ShouldWrite(ulong shaderAddress, ulong? shaderHash)
    {
        if (!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_DUMP_SPIRV"), "1", StringComparison.Ordinal))
        {
            return false;
        }

        var addressFilter = Environment.GetEnvironmentVariable("SHARPEMU_DUMP_SPIRV_ADDRESS");
        if (!string.IsNullOrWhiteSpace(addressFilter))
        {
            var span = addressFilter.AsSpan();
            if (span.StartsWith("0x", StringComparison.OrdinalIgnoreCase))
            {
                span = span[2..];
            }

            if (!ulong.TryParse(span, System.Globalization.NumberStyles.HexNumber, System.Globalization.CultureInfo.InvariantCulture, out var filteredAddress) ||
                shaderAddress != filteredAddress)
            {
                return false;
            }
        }

        var hashFilter = Environment.GetEnvironmentVariable("SHARPEMU_DUMP_SPIRV_HASH");
        if (!string.IsNullOrWhiteSpace(hashFilter))
        {
            foreach (var filter in hashFilter.Split(new[] { ',', ';' }, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                var span = filter.AsSpan();
                if (span.StartsWith("0x", StringComparison.OrdinalIgnoreCase))
                {
                    span = span[2..];
                }

                if (ulong.TryParse(span, System.Globalization.NumberStyles.HexNumber, System.Globalization.CultureInfo.InvariantCulture, out var filteredHash) &&
                    shaderHash == filteredHash)
                {
                    return true;
                }
            }

            return false;
        }

        return true;
    }

    /// <summary>
    /// The shader dump folder: <c>SHARPEMU_SHADER_SPIRV_DUMP_DIR</c> when it
    /// names a path, otherwise <c>shader-dumps</c> under the logs root.
    /// </summary>
    internal static string GetDirectory() =>
        SharpEmuPaths.ResolveDumpPath("SHARPEMU_SHADER_SPIRV_DUMP_DIR", "shader-dumps")
        ?? SharpEmuPaths.LogsPath("shader-dumps");

    internal static string GetBasePath(string stage, ulong shaderAddress, ulong hash)
    {
        var directory = GetDirectory();
        Directory.CreateDirectory(directory);
        return Path.Combine(directory, $"{shaderAddress:X16}-{hash:X16}.{stage}");
    }

    public static void Write(string stage, ulong shaderAddress, ulong hash, IGuestCompiledShader shader, Gen5ShaderProgram program)
    {
        // The filter first: a backend may make Payload afresh on each read.
        if (!ShouldWrite(shaderAddress, hash)) return;
        var payload = shader.Payload;
        if (payload.Length == 0) return;
        var lines = new List<string>(program.Instructions.Count + 2)
        {
            $"address=0x{program.Address:X16}",
            "pc words opcode destinations <- sources control",
        };
        foreach (var instruction in program.Instructions)
        {
            lines.Add(
                $"0x{instruction.Pc:X4} {string.Join('_', instruction.Words.Select(static word => $"{word:X8}"))} {instruction.Opcode} " +
                $"{string.Join(',', instruction.Destinations)} <- {string.Join(',', instruction.Sources)} {instruction.Control}");
        }

        // The dump is optional: a folder that cannot be made or written warns and the shader goes on.
        try
        {
            var basePath = GetBasePath(stage, shaderAddress, hash);
            File.WriteAllBytes($"{basePath}.{shader.PayloadFileExtension}", payload);
            File.WriteAllLines($"{basePath}.ir.txt", lines);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[SHADER][WARN] Cannot write the compiled shader dump: {exception.Message}");
        }
    }
}
