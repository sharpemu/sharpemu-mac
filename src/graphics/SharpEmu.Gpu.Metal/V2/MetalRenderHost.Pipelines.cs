// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Gpu;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// Render and compute pipeline states, the MSL libraries behind them, and the
// depth/stencil state objects the dynamic masks need.
internal sealed partial class MetalRenderHost
{
    // One pipeline the executor can bind, with the encoder state Metal keeps outside
    // the pipeline object (cull, winding, fill, depth clip, primitive type).
    private sealed class MetalPipelineEntry
    {
        public ulong Id;
        public nint State;
        public bool Graphics;

        /// <summary>See <see cref="Gen5MslShader.PersistentThreads"/>.</summary>
        public bool PersistentThreads;

        /// <summary>See <see cref="Gen5MslShader.GroupsWaitForEachOther"/>.</summary>
        public bool GroupsWaitForEachOther;

        // The compute program's LDS is in device memory (MetalRenderHost.LdsSpill.cs).
        public bool SpillsLds;
        public nuint PrimitiveType;
        public nint CullMode;
        public nint Winding;
        public nint DepthClipMode;
        public nint FillMode;

        // The draw's vertex order rewrite (MetalPrimitiveRewrite) and the guest topology it rewrites.
        public byte Rewrite;
        // The vertex function is the point form (Gen5MslPointSize): each draw binds the point-size block.
        public bool PointForm;
        public GpuPrimitiveTopology Topology;
        public MtlSize ThreadsPerThreadgroup;
        public bool CullsEverything;
        public PipelineStaticParameters? StaticParameters;
        public bool HasDepth;
        public bool HasStencil;

        // Set when the vertex program is an NGG primitive shader compiled as a Metal
        // mesh function; the draw then launches threadgroups instead of vertices.
        public Gen5MslMeshInfo? Mesh;

        // Set for a rectangle list: the pipeline state per control-point index type
        // (none, 16-bit, 32-bit; the indexed ones are built when a draw first uses them,
        // RectangleState), and the stride of each vertex buffer the patch control
        // points step through (zero for a per-instance or constant one), which a draw
        // with a vertex offset rebinds at that offset.
        public nint[]? RectangleStates;
        public uint[]? RectangleVertexStrides;

        // Set when the vertex program picks a viewport per primitive; the draw then
        // fills every viewport slot rather than only the first.
        public bool WritesViewportIndex;

        // What a pass begun for a draw of this pipeline needs to skip a colour load
        // (MetalPassLoads): the clip positions the vertex program makes from the vertex
        // index alone, and the colour attachments every fragment overwrites whole.
        public float[]? ConstantPositions;

        // How the vertex program makes its clip position out of fetched attributes and constants,
        // for a program that has no positions of its own (MetalRenderHost.UpcomingPositions.cs).
        public Gen5MslVertexPosition? FetchedPosition;
        public uint OverwriteMask;

        // The shader hashes behind this pipeline, formatted once for the per-draw GPU
        // profiler; null unless SHARPEMU_METAL_V2_PROFILE_SHADERS=1.
        public string? Profile;

        // The vertex module's hash (the compute module's, for a compute pipeline), for
        // the tiny-pass diagnostics and the target dump's labels.
        public ulong VertexHash;

        // The vertex descriptor this pipeline was built with, for the draw-state report:
        // a stride, a step function or an attribute format that does not match what the
        // program fetches makes every vertex the same one, and the draw then rasterises
        // nothing at all while looking perfectly ordinary from the outside.
        public string? VertexLayout;

        // What the state is made again from once the shader cache bound released it
        // (State zero; MetalRenderHost.ShaderCache): the description the executor created
        // it from, which shares its parts with the executor's own pipeline key.
        public GraphicsPipelineDescription? GraphicsDescription;
        public ComputePipelineDescription? ComputeDescription;

        // The last command buffer that encoded the state and the time it was opened: the
        // state is only released once that command buffer is done and it has been idle.
        public ulong LastUsedSerial;
        public long LastUsedTicks;

        // Whether either program declares buffer-word function constants, and the variants
        // specialized for the words a draw holds (MetalRenderHost.BufferWordVariants); null
        // when the pipeline's kind stays generic.
        public bool DeclaresBufferWords;
        public BufferWordVariants? BufferWordVariants;
    }

    // One compiled MSL module: its library, its function, and the shader it came from.
    private sealed class MetalShaderModule
    {
        public nint Library;
        public nint Function;
        // The function with the LOD statistics counters compiled in, for a program that
        // declares the function constant (Function is then the one without), built when a
        // pipeline of a title that uses LOD statistics first needs it.
        public nint LodFunction;
        public MetalCompiledGuestShader Compiled = null!;
        public ulong Hash;

        // The reflection data. Its source text is dropped once the library is built
        // (BuildModule); Compiled.AcquireShader has the text again.
        public Gen5MslShader Shader => Compiled.Shader;

        // The library compile on the module pool; Library and Function are set once it is
        // done, which RequireModule waits for, or runs itself while no pool thread has it.
        public Task? Compiling;
        public MetalLibraryCompilePool.Job? Job;
        public bool Deferred;

        // What the compile spent waiting for the prewarm's compile of the same source, and
        // whether prewarm compiles were in the driver when it started: the split of the
        // worker's library wait on the PERF line.
        public long PrewarmWaitTicks;
        public bool Contended;

        // The post-tessellation forms rectangle-list pipelines draw through, one per set of
        // user locations the pixel program reads flat (Gen5MslRectangleList.FlatLocations:
        // those outputs take the guest rectangle's first vertex at every corner), each built
        // the first time a pipeline with that pixel interface uses this vertex program.
        public Dictionary<uint, RectangleForm>? RectangleForms;

        // The user locations this pixel program reads flat, read from its source the first
        // time a rectangle-list pipeline uses it.
        public uint? RectangleFlatLocations;

        // Whether this pixel program reads a flat, per-vertex or barycentric input (Gen5MslPixelVertexOrder), read from its
        // source the first time a last-provoking pipeline uses it.
        public bool? ReadsVertexOrder;

        // The point form a point pipeline draws through (Gen5MslPointSize), built the first time one uses this
        // vertex program, with its archive and source keys.
        public nint PointLibrary;
        public nint PointFunction;
        public UInt128 PointArchiveKey;
        public UInt128 PointSourceKey;

        // Whether this pixel program reads the primitive index, and the form of this mesh program that writes it
        // (Gen5MslPrimitiveId), both made the first time a mesh pipeline needs them.
        public bool? ReadsPrimitiveId;
        public PrimitiveIdForm? PrimitiveIdForm;

        // The pixel function with its colour outputs moved (ColorRemap -> library and function),
        // built the first time a subset join needs that remap of this program.
        public Dictionary<(uint Remap, bool LodStatistics), (nint Library, nint Function, UInt128 ArchiveKey)>? RemappedFunctions;

        // The functions specialized with buffer words for variant pipelines, made on the
        // variant builder the first time a variant needs them (RetainSpecializedFunction),
        // with where each came from.
        public Dictionary<SpecializationKey, (nint Function, BufferWordSource Source)>? SpecializedFunctions;

        // The library those functions are made from when Library cannot be specialized: the
        // module's MSL compiled again without asking the archive, whose library holds the
        // function with its constants already resolved (RetainSpecializableLibrary). Made
        // with the first variant that needs it.
        public nint SpecializationLibrary;

        // Held by a variant builder while it compiles SpecializationLibrary, so a second
        // builder waits for that compile instead of running another; never the GPU worker's
        // (it takes the module itself, which no compile is made under).
        public readonly object SpecializationGate = new();

        // Whether Library was compiled from the module's MSL in this process (not loaded from
        // the title's archive, nor taken from the library prewarm, whose origin is not
        // known): its functions can still be specialized, and are, with no second compile.
        public bool LibraryFromSource;

        // The binary archive keys of the library and of the rectangle-list library (zero
        // with no archive): the pipeline made from them stores them under these.
        public UInt128 ArchiveKey;

        // The key of the MSL text each library was compiled from (MetalBinaryArchive.LibraryKey;
        // zero with the dedupe off): modules of different permutations that translated to the
        // same text share a library, and a pipeline state is told apart by it, not by module.
        public UInt128 SourceKey;

        // The stage it was built for, to build it again once the shader cache bound
        // released the library (Function zero) and a pipeline needs it.
        public ShaderStage Stage;

        // When a pipeline was last made from it: only pipeline creation reads the library
        // and the function; a pipeline state keeps what it needs of them.
        public long LastUsedTicks;

        // Compute pipeline builds holding Function on a compiler thread (PinModule): the shader
        // cache bound keeps the module while there are any (ReleaseModule).
        public int Builders;
    }

    private static readonly nint SelSetAttachmentPixelFormat = MetalNative.Selector("setPixelFormat:");

    private readonly Dictionary<ulong, MetalPipelineEntry> _pipelineEntries = new();
    private readonly List<MetalShaderModule> _modules = new();

    // The modules by handle for the worker's lookups (LookupModule, TryPublishedModule), which take
    // no lock: the list only grows until disposal, the table is replaced whole when it fills, and it
    // is published before the count, so a reader that sees a count sees every module under it.
    private MetalShaderModule[] _moduleTable = new MetalShaderModule[256];
    private int _moduleTableCount;
    private readonly Dictionary<ulong, nint> _depthStencilStates = new();
    private ulong _nextPipelineId;

    /// <summary>Runs where a module's library compile starts, on whichever thread runs it; tests hold it.</summary>
    internal Action? BeforeLibraryCompile { get; set; }

    // Experimental: retain an untaken job until a pipeline or its preparation
    // requests the module. Source/module creation alone need not invoke Metal.
    internal bool DeferLibraryCompiles { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DEFER_LIBRARIES") == "1";

    public ulong CreateShaderModule(IGuestCompiledShader shader, ShaderStage stage, ulong hash, ulong programId)
    {
        _ = programId;
        if (shader is not MetalCompiledGuestShader metal)
        {
            throw Fatal($"The shader handle was not compiled by the Metal backend: type={shader.GetType().Name}.");
        }

        if (stage == ShaderStage.Compute)
        {
            MetalShaderPrewarm.NoteRuntimeComputeModule(metal);
        }

        var module = new MetalShaderModule
        {
            Compiled = metal,
            Hash = hash,
            Stage = stage,
            Deferred = DeferLibraryCompiles,
            LastUsedTicks = System.Diagnostics.Stopwatch.GetTimestamp(),
        };

        // The library compiles on the module pool and the handle is returned at once: the
        // caller goes on translating the draw's other program, whose library then compiles
        // alongside, and only the pipeline state waits for both (RequireModule). A draw that
        // brought two new programs used to run one front end after the other on the GPU
        // worker, with the translation of the second in between.
        void build()
        {
            if (module.Deferred)
                MetalShaderPrewarm.GameCompileStarted();
            try
            {
                BeforeLibraryCompile?.Invoke();
                _ = MetalCompileScheduler.TakeThreadPrewarmWait();
                if (stage == ShaderStage.Compute)
                {
                    // The background prewarm may have this source in hand; its library is
                    // then a cache hit here once it is done.
                    MetalShaderPrewarm.WaitWhileCompiling(metal);
                }

                module.Contended = MetalCompileScheduler.Shared.PrewarmInFlight > 0;
                BuildModule(module, stage);
            }
            finally
            {
                Volatile.Write(ref module.PrewarmWaitTicks, MetalCompileScheduler.TakeThreadPrewarmWait());
                MetalShaderPrewarm.GameCompileDone();
            }
        }

        // An unused deferred module must not hold back prewarm indefinitely.
        if (module.Deferred)
        {
            module.Job = new MetalLibraryCompilePool.Job(build);
            module.Compiling = module.Job.Task;
        }
        else if (MetalLibraryCompilePool.Enabled)
        {
            MetalShaderPrewarm.GameCompileStarted();
            module.Job = MetalLibraryCompilePool.Shared.Run(build);
            module.Compiling = module.Job.Task;
        }
        else
        {
            MetalShaderPrewarm.GameCompileStarted();
            build();
        }

        int index;
        // Module creation can reach the host from the shader cache's own threads,
        // while RequireModule runs on the GPU worker; the list is shared state.
        lock (_modules)
        {
            _modules.Add(module);
            index = _modules.Count;
            var table = _moduleTable;
            if (index > table.Length)
            {
                Array.Resize(ref table, Math.Max(index, table.Length * 2));
            }

            table[index - 1] = module;
            Volatile.Write(ref _moduleTable, table);
            Volatile.Write(ref _moduleTableCount, index);
        }

        Interlocked.Increment(ref _shaderCompilations);
        // Module zero never identifies a module, so the handle is the one-based index.
        return (ulong)index;
    }

    // The library and the function of a module; on the module pool or the caller's thread.
    // Everything that needs the source text has had it by the end (the translator's
    // dump, the permutation and compiled-shader dumps, the compute prewarm identity, the
    // library list's key and record), so the text is dropped there instead of being held
    // for the host's lifetime.
    private void BuildModule(MetalShaderModule module, ShaderStage stage)
    {
        var shader = module.Compiled.AcquireShader();
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        // The MSL front end runs here, and the driver's back end runs when a pipeline
        // state is made from the function. They are separate costs with separate
        // caches, so they are counted separately. A graphics library the library prewarm
        // already compiled is taken from it instead.
        var library = CompileLibrary(
            shader.Source, module.Hash, shader.UsesPerVertexInputs, prewarmable: stage != ShaderStage.Compute,
            out module.ArchiveKey, out module.SourceKey, out var fromSource);
        Interlocked.Add(ref _libraryTicks, System.Diagnostics.Stopwatch.GetTimestamp() - started);
        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            // Specializing the function (its function constants) runs the compiler again: a long one names its module.
            var specializeStarted = System.Diagnostics.Stopwatch.GetTimestamp();
            using var specializeWatch = MetalCompileWatch.Begin($"function specialization hash=0x{module.Hash:X16}");
            var function = NewTranslatedFunction(library, shader, mipStatistics: false, out var specializationError);
            var specializeMs = System.Diagnostics.Stopwatch.GetElapsedTime(specializeStarted).TotalMilliseconds;
            if (specializeMs >= 20000)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][SLOW-COMPILE] function specialization hash=0x{module.Hash:X16} " +
                    $"source_chars={shader.Source.Length} ms={specializeMs:F0}");
            }

            if (function == 0)
            {
                ReleaseLibrary(library);
                throw Fatal(
                    $"The MSL library has no entry point: entry={shader.EntryPoint} hash=0x{module.Hash:X16}" +
                    (specializationError != 0 ? $" {MetalNative.DescribeError(specializationError)}." : "."));
            }

            module.Library = library;
            module.LibraryFromSource = fromSource;
            Volatile.Write(ref module.Function, function);
            Interlocked.Increment(ref _residentModules);
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
        }

        module.Compiled.ReleaseSource();

        MetalV2Diagnostics.Trace(
            $"compiled module hash=0x{module.Hash:X16} entry={shader.EntryPoint} " +
            $"ms={(System.Diagnostics.Stopwatch.GetTimestamp() - started) * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F1}");
    }

    // The pixel function of a pipeline: the one with the LOD statistics counters compiled in
    // when the pipeline is for a title that uses them and the program has the sites.
    private nint PixelFunctionOf(MetalShaderModule module, bool lodStatistics)
    {
        if (!module.Shader.UsesMipStatisticsConstant)
        {
            return module.Function;
        }

        if (!lodStatistics)
        {
            // This pipeline has no counters: samples of draws through it never reach the bank.
            Volatile.Write(ref _lodStatsCompiledOut, true);
            return module.Function;
        }

        lock (module)
        {
            if (module.LodFunction != 0)
            {
                return module.LodFunction;
            }

            var function = NewTranslatedFunction(module.Library, module.Shader, mipStatistics: true, out var error);
            if (function == 0)
            {
                throw Fatal(
                    $"The pixel function with LOD statistics could not be made: hash=0x{module.Hash:X16} " +
                    $"{MetalNative.DescribeError(error)}.");
            }

            module.LodFunction = function;
            return function;
        }
    }

    // One rectangle-list form of a vertex program: its library and entry, and the archive and
    // MSL keys the pipeline made from it is stored and shared under.
    private sealed record RectangleForm(nint Library, nint Function, UInt128 ArchiveKey, UInt128 SourceKey);

    // The user locations a pixel program reads flat (none without a pixel program), which pick
    // the rectangle-list form of the vertex program it is drawn with.
    private static uint RectangleFlatLocationsOf(MetalShaderModule? pixelModule)
    {
        if (pixelModule is null)
        {
            return 0;
        }

        lock (pixelModule)
        {
            return pixelModule.RectangleFlatLocations ??=
                Gen5MslRectangleList.FlatLocations(pixelModule.Compiled.AcquireShader());
        }
    }

    // Whether the pixel program's result can follow the order of a primitive's vertices (none without a pixel program),
    // which decides whether a last-provoking pipeline's draws are rewritten (PrimitiveRewriteOf).
    private static bool PixelReadsVertexOrder(MetalShaderModule? pixelModule)
    {
        if (pixelModule is null)
        {
            return false;
        }

        lock (pixelModule)
        {
            return pixelModule.ReadsVertexOrder ??=
                Gen5MslPixelVertexOrder.ReadsVertexOrder(pixelModule.Compiled.AcquireShader());
        }
    }

    private RectangleForm RequireRectangleForm(MetalShaderModule module, uint flatLocations)
    {
        lock (module)
        {
            if (module.RectangleForms?.TryGetValue(flatLocations, out var existing) == true)
            {
                return existing;
            }

            var shader = module.Compiled.AcquireShader();
            var library = CompileLibrary(
                Gen5MslRectangleList.BuildSource(shader, flatLocations), module.Hash, usesPerVertexInputs: false, prewarmable: true,
                out var archiveKey, out var sourceKey, out _);
            // The post-tessellation form carries the program's declarations: its buffer words
            // stay generic (MetalRenderHost.BufferWordVariants).
            var function = NewTranslatedFunction(
                library, Gen5MslRectangleList.EntryPoint, null, BufferWordConstantsOf(shader), [], out var error);
            if (function == 0)
            {
                ReleaseLibrary(library);
                throw Fatal(
                    $"The rectangle-list MSL library has no entry point: entry={Gen5MslRectangleList.EntryPoint} hash=0x{module.Hash:X16}" +
                    $" flat=0x{flatLocations:X8}" + (error != 0 ? $" {MetalNative.DescribeError(error)}." : "."));
            }

            var form = new RectangleForm(library, function, archiveKey, sourceKey);
            (module.RectangleForms ??= []).Add(flatLocations, form);
            return form;
        }
    }

    private void ReleaseRectangleForms(MetalShaderModule module)
    {
        if (module.RectangleForms is not { } forms)
        {
            return;
        }

        foreach (var form in forms.Values)
        {
            MetalNative.SendVoid(form.Function, SelRelease);
            ReleaseLibrary(form.Library);
        }

        module.RectangleForms = null;
    }

    // The point form of a vertex program (Gen5MslPointSize), as RequireRectangleForm makes the rectangle-list form.
    private nint RequirePointFunction(MetalShaderModule module)
    {
        lock (module)
        {
            if (module.PointFunction != 0)
            {
                return module.PointFunction;
            }

            var shader = module.Compiled.AcquireShader();
            var library = CompileLibrary(
                Gen5MslPointSize.BuildSource(shader), module.Hash, usesPerVertexInputs: false, prewarmable: true,
                out module.PointArchiveKey, out module.PointSourceKey, out _);
            var function = NewTranslatedFunction(
                library, Gen5MslPointSize.EntryPoint, null, BufferWordConstantsOf(shader), [], out var error);
            if (function == 0)
            {
                ReleaseLibrary(library);
                throw Fatal(
                    $"The point-form MSL library has no entry point: entry={Gen5MslPointSize.EntryPoint} hash=0x{module.Hash:X16}" +
                    (error != 0 ? $" {MetalNative.DescribeError(error)}." : "."));
            }

            module.PointLibrary = library;
            module.PointFunction = function;
            return function;
        }
    }

    // Whether a pipeline rasterizes points: a point list, or triangles drawn as their vertices (point polygon mode, which
    // MetalPrimitiveRewrite.TriangleVertexPoints draws). Such a pipeline's vertex function must write [[point_size]].
    internal static bool DrawsPoints(PipelineStaticParameters parameters) =>
        parameters.Topology == GpuPrimitiveTopology.PointList ||
        (parameters.PolygonMode == GpuPolygonMode.Point &&
         MetalPrimitiveRewrite.Applies(MetalPrimitiveRewrite.TriangleVertexPoints, parameters.Topology));

    // The point form, for a point pipeline drawn by an ordinary vertex function (not a mesh, rectangle or domain one).
    private static bool UsesPointForm(GraphicsPipelineDescription description, MetalShaderModule vertexModule,
        Gen5MslMeshInfo? mesh, bool rectangleList) =>
        mesh is null && !rectangleList && vertexModule.Shader.Tessellation is null && DrawsPoints(description.StaticParameters);

    // Libraries by the key of their source text. Permutations of one program (a different
    // resource specialization, a different vertex stride) often translate to the same MSL; the
    // library of the first is then shared by the rest instead of compiled once each. Off with
    // SHARPEMU_METAL_V2_PIPELINE_DEDUPE=0.
    internal static readonly bool PipelineDedupe =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_PIPELINE_DEDUPE") != "0";

    private readonly MetalSharedHandleTable<UInt128> _libraries = new();
    // Whether the library registered under a source key was compiled from that source in
    // this process (CompileLibraryUnshared); under _librariesGate, set with each registration.
    private readonly Dictionary<UInt128, bool> _librariesFromSource = new();
    private readonly Dictionary<UInt128, ManualResetEventSlim> _librariesBuilding = new();
    private readonly object _librariesGate = new();
    private long _moduleSameSource;
    private long _pipelineDedups;

    // The library of this source, compiled by the first caller and shared with the rest. Any
    // thread: modules compile on the module pool. The caller owns one reference to give back
    // through ReleaseLibrary. fromSource: it was compiled from this MSL in this process.
    private nint CompileLibrary(
        string source, ulong hash, bool usesPerVertexInputs, bool prewarmable, out UInt128 archiveKey, out UInt128 sourceKey,
        out bool fromSource)
    {
        if (!PipelineDedupe)
        {
            sourceKey = default;
            return CompileLibraryUnshared(source, hash, usesPerVertexInputs, prewarmable, out archiveKey, out fromSource);
        }

        sourceKey = MetalBinaryArchive.LibraryKey(source, usesPerVertexInputs);
        while (true)
        {
            ManualResetEventSlim? building;
            var creator = false;
            lock (_librariesGate)
            {
                if (_libraries.TryAcquire(sourceKey, out var shared, out var sharedArchiveKey))
                {
                    Interlocked.Increment(ref _moduleSameSource);
                    archiveKey = sharedArchiveKey;
                    fromSource = _librariesFromSource.GetValueOrDefault(sourceKey);
                    return shared;
                }

                if (!_librariesBuilding.TryGetValue(sourceKey, out building))
                {
                    building = new ManualResetEventSlim(false);
                    _librariesBuilding.Add(sourceKey, building);
                    creator = true;
                }
            }

            if (!creator)
            {
                // The same text is compiling on another thread; take its library once it is
                // there, or compile it here if that compile failed.
                building.Wait();
                continue;
            }

            try
            {
                var library = CompileLibraryUnshared(source, hash, usesPerVertexInputs, prewarmable, out archiveKey, out fromSource);
                lock (_librariesGate)
                {
                    if (!_libraries.Register(sourceKey, library, archiveKey, out var winner))
                    {
                        ReleaseLibrary(library);
                        library = winner;
                        fromSource = _librariesFromSource.GetValueOrDefault(sourceKey);
                    }
                    else
                    {
                        _librariesFromSource[sourceKey] = fromSource;
                    }

                    return library;
                }
            }
            finally
            {
                lock (_librariesGate)
                {
                    _librariesBuilding.Remove(sourceKey);
                }

                building.Set();
            }
        }
    }

    // One owner of a shared library lets go; the library goes with the last.
    private void ReleaseLibrary(nint library)
    {
        if (_libraries.Release(library))
        {
            MetalNative.SendVoid(library, SelRelease);
        }
    }

    // Computes are left to the compute prewarm, which compiles them before the game runs.
    private nint CompileLibraryUnshared(
        string source, ulong hash, bool usesPerVertexInputs, bool prewarmable, out UInt128 archiveKey, out bool fromSource)
    {
        fromSource = false;
        // The background prewarm gives way while the game compiles (MetalCompileScheduler).
        using var runtime = MetalCompileScheduler.Shared.Runtime();
        var listed = prewarmable && MetalLibraryPrewarm.Active;
        var key = listed ? MetalLibraryPrewarm.Key(source, usesPerVertexInputs) : 0;
        if (listed && MetalLibraryPrewarm.TryTake(key, out var prewarmed))
        {
            MetalLibraryPrewarm.NoteTaken(key);
            archiveKey = MetalBinaryArchive.For(_device) is not null
                ? MetalBinaryArchive.LibraryKey(source, usesPerVertexInputs)
                : default;
            return prewarmed;
        }

        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var library = TryCompileLibrary(_device, source, usesPerVertexInputs, out var error, out archiveKey, out var fromArchive);
        NoteSlowCompile($"library of {source.Length} characters", hash, started);
        if (library == 0)
        {
            throw Fatal($"An MSL library failed to compile: hash=0x{hash:X16} {error}");
        }

        fromSource = !fromArchive;

        if (listed)
        {
            MetalLibraryPrewarm.NoteCompiled(key, source, usesPerVertexInputs);
        }

        return library;
    }

    // The one MSL front-end call, shared with the shader prewarm so both ask the driver
    // with the same options and hit the same cache entries. Zero and a description on
    // failure; any thread.
    internal static nint TryCompileLibrary(nint device, string source, bool usesPerVertexInputs, out string error) =>
        TryCompileLibrary(device, source, usesPerVertexInputs, out error, out _);

    // The title's binary archive is asked first: a library stored there is its AIR, with no
    // front end to run (MetalBinaryArchive). The key comes back for storing it there later.
    // The static precompile, which knows the archive lacks it, does not ask.
    internal static nint TryCompileLibrary(
        nint device, string source, bool usesPerVertexInputs, out string error, out UInt128 archiveKey, bool askArchive = true) =>
        TryCompileLibrary(device, source, usesPerVertexInputs, out error, out archiveKey, out _, askArchive);

    // fromArchive: the library is the archive's file, not compiled from the source here.
    internal static nint TryCompileLibrary(
        nint device, string source, bool usesPerVertexInputs, out string error, out UInt128 archiveKey, out bool fromArchive,
        bool askArchive = true)
    {
        error = string.Empty;
        archiveKey = default;
        fromArchive = false;
        if (askArchive && MetalBinaryArchive.For(device) is { } archive)
        {
            archiveKey = MetalBinaryArchive.LibraryKey(source, usesPerVertexInputs);
            var stored = archive.TryLoadLibrary(archiveKey);
            if (stored != 0)
            {
                fromArchive = true;
                return stored;
            }
        }

        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            var options = MetalNative.Send(
                MetalNative.Send(MetalNative.Class("MTLCompileOptions"), MetalNative.Selector("alloc")),
                MetalNative.Selector("init"));
            if (options == 0)
            {
                error = "Metal compile options could not be created.";
                return 0;
            }

            try
            {
                // Fast math off (the translated GCN float semantics do not survive
                // it) and an explicit MSL version, so texture atomics are available.
                MetalNative.ApplyMslCompileOptions(options);
                if (usesPerVertexInputs)
                {
                    MetalNative.SetMslLanguageVersion(options, Gen5MslShader.PerVertexInputsLanguageVersion);
                }

                nint compileError = 0;
                var text = MetalNative.NsString(source);
                var library = MetalCompilerService.Run(
                    (ref nint next) => MetalNative.Send(
                        device, MetalNative.Selector("newLibraryWithSource:options:error:"), text, options, ref next),
                    $"a library of {source.Length} characters",
                    ref compileError);
                if (library == 0)
                {
                    error = MetalNative.DescribeError(compileError);
                }
                else if (askArchive && archiveKey != default && MetalBinaryArchive.For(device) is { } owner)
                {
                    // Stored by the pipeline made from it, or else later (MetalUnstoredLibraries).
                    MetalUnstoredLibraries.Note(owner, device, archiveKey, source, usesPerVertexInputs);
                }

                return library;
            }
            finally
            {
                MetalNative.SendVoid(options, SelRelease);
            }
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }

    // The module of a program, as it is: its reflection is there from the start, its library
    // and function may still be compiling or released.
    private MetalShaderModule LookupModule(in ShaderProgram program)
    {
        if (!TryPublishedModule(program.Module, out var module))
        {
            throw Fatal($"The shader module handle is unknown: module={program.Module} program={program.Id}.");
        }

        return module;
    }

    // The module of a one-based handle from the published table, without the list's lock.
    private bool TryPublishedModule(ulong handle, out MetalShaderModule module)
    {
        var count = Volatile.Read(ref _moduleTableCount);
        var table = Volatile.Read(ref _moduleTable);
        var index = handle - 1;
        if (handle == 0 || index >= (ulong)count || index >= (ulong)table.Length || table[index] is not { } found)
        {
            module = null!;
            return false;
        }

        module = found;
        return true;
    }

    // The module with its library and function, waiting for a compile still on the pool. A
    // pipeline compiler thread asks too (onWorker false); its waits are not the worker's.
    private MetalShaderModule RequireModule(in ShaderProgram program, bool onWorker = true)
    {
        var module = LookupModule(program);
        if (module.Compiling is { } compiling)
        {
            if (!compiling.IsCompleted && !onWorker)
            {
                if (module.Job is not { } queued || !MetalLibraryCompilePool.Shared.TryRunHere(queued))
                {
                    ((IAsyncResult)compiling).AsyncWaitHandle.WaitOne();
                }
            }
            else if (!compiling.IsCompleted)
            {
                // The draw or dispatch waits for this compile (long guest sleeps are held meanwhile). The guest clock
                // stands still too, as upstream holds it while the stream waits for a shader program (ShaderProgramCache).
                using var clockHold = SharpEmu.HLE.GuestClockHold.Scope.Begin();
                using var stall = SharpEmu.HLE.HostCompileStall.Shared.Begin();
                var started = System.Diagnostics.Stopwatch.GetTimestamp();
                // A module still queued behind the pool's other compiles runs here and now:
                // the worker needs it before any of them.
                if (module.Job is { } job && MetalLibraryCompilePool.Shared.TryRunHere(job))
                {
                    Interlocked.Increment(ref _libraryInlineCompiles);
                }
                else
                {
                    ((IAsyncResult)compiling).AsyncWaitHandle.WaitOne();
                }

                NoteLibraryWait(module, System.Diagnostics.Stopwatch.GetTimestamp() - started);
            }

            // A failed compile is fatal where the module is first needed, as it was where
            // the module was made.
            compiling.GetAwaiter().GetResult();
        }

        module.LastUsedTicks = System.Diagnostics.Stopwatch.GetTimestamp();
        if (Volatile.Read(ref module.Function) == 0)
        {
            RebuildModule(module);
        }

        return module;
    }

    private void NoteLibraryWait(MetalShaderModule module, long waited)
    {
        Interlocked.Add(ref _libraryWaitTicks, waited);
        Interlocked.Increment(ref _libraryWaits);
        var onPrewarm = Math.Min(waited, Volatile.Read(ref module.PrewarmWaitTicks));
        Interlocked.Add(ref _libraryWaitPrewarmTicks, onPrewarm);
        if (module.Contended)
        {
            Interlocked.Add(ref _libraryWaitContendedTicks, waited - onPrewarm);
        }
    }

    // How long a library wait before a preparation sleeps between looks at the store requests.
    private const int LibraryWaitServiceMilliseconds = 1;

    /// <summary>
    /// The library compiles of a draw or dispatch that will wait for its pipeline, waited for
    /// before its preparation opens, serving guest stores that wait for a writeback meanwhile.
    /// A store's request is otherwise taken only between packets: inside the preparation the
    /// images the draw acquired are stamped with the open submission, which serving it would
    /// commit, so a request posted while the worker waited there for a cold compile waited for
    /// the whole compile, a second and more. Here nothing of the draw is recorded yet, as at the
    /// draw's entry where the relay runs anyway. Only the store requests are served, not the
    /// whole relay. A compile no pool thread has taken yet starts at once on a thread of its
    /// own, as RequireModule would run it on the worker, and the worker goes on serving.
    /// RequireModule then finds the modules built.
    /// </summary>
    public void AwaitProgramsBeforePreparation(ShaderProgram first, ShaderProgram second)
    {
        var firstCompiling = CompilingModule(first);
        var secondCompiling = CompilingModule(second);
        if (firstCompiling is null && secondCompiling is null)
        {
            return;
        }

        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        long waited;
        using (SharpEmu.HLE.GuestClockHold.Scope.Begin())
        using (SharpEmu.HLE.HostCompileStall.Shared.Begin())
        {
            StartQueuedCompile(firstCompiling);
            StartQueuedCompile(secondCompiling);
            AwaitServingStores(firstCompiling);
            AwaitServingStores(secondCompiling);
            waited = System.Diagnostics.Stopwatch.GetTimestamp() - started;
        }

        if (firstCompiling is not null)
        {
            NoteLibraryWait(firstCompiling, waited);
        }

        if (secondCompiling is not null)
        {
            NoteLibraryWait(secondCompiling, firstCompiling is null ? waited : 0);
        }
    }

    private MetalShaderModule? CompilingModule(ShaderProgram program)
    {
        if (!program.IsValid)
        {
            return null;
        }

        var module = LookupModule(program);
        return module.Compiling is { IsCompleted: false } ? module : null;
    }

    private void StartQueuedCompile(MetalShaderModule? module)
    {
        if (module?.Job is not { IsQueued: true } job)
        {
            return;
        }

        // The worker's own class: it waits for this one (MetalCompileThread).
        MetalCompileThread.Start("SharpEmu Metal v2 library compile (needed now)", SharpEmu.HLE.Host.HostThreadQos.UserInteractive, () =>
        {
            if (MetalLibraryCompilePool.Shared.TryRunHere(job))
            {
                Interlocked.Increment(ref _libraryInlineCompiles);
            }
        });
    }

    private void AwaitServingStores(MetalShaderModule? module)
    {
        if (module?.Compiling is not { } compiling)
        {
            return;
        }

        var done = ((IAsyncResult)compiling).AsyncWaitHandle;
        if (!LooksAhead)
        {
            do
            {
                _imageCache.ServiceStoreRequests();
                ServiceCommitRequest();
            }
            while (!done.WaitOne(LibraryWaitServiceMilliseconds));

            return;
        }

        BeginLookingAhead();
        try
        {
            bool more;
            do
            {
                _imageCache.ServiceStoreRequests();
                ServiceCommitRequest();
                more = LookAhead(compiling);
            }
            while (!done.WaitOne(more ? 0 : LibraryWaitServiceMilliseconds));
        }
        finally
        {
            EndLookingAhead();
        }
    }

    /// <summary>A rectangle list draws one patch per rectangle, so its count is needed up
    /// front; see <see cref="DrawRectangles"/>. An indexed one whose counts the GPU writes
    /// is built in the pass instead (<see cref="TakesIndirectIndexedRectangleListArguments"/>).</summary>
    public bool TakesIndirectRectangleListArguments => false;

    /// <summary>Metal has no fan primitive; the executor hands fans over as triangle lists.</summary>
    public bool DrawsTriangleFans => false;

    private MetalPipelineEntry RequirePipelineEntry(in PipelineHandle pipeline) =>
        _pipelineEntries.TryGetValue(pipeline.Pipeline, out var entry)
            ? entry
            : throw Fatal($"The pipeline handle is unknown: pipeline={pipeline.Pipeline}.");

    public PipelineHandle CreateGraphicsPipeline(GraphicsPipelineDescription description)
    {
        Interlocked.Increment(ref _pipelineWaitsBlocking);
        NoteBlockingBuild();
        // The draw waits for this build or the compile already running (long guest sleeps are held meanwhile).
        using var stall = SharpEmu.HLE.HostCompileStall.Shared.Begin();
        RequireDrawableDescription(description);
        // A draw that could be left out may have started this compile; it is waited for
        // rather than built a second time.
        var waited = System.Diagnostics.Stopwatch.GetTimestamp();
        if (_compiler is not { } compiler || !compiler.TryWait(GraphicsCompileKey(description), out var built))
        {
            built = BuildGraphicsPipelineStates(description, onWorker: true);
        }

        _pipelineWaitTicks += System.Diagnostics.Stopwatch.GetTimestamp() - waited;
        SharpEmu.HLE.Diagnostics.FrameTrace.Wait(SharpEmu.HLE.Diagnostics.FrameTraceWait.Pipeline, SharpEmu.HLE.Diagnostics.FrameTrace.On ? waited : 0);
        return RegisterGraphicsPipeline(description, built!);
    }

    /// <summary>
    /// The pipeline of a draw the executor may leave out, or false while the compiler threads
    /// build it: the library compiles of its programs and the driver's back end both run there,
    /// several pipelines at once, and the draw is left out until a later one finds it done.
    /// </summary>
    public bool TryCreateGraphicsPipeline(GraphicsPipelineDescription description, out PipelineHandle handle)
    {
        if (!AsynchronousGraphics)
        {
            handle = CreateGraphicsPipeline(description);
            return true;
        }

        handle = default;
        RequireDrawableDescription(description);
        if (!Compiler.TryTake(
                GraphicsCompileKey(description),
                () => BuildGraphicsPipelineStates(description, onWorker: false),
                out var compiled))
        {
            Interlocked.Increment(ref _drawsSkippedCompiling);
            return false;
        }

        handle = RegisterGraphicsPipeline(description, compiled!);
        return true;
    }

    // SHARPEMU_METAL_V2_GRAPHICS_WAIT_OFF_CACHE=0 builds the pipeline of a draw that may not be left out under the
    // pipeline cache's lock again (CreateGraphicsPipeline).
    private static readonly bool GraphicsWaitsOffCacheDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_GRAPHICS_WAIT_OFF_CACHE") != "0";

    /// <summary>Whether a draw that must have its pipeline waits for it outside the pipeline cache's lock; tests set it.</summary>
    internal bool GraphicsWaitsOffCache { get; set; } = GraphicsWaitsOffCacheDefault;

    /// <summary>
    /// A draw that may not be left out waits for its pipeline outside the pipeline cache's lock (upstream's graphics
    /// pipeline compiles off the cache lock): the cache starts the compile with TryCreateGraphicsPipeline, waits here
    /// without the lock, and asks again with the description that started it, which finds the compile by its
    /// GraphicsCompileKey and registers the states on the worker as before. Meanwhile the programs of later draws
    /// resolve on the prefetch threads instead of queueing behind the lock for the whole compile. Only with the
    /// compiler threads (AsynchronousGraphics): without them TryCreateGraphicsPipeline builds in place.
    /// </summary>
    public bool WaitsForGraphicsPipelines => GraphicsWaitsOffCache && AsynchronousGraphics;

    /// <summary>
    /// Waits for the compile TryCreateGraphicsPipeline started for this description, as CreateGraphicsPipeline would:
    /// a compile no compiler thread took yet is built on this thread (or, while the worker looks ahead meanwhile, on one of
    /// its own: MetalRenderHost.PipelinesAhead), one a compiler thread runs is waited for. Inside
    /// the draw's preparation, as the blocking build was: the store requests are not served here (the draw's
    /// programs were waited for, serving them, in AwaitProgramsBeforePreparation).
    /// </summary>
    public void WaitForGraphicsPipeline(GraphicsPipelineDescription description)
    {
        // TryCreateGraphicsPipeline counted the draw as left out; it waits instead.
        Interlocked.Decrement(ref _drawsSkippedCompiling);
        Interlocked.Increment(ref _pipelineWaitsBlocking);
        Interlocked.Increment(ref _graphicsWaitsOffCache);
        NoteBlockingBuild();
        using var stall = SharpEmu.HLE.HostCompileStall.Shared.Begin();
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var key = GraphicsCompileKey(description);
        if (!LooksAhead)
        {
            Compiler.WaitFor(key);
        }
        else if (Compiler.StartNow(key) is { } compiling)
        {
            WaitLookingAhead(compiling);
        }

        _pipelineWaitTicks += System.Diagnostics.Stopwatch.GetTimestamp() - started;
        SharpEmu.HLE.Diagnostics.FrameTrace.Wait(SharpEmu.HLE.Diagnostics.FrameTraceWait.Pipeline, SharpEmu.HLE.Diagnostics.FrameTrace.On ? started : 0);
    }

    private long _graphicsWaitsOffCache;

    /// <summary>Pipelines a draw waited for outside the pipeline cache's lock.</summary>
    internal long GraphicsWaitsOffCacheCount => Interlocked.Read(ref _graphicsWaitsOffCache);

    // What identifies a graphics compile: the parts of the description its states are built from.
    private static GraphicsPipelineKey GraphicsCompileKey(GraphicsPipelineDescription description) => new()
    {
        Rendering = description.Rendering,
        VertexProgramId = description.VertexProgram.Id,
        PixelProgramId = description.PixelInfo is not null ? description.PixelProgram.Id : 0,
        LodStatistics = description.LodStatistics,
        ColorRemap = description.ColorRemap,
        VertexInput = description.VertexInput,
        StaticParameters = description.StaticParameters,
    };

    private static Gen5MslMeshInfo? MeshOf(MetalShaderModule vertexModule) =>
        vertexModule.Shader.Stage == Gen5MslStage.Mesh ? vertexModule.Shader.MeshInfo : null;

    // A rectangle list draws through the program's post-tessellation form (see
    // Gen5MslRectangleList); the index type of its control points is part of the
    // pipeline state, so one state is built for each kind of draw.
    private static bool IsRectangleList(GraphicsPipelineDescription description, Gen5MslMeshInfo? mesh) =>
        mesh is null && description.StaticParameters.Topology == GpuPrimitiveTopology.PatchList;

    // Refused on the worker, before any compile starts.
    private void RequireDrawableDescription(GraphicsPipelineDescription description)
    {
        var vertexModule = LookupModule(description.VertexProgram);
        var mesh = MeshOf(vertexModule);
        var rectangleList = IsRectangleList(description, mesh);
        if (UsesPointForm(description, vertexModule, mesh, rectangleList) &&
            description.VertexInput.BindingCount > Gen5MslPointSize.PointStateBufferIndex - VertexBufferSlotBase)
        {
            throw Fatal(
                $"A point pipeline binds vertex buffers into the slot of its point-size block: " +
                $"buffers={description.VertexInput.BindingCount} vertex=0x{description.VertexStage.Hash:X16}.");
        }

        if (rectangleList && description.VertexInput.BindingCount > RectangleRebaseFirstSlot - VertexBufferSlotBase)
        {
            throw Fatal(
                $"A rectangle list binds vertex buffers into the slots its draw block, index buffer and rebase draw use: " +
                $"buffers={description.VertexInput.BindingCount} vertex=0x{description.VertexStage.Hash:X16}.");
        }
    }

    // The render pipeline states of a description; on the worker, or on a compiler thread,
    // which then waits for (or runs) the library compiles of its modules itself. Touches only
    // the modules, the device, the archive and counters, all safe from any thread.
    private MetalPipelineCompiler.Result BuildGraphicsPipelineStates(GraphicsPipelineDescription description, bool onWorker)
    {
        var vertexModule = RequireModule(description.VertexProgram, onWorker);
        var pixelModule = description.PixelStage is not null && description.PixelProgram.IsValid
            ? RequireModule(description.PixelProgram, onWorker)
            : null;
        var mesh = MeshOf(vertexModule);
        var rectangleList = IsRectangleList(description, mesh);
        var state = CreateRenderPipelineState(
            description, vertexModule, pixelModule, mesh, rectangleList, Mtl.ControlPointIndexTypeNone, out var vertexLayout);
        nint[]? rectangleStates = rectangleList ? [state, 0, 0] : null;
        return new MetalPipelineCompiler.Result(state, rectangleStates, vertexLayout, ReleaseState);
    }

    // PA_SU_SC_MODE_CNTL's polygon mode (the shared key's PolygonMode, upstream 458c18e18): line mode draws triangle
    // edges, as Metal's line fill mode does. Metal has no point fill mode: a point-mode pipeline's draws are rewritten into
    // the triangles' vertices drawn as points (MetalPrimitiveRewrite.TriangleVertexPoints, PrimitiveRewriteOf), which the
    // fill mode does not touch.
    internal static nint FillModeOf(GpuPolygonMode mode) => mode switch
    {
        GpuPolygonMode.Fill or GpuPolygonMode.Point => Mtl.TriangleFillModeFill,
        GpuPolygonMode.Line => Mtl.TriangleFillModeLines,
        _ => throw GpuFatal.Fatal($"Metal cannot draw polygon mode {mode}: it fills triangles or draws their edges only."),
    };

    // The pipeline entry for finished states. On the worker, so the entry table and the
    // identifier counter stay single threaded; reads only the modules' reflection.
    private PipelineHandle RegisterGraphicsPipeline(GraphicsPipelineDescription description, MetalPipelineCompiler.Result compiled)
    {
        var parameters = description.StaticParameters;
        var vertexModule = LookupModule(description.VertexProgram);
        var pixelModule = description.PixelStage is not null && description.PixelProgram.IsValid
            ? LookupModule(description.PixelProgram)
            : null;
        var mesh = MeshOf(vertexModule);
        var rectangleList = IsRectangleList(description, mesh);
        if (mesh is not null)
        {
            // One line per mesh pipeline: what the launch was sized from, for reading a
            // title's primitive shaders off its log.
            Console.Error.WriteLine(
                $"[METAL-V2][MESH-PIPE] vs=0x{vertexModule.Hash:X16} wave64={(mesh.Wave64 ? 1 : 0)} " +
                $"narrow={(mesh.NarrowWave64 ? 1 : 0)} gs={(mesh.HasGeometryHalf ? 1 : 0)} " +
                $"lds_bytes={mesh.LdsBytes} device_lds={(mesh.DeviceLds ? 1 : 0)} " +
                $"max_v={mesh.MaxVertices} max_p={mesh.MaxPrimitives} threads={mesh.ThreadsPerThreadgroup}");
        }

        if (DrawsPoints(parameters) && !UsesPointForm(description, vertexModule, mesh, rectangleList) &&
            !vertexModule.Shader.Source.Contains("[[point_size]]", StringComparison.Ordinal))
        {
            // A mesh or domain program drawing points: the point form wraps ordinary vertex functions only.
            Interlocked.Increment(ref _pointPipelinesWithoutSize);
            MetalV2Diagnostics.WarnOnce(
                "point-pipeline-without-size",
                $"A point pipeline draws through a {(mesh is not null ? "mesh" : "domain")} program that writes no point size " +
                $"(vs=0x{vertexModule.Hash:X16}): Apple GPUs draw no pixels for it (counted in point_pipelines_without_size).");
        }

        Interlocked.Increment(ref _pipelineCreations);
        var entry = new MetalPipelineEntry
        {
            Id = ++_nextPipelineId,
            State = compiled.State,
            Graphics = true,
            PrimitiveType = MetalV2Formats.Topology(parameters.Topology),
            CullMode = parameters.CullFront && parameters.CullBack
                ? Mtl.CullModeNone
                : parameters.CullFront ? Mtl.CullModeFront : parameters.CullBack ? Mtl.CullModeBack : Mtl.CullModeNone,
            CullsEverything = parameters.CullFront && parameters.CullBack,
            Winding = parameters.FrontFaceClockwise ? Mtl.WindingClockwise : Mtl.WindingCounterClockwise,
            DepthClipMode = parameters.DepthClipEnable ? Mtl.DepthClipModeClip : Mtl.DepthClipModeClamp,
            FillMode = FillModeOf(parameters.PolygonMode),
            Rewrite = PrimitiveRewriteOf(parameters, mesh is not null || compiled.RectangleStates is not null,
                PipelineStaticParameters.ProvokingVertexLastOf(parameters) && PixelReadsVertexOrder(pixelModule)),
            PointForm = UsesPointForm(description, vertexModule, mesh, rectangleList),
            Topology = parameters.Topology,
            StaticParameters = parameters,
            HasDepth = depthFormatOf(description) != MtlFormat.Invalid,
            HasStencil = description.Rendering.StencilFormat != GpuFormat.Undefined,
            Mesh = mesh,
            RectangleStates = compiled.RectangleStates,
            RectangleVertexStrides = rectangleList ? RectangleVertexStrides(description.VertexInput) : null,
            WritesViewportIndex = vertexModule.Shader.WritesViewportIndex,
            ConstantPositions = mesh is null ? vertexModule.Shader.ConstantPositions : null,
            FetchedPosition = mesh is null ? vertexModule.Shader.FetchedPosition : null,
            OverwriteMask = OverwriteMaskOf(description, pixelModule),
            Profile = ProfileLabelFor(vertexModule, pixelModule, mesh),
            VertexHash = vertexModule.Hash,
            VertexLayout = compiled.VertexLayout,
            GraphicsDescription = description,
            LastUsedTicks = System.Diagnostics.Stopwatch.GetTimestamp(),
            DeclaresBufferWords = DeclaresBufferWords(vertexModule, pixelModule),
            BufferWordVariants = BufferWordVariantsFor(description, vertexModule, pixelModule, mesh, rectangleList,
                MeshBufferWordVariants && !UsesPrimitiveIdForm(mesh, pixelModule)),
        };
        _pipelineEntries[entry.Id] = entry;
        Interlocked.Increment(ref _residentPipelines);
        return new PipelineHandle(entry.Id, 0, false);

        static ulong depthFormatOf(GraphicsPipelineDescription value) =>
            value.Rendering.DepthFormat != GpuFormat.Undefined
                ? MetalV2Formats.PixelFormat(value.Rendering.DepthFormat)
                : MtlFormat.Invalid;
    }

    /// <summary>The colour attachments every fragment of the pipeline writes whole: the
    /// pixel program returns a value for it and cannot discard, blending is off (as the
    /// pipeline state below decides it), the write mask has every channel, and neither a sample
    /// mask the program exports nor its alpha decides the coverage. One sample.</summary>
    private static uint OverwriteMaskOf(GraphicsPipelineDescription description, MetalShaderModule? pixelModule)
    {
        var parameters = description.StaticParameters;
        var count = (int)Math.Min(description.Rendering.ColorCount, 32u);
        Span<bool> blends = stackalloc bool[count];
        Span<nint> writeMasks = stackalloc nint[count];
        Span<nint> channels = stackalloc nint[count];
        for (var index = 0; index < count; index++)
        {
            var format = MetalV2Formats.PixelFormat(description.Rendering.ColorFormats[index]);
            // The same test the pipeline state below uses to turn blending on.
            blends[index] = parameters.GetBlendEnable(index) && !parameters.GetBlendBypass(index) && !IsIntegerFormat(format);
            writeMasks[index] = MetalV2Formats.ColorWriteMask(parameters.GetColorMask(index));
            channels[index] = MetalV2Formats.ColorChannels(format);
        }

        return MetalPassLoads.OverwriteMask(
            pixelModule is not null && pixelModule.Shader.CannotDiscard,
            description.PixelInfo is { SampleMaskExportEnable: true } || parameters.AlphaToCoverageEnable,
            pixelModule?.Shader.ColorOutputMask ?? 0,
            parameters.Samples,
            blends,
            writeMasks,
            channels);
    }

    private nint CreateRenderPipelineState(
        GraphicsPipelineDescription description,
        MetalShaderModule vertexModule,
        MetalShaderModule? pixelModule,
        Gen5MslMeshInfo? mesh,
        bool rectangleList,
        nuint controlPointIndexType,
        out string? vertexLayout,
        BufferWordPipeline? bufferWords = null)
    {
        var parameters = description.StaticParameters;
        var descriptorClass = mesh is null ? "MTLRenderPipelineDescriptor" : "MTLMeshRenderPipelineDescriptor";
        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class(descriptorClass), MetalNative.Selector("alloc")),
            MetalNative.Selector("init"));
        if (descriptor == 0)
        {
            throw Fatal($"A Metal render pipeline descriptor could not be created: class={descriptorClass}.");
        }

        nint state;
        MetalPipelineStateKey? buildingKey = null;
        vertexLayout = null;
        var pointForm = UsesPointForm(description, vertexModule, mesh, rectangleList);
        var rectangleForm = rectangleList ? RequireRectangleForm(vertexModule, RectangleFlatLocationsOf(pixelModule)) : null;
        var primitiveIdForm = UsesPrimitiveIdForm(mesh, pixelModule) ? RequirePrimitiveIdForm(vertexModule, mesh!) : null;
        try
        {
            if (mesh is null)
            {
                MetalNative.SendVoid(
                    descriptor,
                    MetalNative.Selector("setVertexFunction:"),
                    rectangleForm is not null ? rectangleForm.Function
                    : pointForm ? RequirePointFunction(vertexModule)
                    : bufferWords is { VertexFunction: not 0 } ? bufferWords.VertexFunction
                    : vertexModule.Function);
                MetalV2Native.SendVoidValue(
                    descriptor, MetalNative.Selector("setRasterSampleCount:"), Math.Max(parameters.Samples, 1));
                if (rectangleList)
                {
                    // Every patch is one rectangle tessellated at factor 1: the four corners as
                    // two triangles. Counter-clockwise output keeps the guest triangle's facing,
                    // since corners (0,0), (1,0) and (0,1) are its three vertices in order.
                    MetalV2Native.SendVoidValue(
                        descriptor, MetalNative.Selector("setTessellationFactorStepFunction:"), Mtl.TessellationFactorStepFunctionConstant);
                    MetalV2Native.SendVoidValue(
                        descriptor, MetalNative.Selector("setTessellationPartitionMode:"), Mtl.TessellationPartitionModeInteger);
                    MetalV2Native.SendVoidValue(
                        descriptor, MetalNative.Selector("setTessellationOutputWindingOrder:"), (nuint)Mtl.WindingCounterClockwise);
                    MetalV2Native.SendVoidValue(
                        descriptor, MetalNative.Selector("setTessellationControlPointIndexType:"), controlPointIndexType);
                }
                else if (vertexModule.Shader.Tessellation is { Role: Gen5TessellationRole.Domain } tessellation)
                {
                    SetTessellatorState(descriptor, tessellation);
                }
            }
            else
            {
                // A mesh function has no stage_in and no vertex descriptor: the
                // primitive shader fetches its own attributes through the resource path.
                MetalNative.SendVoid(
                    descriptor,
                    MetalNative.Selector("setMeshFunction:"),
                    primitiveIdForm is not null ? primitiveIdForm.Function
                    : bufferWords is { VertexFunction: not 0 } ? bufferWords.VertexFunction
                    : vertexModule.Function);
                MetalV2Native.SendVoidValue(
                    descriptor,
                    MetalNative.Selector("setMaxTotalThreadsPerMeshThreadgroup:"),
                    Math.Max(mesh.ThreadsPerThreadgroup, 1));
                MetalV2Native.SendVoidValue(
                    descriptor, MetalNative.Selector("setRasterSampleCount:"), Math.Max(parameters.Samples, 1));
            }

            if (mesh is null && (vertexModule.Shader.WritesLayer || vertexModule.Shader.WritesViewportIndex))
            {
                // Layered and multi-viewport rendering need the primitive class up front.
                MetalV2Native.SendVoidValue(
                    descriptor,
                    MetalNative.Selector("setInputPrimitiveTopology:"),
                    DrawsPoints(parameters) ? 1u : MetalV2Formats.TopologyClass(parameters.Topology));
            }

            // The library the fragment function comes from: a remapped pixel function is another
            // library, and storing the pipeline's under the module's key would hand the module
            // the remapped outputs at the next start.
            var pixelLibraryKey = pixelModule?.ArchiveKey ?? default;
            if (pixelModule is not null)
            {
                nint pixelFunction;
                if (bufferWords is { PixelFunction: not 0 })
                {
                    // Made with the counters in or out as PixelFunctionOf chooses them.
                    pixelFunction = bufferWords.PixelFunction;
                }
                else if (description.ColorRemap != 0)
                {
                    (pixelFunction, pixelLibraryKey) = RequireRemappedPixelFunction(pixelModule, description.ColorRemap, description.LodStatistics);
                }
                else
                {
                    pixelFunction = PixelFunctionOf(pixelModule, description.LodStatistics);
                }

                MetalNative.SendVoid(descriptor, MetalNative.Selector("setFragmentFunction:"), pixelFunction);
            }

            if (parameters.AlphaToCoverageEnable && !MetalV2Diagnostics.IgnoreAlphaToCoverage)
            {
                MetalNative.SendVoidBool(descriptor, MetalNative.Selector("setAlphaToCoverageEnabled:"), true);
            }

            var colorAttachments = MetalNative.Send(descriptor, SelColorAttachments);
            for (var index = 0; index < description.Rendering.ColorCount; index++)
            {
                var attachment = MetalNative.SendAtIndex(colorAttachments, SelObjectAtIndex, (nuint)index);
                var format = MetalV2Formats.PixelFormat(description.Rendering.ColorFormats[index]);
                MetalV2Native.SendVoidValue(attachment, SelSetAttachmentPixelFormat, (nuint)format);
                MetalV2Native.SendVoidValue(
                    attachment,
                    MetalNative.Selector("setWriteMask:"),
                    (nuint)MetalV2Formats.ColorWriteMask(parameters.GetColorMask(index)));
                if (!parameters.GetBlendEnable(index) || parameters.GetBlendBypass(index) || IsIntegerFormat(format))
                {
                    continue;
                }

                MetalNative.SendVoidBool(attachment, MetalNative.Selector("setBlendingEnabled:"), true);
                MetalV2Native.SendVoidValue(
                    attachment,
                    MetalNative.Selector("setSourceRGBBlendFactor:"),
                    (nuint)MetalV2Formats.BlendFactor(parameters.GetColorSourceBlend(index)));
                MetalV2Native.SendVoidValue(
                    attachment,
                    MetalNative.Selector("setDestinationRGBBlendFactor:"),
                    (nuint)MetalV2Formats.BlendFactor(parameters.GetColorDestinationBlend(index)));
                MetalV2Native.SendVoidValue(
                    attachment,
                    MetalNative.Selector("setRgbBlendOperation:"),
                    (nuint)MetalV2Formats.BlendOperation(parameters.GetColorBlendFunction(index)));
                var separate = parameters.GetSeparateAlphaBlend(index);
                MetalV2Native.SendVoidValue(
                    attachment,
                    MetalNative.Selector("setSourceAlphaBlendFactor:"),
                    (nuint)MetalV2Formats.BlendFactor(
                        separate ? parameters.GetAlphaSourceBlend(index) : parameters.GetColorSourceBlend(index)));
                MetalV2Native.SendVoidValue(
                    attachment,
                    MetalNative.Selector("setDestinationAlphaBlendFactor:"),
                    (nuint)MetalV2Formats.BlendFactor(
                        separate ? parameters.GetAlphaDestinationBlend(index) : parameters.GetColorDestinationBlend(index)));
                MetalV2Native.SendVoidValue(
                    attachment,
                    MetalNative.Selector("setAlphaBlendOperation:"),
                    (nuint)MetalV2Formats.BlendOperation(
                        separate ? parameters.GetAlphaBlendFunction(index) : parameters.GetColorBlendFunction(index)));
            }

            var depthFormat = description.Rendering.DepthFormat != GpuFormat.Undefined
                ? MetalV2Formats.PixelFormat(description.Rendering.DepthFormat)
                : MtlFormat.Invalid;
            var stencilFormat = description.Rendering.StencilFormat != GpuFormat.Undefined
                ? MetalV2Formats.PixelFormat(description.Rendering.StencilFormat)
                : MtlFormat.Invalid;
            if (depthFormat != MtlFormat.Invalid)
            {
                MetalV2Native.SendVoidValue(
                    descriptor, MetalNative.Selector("setDepthAttachmentPixelFormat:"), (nuint)depthFormat);
            }

            if (stencilFormat != MtlFormat.Invalid && MetalV2Formats.HasStencil(stencilFormat))
            {
                MetalV2Native.SendVoidValue(
                    descriptor, MetalNative.Selector("setStencilAttachmentPixelFormat:"), (nuint)stencilFormat);
            }

            // A domain program fetches no vertices: its inputs are the tessellator's coordinates.
            if (mesh is null && description.VertexInput.AttributeCount != 0 && vertexModule.Shader.Tessellation is null)
            {
                var vertexDescriptor = CreateVertexDescriptor(description, rectangleList, out vertexLayout);
                MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexDescriptor:"), vertexDescriptor);
                MetalNative.SendVoid(vertexDescriptor, SelRelease);
            }

            // A state already made from an identical descriptor is shared (the table owns it,
            // each pipeline entry is one of its owners).
            MetalPipelineStateKey? shareKey = null;
            if (PipelineDedupe && mesh is null)
            {
                shareKey = PipelineStateKeyOf(
                    description,
                    rectangleForm is not null ? rectangleForm.SourceKey : pointForm ? vertexModule.PointSourceKey : vertexModule.SourceKey,
                    pixelModule?.SourceKey,
                    vertexModule.Shader.WritesLayer || vertexModule.Shader.WritesViewportIndex,
                    rectangleList,
                    controlPointIndexType,
                    description.LodStatistics && pixelModule is { Shader.UsesMipStatisticsConstant: true },
                    bufferWords?.Values,
                    bufferWords?.VertexCount ?? 0);
                nint shared;
                // A variant waits in its lane for the game's compiles (below): none of those may wait for it here.
                if (PipelinesAhead && bufferWords is null)
                {
                    shared = AcquireStateOrBeginBuild(shareKey);
                    buildingKey = shared == 0 ? shareKey : null;
                }
                else
                {
                    _ = _states.TryAcquire(shareKey, out shared, out _);
                }

                if (shared != 0)
                {
                    Interlocked.Increment(ref _pipelineDedups);
                    return shared;
                }
            }

            nint error = 0;
            // A variant compiles in its own lane, and only on an archive miss (below).
            using var runtime = bufferWords is null ? MetalCompileScheduler.Shared.Runtime() : default;
            var started = System.Diagnostics.Stopwatch.GetTimestamp();
            var archive = MetalBinaryArchive.For(_device);
            var vertexArchiveKey = rectangleForm is not null ? rectangleForm.ArchiveKey
                : primitiveIdForm is not null ? primitiveIdForm.ArchiveKey
                : pointForm ? vertexModule.PointArchiveKey
                : vertexModule.ArchiveKey;
            // The same library makes two pipelines, with the counters and without, so the pair
            // the archive lists them under tells them apart.
            var pixelArchiveKey = pixelModule is null
                ? default
                : MetalBinaryArchive.LodStatisticsKey(
                    pixelModule.ArchiveKey, description.LodStatistics && pixelModule.Shader.UsesMipStatisticsConstant);
            // A variant is another pipeline of the same libraries, listed under a pair of its own.
            pixelArchiveKey = BufferWordArchiveKey(pixelArchiveKey, bufferWords?.ArchiveKey ?? default);
            var archives = archive?.AcquirePipelineArchives(vertexArchiveKey, pixelArchiveKey) ?? 0;
            state = 0;
            if (archives != 0)
            {
                // The title's archive first; only a miss compiles.
                MetalNative.SendVoid(descriptor, SelSetBinaryArchives, archives);
                state = NewRenderPipelineState(descriptor, mesh is not null, MetalBinaryArchive.FailOnBinaryArchiveMiss, ref error);
                MetalNative.SendVoid(descriptor, SelSetBinaryArchives, 0);
                MetalNative.SendVoid(archives, SelRelease);
                archive!.NotePipelineLookup(state != 0);
                error = 0;
            }
            else
            {
                // No segment holds the shader pair.
                archive?.NotePipelineLookup(false);
            }

            var missed = state == 0;
            if (missed)
            {
                // A variant's builder takes a compile slot of the variants' lane only now.
                bufferWords?.Build.EnterCompile(pipeline: true);
                var meshPipeline = mesh is not null;
                state = MetalCompilerService.Run(
                    (ref nint next) => NewRenderPipelineState(descriptor, meshPipeline, 0, ref next),
                    $"render pipeline vertex=0x{description.VertexStage.Hash:X16} pixel=0x{description.PixelStage?.Hash ?? 0:X16}",
                    ref error);
            }

            Interlocked.Add(ref _pipelineTicks, System.Diagnostics.Stopwatch.GetTimestamp() - started);
            if (bufferWords is null)
            {
                NoteSlowCompile($"graphics pipeline (pixel=0x{description.PixelStage?.Hash ?? 0:X16})", description.VertexStage.Hash, started);
            }

            if (state != 0 && archive is not null)
            {
                archive.NoteRenderPipeline(
                    descriptor,
                    mesh is null ? MetalBinaryArchive.PipelineKind.Render : MetalBinaryArchive.PipelineKind.Mesh,
                    vertexArchiveKey,
                    pixelLibraryKey,
                    missed,
                    pixelArchiveKey,
                    specialized: bufferWords is not null,
                    bufferWords?.VertexFile ?? default,
                    bufferWords?.PixelFile ?? default);
            }

            if (state == 0)
            {
                throw Fatal(
                    $"A Metal render pipeline state could not be created: vertex=0x{description.VertexStage.Hash:X16} " +
                    $"pixel=0x{description.PixelStage?.Hash ?? 0:X16} colors={description.Rendering.ColorCount} " +
                    $"{MetalNative.DescribeError(error)}");
            }

            if (shareKey is not null && !_states.Register(shareKey, state, default, out var winner))
            {
                // Another thread made the same state first.
                MetalNative.SendVoid(state, SelRelease);
                state = winner;
            }
        }
        finally
        {
            if (buildingKey is not null)
            {
                EndStateBuild(buildingKey);
            }

            MetalNative.SendVoid(descriptor, SelRelease);
        }

        return state;
    }

    // Render pipeline states by what their descriptor holds. Pipelines the shared cache keeps
    // apart for state Metal sets at encode time (cull, winding, depth clip, exact topology,
    // restart, stencil operations) still build the same descriptor, and so share one state.
    private readonly MetalSharedHandleTable<MetalPipelineStateKey> _states = new();

    // The state of a rectangle-list pipeline for an index type of its control points
    // (0 = non-indexed, 1 = 16-bit, 2 = 32-bit), made by the first draw that needs it. On the
    // GPU worker, the only thread that draws with or releases a pipeline's states.
    private nint RectangleState(MetalPipelineEntry entry, int variant)
    {
        var states = entry.RectangleStates!;
        if (states[variant] != 0)
        {
            return states[variant];
        }

        var description = entry.GraphicsDescription ??
            throw Fatal($"A rectangle-list pipeline has no description to build its indexed state from: pipeline={entry.Id}.");
        var vertexModule = RequireModule(description.VertexProgram);
        var pixelModule = description.PixelStage is not null && description.PixelProgram.IsValid
            ? RequireModule(description.PixelProgram)
            : null;
        var state = CreateRenderPipelineState(
            description, vertexModule, pixelModule, entry.Mesh, true,
            variant == 2 ? Mtl.ControlPointIndexTypeUInt32 : Mtl.ControlPointIndexTypeUInt16, out _);
        states[variant] = state;
        return state;
    }

    // One owner of a shared pipeline state lets go; the state goes with the last.
    private void ReleaseState(nint state)
    {
        if (_states.Release(state))
        {
            MetalNative.SendVoid(state, SelRelease);
        }
    }

    /// <summary>
    /// Everything CreateRenderPipelineState puts into a render descriptor as bytes: the source
    /// of the vertex and pixel functions, the sample count, the topology class when the program
    /// is layered, alpha to coverage, every attachment's format, write mask and effective
    /// blend, the depth and stencil formats, and the vertex layout. Keep in step with it: a
    /// field the descriptor reads that is not here would hand a pipeline another's state.
    /// </summary>
    internal static MetalPipelineStateKey PipelineStateKeyOf(
        GraphicsPipelineDescription description,
        UInt128 vertexSource,
        UInt128? pixelSource,
        bool layered,
        bool rectangleList,
        nuint controlPointIndexType,
        bool lodStatistics = false,
        uint[]? bufferWords = null,
        int vertexBufferWords = 0)
    {
        var parameters = description.StaticParameters;
        var key = new MetalPipelineStateKey.Builder()
            .Add(vertexSource)
            .Add(pixelSource is not null)
            .Add(pixelSource ?? default)
            .Add(lodStatistics)
            // The values a variant's functions were specialized with (vertex ones first).
            .Add((ulong)vertexBufferWords)
            .Add((ulong)(bufferWords?.Length ?? 0));
        foreach (var word in bufferWords ?? [])
        {
            key.Add((ulong)word);
        }

        key
            .Add(rectangleList)
            .Add(rectangleList ? controlPointIndexType : 0)
            .Add(Math.Max(parameters.Samples, 1))
            .Add(layered ? (DrawsPoints(parameters) ? 1u : MetalV2Formats.TopologyClass(parameters.Topology)) : ulong.MaxValue)
            .Add(parameters.AlphaToCoverageEnable)
            .Add(description.Rendering.ColorCount);
        for (var index = 0; index < description.Rendering.ColorCount; index++)
        {
            var format = MetalV2Formats.PixelFormat(description.Rendering.ColorFormats[index]);
            key.Add(format).Add((ulong)MetalV2Formats.ColorWriteMask(parameters.GetColorMask(index)));
            var blends = parameters.GetBlendEnable(index) && !parameters.GetBlendBypass(index) && !IsIntegerFormat(format);
            key.Add(blends);
            if (!blends)
            {
                continue;
            }

            var separate = parameters.GetSeparateAlphaBlend(index);
            key.Add((ulong)MetalV2Formats.BlendFactor(parameters.GetColorSourceBlend(index)))
                .Add((ulong)MetalV2Formats.BlendFactor(parameters.GetColorDestinationBlend(index)))
                .Add((ulong)MetalV2Formats.BlendOperation(parameters.GetColorBlendFunction(index)))
                .Add((ulong)MetalV2Formats.BlendFactor(
                    separate ? parameters.GetAlphaSourceBlend(index) : parameters.GetColorSourceBlend(index)))
                .Add((ulong)MetalV2Formats.BlendFactor(
                    separate ? parameters.GetAlphaDestinationBlend(index) : parameters.GetColorDestinationBlend(index)))
                .Add((ulong)MetalV2Formats.BlendOperation(
                    separate ? parameters.GetAlphaBlendFunction(index) : parameters.GetColorBlendFunction(index)));
        }

        var depthFormat = description.Rendering.DepthFormat != GpuFormat.Undefined
            ? MetalV2Formats.PixelFormat(description.Rendering.DepthFormat)
            : MtlFormat.Invalid;
        var stencilFormat = description.Rendering.StencilFormat != GpuFormat.Undefined
            ? MetalV2Formats.PixelFormat(description.Rendering.StencilFormat)
            : MtlFormat.Invalid;
        key.Add(depthFormat).Add(stencilFormat != MtlFormat.Invalid && MetalV2Formats.HasStencil(stencilFormat) ? stencilFormat : MtlFormat.Invalid);

        // The vertex descriptor is only set with attributes (CreateVertexDescriptor).
        var vertexInput = description.VertexInput;
        key.Add((ulong)vertexInput.AttributeCount);
        if (vertexInput.AttributeCount != 0)
        {
            for (var binding = 0; binding < vertexInput.BindingCount && binding < MaxVertexBufferSlots; binding++)
            {
                key.Add(vertexInput.Bindings[binding].Stride).Add(vertexInput.Bindings[binding].Instance);
            }

            for (var index = 0; index < vertexInput.AttributeCount; index++)
            {
                var binding = vertexInput.Attributes[index].Binding;
                if (binding >= MaxVertexBufferSlots)
                {
                    continue;
                }

                key.Add((ulong)index).Add((ulong)VertexFormatOf(description, index, out _))
                    .Add(vertexInput.Attributes[index].Offset).Add(binding);
            }
        }

        return key.Build();
    }

    private static readonly nint SelSetBinaryArchives = MetalNative.Selector("setBinaryArchives:");

    private nint NewRenderPipelineState(nint descriptor, bool mesh, nuint options, ref nint error) =>
        MetalNative.SendNewMeshPipeline(
            _device,
            MetalNative.Selector(mesh
                ? "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:"
                : "newRenderPipelineStateWithDescriptor:options:reflection:error:"),
            descriptor,
            options,
            0,
            ref error);

    private static bool IsIntegerFormat(ulong format) => format is
        MtlFormat.R8Uint or MtlFormat.R8Sint or MtlFormat.Rg8Uint or MtlFormat.Rg8Sint or
        MtlFormat.R16Uint or MtlFormat.R16Sint or MtlFormat.Rg16Uint or MtlFormat.Rg16Sint or
        MtlFormat.R32Uint or MtlFormat.R32Sint or MtlFormat.Rg32Uint or MtlFormat.Rg32Sint or
        MtlFormat.Rgba8Uint or MtlFormat.Rgba8Sint or MtlFormat.Rgba16Uint or MtlFormat.Rgba16Sint or
        MtlFormat.Rgba32Uint or MtlFormat.Rgba32Sint or MtlFormat.Rgb10A2Uint;

    private static uint[] RectangleVertexStrides(PipelineVertexInputState vertexInput)
    {
        var strides = new uint[Math.Min((int)vertexInput.BindingCount, MaxVertexBufferSlots)];
        for (var binding = 0; binding < strides.Length; binding++)
        {
            strides[binding] = vertexInput.Bindings[binding].Instance ? 0 : vertexInput.Bindings[binding].Stride;
        }

        return strides;
    }

    // The Metal format of one vertex attribute, narrowed to the components the program fetches.
    private static MtlVertexFormat VertexFormatOf(GraphicsPipelineDescription description, int index, out uint usedComponents)
    {
        var resource = description.VertexInfo.Attributes[index];
        var compiledComponents = index < description.VertexStage.VertexFetchComponents.Length
            ? description.VertexStage.VertexFetchComponents[index]
            : (byte)0;
        usedComponents = compiledComponents > 0 ? compiledComponents : (uint)resource.RegisterCount;
        return MetalV2Formats.VertexFormat(resource.Descriptor, usedComponents);
    }

    // The vertex descriptor: one attribute per fetch, one layout per guest buffer. A
    // rectangle list steps its per-vertex buffers per patch control point, which is what
    // hands each corner of the post-tessellation function all three guest vertices.
    private nint CreateVertexDescriptor(GraphicsPipelineDescription description, bool rectangleList, out string? layoutReport)
    {
        var report = MetalV2Diagnostics.ReportVertexLayout ? new System.Text.StringBuilder() : null;
        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLVertexDescriptor"), MetalNative.Selector("alloc")),
            MetalNative.Selector("init"));
        if (descriptor == 0)
        {
            throw Fatal("A Metal vertex descriptor could not be created.");
        }

        var attributes = MetalNative.Send(descriptor, MetalNative.Selector("attributes"));
        var layouts = MetalNative.Send(descriptor, MetalNative.Selector("layouts"));
        var vertexInput = description.VertexInput;
        var info = description.VertexInfo;
        for (var binding = 0; binding < vertexInput.BindingCount && binding < MaxVertexBufferSlots; binding++)
        {
            var layout = MetalNative.SendAtIndex(layouts, SelObjectAtIndex, (nuint)(VertexBufferSlotBase + binding));
            var stride = vertexInput.Bindings[binding].Stride;
            // A zero stride means every vertex reads the same record; Metal expresses
            // that as a constant step function with a nonzero stride.
            MetalV2Native.SendVoidValue(layout, MetalNative.Selector("setStride:"), stride == 0 ? 4u : stride);
            MetalV2Native.SendVoidValue(
                layout,
                MetalNative.Selector("setStepFunction:"),
                (nuint)(stride == 0
                    ? 0
                    : vertexInput.Bindings[binding].Instance ? Mtl.StepFunctionPerInstance
                    : rectangleList ? Mtl.StepFunctionPerPatchControlPoint : Mtl.StepFunctionPerVertex));
            if (stride == 0)
            {
                MetalV2Native.SendVoidValue(layout, MetalNative.Selector("setStepRate:"), 0);
            }

            report?.Append(
                System.Globalization.CultureInfo.InvariantCulture,
                $" buf{VertexBufferSlotBase + binding}:stride={stride}{(vertexInput.Bindings[binding].Instance ? ":instance" : string.Empty)}");
        }

        for (var index = 0; index < vertexInput.AttributeCount; index++)
        {
            var binding = vertexInput.Attributes[index].Binding;
            if (binding >= MaxVertexBufferSlots)
            {
                continue;
            }

            var resource = info.Attributes[index];
            var format = VertexFormatOf(description, index, out var usedComponents);
            var attribute = MetalNative.SendAtIndex(attributes, SelObjectAtIndex, (nuint)index);
            MetalV2Native.SendVoidValue(attribute, MetalNative.Selector("setFormat:"), (nuint)format);
            MetalV2Native.SendVoidValue(
                attribute, MetalNative.Selector("setOffset:"), (nuint)vertexInput.Attributes[index].Offset);
            MetalV2Native.SendVoidValue(
                attribute, MetalNative.Selector("setBufferIndex:"), (nuint)(VertexBufferSlotBase + binding));
            report?.Append(
                System.Globalization.CultureInfo.InvariantCulture,
                $" a{index}:fmt={(int)format}:off={vertexInput.Attributes[index].Offset}" +
                $":buf={VertexBufferSlotBase + binding}:guest={resource.Descriptor.Format}:used={usedComponents}" +
                $":sel={resource.Descriptor.DestinationSelectXYZW:X3}");
        }

        layoutReport = report?.ToString();
        return descriptor;
    }

    // Compute pipeline states are built off the command-stream thread, which stops a long
    // compile blocking every queue: the dispatch suspends and runs again once it is done.
    // Measured on Demon's Souls it removed the compile from the worker (pipeline_ms fell to
    // four milliseconds a window), and a retry no longer repeats the program preparation
    // and resource materialisation in front of the pipeline request (ComputeProgramRetry).
    // SHARPEMU_METAL_V2_ASYNC_PIPELINES=0 builds them on the worker again.
    private static readonly bool AsynchronousPipelines =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_ASYNC_PIPELINES") != "0";

    private static bool SynchronousPipelines => !AsynchronousPipelines;

    private MetalPipelineCompiler? _compiler;
    private readonly object _compilerCreation = new();

    // Created once under a lock: the resolving threads (TryStartComputePipeline) and the worker may ask for it first at
    // the same time, and a second pool would split the pending compiles.
    private MetalPipelineCompiler Compiler
    {
        get
        {
            if (Volatile.Read(ref _compiler) is { } compiler)
            {
                return compiler;
            }

            lock (_compilerCreation)
            {
                return _compiler ??= new MetalPipelineCompiler(
                    () => _commandStream?.NotifyPipelineReady(),
                    Math.Max(2, Environment.ProcessorCount / 2));
            }
        }
    }

    /// <summary>Compiles that have been started, finished, shared and their time.</summary>
    public (long Started, long Finished, long Deduped, double Milliseconds) TakeCompilerCounters() =>
        _compiler?.TakeCounters() ?? (0, 0, 0, 0);

    public int PipelinesCompiling => _compiler?.InFlight ?? 0;

    // A dispatch the command thread deferred cannot suspend its packet: the worker waits for its compile.
    public bool SupportsPipelineSuspend => !SynchronousPipelines && !UsesCommandThread;

    public void NotePipelineNotReady()
    {
        _pipelineNotReady = true;
        // The dispatch runs again when the pipeline is ready, and asks for its copy again.
        DisarmPendingCopy();
    }

    private bool _pipelineNotReady;

    bool SharpEmu.Libs.Gpu.GpuCommands.ICommandStreamHost.ConsumePipelineNotReady()
    {
        var pending = _pipelineNotReady;
        _pipelineNotReady = false;
        return pending;
    }

    /// <summary>
    /// The pipeline state for a dispatch, or false while the driver is still building
    /// it on the compile pool. The caller suspends the packet and runs it again when
    /// the compile reports in.
    /// </summary>
    public bool TryCreateComputePipeline(ComputePipelineDescription description, out PipelineHandle handle)
    {
        if (SynchronousPipelines)
        {
            handle = CreateComputePipeline(description);
            return true;
        }

        handle = default;
        var program = description.Program;
        var hash = description.Stage.Hash;
        var build = ComputePipelineBuild(program, hash);
        if (_prefetchingPipeline)
        {
            // Asked for ahead of its dispatch, from registers that may yet change: a failure only
            // abandons this compile, and the dispatch, if it asks, compiles it again itself.
            var speculative = build;
            build = () => GpuFatal.Speculatively(speculative);
        }

        MetalPipelineCompiler.Result? compiled;
        try
        {
            if (!Compiler.TryTake(program.Id, build, out compiled, $"cs=0x{hash:X16} program={program.Id}"))
            {
                return false;
            }
        }
        catch (GpuFatal.AbandonedWorkException)
        {
            // A compile asked for ahead (a prefetch, or the dispatch's resolve: TryStartComputePipeline) failed; the
            // dispatch's own compile reports why. A prefetch leaves that compile to the dispatch.
            if (!_prefetchingPipeline)
            {
                _ = Compiler.TryTake(program.Id, build, out _, $"cs=0x{hash:X16} program={program.Id}");
            }

            return false;
        }

        handle = RegisterComputePipeline(description, LookupModule(program), compiled!.State);
        return true;
    }

    // The library compile is waited for on the compiler thread too, not on the worker. The module is pinned for the
    // whole build (PinModule): the build reads its function there.
    private Func<MetalPipelineCompiler.Result> ComputePipelineBuild(ShaderProgram program, ulong hash) => () =>
    {
        var module = PinModule(program);
        try
        {
            WhileComputePipelineBuilds?.Invoke();
            return new MetalPipelineCompiler.Result(BuildComputePipelineState(module.Function, hash, module.ArchiveKey));
        }
        finally
        {
            Interlocked.Decrement(ref module.Builders);
        }
    };

    /// <summary>Runs in a compute pipeline build once its module is pinned, before its state is made; tests hold it.</summary>
    internal Action? WhileComputePipelineBuilds { get; set; }

    /// <summary>
    /// The module of a compute pipeline build, built and kept until the build lowers <see cref="MetalShaderModule.Builders"/>.
    /// The shader cache bound (TrimShaderCache, on the GPU worker between command buffers) releases modules only when no
    /// compile is in flight, and that was enough while only the worker started compiles. A compile started where its dispatch
    /// is resolved (TryStartComputePipeline: the command thread or a deferred dispatch worker) can start after that check
    /// and read the function on a compiler thread while TrimModules releases it. Threads: the build's compiler thread (or a
    /// caller that builds it itself, MetalPipelineCompiler.TryWait) raises the count under the module's lock; the worker's
    /// ReleaseModule reads it under the same lock. Either the release came first, and RequireModule here builds the module
    /// again (RebuildModule, under that lock as well), or the release sees the count and keeps the module, which a later
    /// trim releases. The count is lowered without the lock when the build ends. Lock order: the module's lock is taken
    /// alone here, and under it only what RebuildModule and ReleaseModule already take (the library table's gate); never
    /// ShaderPipelineCache's gate (TryStartComputePipeline only queues the build) nor the module list's lock (TrimModules
    /// lets go of it before it releases). The worker's own RequireModule takes nothing new.
    /// </summary>
    private MetalShaderModule PinModule(in ShaderProgram program)
    {
        var module = LookupModule(program);
        lock (module)
        {
            Interlocked.Increment(ref module.Builders);
        }

        try
        {
            return RequireModule(program, onWorker: false);
        }
        catch
        {
            Interlocked.Decrement(ref module.Builders);
            throw;
        }
    }

    // The shared engine starts a dispatch's compute pipeline compile where it resolves the dispatch
    // (ShaderPipelineCache.StartComputePipeline, upstream e8f959ec4f): the command thread resolves ahead of the GPU worker
    // that records it, so the compile runs while earlier work is recorded instead of starting when the worker reaches the
    // dispatch. SHARPEMU_METAL_V2_RESOLVE_COMPUTE_PIPELINES=0 leaves the compile to the worker, as before. Only with
    // asynchronous pipelines: a synchronous host would compile on the resolving thread.
    private static readonly bool ResolveTimeComputePipelines =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_RESOLVE_COMPUTE_PIPELINES") != "0";

    public bool CompilesComputePipelinesAsynchronously => AsynchronousPipelines && StartsComputePipelinesAtResolve;

    /// <summary>Whether a resolved dispatch starts its pipeline's compile; tests turn it off.</summary>
    internal bool StartsComputePipelinesAtResolve { get; set; } = ResolveTimeComputePipelines;

    /// <summary>
    /// Starts the compile TryCreateComputePipeline would start for a dispatch just resolved, and takes nothing.
    /// Thread: whichever resolves the dispatch (the command thread, a deferred dispatch worker, or the GPU worker with the
    /// command thread off), under ShaderPipelineCache's gate. It touches only the compile pool (created under its own lock;
    /// Start is a concurrent dictionary's add and a blocking queue's add) and the program and hash the build captures; the
    /// pipeline entry table, the identifier counter and the module table, which only the worker writes, are left to the
    /// dispatch's own TryCreateComputePipeline, which takes this compile by the same key (program id): one compile, and
    /// none when one is already pending or finished and not taken. The build is speculative: a failure abandons it, not the
    /// process, and the dispatch's own request then compiles again and reports what it finds (TryCreateComputePipeline).
    /// </summary>
    public bool TryStartComputePipeline(ComputePipelineDescription description)
    {
        if (SynchronousPipelines || !StartsComputePipelinesAtResolve)
        {
            return false;
        }

        var hash = description.Stage.Hash;
        var build = ComputePipelineBuild(description.Program, hash);
        // True even when the pool is disposed (teardown) and nothing starts: the cache must not then ask
        // TryCreateComputePipeline on this thread, which would build and register here.
        _ = Compiler.Start(description.Program.Id, () => GpuFatal.Speculatively(build), $"cs=0x{hash:X16} program={description.Program.Id}");
        return true;
    }

    /// <summary>
    /// The compile TryCreateComputePipeline left running for this program, as upstream's host hands out its in-flight
    /// compile (IShaderPipelineHost.GetComputePipelineCompletion): a dispatch that may not be left out
    /// (RenderRecorder.Compute) and a linked module's bounded wait (RenderExecutor.WaitForLinkedModule) then wake when
    /// it finishes instead of polling every millisecond. Null when nothing compiles for it.
    /// SHARPEMU_METAL_COMPUTE_COMPILE_WAIT=0 answers null always, so those waits poll as before.
    /// </summary>
    public Task? GetComputePipelineCompletion(ShaderProgram program) =>
        ComputeCompileWait && !SynchronousPipelines ? Compiler.Completion(program.Id) : null;

    internal static bool ComputeCompileWait { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_COMPUTE_COMPILE_WAIT") != "0";

    // Set on the worker while it asks for the pipeline of a dispatch it has read ahead to.
    [ThreadStatic]
    private static bool _prefetchingPipeline;

    // Runs on the compile pool: MTLDevice is thread safe, and nothing here touches
    // the host's own state. A buffer-word variant (variant) compiles in the variants' lane,
    // which its builder enters only when the archive misses, and is never stood in for by the
    // empty kernel: it fails instead, and its dispatches keep the generic state, which
    // computes the same.
    private nint BuildComputePipelineState(nint function, ulong hash, UInt128 archiveKey, BufferWordBuild? variant = null)
    {
        nint error = 0;
        using var runtime = variant is not null ? default : MetalCompileScheduler.Shared.Runtime();
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var state = NewComputePipelineState(function, archiveKey, hash, ref error, variant);
        if (state == 0)
        {
            state = RecoverComputePipelineState(hash, error, emptyKernel: variant is null);
        }

        if (variant is null)
        {
            NoteSlowCompile("compute pipeline", hash, started, compute: true);
        }

        Interlocked.Add(ref _pipelineTicks, System.Diagnostics.Stopwatch.GetTimestamp() - started);
        if (state == 0)
        {
            throw Fatal(
                $"A Metal compute pipeline state could not be created: hash=0x{hash:X16} " +
                $"{MetalNative.DescribeError(error)}");
        }

        return state;
    }

    // A compute library's archive file holds its pipeline's binary too: that is asked
    // first, and a pipeline compiled here is stored with the library.
    private nint NewComputePipelineState(nint function, UInt128 archiveKey, ulong hash, ref nint error, BufferWordBuild? variant = null)
    {
        var archive = MetalBinaryArchive.For(_device);
        var stored = archive?.OpenLibraryArchive(archiveKey) ?? 0;
        if (stored != 0)
        {
            var pool = MetalNative.objc_autoreleasePoolPush();
            nint state = 0;
            try
            {
                var descriptor = MetalNative.Send(
                    MetalNative.Send(MetalNative.Class("MTLComputePipelineDescriptor"), MetalNative.Selector("alloc")),
                    MetalNative.Selector("init"));
                if (descriptor != 0)
                {
                    MetalNative.SendVoid(descriptor, MetalNative.Selector("setComputeFunction:"), function);
                    MetalNative.SendVoid(
                        descriptor,
                        SelSetBinaryArchives,
                        MetalNative.Send(MetalNative.Class("NSArray"), MetalNative.Selector("arrayWithObject:"), stored));
                    nint missError = 0;
                    state = MetalNative.SendNewMeshPipeline(
                        _device,
                        MetalNative.Selector("newComputePipelineStateWithDescriptor:options:reflection:error:"),
                        descriptor,
                        MetalBinaryArchive.FailOnBinaryArchiveMiss,
                        0,
                        ref missError);
                    MetalNative.SendVoid(descriptor, SelRelease);
                }
            }
            finally
            {
                MetalNative.SendVoid(stored, SelRelease);
                MetalNative.objc_autoreleasePoolPop(pool);
            }

            archive!.NotePipelineLookup(state != 0);
            if (state != 0)
            {
                return state;
            }
        }

        variant?.EnterCompile(pipeline: true);
        var compiled = MetalCompilerService.Run(
            (ref nint next) => MetalNative.Send(
                _device, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), function, ref next),
            $"compute pipeline 0x{hash:X16}",
            ref error);
        if (compiled != 0)
        {
            archive?.CaptureCompute(archiveKey, function);
        }

        return compiled;
    }

    public PipelineHandle CreateComputePipeline(ComputePipelineDescription description)
    {
        Interlocked.Increment(ref _pipelineWaitsBlocking);
        // The dispatch waits for its library and the driver's back end (long guest sleeps are held meanwhile).
        using var stall = SharpEmu.HLE.HostCompileStall.Shared.Begin();
        var module = RequireModule(description.Program);
        nint error = 0;
        // The driver turns the function into a GPU binary here, on the worker thread,
        // and the guest's dispatch packet waits for it. Measured on Demon's Souls'
        // load phase this is tens to hundreds of milliseconds per new shader.
        using var runtime = MetalCompileScheduler.Shared.Runtime();
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var state = NewComputePipelineState(module.Function, module.ArchiveKey, description.Stage.Hash, ref error);
        if (state == 0)
        {
            state = RecoverComputePipelineState(description.Stage.Hash, error);
        }

        NoteSlowCompile("compute pipeline", description.Stage.Hash, started, compute: true);
        Interlocked.Add(ref _pipelineTicks, System.Diagnostics.Stopwatch.GetTimestamp() - started);
        if (state == 0)
        {
            throw Fatal(
                $"A Metal compute pipeline state could not be created: hash=0x{description.Stage.Hash:X16} " +
                $"{MetalNative.DescribeError(error)}");
        }

        return RegisterComputePipeline(description, module, state);
    }

    // The pipeline entry for a finished compute state. Runs on the command stream, so
    // the entry table and the identifier counter stay single threaded.
    private PipelineHandle RegisterComputePipeline(
        ComputePipelineDescription description,
        MetalShaderModule module,
        nint state)
    {
        Interlocked.Increment(ref _pipelineCreations);
        var threads = new MtlSize
        {
            Width = Math.Max(module.Shader.ThreadgroupSizeX, 1),
            Height = Math.Max(module.Shader.ThreadgroupSizeY, 1),
            Depth = Math.Max(module.Shader.ThreadgroupSizeZ, 1),
        };
        if (threads.Width * threads.Height * threads.Depth == 1 && description.Input.ThreadsX != 0)
        {
            threads = new MtlSize
            {
                Width = Math.Max(description.Input.ThreadsX, 1),
                Height = Math.Max(description.Input.ThreadsY, 1),
                Depth = Math.Max(description.Input.ThreadsZ, 1),
            };
        }

        var entry = new MetalPipelineEntry
        {
            Id = ++_nextPipelineId,
            State = state,
            Graphics = false,
            PersistentThreads = module.Shader.PersistentThreads,
            GroupsWaitForEachOther = module.Shader.GroupsWaitForEachOther,
            SpillsLds = module.Shader.ArgumentLayout?.Find(DescriptorBindingKind.LocalDataShareSpill, MslArgumentFieldKind.Pointer) is not null,
            ThreadsPerThreadgroup = threads,
            Profile = ProfileLabelFor(module, null, null),
            VertexHash = module.Hash,
            ComputeDescription = description,
            LastUsedTicks = System.Diagnostics.Stopwatch.GetTimestamp(),
            // Dispatches bind the variant made for their buffer words (MetalRenderHost.BufferWordVariants).
            DeclaresBufferWords = module.Shader.BufferWordConstants.Count != 0,
            BufferWordVariants = ComputeBufferWordVariantsFor(module),
        };
        _pipelineEntries[entry.Id] = entry;
        Interlocked.Increment(ref _residentPipelines);
        return new PipelineHandle(entry.Id, 0, false);
    }

    // The depth/stencil state object: Metal keeps the compare functions, the write
    // enable and the stencil masks in one immutable object, while the executor hands
    // the masks over as dynamic state, so the object is cached on the pair.
    private nint GetDepthStencilState(MetalPipelineEntry entry, in DynamicDrawState state)
    {
        var parameters = entry.StaticParameters;
        var stencilEnabled = state.StencilTestEnabled && entry.HasStencil && parameters is not null &&
            !MetalV2Diagnostics.IgnoreStencilTest;
        var key = MixDepthStencilKey(entry, in state, stencilEnabled);
        if (_depthStencilStates.TryGetValue(key, out var found))
        {
            return found;
        }

        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLDepthStencilDescriptor"), MetalNative.Selector("alloc")),
            MetalNative.Selector("init"));
        if (descriptor == 0)
        {
            throw Fatal("A Metal depth/stencil descriptor could not be created.");
        }

        try
        {
            var loosenEqual = MetalV2Diagnostics.LoosenDepthEqual || MetalV2Diagnostics.LoosensEqualFor(entry.VertexHash);
            var depthCompare = entry.HasDepth && state.DepthTestEnabled && !MetalV2Diagnostics.IgnoreDepthTest &&
                !MetalV2Diagnostics.PassesDepthFor(entry.VertexHash)
                ? MetalV2Formats.CompareFunction(
                    loosenEqual && state.DepthCompare == GpuCompareOp.Equal ? MetalV2Diagnostics.LoosenEqualTo : state.DepthCompare)
                : MetalV2Formats.CompareFunction(GpuCompareOp.Always);
            MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setDepthCompareFunction:"), depthCompare);
            MetalNative.SendVoidBool(
                descriptor,
                MetalNative.Selector("setDepthWriteEnabled:"),
                entry.HasDepth && (state.DepthWriteEnabled ||
                    (loosenEqual && state.DepthCompare == GpuCompareOp.Equal && MetalV2Diagnostics.LoosenEqualWrites)));
            if (MetalV2Diagnostics.LogsStencilFor(entry.VertexHash))
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][STENCIL] vs=0x{entry.VertexHash:X16} enabled={stencilEnabled} test={state.StencilTestEnabled} " +
                    $"has={entry.HasStencil} depth={depthCompare} depth_write={state.DepthWriteEnabled} " +
                    (parameters is null ? "no-static-parameters" :
                        $"front={parameters.StencilFront.Compare}/{parameters.StencilFront.FailOperation}/{parameters.StencilFront.PassOperation}/" +
                        $"{parameters.StencilFront.DepthFailOperation} ref={state.FrontStencil.Reference} read=0x{state.FrontStencil.CompareMask:X} " +
                        $"write=0x{state.FrontStencil.WriteMask:X} back={parameters.StencilBack.Compare}/{parameters.StencilBack.FailOperation}/" +
                        $"{parameters.StencilBack.PassOperation}/{parameters.StencilBack.DepthFailOperation} ref={state.BackStencil.Reference} " +
                        $"read=0x{state.BackStencil.CompareMask:X} write=0x{state.BackStencil.WriteMask:X}"));
            }

            if (stencilEnabled)
            {
                var (front, back) = StencilOperationsOf(entry.StaticParameters, in state);
                ConfigureStencil(
                    descriptor,
                    MetalNative.Selector("setFrontFaceStencil:"),
                    front,
                    state.FrontStencil);
                ConfigureStencil(
                    descriptor,
                    MetalNative.Selector("setBackFaceStencil:"),
                    back,
                    state.BackStencil);
            }

            var created = MetalNative.Send(
                _device, MetalNative.Selector("newDepthStencilStateWithDescriptor:"), descriptor);
            if (created == 0)
            {
                throw Fatal("A Metal depth/stencil state could not be created.");
            }

            _depthStencilStates[key] = created;
            return created;
        }
        finally
        {
            MetalNative.SendVoid(descriptor, SelRelease);
        }
    }

    // What the depth/stencil state GetDepthStencilState builds for this draw does to the attachment: the same
    // decisions, read back as flags (a compare of Always reads nothing; a write needs a non-zero mask and an op
    // other than Keep).
    private static MetalDepthStencilUse DepthStencilUseOf(MetalPipelineEntry entry, in DynamicDrawState state)
    {
        var use = MetalDepthStencilUse.None;
        var loosenEqual = MetalV2Diagnostics.LoosenDepthEqual || MetalV2Diagnostics.LoosensEqualFor(entry.VertexHash);
        if (entry.HasDepth && state.DepthTestEnabled && !MetalV2Diagnostics.IgnoreDepthTest &&
            !MetalV2Diagnostics.PassesDepthFor(entry.VertexHash) && state.DepthCompare != GpuCompareOp.Always)
        {
            use |= MetalDepthStencilUse.DepthTest;
        }

        if (entry.HasDepth && (state.DepthWriteEnabled ||
                (loosenEqual && state.DepthCompare == GpuCompareOp.Equal && MetalV2Diagnostics.LoosenEqualWrites)))
        {
            use |= MetalDepthStencilUse.DepthWrite;
        }

        var stencilEnabled = state.StencilTestEnabled && entry.HasStencil && entry.StaticParameters is not null &&
            !MetalV2Diagnostics.IgnoreStencilTest;
        if (stencilEnabled)
        {
            var (front, back) = StencilOperationsOf(entry.StaticParameters, in state);
            if (Reads(front.Compare, state.FrontStencil.CompareMask) || Reads(back.Compare, state.BackStencil.CompareMask))
            {
                use |= MetalDepthStencilUse.StencilTest;
            }

            if (Writes(front, state.FrontStencil.WriteMask) || Writes(back, state.BackStencil.WriteMask))
            {
                use |= MetalDepthStencilUse.StencilWrite;
            }
        }

        return use;

        static bool Reads(GpuCompareOp compare, uint compareMask) =>
            compare is not (GpuCompareOp.Always or GpuCompareOp.Never) && (compareMask & 0xFF) != 0;

        static bool Writes(in StencilOperations operations, uint writeMask) =>
            (writeMask & 0xFF) != 0 &&
            (operations.FailOperation != GpuStencilOp.Keep || operations.PassOperation != GpuStencilOp.Keep ||
                operations.DepthFailOperation != GpuStencilOp.Keep);
    }

    private void ConfigureStencil(
        nint descriptor,
        nint selector,
        in StencilOperations operations,
        in StencilMasks masks)
    {
        var stencil = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLStencilDescriptor"), MetalNative.Selector("alloc")),
            MetalNative.Selector("init"));
        if (stencil == 0)
        {
            throw Fatal("A Metal stencil descriptor could not be created.");
        }

        try
        {
            MetalV2Native.SendVoidValue(
                stencil,
                MetalNative.Selector("setStencilCompareFunction:"),
                MetalV2Formats.CompareFunction(operations.Compare));
            MetalV2Native.SendVoidValue(
                stencil,
                MetalNative.Selector("setStencilFailureOperation:"),
                MetalV2Formats.StencilOperation(operations.FailOperation));
            MetalV2Native.SendVoidValue(
                stencil,
                MetalNative.Selector("setDepthStencilPassOperation:"),
                MetalV2Formats.StencilOperation(operations.PassOperation));
            MetalV2Native.SendVoidValue(
                stencil,
                MetalNative.Selector("setDepthFailureOperation:"),
                MetalV2Formats.StencilOperation(operations.DepthFailOperation));
            MetalV2Native.SendVoidUInt(stencil, MetalNative.Selector("setReadMask:"), masks.CompareMask);
            MetalV2Native.SendVoidUInt(stencil, MetalNative.Selector("setWriteMask:"), masks.WriteMask);
            MetalNative.SendVoid(descriptor, selector, stencil);
        }
        finally
        {
            MetalNative.SendVoid(stencil, SelRelease);
        }
    }

    // The draw's stencil operations, as the shared recorder resolved them into its dynamic state (upstream keeps them
    // dynamic and sets them with vkCmdSetStencilOp; here they go into the depth/stencil state). The pipeline's static
    // parameters carry the same operations for the draw the pipeline was resolved for; the dynamic state is the
    // draw's own. SHARPEMU_METAL_V2_DYNAMIC_STENCIL_OPS=0 reads the pipeline's again.
    internal static (StencilOperations Front, StencilOperations Back) StencilOperationsOf(
        PipelineStaticParameters? pipeline, in DynamicDrawState state) =>
        DynamicStencilOperations || pipeline is null
            ? (state.FrontStencilOperations, state.BackStencilOperations)
            : (pipeline.StencilFront, pipeline.StencilBack);

    // The depth/stencil state a draw with this pipeline state and dynamic state gets (tests).
    internal nint DepthStencilStateForTest(bool hasDepth, bool hasStencil, PipelineStaticParameters parameters, in DynamicDrawState state) =>
        GetDepthStencilState(new MetalPipelineEntry { HasDepth = hasDepth, HasStencil = hasStencil, StaticParameters = parameters }, in state);

    private static readonly bool DynamicStencilOperations =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DYNAMIC_STENCIL_OPS") != "0";

    private static ulong MixDepthStencilKey(MetalPipelineEntry entry, in DynamicDrawState state, bool stencilEnabled)
    {
        var hash = 14695981039346656037UL;
        void Mix(ulong value) => hash = (hash ^ value) * 1099511628211UL;
        Mix(entry.HasDepth ? 1UL : 0UL);
        Mix(state.DepthTestEnabled ? 1UL : 0UL);
        Mix(state.DepthWriteEnabled ? 1UL : 0UL);
        Mix((ulong)state.DepthCompare);
        Mix(MetalV2Diagnostics.LoosensEqualFor(entry.VertexHash) ? 1UL : 0UL);
        Mix(MetalV2Diagnostics.PassesDepthFor(entry.VertexHash) ? 1UL : 0UL);
        Mix(stencilEnabled ? 1UL : 0UL);
        if (stencilEnabled && entry.StaticParameters is not null)
        {
            var (front, back) = StencilOperationsOf(entry.StaticParameters, in state);
            Mix((ulong)front.Compare);
            Mix((ulong)front.FailOperation);
            Mix((ulong)front.PassOperation);
            Mix((ulong)front.DepthFailOperation);
            Mix((ulong)back.Compare);
            Mix((ulong)back.FailOperation);
            Mix((ulong)back.PassOperation);
            Mix((ulong)back.DepthFailOperation);
            Mix(state.FrontStencil.CompareMask | ((ulong)state.FrontStencil.WriteMask << 32));
            Mix(state.BackStencil.CompareMask | ((ulong)state.BackStencil.WriteMask << 32));
        }

        return hash;
    }

    public bool TryResolveColorOutput(
        uint dataFormat,
        uint numberType,
        uint componentSwap,
        out Gen5PixelOutputKind outputKind,
        out Gen5ColorComponentMapping componentMapping)
    {
        if (MetalGuestFormats.TryDecodeRenderTargetFormat(dataFormat, numberType, componentSwap, out var format))
        {
            outputKind = format.OutputKind;
            componentMapping = format.ExportMapping;
            return true;
        }

        outputKind = default;
        componentMapping = default;
        return false;
    }

    private bool TryReadGuestWordCore(ulong address, out uint word)
    {
        if (_concurrentAssumptions is { } assumptions)
        {
            return TryReadGuestWordConcurrent(address, out word, assumptions);
        }

        _wordReads++;
        if (_labelOverlay.Count != 0 && TryReadPendingLabelWord(address, out word))
        {
            // A label the GPU has yet to land, read as written (MetalRenderHost.LabelOverlay).
            return true;
        }

        if (_wordLineThread == Environment.CurrentManagedThreadId && TryReadWordFromLine(address, out word))
        {
            return true;
        }

        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        if (!TryReadGuest(address, bytes))
        {
            word = 0;
            return false;
        }

        word = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(bytes);
        return true;
    }

    private bool TryReadCleanGuestWordCore(ulong address, out uint word)
    {
        word = 0;
        if (_concurrentAssumptions is { } assumptions)
        {
            return TryReadCleanGuestWordConcurrent(address, out word, assumptions);
        }

        if (_imageCache.HasGpuModifiedImageBytes(address, sizeof(uint)))
        {
            return false;
        }

        // A recorded GPU write still landing in the word is ahead of the draw being resolved, which on the GPU reads the
        // word after it: read as the command-processor write that owes it, through the write's copy, or after waiting
        // for it (TryReadPendingCommandProcessorBytes, then TryReadGuestCore), the value the draw
        // sees. Neither the stale backing (one resource branch kept on the worker, both on the resolver: bd5c2009a) nor a
        // refusal (both paths kept: the path the shader does not take had its descriptor read from whatever that memory
        // held, floats in Demon's Souls, which fataled as an invalid image) is that value. The resolving thread reads it
        // through the copy as well, or abandons (TryReadCleanGuestWordConcurrent). A branch write guard's read is refused
        // instead of waited for (GuardReadsRefusePending): its plan writes memory and kept every source before it had
        // blocks, so both paths of its predicate are what it materialized then.
        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        if (_gpuWrites.MayCover(address, sizeof(uint)) && _gpuWrites.PendingSerial(address, sizeof(uint), CompletedSerial, HostRead) != 0)
        {
            if (!CleanReadsLanded)
            {
                return false;
            }

            if (RefusesPendingGuardRead)
            {
                // A branch write guard's read: through the command processor or the copy, never after a wait
                // (GuardReadsRefusePending; the resolving thread refuses the word the same way).
                if (!TryReadPendingCommandProcessorBytes(address, bytes))
                {
                    if (!TryReadThroughPendingCopy(address, bytes))
                    {
                        Interlocked.Increment(ref _guardReadsRefused);
                        return false;
                    }

                    NotePendingAnswer(address, bytes.Length);
                }
            }
            else
            {
                Interlocked.Increment(ref _cleanReadsLanded);
                if (!TryReadPendingCommandProcessorBytes(address, bytes) && !TryReadGuestCore(address, bytes))
                {
                    return false;
                }
            }
        }
        else if (!_backing.TryReadBacking(address, bytes))
        {
            return false;
        }

        ApplyPendingCommandProcessorBytes(address, bytes);
        ApplyPendingLabelBytes(address, bytes);
        word = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(bytes);
        return true;
    }

    private bool TryReadResidentGuestBytesCore(ulong address, Span<byte> destination, bool clean)
    {
        if (destination.IsEmpty)
        {
            return true;
        }

        if (_concurrentAssumptions is { } assumptions)
        {
            return TryReadResidentGuestBytesConcurrent(address, destination, assumptions);
        }

        // The GPU may still own bytes a recorded write covers: refused, as the interface asks, so
        // the materializer reads them through TryReadGuestWord, which waits for the write - unless
        // the newest pending writer of each such byte is a command-processor write or a label whose
        // bytes an overlay holds (PendingGpuWriteBytesAnsweredByOverlays), read below as written.
        var size = (ulong)destination.Length;
        if (_imageCache.HasGpuModifiedImageBytes(address, size))
        {
            return false;
        }

        if (_gpuWrites.MayCover(address, size) && _gpuWrites.PendingSerial(address, size, CompletedSerial, HostRead) != 0 &&
            !PendingGpuWriteBytesAnsweredByOverlays(address, size, clean))
        {
            // A run of a table a pending copy writes: its words read one by one (TryReadGuestWord, TryReadCleanGuestWord) are
            // each answered through that copy, after a walk of the write records for each. The run asks once.
            if (!CapturesCopies || _pendingCopies.Count == 0 || (clean && !CleanReadsLanded) ||
                !TryReadThroughPendingCopy(address, destination))
            {
                return false;
            }

            NotePendingAnswer(address, destination.Length);
            return true;
        }

        if (!_backing.TryReadBacking(address, destination))
        {
            return false;
        }

        ApplyPendingCommandProcessorBytes(address, destination);
        ApplyPendingLabelBytes(address, destination);
        return true;
    }

    /// <summary>
    /// SHARPEMU_METAL_V2_RESIDENT_OVERLAY_READS=0 refuses a resident read over any pending GPU write again, the
    /// command-processor writes and labels an overlay holds included (a44c29f14).
    /// </summary>
    internal bool ResidentOverlayReads { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_RESIDENT_OVERLAY_READS") != "0";

    // Longest range answered byte group by byte group; a longer one is refused as before (the caller reads its words).
    private const ulong ResidentOverlayAnswerMaxBytes = 256;

    /// <summary>
    /// Whether every byte of the range that a pending GPU write covers is held by a pending command-processor write or
    /// label: the write recorded last over it (a later GPU write forgets the overlay bytes it covers,
    /// NoteHeldCopyWrite), so the bytes as written are what memory holds once everything pending has landed, the value
    /// the overlays answer TryReadGuest and TryReadGuestWord with. A command-processor write or label is itself such a
    /// pending GPU write until it lands (EncodeOrderedCopies notes it), so without this a resident read of its bytes
    /// was always refused and the overlay applied after the test never answered one. Tested a dword at a time, each
    /// dword whole by one overlay; anything else refuses. A clean read is answered only where a clean word read would
    /// be, as the interface asks (TryReadCleanGuestWord): from a command-processor write's overlay, never a label's
    /// (a branch write guard's clean word read refuses a pending label), and not with SHARPEMU_CLEAN_READ_LANDED=0 or
    /// SHARPEMU_METAL_V2_CONCURRENT_OVERLAY_READS=0, which refuse or wait instead.
    /// </summary>
    private bool PendingGpuWriteBytesAnsweredByOverlays(ulong address, ulong size, bool clean)
    {
        if (!ResidentOverlayReads || size > ResidentOverlayAnswerMaxBytes || address > ulong.MaxValue - size ||
            (_cpOverlay.Count == 0 && _labelOverlay.Count == 0) ||
            (clean && (!CleanReadsLanded || !ConcurrentOverlayReads)))
        {
            return false;
        }

        var labels = !clean && _labelOverlay.Count != 0;
        if (labels)
        {
            // A label whose bytes the CPU has rewritten since is no longer what memory will hold.
            _labelOverlay.DropChangedBaselines(address, size, LabelBaselineReader());
        }

        var completed = _completedSerialReader ??= () => CompletedSerial;
        var end = address + size;
        for (var chunk = address; chunk < end;)
        {
            var next = Math.Min((chunk & ~3UL) + sizeof(uint), end);
            var length = next - chunk;
            if (_gpuWrites.PendingSerial(chunk, length, CompletedSerial, HostRead) != 0 &&
                _cpOverlay.Coverage(chunk, length, completed) != MetalOverlayCoverage.Full &&
                (!labels || _labelOverlay.Coverage(chunk, length, completed) != MetalOverlayCoverage.Full))
            {
                return false;
            }

            chunk = next;
        }

        return true;
    }

    // Between the ranges of a cluster lies what others read and write: a write that may be left out over a program's constants
    // is, over the ranges themselves.
    private bool IsEachLeftAlone(ReadOnlySpan<ulong> addresses, ReadOnlySpan<int> lengths)
    {
        if (_constantBlocks.Count == 0 || HostRead != MetalHostRead.Program)
        {
            return false;
        }

        for (var index = 0; index < addresses.Length; index++)
        {
            if (_gpuWrites.PendingSerial(addresses[index], (ulong)lengths[index], CompletedSerial, HostRead) != 0)
            {
                return false;
            }
        }

        return true;
    }

    // Ranges closer than this share one ownership and overlay test in TryCompareResidentGuestBytes.
    private const ulong CompareClusterGapBytes = 16 * 1024;

    // Labels elsewhere do not affect these bytes. Keep the ordinary reader for any
    // cluster whose pages may hold one, including page-filter collisions.
    internal bool CompareLabelRangesEnabled { get; set; } =
        SharpEmu.ShaderCompiler.PerfSwitches.Enabled("SHARPEMU_RESOURCE_COMPARE_LABEL_RANGES");
    private long _residentCompareCalls;
    private long _residentCompareHits;
    private long _residentCompareLabelSafe;
    private long _residentCompareLabelRefused;
    private long _residentCompareOwnershipRefused;
    private long _residentCompareAliasRefused;
    private long _residentCompareChanged;
    private long _residentCompareInvalid;
    private long _residentCompareReleased;

    private string TakeResidentCompareCounters() =>
        $" rescmp_calls={Interlocked.Exchange(ref _residentCompareCalls, 0)}" +
        $" rescmp_hits={Interlocked.Exchange(ref _residentCompareHits, 0)}" +
        $" rescmp_label_safe={Interlocked.Exchange(ref _residentCompareLabelSafe, 0)}" +
        $" rescmp_label_refused={Interlocked.Exchange(ref _residentCompareLabelRefused, 0)}" +
        $" rescmp_owner_refused={Interlocked.Exchange(ref _residentCompareOwnershipRefused, 0)}" +
        $" rescmp_alias_refused={Interlocked.Exchange(ref _residentCompareAliasRefused, 0)}" +
        $" rescmp_changed={Interlocked.Exchange(ref _residentCompareChanged, 0)}" +
        $" rescmp_invalid={Interlocked.Exchange(ref _residentCompareInvalid, 0)}" +
        $" rescmp_released={Interlocked.Exchange(ref _residentCompareReleased, 0)}";

    // TryReadResidentGuestBytes for each range, compared where it lies. The same refusals apply
    // (a GPU-modified image over a byte, a recorded GPU write still pending, a pending command-processor
    // write), tested once for each
    // run of nearby ranges rather than for each range, and a refusal answers false for the
    // caller to read the ranges itself. So do the cases this does not model: possibly overlapping
    // label bytes (reading them retires entries), a released single-copy chunk (reading restores it),
    // a range that is not one backed view, and an alias access the backing will not admit.
    public unsafe bool TryCompareResidentGuestBytes(
        ReadOnlySpan<ulong> addresses, ReadOnlySpan<int> lengths, ReadOnlySpan<int> offsets, ReadOnlySpan<byte> recorded)
    {
        _residentCompareCalls++;
        var count = addresses.Length;
        if (count == 0)
        {
            return true;
        }

        if (_concurrentAssumptions is { } assumptions)
        {
            return TryCompareResidentGuestBytesConcurrent(addresses, lengths, offsets, recorded, assumptions);
        }

        if (lengths.Length != count || offsets.Length != count)
        {
            _residentCompareInvalid++;
            return false;
        }
        if (_backing.SingleCopy is { ReleasedChunks: > 0 })
        {
            _residentCompareReleased++;
            return false;
        }

        var start = 0;
        while (start < count)
        {
            var low = addresses[start];
            var high = low;
            var end = start;
            while (end < count)
            {
                var address = addresses[end];
                var length = lengths[end];
                var offset = offsets[end];
                if (length <= 0 || offset < 0 || offset > recorded.Length - length || ulong.MaxValue - address < (ulong)length)
                {
                    _residentCompareInvalid++;
                    return false;
                }

                if (end > start && (address < low || (address > high && address - high > CompareClusterGapBytes)))
                {
                    break;
                }

                high = Math.Max(high, address + (ulong)length);
                end++;
            }

            var size = high - low;
            if (_labelOverlay.Count != 0)
            {
                if (!CompareLabelRangesEnabled || _labelOverlay.MayOverlap(low, size))
                {
                    _residentCompareLabelRefused++;
                    return false;
                }
                _residentCompareLabelSafe++;
            }
            if (_imageCache.HasGpuModifiedImageBytes(low, size) ||
                (_gpuWrites.MayCover(low, size) && _gpuWrites.PendingSerial(low, size, CompletedSerial, MetalHostRead.Commands) != 0 &&
                 !IsEachLeftAlone(addresses[start..end], lengths[start..end])) ||
                (_cpOverlay.Count != 0 &&
                 _cpOverlay.Coverage(low, size, _completedSerialReader ??= () => CompletedSerial) != MetalOverlayCoverage.None))
            {
                _residentCompareOwnershipRefused++;
                return false;
            }

            start = end;
        }

        if (!_backing.TryEnterBackingAliasAccess())
        {
            _residentCompareAliasRefused++;
            return false;
        }

        try
        {
            for (var index = 0; index < count; index++)
            {
                var length = lengths[index];
                if (!_backing.TryResolveBackingAlias(addresses[index], (ulong)length, out var alias))
                {
                    _residentCompareAliasRefused++;
                    return false;
                }
                if (!new ReadOnlySpan<byte>((void*)alias, length).SequenceEqual(recorded.Slice(offsets[index], length)))
                {
                    _residentCompareChanged++;
                    return false;
                }
            }
        }
        finally
        {
            _backing.ExitBackingAliasAccess();
        }
        _residentCompareHits++;
        return true;
    }

    public bool ComparesGuestWords => true;

    // A program evaluation's recorded reads compared where they lie (IShaderPipelineHost.TryCompareGuestWords): off the
    // worker, each range takes the ownership test a word read of it takes, recorded as that read records it
    // (TryCompareGuestWordsConcurrent); on the worker, TryCompareResidentGuestBytes's refusals, under which a word read
    // would read every byte straight from memory.
    private bool TryCompareGuestWordsCore(ReadOnlySpan<ulong> addresses, ReadOnlySpan<int> lengths, ReadOnlySpan<byte> recorded)
    {
        var count = addresses.Length;
        if (lengths.Length != count)
        {
            return false;
        }

        if (count == 0)
        {
            return recorded.IsEmpty;
        }

        if (_concurrentAssumptions is { } assumptions)
        {
            return TryCompareGuestWordsConcurrent(addresses, lengths, recorded, assumptions);
        }

        Span<int> offsets = count <= 128 ? stackalloc int[count] : new int[count];
        var offset = 0;
        for (var index = 0; index < count; index++)
        {
            offsets[index] = offset;
            offset += Math.Max(lengths[index], 0);
        }

        return offset == recorded.Length && TryCompareResidentGuestBytes(addresses, lengths, offsets, recorded);
    }

    private Func<ulong, bool>? _dataWritePending;

    // A data-only table word the GPU may still be writing: the shader is re-planned to load
    // it on the device (DeviceDataLoads). Asked without waiting. A pending store with no
    // evaluated range covers every address, so it names no word in particular and teaches
    // nothing; only a recorded range that reaches this dword does.
    public Func<ulong, bool>? DataWritePending =>
        MetalV2Diagnostics.DataLoadsOnDevice ? _dataWritePending ??= IsDataWordPending : null;

    private Func<ulong, bool>? _bindingWritePending;

    public Func<ulong, bool>? BindingWritePending =>
        MetalV2Diagnostics.DataLoadsOnDevice ? _bindingWritePending ??= address => IsWordPending(address, unbounded: true) : null;

    private bool IsDataWordPending(ulong address) => IsWordPending(address, unbounded: false);

    // The program resolve thread asks as well as the worker: there the snapshot query reads the
    // records without retiring any (PendingSerial retires, which a second thread doing corrupted
    // the bucket dictionary - an IndexOutOfRangeException in Note on the worker, in split runs),
    // and a read the worker raced teaches nothing, as an unbounded store does (unless the caller asks for those too).
    private bool IsWordPending(ulong address, bool unbounded)
    {
        if (!_gpuWrites.MayCover(address, sizeof(uint)))
        {
            return false;
        }

        // A word a command-processor copy still has to write is one the CPU knows (CapturesCopies): its reads never wait, so
        // the shader keeps it in its table and is not translated again.
        // Nor is a write a constant read ahead has stood for the wait on (IsAwaitedWrite).
        if (_relay.IsGpuQueueThread)
        {
            var serial = _gpuWrites.PendingSerial(address, sizeof(uint), CompletedSerial, HostRead);
            return serial != 0 && (unbounded || _gpuWrites.LastMatch.Origin != MetalGpuWriteOrigin.Unbounded) &&
                !IsAwaitedWrite(address, serial, worker: true) && !IsCapturedCopyWord(address);
        }

        return _gpuWrites.TryPendingSerialSnapshot(address, sizeof(uint), SignaledSerial(), out var pending, includeUnbounded: unbounded, HostRead) &&
            pending != 0 && !IsAwaitedWrite(address, pending, worker: false) && !IsCapturedCopyWordConcurrent(address);
    }

    // Resource tables are read straight from the backing, so a WRITE_DATA that patched one
    // and has yet to land would otherwise be read as the table it replaced.
    private void ApplyPendingCommandProcessorBytes(ulong address, Span<byte> destination)
    {
        if (_cpOverlay.Count != 0 &&
            _cpOverlay.Coverage(address, (ulong)destination.Length, _completedSerialReader ??= () => CompletedSerial) !=
            MetalOverlayCoverage.None)
        {
            _cpOverlay.Apply(address, destination);
            Interlocked.Increment(ref _overlayReads);
        }
    }

    // Releases the pipelines, modules and samplers once the threads that read them (the pipeline compiler's, the
    // buffer-word variant builders) have ended. With keep (another thread left running reads them), or with one of
    // those left running, nothing is released. Returns whether they were released.
    private bool DisposePipelines(bool keep)
    {
        // Let whatever is still compiling finish before the device goes away.
        var compilerEnded = _compiler?.Stop() ?? true;
        _compiler = null;
        var buildersEnded = StopBufferWordBuilders();
        if (keep || !compilerEnded || !buildersEnded)
        {
            return false;
        }

        // What this run added to the title's archive is written before its functions go.
        MetalBinaryArchive.For(_device)?.Flush(wait: true, TimeSpan.FromSeconds(10));
        foreach (var entry in _pipelineEntries.Values)
        {
            ReleaseBufferWordVariants(entry);
            if (entry.State != 0)
            {
                ReleaseState(entry.State);
            }

            // The first rectangle state is entry.State itself.
            for (var index = 1; index < (entry.RectangleStates?.Length ?? 0); index++)
            {
                if (entry.RectangleStates![index] != 0)
                {
                    ReleaseState(entry.RectangleStates[index]);
                }
            }
        }

        _pipelineEntries.Clear();
        foreach (var state in _depthStencilStates.Values)
        {
            MetalNative.SendVoid(state, SelRelease);
        }

        _depthStencilStates.Clear();
        foreach (var module in _modules)
        {
            try
            {
                if (module.Deferred)
                    module.Job?.CancelIfQueued();
                module.Compiling?.Wait();
            }
            catch (AggregateException)
            {
                // A compile that failed left nothing to release.
            }

            if (module.Function != 0)
            {
                MetalNative.SendVoid(module.Function, SelRelease);
            }

            if (module.LodFunction != 0)
            {
                MetalNative.SendVoid(module.LodFunction, SelRelease);
            }

            ReleaseSpecializedFunctions(module);
            if (module.Library != 0)
            {
                ReleaseLibrary(module.Library);
            }

            ReleaseRectangleForms(module);
            ReleasePrimitiveIdForm(module);

            if (module.PointFunction != 0)
            {
                MetalNative.SendVoid(module.PointFunction, SelRelease);
                ReleaseLibrary(module.PointLibrary);
            }

            ReleaseRemappedFunctions(module);
        }

        _modules.Clear();
        Volatile.Write(ref _moduleTableCount, 0);
        Array.Clear(_moduleTable);
        foreach (var sampler in _samplers.Values)
        {
            MetalNative.SendVoid(sampler.Handle, SelRelease);
        }

        _samplers.Clear();
        _samplerGeneration++;
        return true;
    }
}

[Flags]
internal enum MetalDepthStencilUse : byte
{
    None = 0,
    DepthTest = 1,
    DepthWrite = 2,
    StencilTest = 4,
    StencilWrite = 8,
}

