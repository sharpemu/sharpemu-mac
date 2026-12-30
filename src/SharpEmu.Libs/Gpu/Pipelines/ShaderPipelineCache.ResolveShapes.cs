// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Pipelines;

// A draw the resolve memo has not seen, answered from what an earlier draw with its registers resolved
// (GraphicsResolveShapes). A game that hands each draw its own constants through user data misses the memo at every draw,
// and nearly every such draw differs from an earlier one in the user data words alone.
//
// Where the user data words reach a full resolution (ResolveGraphicsProgramsCore), and what stands for each here:
// - the source of each stage: made again from the draw's words, with the pointer of WithGeometryUserDataAddress;
// - the vertex table pointers: the tables are read again for the draw, through the read that refuses what the GPU may still
//   write and notes the answer for the check at the take. The attributes and buffers are decoded from them as a full
//   resolution does, and what of them the vertex program is built from picks it among those kept (Shape.Layout);
// - the program lookup: only the number of words is in its key, and that number is in the register half of the memo key;
// - the materialization and the permutation it picks: ShaderProgramCache.TryCompleteProgramUnshared, pixel stage first,
//   the push data cursor going on into the vertex stage;
// - the vertex program's outputs where they follow the pixel permutation (an amplified primitive shader): the params the
//   draw's own permutation reads pick the vertex program among those kept (GraphicsResolveShapes.Shape.OutputMask).
// Everything else it reads is a register of that half, or one of the guest reads checked below as a memo hit checks them.
internal sealed partial class ShaderPipelineCache
{
    // What the last full resolution picked, under _resolveGate like _lastSources: set as it returns, so a resolution made
    // inside it (a guest read that runs deferred work) leaves nothing behind.
    private readonly record struct ResolvedShape(ProgramSourceEntry? VertexEntry, ShaderSource? VertexSource, bool GeometryPointer,
        ProgramSourceEntry? PixelEntry, ShaderSource? PixelSource, bool OutputsFollowPixel);

    private ResolvedShape _lastShape;

    // Graphics stages read none of the lookup options once their entry is known.
    private static readonly StageCompileOptions ShapeOptions = new();

    private static readonly ThreadCounter _graphicsShaped = new();

    [ThreadStatic]
    private static List<uint>? t_layoutWords;

    // A shape taken, with the tables its draw's vertex inputs were decoded from (null layout: the program reads none).
    private readonly record struct TakenShape(GraphicsResolveShapes.Shape Shape, VertexLayoutMemo? Layout, ulong AttributeTable, ulong BufferTable);

    // The draw's programs from the shape of its registers, or null with why it is resolved in full (counted). keep: the
    // full resolution is to be kept as the shape of these registers (StoreResolveShape). kept: the memo is to hold the answer;
    // only then will its stages be revalidated.
    private GraphicsPrograms? TryTakeResolveShape(GraphicsResolveMemo memo, RegisterBanks banks, in KeptGraphicsFlags flags, bool kept,
        out bool keep, out TakenShape source)
    {
        keep = false;
        source = default;
        if (memo.Shapes.Find(memo.RegisterHash, memo.RegisterKey) is not { } shape)
        {
            keep = true;
            GraphicsResolveShapes.NoteRefused(ResolveShapeRefusal.New);
            return null;
        }

        if (!ShapeStands(shape))
        {
            keep = true;
            GraphicsResolveShapes.NoteRefused(ResolveShapeRefusal.Stale);
            return null;
        }

        var first = shape;
        var vertex = shape.VertexSource;
        var pixel = shape.PixelSource;
        var proved = kept || LiveSwitches.ResolveLeanTakes.Value == 0;
        if (!SameProgram(vertex, "vertex") || (pixel is not null && !SameProgram(pixel, "pixel")))
        {
            keep = true;
            GraphicsResolveShapes.NoteRefused(ResolveShapeRefusal.Header);
            return null;
        }

        if (pixel is not null &&
            PixelStageInputResolver.CustomInterpolationMask(pixel.Registered, shape.PixelSemanticCount) != shape.PixelCustomMask)
        {
            keep = true;
            GraphicsResolveShapes.NoteRefused(ResolveShapeRefusal.Semantics);
            return null;
        }

        var vertexRegisters = banks.Shader.Vertex;
        var vertexWords = UserData(vertexRegisters.GeometryUserScalars, vertexRegisters.GeometryResource2.UserScalarCount, probeWrittenRegisters: true,
            vertex.Address, "vertex", ref shape.VertexUserData);
        VertexLayoutMemo? layout = null;
        ulong attributeTable = 0, bufferTable = 0;
        uint[] layoutWords = [];
        if (shape.Tables is { } tables)
        {
            attributeTable = VertexInputResolver.ReadTablePointer(vertexWords, tables.VertexAttributeRegister);
            bufferTable = VertexInputResolver.ReadTablePointer(vertexWords, tables.VertexBufferRegister);
            layout = VertexInputResolver.ReadResidentLayout(_host, tables, attributeTable, bufferTable, vertex.Address, shape.Decoded);
            if (layout is null)
            {
                GraphicsResolveShapes.NoteRefused(ResolveShapeRefusal.Tables);
                return null;
            }

            shape.Decoded = layout;
            var words = t_layoutWords ??= [];
            words.Clear();
            StageStaticKey.AddAttributes(layout.Attributes, words);
            if (shape.With(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(words), mask: null, anyOutputs: true) is not { } variant)
            {
                keep = true;
                GraphicsResolveShapes.NoteRefused(ResolveShapeRefusal.Layout);
                return null;
            }

            // The variant's own words: a read below can resolve another draw on this thread, which uses the scratch.
            layoutWords = variant.Layout;
            shape = variant;
        }

        if (!_programs.CompletesUnshared(shape.VertexEntry) || (shape.PixelEntry is { } asked && !_programs.CompletesUnshared(asked)))
        {
            GraphicsResolveShapes.NoteRefused(ResolveShapeRefusal.NotFast);
            return null;
        }

        var pushDataCursor = 0u;
        ShaderProgram pixelProgram = default;
        ShaderStageResources pixelStage = default;
        ShaderProgramCache.UnsharedRefusal refused;
        if (pixel is not null)
        {
            var registers = banks.Shader.Pixel;
            var words = UserData(registers.UserScalars, registers.Resource2.UserScalarCount, probeWrittenRegisters: true, pixel.Address, "pixel",
                ref shape.PixelUserData);
            if (!_programs.TryCompleteProgramUnshared(shape.PixelEntry!, pixel with { UserData = words }, ShapeOptions, ref pushDataCursor,
                out pixelProgram, out pixelStage, out refused, proved))
            {
                GraphicsResolveShapes.NoteStageRefused(refused);
                return null;
            }
        }

        if (shape.OutputsFollowPixel)
        {
            if (first.With(layoutWords, OutputMask(pixel, pixelStage)) is not { } variant)
            {
                keep = true;
                GraphicsResolveShapes.NoteRefused(ResolveShapeRefusal.Outputs);
                return null;
            }

            shape = variant;
        }

        var vertexSource = shape.GeometryPointer
            ? BehindGeometryPointer(vertex, vertexWords, vertexRegisters.GeometryUserDataAddress)
            : vertex with { UserData = vertexWords };
        if (!_programs.TryCompleteProgramUnshared(shape.VertexEntry, vertexSource, ShapeOptions, ref pushDataCursor,
            out var vertexProgram, out var vertexStage, out refused, proved))
        {
            GraphicsResolveShapes.NoteStageRefused(refused);
            return null;
        }

        // A load learned, a program replaced or the vertex tables dropped while the stages were read.
        if (!ShapeStands(shape))
        {
            GraphicsResolveShapes.NoteRefused(ResolveShapeRefusal.Stale);
            return null;
        }

        var template = shape.Template;
        var vertexInput = layout is null
            ? template.VertexInput.CopyWithStage(vertexStage)
            : template.VertexInput.CopyWithTables(layout.Attributes, layout.Buffers, vertexStage);
        var pixelInput = pixel is null ? template.PixelInput : template.PixelInput.CopyWithStage(pixelStage);
        source = new(shape, layout, attributeTable, bufferTable);
        GraphicsResolveShapes.NoteTaken();
        if (!proved)
        {
            GraphicsResolveShapes.NoteUnproved();
        }

        return new GraphicsPrograms(vertexInput, pixelInput)
        {
            Vertex = vertexProgram,
            Pixel = pixelProgram,
            Available = template.Available,
            SolidClear = template.SolidClear,
            PositionStream = layout is null ? template.PositionStream : FindPositionStream(vertexInput),
            DisableBlending = template.DisableBlending,
            DropUnwrittenColorTargets = template.DropUnwrittenColorTargets,
        };
    }

    // StageCompileOptions.MeshOutputLocationMask of an amplified primitive shader, as ResolveGraphicsProgramsCore sets it.
    private static uint? OutputMask(ShaderSource? pixel, in ShaderStageResources pixelStage) =>
        pixel is null ? 0u : pixelStage.Program?.InputLocationMask;

    private bool ShapeStands(GraphicsResolveShapes.Shape shape) =>
        shape.ContentEpoch == _programs.ContentEpoch && shape.TablesGeneration == _vertexTables.Generation &&
        shape.DeviceDataGeneration == DeviceDataLoads.Generation;

    private bool SameProgram(ShaderSource source, string label) =>
        ReferenceEquals(_registry.Require(source.Address, label), source.Registered) &&
        HashOf(source.Registered, source.Address, label) == source.Hash;

    // Verify: what the shape answered against a full resolution of the draw, as a memo hit is verified.
    private GraphicsPrograms VerifyResolveShape(GraphicsResolveMemo memo, in TakenShape source, GraphicsPrograms taken, RegisterBanks banks,
        ReadOnlySpan<ColorComponentMap> targetExportMapping, in KeptGraphicsFlags flags)
    {
        var entry = new GraphicsResolveMemo.Entry { Key = [], Hash = memo.Hash };
        Describe(entry, source, taken);
        return VerifyResolveMemo(memo, entry, taken, GraphicsProgramsComparer.Fingerprint(taken), banks, targetExportMapping, flags);
    }

    // Keeps a shaped answer under the filled key, as StoreResolveMemo keeps a full resolution: what a hit re-checks is what the
    // shape was taken by. Without the shared tier.
    private static void KeepShaped(GraphicsResolveMemo memo, in TakenShape source, GraphicsPrograms programs)
    {
        if (programs.VertexInput.Stage.Resources.Origin is null || (source.Shape.PixelSource is not null && programs.PixelInput.Stage.Resources.Origin is null))
        {
            GraphicsResolveMemo.NoteUncacheable(ResolveMemoUncacheable.Origin);
            return;
        }

        var entry = memo.Store();
        Describe(entry, source, programs);
        entry.Fingerprint = memo.Mode == ResolveMemoMode.Verify ? GraphicsProgramsComparer.Fingerprint(programs) : 0;
    }

    // What revalidates the programs a shape answered with (TryTakeResolveMemo).
    private static void Describe(GraphicsResolveMemo.Entry entry, in TakenShape source, GraphicsPrograms programs)
    {
        var shape = source.Shape;
        entry.Programs = programs;
        entry.VertexShader = shape.VertexSource.Registered;
        entry.VertexAddress = shape.VertexSource.Address;
        entry.VertexHash = shape.VertexSource.Hash;
        entry.PixelShader = shape.PixelSource?.Registered;
        entry.PixelAddress = shape.PixelSource?.Address ?? 0;
        entry.PixelHash = shape.PixelSource?.Hash ?? 0;
        entry.TableWords = source.Layout is null ? null : VertexInputResolver.TableWordsOf(shape.Tables!, source.Layout);
        entry.AttributeTable = source.AttributeTable;
        entry.BufferTable = source.BufferTable;
        entry.PixelSemanticCount = shape.PixelSemanticCount;
        entry.PixelCustomMask = shape.PixelCustomMask;
        entry.ContentEpoch = shape.ContentEpoch;
        entry.DeviceDataGeneration = shape.DeviceDataGeneration;
        entry.TablesGeneration = shape.TablesGeneration;
    }

    // Keeps what the full resolution just made (_lastShape) as the shape of the filled key's registers, when another draw
    // with them can be answered from it; called under _resolveGate. The generations are those from before the resolution.
    private void StoreResolveShape(GraphicsResolveMemo memo, GraphicsPrograms programs, bool pixelActive, int deviceDataGeneration,
        long contentEpoch, long linkedLookups, long tablesGeneration)
    {
        var resolved = _lastShape;
        if (NotKept(resolved, programs, pixelActive, deviceDataGeneration, contentEpoch, linkedLookups, tablesGeneration, out var metadata) is { } why)
        {
            GraphicsResolveShapes.NoteNotKept(why);
            return;
        }

        List<uint> layout = [];
        StageStaticKey.AddAttributes(programs.VertexInput.Attributes, layout);
        var pixelSource = pixelActive ? resolved.PixelSource : null;
        memo.Shapes.Store(memo.RegisterHash, new GraphicsResolveShapes.Shape
        {
            Key = memo.RegisterKey.ToArray(),
            Template = new GraphicsPrograms(programs.VertexInput.WithoutStage(), pixelActive ? programs.PixelInput.WithoutStage() : programs.PixelInput)
            {
                Available = programs.Available,
                SolidClear = programs.SolidClear,
                PositionStream = programs.PositionStream,
                DisableBlending = programs.DisableBlending,
                DropUnwrittenColorTargets = programs.DropUnwrittenColorTargets,
            },
            VertexEntry = resolved.VertexEntry!,
            VertexSource = resolved.VertexSource,
            GeometryPointer = resolved.GeometryPointer,
            PixelEntry = pixelActive ? resolved.PixelEntry : null,
            PixelSource = pixelSource,
            PixelSemanticCount = pixelSource is null ? 0 : Math.Min(Math.Min(pixelSource.Registered.InputSemanticsCount, programs.PixelInput.InputCount),
                (uint)PixelInputInfo.InterpolatorCount),
            PixelCustomMask = pixelSource is null ? 0 : programs.PixelInput.CustomInterpolationMask,
            OutputsFollowPixel = resolved.OutputsFollowPixel,
            OutputMask = resolved.OutputsFollowPixel ? OutputMask(pixelSource, programs.PixelInput.Stage) : null,
            Tables = VertexInputResolver.ReadsTables(metadata!) ? metadata : null,
            Layout = [.. layout],
            ContentEpoch = contentEpoch,
            DeviceDataGeneration = deviceDataGeneration,
            TablesGeneration = tablesGeneration,
        });
    }

    private ResolveShapeNotKept? NotKept(in ResolvedShape resolved, GraphicsPrograms programs, bool pixelActive, int deviceDataGeneration,
        long contentEpoch, long linkedLookups, long tablesGeneration, out VertexTableMetadata? metadata)
    {
        metadata = null;
        return !programs.Available ? ResolveShapeNotKept.Unavailable
        : programs.MeshInput is not null ? ResolveShapeNotKept.Mesh
        : programs.Tessellation is not null || programs.VertexInput.Tessellation is not null ? ResolveShapeNotKept.Tessellation
        : !pixelActive && programs.PixelInput.QuadDrop != QuadDrop.None ? ResolveShapeNotKept.EmptyPixel
        : HasCalls(programs.VertexInput.Stage) || HasCalls(programs.PixelInput.Stage) ? ResolveShapeNotKept.Calls
        : _programs.LinkedLookups != linkedLookups ? ResolveShapeNotKept.Linked
        : DeviceDataLoads.Generation != deviceDataGeneration ? ResolveShapeNotKept.DeviceData
        : _programs.ContentEpoch != contentEpoch ? ResolveShapeNotKept.Content
        : _vertexTables.Generation != tablesGeneration ? ResolveShapeNotKept.TablesDropped
        : resolved.VertexSource is { Registered.IsRawProgram: true } || (pixelActive && resolved.PixelSource is { Registered.IsRawProgram: true })
            ? ResolveShapeNotKept.RawProgram
        : !MadeBy(resolved.VertexEntry, resolved.VertexSource, programs.VertexInput.Stage) ? ResolveShapeNotKept.VertexEntry
        : pixelActive && !MadeBy(resolved.PixelEntry, resolved.PixelSource, programs.PixelInput.Stage) ? ResolveShapeNotKept.PixelEntry
        : !_vertexTables.TryGet(resolved.VertexSource!.Registered, resolved.VertexSource.Hash, out metadata) || metadata is null
            ? ResolveShapeNotKept.NoTableMetadata
        : null;
    }

    // Whether the entry the lookup named last holds the permutation the stage was handed.
    private static bool MadeBy(ProgramSourceEntry? entry, ShaderSource? source, in ShaderStageResources stage)
    {
        if (entry is null || source is null || stage.Program is not { } program)
        {
            return false;
        }

        foreach (var permutation in entry.PermutationArray)
        {
            if (ReferenceEquals(permutation.Program, program))
            {
                return true;
            }
        }

        return false;
    }
}
