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
// - the vertex table pointers: a program that reads vertex tables has no shape;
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

    // The draw's programs from the shape of its registers, or null with why it is resolved in full (counted). keep: the
    // full resolution is to be kept as the shape of these registers (StoreResolveShape).
    private GraphicsPrograms? TryTakeResolveShape(GraphicsResolveMemo memo, RegisterBanks banks, in KeptGraphicsFlags flags, out bool keep)
    {
        keep = false;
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

        var vertex = shape.VertexSource;
        var pixel = shape.PixelSource;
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
                out pixelProgram, out pixelStage, out refused))
            {
                GraphicsResolveShapes.NoteStageRefused(refused);
                return null;
            }
        }

        if (shape.OutputsFollowPixel)
        {
            if (shape.WithOutputs(OutputMask(pixel, pixelStage)) is not { } variant)
            {
                keep = true;
                GraphicsResolveShapes.NoteRefused(ResolveShapeRefusal.Outputs);
                return null;
            }

            shape = variant;
        }

        var vertexRegisters = banks.Shader.Vertex;
        var vertexWords = UserData(vertexRegisters.GeometryUserScalars, vertexRegisters.GeometryResource2.UserScalarCount, probeWrittenRegisters: true,
            vertex.Address, "vertex", ref shape.VertexUserData);
        var vertexSource = shape.GeometryPointer
            ? BehindGeometryPointer(vertex, vertexWords, vertexRegisters.GeometryUserDataAddress)
            : vertex with { UserData = vertexWords };
        if (!_programs.TryCompleteProgramUnshared(shape.VertexEntry, vertexSource, ShapeOptions, ref pushDataCursor,
            out var vertexProgram, out var vertexStage, out refused))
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
        var vertexInput = template.VertexInput.CopyWithStage(vertexStage);
        var pixelInput = pixel is null ? template.PixelInput : template.PixelInput.CopyWithStage(pixelStage);
        GraphicsResolveShapes.NoteTaken();
        return new GraphicsPrograms(vertexInput, pixelInput)
        {
            Vertex = vertexProgram,
            Pixel = pixelProgram,
            Available = template.Available,
            SolidClear = template.SolidClear,
            PositionStream = template.PositionStream,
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
    private GraphicsPrograms VerifyResolveShape(GraphicsResolveMemo memo, GraphicsPrograms taken, RegisterBanks banks,
        ReadOnlySpan<ColorComponentMap> targetExportMapping, in KeptGraphicsFlags flags)
    {
        var shape = memo.Shapes.Find(memo.RegisterHash, memo.RegisterKey)!;
        var entry = new GraphicsResolveMemo.Entry
        {
            Key = [],
            Hash = memo.Hash,
            Programs = taken,
            VertexShader = shape.VertexSource.Registered,
            VertexAddress = shape.VertexSource.Address,
            VertexHash = shape.VertexSource.Hash,
            PixelShader = shape.PixelSource?.Registered,
            PixelAddress = shape.PixelSource?.Address ?? 0,
            PixelHash = shape.PixelSource?.Hash ?? 0,
            PixelSemanticCount = shape.PixelSemanticCount,
            PixelCustomMask = shape.PixelCustomMask,
            ContentEpoch = shape.ContentEpoch,
            DeviceDataGeneration = shape.DeviceDataGeneration,
            TablesGeneration = shape.TablesGeneration,
        };
        return VerifyResolveMemo(memo, entry, taken, GraphicsProgramsComparer.Fingerprint(taken), banks, targetExportMapping, flags);
    }

    // Keeps what the full resolution just made (_lastShape) as the shape of the filled key's registers, when another draw
    // with them can be answered from it; called under _resolveGate. The generations are those from before the resolution.
    private void StoreResolveShape(GraphicsResolveMemo memo, GraphicsPrograms programs, bool pixelActive, int deviceDataGeneration,
        long contentEpoch, long linkedLookups, long tablesGeneration)
    {
        var resolved = _lastShape;
        if (NotKept(resolved, programs, pixelActive, deviceDataGeneration, contentEpoch, linkedLookups, tablesGeneration) is { } why)
        {
            GraphicsResolveShapes.NoteNotKept(why);
            return;
        }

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
            ContentEpoch = contentEpoch,
            DeviceDataGeneration = deviceDataGeneration,
            TablesGeneration = tablesGeneration,
        });
    }

    private ResolveShapeNotKept? NotKept(in ResolvedShape resolved, GraphicsPrograms programs, bool pixelActive, int deviceDataGeneration,
        long contentEpoch, long linkedLookups, long tablesGeneration) =>
        !programs.Available ? ResolveShapeNotKept.Unavailable
        : programs.MeshInput is not null ? ResolveShapeNotKept.Mesh
        : programs.Tessellation is not null || programs.VertexInput.Tessellation is not null ? ResolveShapeNotKept.Tessellation
        : HasCalls(programs.VertexInput.Stage) || HasCalls(programs.PixelInput.Stage) ? ResolveShapeNotKept.Calls
        : _programs.LinkedLookups != linkedLookups ? ResolveShapeNotKept.Linked
        : DeviceDataLoads.Generation != deviceDataGeneration ? ResolveShapeNotKept.DeviceData
        : _programs.ContentEpoch != contentEpoch ? ResolveShapeNotKept.Content
        : _vertexTables.Generation != tablesGeneration ? ResolveShapeNotKept.TablesDropped
        : resolved.VertexSource is { Registered.IsRawProgram: true } || (pixelActive && resolved.PixelSource is { Registered.IsRawProgram: true })
            ? ResolveShapeNotKept.RawProgram
        : !MadeBy(resolved.VertexEntry, resolved.VertexSource, programs.VertexInput.Stage) ? ResolveShapeNotKept.VertexEntry
        : pixelActive && !MadeBy(resolved.PixelEntry, resolved.PixelSource, programs.PixelInput.Stage) ? ResolveShapeNotKept.PixelEntry
        : !_vertexTables.TryGet(resolved.VertexSource!.Registered, resolved.VertexSource.Hash, out var metadata) || metadata is null
            ? ResolveShapeNotKept.NoTableMetadata
        : VertexInputResolver.ReadsTables(metadata) ? ResolveShapeNotKept.VertexTables
        : null;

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
