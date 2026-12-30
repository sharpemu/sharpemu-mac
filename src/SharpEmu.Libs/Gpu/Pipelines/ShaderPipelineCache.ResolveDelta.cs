// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Pipelines;

// The programs of a draw from those of the draw job right before it, when only the user data words differ (ResolveDelta). It is
// TryTakeResolveShape with the earlier draw known instead of looked up, so most of what a shape or a memo entry checks is left
// out. What is, and why it holds:
// - the memo key and the shape's register key: they are made of the registers, and the command thread found every register
//   stamp but the user data's unchanged. What else is in them comes from the program inputs, which are equal for that reason;
// - content epoch, table generation, learned device loads, the header record at each address (_registry.Require) and with it
//   the pixel input semantics (a record is replaced only when a shader is registered): all four are in the program state
//   stamp, compared before (ParallelProgramPrefetch.TryResolveDelta) and after the words are read;
// - the permutation: the specialization is compared by the rebuild, and the pixel stage's push data comes first and is the
//   same, so the lookup would find the same one.
// The hash of each stage's code is not left out: what the stream queues between two draws without gating the second (a
// WRITE_DATA, a DMA, a label) may write code, so no order of jobs says that it stands.
// The words themselves are left out nowhere: vertex tables and descriptors are read again through the reads that note their
// answers for the take, whether or not the user data moved.
//
// Off the shared tier, as a shard's shape is: nothing here belongs to that tier but the vertex table metadata, asked for once
// per run of deltas under its gate.
internal sealed partial class ShaderPipelineCache
{
    [ThreadStatic]
    private static List<uint>? t_deltaLayout;

    [ThreadStatic]
    private static List<uint>? t_baseLayout;

    public GraphicsPrograms? TryResolveGraphicsDelta(RegisterBanks banks, ResolveDeltaBase last, out ResolveDeltaRefusal refusal)
    {
        var programs = last.Programs!;
        if (!last.Described && DescribeDeltaBase(banks, last, programs) is { } why)
        {
            refusal = why;
            return null;
        }

        var vertexShader = last.VertexShader!;
        var vertexInput = programs.VertexInput;
        var pixelInput = programs.PixelInput;
        if (HashOf(vertexShader, vertexShader.CodeAddress, "vertex") != vertexInput.Stage.Program!.Hash ||
            (last.PixelShader is { } pixel && HashOf(pixel, pixel.CodeAddress, "pixel") != pixelInput.Stage.Program!.Hash))
        {
            refusal = ResolveDeltaRefusal.Identity;
            return null;
        }

        var vertexRegisters = banks.Shader.Vertex;
        var vertexWords = UserData(vertexRegisters.GeometryUserScalars, vertexRegisters.GeometryResource2.UserScalarCount, probeWrittenRegisters: true,
            vertexShader.CodeAddress, "vertex");
        VertexLayoutMemo? layout = null;
        if (last.Tables is { } tables)
        {
            layout = VertexInputResolver.ReadResidentLayout(_host, tables,
                VertexInputResolver.ReadTablePointer(vertexWords, tables.VertexAttributeRegister),
                VertexInputResolver.ReadTablePointer(vertexWords, tables.VertexBufferRegister), vertexShader.CodeAddress, last.Layout);
            if (layout is null)
            {
                refusal = ResolveDeltaRefusal.Tables;
                return null;
            }

            last.Layout = layout;
            if (SameItems(layout.Attributes, vertexInput.Attributes))
            {
                // The base's own arrays while they hold the same: equal inputs stay the same object.
                if (SameItems(layout.Buffers, vertexInput.Buffers))
                {
                    layout = null;
                }
            }
            else if (!SameProgramAttributes(layout.Attributes, vertexInput.Attributes))
            {
                refusal = ResolveDeltaRefusal.Layout;
                return null;
            }
        }

        // Pixel stage first, as every resolution reads them.
        ShaderStageResources? pixelStage = null;
        if (last.PixelShader is { } shader)
        {
            var registers = banks.Shader.Pixel;
            var words = UserData(registers.UserScalars, registers.Resource2.UserScalarCount, probeWrittenRegisters: true, shader.CodeAddress, "pixel");
            if (!TryDeltaStage(pixelInput.Stage, words, pointer: null, out pixelStage, out refusal))
            {
                return null;
            }
        }

        if (!TryDeltaStage(vertexInput.Stage, vertexWords, last.GeometryPointer ? vertexRegisters.GeometryUserDataAddress : null,
            out var vertexStage, out refusal))
        {
            return null;
        }

        // A load learned, a program replaced or the vertex tables dropped while the words were read.
        if (ProgramState != last.State)
        {
            refusal = ResolveDeltaRefusal.ProgramState;
            return null;
        }

        if (layout is null && vertexStage is null && pixelStage is null)
        {
            return programs;
        }

        if (layout is not null)
        {
            vertexInput = vertexInput.CopyWithTables(layout.Attributes, layout.Buffers, vertexStage ?? vertexInput.Stage);
        }
        else if (vertexStage is { } rebuilt)
        {
            vertexInput = vertexInput.CopyWithStage(rebuilt);
        }

        return new GraphicsPrograms(vertexInput, pixelStage is { } stage ? pixelInput.CopyWithStage(stage) : pixelInput)
        {
            Vertex = programs.Vertex,
            Pixel = programs.Pixel,
            Available = programs.Available,
            SolidClear = programs.SolidClear,
            PositionStream = layout is null ? programs.PositionStream : FindPositionStream(vertexInput),
            DisableBlending = programs.DisableBlending,
            DropUnwrittenColorTargets = programs.DropUnwrittenColorTargets,
        };
    }

    // What the deltas of this draw need besides its programs, or why it has none.
    private ResolveDeltaRefusal? DescribeDeltaBase(RegisterBanks banks, ResolveDeltaBase last, GraphicsPrograms programs)
    {
        if (DrawReuseDisabled || _registry.HasFrontend || _programs.TracesLookups)
        {
            return ResolveDeltaRefusal.Unsupported;
        }

        var vertexStage = programs.VertexInput.Stage;
        var pixelStage = programs.PixelInput.Stage;
        var pixelActive = last.Inputs.PixelActive;
        // A pixel program without a pixel stage of the draw's: ShaderProgramCache.EmptyPixel.
        if (programs.MeshInput is not null || programs.Tessellation is not null || programs.VertexInput.Tessellation is not null ||
            vertexStage.Program is null || (pixelStage.Program is not null) != pixelActive)
        {
            return ResolveDeltaRefusal.Kind;
        }

        if (HasCalls(vertexStage) || HasCalls(pixelStage))
        {
            return ResolveDeltaRefusal.Calls;
        }

        if (ResourceMaterializer.FastPlanOf(vertexStage.Resources) is not { } vertexPlan ||
            (pixelActive && ResourceMaterializer.FastPlanOf(pixelStage.Resources) is null))
        {
            return ResolveDeltaRefusal.NotFast;
        }

        var vertexShader = _registry.Require(banks.Shader.Vertex.ExportAddress, "vertex");
        var pixelShader = pixelActive ? _registry.Require(banks.Shader.Pixel.Address, "pixel") : null;
        if (vertexShader.IsRawProgram || pixelShader is { IsRawProgram: true })
        {
            return ResolveDeltaRefusal.Kind;
        }

        VertexTableMetadata? tables;
        EnterShared(SharedReason.Delta);
        try
        {
            if (!_vertexTables.TryGet(vertexShader, vertexStage.Program.Hash, out tables) || tables is null)
            {
                return ResolveDeltaRefusal.Tables;
            }
        }
        finally
        {
            Monitor.Exit(_resolveGate);
        }

        if (!ReferenceEquals(tables, last.Tables))
        {
            // Decoded for the semantics of another program.
            last.Layout = null;
        }

        last.Tables = VertexInputResolver.ReadsTables(tables) ? tables : null;
        last.VertexShader = vertexShader;
        last.PixelShader = pixelShader;
        // WithGeometryUserDataAddress: a plan whose user data begins at s0 has the pointer in front of the registers' words.
        last.GeometryPointer = vertexPlan.UserDataBase == 0;
        last.Described = true;
        return null;
    }

    // The base's stage for these user data words: changed is null while it stands as it is, read again through its proof or its
    // program; else what a lookup of the draw makes.
    private bool TryDeltaStage(in ShaderStageResources stage, ReadOnlySpan<uint> words, ulong? pointer, out ShaderStageResources? changed,
        out ResolveDeltaRefusal refusal)
    {
        changed = null;
        refusal = ResolveDeltaRefusal.Count;
        var held = stage.Resources.UserData;
        var first = pointer is null ? 0 : (int)VertexUserDataBase;
        if (held.Length != first + words.Length)
        {
            refusal = ResolveDeltaRefusal.WordCount;
            return false;
        }

        _host.BeginGuestWordReads();
        try
        {
            if (!words.SequenceEqual(held.AsSpan(first)))
            {
                // The words before the registers' are the pointer, which is a register the mark holds equal, and zeros.
                var userData = held.AsSpan().ToArray();
                words.CopyTo(userData.AsSpan(first));
                changed = _programs.RebuildFor(stage, userData, out refusal);
                return changed is not null;
            }

            var fast = _programs.RevalidateOrRebuild(stage, rebuild: true, out var rebuilt);
            if (fast == ResourceMaterializer.FastRevalidation.Current)
            {
                return true;
            }

            if (fast == ResourceMaterializer.FastRevalidation.Rebuilt)
            {
                changed = rebuilt;
                return true;
            }

            refusal = ShaderProgramCache.DeltaRefusalOf(fast);
            return false;
        }
        finally
        {
            _host.EndGuestWordReads();
        }
    }

    private static bool SameItems<T>(T[] left, T[] right) where T : IEquatable<T> =>
        ReferenceEquals(left, right) || left.AsSpan().SequenceEqual(right);

    private static bool SameProgramAttributes(VertexAttributeResource[] left, VertexAttributeResource[] right)
    {
        var first = t_deltaLayout ??= [];
        var second = t_baseLayout ??= [];
        first.Clear();
        second.Clear();
        StageStaticKey.AddAttributes(left, first);
        StageStaticKey.AddAttributes(right, second);
        return CollectionsMarshal.AsSpan(first).SequenceEqual(CollectionsMarshal.AsSpan(second));
    }

    // Whether a delta made a moment ago can be refused for this only because guest memory, or who owns it, moved since. The same
    // checks passed then, over the same registers, base and program cache state; these are the ones that read guest memory. The
    // others follow from what did not move: a delta refused for one of them should not have been made.
    private static bool ReadsGuestMemory(ResolveDeltaRefusal refusal) => refusal is ResolveDeltaRefusal.Identity or ResolveDeltaRefusal.Tables or
        ResolveDeltaRefusal.Layout or ResolveDeltaRefusal.Evaluate or ResolveDeltaRefusal.Failed or ResolveDeltaRefusal.Specialization or
        ResolveDeltaRefusal.NullSlot or ResolveDeltaRefusal.HeapRecords;

    // A difference is a race, not a hole, when guest memory moved between the two resolutions, told as VerifyResolveMemo tells it: a
    // recorded GPU write superseded a read; or the delta made again, by the same checks, is another one or is refused over what it
    // reads (ReadsGuestMemory); or the usual resolution made again answers what the delta did. When the program cache state moved
    // instead, nothing can be told and the take refuses the job for it: counted apart.
    public GraphicsPrograms VerifyGraphicsDelta(RegisterBanks banks, ResolveDeltaBase last, GraphicsPrograms delta, Func<GraphicsPrograms> resolve)
    {
        var usual = resolve();
        ResolveDelta.NoteVerified();
        if (GraphicsProgramsComparer.Difference(delta, usual) is not { } difference)
        {
            return delta;
        }

        var stages = GraphicsProgramsComparer.DescribeStages(delta, usual);
        if (_host.ConcurrentReadsSuperseded())
        {
            ResolveDelta.NoteRaced();
            return usual;
        }

        string? stands;
        if (TryResolveGraphicsDelta(banks, last, out var refusal) is { } again)
        {
            if (GraphicsProgramsComparer.Difference(delta, again) is not null)
            {
                ResolveDelta.NoteRaced();
                return usual;
            }

            stands = GraphicsProgramsComparer.Difference(delta, resolve());
            if (stands is null)
            {
                ResolveDelta.NoteRaced();
                return delta;
            }
        }
        else if (refusal == ResolveDeltaRefusal.ProgramState)
        {
            ResolveDelta.NoteVerifyReplanned();
            return usual;
        }
        else if (ReadsGuestMemory(refusal))
        {
            ResolveDelta.NoteRaced();
            return usual;
        }
        else
        {
            stands = "refused_" + refusal;
        }

        var message = $"[GPU][RESOLVE_DELTA] verify mismatch field={difference} again={stands} vs=0x{banks.Shader.Vertex.ExportAddress:X16} " +
            $"ps=0x{banks.Shader.Pixel.Address:X16} base={last.Index} delta_vs_usual=[{stages}].";
        Console.Error.WriteLine(message);
        throw GpuFatal.VerifyFailed(message);
    }
}
