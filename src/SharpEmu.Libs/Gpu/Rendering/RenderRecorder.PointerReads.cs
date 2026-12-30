// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.Libs.Gpu.Rendering;

// Draws that read guest memory through device addresses and store nothing (SHARPEMU_DRAW_REPLAY_POINTER_READS).
//
// ResolvedDraw.WritesMemory is set for any device-address program. What each reader of it protects, and whether a draw that
// only reads needs that:
//   the replay and its seal, the recipes (IsReplayCandidate, SealReplay, FindRecipe)   no: the ranges are bound again
//   the repeat's template (RefuseArm)                                                  no: a delta binds through the replay
//   the programs handed to the next draw (AgcExports, _sinkStores)                     no: nothing it reads was written
//   PrepareMemoryWritingDraw                                                           the host's; nothing on Metal
//   shared offset runs, direct draws, resolve-ahead runs                               other features, left as they are
// WritesGuestMemory, a store by any stage outside the attachments, keeps all of them out as before.
//
// Binding again is what BindResources does with a range: owed stores and image contents over it land, its windows are named
// for the command buffer, and the address table is written again when either moved. It happens at every replay, also when the
// ranges are the sealed draw's, because other work moves those without touching a binding. A same-snapshot repeat encodes
// without binding anything, so it never draws such a template (DrawRepeat.Refusal.DeviceAddresses).
internal sealed partial class RenderRecorder
{
    private static readonly ThreadCounter _pointerReplays = new();
    private static readonly ThreadCounter _pointerVerified = new();
    private static readonly ThreadCounter _pointerVerifyMissed = new();

    // Why a program that reads through device addresses seals no replay basis: UnreplayableReason's answers for one.
    private static readonly string[] PointerRefusalNames =
        ["no_layout", "bindless", "device_addresses", "calls", "tessellation", "object_id", "quad_coverage", "frontend", "shader_data",
         "flattened_table", "call_records", "gds", "lds_spill", "device_address_fallback"];
    private static readonly ThreadCounter[] _pointerSealRefusals = Array.ConvertAll(PointerRefusalNames, _ => new ThreadCounter());

    private readonly Dictionary<ShaderProgramInfo, int> _pointerReplayRefusals = new(ReferenceEqualityComparer.Instance);
    private bool _replayExpected;

    internal static void TakePointerReadCounts(out long replays, out long verified, out long missed) =>
        (replays, verified, missed) = (_pointerReplays.Take(), _pointerVerified.Take(), _pointerVerifyMissed.Take());

    private static string TakePointerReadReport()
    {
        TakePointerReadCounts(out var replays, out var verified, out var missed);
        var builder = new System.Text.StringBuilder();
        builder.Append(System.Globalization.CultureInfo.InvariantCulture,
            $"pointer_replays={replays} pointer_verified={verified} pointer_verify_missed={missed} pointer_seal_refused=(");
        DrawRepeat.AppendCounts(builder, PointerRefusalNames, _pointerSealRefusals, "pointer_");
        return builder.Append(')').ToString();
    }

    private bool ReplaysPointerReads => LiveSwitches.DrawReplayPointerReads.Value != 0 && _host.ReplaysPointerReads;

    private static bool VerifiesPointerReads => LiveSwitches.DrawReplayPointerReads.Value == 2;

    /// <summary>
    /// Whether the draw keeps out of what a draw that stores is kept out of: a store of its own (WritesGuestMemory), or, where
    /// device-address reads are not bound again, any use of guest memory outside its bindings.
    /// </summary>
    internal bool StoresMemory(ResolvedDraw record) => record.WritesGuestMemory || (record.WritesMemory && !ReplaysPointerReads);

    private static bool ReadsPointers(in ShaderStageResources vertex, in ShaderStageResources pixel) =>
        vertex.Program is { UsesDeviceAddresses: true } || pixel.Program is { UsesDeviceAddresses: true };

    // An index into PointerRefusalNames, or -1. Table draws keep their own switch.
    private int PointerReplayRefusal(ShaderProgramInfo program)
    {
        ref var known = ref CollectionsMarshal.GetValueRefOrAddDefault(_pointerReplayRefusals, program, out var exists);
        if (!exists)
        {
            known = UnreplayableReason(program, ignoreFlattenedTable: _host.ReplaysTableDraws, ignorePointerReads: true) is { } reason
                ? Array.IndexOf(PointerRefusalNames, reason)
                : -1;
        }

        return known;
    }

    private void NotePointerSealRefusal(ShaderProgramInfo? program)
    {
        if (program is { UsesDeviceAddresses: true } && ReplaysPointerReads && PointerReplayRefusal(program) is var refusal and >= 0)
        {
            _pointerSealRefusals[refusal].Increment();
        }
    }

    // Under a verify, inside the open preparation, in the place of TryReplayDraw: SHARPEMU_DRAW_REPLAY_POINTER_READS=verify, or
    // a draw checked as a repeat or a delta (CompareNextReplay), whose comparison goes to that check.
    private void ExpectReplay(in DrawState state, VertexInputInfo vertexInput, PixelInputInfo pixelInput, bool vertexTable, bool pixelTable)
    {
        _replayExpected = _host.ExpectDrawReplay(in vertexInput.StageRef, in PixelStageOf(state.PixelActive, pixelInput),
            state.PixelActive, vertexTable, pixelTable);
        if (!_replayExpected && !_comparesReplay)
        {
            _pointerVerifyMissed.Increment();
        }
    }

    // Right after the full path committed its bindings.
    private void VerifyReplay(in DrawState state)
    {
        if (!_replayExpected)
        {
            return;
        }

        _replayExpected = false;
        var difference = _host.CompareDrawReplay(out var compared);
        if (_comparesReplay)
        {
            _replayComparison = _replayComparison with { Compared = compared, Difference = difference };
            return;
        }

        if (difference is not null)
        {
            throw _host.Fatal(
                $"SHARPEMU_DRAW_REPLAY_POINTER_READS=verify: a draw differs from its replay: " +
                $"vertex=0x{state.Programs.VertexInput.StageRef.Program?.Hash ?? 0:X16} " +
                $"pixel=0x{(state.PixelActive ? state.Programs.PixelInput.StageRef.Program?.Hash ?? 0 : 0):X16}: {difference}.");
        }

        (compared ? _pointerVerified : _pointerVerifyMissed).Increment();
    }
}
