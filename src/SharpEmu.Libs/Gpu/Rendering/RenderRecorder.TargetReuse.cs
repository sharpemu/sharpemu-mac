// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Libs.Gpu.Rendering;

// Two more draws that render into what the previous one did (RepeatsPreviousTargets), on a host that keys the reuse on the
// target registers (IRenderHost.ReusesTargetsAcrossPrograms). Both stand on the proof that is there already: the same pass is
// open and the image cache's binding epoch and image set have not moved (DrawScopeToken), so a lookup or an acquisition that
// repeats an earlier one finds the same images and views and changes nothing. What is new is which draws repeat an earlier one.
//
// SHARPEMU_KEEP_TARGETS_ACROSS_DEPTH_STATE: a draw that only tests or writes depth and stencil another way. The executor gives
// layouts with the same attachments one AttachmentVersion. Of the rest of the depth and stencil state an acquisition reads
// DepthAttachmentUse alone, so the attachments serve a draw whose uses are among those they were acquired for: writes that were
// announced to the image cache stay announced, writes that were not are acquired.
//
// SHARPEMU_KEEP_TARGETS_BEHIND_STORES: the draw behind one whose fragment stores wait for the end of the pass. Those stores
// move what the attachments stand on only where they reach the attachments' own bytes: a store to an image the GPU wrote before
// moves no epoch, so the bytes are compared here, and a store of unknown bytes keeps nothing.
//
// verify, for either: such a draw finds and acquires its targets as well, and stops at the first difference. The scope can move
// under that work without the kept targets being wrong (JudgeVerified): another thread stored into guest memory an image or its
// metadata covers (verify_raced), or the lookup was the first behind GPU work that completed and dropped what it had noted of
// that work's metadata keys (verify_settled). Without verify the next lookup does the second, and the first ends the reuse in
// TryRestoreAttachments, which asks for the scope again right before the attachments are taken.
internal sealed partial class RenderRecorder
{
    [Flags]
    private enum ReuseProof : byte
    {
        None = 0,
        DepthState = 1,
        Stores = 2,
    }

    internal enum StoreKeep
    {
        Kept,
        Off,
        NoAttachments,
        VertexStores,
        Overlap,
        NoPass,
        Count,
    }

    internal enum DepthStateKeep
    {
        Kept,
        Off,
        OtherUse,
        Count,
    }

    private static readonly string[] StoreKeepNames = ["kept", "off", "no_attachments", "vertex_stores", "overlap", "no_pass"];
    private static readonly string[] DepthStateKeepNames = ["kept", "off", "other_use"];
    private static readonly ThreadCounter[] _storeKeeps = Array.ConvertAll(StoreKeepNames, static _ => new ThreadCounter());
    private static readonly ThreadCounter[] _depthStateKeeps = Array.ConvertAll(DepthStateKeepNames, static _ => new ThreadCounter());
    private static readonly ThreadCounter _keptTargetsVerified = new();
    private static readonly ThreadCounter _keptTargetsRaced = new();
    private static readonly ThreadCounter _keptTargetsRacedDiffering = new();
    private static readonly ThreadCounter _keptTargetsSettled = new();
    private DrawState _verifyFound = DrawState.Create();
    private DrawState _verifyAcquired = DrawState.Create();

    private static string TakeTargetReuseReport() =>
        $"targets_across_depth_state=({Describe(DepthStateKeepNames, _depthStateKeeps)}) " +
        $"targets_behind_stores=({Describe(StoreKeepNames, _storeKeeps)}) " +
        FormattableString.Invariant($"targets_verified={_keptTargetsVerified.Take()} ") +
        FormattableString.Invariant($"targets_verify_raced={_keptTargetsRaced.Take()} targets_verify_raced_differing={_keptTargetsRacedDiffering.Take()} targets_verify_settled={_keptTargetsSettled.Take()} ");

    private static string Describe(string[] names, ThreadCounter[] counters) =>
        string.Join(",", names.Zip(counters, static (name, counter) => FormattableString.Invariant($"{name}={counter.Take()}")));

    private void NoteAcquiredTargets(ResolvedDraw record)
    {
        _inPlace.DepthUse = record.DepthUse;
        _inPlace.Proofs = ReuseProof.None;
    }

    // A draw of another target version whose attachments are the kept ones, acquired for every use it has of them.
    private bool RepeatsAcrossDepthState(ResolvedDraw record, InPlaceDraw kept, bool count)
    {
        if (record.AttachmentVersion != kept.AttachmentVersion || record.AttachmentVersion == 0)
        {
            return false;
        }

        var outcome = LiveSwitches.KeepTargetsAcrossDepthState.Value == 0 ? DepthStateKeep.Off
            : (record.DepthUse & ~kept.DepthUse) != 0 ? DepthStateKeep.OtherUse
            : DepthStateKeep.Kept;
        if (count)
        {
            _depthStateKeeps[(int)outcome].Increment();
            if (outcome == DepthStateKeep.Kept)
            {
                kept.Proofs |= ReuseProof.DepthState;
            }
        }

        return outcome == DepthStateKeep.Kept;
    }

    // The targets the find adjusted (InPlaceDraw.AdjustedTargets), when the draw asks for the attachments that were found: the
    // others are already what the find would make of them.
    private static uint RestoreMaskOf(ResolvedDraw record, InPlaceDraw kept) =>
        LiveSwitches.KeepTargetsAcrossDepthState.Value != 0 && record.AttachmentVersion == kept.AttachmentVersion &&
        record.AttachmentVersion != 0 && kept.FoundLayout.Epoch is not null
            ? kept.AdjustedTargets
            : uint.MaxValue;

    // After a draw whose fragment stores were deferred: its targets are kept for the next draw, or dropped.
    private void KeepTargetsBehindStores(ResolvedDraw record, ref DrawState state)
    {
        var outcome = KeepsTargetsBehindStores(in state);
        if (outcome == StoreKeep.Kept)
        {
            KeepTargets(record, ref state);
            if (_inPlace.Valid)
            {
                _inPlace.Proofs |= ReuseProof.Stores;
            }
            else
            {
                outcome = StoreKeep.NoPass;
            }
        }
        else
        {
            DropInPlace(InPlaceDrop.FragmentStores);
        }

        _storeKeeps[(int)outcome].Increment();
    }

    private StoreKeep KeepsTargetsBehindStores(in DrawState state)
    {
        if (LiveSwitches.KeepTargetsBehindStores.Value == 0 || !RenderExecutor.WideTargetReuse || !_host.ReusesTargetsAcrossPrograms)
        {
            return StoreKeep.Off;
        }

        if (state.ColorCount == 0 && !state.Depth.HasTarget)
        {
            return StoreKeep.NoAttachments;
        }

        // Stores no barrier orders, through device addresses or to storage images of the vertex stage: their bytes are not noted.
        if (_vertexStoresUnordered && _host.RenderPassSerial == _vertexStoresPass)
        {
            return StoreKeep.VertexStores;
        }

        for (var index = 0; index < state.ColorCount; index++)
        {
            if (StoresMayReach(state.Colors[index].Resolution.Request.Description))
            {
                return StoreKeep.Overlap;
            }
        }

        return state.Depth.HasTarget && StoresMayReach(state.Depth.Target.Target.Request.Description) ? StoreKeep.Overlap : StoreKeep.Kept;
    }

    private bool StoresMayReach(ImageDescription description) =>
        StoresMayReach(description.Data) || StoresMayReach(description.Stencil) || StoresMayReach(description.Metadata.Range);

    // FragmentWritesMayCover answers true for stores of unknown bytes.
    private bool StoresMayReach(GuestSpan range) => range.Size != 0 && FragmentWritesMayCover(range.Address, (ulong)range.Size);

    private bool VerifiesKeptTargets =>
        (_inPlace.Proofs & (LiveSwitches.KeepTargetsAcrossDepthState.Value == 2 ? ReuseProof.DepthState : 0)) != 0 ||
        (_inPlace.Proofs & (LiveSwitches.KeepTargetsBehindStores.Value == 2 ? ReuseProof.Stores : 0)) != 0;

    // verify: what finding the targets gives, beside what the kept ones are; the draw's own state is untouched. False when
    // another thread moved the scope meanwhile: the draw then finds its targets as one that keeps none.
    private bool VerifyFoundTargets(ResolvedDraw record, in DrawState asked, in DrawState restored)
    {
        var before = _host.DrawScopeMoves;
        DrawState.CopyBound(ref _verifyFound, in asked);
        FindTargets(ref _verifyFound);
        return JudgeVerified(record, "find", before, FoundDifference(in _verifyFound, in restored));
    }

    private static string? FoundDifference(in DrawState found, in DrawState restored)
    {
        for (var index = 0; index < restored.ColorCount; index++)
        {
            if (found.Colors[index].Image != restored.Colors[index].Image)
            {
                return $"color {index} is another image";
            }

            if (!SameColorTarget(in found.Colors[index].Resolution, in restored.Colors[index].Resolution))
            {
                return $"color {index} resolves to another subresource";
            }
        }

        if (!restored.DepthResolved)
        {
            return null;
        }

        return found.Depth.Image != restored.Depth.Image ? "depth is another image"
            : !SameDepthTarget(found.Depth.Target.Target, restored.Depth.Target.Target) ? "depth resolves to another subresource"
            : null;
    }

    // verify: the acquisition itself, inside the open preparation, right before the kept attachments take its place. False when
    // another thread moved the scope meanwhile: what was acquired here is then the draw's (TakeVerifiedAcquisition).
    private bool VerifyAcquiredTargets(ResolvedDraw record, in DrawState state)
    {
        var before = _host.DrawScopeMoves;
        DrawState.CopyBound(ref _verifyAcquired, in state);
        AcquireAttachments(record.Context, ref _verifyAcquired);
        if (!JudgeVerified(record, "acquire", before, AcquiredDifference(in _verifyAcquired, _inPlace)))
        {
            _verifyAcquisitionScope = _host.DrawScopeMoves?.All;
            return false;
        }

        _keptTargetsVerified.Increment();
        return true;
    }

    private static string? AcquiredDifference(in DrawState acquired, InPlaceDraw kept)
    {
        for (var index = 0; index < acquired.ColorCount; index++)
        {
            if (acquired.Colors[index].View != kept.Views[index])
            {
                return $"color {index} has another view";
            }
        }

        return acquired.Depth.HasTarget && acquired.Depth.View != kept.DepthView ? "depth has another view"
            : !SameRendering(in acquired.Rendering, in kept.Rendering) ? "the rendering state differs"
            : null;
    }

    // Whether the kept targets stand after a step made again. The scope was the kept one before the step, so what moved it since
    // is the step's own work or another thread's; from a host that does not tell whose, every move counts as the step's.
    private bool JudgeVerified(ResolvedDraw record, string step, DrawScopeMoves? before, string? difference)
    {
        var kept = _inPlace;
        var after = _host.DrawScopeMoves;
        var token = _host.DrawScope;
        if (before is { } start && after is { } end)
        {
            var own = (ulong)(end.Own - start.Own);
            if (end.All - DrawScopeMoves.AllOf(kept.Token) != own || (token.IsActive && DrawScopeMoves.AllOf(token) != end.All))
            {
                _keptTargetsRaced.Increment();
                if (difference is not null)
                {
                    // Whether the other thread's store made the difference cannot be told from here.
                    _keptTargetsRacedDiffering.Increment();
                }

                return false;
            }

            if (end.OwnChanges != start.OwnChanges)
            {
                difference ??= "it changed what the image cache holds";
            }
            else if (difference is null && own != 0 && token.Scope == kept.Token.Scope)
            {
                _keptTargetsSettled.Increment();
                kept.Token = token;
                return true;
            }
        }

        if (token != kept.Token)
        {
            difference ??= !token.IsActive ? "it ended the pass, or left a refresh owed"
                : token.Scope != kept.Token.Scope ? "it began another pass"
                : "it changed what the image cache holds";
        }

        return difference is null ? true : throw KeptTargetsDiffer(record, step, difference);
    }

    // The scope under which VerifyAcquiredTargets left an acquisition for its draw.
    private ulong? _verifyAcquisitionScope;

    // The acquisition a raced check made for this draw: a second one would no longer find a clear the first one took over.
    private bool TakeVerifiedAcquisition(ref DrawState state)
    {
        if (_verifyAcquisitionScope is not { } scope)
        {
            return false;
        }

        _verifyAcquisitionScope = null;
        if (_host.DrawScopeMoves?.All != scope)
        {
            return false;
        }

        DrawState.CopyBound(ref state, in _verifyAcquired);
        return true;
    }

    // The clear value of a colour attachment that loads no clear is what the last clear left there: nothing reads it.
    private static bool SameRendering(in RenderingState acquired, in RenderingState kept)
    {
        var left = acquired;
        var right = kept;
        for (var index = 0; index < left.ColorAttachmentCount; index++)
        {
            ref var color = ref left.ColorAttachments[index];
            ref readonly var other = ref right.ColorAttachments[index];
            if (!color.IsClear && !other.IsClear)
            {
                color = color with { ClearWord0 = other.ClearWord0, ClearWord1 = other.ClearWord1, ClearWord2 = other.ClearWord2, ClearWord3 = other.ClearWord3 };
            }
        }

        return left.Equals(right);
    }

    private Exception KeptTargetsDiffer(ResolvedDraw record, string step, string difference)
    {
        var names = string.Join("+", new[]
        {
            (_inPlace.Proofs & ReuseProof.DepthState) != 0 ? LiveSwitches.KeepTargetsAcrossDepthState.Name : null,
            (_inPlace.Proofs & ReuseProof.Stores) != 0 ? LiveSwitches.KeepTargetsBehindStores.Name : null,
        }.Where(static name => name is not null));
        return _host.Fatal(
            $"{names}=verify: the {step} step of a draw differs from the targets it kept: {difference}: submit={record.SubmitId} " +
            $"packet=0x{record.PacketAddress:X16} vertex=0x{record.State.Programs?.VertexInput.StageRef.Program?.Hash ?? 0:X16} " +
            $"pixel=0x{(record.State.PixelActive ? record.State.Programs?.PixelInput.StageRef.Program?.Hash ?? 0 : 0):X16} " +
            $"target_version={record.TargetVersion} attachment_version={record.AttachmentVersion} " +
            $"depth_use={record.DepthUse} kept_use={_inPlace.DepthUse}.");
    }
}
