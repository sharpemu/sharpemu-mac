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
// verify, for either: such a draw finds and acquires its targets as well, and stops at the first difference.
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
    private DrawState _verifyFound = DrawState.Create();
    private DrawState _verifyAcquired = DrawState.Create();

    private static string TakeTargetReuseReport() =>
        $"targets_across_depth_state=({Describe(DepthStateKeepNames, _depthStateKeeps)}) " +
        $"targets_behind_stores=({Describe(StoreKeepNames, _storeKeeps)}) " +
        FormattableString.Invariant($"targets_verified={_keptTargetsVerified.Take()} ");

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

    // verify: what finding the targets gives, beside what the kept ones are; the draw's own state is untouched.
    private void VerifyFoundTargets(ResolvedDraw record, in DrawState asked, in DrawState restored)
    {
        var kept = _inPlace;
        DrawState.CopyBound(ref _verifyFound, in asked);
        FindTargets(ref _verifyFound);
        for (var index = 0; index < restored.ColorCount; index++)
        {
            if (_verifyFound.Colors[index].Image != restored.Colors[index].Image)
            {
                throw KeptTargetsDiffer(record, "find", $"color {index} is another image");
            }

            if (!SameColorTarget(in _verifyFound.Colors[index].Resolution, in restored.Colors[index].Resolution))
            {
                throw KeptTargetsDiffer(record, "find", $"color {index} resolves to another subresource");
            }
        }

        if (restored.DepthResolved)
        {
            if (_verifyFound.Depth.Image != restored.Depth.Image)
            {
                throw KeptTargetsDiffer(record, "find", "depth is another image");
            }

            if (!SameDepthTarget(_verifyFound.Depth.Target.Target, restored.Depth.Target.Target))
            {
                throw KeptTargetsDiffer(record, "find", "depth resolves to another subresource");
            }
        }

        if (_host.DrawScope != kept.Token)
        {
            throw KeptTargetsDiffer(record, "find", "the lookup changed what the image cache holds");
        }
    }

    // verify: the acquisition itself, inside the open preparation, right before the kept attachments take its place.
    private void VerifyAcquiredTargets(ResolvedDraw record, in DrawState state)
    {
        var kept = _inPlace;
        DrawState.CopyBound(ref _verifyAcquired, in state);
        AcquireAttachments(record.Context, ref _verifyAcquired);
        for (var index = 0; index < state.ColorCount; index++)
        {
            if (_verifyAcquired.Colors[index].View != kept.Views[index])
            {
                throw KeptTargetsDiffer(record, "acquire", $"color {index} has another view");
            }
        }

        if (state.Depth.HasTarget && _verifyAcquired.Depth.View != kept.DepthView)
        {
            throw KeptTargetsDiffer(record, "acquire", "depth has another view");
        }

        if (!SameRendering(in _verifyAcquired.Rendering, in kept.Rendering))
        {
            throw KeptTargetsDiffer(record, "acquire", "the rendering state differs");
        }

        if (_host.DrawScope != kept.Token)
        {
            throw KeptTargetsDiffer(record, "acquire", "the acquisition changed what the image cache holds");
        }

        _keptTargetsVerified.Increment();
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
