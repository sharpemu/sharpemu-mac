// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

// Dispatches of a program whose LDS is in device memory (LocalDataShareSpill, Gen5MslTranslator.LdsSpill.cs).
internal sealed partial class MetalRenderHost
{
    private readonly object _ldsSpillLock = new();
    private nint _ldsSpillBuffer;
    private ulong _ldsSpillAddress;

    // The groups of the reserved dispatch that have not been recorded yet: its command buffer stays open until they are.
    private ulong _ldsSpillGroupsLeft;

    public uint LocalDataShareSpillCapacity => LocalDataShareSpill.MaxSlots;

    // Metal states no limit on the threadgroups of a grid (1,000,000 on one axis run whole), so a dispatch whose counts the
    // guest's own packet holds runs all of them. Counts read from a record are capped: MaxIndirectWorkGroups.
    public (uint X, uint Y, uint Z) MaxComputeWorkGroupCount => (uint.MaxValue, uint.MaxValue, uint.MaxValue);

    // The buffer always has every slot (32 MB, made for the first such program), so a reservation never replaces one that
    // recorded or prepared bindings already name; asking again for a dispatch that waited changes nothing.
    public uint ReserveLocalDataShareSpill(ulong groups)
    {
        _ = LocalDataShareSpillAddress();
        _ldsSpillGroupsLeft = groups;
        return LocalDataShareSpill.Slots(groups, LocalDataShareSpillCapacity);
    }

    public void DispatchLocalDataShareSpillChunk(in LocalDataShareSpill.Chunk chunk, bool afterPrevious)
    {
        if (_pendingComputePipeline is not { SpillsLds: true })
        {
            throw Fatal("A chunk of a dispatch whose LDS is in device memory has no such program bound.");
        }

        if (afterPrevious)
        {
            // It takes the slots of the chunk before it.
            NextDispatchMayOverlap = false;
        }

        DispatchGroups(chunk.GroupsX, chunk.GroupsY, chunk.GroupsZ, (chunk.BaseX, chunk.BaseY, chunk.BaseZ));
    }

    private ulong LocalDataShareSpillAddress()
    {
        lock (_ldsSpillLock)
        {
            if (_ldsSpillBuffer == 0)
            {
                _ldsSpillBuffer = _guestMemory.CreateResidentSharedBuffer(
                    LocalDataShareSpill.MaxSlots * LocalDataShareSpill.SlotBytes, "compute.lds-spill", out _, out _ldsSpillAddress);
            }

            return _ldsSpillAddress;
        }
    }

    // Binds the group base of a spilled-LDS program and counts its groups off; true once the whole dispatch is recorded,
    // as it is for any other program.
    private unsafe bool BindSpillChunk(nint encoder, MetalPipelineEntry entry, uint groupsX, uint groupsY, uint groupsZ,
        (uint X, uint Y, uint Z) groupBase)
    {
        if (!entry.SpillsLds)
        {
            return true;
        }

        var groups = LocalDataShareSpill.GroupCount(groupsX, groupsY, groupsZ);
        if (groups > LocalDataShareSpillCapacity || groups > _ldsSpillGroupsLeft)
        {
            throw Fatal($"A dispatch whose LDS is in device memory has more groups than slots reserved for it: " +
                $"groups={groupsX}x{groupsY}x{groupsZ} left={_ldsSpillGroupsLeft} slots={LocalDataShareSpillCapacity}.");
        }

        var words = stackalloc uint[3] { groupBase.X, groupBase.Y, groupBase.Z };
        MetalNative.SendSetBytes(encoder, SelHullSetBytes, (nint)words, 3 * sizeof(uint), Gen5MslArgumentLayout.GroupBaseBufferIndex);
        _ldsSpillGroupsLeft -= groups;
        return _ldsSpillGroupsLeft == 0;
    }

    // The group counts of a dispatch the GPU reads are not known here, so its groups cannot be given slots.
    private void RefuseSpilledIndirectDispatch(MetalPipelineEntry entry)
    {
        if (entry.SpillsLds)
        {
            throw Fatal($"A dispatch whose LDS is in device memory has GPU-counted groups: hash=0x{entry.VertexHash:X16}.");
        }
    }

    private void DisposeLdsSpill()
    {
        if (_ldsSpillBuffer != 0)
        {
            _guestMemory.ReleaseMeshletBuffer(_ldsSpillBuffer);
            _ldsSpillBuffer = 0;
            _ldsSpillAddress = 0;
        }
    }
}
