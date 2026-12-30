// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.FrameState;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;

namespace SharpEmu.Libs.Gpu.GpuCommands;

public sealed partial class GpuCommandInterpreter
{
    // What a queue carries from one submission to the next. A test holds every other instance field to a list of its own, so a new
    // field cannot be left out of a recording unnoticed.
    internal static readonly string[] SavedFields =
    [
        nameof(_contextValues), nameof(_contextKnown), nameof(_pushedValues), nameof(_pushedKnown), nameof(_constantRam),
        nameof(Registers), nameof(SubmitId), nameof(IndexTypeAndSize), nameof(IndexBufferSize), nameof(IndexBaseAddress),
        nameof(DrawIndirectArgumentsBase), nameof(DispatchIndirectArgumentsBase), nameof(_instanceCount),
        nameof(_deferredInstanceCountAddress), nameof(_instanceCountPacketAddress), nameof(DrawIndexOffset), nameof(UserDataMarker),
        nameof(PredicateSkip), nameof(ConditionalWaitEnabled), nameof(ConstantEngineCount), nameof(DrawEngineCount),
        nameof(ConstantEngineComplete), nameof(_occlusionCounterStart), nameof(_selectedOcclusionCounter),
        nameof(_occlusionDumpStrideBytes), nameof(_occlusionDumpInstanceMask), nameof(AtomicReturnMeData), nameof(AtomicReturnMeValid),
        nameof(AtomicReturnPfpData), nameof(AtomicReturnPfpValid), nameof(_predicationVisible), nameof(_predicationSet),
        nameof(_occlusionQueryOpen), nameof(_dispatchMayOverlap), nameof(_writeBackSinceLabel),
    ];

    internal void SaveFrameState(BinaryWriter writer, PlainGraph graph)
    {
        // Only what runs right now says so. A display wait or a release remembers the submission it stopped in, and that may be long over;
        // whether one is unfinished is the queue's to say (CommandStreamQueue.SaveFrameState).
        if (_execution is not null)
        {
            throw new InvalidOperationException($"Queue {QueueId} runs a submission at this moment.");
        }

        graph.WriteNamed(writer, this, SavedFields);
        TypedRegisters.SaveFrameState(writer, graph);
    }

    // Registers this build decodes and an older one only kept as they were written. In a recording of this build nothing changes by it.
    private static readonly uint[] DecodedLater =
        [ContextRegisterOffset.PaScAaMaskX0Y0X1Y0, ContextRegisterOffset.PaScAaMaskX0Y1X1Y1, ContextRegisterOffset.PaScConservativeRasterizationCntl];

    private void ReplayNewerRegisters()
    {
        var context = TypedRegisters.Context;
        foreach (var offset in DecodedLater)
        {
            if (!_contextKnown[offset])
            {
                continue;
            }

            var value = _contextValues[offset];
            switch (offset)
            {
                case ContextRegisterOffset.PaScAaMaskX0Y0X1Y0:
                    context.QuadMask = (context.QuadMask & 0xFFFF_FFFF_0000_0000) | value;
                    break;
                case ContextRegisterOffset.PaScAaMaskX0Y1X1Y1:
                    context.QuadMask = (uint)context.QuadMask | ((ulong)value << 32);
                    break;
                case ContextRegisterOffset.PaScConservativeRasterizationCntl:
                    context.RasterMode.OverRasterize = (value & 1) != 0;
                    break;
            }
        }
    }

    internal void LoadFrameState(BinaryReader reader, PlainGraph graph)
    {
        if (_execution is not null)
        {
            throw new InvalidOperationException($"Queue {QueueId} is inside a submission: it cannot take a saved state.");
        }

        graph.ReadNamed(reader, this, SavedFields);
        TypedRegisters.LoadFrameState(reader, graph);
        ReplayNewerRegisters();
        RegisterBanks.FillFreshStamps(_contextStamps);
    }
}
