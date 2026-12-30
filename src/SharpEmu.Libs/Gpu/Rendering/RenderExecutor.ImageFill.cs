// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Pipelines;

namespace SharpEmu.Libs.Gpu.Rendering;

public sealed partial class RenderExecutor
{
    // The region and value of a dispatch whose program is an image fill (ImageFillDetector), read now, in the dispatch's
    // place in the stream. Null when the program's registers are not the ones this dispatch gets its group and thread ids
    // in, when its groups are not the ones the program counts in, or when a component cannot be read. A component the GPU
    // has yet to write is one of those: most of these programs store no clear at all (Unreal hands its exposure from a
    // buffer to a texture with one), and a wait for the value would stall the frame at every such dispatch.
    private ImageFillCandidate? DecodeImageFill(ComputeInputInfo input, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator)
    {
        var program = input.StageRef.Program!;
        if (program.ImageFill is not { } fill || !_host.TakesImageFills)
        {
            return null;
        }

        var resources = input.StageRef.Resources;
        if (program.UserDataBase != 0 || program.UsesDeviceAddresses || program.WritesAnyBuffer || program.Images.Length != 1 || resources.Images.Length != 1 ||
            program.Images[0] is not { Class: ImageResourceClass.Storage, Written: true } || groupsX == 0 || groupsY == 0 || groupsZ == 0)
        {
            return Refuse<ImageFillCandidate>(program, $"image fill shape base={program.UserDataBase} images={program.Images.Length}");
        }

        ReadOnlySpan<uint> groups = [groupsX, groupsY, groupsZ];
        ReadOnlySpan<uint> local = [Math.Max(input.ThreadsX, 1), Math.Max(input.ThreadsY, 1), Math.Max(input.ThreadsZ, 1)];
        ReadOnlySpan<bool> hasGroupId = [input.GroupIdX, input.GroupIdY, input.GroupIdZ];
        var threads = (stackalloc uint[3] { 1, 1, 1 });
        var register = (uint)input.WorkgroupRegister;
        for (var axis = 0; axis < hasGroupId.Length; axis++)
        {
            if (axis < fill.Axes.Length)
            {
                var coordinate = fill.Axes[axis];
                var countsThreads = coordinate.ThreadIdRegister is { } thread
                    ? thread == axis && axis < input.ThreadIdCount && coordinate.GroupShift < 32 && 1u << (int)coordinate.GroupShift == local[axis]
                    : coordinate.GroupShift == 0 && local[axis] == 1;
                if (!hasGroupId[axis] || coordinate.GroupScalarRegister != register || !countsThreads)
                {
                    return Refuse<ImageFillCandidate>(program,
                        $"image fill axis={axis} group=s{coordinate.GroupScalarRegister}/s{register} id={hasGroupId[axis]} " +
                        $"shift={coordinate.GroupShift} local={local[axis]} thread={coordinate.ThreadIdRegister} ids={input.ThreadIdCount}");
                }

                threads[axis] = (dispatchInitiator & DispatchInitiatorUseThreadDimensions) != 0
                    ? groups[axis]
                    : (uint)Math.Min((ulong)groups[axis] * local[axis], uint.MaxValue);
            }

            register += hasGroupId[axis] ? 1u : 0;
        }

        // Past the user data the registers hold the group ids: a component moved from one of those differs per group.
        var userData = resources.UserData.AsSpan(0, (int)Math.Min(program.UserDataCount, (uint)resources.UserData.Length));
        var components = (stackalloc uint[4]);
        for (var component = 0; component < components.Length; component++)
        {
            var stored = fill.Components[component];
            components[component] = stored.Constant;
            if (stored.Word is { } word && !TryResolveFillWord(word, userData, out components[component], landedOnly: true))
            {
                return Refuse<ImageFillCandidate>(program, $"image fill component {component} unreadable or not written yet");
            }
        }

        return new ImageFillCandidate(threads[0], threads[1], threads[2], components[0], components[1], components[2], components[3]);
    }
}
