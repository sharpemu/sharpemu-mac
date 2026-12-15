// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// The host half of run-time depth compare (RuntimeDepthCompare, upstream #1210; the MSL half is
// Gen5MslTranslator.DepthCompare.cs). The shared engine gives each sampled 2D / 2D-array depth-compare image a colour
// twin (ImageResource.ColorCompareView on the native view, NativeCompareView on the twin), and a shader compares with
// the function of the S# bound at draw time instead of a literal baked into the program, so one pipeline serves every
// sampler. Per stage the host:
// - writes the CompareSamplers and CompareImages shader-data words (RuntimeDepthCompare.Write) from the bound S#s and
//   T#s, for draws, dispatches, binding packets and replays alike (WriteStageShaderData). Without them every run-time
//   compare reads function 0 (NEVER) and the native view;
// - binds only the view of a pair the shader samples for the bound T#: the native depth view when its format has a
//   depth equivalent, the colour twin otherwise; the other is bound null (BoundImageWords), as Vulkan does.
// The GPU process runs the shared engine itself (SplitGpuHost composes the whole backend there), so the program, its
// layout and the snapshot words this reads are all local to the process that binds.
internal sealed partial class MetalRenderHost
{
    private static readonly uint[] NullImageWords = new uint[8];

    // The T# a stage image binds: the bound descriptor, or a null one for the half of a compare pair the shader does not
    // sample for it (upstream VulkanVideoPresenter.BoundImageWords). Idempotent: a null T# stays null.
    internal static uint[] BoundImageWords(ImageResource image, uint[] words) =>
        (image.ColorCompareView >= 0 && RuntimeDepthCompare.UsesColor(words)) ||
        (image.NativeCompareView >= 0 && !RuntimeDepthCompare.UsesColor(words)) ? NullImageWords : words;

    // The run-time compare words of one stage; false, writing nothing, when the layout names more samplers or images
    // than the draw binds. CompareSamplerCount is the program's sampler count and CompareImageCount its image count
    // (BindingLayout.Allocate over the same SpecializedResourceInfo the program carries), and the snapshot holds one S#
    // and one T# per program sampler and image (PrepareBindings and the binding packet check that first), so a
    // mismatch is a program built from another plan: the caller refuses the stage (RuntimeDepthCompareMismatch) instead
    // of packing zeros, which would compare with NEVER. Pure, like WriteStageShaderData: the resolving thread runs it.
    internal static bool WriteRuntimeDepthCompare(uint[] shaderData, BindingLayout layout, ShaderResourceInfo info,
        ResourceSnapshot snapshot)
    {
        if (layout.CompareSamplerCount == 0 && layout.CompareImageCount == 0)
        {
            return true;
        }

        if (RuntimeDepthCompareMismatch(layout, info, snapshot) is not null)
        {
            return false;
        }

        RuntimeDepthCompare.Write(shaderData, layout, info.Images, snapshot.Images, snapshot.Samplers);
        return true;
    }

    // Why WriteRuntimeDepthCompare refused a stage, or null when it did not.
    private static string? RuntimeDepthCompareMismatch(BindingLayout layout, ShaderResourceInfo info, ResourceSnapshot snapshot) =>
        layout.CompareSamplerCount > (uint)snapshot.Samplers.Length ||
        layout.CompareImageCount > (uint)Math.Min(snapshot.Images.Length, info.Images.Count)
            ? $"compare_samplers={layout.CompareSamplerCount}/{snapshot.Samplers.Length} " +
              $"compare_images={layout.CompareImageCount}/{snapshot.Images.Length}/{info.Images.Count}"
            : null;
}
