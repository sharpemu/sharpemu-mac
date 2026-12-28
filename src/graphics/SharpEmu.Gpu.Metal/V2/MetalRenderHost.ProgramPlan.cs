// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using MslImageResourceClass = SharpEmu.ShaderCompiler.Resources.ImageResourceClass;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// What binding a program asks of the program alone, worked out at its first bind and kept with it: the shape of every image
/// slot, the null binding an empty slot takes, which buffers are written, the shader data's length, the argument buffer's
/// fields. An open-world title binds ~8,700 stages a frame with about fourteen image slots and ten buffers each, and every one
/// of these was derived again per slot from the resource lists, or looked up by the layout or the hash.
/// The lists of a compiled program never change (they are part of the permutation the module was compiled for), so a plan
/// never goes stale. It holds nothing of a descriptor.
/// </summary>
internal sealed partial class MetalRenderHost
{
    /// <summary>One image slot of a program.</summary>
    internal struct PlannedImage
    {
        public ImageResource Resource;
        public ShaderImageShape Shape;

        // NullShapeIndex of a sampled slot; -1 for a storage image, which no null binding answers for.
        public int NullIndex;

        // Half of a run-time compare pair: the T# decides which of the two is bound (BoundImageWords).
        public bool ComparePair;
    }

    internal sealed class ProgramPlan
    {
        public readonly PlannedImage[] Images;
        public readonly bool[] WrittenBuffers;
        public readonly bool WritesBuffers;
        public readonly int ShaderDwords;
        public readonly ArgumentPlan Arguments;

        // The program's step-report word in the buffer of the host that is named (StepReportAddress); none while null.
        public MetalRenderHost? StepReportHost;
        public int StepReportSlot;

        public ProgramPlan(MetalRenderHost host, ShaderProgramInfo program)
        {
            var info = program.Resources!.Info;
            Images = new PlannedImage[info.Images.Count];
            for (var index = 0; index < Images.Length; index++)
            {
                var image = info.Images[index];
                Images[index] = new PlannedImage
                {
                    Resource = image,
                    Shape = ShapeOf(image),
                    NullIndex = image.ResourceClass == MslImageResourceClass.Storage ? -1 : NullShapeIndex(image),
                    ComparePair = image.ColorCompareView >= 0 || image.NativeCompareView >= 0,
                };
            }

            WrittenBuffers = new bool[info.Buffers.Count];
            for (var index = 0; index < WrittenBuffers.Length; index++)
            {
                WrittenBuffers[index] = info.Buffers[index].Written;
                WritesBuffers |= WrittenBuffers[index];
            }

            ShaderDwords = checked((int)program.Bindings!.ShaderDataDwordCount);
            Arguments = host.ArgumentPlanOf(program.Bindings);
        }
    }

    internal ProgramPlan PlanOf(ShaderProgramInfo program)
    {
        if (program.GetHostPlan() is ProgramPlan plan)
        {
            return plan;
        }

        // Two hosts, or a host's two threads, may both make one: they are the same but for the step-report word, which names
        // its host.
        plan = new ProgramPlan(this, program);
        program.KeepHostPlan(plan);
        return plan;
    }
}
