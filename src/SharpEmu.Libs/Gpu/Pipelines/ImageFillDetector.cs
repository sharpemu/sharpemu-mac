// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;

namespace SharpEmu.Libs.Gpu.Pipelines;

/// <summary>
/// One coordinate of the texel an image fill stores: <c>(group &lt;&lt; GroupShift) + thread id</c>, or the group id alone
/// where <see cref="ThreadIdRegister"/> is null.
/// </summary>
public readonly record struct ImageFillAxis(uint GroupScalarRegister, uint GroupShift, uint? ThreadIdRegister);

/// <summary>One component every texel gets: a word the program loads, or a constant of its own.</summary>
public readonly record struct ImageFillComponent(uint Constant, FillWord? Word);

/// <summary>
/// A dispatch that stores the same four components at the texel of its global thread index, whatever the thread: a
/// clear of the texels its groups cover, written as a shader (Unreal clears a shadow depth map so, through the map's
/// single-channel colour format).
/// </summary>
public sealed record ImageFill(ImageFillAxis[] Axes, ImageFillComponent[] Components);

/// <summary>
/// Recognizes an image fill: a straight line of loads and moves that ends in one whole-texel image store. Every opcode
/// that is not one of those makes the program something else, so nothing it does can go unseen: no branch, no EXEC
/// write, no other store.
/// </summary>
public static class ImageFillDetector
{
    private const uint ThreadIdRegisters = 3;
    private const uint FirstShiftConstant = 128;
    private const uint LastShiftConstant = FirstShiftConstant + 31;
    private const uint Dimension2D = 1;
    private const uint Dimension2DArray = 5;
    private const uint WholeTexel = 0xF;

    private readonly record struct Value(ImageFillAxis? Axis, ImageFillComponent? Component);

    public static ImageFill? Detect(Gen5ShaderProgram program)
    {
        var instructions = program.Instructions;
        if (instructions.Count == 0 || instructions[^1].Opcode != "SEndpgm")
        {
            return null;
        }

        var scalars = new Dictionary<uint, FillWord?>();
        var vectors = new Dictionary<uint, Value>();
        ImageFill? fill = null;
        for (var index = 0; index < instructions.Count - 1; index++)
        {
            var instruction = instructions[index];
            switch (instruction.Opcode)
            {
                case "SWaitcnt" or "STtraceData" or "SInstPrefetch":
                    break;
                case "SMovB32" when instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: BoundedFillDetector.MarkerRegister }]:
                    break;
                case "SLoadDword" or "SLoadDwordx2" or "SLoadDwordx4" or "SLoadDwordx8" or "SLoadDwordx16" or
                    "SBufferLoadDword" or "SBufferLoadDwordx2" or "SBufferLoadDwordx4" or "SBufferLoadDwordx8" or "SBufferLoadDwordx16":
                    if (!BoundedFillDetector.TryLoad(instruction, scalars))
                    {
                        return null;
                    }

                    break;
                case "VLshlAddU32":
                    if (instruction.Control is not Gen5Vop3Control { AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false, OperandSelect: 0 } ||
                        instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } sum] ||
                        instruction.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } group,
                            { Kind: Gen5OperandKind.EncodedConstant, Value: >= FirstShiftConstant and <= LastShiftConstant } shift,
                            { Kind: Gen5OperandKind.VectorRegister, Value: < ThreadIdRegisters } thread] ||
                        scalars.ContainsKey(group.Value) || vectors.ContainsKey(thread.Value))
                    {
                        return null;
                    }

                    vectors[sum.Value] = new Value(new ImageFillAxis(group.Value, shift.Value - FirstShiftConstant, thread.Value), null);
                    break;
                case "VMovB32":
                    if (instruction.Control is not null || instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } moved] ||
                        instruction.Sources is not [var source] || MovedValue(source, scalars) is not { } value)
                    {
                        return null;
                    }

                    vectors[moved.Value] = value;
                    break;
                case "ImageStore":
                    if (fill is not null || StoredFill(instruction, vectors) is not { } stored)
                    {
                        return null;
                    }

                    fill = stored;
                    break;
                default:
                    return null;
            }
        }

        return fill;
    }

    // A register no load has written is either user data or a group id; which one is known where the dispatch's register
    // layout is, so it stands for both here.
    private static Value? MovedValue(Gen5Operand source, Dictionary<uint, FillWord?> scalars) => source.Kind switch
    {
        Gen5OperandKind.LiteralConstant => new Value(null, new ImageFillComponent(source.Value, null)),
        Gen5OperandKind.EncodedConstant when Gen5InlineConstants.TryDecode(source.Value, out var constant) =>
            new Value(null, new ImageFillComponent(constant, null)),
        Gen5OperandKind.ScalarRegister when source.Value < BoundedFillDetector.FirstNamedScalar &&
                BoundedFillDetector.ReadScalar(scalars, source.Value) is { } word =>
            new Value(word.Source == FillWordSource.UserData ? new ImageFillAxis(source.Value, 0, null) : null, new ImageFillComponent(0, word)),
        _ => null,
    };

    private static ImageFill? StoredFill(Gen5ShaderInstruction instruction, Dictionary<uint, Value> vectors)
    {
        if (instruction.Control is not Gen5ImageControl
            {
                Dmask: WholeTexel, Dimension: Dimension2D or Dimension2DArray, A16: false, D16: false, Tfe: false, Lwe: false,
            } store)
        {
            return null;
        }

        var axes = new ImageFillAxis[store.Dimension == Dimension2DArray ? 3 : 2];
        for (var axis = 0; axis < axes.Length; axis++)
        {
            var register = store.GetAddressRegister(axis);
            if (!vectors.TryGetValue(register, out var address) || address.Axis is not { } value)
            {
                return null;
            }

            axes[axis] = value;
        }

        var components = new ImageFillComponent[4];
        for (var component = 0u; component < components.Length; component++)
        {
            if (!vectors.TryGetValue(store.VectorData + component, out var data) || data.Component is not { } value)
            {
                return null;
            }

            components[component] = value;
        }

        return new ImageFill(axes, components);
    }
}
