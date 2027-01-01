// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Libs.Gpu.Rendering;

public readonly record struct StencilOperations(GpuStencilOp FailOperation, GpuStencilOp PassOperation, GpuStencilOp DepthFailOperation, GpuCompareOp Compare)
{
    public static StencilOperations Default { get; } = new(GpuStencilOp.Keep, GpuStencilOp.Keep, GpuStencilOp.Keep, GpuCompareOp.Never);
}

public readonly record struct StencilMasks(uint CompareMask, uint WriteMask, uint Reference);

/// <summary>
/// What a draw's depth and stencil state asks of the acquisition of its depth attachment, besides the clears: an attachment
/// acquired for some of these uses serves a draw with no others (RenderRecorder.TargetReuse.cs). The host decides its
/// acquisition by these same bits, so nothing it reads of the state can be missing here.
/// </summary>
[Flags]
public enum DepthAttachmentUse : byte
{
    None = 0,
    // The attachment's texture can change under the draw.
    Writes = 1,
    // It can change in its depth plane, not only in its stencil.
    WritesDepthPlane = 2,
    // The stencil plane is tested, written or cleared.
    UsesStencil = 4,
    // The registers name an aspect the draw writes: the HTILE of the surface falls behind it.
    WritesAspects = 8,
    // The depth plane is tested, written or cleared.
    UsesDepth = 16,
}

// The depth and stencil pipeline state of a draw, resolved from the context bank.
public readonly record struct DepthStencilState(
    bool DepthClearEnabled,
    float DepthClearValue,
    bool DepthTestEnabled,
    bool DepthWriteEnabled,
    GpuCompareOp DepthCompare,
    bool DepthBoundsTestEnabled,
    float DepthMinBounds,
    float DepthMaxBounds,
    bool StencilClearEnabled,
    byte StencilClearValue,
    bool StencilTestEnabled,
    StencilOperations FrontOperations,
    StencilMasks FrontMasks,
    StencilOperations BackOperations,
    StencilMasks BackMasks)
{
    // The aspects the draw can write; a clear counts, a test without a possible write does not.
    public GpuImageAspect AttachmentWriteAspects(GpuFormat format)
    {
        if (format == GpuFormat.Undefined)
        {
            return GpuImageAspect.None;
        }

        var available = ViewFormatRules.DepthAspects(format);
        var writes = GpuImageAspect.None;
        if ((available & GpuImageAspect.DepthBit) != 0 && (DepthClearEnabled || (DepthTestEnabled && DepthWriteEnabled)))
        {
            writes |= GpuImageAspect.DepthBit;
        }

        if ((available & GpuImageAspect.StencilBit) == 0)
        {
            return writes;
        }

        if (StencilClearEnabled || (StencilTestEnabled && (FaceWrites(FrontOperations, FrontMasks) || FaceWrites(BackOperations, BackMasks))))
        {
            writes |= GpuImageAspect.StencilBit;
        }

        return writes;
    }

    public DepthAttachmentUse Uses(GpuFormat format)
    {
        var aspects = AttachmentWriteAspects(format);
        var hasDepth = (ViewFormatRules.DepthAspects(format) & GpuImageAspect.DepthBit) != 0;
        var uses = aspects != GpuImageAspect.None ? DepthAttachmentUse.WritesAspects : DepthAttachmentUse.None;
        // The guest state calls a draw with depth writes on and the depth test off read-only, but the host's writes depth
        // whenever writes are on (the test becomes Always).
        if (aspects != GpuImageAspect.None || (DepthWriteEnabled && hasDepth))
        {
            uses |= DepthAttachmentUse.Writes;
        }

        // A format without a depth aspect keeps everything in what it calls its data.
        if (!hasDepth || (aspects & GpuImageAspect.DepthBit) != 0 || DepthWriteEnabled)
        {
            uses |= DepthAttachmentUse.WritesDepthPlane;
        }

        if (StencilTestEnabled || StencilClearEnabled || (aspects & GpuImageAspect.StencilBit) != 0)
        {
            uses |= DepthAttachmentUse.UsesStencil;
        }

        if (DepthTestEnabled || DepthBoundsTestEnabled || DepthClearEnabled || (uses & DepthAttachmentUse.WritesDepthPlane) != 0)
        {
            uses |= DepthAttachmentUse.UsesDepth;
        }

        return uses;
    }

    public bool IsReadOnly(GpuFormat format) => AttachmentWriteAspects(format) == GpuImageAspect.None;

    private bool FaceWrites(in StencilOperations operations, in StencilMasks masks)
    {
        if (masks.WriteMask == 0)
        {
            return false;
        }

        var canPass = operations.Compare != GpuCompareOp.Never;
        var canFail = operations.Compare != GpuCompareOp.Always;
        if (masks.CompareMask == 0)
        {
            switch (operations.Compare)
            {
                case GpuCompareOp.Equal:
                case GpuCompareOp.LessOrEqual:
                case GpuCompareOp.GreaterOrEqual:
                case GpuCompareOp.Always:
                    canPass = true;
                    canFail = false;
                    break;
                case GpuCompareOp.Never:
                case GpuCompareOp.Less:
                case GpuCompareOp.Greater:
                case GpuCompareOp.NotEqual:
                    canPass = false;
                    canFail = true;
                    break;
            }
        }

        var depthPass = !DepthTestEnabled || DepthCompare != GpuCompareOp.Never;
        var depthFail = DepthTestEnabled && DepthCompare != GpuCompareOp.Always;
        return (canFail && operations.FailOperation != GpuStencilOp.Keep) ||
               (canPass && depthPass && operations.PassOperation != GpuStencilOp.Keep) ||
               (canPass && depthFail && operations.DepthFailOperation != GpuStencilOp.Keep);
    }
}

public readonly record struct DepthTargetState(DepthTargetResolution Target, DepthStencilState State);

// Resolves the depth target of a draw: the image request through the request builder, then the pipeline state.
public static class DepthTargetResolver
{
    private const byte ReplaceWithOperationValue = 0x04;
    private const byte ExclusiveOr = 0x0C;

    // Without shader stencil export (VK_EXT_shader_stencil_export) the pixel program exports no reference, and the draw's
    // fixed reference applies.
    // A pixel shader exports the stencil reference the draw's stencil state uses, on a host without
    // IRenderHost.SupportsShaderStencilExport (Metal): the state uses the register's reference instead, so the draw is
    // counted and reported once rather than silently drawn with another reference (the host's port implements the export).
    private static long _unhonouredStencilExports;
    private static int _unhonouredStencilExportReported;

    public static long UnhonouredStencilExports => Interlocked.Read(ref _unhonouredStencilExports);

    private static void NoteUnhonouredStencilExport(ContextRegisters context)
    {
        Interlocked.Increment(ref _unhonouredStencilExports);
        if (Interlocked.Exchange(ref _unhonouredStencilExportReported, 1) == 0)
        {
            Console.Error.WriteLine(
                "[GPU][WARN] A pixel shader exports the stencil reference its draw tests or writes with, and this host cannot " +
                $"take it: the register reference 0x{context.StencilMask.TestValue:X2} is used instead (counted in " +
                "DepthTargetResolver.UnhonouredStencilExports).");
        }
    }

    internal static bool UsesPixelStencilReference(ContextRegisters context, bool shaderStencilExport)
    {
        var depth = context.DepthTarget;
        if (!shaderStencilExport || !context.ShaderInterface.DepthShaderControl.StencilRefExportEnable || !depth.StencilTestEnabled ||
            depth.StencilFormat == GuestStencilFormat.Invalid) return false;

        bool UsesReference(uint compare, uint mask, uint writeMask, byte fail, byte pass, byte depthFail) =>
            (compare != (uint)GpuCompareOp.Always && compare != (uint)GpuCompareOp.Never && mask != 0) ||
            (!depth.StencilClearEnabled && !depth.StencilWriteDisabled && writeMask != 0 &&
                (fail == 3 || pass == 3 || depthFail == 3));

        var masks = context.StencilMask;
        var ops = context.StencilControl;
        return UsesReference(depth.StencilCompare, masks.Mask, masks.WriteMask, ops.Fail, ops.Pass, ops.DepthFail) ||
            depth.BackFaceEnabled && UsesReference(depth.StencilCompareBack, masks.MaskBack, masks.WriteMaskBack,
                ops.FailBack, ops.PassBack, ops.DepthFailBack);
    }

    // Null means no depth or stencil state is active for the draw.
    public static DepthTargetState? Resolve(ContextRegisters context, IImageFormatSupport device, Func<string, Exception> fatal,
        bool shaderStencilExport = false)
    {
        if (ImageRequestBuilders.DepthTarget(in context.DepthTarget, device) is not { } target)
        {
            return null;
        }

        return new DepthTargetState(target, ResolveState(context, target.HasStencil, fatal, shaderStencilExport));
    }

    // SHARPEMU_TRACE_DEPTH_CONTROL=1: each distinct DB_DEPTH_CONTROL that tests with ZFUNC NEVER or sets the colour-write
    // bits 30/31 (ENABLE_COLOR_WRITES_ON_DEPTH_FAIL, DISABLE_COLOR_WRITES_ON_DEPTH_PASS), raw, once.
    private static readonly bool TraceDepthControl = Environment.GetEnvironmentVariable("SHARPEMU_TRACE_DEPTH_CONTROL") == "1";
    private static readonly HashSet<uint> TracedDepthControls = [];

    public static DepthStencilState ResolveState(ContextRegisters context, bool hasStencil, Func<string, Exception> fatal,
        bool shaderStencilExport = false)
    {
        var depth = context.DepthTarget;
        if (TraceDepthControl && ((depth.DepthTestEnabled && depth.DepthCompare == 0) || (depth.DepthControl & 0xC000_0000u) != 0))
        {
            lock (TracedDepthControls)
            {
                if (TracedDepthControls.Add(depth.DepthControl))
                    Console.Error.WriteLine($"[GPU][DEPTH-CONTROL] raw=0x{depth.DepthControl:X8} test={depth.DepthTestEnabled} " +
                        $"write={depth.DepthWriteEnabled} zfunc={depth.DepthCompare} stencil={depth.StencilTestEnabled}");
            }
        }
        var control = context.StencilControl;
        var masks = context.StencilMask;
        var stencilTest = hasStencil && depth.StencilTestEnabled;
        var front = StencilOperations.Default;
        var frontMasks = default(StencilMasks);
        var back = front;
        var backMasks = frontMasks;
        if (stencilTest)
        {
            // A stencil clear or a write-disabled view leaves the operations without effect.
            var operationsDisabled = depth.StencilClearEnabled || depth.StencilWriteDisabled;
            var frontWriteMask = operationsDisabled ? (byte)0 : masks.WriteMask;
            var backWriteMask = operationsDisabled ? (byte)0 : masks.WriteMaskBack;
            if (depth.StencilCompare > (uint)GpuCompareOp.Always ||
                (depth.BackFaceEnabled && depth.StencilCompareBack > (uint)GpuCompareOp.Always))
            {
                throw fatal(
                    $"The stencil compare or replacement state is not supported: depthControl=0x{depth.DepthControl:X8} " +
                    $"front=(fail={control.Fail} pass={control.Pass} depthFail={control.DepthFail} test=0x{masks.TestValue:X2} operation=0x{masks.OperationValue:X2} write=0x{frontWriteMask:X2}) " +
                    $"back=(fail={control.FailBack} pass={control.PassBack} depthFail={control.DepthFailBack} test=0x{masks.TestValueBack:X2} operation=0x{masks.OperationValueBack:X2} write=0x{backWriteMask:X2}).");
            }

            frontMasks = new StencilMasks(masks.Mask, frontWriteMask, masks.TestValue);
            var exportedReference = UsesPixelStencilReference(context, shaderStencilExport);
            if (!shaderStencilExport && UsesPixelStencilReference(context, shaderStencilExport: true))
            {
                NoteUnhonouredStencilExport(context);
            }
            front = ConvertFace(control.Fail, control.Pass, control.DepthFail,
                (GpuCompareOp)depth.StencilCompare, masks.OperationValue, ref frontMasks, exportedReference, fatal);
            if (depth.BackFaceEnabled)
            {
                backMasks = new StencilMasks(masks.MaskBack, backWriteMask, masks.TestValueBack);
                back = ConvertFace(control.FailBack, control.PassBack, control.DepthFailBack,
                    (GpuCompareOp)depth.StencilCompareBack, masks.OperationValueBack, ref backMasks, exportedReference, fatal);
            }
            else
            {
                back = front;
                backMasks = frontMasks;
            }
        }

        return new DepthStencilState(
            depth.DepthClearEnabled,
            context.DepthClearValue,
            depth.DepthTestEnabled,
            depth.DepthWriteEnabled && !depth.DepthWriteDisabled,
            (GpuCompareOp)depth.DepthCompare,
            depth.DepthBoundsEnabled,
            context.DepthBoundsMin,
            context.DepthBoundsMax,
            hasStencil && depth.StencilClearEnabled && !depth.StencilWriteDisabled,
            context.StencilClearValue,
            stencilTest,
            front,
            frontMasks,
            back,
            backMasks);
    }

    private static StencilOperations ConvertFace(byte fail, byte pass, byte depthFail, GpuCompareOp compare,
        byte operationValue, ref StencilMasks masks, bool exportedReference, Func<string, Exception> fatal)
    {
        // Vulkan has one reference per face, shared by the comparison and every Replace. An equal
        // test fixes every written bit of a passing sample to the reference, so a replacement by
        // a different operation value is the same as toggling the bits that differ: Invert over
        // those bits keeps the comparison reference intact.
        if (masks.WriteMask != 0 && compare == GpuCompareOp.Equal &&
            (masks.WriteMask & ~masks.CompareMask) == 0 && fail == 0 &&
            (pass == 0 || pass == ReplaceWithOperationValue) &&
            (depthFail == 0 || depthFail == ReplaceWithOperationValue) &&
            (pass == ReplaceWithOperationValue || depthFail == ReplaceWithOperationValue) &&
            ((masks.Reference ^ operationValue) & masks.WriteMask) != 0)
        {
            var invertMask = masks.WriteMask & (masks.Reference ^ operationValue);
            masks = masks with { WriteMask = invertMask };
            return new StencilOperations(
                GpuStencilOp.Keep,
                pass == ReplaceWithOperationValue ? GpuStencilOp.Invert : GpuStencilOp.Keep,
                depthFail == ReplaceWithOperationValue ? GpuStencilOp.Invert : GpuStencilOp.Keep,
                compare);
        }

        ReadOnlySpan<byte> operations = [fail, pass, depthFail];
        Span<GpuStencilOp> converted = stackalloc GpuStencilOp[3];
        var reference = masks.Reference;
        var requiredBits = compare is GpuCompareOp.Always or GpuCompareOp.Never ? 0u : masks.CompareMask;
        for (var index = 0; index < operations.Length; index++)
        {
            converted[index] = ConvertOperation(operations[index], (byte)masks.WriteMask, operationValue, fatal);
            if (converted[index] != GpuStencilOp.Replace)
            {
                continue;
            }

            if (exportedReference && operations[index] == ReplaceWithOperationValue)
                throw fatal("The stencil operation requires a fixed replacement value and a shader-exported reference.");
            var replacement = operations[index] == ReplaceWithOperationValue ? operationValue : masks.Reference;
            // Vulkan shares one reference between comparison and all replacements on this face.
            if (((reference ^ replacement) & requiredBits & masks.WriteMask) != 0)
            {
                throw fatal($"The stencil replacement references conflict: compare={compare} compareMask=0x{masks.CompareMask:X2} " +
                    $"writeMask=0x{masks.WriteMask:X2} operation=0x{operationValue:X2} test=0x{masks.Reference:X2}.");
            }

            reference = (reference & ~masks.WriteMask) | (replacement & masks.WriteMask);
            requiredBits |= masks.WriteMask;
        }

        masks = masks with { Reference = reference };
        return new StencilOperations(converted[0], converted[1], converted[2], compare);
    }

    // The add and subtract operations move the stencil by the operation value; the host only
    // steps by one, and a zero operand leaves the stencil as it is.
    private static GpuStencilOp AddOperation(GpuStencilOp step, byte operation, byte operationValue, Func<string, Exception> fatal) =>
        operationValue switch
        {
            0 => GpuStencilOp.Keep,
            1 => step,
            _ => throw fatal($"The stencil add/subtract operand is not supported: operation=0x{operation:X2} operationValue=0x{operationValue:X2}."),
        };

    // A zero write mask makes every operation a keep; XOR maps to invert only over the written bits.
    private static GpuStencilOp ConvertOperation(byte operation, byte writeMask, byte operationValue, Func<string, Exception> fatal)
    {
        if (writeMask == 0)
        {
            return GpuStencilOp.Keep;
        }

        switch (operation)
        {
            case 0x00:
                return GpuStencilOp.Keep;
            case 0x01:
                return GpuStencilOp.Zero;
            case 0x03:
                return GpuStencilOp.Replace;
            case ReplaceWithOperationValue:
                return (operationValue & writeMask) == 0 ? GpuStencilOp.Zero : GpuStencilOp.Replace;
            case 0x05:
                return AddOperation(GpuStencilOp.IncrementAndClamp, operation, operationValue, fatal);
            case 0x06:
                return AddOperation(GpuStencilOp.DecrementAndClamp, operation, operationValue, fatal);
            case 0x07:
                return GpuStencilOp.Invert;
            case 0x08:
                return AddOperation(GpuStencilOp.IncrementAndWrap, operation, operationValue, fatal);
            case 0x09:
                return AddOperation(GpuStencilOp.DecrementAndWrap, operation, operationValue, fatal);
            case ExclusiveOr:
                if ((writeMask & operationValue) == 0)
                {
                    return GpuStencilOp.Keep;
                }

                if ((writeMask & ~operationValue) != 0)
                {
                    throw fatal($"The stencil XOR operands are not supported: writeMask=0x{writeMask:X2} operationValue=0x{operationValue:X2}.");
                }

                return GpuStencilOp.Invert;
            default:
                throw fatal($"The stencil operation is not supported: operation=0x{operation:X2}.");
        }
    }
}
