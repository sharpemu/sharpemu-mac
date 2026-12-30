// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.Libs.Gpu.Rendering;

public sealed partial class RenderExecutor
{
    private const uint AttributeWriteShadingRateHintToCmask = 1u << 31;
    private const uint UseVertexViewportIndex = 1u << 19;
    private const uint UseVertexKillFlag = 1u << 20;
    private const uint DccControlKeyClearEnable = 1u << 1;

    private static int _wideLineWarningShown;
    // One line per process for each polygon-mode case, so a log shows which one a title uses.
    private static int _polygonModeLogged;
    private static int _ignoredPolygonTypesLogged;

    // The register state a draw cannot run with; the target builders check the rest when they resolve.
    private void ValidateDrawRegisters(RegisterBanks banks)
    {
        var userVectors = banks.UserConfig.GeometryEngineUserVectorEnable;
        if (userVectors.VectorRegister1 || userVectors.VectorRegister2 || userVectors.VectorRegister3)
        {
            throw _host.Fatal($"Geometry engine user vector registers are not supported: v1={userVectors.VectorRegister1} v2={userVectors.VectorRegister2} v3={userVectors.VectorRegister3}.");
        }

        var context = banks.Context;
        var slot = ColorTargetResolver.FirstBound(context);
        ValidateColorTarget(in context.ColorTargets[slot], slot);
        if (context.ScanMode.LineStippleEnable)
        {
            throw _host.Fatal("Line stipple is not supported.");
        }

        // Metal rasterises lines one pixel wide, the nearest it has to a wider guest line; the
        // first such draw says so. (A polygon mode drawing lines is validated below and carried by the pipeline.)
        if ((GuestPrimitiveType)banks.UserConfig.PrimitiveType is GuestPrimitiveType.LineList or GuestPrimitiveType.LineStrip &&
            context.LineWidth != 1f && Interlocked.Exchange(ref _wideLineWarningShown, 1) == 0)
        {
            Console.Error.WriteLine(
                $"[GPU][WARN] Wide lines are drawn one pixel wide: PA_SU_LINE_CNTL width={context.LineWidth:R} pixels " +
                "(Metal has no wide lines; reported once).");
        }

        var clip = context.Clip;
        // The kill rule and the viewport's provoking vertex matter only for the vertex exports they combine
        // (PA_CL_VS_OUT_CNTL). Clip error detection culls primitives with NaN positions, which Metal leaves undefined.
        var vertexOutputs = context.ShaderInterface.VertexOutputControl;
        if ((clip.VertexKillAny && (vertexOutputs & UseVertexKillFlag) != 0) ||
            (clip.ForceViewportIndexFromVertexShader && (vertexOutputs & UseVertexViewportIndex) != 0))
        {
            throw _host.Fatal(
                $"The clip control state is not supported: killAny={clip.VertexKillAny} " +
                $"viewportIndex={clip.ForceViewportIndexFromVertexShader} vsOutCntl=0x{vertexOutputs:X8}.");
        }

        // User clip planes are clip distances, which cull a point by its vertex: PS_UCP_MODE
        // 0. The other modes clip or cull the expanded sprite (PS_UCP_Y_SCALE_NEG orients it).
        if (!clip.ClipDisable && clip.UserClipPlanes != 0 &&
            (GuestPrimitiveType)banks.UserConfig.PrimitiveType == GuestPrimitiveType.PointList &&
            (clip.UserClipPlaneMode != 0 || clip.UserClipPlaneNegateY))
        {
            throw _host.Fatal(
                $"User clip planes on point sprites are not supported: planes=0x{clip.UserClipPlanes:X2} mode={clip.UserClipPlaneMode} " +
                $"negateY={clip.UserClipPlaneNegateY}.");
        }

        var depth = context.DepthTarget;
        if (depth.CopyCentroid)
        {
            throw _host.Fatal($"Depth copy centroid is not supported: renderControl=0x{depth.RenderControl:X8}.");
        }

        if (depth.CopySample != 0)
        {
            throw _host.Fatal($"Depth copy sample is not supported: copySample={depth.CopySample} renderControl=0x{depth.RenderControl:X8}.");
        }

        var mode = context.RasterMode;
        // The polygon types only apply with the dual mode on; the pipeline carries the one mode Vulkan can express.
        // Zero is the reset value, so only other leftovers are logged.
        if (mode.PolygonMode == 0 && (mode.FrontPolygonType is not (0 or 2) || mode.BackPolygonType is not (0 or 2)) &&
            Interlocked.Exchange(ref _ignoredPolygonTypesLogged, 1) == 0)
        {
            Console.Error.WriteLine($"[GPU][INFO] Polygon types set with the dual mode off, ignored: front={mode.FrontPolygonType} back={mode.BackPolygonType}.");
        }

        if (mode.PolygonMode != 0)
        {
            if (Interlocked.Exchange(ref _polygonModeLogged, 1) == 0)
            {
                Console.Error.WriteLine($"[GPU][INFO] Polygon dual mode in use: polyMode={mode.PolygonMode} front={mode.FrontPolygonType} back={mode.BackPolygonType} cullFront={mode.CullFront} cullBack={mode.CullBack}.");
            }

            if (mode.FrontPolygonType > 2 || mode.BackPolygonType > 2)
            {
                throw _host.Fatal($"The polygon type is not supported: polyMode={mode.PolygonMode} front={mode.FrontPolygonType} back={mode.BackPolygonType}.");
            }

            if (mode.FrontPolygonType != mode.BackPolygonType && !mode.CullFront && !mode.CullBack)
            {
                throw _host.Fatal($"Different front and back polygon types are not supported: polyMode={mode.PolygonMode} front={mode.FrontPolygonType} back={mode.BackPolygonType}.");
            }
        }

        if (mode.ProvokingVertexLast && !_host.SupportsLastProvokingVertex)
        {
            throw _host.Fatal("The last provoking vertex requires VK_EXT_provoking_vertex with provokingVertexLast and provokingVertexModePerPipeline.");
        }

        // Metal has no conservative rasterization: a triangle covers the pixels whose sample points are inside it.
        if (OverRasterizesTriangles(in mode, (GuestPrimitiveType)banks.UserConfig.PrimitiveType) &&
            !ShaderCompilerWarnings.WasReported(OverRasterizationWarning))
        {
            ShaderCompilerWarnings.WarnOnce(OverRasterizationWarning,
                $"A draw asks for conservative rasterization (PA_SC_CONSERVATIVE_RASTERIZATION_CNTL), which Metal does not have: its " +
                $"triangles leave out the pixels they touch without covering a sample. primitive={banks.UserConfig.PrimitiveType} (reported once).");
        }

        if (mode.PerspectiveCorrectionDisable)
        {
            throw _host.Fatal("Disabled perspective correction is not supported.");
        }
    }

    internal const string OverRasterizationWarning = "over-rasterization";
    internal const string QuadMaskLateDepthWarning = "quad-mask-late-depth";
    internal const string QuadMaskClearWarning = "quad-mask-clear";

    // What a draw with a quad mask (PA_SC_AA_MASK) still does to the pixels the mask leaves out, or to hidden ones.
    private void ReportQuadMask(ContextRegisters context, in DrawState state)
    {
        var pixel = state.Programs.PixelInput;
        if (pixel.QuadDrop == QuadDrop.None)
        {
            return;
        }

        if (!pixel.EarlyDepth && !ShaderCompilerWarnings.WasReported(QuadMaskLateDepthWarning) && DrawWritesMemory(pixel.StageRef) &&
            Pipelines.PixelStageInputResolver.TestsDepthBeforeShader(context.ShaderInterface.DepthShaderControl,
                context.ShaderInterface.AlphaToMask, pixel.StencilRefExportEnable))
        {
            ShaderCompilerWarnings.WarnOnce(QuadMaskLateDepthWarning,
                "A draw with a quad mask (PA_SC_AA_MASK) that stores to memory is tested behind its shader, as it writes depth or " +
                $"leaves out single samples: pixels the depth test hides store too. shader=0x{pixel.StageRef.Program?.Hash ?? 0:X16} (reported once).");
        }

        if ((context.DepthTarget.DepthClearEnabled || context.DepthTarget.StencilClearEnabled) && state.Depth.HasTarget &&
            !ShaderCompilerWarnings.WasReported(QuadMaskClearWarning))
        {
            ShaderCompilerWarnings.WarnOnce(QuadMaskClearWarning,
                "A draw with a quad mask (PA_SC_AA_MASK) clears its depth or stencil target, which clears the pixels the mask " +
                "leaves out too (reported once).");
        }
    }

    // The request changes filled triangles only: points, lines and the outlines of a polygon mode are drawn as they are.
    internal static bool OverRasterizesTriangles(in RasterModeRegisters mode, GuestPrimitiveType primitive) =>
        mode.OverRasterize &&
        primitive is not (GuestPrimitiveType.None or GuestPrimitiveType.PointList or GuestPrimitiveType.LineList or GuestPrimitiveType.LineStrip) &&
        Pipelines.ShaderPipelineCache.ResolvePolygonMode(in mode, GpuPrimitiveTopology.TriangleList, rectangleList: false) == GpuPolygonMode.Fill;

    private void ValidateColorTarget(in ColorTargetWords target, uint slot)
    {
        if (target.BaseAddress == 0)
        {
            return;
        }

        if (target.SliceStart > target.SliceMax)
        {
            throw _host.Fatal($"The color target slice range is inverted: slot={slot} start={target.SliceStart} last={target.SliceMax}.");
        }

        if (target.FmaskCompression && target.SamplesLog2 == 0 && target.FragmentsLog2 == 0)
        {
            throw _host.Fatal($"FMASK compression on a single-sample color target is not supported: slot={slot} info=0x{target.Info:X8}.");
        }

        if (target.FmaskCompressionDisabled)
        {
            throw _host.Fatal($"FMASK data compression disable is not supported: slot={slot} info=0x{target.Info:X8}.");
        }

        if ((target.Attrib3 & AttributeWriteShadingRateHintToCmask) != 0)
        {
            throw _host.Fatal($"Writing the shading rate hint to CMASK is not supported: slot={slot} attrib3=0x{target.Attrib3:X8}.");
        }

        if ((target.DccControl & DccControlKeyClearEnable) != 0)
        {
            throw _host.Fatal($"DCC key clear is not supported: slot={slot} dccControl=0x{target.DccControl:X8}.");
        }
    }
}
