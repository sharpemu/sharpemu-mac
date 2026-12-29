// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Pipelines;

// The pixel stage's static inputs: interpolators, system inputs and the color targets it exports to.
public static class PixelStageInputResolver
{
    private const uint PointSpriteTextureBit = 1u << 17;
    private static int _pointSpriteReported;
    private const uint InputPerspectiveSample = 0x0001;
    private const uint InputPerspectiveCenter = 0x0002;
    private const uint InputPerspectiveCentroid = 0x0004;
    private const uint InputPerspectivePull = 0x0008;
    private const uint InputLinearSample = 0x0010;
    private const uint InputLinearCenter = 0x0020;
    private const uint InputLinearCentroid = 0x0040;
    private const uint InputLineStipple = 0x0080;
    private const uint InputPositionX = 0x0100;
    private const uint InputPositionY = 0x0200;
    private const uint InputPositionZ = 0x0400;
    private const uint InputPositionW = 0x0800;
    private const uint InputFrontFace = 0x1000;
    private const uint InputAncillary = 0x2000;
    private const uint InputSampleCoverage = 0x4000;
    private const uint InputPositionFixedPoint = 0x8000;
    // SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS.
    private const uint BarycentricFrontFaceAllBits = 1u << 24;
    private const uint SupportedInputBits =
        InputPerspectiveSample | InputPerspectiveCenter | InputPerspectiveCentroid | InputPerspectivePull |
        InputLinearSample | InputLinearCenter | InputLinearCentroid | InputLineStipple |
        InputPositionX | InputPositionY | InputPositionZ | InputPositionW | InputFrontFace |
        InputAncillary | InputSampleCoverage | InputPositionFixedPoint;

    // The first register after the interpolation inputs the hardware fills.
    public static uint CountSystemInputRegisters(ShaderInterfaceRegisters shaderInterface, ulong shaderAddress)
    {
        var enable = shaderInterface.PixelInputEnable;
        var address = shaderInterface.PixelInputAddress;
        // SPI_PS_INPUT_ADDR lays out the VGPRs, including slots reserved for disabled inputs.
        if ((address & ~SupportedInputBits) != 0 || (enable & ~address) != 0)
        {
            throw GpuFatal.Fatal(
                $"The pixel input registers are not supported: shader=0x{shaderAddress:X16} enable=0x{enable:X8} address=0x{address:X8}.");
        }

        var registers = 0u;
        if ((address & InputPerspectiveSample) != 0) registers += 2;
        if ((address & InputPerspectiveCenter) != 0) registers += 2;
        if ((address & InputPerspectiveCentroid) != 0) registers += 2;
        if ((address & InputPerspectivePull) != 0) registers += 3;
        if ((address & InputLinearSample) != 0) registers += 2;
        if ((address & InputLinearCenter) != 0) registers += 2;
        if ((address & InputLinearCentroid) != 0) registers += 2;
        if ((address & InputLineStipple) != 0) registers += 1;
        return registers;
    }

    // The custom-interpolation mask of the semantics a pixel program's header declares. The words were captured
    // when the shader was created (the guest may reuse the descriptor's memory afterwards), so nothing reads the
    // guest table here.
    // semantics: the words a shader frontend already read (IShaderFrontend), instead of the captured ones.
    internal static uint CustomInterpolationMask(RegisteredShader shader, uint semanticCount, uint[]? semantics = null)
    {
        var customMask = 0u;
        for (var index = 0u; index < semanticCount; index++)
        {
            uint word;
            if (semantics is not null)
            {
                word = semantics[index];
            }
            else if (index < shader.InputSemantics.Length)
            {
                word = shader.InputSemantics[index];
            }
            else
            {
                throw GpuFatal.Fatal($"The pixel input semantics are unreadable: shader=0x{shader.CodeAddress:X16} index={index}.");
            }

            var semantic = new ShaderInputSemantic(word);
            if (semantic.IsCustom && semantic.IsHalfFloat == 0)
            {
                customMask |= 1u << (int)index;
            }
        }

        return customMask;
    }

    public static PixelInputInfo Resolve(
        CpuContext context,
        RegisteredShader shader,
        ShaderInterfaceRegisters shaderInterface,
        ReadOnlySpan<byte> targetOutputModes,
        ReadOnlySpan<ColorComponentMap> targetExportMapping,
        uint inputCount,
        bool depthAspectBound = true,
        bool stencilAspectBound = false,
        PixelInputArrays? reuse = null,
        uint[]? semantics = null,
        bool stencilBound = true,
        QuadDrop quadDrop = QuadDrop.None)
        => ResolveWithPrior(context, shader, shaderInterface, targetOutputModes, targetExportMapping, inputCount, semantics, stencilBound, null,
            depthAspectBound, stencilAspectBound, reuse, quadDrop);

    // prior: an earlier result of the same program, returned as it is when these registers describe the same inputs.
    internal static PixelInputInfo ResolveWithPrior(
        CpuContext context,
        RegisteredShader shader,
        ShaderInterfaceRegisters shaderInterface,
        ReadOnlySpan<byte> targetOutputModes,
        ReadOnlySpan<ColorComponentMap> targetExportMapping,
        uint inputCount,
        uint[]? semantics,
        bool stencilBound,
        PixelInputInfo? prior,
        bool depthAspectBound = true,
        bool stencilAspectBound = false,
        PixelInputArrays? reuse = null,
        QuadDrop quadDrop = QuadDrop.None)
    {
        var activeInputs = shaderInterface.PixelInputEnable & shaderInterface.PixelInputAddress;
        var semanticCount = Math.Min(Math.Min(shader.InputSemanticsCount, inputCount), (uint)PixelInputInfo.InterpolatorCount);
        var customMask = CustomInterpolationMask(shader, semanticCount, semantics);

        Span<uint> interpolators = stackalloc uint[PixelInputInfo.InterpolatorCount];
        for (var index = 0u; index < inputCount; index++)
        {
            // An unwritten slot maps attribute n to parameter n.
            interpolators[(int)index] = (shaderInterface.PixelInterpolatorWritten & (1u << (int)index)) != 0
                ? shaderInterface.PixelInterpolatorSettings[index]
                : index;
            if ((interpolators[(int)index] & PointSpriteTextureBit) != 0 && Interlocked.Exchange(ref _pointSpriteReported, 1) == 0)
            {
                Console.Error.WriteLine(
                    $"[GPU][WARN] Point sprite texture coordinates are not emulated; point draws read the interpolated parameter: shader=0x{shader.CodeAddress:X16} input={index} setting=0x{interpolators[(int)index]:X8}.");
            }
        }

        Span<byte> outputModes = stackalloc byte[PixelInputInfo.TargetCount];
        Span<ColorComponentMap> mappings = stackalloc ColorComponentMap[PixelInputInfo.TargetCount];
        for (var index = 0; index < PixelInputInfo.TargetCount; index++)
        {
            outputModes[index] = targetOutputModes[index];
            mappings[index] = outputModes[index] != 0 ? targetExportMapping[index] : default;
        }

        reuse ??= new PixelInputArrays();
        var control = shaderInterface.DepthShaderControl;
        var stencilExport = stencilBound && control.StencilRefExportEnable;
        var systemBase = CountSystemInputRegisters(shaderInterface, shader.CodeAddress);
        var perspectiveCenter = (activeInputs & InputPerspectiveCenter) != 0
            ? ((shaderInterface.PixelInputAddress & InputPerspectiveSample) != 0 ? 2u : 0u)
            : PixelInputInfo.NoPerspectiveCenterRegister;
        var frontMask = (activeInputs & InputFrontFace) != 0 && (shaderInterface.BarycentricControl & BarycentricFrontFaceAllBits) != 0;
        // Without a depth aspect the DB drops the exported depth, and Metal rejects a
        // fragment function that writes depth into a pipeline without one.
        var depthExport = control.DepthExportEnable && depthAspectBound;
        // Likewise Metal rejects a stencil-writing fragment function without a stencil
        // attachment.
        var stencilWrite = control.StencilExportEnable && stencilAspectBound;
        SharpEmu.ShaderCompiler.Gen5ColorExportFormat? depthFormat = shaderInterface.DepthExportFormat is var zFormat and > 0 and <= 9
            ? (SharpEmu.ShaderCompiler.Gen5ColorExportFormat)zFormat
            : null;
        // A test ahead of the shader would write the depth of a pixel the program drops for its quad mask, so such a draw tests
        // early only when its tests write nothing. One that drops single samples never does: Metal takes the coverage before an
        // early test, and the program's sample mask no longer changes it (measured on an M4, macOS 27). RenderExecutor reports
        // the draw this matters to, whose program stores.
        var early = TestsDepthBeforeShader(control, shaderInterface.AlphaToMask, stencilExport) &&
            (quadDrop is QuadDrop.None or (QuadDrop.Pixels | QuadDrop.OnlyTests));
        quadDrop &= ~QuadDrop.OnlyTests;
        // The caller checks the program, output bindings, IEEE mode and PixelInputEnable; the address only widens it.
        if (prior is not null && prior.InputCount == inputCount && prior.SystemInputBase == systemBase &&
            prior.PerspectiveCenterRegister == perspectiveCenter && prior.CustomInterpolationMask == customMask &&
            prior.ScratchDwords == shader.ScratchDwords && prior.FrontFaceAllBits == frontMask &&
            prior.KillEnable == control.KillEnable && prior.DepthExportEnable == depthExport &&
            prior.StencilExportEnable == stencilWrite && prior.DepthExportFormat == depthFormat &&
            prior.StencilRefExportEnable == stencilExport && prior.SampleMaskExportEnable == control.MaskExportEnable &&
            prior.ExecuteOnNoop == control.ExecuteOnNoop && prior.EarlyDepth == early && prior.QuadDrop == quadDrop &&
            interpolators[..(int)inputCount].SequenceEqual(prior.InterpolatorSettings.AsSpan(0, (int)inputCount)) &&
            outputModes.SequenceEqual(prior.TargetOutputModes) && mappings.SequenceEqual(prior.TargetExportMappings) &&
            shaderInterface.TargetOutputModes.AsSpan().SequenceEqual(prior.TargetExportFormats))
            return prior;

        return new PixelInputInfo
        {
            InputCount = inputCount,
            SystemInputBase = systemBase,
            CustomInterpolationMask = customMask,
            PerspectiveCenterRegister = perspectiveCenter,
            InterpolatorSettings = PixelInputArrays.Share(interpolators, ref reuse.Interpolators),
            TargetOutputModes = PixelInputArrays.Share(outputModes, ref reuse.OutputModes),
            TargetExportMappings = PixelInputArrays.Share(mappings, ref reuse.ExportMappings),
            TargetExportFormats = PixelInputArrays.Share<byte>(shaderInterface.TargetOutputModes, ref reuse.ExportFormats),
            ScratchDwords = shader.ScratchDwords,
            PositionX = (activeInputs & InputPositionX) != 0,
            PositionY = (activeInputs & InputPositionY) != 0,
            PositionZ = (activeInputs & InputPositionZ) != 0,
            PositionW = (activeInputs & InputPositionW) != 0,
            FrontFace = (activeInputs & InputFrontFace) != 0,
            FrontFaceAllBits = frontMask,
            SampleShading = (activeInputs & (InputPerspectiveSample | InputLinearSample)) != 0,
            NoPerspective = (activeInputs & InputLinearCenter) != 0,
            KillEnable = control.KillEnable,
            DepthExportEnable = depthExport,
            StencilExportEnable = stencilWrite,
            StencilRefExportEnable = stencilExport,
            QuadDrop = quadDrop,
            SampleMaskExportEnable = control.MaskExportEnable,
            DepthExportFormat = depthFormat,
            EarlyDepth = early,
            ExecuteOnNoop = control.ExecuteOnNoop,
        };
    }

    // Whether the guest tests depth before the shader AND skips the shader for a fragment that test rejects, so the pixel
    // function declares [[early_fragment_tests]]. That only changes what a shader with memory writes does (Metal already
    // tests early for one without), and then it matters: the stores of a rejected fragment must happen exactly when the
    // guest's do.
    // - DEPTH_BEFORE_SHADER forces the test (and its depth and stencil writes) ahead of the shader whatever the other bits
    //   say, as upstream reads it (c55d1208f, DepthBeforeShaderTests) and as Mesa RADV sets it for [earlydepthstencil]
    //   next to EXEC_ON_* = writes_memory: a kill then only drops the fragment's colour, and an exported depth or stencil
    //   reference comes after the test it would have fed, so the DB has nothing to take it for. The MSL translator drops
    //   such an export (Metal rejects [[depth]] and [[stencil]] outputs beside [[early_fragment_tests]]; discard and
    //   [[sample_mask]] compile with it).
    // - Z_ORDER 1..3 (EARLY_Z_THEN_LATE_Z, RE_Z, EARLY_Z_THEN_RE_Z) test early too, but EXEC_ON_HIER_FAIL
    //   and EXEC_ON_NOOP make the shader run for a rejected fragment, and then its stores happen:
    //   those shaders stay on Metal's late order. A shader that kills or exports depth, stencil or
    //   coverage is decided after it ran there.
    // - Without DEPTH_BEFORE_SHADER, alpha to mask must gate the depth write, and early fragment tests
    //   write depth before the shader's coverage: such a draw stays late.
    // - The stencil reference export counts as the request carries it (stencilExport): on a device without stencil export,
    //   or without a stencil aspect, the program exports none, so it does not keep the test late (upstream ae261989d).
    internal static bool TestsDepthBeforeShader(in DepthShaderControlRegisters control, bool alphaToMask = false,
        bool? stencilExport = null) =>
        control.DepthBeforeShader ||
        (!control.KillEnable && !control.DepthExportEnable && !(stencilExport ?? control.StencilExportEnable) &&
         !control.MaskExportEnable &&
         control.DepthExportOrder != 0 && !control.ExecuteOnHierFail && !control.ExecuteOnNoop && !alphaToMask);
}

// The arrays of the last pixel input resolved. Nothing writes a resolved input's arrays, and
// consecutive draws of a pass resolve the same interpolators and targets: a draw whose arrays
// come out equal shares the last ones instead of allocating its own. Used under one lock.
public sealed class PixelInputArrays
{
    internal uint[]? Interpolators;
    internal byte[]? OutputModes;
    internal byte[]? ExportFormats;
    internal ColorComponentMap[]? ExportMappings;

    internal static T[] Share<T>(ReadOnlySpan<T> values, ref T[]? last) where T : IEquatable<T> =>
        last is not null && values.SequenceEqual(last) ? last : last = values.ToArray();
}
