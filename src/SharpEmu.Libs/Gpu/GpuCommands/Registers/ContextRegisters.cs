// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Libs.Gpu.GpuCommands.Registers;

public struct BlendRegisters
{
    public byte ColorSourceFactor = 1;
    public byte ColorFunction;
    public byte ColorDestinationFactor;
    public byte AlphaSourceFactor = 1;
    public byte AlphaFunction;
    public byte AlphaDestinationFactor;
    public bool SeparateAlpha = true;
    public bool Enable;

    public readonly bool UsesSecondarySource => Enable &&
        (IsSecondaryFactor(ColorSourceFactor) || IsSecondaryFactor(ColorDestinationFactor) ||
         (SeparateAlpha && (IsSecondaryFactor(AlphaSourceFactor) || IsSecondaryFactor(AlphaDestinationFactor))));

    private static bool IsSecondaryFactor(byte factor) => factor is >= 15 and <= 18;

    public BlendRegisters()
    {
    }

    public static BlendRegisters Decode(uint value) => new()
    {
        ColorSourceFactor = (byte)RegisterField.Get(value, 0, 0x1F),
        ColorFunction = (byte)RegisterField.Get(value, 5, 0x7),
        ColorDestinationFactor = (byte)RegisterField.Get(value, 8, 0x1F),
        AlphaSourceFactor = (byte)RegisterField.Get(value, 16, 0x1F),
        AlphaFunction = (byte)RegisterField.Get(value, 21, 0x7),
        AlphaDestinationFactor = (byte)RegisterField.Get(value, 24, 0x1F),
        SeparateAlpha = RegisterField.Bit(value, 29),
        Enable = RegisterField.Bit(value, 30),
    };
}

public struct BlendColorRegisters
{
    public float Red;
    public float Green;
    public float Blue;
    public float Alpha;
}

public struct ClipControlRegisters
{
    public byte UserClipPlanes;
    public byte UserClipPlaneMode;
    public bool DirectXClipSpace;
    public bool VertexKillAny;
    /// <summary>DX_RASTERIZATION_KILL: every primitive is dropped before the rasterizer.</summary>
    public bool RasterizationKill;
    public bool NearZClipDisable;
    public bool FarZClipDisable;
    public bool UserClipPlaneNegateY;
    public bool ClipDisable;
    public bool UserClipPlaneCullOnly;
    public bool CullOnClippingErrorDisable;
    public bool LinearAttributeClipEnable;
    public bool ForceViewportIndexFromVertexShader;

    public readonly bool IsZClipEnabled => !NearZClipDisable && !FarZClipDisable;

    public static ClipControlRegisters Decode(uint value) => new()
    {
        UserClipPlanes = (byte)RegisterField.Get(value, 0, 0x3F),
        UserClipPlaneMode = (byte)RegisterField.Get(value, 14, 0x3),
        DirectXClipSpace = RegisterField.Bit(value, 19),
        VertexKillAny = RegisterField.Bit(value, 21),
        RasterizationKill = RegisterField.Bit(value, 22),
        NearZClipDisable = RegisterField.Bit(value, 26),
        FarZClipDisable = RegisterField.Bit(value, 27),
        UserClipPlaneNegateY = RegisterField.Bit(value, 13),
        ClipDisable = RegisterField.Bit(value, 16),
        UserClipPlaneCullOnly = RegisterField.Bit(value, 17),
        CullOnClippingErrorDisable = RegisterField.Bit(value, 20),
        LinearAttributeClipEnable = RegisterField.Bit(value, 24),
        ForceViewportIndexFromVertexShader = RegisterField.Bit(value, 25),
    };
}

public struct StencilControlRegisters
{
    public byte Fail;
    public byte Pass;
    public byte DepthFail;
    public byte FailBack;
    public byte PassBack;
    public byte DepthFailBack;

    public static StencilControlRegisters Decode(uint value) => new()
    {
        Fail = (byte)RegisterField.Get(value, 0, 0xF),
        Pass = (byte)RegisterField.Get(value, 4, 0xF),
        DepthFail = (byte)RegisterField.Get(value, 8, 0xF),
        FailBack = (byte)RegisterField.Get(value, 12, 0xF),
        PassBack = (byte)RegisterField.Get(value, 16, 0xF),
        DepthFailBack = (byte)RegisterField.Get(value, 20, 0xF),
    };
}

public struct StencilMaskRegisters
{
    public byte TestValue;
    public byte Mask;
    public byte WriteMask;
    public byte OperationValue;
    public byte TestValueBack;
    public byte MaskBack;
    public byte WriteMaskBack;
    public byte OperationValueBack;
}

public struct RasterModeRegisters
{
    public bool CullFront;
    public bool CullBack;
    public bool FrontFaceClockwise;
    public byte PolygonMode;
    public byte FrontPolygonType;
    public byte BackPolygonType;
    public bool PolygonOffsetFrontEnable;
    public bool PolygonOffsetBackEnable;
    public bool PolygonOffsetParaEnable;
    public bool VertexWindowOffsetEnable;
    public bool ProvokingVertexLast;
    public bool PerspectiveCorrectionDisable;
    // PA_SC_CONSERVATIVE_RASTERIZATION_CNTL: a triangle covers every pixel it touches (upstream 71626a72d).
    public bool OverRasterize;

    public static RasterModeRegisters Decode(uint value) => new()
    {
        CullFront = RegisterField.Bit(value, 0),
        CullBack = RegisterField.Bit(value, 1),
        FrontFaceClockwise = RegisterField.Bit(value, 2),
        PolygonMode = (byte)RegisterField.Get(value, 3, 0x3),
        FrontPolygonType = (byte)RegisterField.Get(value, 5, 0x7),
        BackPolygonType = (byte)RegisterField.Get(value, 8, 0x7),
        PolygonOffsetFrontEnable = RegisterField.Bit(value, 11),
        PolygonOffsetBackEnable = RegisterField.Bit(value, 12),
        PolygonOffsetParaEnable = RegisterField.Bit(value, 13),
        VertexWindowOffsetEnable = RegisterField.Bit(value, 16),
        ProvokingVertexLast = RegisterField.Bit(value, 19),
        PerspectiveCorrectionDisable = RegisterField.Bit(value, 20),
    };
}

public struct PolygonOffsetRegisters
{
    public sbyte NegativeDepthBits = -23;
    public bool DepthIsFloat = true;
    public float Clamp;
    public float FrontScale;
    public float FrontOffset;
    public float BackScale;
    public float BackOffset;

    public PolygonOffsetRegisters()
    {
    }
}

public struct EnhancedQualityAntialiasingRegisters
{
    public byte MaxAnchorSamples;
    public byte PixelShaderIterationSamples;
    public byte MaskExportSamples;
    public byte AlphaToMaskSamples;
    public bool HighQualityIntersections;
    public bool IncoherentReads;
    public bool InterpolateComponentZ;
    public bool StaticAnchorAssociations;

    // OVERRASTERIZATION_AMOUNT: a color sample is written when any of this many (log2) samples of its group is covered. At zero
    // color sample i takes the coverage of sample i alone.
    public byte OverRasterizationSamples;

    public static EnhancedQualityAntialiasingRegisters Decode(uint value) => new()
    {
        MaxAnchorSamples = (byte)RegisterField.Get(value, 0, 0x7),
        PixelShaderIterationSamples = (byte)RegisterField.Get(value, 4, 0x7),
        MaskExportSamples = (byte)RegisterField.Get(value, 8, 0x7),
        AlphaToMaskSamples = (byte)RegisterField.Get(value, 12, 0x7),
        HighQualityIntersections = RegisterField.Bit(value, 16),
        IncoherentReads = RegisterField.Bit(value, 17),
        InterpolateComponentZ = RegisterField.Bit(value, 18),
        StaticAnchorAssociations = RegisterField.Bit(value, 20),
        OverRasterizationSamples = (byte)RegisterField.Get(value, 24, 0x7),
    };
}

public struct ColorControlRegisters
{
    public byte Mode = 1;
    public byte LogicOperation = 0xCC;

    public ColorControlRegisters()
    {
    }

    public static ColorControlRegisters Decode(uint value) => new()
    {
        Mode = (byte)RegisterField.Get(value, 4, 0x7),
        LogicOperation = (byte)RegisterField.Get(value, 16, 0xFF),
    };
}

public struct DepthRenderOverrideRegisters
{
    public bool ForceZValid;
    public bool ForceZDirty;
    public bool ForceStencilValid;
    public bool ForceStencilDirty;
    public bool DisableViewportClamp;

    public static DepthRenderOverrideRegisters Decode(uint value) => new()
    {
        DisableViewportClamp = (value & 0x0001_0000u) != 0,
        ForceZValid = (value & 0x2000_0000u) != 0,
        ForceZDirty = (value & 0x0800_0000u) != 0,
        ForceStencilValid = (value & 0x4000_0000u) != 0,
        ForceStencilDirty = (value & 0x1000_0000u) != 0,
    };
}

public struct ScanModeRegisters
{
    public bool MultisampleEnable;
    public bool ViewportScissorEnable = true;
    public bool LineStippleEnable;

    public ScanModeRegisters()
    {
    }

    public static ScanModeRegisters Decode(uint value) => new()
    {
        MultisampleEnable = RegisterField.Bit(value, 0),
        ViewportScissorEnable = RegisterField.Bit(value, 1),
        LineStippleEnable = RegisterField.Bit(value, 2),
    };
}

public struct AntialiasingConfigRegisters
{
    public byte SampleCountLog2;
    public bool MaskCentroidDetermination;
    public byte MaxSampleDistance;
    public byte ExposedSamplesLog2;

    public static AntialiasingConfigRegisters Decode(uint value) => new()
    {
        SampleCountLog2 = (byte)RegisterField.Get(value, 0, 0x7),
        MaskCentroidDetermination = RegisterField.Bit(value, 4),
        MaxSampleDistance = (byte)RegisterField.Get(value, 13, 0xF),
        ExposedSamplesLog2 = (byte)RegisterField.Get(value, 20, 0x7),
    };
}

public struct DepthShaderControlRegisters
{
    public uint RemainingBits;
    public byte ConservativeDepthExport;
    public byte DepthExportOrder;
    public bool KillEnable;
    public bool DepthExportEnable;
    public bool StencilRefExportEnable;
    // STENCIL_TEST_VAL_EXPORT_ENABLE (bit 1) under the name the fork's pipeline keys and run checks used.
    public readonly bool StencilExportEnable => StencilRefExportEnable;
    public bool MaskExportEnable;
    // EXEC_ON_HIER_FAIL (bit 9) and EXEC_ON_NOOP (bit 10): the shader still runs for a fragment the
    // early depth test or HiZ rejects, so its memory writes happen.
    public bool ExecuteOnHierFail;
    public bool ExecuteOnNoop;
    public bool AlphaToMaskDisable;
    // DEPTH_BEFORE_SHADER: the depth and stencil tests, writes included, run before the pixel shader even when it
    // can kill, so a fragment that fails them never runs the shader or its memory writes.
    public bool DepthBeforeShader;

    public static DepthShaderControlRegisters Decode(uint value) => new()
    {
        RemainingBits = value & 0xFFFF_808Cu,
        ConservativeDepthExport = (byte)RegisterField.Get(value, 13, 0x3),
        DepthExportOrder = (byte)RegisterField.Get(value, 4, 0x3),
        KillEnable = RegisterField.Bit(value, 6),
        DepthExportEnable = RegisterField.Bit(value, 0),
        StencilRefExportEnable = RegisterField.Bit(value, 1),
        MaskExportEnable = RegisterField.Bit(value, 8),
        ExecuteOnHierFail = RegisterField.Bit(value, 9),
        ExecuteOnNoop = RegisterField.Bit(value, 10),
        AlphaToMaskDisable = RegisterField.Bit(value, 11),
        DepthBeforeShader = RegisterField.Bit(value, 12),
    };
}

public struct ViewportRegisters
{
    public float MinDepth;
    public float MaxDepth;
    public float XScale;
    public float XOffset;
    public float YScale;
    public float YOffset;
    public float ZScale;
    public float ZOffset;
    public int ScissorLeft;
    public int ScissorTop;
    public int ScissorRight;
    public int ScissorBottom;
    public bool ScissorWindowOffsetEnable;
}

public sealed class SampleLocationRegisters
{
    public const int LocationCount = 16;

    public ulong CentroidPriority;
    public uint[] Locations = new uint[LocationCount];

    public SampleLocationRegisters Copy()
    {
        var copy = (SampleLocationRegisters)MemberwiseClone();
        copy.Locations = (uint[])Locations.Clone();
        return copy;
    }
}

public sealed class ScreenViewportRegisters
{
    public const int ViewportCount = 16;
    public const int ClipRectangleCount = 4;

    // The depth bounds of a cleared context are 0 and 1.
    public ViewportRegisters Primary = new() { MaxDepth = 1f };
    public ViewportRegisters[] Secondary = new ViewportRegisters[ViewportCount - 1];
    public uint TransformControl = 1087;
    public int ScreenScissorLeft;
    public int ScreenScissorTop;
    public int ScreenScissorRight;
    public int ScreenScissorBottom;
    public int WindowScissorLeft;
    public int WindowScissorTop;
    public int WindowScissorRight;
    public int WindowScissorBottom;
    public bool WindowScissorWindowOffsetEnable;
    public int GenericScissorLeft;
    public int GenericScissorTop;
    public int GenericScissorRight;
    public int GenericScissorBottom;
    public bool GenericScissorWindowOffsetEnable;
    public int WindowOffsetX;
    public int WindowOffsetY;
    public uint HardwareOffsetX;
    public uint HardwareOffsetY;
    public float GuardBandHorizontalClip;
    public float GuardBandVerticalClip;
    public float GuardBandHorizontalDiscard;
    public float GuardBandVerticalDiscard;
    public ushort ClipRectangleRule = 0xFFFF;
    public ClipRectangleValues<int> ClipRectangleLeft;
    public ClipRectangleValues<int> ClipRectangleTop;
    public ClipRectangleValues<int> ClipRectangleRight;
    public ClipRectangleValues<int> ClipRectangleBottom;
    public ClipRectangleValues<bool> ClipRectangleWindowOffsetEnable;

    public ref ViewportRegisters Viewport(int slot) => ref slot == 0 ? ref Primary : ref Secondary[slot - 1];

    public ScreenViewportRegisters Copy()
    {
        var copy = CopySharingSecondary();
        copy.Secondary = (ViewportRegisters[])Secondary.Clone();
        return copy;
    }

    public ScreenViewportRegisters CopySharingSecondary() => (ScreenViewportRegisters)MemberwiseClone();
}

[InlineArray(ScreenViewportRegisters.ClipRectangleCount)]
public struct ClipRectangleValues<T>
{
    private T _first;
}

// What a pixel program drops for the draw's quad mask (ContextRegisters.QuadMask): nothing, whole pixels, or single samples of
// them too.
[Flags]
public enum QuadDrop : byte
{
    None = 0,
    Pixels = 1,
    Samples = 2,
    // The draw's depth and stencil tests write nothing, so they may stay ahead of the program and see the dropped pixels.
    OnlyTests = 4,
}

// The context bank as the register writers decode it; the draw path reads it without lookups.
public sealed class ContextRegisters
{
    public const int ColorTargetCount = 8;
    public const int UserClipPlaneCount = 6;

    public float LineWidth = 1f;
    // PA_SU_POINT_SIZE (HEIGHT 15:0, WIDTH 31:16) and PA_SU_POINT_MINMAX (MIN_SIZE 15:0, MAX_SIZE 31:16), raw: half sizes
    // in 12.4 fixed point, so a field of 8 is a 1-pixel point. The defaults are AGC's (AgcPrimaryRegisterDefaults).
    public uint PointSize = 0x0008_0008u;
    public uint PointMinMax = 0xFFFF_0000u;
    public uint PrimitiveResetIndex = 0xFFFF_FFFFu;
    // AGC's initial/clear context enables Z-pass counter zero on both slices.
    public uint DepthCountControl = 0x1100_0100u;
    public BlendRegisters[] BlendControls = NewBlendControls();
    public BlendColorRegisters BlendColor;
    public ColorTargetWords[] ColorTargets = new ColorTargetWords[ColorTargetCount];
    // PA_CL_UCP_n_{X,Y,Z,W}, four floats per plane.
    public float[] UserClipPlanes = new float[UserClipPlaneCount * 4];
    public uint RenderTargetMask;

    // DB_ALPHA_TO_MASK: bit 0 enables alpha to coverage, the offsets and OFFSET_ROUND set its dither.
    public uint AlphaToMask;
    // PA_SC_MODE_CNTL_1, raw (diagnostic: PS_ITER_SAMPLE, bit 16, turns on per-sample shading for DB_EQAA.PS_ITER_SAMPLES).
    public uint ScanModeControl1;
    // PA_SC_AA_MASK_X0Y0_X1Y0 and _X0Y1_X1Y1: sixteen sample bits for each pixel of a 2x2 quad, the pixels of the even row first.
    public ulong QuadMask = ulong.MaxValue;
    public ScreenViewportRegisters ScreenViewport = new();
    public ClipControlRegisters Clip;
    public ColorControlRegisters ColorControl = new();
    public DepthRenderOverrideRegisters DepthRenderOverride;
    public ScanModeRegisters ScanMode = new();
    public SampleLocationRegisters SampleLocations = new();
    public AntialiasingConfigRegisters AntialiasingConfig;
    public uint ShaderStages;
    public DepthTargetWords DepthTarget;
    // The reserved depth register is stored because the composite depth binding writes it.
    public uint ReservedDepthRegister;
    // The two reserved registers behind the depth block, written by the composite depth binding.
    public uint ReservedDepthRegister1;
    public uint ReservedDepthRegister3;
    // Preserve context-table values for in-bank registers without a decoded renderer field.
    public Dictionary<uint, uint> UnmodeledTableRegisters = new();
    public float DepthClearValue;
    public float DepthBoundsMin;
    public float DepthBoundsMax = 1f;
    public byte StencilClearValue;
    public StencilControlRegisters StencilControl;
    public StencilMaskRegisters StencilMask;
    public RasterModeRegisters RasterMode;
    public PolygonOffsetRegisters PolygonOffset = new();
    public EnhancedQualityAntialiasingRegisters EnhancedQualityAntialiasing;
    public ShaderInterfaceRegisters ShaderInterface = new();

    // A copy that shares every nested part; RegisterBanks copies a part before writing it.
    public ContextRegisters ShallowCopy() => (ContextRegisters)MemberwiseClone();

    public uint RenderTargetMaskForSlot(uint slot) => (RenderTargetMask >> (int)(slot * 4)) & 0xFu;

    // The channels the CB writes to the slot: CB_TARGET_MASK and CB_SHADER_MASK nibbles combined.
    public uint ColorWriteMaskForSlot(uint slot) =>
        RenderTargetMaskForSlot(slot) & (ShaderInterface.ColorShaderMask >> (int)(slot * 4)) & 0xFu;

    // The samples QuadMask leaves each pixel of a quad, a byte per pixel: 0xFF for all of the rasterizer's samples.
    // hostSamples is the count the host rasterizes, that of the draw's attachments. PA_SC_AA_CONFIG may declare more (EQAA); a
    // declared sample beyond the host's then counts for the host sample it shares, so a pixel is left out only without any.
    public uint QuadCoverageOf(uint hostSamples)
    {
        if (QuadMask == ulong.MaxValue) return uint.MaxValue;
        var declared = 1 << Math.Min((int)AntialiasingConfig.SampleCountLog2, 3);
        var count = Math.Min(declared, (int)hostSamples);
        var samples = (1u << count) - 1;
        var coverage = 0u;
        for (var pixel = 0; pixel < 4; pixel++)
        {
            var kept = (uint)(QuadMask >> (pixel * 16)) & ((1u << declared) - 1);
            for (var width = declared; width > count; width >>= 1) kept = (kept | (kept >> (width >> 1))) & ((1u << (width >> 1)) - 1);
            coverage |= (kept == samples ? 0xFFu : kept) << (pixel * 8);
        }

        return coverage;
    }

    public QuadDrop QuadDropOf(uint hostSamples) => QuadCoverageOf(hostSamples) switch
    {
        uint.MaxValue => QuadDrop.None,
        var coverage => ((coverage & 0x0101_0101) * 0xFF == coverage ? QuadDrop.Pixels : QuadDrop.Samples) |
            (DepthTarget.OnlyTests ? QuadDrop.OnlyTests : QuadDrop.None),
    };

    public ContextRegisters Copy()
    {
        var copy = (ContextRegisters)MemberwiseClone();
        copy.BlendControls = (BlendRegisters[])BlendControls.Clone();
        copy.ColorTargets = (ColorTargetWords[])ColorTargets.Clone();
        copy.UserClipPlanes = (float[])UserClipPlanes.Clone();
        copy.ScreenViewport = ScreenViewport.Copy();
        copy.SampleLocations = SampleLocations.Copy();
        copy.ShaderInterface = ShaderInterface.Copy();
        copy.UnmodeledTableRegisters = new Dictionary<uint, uint>(UnmodeledTableRegisters);
        return copy;
    }

    private static BlendRegisters[] NewBlendControls()
    {
        var controls = new BlendRegisters[ColorTargetCount];
        Array.Fill(controls, new BlendRegisters());
        return controls;
    }
}
