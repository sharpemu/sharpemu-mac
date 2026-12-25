// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

// Capabilities the shared engine asks every host since upstream ae261989d, answered for Metal.
internal sealed partial class MetalRenderHost
{
    /// <summary>
    /// Metal's threadgroup memory (32 KB on Apple GPUs), not the shared 48 KB offline default: the compile request carries
    /// the real limit, and the MSL translator reports a workgroup that allocates more (Gen5MslTranslator.NoteOversizeLds).
    /// </summary>
    uint SharpEmu.Libs.Gpu.Pipelines.IShaderPipelineHost.MaxComputeSharedMemoryBytes => Gen5MslTranslator.MaxComputeSharedMemoryBytes;

    /// <summary>
    /// The pixel function writes the exported stencil reference (MRTZ, DB_SHADER_CONTROL.STENCIL_TEST_VAL_EXPORT_ENABLE) as
    /// its <c>[[stencil]]</c> output (Gen5MslTranslator.Pixel.cs), which Metal's stencil test and REPLACE take in place
    /// of the encoder's reference, as VK_EXT_shader_stencil_export does: the shared executor then keeps a stencil-only
    /// pixel shader active and converts the reference-taking operations for it (upstream 3b5896ee4, ad3cecef7).
    /// </summary>
    bool SharpEmu.Libs.Gpu.Rendering.IRenderHost.SupportsShaderStencilExport => true;

    /// <inheritdoc cref="SharpEmu.Libs.Gpu.Rendering.IRenderHost.SupportsShaderStencilExport"/>
    bool SharpEmu.Libs.Gpu.Pipelines.IShaderPipelineHost.ShaderStencilExportSupported => true;

    // Every GPU this backend runs on has the Source1 blend factors, in passes of one color attachment.
    bool SharpEmu.Libs.Gpu.Pipelines.IShaderPipelineHost.SupportsDualSourceBlend => true;
}
