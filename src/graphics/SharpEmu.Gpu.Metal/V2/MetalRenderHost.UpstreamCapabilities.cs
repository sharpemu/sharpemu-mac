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
}
