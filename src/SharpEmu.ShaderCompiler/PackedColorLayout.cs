// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler;

// Channel widths in increasing guest bit order. The shared-exponent encoding has three mantissas.
// Backend-neutral: the shared engine's PackedColorTarget carries it, and the Vulkan backend's packed-colour
// conversion shaders (SharpEmu.ShaderCompiler.Vulkan.PackedColorShaders) are built from it.
public readonly record struct PackedColorLayout(uint Red, uint Green, uint Blue, uint Alpha, bool SharedExponent = false)
{
    public uint Bits => SharedExponent ? 32 : Red + Green + Blue + Alpha;
}
