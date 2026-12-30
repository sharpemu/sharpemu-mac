// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

// The test in front of an image store: its texel's address.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        // A signed texel coordinate or layer inside its extent. No extent reaches 2^31, so a negative one read as unsigned
        // is past every extent and one comparison answers both questions.
        private void AddTexelGuard(List<string> guards, string coordinate, string extent)
        {
            if (_options.UnsignedTexelGuards)
            {
                guards.Add($"(uint){coordinate} < {extent}");
                return;
            }

            guards.Add($"{coordinate} >= 0");
            guards.Add($"{coordinate} < (int){extent}");
        }
    }
}
