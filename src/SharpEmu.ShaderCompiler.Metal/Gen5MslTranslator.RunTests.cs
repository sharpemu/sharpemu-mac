// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

// One comparison for "aligned and inside the binding".
//
// A run of dwords at a byte address is read as it is when the address is a multiple of four and the last byte is inside the
// binding. Rotated right by two, an address keeps its dword number in the low 30 bits and its misalignment in the top two: an
// address that is not a multiple of four becomes at least 2^30, more than any dword number a binding has. The rotated address
// is below the number of places a run fits exactly when both hold, and it is the index to read. The number of places comes from
// the binding's size alone, which is the same for every thread.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        private const string RotatedLoadWordsRun =
            "    uint index = rotate(addr, 30u);\n" +
            "    if (index < (bytes >= (uint)(4 * N) ? ((bytes - (uint)(4 * N)) >> 2) + 1u : 0u))\n" +
            "    {";
    }
}
