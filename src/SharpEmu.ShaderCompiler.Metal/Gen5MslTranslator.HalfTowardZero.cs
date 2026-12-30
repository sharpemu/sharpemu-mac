// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        // V_CVT_PKRTZ_F16_F32 of one value: half() rounds to the nearest, and where that lies further from zero than the
        // value, the half before it is the one toward zero. A finite value beyond the range is rounded to infinity, whose
        // predecessor is 65504; infinity and NaN are not greater than themselves and stay. The guest's bits for all 2^32
        // values, subnormal halves with them (MslPackHalfTests).
        private string HalfTowardZero(string source)
        {
            var value = Temp("float", source);
            var nearest = Temp("half", $"half({value})");
            return $"ushort(as_type<ushort>({nearest}) - ushort(abs(float({nearest})) > abs({value})))";
        }
    }
}
