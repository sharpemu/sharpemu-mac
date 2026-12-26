// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        // Values computed on both sides and selected instead of branched over (Gen5MslCodegenOptions.BranchlessValues).
        // Only for operands without a side effect and without a load: both are always evaluated.

        /// <summary>The value of <c>condition ? yes : no</c>; both sides must have the same MSL type.</summary>
        private string Pick(string condition, string yes, string no) =>
            _options.BranchlessValues ? $"sharpemu_pick({condition}, {yes}, {no})" : $"({condition} ? {yes} : {no})";

        /// <summary>Zero for a NaN, for a conversion that would be undefined for one.</summary>
        private string Number(string x) =>
            _options.BranchlessValues ? $"sharpemu_pick(isnan({x}), 0.0f, {x})" : $"isnan({x}) ? 0.0f : {x}";

        /// <summary>The lowest set bit of a lane mask, 0 for an empty one.</summary>
        private string FirstSetLane(string mask) =>
            _options.BranchlessValues ? $"sharpemu_pick({mask} == 0u, 0u, (uint)ctz({mask}))" : $"{mask} == 0u ? 0u : (uint)ctz({mask})";

        // Between comparisons, or operands in parentheses: & and | bind tighter than && and ||, looser than a comparison.
        private string BothOf => _options.BranchlessValues ? "&" : "&&";

        private string EitherOf => _options.BranchlessValues ? "|" : "||";
    }
}
