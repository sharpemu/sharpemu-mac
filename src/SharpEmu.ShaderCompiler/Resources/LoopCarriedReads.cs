// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

// Whether a value depends on a loop that recomputes it from memory it read on an earlier iteration (a pointer walk):
// such a value differs per iteration even when its phis look structurally invariant. A phi is one when it is reached
// again below a memory read reached from its own operands, so when the values that depend on each other with it
// include a read. The graph does not change while one instance answers, so every value is visited once (ReachableFlags).
internal sealed class LoopCarriedReads(Func<ScalarValue, ScalarValue[]> dependencies)
{
    private const uint Phi = 1;
    private const uint Read = 2;

    private readonly ReachableFlags _reached = new(
        dependencies,
        static value => value.Kind switch
        {
            ScalarValueKind.Phi => Phi,
            ScalarValueKind.ScalarAddressWord or ScalarValueKind.ScalarBufferWord or ScalarValueKind.ResourceTableWord => Read,
            _ => 0,
        },
        static component => component == (Phi | Read) ? 1u : 0u);

    public bool DependsOn(ScalarValue value) => _reached.Of(value) != 0;
}
