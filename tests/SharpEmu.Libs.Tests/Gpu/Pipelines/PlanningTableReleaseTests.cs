// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// A plan kept for a whole session holds no table that only its planner needs (ScalarValueGraph.ReleasePlanningTables).
public sealed class PlanningTableReleaseTests
{
    [Fact]
    public void AProgramKeptByThePrewarmHoldsNoPlanningTables()
    {
        var program = Program(ScalarLoad(0, 0, 4, 4), BufferLoad(8, 4), EndProgram(16));
        var plan = ShaderResourcePlan.Extract(program, ShaderStage.Compute, Hash, 0, 2);
        var specialization = ResourceSpecialization.Default(plan.Info);
        var prepared = new PreparedComputePrograms(retainedByteLimit: 1L << 30);
        var key = new ProgramKey(ShaderStage.Compute, Hash, 2, 20, 0, []);

        prepared.Add(key, 0, false, program, plan, specialization, 0, null, "translation");
        var taken = prepared.Take(key, 0, false);

        Assert.Same(plan, taken?.Plan);
        Assert.Throws<InvalidOperationException>(() => plan.Graph.Values);
        Assert.Equal(0, prepared.RetainedBytes);
    }
}
