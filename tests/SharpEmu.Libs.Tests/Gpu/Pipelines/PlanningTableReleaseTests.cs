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
        Assert.Throws<InvalidOperationException>(() => plan.Accesses);
        Assert.Equal(0, prepared.RetainedBytes);
    }

    private static Gen5ShaderProgram Decode(uint[] code, out ShaderCodeCapture capture)
    {
        const ulong address = 0x1_0000;
        capture = new ShaderCodeCapture
        {
            Hash = Hash, CodeSize = (uint)code.Length * sizeof(uint), Address = address, Generation = SharpEmu.HLE.Generation.Gen5,
            Ranges = [new CodeRange(address, [.. code.SelectMany(BitConverter.GetBytes)])],
        };
        Assert.True(Gen5ShaderTranslator.TryDecodeProgram(capture.CreateContext(), address, out var program, out var error), error);
        ShaderProgramCache.ReleaseUnusedInstructions(program, capture);
        return program;
    }

    [Fact]
    public void ACapturedProgramDecodesTheSameInstructionsAgain()
    {
        // s_mov_b32 s4, 1; v_mov_b32 v0, s4; buffer_store_dword v0, ..., s[0:3]; s_endpgm
        var program = Decode([0xBE840381, 0x7E000204, 0xE0700000, 0x80000000, 0xBF810000], out var capture);
        var store = program.InstructionStore;
        var first = program.Instructions;
        var words = Describe(program);
        Assert.Equal(4, words.Length);

        Assert.True(Gen5ShaderTranslator.TryDecodeProgram(capture.CreateContext(), capture.Address, out var again, out _));
        Assert.Equal(words, Describe(again));

        store.ReleaseIfUnused();
        store.ReleaseIfUnused();
        Assert.False(store.IsHeld);
        Assert.Equal(4, program.Instructions.Count);
        Assert.True(store.IsHeld);
        GC.KeepAlive(first);
    }

    // Two code objects joined into one program: the capture names both, and the guest may have reused their memory since.
    [Fact]
    public void ACapturedFusedProgramDecodesBothHalvesAgain()
    {
        const ulong entry = PipelineTestGuest.MemoryBase + 0x1000, continuation = PipelineTestGuest.MemoryBase + 0x1100;
        const ulong entryHeader = PipelineTestGuest.MemoryBase + 0x8000, continuationHeader = PipelineTestGuest.MemoryBase + 0x8100;
        var guest = new PipelineTestGuest();
        // s_nop; s_setpc_b64 s[0:1], then s_load_dwordx4 s[8:11], s[0:1]; buffer_load_format_xyzw; s_barrier; s_endpgm
        guest.RegisterFusedProgram(entry, entryHeader, [0xBF800000, 0xBE802000], continuation, continuationHeader,
            [0xF4080200, 0xFA000000, 0xE00C2000, 0x80020401, 0xBF8A0000, 0xBF810000]);
        var recording = new RecordingCpuMemory(guest.Context.Memory);
        Assert.True(Gen5ShaderTranslator.TryDecodeProgram(new(recording, SharpEmu.HLE.Generation.Gen5), entry, out var program, out var error), error);
        Assert.True(program.IsFusedProgram);
        Assert.True(Gen5ShaderTranslator.TryGetFusedProgramDescriptor(guest.Context, entry, out var descriptor));
        var words = Describe(program);
        var capture = new ShaderCodeCapture
        {
            Hash = Hash, CodeSize = 8, Address = entry, Generation = SharpEmu.HLE.Generation.Gen5,
            Fused = new FusedCodeParts(entryHeader, continuation, continuationHeader) { Descriptor = descriptor },
            Ranges = recording.TakeRanges(),
        };
        guest.Write(entry, new byte[0x200]);
        guest.Write(entryHeader, new byte[0x200]);
        Assert.True(Gen5ShaderTranslator.TryDecodeProgram(capture.CreateContext(), entry, out var again, out error), error);
        Assert.Equal(words, Describe(again));

        ShaderProgramCache.ReleaseUnusedInstructions(program, capture);
        var store = program.InstructionStore;
        store.ReleaseIfUnused();
        store.ReleaseIfUnused();
        Assert.False(store.IsHeld);
        Assert.Equal(words, Describe(program));
        Assert.Contains("BufferLoadFormatXyzw", words.Select(static instruction => instruction.Opcode));
    }

    private static (uint Pc, string Opcode, string Words, string Sources, string Destinations, Gen5InstructionControl? Control)[] Describe(
        Gen5ShaderProgram program) =>
        [.. program.Instructions.Select(static instruction => (instruction.Pc, instruction.Opcode, string.Join(' ', instruction.Words),
            string.Join(' ', instruction.Sources), string.Join(' ', instruction.Destinations), instruction.Control))];

    // What its calls lead to is remembered by the list itself (ShaderCallLibrary, ShaderCallLibraryMemo).
    [Fact]
    public void AProgramWithShaderCallsKeepsItsInstructions()
    {
        // s_swappc_b64 s[14:15], s[14:15]; s_endpgm
        var program = Decode([0xBE8E210E, 0xBF810000], out _);
        var store = program.InstructionStore;
        Assert.False(store.CanRelease);
    }
}
