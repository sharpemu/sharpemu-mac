// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// A dispatch whose linked program still links or translates on a worker (DeferLinking) waits for it in the pipeline cache
// (HoldPendingPreparation, bounded by SHARPEMU_LINKED_COMPILE_WAIT_MS). It waits as the program cache's operation lookups do
// (upstream TryGetProgramForOperation): with the guest clock held and the wait counted in the unavailable-program report.
[Collection(SchedulingStateCollection.Name)]
public sealed class Cache2LinkedDispatchWaitTests
{
    private const ulong Caller = PipelineTestGuest.MemoryBase + 0x1000;
    private const ulong Header = PipelineTestGuest.MemoryBase + 0x8000;
    private const ulong Table = PipelineTestGuest.MemoryBase + 0x10000;
    private const ulong Callee = PipelineTestGuest.MemoryBase + 0x20000;
    private static readonly uint[] CallerCode =
        [0xF4280400, 125u << 25, 0xBF8C0000, 0xBE8E0310, 0xBE8F0311, 0xBE900312, 0xBE910313, 0xBE8E210E, 0xBF810000];

    [Fact]
    public void ADispatchWaitsForItsLinkedProgramWithTheGuestClockHeld()
    {
        using var fatal = new FatalScope();
        _ = UnavailableProgramTally.TakeReport();
        const int translationMilliseconds = 300;
        var guest = new PipelineTestGuest(_ =>
        {
            Thread.Sleep(translationMilliseconds);
            return [];
        });
        guest.RegisterProgram(Caller, Header, CallerCode);
        guest.WriteWords(Callee, 0xBF800000, 0xBE80200E);
        guest.WriteWords(Table, unchecked((uint)Callee), (uint)(Callee >> 32), 0x3000, 0);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var registers = new ComputeStageRegisters { Address = Caller, ThreadsX = 32, ThreadsY = 1, ThreadsZ = 1, UserScalarCount = 4 };
        var descriptor = PipelineTestGuest.BufferDescriptor(Table, 16, 1, 0);
        for (var index = 0; index < descriptor.Length; index++)
            registers.UserScalars.Set((uint)index, descriptor[index], UserScalarKind.Unknown);

        var realStart = System.Diagnostics.Stopwatch.GetTimestamp();
        var guestStart = GuestClockHold.GuestStopwatchTicks();
        var program = cache.GetComputeProgram(registers, new ShaderInterfaceRegisters(), 0x8001, 1, 1, 1);
        var real = System.Diagnostics.Stopwatch.GetTimestamp() - realStart;
        var guestElapsed = GuestClockHold.GuestStopwatchTicks() - guestStart;

        // The dispatch was not skipped: it waited for the link and the translation it resolved into.
        Assert.True(program.Available);
        Assert.Equal(0, cache.LinkedPreparationSkips);
        var translationTicks = System.Diagnostics.Stopwatch.Frequency * translationMilliseconds / 1000;
        Assert.True(real >= translationTicks * 9 / 10, $"real={real} translation={translationTicks}");
        // The guest clock stood still while the dispatch waited for the translation.
        if (GuestClockHold.CompileHolds)
            Assert.True(guestElapsed < real - translationTicks * 2 / 3, $"guest={guestElapsed} real={real}");
        var report = UnavailableProgramTally.TakeReport();
        Assert.NotNull(report);
        Assert.Contains(" waits=", report);
    }
}
