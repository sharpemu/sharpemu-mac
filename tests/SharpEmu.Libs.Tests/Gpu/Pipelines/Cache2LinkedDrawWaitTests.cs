// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// A program with shader calls links on a worker (DeferLinking) in any stage, not only compute. Upstream resolves every draw
// stage as an operation (TryGetProgramForOperation), which waits for that link; the fork's draw stages skipped the draw
// while the pixel program linked.
[Collection(SchedulingStateCollection.Name)]
public sealed class Cache2LinkedDrawWaitTests
{
    private const ulong Vertex = PipelineTestGuest.MemoryBase + 0x1000;
    private const ulong Pixel = PipelineTestGuest.MemoryBase + 0x2000;
    private const ulong Table = PipelineTestGuest.MemoryBase + 0x10000;
    private const ulong Callee = PipelineTestGuest.MemoryBase + 0x20000;
    private static readonly uint[] CallerCode =
        [0xF4280400, 125u << 25, 0xBF8C0000, 0xBE8E0310, 0xBE8F0311, 0xBE900312, 0xBE910313, 0xBE8E210E, 0xBF810000];

    [Fact]
    public void ADrawWaitsForItsPixelProgramsLinkInsteadOfSkipping()
    {
        using var fatal = new FatalScope();
        var guest = new PipelineTestGuest();
        guest.RegisterProgram(Vertex, PipelineTestGuest.MemoryBase + 0x8000, PipelineTestGuest.EndProgram,
            userDataAddress: PipelineTestGuest.MemoryBase + 0x9000);
        guest.RegisterProgram(Pixel, PipelineTestGuest.MemoryBase + 0x8100, CallerCode);
        guest.WriteWords(Callee, 0xBF800000, 0xBE80200E);
        guest.WriteWords(Table, unchecked((uint)Callee), (uint)(Callee >> 32), 0x3000, 0);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = new RegisterBanks(static message => new InvalidOperationException(message));
        banks.Shader.Vertex.ExportAddress = Vertex;
        banks.Shader.Pixel.Address = Pixel;
        banks.Shader.Pixel.Resource2.UserScalarCount = 4;
        var descriptor = PipelineTestGuest.BufferDescriptor(Table, 16, 1, 0);
        for (var index = 0; index < descriptor.Length; index++)
            banks.Shader.Pixel.UserScalars.Set((uint)index, descriptor[index], UserScalarKind.Unknown);
        var mappings = Enumerable.Repeat(ColorComponentMap.Identity, 8).ToArray();

        var programs = cache.GetGraphicsPrograms(banks, mappings, pixelActive: true, depthBound: false);

        Assert.True(programs.Available);
        Assert.Equal(0, cache.LinkedPreparationSkips);
    }
}
