// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

/// <summary>
/// A queued draw is left behind a called command buffer's read only when both its programs are known to store in no guest
/// memory (AgcExports.StorelessPrograms, ShaderProgramCache.StoresNoGuestMemory): what is not known may store.
/// </summary>
[Collection(SchedulingStateCollection.Name)]
public sealed class StorelessProgramsTests
{
    private const ulong Vertex = 0x9_0000_1000;
    private const ulong Geometry = 0x9_0000_2000;
    private const ulong Pixel = 0x9_0000_3000;

    private static RegisterBanks Banks(ulong vertex, ulong geometry, ulong pixel)
    {
        var banks = new RegisterBanks(static message => new InvalidOperationException(message));
        banks.Shader.Vertex.ExportAddress = vertex;
        banks.Shader.Vertex.GeometryAddress = geometry;
        banks.Shader.Pixel.Address = pixel;
        return banks;
    }

    [Fact]
    public void ADrawIsKnownOnceBothItsProgramsAre()
    {
        var known = new AgcExports.StorelessPrograms();
        Assert.False(known.Knows(Banks(Vertex, Geometry, Pixel)));
        known.Learn(Vertex, Geometry, storeless: true);
        Assert.False(known.Knows(Banks(Vertex, Geometry, Pixel)));
        Assert.True(known.Knows(Banks(Vertex, Geometry, 0)));
        known.Learn(Pixel, 0, storeless: true);
        Assert.True(known.Knows(Banks(Vertex, Geometry, Pixel)));
        // The same first half with another second half is another program; no vertex program at all is none that is known.
        Assert.False(known.Knows(Banks(Vertex, Geometry + 0x100, Pixel)));
        Assert.False(known.Knows(Banks(0, 0, Pixel)));
    }

    [Fact]
    public void AProgramThatStoresIsNotKnown()
    {
        var known = new AgcExports.StorelessPrograms();
        known.Learn(Vertex, Geometry, storeless: true);
        known.Learn(Pixel, 0, storeless: false);
        Assert.False(known.Knows(Banks(Vertex, Geometry, Pixel)));
        known.Learn(Pixel, 0, storeless: true);
        Assert.True(known.Knows(Banks(Vertex, Geometry, Pixel)));
        known.Learn(Vertex, Geometry, storeless: false);
        Assert.False(known.Knows(Banks(Vertex, Geometry, Pixel)));
    }

    // Other code may be at the address once a shader is registered; and a tessellated draw runs a hull program nothing tells of.
    [Fact]
    public void ARegistrationForgetsAndATessellatedDrawIsNeverKnown()
    {
        var known = new AgcExports.StorelessPrograms();
        known.Learn(Vertex, Geometry, storeless: true);
        var banks = Banks(Vertex, Geometry, 0);
        Assert.True(known.Knows(banks));
        banks.Context.ShaderStages = 1u | (1u << 2) | (1u << 3) | (1u << 8) | (1u << 13) | (1u << 25);
        Assert.False(known.Knows(banks));
        banks.Context.ShaderStages = 0;
        Assert.True(known.Knows(banks));
        ShaderHeaderRegistry.NoteRegistration();
        Assert.False(known.Knows(banks));
        known.Learn(Vertex, Geometry, storeless: true);
        Assert.True(known.Knows(banks));
    }

    // Every program is answered for its own address or not at all, however many share the entries.
    [Fact]
    public void ACollisionForgetsAndNeverAnswersForAnotherProgram()
    {
        var known = new AgcExports.StorelessPrograms();
        for (var index = 0u; index < 20000; index++) known.Learn(Vertex + (index * 0x100), 0, storeless: (index & 1) == 0);
        var remembered = 0;
        for (var index = 0u; index < 20000; index++)
        {
            if (!known.Knows(Banks(Vertex + (index * 0x100), 0, 0))) continue;
            Assert.Equal(0u, index & 1);
            remembered++;
        }

        Assert.InRange(remembered, 100, 4096);
    }

    [Fact]
    public void OnlyCodeWithoutAStoreIsStoreless()
    {
        static bool Storeless(params Gen5ShaderInstruction[] code) =>
            ShaderProgramCache.StoresNoGuestMemory(Extract(Program(code), userDataCount: 8));
        Assert.True(Storeless(BufferLoad(0, 0), EndProgram(8)));
        Assert.True(Storeless(BufferLoad(0, 0), DataShareWrite(8, gds: false), EndProgram(16)));
        Assert.False(Storeless(BufferLoad(0, 0), BufferStore(8, 4), EndProgram(16)));
        Assert.False(Storeless(BufferLoad(0, 0), BufferAtomicAdd(8, 4), EndProgram(16)));
        Assert.False(Storeless(ScalarLoad(0, 0, 10, 2), GlobalAccess(8, "GlobalStoreDword", 10), EndProgram(16)));
        Assert.False(Storeless(Image(0, "ImageStore", 0), EndProgram(8)));
        Assert.True(Storeless(Image(0, "ImageLoad", 0), EndProgram(8)));
    }
}
