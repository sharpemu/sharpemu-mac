// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;
using Xunit;
using static SharpEmu.Libs.Gpu.GpuCommands.Registers.ContextRegisterOffset;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER (bit 12) runs the depth and stencil tests before the pixel shader even when the shader
// can kill, so a fragment behind nearer depth never runs the shader or its memory writes. The pixel program then declares early
// fragment tests. Without the bit, only an early-then-late Z order whose shader cannot kill or replace depth tests early.
[Collection(SchedulingStateCollection.Name)]
public sealed class DepthBeforeShaderTests : IDisposable
{
    private const ulong MemoryBase = 0x1_0000_0000;
    private readonly FatalScope _fatal = new();
    private readonly CpuContext _context = new(new FakeCpuMemory(MemoryBase, 0x1000), Generation.Gen5);

    public void Dispose() => _fatal.Dispose();

    private static PacketContext Packet() =>
        new(PacketHeader.Make(3, PacketOpcode.SetContextRegister), 0x1_0000_1000, 0, 100, 100);

    private static void WriteShaderControl(RegisterBanks banks, uint value) =>
        RegisterWriteTable.WriteContextPacket(banks, Packet(), DbShaderControl, [value]);

    [Fact]
    public void ShaderControlDecodesDepthBeforeShader()
    {
        var banks = new RegisterBanks(static message => new InvalidOperationException(message));
        WriteShaderControl(banks, 0x1C50);
        var control = banks.Context.ShaderInterface.DepthShaderControl;

        Assert.True(control.DepthBeforeShader);
        Assert.True(control.KillEnable);
        Assert.True(control.ExecuteOnNoop);
        Assert.True(control.AlphaToMaskDisable);
        Assert.Equal(1, control.DepthExportOrder);
        Assert.Equal(0u, control.RemainingBits);
        WriteShaderControl(banks, 0x0C50);
        Assert.False(banks.Context.ShaderInterface.DepthShaderControl.DepthBeforeShader);
    }

    [Theory]
    [InlineData(0x0010u, true)]
    [InlineData(0x0050u, false)]
    [InlineData(0x1050u, true)]
    [InlineData(0x1850u, true)]
    [InlineData(0x1C50u, true)]
    [InlineData(0x0041u, false)]
    [InlineData(0x1041u, true)]
    [InlineData(0x0110u, false)]
    [InlineData(0x1110u, true)]
    public void DepthBeforeShaderTestsDepthEarlyWhateverTheShaderKillsOrExports(uint shaderControl, bool earlyDepth)
    {
        var banks = Banks();
        banks.ShaderInterfaceForWrite.DepthShaderControl = DepthShaderControlRegisters.Decode(shaderControl);
        var mappings = new ColorComponentMap[PixelInputInfo.TargetCount];
        Array.Fill(mappings, ColorComponentMap.Identity);
        var info = PixelStageInputResolver.Resolve(_context, new RegisteredShader(MemoryBase + 0x100, MemoryBase, 16, 0, 0, 0, 0),
            banks.Context.ShaderInterface, new byte[PixelInputInfo.TargetCount], mappings, 1);

        Assert.Equal(earlyDepth, info.EarlyDepth);
    }

    // An early test would write the depth of a pixel the program drops, so it stays early only while it writes nothing, and
    // never for a program that drops single samples.
    [Theory]
    [InlineData(0x1050u, QuadDrop.None, true)]
    [InlineData(0x1050u, QuadDrop.Pixels, false)]
    [InlineData(0x1050u, QuadDrop.Pixels | QuadDrop.OnlyTests, true)]
    [InlineData(0x0010u, QuadDrop.Samples, false)]
    [InlineData(0x0010u, QuadDrop.Pixels | QuadDrop.OnlyTests, true)]
    [InlineData(0x1010u, QuadDrop.Samples | QuadDrop.OnlyTests, false)] // Metal would ignore the program's sample mask
    [InlineData(0x0050u, QuadDrop.Pixels | QuadDrop.OnlyTests, false)]
    public void AQuadMaskKeepsTheEarlyTestOnlyWhileItWritesNothing(uint shaderControl, QuadDrop quadDrop, bool earlyDepth)
    {
        var banks = Banks();
        banks.ShaderInterfaceForWrite.DepthShaderControl = DepthShaderControlRegisters.Decode(shaderControl);
        var mappings = Enumerable.Repeat(ColorComponentMap.Identity, PixelInputInfo.TargetCount).ToArray();
        PixelInputInfo Resolve(QuadDrop dropped, PixelInputInfo? prior) => PixelStageInputResolver.ResolveWithPrior(_context,
            new RegisteredShader(MemoryBase + 0x100, MemoryBase, 16, 0, 0, 0, 0), banks.Context.ShaderInterface,
            new byte[PixelInputInfo.TargetCount], mappings, 1, null, true, prior, quadDrop: dropped);
        var info = Resolve(quadDrop, null);

        Assert.Equal(earlyDepth, info.EarlyDepth);
        Assert.Equal(quadDrop & ~QuadDrop.OnlyTests, info.QuadDrop);
        Assert.Same(info, Resolve(quadDrop, info));
        Assert.NotSame(info, Resolve(quadDrop == QuadDrop.None ? QuadDrop.Pixels : QuadDrop.None, info));
        // The byte saved with a prewarm record and the key of the program both carry it.
        Assert.Equal(info.QuadDrop, new PixelInputInfo { DepthStencilExportFlags = info.DepthStencilExportFlags }.QuadDrop);
    }

    // The mask is a register beside the pixel stage's: a draw takes another program when it starts to drop pixels, with a stage
    // of its own when it has none, and the first one again without it.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void WritingAQuadMaskGivesTheDrawAProgramThatDropsPixels(bool pixelActive)
    {
        var guest = new PipelineTestGuest();
        var vertexAddress = PipelineTestGuest.MemoryBase + 0x1000;
        var pixelAddress = PipelineTestGuest.MemoryBase + 0x2000;
        guest.RegisterProgram(vertexAddress, PipelineTestGuest.MemoryBase + 0x8000, PipelineTestGuest.EndProgram,
            userDataAddress: PipelineTestGuest.MemoryBase + 0x9000);
        guest.RegisterProgram(pixelAddress, PipelineTestGuest.MemoryBase + 0x8100, PipelineTestGuest.EndProgram);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = Banks();
        banks.Shader.Vertex.ExportAddress = vertexAddress;
        banks.Shader.Pixel.Address = pixelAddress;
        var mappings = Enumerable.Repeat(ColorComponentMap.Identity, 8).ToArray();
        GraphicsPrograms Resolve()
        {
            var programs = cache.GetGraphicsPrograms(banks, mappings, pixelActive, depthBound: true, depthAspectBound: true, stencilAspectBound: false,
                triangleList: false, startInstanceUserData: -1, baseVertexUserData: -1, new DrawSampleShading(false, 0, banks.Context.QuadDropOf(1)));
            Assert.True(programs.Available);
            return programs;
        }

        var plain = Resolve();
        Assert.Equal(pixelActive, plain.Pixel.IsValid);
        Assert.Equal(QuadDrop.None, plain.PixelInput.QuadDrop);

        // Twice: the second resolution may be answered from the first.
        for (var repeat = 0; repeat < 2; repeat++)
        {
            RegisterWriteTable.ContextIndirect[ContextRegisterOffset.PaScAaMaskX0Y0X1Y0]!(banks, ContextRegisterOffset.PaScAaMaskX0Y0X1Y0, 1);
            var masked = Resolve();
            Assert.True(masked.Pixel.IsValid);
            Assert.NotEqual(plain.Pixel, masked.Pixel);
            Assert.Equal(QuadDrop.Pixels, masked.PixelInput.QuadDrop);
            Assert.True(masked.PixelInput.Stage.Program!.Bindings!.UsesQuadCoverage);
        }

        RegisterWriteTable.ContextIndirect[ContextRegisterOffset.PaScAaMaskX0Y0X1Y0]!(banks, ContextRegisterOffset.PaScAaMaskX0Y0X1Y0, uint.MaxValue);
        Assert.Equal(plain.Pixel, Resolve().Pixel);
    }

    // The bit reaches the pixel program through the draw's shader interface: writing it compiles another program, with early tests.
    [Fact]
    public void WritingDepthBeforeShaderCompilesThePixelProgramWithEarlyTests()
    {
        var guest = new PipelineTestGuest();
        var vertexAddress = PipelineTestGuest.MemoryBase + 0x1000;
        var pixelAddress = PipelineTestGuest.MemoryBase + 0x2000;
        guest.RegisterProgram(vertexAddress, PipelineTestGuest.MemoryBase + 0x8000, PipelineTestGuest.EndProgram,
            userDataAddress: PipelineTestGuest.MemoryBase + 0x9000);
        guest.RegisterProgram(pixelAddress, PipelineTestGuest.MemoryBase + 0x8100, PipelineTestGuest.EndProgram);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = Banks();
        banks.Shader.Vertex.ExportAddress = vertexAddress;
        banks.Shader.Pixel.Address = pixelAddress;
        var mappings = Enumerable.Repeat(ColorComponentMap.Identity, 8).ToArray();
        ShaderCompileRequest LastPixel() =>
            guest.Compiler.Requests.Last(request => request.Stage == SharpEmu.ShaderCompiler.Resources.ShaderStage.Pixel);

        WriteShaderControl(banks, 0x0850);
        Assert.True(cache.GetGraphicsPrograms(banks, mappings, pixelActive: true, depthBound: true).Available);
        Assert.False(LastPixel().PixelEarlyDepth);
        var compiled = guest.Compiler.Requests.Count;

        WriteShaderControl(banks, 0x1850);
        Assert.True(cache.GetGraphicsPrograms(banks, mappings, pixelActive: true, depthBound: true).Available);
        Assert.True(guest.Compiler.Requests.Count > compiled);
        Assert.True(LastPixel().PixelEarlyDepth);
    }
}
