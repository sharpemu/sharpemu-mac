// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Vulkan;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;
using Silk.NET.Vulkan;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// The graphics pipeline description folds the draw's static state byte for byte; the keys fold all of it.
[Collection(SchedulingStateCollection.Name)]
public sealed class ShaderPipelineCacheTests : IDisposable
{
    private const uint Format32x4Float = 77;

    private readonly FatalScope _fatal = new();

    public void Dispose() => _fatal.Dispose();

    [Fact]
    public void PixelAttributesReuseDecodedProgramButKeepDrawMappingsLive()
    {
        var guest = new PipelineTestGuest();
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        Gen5ShaderInstruction Move(uint pc, uint attribute) =>
            new(pc, Gen5ShaderEncoding.Vintrp, "VInterpMovF32",
                [1], [Gen5Operand.Vector(1)], [Gen5Operand.Vector(0)], new Gen5InterpolationControl(attribute, 0));
        var program = new Gen5ShaderProgram(0x1000, [Move(0, 2), Move(4, 1), Move(8, 2)]);
        var attributes = cache.GetPixelAttributes(program);

        Assert.Equal(new uint[] { 1, 2 }, attributes);
        Assert.Same(attributes, cache.GetPixelAttributes(program));
        Assert.Equal(3u, ShaderPipelineCache.ReadVertexOutputCount(attributes, new PixelInputInfo()));
        Assert.Equal(8u, ShaderPipelineCache.ReadVertexOutputCount(attributes,
            new PixelInputInfo { InputCount = 3, InterpolatorSettings = [0, 5, 7] }));
        Assert.Equal(new uint[] { 4 }, cache.GetPixelAttributes(new Gen5ShaderProgram(0x1000, [Move(0, 4)])));
        Assert.Empty(cache.GetPixelAttributes(new Gen5ShaderProgram(0x2000, [])));
        Assert.Equal(0u, ShaderPipelineCache.ReadVertexOutputCount([], new PixelInputInfo()));
    }

    // A pixel program a targetless draw left bound is asked whether it stores without being compiled: its input registers
    // may belong to another program by then.
    [Fact]
    public void WhetherAPixelProgramStoresIsReadFromItsCodeAlone()
    {
        var guest = new PipelineTestGuest();
        var reads = PipelineTestGuest.MemoryBase + 0x1000;
        var stores = PipelineTestGuest.MemoryBase + 0x2000;
        guest.RegisterProgram(reads, PipelineTestGuest.MemoryBase + 0x8000, PipelineTestGuest.FormatLoadProgram);
        guest.RegisterProgram(stores, PipelineTestGuest.MemoryBase + 0x8100, PipelineTestGuest.FormatStoreProgram);
        IShaderPipelineProvider cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = Banks();

        banks.Shader.Pixel.Address = reads;
        Assert.False(cache.PixelProgramMayStore(banks));
        banks.Shader.Pixel.Address = stores;
        Assert.True(cache.PixelProgramMayStore(banks));
        Assert.Empty(guest.Host.CompiledShaders);
    }

    [Theory]
    [InlineData(0x342u, false)]
    [InlineData(0x343u, true)]
    [InlineData(0x35Au, false)]
    [InlineData(0u, false)]
    public void VertexPackedLocationsFollowEachDrawsPixelInputs(uint opcode, bool highAttribute)
    {
        var guest = new PipelineTestGuest();
        var vertex = PipelineTestGuest.MemoryBase + 0x1000;
        var pixel = PipelineTestGuest.MemoryBase + 0x2000;
        guest.RegisterProgram(vertex, PipelineTestGuest.MemoryBase + 0x8000, PipelineTestGuest.EndProgram,
            userDataAddress: PipelineTestGuest.MemoryBase + 0x9000);
        // One interpolation at attribute 1, or a pixel program with no half interpolation.
        uint[] shader = opcode == 0 ? PipelineTestGuest.EndProgram :
            [0xD4000008u | (opcode << 16), 1u | (highAttribute ? 1u << 8 : 0) | (0x103u << 9) | (0x107u << 18), 0xBF810000];
        guest.RegisterProgram(pixel, PipelineTestGuest.MemoryBase + 0x8100, shader);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = Banks();
        banks.Shader.Vertex.ExportAddress = vertex;
        banks.Shader.Pixel.Address = pixel;
        var mappings = Enumerable.Repeat(ColorComponentMap.Identity, 8).ToArray();

        void Check(uint location, bool packed, bool written)
        {
            var registers = banks.ShaderInterfaceForWrite;
            registers.PixelInputControl = 2;
            registers.PixelInterpolatorWritten = written ? 2u : 0;
            registers.PixelInterpolatorSettings[1] = location | (packed ? 1u << 19 : 0);
            banks.MarkWritten(RegisterStamps.ContextBits);
            var result = cache.GetGraphicsPrograms(banks, mappings, pixelActive: true, depthBound: false);
            Assert.True(result.Available);
            var index = guest.Host.Modules.FindIndex(module => module.ProgramId == result.Vertex.Id);
            var request = Assert.IsType<FakeCompiledShader>(guest.Host.CompiledShaders[index]).Request;
            var expected = opcode != 0 && (highAttribute || (packed && written)) ? 1u << (int)(written ? location : 1) : 0;
            Assert.Equal(expected, request.PackedParameterMask);
        }

        Check(3, false, true);
        Check(3, true, true);
        Check(19, true, true);
        Check(19, true, false);
        Check(3, false, true);
    }

    // VGT_ESGS_RING_ITEMSIZE belongs to the program key of an NGG export draw only (upstream MeshDrawPlanner: null
    // unless IsNggExportPrimitiveShader); another primitive-shader draw carries the default 4 and shares the key of
    // ring item size 4 whatever the register holds.
    [Theory]
    [InlineData(0x2010u, true)]  // PRIMGEN_EN | ES_EN = real: NGG export
    [InlineData(0x2000u, false)] // PRIMGEN_EN alone
    public void TheEsgsRingItemSizeKeysOnlyAnNggExportDraw(uint stages, bool keyed)
    {
        Gen5NggStageInfo? Info(uint ringItemSize) => ShaderPipelineCache.PrimitiveShaderStageInfo(
            true, new VertexStageRegisters(), new ShaderInterfaceRegisters { ExportRingItemSize = 0x8000 | ringItemSize }, stages);
        var wide = Info(8);
        Assert.NotNull(wide);
        Assert.Equal(keyed ? 8u : Gen5NggStageInfo.DefaultExportRingItemSize, wide.Value.ExportRingItemSize);

        var wideKey = new List<uint>();
        var defaultKey = new List<uint>();
        StageStaticKey.Build(new VertexInputInfo(), 0, wide, wideKey);
        StageStaticKey.Build(new VertexInputInfo(), 0, Info(4), defaultKey);
        Assert.Equal(keyed, !wideKey.SequenceEqual(defaultKey));
    }

    [Fact]
    public void IeeeModeChangesEveryStageKey()
    {
        var ordinary = new List<uint>();
        var ieee = new List<uint>();
        StageStaticKey.Build(new VertexInputInfo(), 0, ordinary);
        StageStaticKey.Build(new VertexInputInfo { IeeeMode = true }, 0, ieee);
        Assert.False(ordinary.SequenceEqual(ieee));
        StageStaticKey.Build(new PixelInputInfo(), ordinary);
        StageStaticKey.Build(new PixelInputInfo { IeeeMode = true }, ieee);
        Assert.False(ordinary.SequenceEqual(ieee));
        StageStaticKey.Build(new ComputeInputInfo(), ordinary);
        StageStaticKey.Build(new ComputeInputInfo { IeeeMode = true }, ieee);
        Assert.False(ordinary.SequenceEqual(ieee));
        StageStaticKey.Build(new MeshDrawConfiguration(), 0, ordinary);
        StageStaticKey.Build(new MeshDrawConfiguration
        {
            Geometry = new GuestGeometryConfiguration { IeeeMode = true },
        }, 0, ieee);
        Assert.False(ordinary.SequenceEqual(ieee));
    }

    [Fact]
    public void FloatModeAndDx10ClampChangeEveryStageKey()
    {
        var ordinary = new List<uint>();
        var mode = new List<uint>();
        var clamp = new List<uint>();
        StageStaticKey.Build(new VertexInputInfo(), 0, ordinary);
        StageStaticKey.Build(new VertexInputInfo { FloatMode = 0xF0 }, 0, mode);
        StageStaticKey.Build(new VertexInputInfo { Dx10Clamp = false }, 0, clamp);
        Assert.False(ordinary.SequenceEqual(mode));
        Assert.False(ordinary.SequenceEqual(clamp));
        StageStaticKey.Build(new PixelInputInfo(), ordinary);
        StageStaticKey.Build(new PixelInputInfo { FloatMode = 0xF0 }, mode);
        StageStaticKey.Build(new PixelInputInfo { Dx10Clamp = false }, clamp);
        Assert.False(ordinary.SequenceEqual(mode));
        Assert.False(ordinary.SequenceEqual(clamp));
        StageStaticKey.Build(new PixelInputInfo { GuestWave32 = true }, mode);
        Assert.False(ordinary.SequenceEqual(mode));
        StageStaticKey.Build(new ComputeInputInfo(), ordinary);
        StageStaticKey.Build(new ComputeInputInfo { FloatMode = 0xF0 }, mode);
        StageStaticKey.Build(new ComputeInputInfo { Dx10Clamp = false }, clamp);
        Assert.False(ordinary.SequenceEqual(mode));
        Assert.False(ordinary.SequenceEqual(clamp));
    }

    [Theory]
    [InlineData(0x00u, null, null)]
    [InlineData(0x34u, Gen5ColorExportFormat.Fp16Abgr, Gen5ColorExportFormat.AR32)]
    [InlineData(0x90u, Gen5ColorExportFormat.Zero, Gen5ColorExportFormat.Abgr32)]
    public void ColorExportFormatsReachTheirBindings(uint columnFormat, Gen5ColorExportFormat? first, Gen5ColorExportFormat? second)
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
        // SPI_SHADER_COL_FORMAT: one nibble an export. The dual-source second binding takes
        // export 1's format.
        for (var index = 0; index < banks.Context.ShaderInterface.TargetOutputModes.Length; index++)
        {
            banks.Context.ShaderInterface.TargetOutputModes[index] = (byte)((columnFormat >> (index * 4)) & 0xF);
        }

        banks.Context.BlendControls[0] = new BlendRegisters { Enable = true, ColorDestinationFactor = 15 };
        var mappings = Enumerable.Repeat(ColorComponentMap.Identity, 8).ToArray();
        Assert.True(cache.GetGraphicsPrograms(banks.Shader.Vertex, banks.Shader.Pixel, banks.Context.ShaderInterface,
            banks.Context, mappings, pixelActive: true, depthBound: false, depthAspectBound: false).Available);
        var outputs = guest.Compiler.Requests.Last(request =>
            request.Stage == SharpEmu.ShaderCompiler.Resources.ShaderStage.Pixel).PixelOutputs;
        Assert.Equal(2, outputs.Count);
        Assert.Equal(first, outputs[0].ExportFormat);
        Assert.Equal(second, outputs[1].ExportFormat);
    }

    [Theory]
    [InlineData(false, false, 0)]
    [InlineData(true, false, 0)]
    [InlineData(true, true, 0)]
    [InlineData(false, false, 3)]
    [InlineData(true, false, 3)]
    [InlineData(true, true, 3)]
    public void SecondaryBlendExportDoesNotRequireAnotherAttachment(bool enabled, bool bypass, int packedExport)
    {
        var guest = new PipelineTestGuest();
        var vertexAddress = PipelineTestGuest.MemoryBase + 0x1000;
        var pixelAddress = PipelineTestGuest.MemoryBase + 0x2000;
        guest.RegisterProgram(vertexAddress, PipelineTestGuest.MemoryBase + 0x8000, PipelineTestGuest.EndProgram,
            userDataAddress: PipelineTestGuest.MemoryBase + 0x9000);
        guest.RegisterProgram(pixelAddress, PipelineTestGuest.MemoryBase + 0x8100, PipelineTestGuest.EndProgram);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = Banks();
        Array.Clear(banks.Context.ShaderInterface.TargetOutputModes);
        banks.Context.ShaderInterface.TargetOutputModes[packedExport] = 1;
        banks.Context.ShaderInterface.ColorShaderMask = 15;
        banks.Shader.Vertex.ExportAddress = vertexAddress;
        banks.Shader.Pixel.Address = pixelAddress;
        banks.Context.BlendControls[0] = new BlendRegisters { Enable = enabled, ColorDestinationFactor = 15 };
        if (bypass)
        {
            banks.Context.ColorTargets[0] = banks.Context.ColorTargets[0] with
            {
                Info = banks.Context.ColorTargets[0].Info | (1u << 16),
            };
        }
        var mappings = Enumerable.Repeat(ColorComponentMap.Identity, 8).ToArray();
        GraphicsPrograms Prepare() => cache.GetGraphicsPrograms(banks, mappings, pixelActive: true, depthBound: false);
        Assert.True(Prepare().Available);
        var outputs = guest.Compiler.Requests[0].PixelOutputs;
        Assert.Equal(enabled && !bypass ? 2 : 1, outputs.Count);
        Assert.Equal(enabled && !bypass ? 0u : (uint)packedExport, outputs[0].ExportTarget);
        if (enabled && !bypass)
        {
            Assert.Equal(0u, outputs[1].HostLocation);
            Assert.Equal(1u, outputs[1].BlendSourceIndex);
            Assert.Equal(1u, outputs[1].ExportTarget);
            banks.Context.BlendControls[0].Enable = false;
            banks.MarkWritten(RegisterStamps.ContextBits);
            Assert.True(Prepare().Available);
            Assert.Single(guest.Compiler.Requests.Last(request => request.Stage == SharpEmu.ShaderCompiler.Resources.ShaderStage.Pixel).PixelOutputs);
        }
    }

    // Blending with the source alpha into a target whose component order moves alpha to another channel: the program hands its
    // alpha over as the second source, on a host that has one. 0x1B reverses the components, 0xC6 swaps red and blue.
    [Theory]
    [InlineData(true, 0x1B, 4, 5, true)]
    [InlineData(true, 0x1B, 1, 5, true)]
    [InlineData(true, 0x1B, 1, 1, false)]
    [InlineData(true, 0xC6, 4, 5, false)]
    [InlineData(false, 0x1B, 4, 5, false)]
    public void AMovedSourceAlphaBecomesTheSecondBlendSource(bool supported, int mapping, int source, int destination, bool expected)
    {
        var guest = new PipelineTestGuest();
        guest.Host.SupportsDualSourceBlend = supported;
        guest.Host.ColorComponentMapping = new Gen5ColorComponentMapping((byte)mapping);
        var vertexAddress = PipelineTestGuest.MemoryBase + 0x1000;
        var pixelAddress = PipelineTestGuest.MemoryBase + 0x2000;
        guest.RegisterProgram(vertexAddress, PipelineTestGuest.MemoryBase + 0x8000, PipelineTestGuest.EndProgram,
            userDataAddress: PipelineTestGuest.MemoryBase + 0x9000);
        guest.RegisterProgram(pixelAddress, PipelineTestGuest.MemoryBase + 0x8100, PipelineTestGuest.EndProgram);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = Banks();
        banks.Shader.Vertex.ExportAddress = vertexAddress;
        banks.Shader.Pixel.Address = pixelAddress;
        banks.Context.BlendControls[0] = new BlendRegisters
        {
            Enable = true, ColorSourceFactor = (byte)source, ColorDestinationFactor = (byte)destination, SeparateAlpha = false,
        };
        var mappings = Enumerable.Repeat(ColorComponentMap.Identity, 8).ToArray();
        GraphicsPrograms Prepare() => cache.GetGraphicsPrograms(banks, mappings, pixelActive: true, depthBound: false);
        Gen5PixelOutputBinding Output() => Assert.Single(guest.Compiler.Requests.Last(request =>
            request.Stage == SharpEmu.ShaderCompiler.Resources.ShaderStage.Pixel).PixelOutputs);

        var programs = Prepare();
        Assert.True(programs.Available);
        Assert.Equal(expected, Output().DualSourceAlpha);
        Assert.Equal(expected, (programs.PixelInput!.TargetOutputModes[0] & ShaderPipelineCache.DualSourceAlphaOutputMode) != 0);
        if (expected)
        {
            // The same program drawn without blending needs no second source.
            banks.Context.BlendControls[0].Enable = false;
            banks.MarkWritten(RegisterStamps.ContextBits);
            Assert.True(Prepare().Available);
            Assert.False(Output().DualSourceAlpha);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void StaticParameters_ReadTheSourceAlphaFromTheSecondSourceWhenTheProgramWritesIt(bool dualSourceAlpha)
    {
        var programs = Programs();
        programs.PixelInput!.TargetOutputModes[0] = (byte)(0x11 | (dualSourceAlpha ? ShaderPipelineCache.DualSourceAlphaOutputMode : 0));
        var parameters = Describe(banks => banks.Context.BlendControls[0] = new BlendRegisters
        {
            Enable = true, ColorSourceFactor = 4, ColorDestinationFactor = 5, AlphaSourceFactor = 5, AlphaDestinationFactor = 7, SeparateAlpha = true,
        }, programs).StaticParameters;

        Assert.Equal(dualSourceAlpha ? (17, 18) : (4, 5), ((int)parameters.GetColorSourceBlend(0), (int)parameters.GetColorDestinationBlend(0)));
        Assert.Equal(dualSourceAlpha ? (18, 7) : (5, 7), ((int)parameters.GetAlphaSourceBlend(0), (int)parameters.GetAlphaDestinationBlend(0)));
    }

    // A pixel program exports its stencil reference only on a device with VK_EXT_shader_stencil_export. Without it the request
    // exports none, so the module needs no capability the device lacks, and the early-then-late Z order tests depth early.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void StencilReferenceExportFollowsTheDeviceSupport(bool supported)
    {
        var guest = new PipelineTestGuest();
        guest.Host.ShaderStencilExportSupported = supported;
        var vertexAddress = PipelineTestGuest.MemoryBase + 0x1000;
        var pixelAddress = PipelineTestGuest.MemoryBase + 0x2000;
        guest.RegisterProgram(vertexAddress, PipelineTestGuest.MemoryBase + 0x8000, PipelineTestGuest.EndProgram,
            userDataAddress: PipelineTestGuest.MemoryBase + 0x9000);
        guest.RegisterProgram(pixelAddress, PipelineTestGuest.MemoryBase + 0x8100, PipelineTestGuest.EndProgram);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = Banks();
        banks.Shader.Vertex.ExportAddress = vertexAddress;
        banks.Shader.Pixel.Address = pixelAddress;
        // DB_SHADER_CONTROL: Z order early-then-late, stencil reference export; the stencil pass replaces with the reference.
        banks.ShaderInterfaceForWrite.DepthShaderControl = DepthShaderControlRegisters.Decode(0x0812);
        banks.Context.DepthTarget = SharpEmu.Libs.Tests.Gpu.Images.RegisterWords.Depth(PipelineTestGuest.MemoryBase + 0x10_0000, 64, 64,
            stencilBase: PipelineTestGuest.MemoryBase + 0x20_0000) with { DepthControl = 0x701 };
        banks.Context.StencilControl.Pass = 3;
        banks.Context.StencilMask.WriteMask = 255;
        var mappings = Enumerable.Repeat(ColorComponentMap.Identity, 8).ToArray();

        // The fork's resolver takes the bound depth target's aspects from the caller: this target has a stencil plane.
        Assert.True(cache.GetGraphicsPrograms(banks, mappings, pixelActive: true, depthBound: true, depthAspectBound: true,
            stencilAspectBound: true, triangleList: false, startInstanceUserData: -1).Available);
        var pixel = guest.Compiler.Requests.Last(request => request.Stage == SharpEmu.ShaderCompiler.Resources.ShaderStage.Pixel);
        Assert.Equal(supported, pixel.SupportsShaderStencilExport);
        Assert.Equal(supported, pixel.PixelStencilRefExportEnable);
        Assert.Equal(!supported, pixel.PixelEarlyDepth);
    }

    // SPI_SHADER_COL_FORMAT says what a compressed export carries. The pixel output names the format of the
    // export that feeds it, and a draw with another format compiles another program.
    [Fact]
    public void PixelOutputsCarryTheExportFormatOfTheirTarget()
    {
        var guest = new PipelineTestGuest();
        var vertexAddress = PipelineTestGuest.MemoryBase + 0x1000;
        var pixelAddress = PipelineTestGuest.MemoryBase + 0x2000;
        guest.RegisterProgram(vertexAddress, PipelineTestGuest.MemoryBase + 0x8000, PipelineTestGuest.EndProgram,
            userDataAddress: PipelineTestGuest.MemoryBase + 0x9000);
        guest.RegisterProgram(pixelAddress, PipelineTestGuest.MemoryBase + 0x8100, PipelineTestGuest.EndProgram);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = Banks();
        Array.Clear(banks.Context.ShaderInterface.TargetOutputModes);
        banks.Context.ShaderInterface.TargetOutputModes[0] = (byte)Gen5ColorExportFormat.Unorm16Abgr;
        banks.Context.ShaderInterface.ColorShaderMask = 15;
        banks.Shader.Vertex.ExportAddress = vertexAddress;
        banks.Shader.Pixel.Address = pixelAddress;
        var mappings = Enumerable.Repeat(ColorComponentMap.Identity, 8).ToArray();
        GraphicsPrograms Prepare() => cache.GetGraphicsPrograms(banks, mappings, pixelActive: true, depthBound: false);
        Gen5PixelOutputBinding LastOutput() => Assert.Single(guest.Compiler.Requests
            .Last(request => request.Stage == SharpEmu.ShaderCompiler.Resources.ShaderStage.Pixel).PixelOutputs);

        Assert.True(Prepare().Available);
        Assert.Equal(Gen5ColorExportFormat.Unorm16Abgr, LastOutput().ExportFormat);
        var compiled = guest.Compiler.Requests.Count;
        banks.Context.ShaderInterface.TargetOutputModes[0] = (byte)Gen5ColorExportFormat.Fp16Abgr;
        banks.MarkWritten(RegisterStamps.ContextBits);
        Assert.True(Prepare().Available);
        Assert.True(guest.Compiler.Requests.Count > compiled);
        Assert.Equal(Gen5ColorExportFormat.Fp16Abgr, LastOutput().ExportFormat);
    }

    [Fact]
    public void FusedMeshPointerUpdatesWithoutCompilingAnotherProgram()
    {
        var guest = new PipelineTestGuest();
        var address = PipelineTestGuest.MemoryBase + 0x1000;
        var header = PipelineTestGuest.MemoryBase + 0x8000;
        var continuation = address + 0x100;
        guest.RegisterProgram(address, header, [0xBE940400, 0xBE960308, 0xBE970303, 0xBF810000]);
        guest.RegisterProgram(continuation, header + 0x100, PipelineTestGuest.EndProgram);
        var registry = new ShaderHeaderRegistry(guest.Context, _ => guest.Snapshot(header),
            _ => new FusedProgramParts(continuation, 4, 0));
        guest.Host.MeshShadersSupported = true;
        guest.Host.MeshLimits = new MeshShaderLimits(128, 256, 256, 32768, 65535, 65535, 65535,
            128, 32768, 32768, 32, 32, 128);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, registry);
        var banks = Banks();
        banks.Shader.Vertex.ExportAddress = address;
        banks.Shader.Vertex.GeometryUserDataAddress = 0x2012345678;
        banks.Shader.Vertex.GeometryUserScalars.Set(0, 123, UserScalarKind.Unknown);
        banks.Context.ShaderStages = 0x00400020;
        banks.UserConfig.PrimitiveType = 4;
        banks.Context.ShaderInterface.MaxOutputPerSubgroup = 32;
        banks.Context.ShaderInterface.GeometryMaxVerticesOut = 3;
        banks.Context.ShaderInterface.GeometryOutputPrimitiveType = 2;
        banks.UserConfig.GeometryEngineControl.PrimitiveGroupSize = 8;
        banks.UserConfig.GeometryEngineControl.VertexGroupSize = 24;
        GraphicsPrograms Prepare() => cache.GetMeshGraphicsPrograms(banks, banks.UserConfig, [], pixelActive: false, depthBound: false);

        var first = Prepare().VertexInput.Stage;
        Assert.Equal(0u, first.Program!.UserDataBase);
        Assert.Equal(new uint[] { 0, 1, 8 }, first.Program.Bindings!.UserDataRegisters);
        Assert.Equal(0x12345678u, first.Resources.UserData[0]);
        Assert.Equal(0x20u, first.Resources.UserData[1]);
        Assert.Equal(123u, first.Resources.UserData[8]);
        banks.Shader.Vertex.GeometryUserDataAddress = 0x3198765432;
        var second = Prepare().VertexInput.Stage;
        Assert.Equal(0x98765432u, second.Resources.UserData[0]);
        Assert.Equal(0x31u, second.Resources.UserData[1]);
        Assert.Equal(1, guest.Compiler.Compilations);
    }

    [Fact]
    public void MeshDescriptorsUseTheMeshPipelineStage()
    {
        Assert.Equal(PipelineStageFlags.MeshShaderBitExt,
            SharpEmu.Gpu.Vulkan.Pipelines.DescriptorWriter.PipelineStageFlag(ShaderStageFlags.MeshBitExt));
        Assert.Equal(PipelineStageFlags.MeshShaderBitExt | PipelineStageFlags.FragmentShaderBit,
            SharpEmu.Gpu.Vulkan.Pipelines.DescriptorWriter.PipelineStageFlag(ShaderStageFlags.MeshBitExt | ShaderStageFlags.FragmentBit));
    }

    [Theory]
    [InlineData(false, "")]
    [InlineData(true, "")]
    [InlineData(false, "workgroup")]
    [InlineData(false, "output")]
    [InlineData(false, "payload-output")]
    [InlineData(false, "exact-output")]
    [InlineData(false, "position-output")]
    [InlineData(false, "viewport-output")]
    [InlineData(false, "exact-viewport-output")]
    [InlineData(false, "viewport-position-output")]
    [InlineData(false, "distance-output")]
    [InlineData(false, "exact-distance-output")]
    [InlineData(false, "distance-position-output")]
    [InlineData(false, "shared")]
    [InlineData(false, "exact-shared")]
    [InlineData(false, "task-fallback")]
    [InlineData(false, "exact-task")]
    [InlineData(false, "private-auxiliary")]
    [InlineData(false, "private-auxiliary-task")]
    [InlineData(false, "clip-limit")]
    [InlineData(false, "cull-limit")]
    [InlineData(false, "combined-limit")]
    [InlineData(false, "unused-distances")]
    [InlineData(false, "components")]
    [InlineData(false, "exact-components")]
    [InlineData(false, "auxiliary-components")]
    [InlineData(false, "exact-auxiliary-components")]
    [InlineData(false, "", true)]
    [InlineData(true, "", true)]
    public void MeshProgramChecksDeviceLimitsAndRetainsPixelStage(bool triangleStrip, string limit, bool depthBound = false)
    {
        var guest = new PipelineTestGuest();
        var vertexAddress = PipelineTestGuest.MemoryBase + 0x1000;
        var pixelAddress = PipelineTestGuest.MemoryBase + 0x2000;
        var viewport = limit is "viewport-output" or "exact-viewport-output" or "viewport-position-output";
        var distances = limit is "distance-output" or "exact-distance-output" or "distance-position-output";
        // These go past the output memory by the CullPrimitive location alone, so they cull with degenerate indices.
        var degenerateCulling = limit is "output" or "payload-output" or "viewport-output" or "distance-output";
        // The program exports a point size, two clip and two cull distances; the layered one exports a layer too.
        var layered = limit is "shared" or "exact-shared" or "task-fallback" or "exact-task";
        var staged = layered || limit is "private-auxiliary" or "private-auxiliary-task" or "clip-limit" or "cull-limit" or
            "combined-limit" or "auxiliary-components" or "exact-auxiliary-components";
        var taskLaunch = limit is "task-fallback" or "exact-task" or "private-auxiliary-task";
        guest.RegisterProgram(vertexAddress, PipelineTestGuest.MemoryBase + 0x8000,
            staged ? [layered ? 0xF80000D5 : 0xF80000D1, 0, 0xF80008EF, 0, 0xBF810000] :
            distances ? [0xF80008DF, 0, 0xBF810000] :
            viewport ? [0xF80008D4, 0, 0xBF810000] : PipelineTestGuest.EndProgram);
        guest.RegisterProgram(pixelAddress, PipelineTestGuest.MemoryBase + 0x8100, PipelineTestGuest.EndProgram);
        guest.Host.MeshShadersSupported = true;
        guest.Host.MeshLimits = new MeshShaderLimits(128, 256, 256, 32768, 65535, 65535, 65535,
            128, 32768, 32768, 32, 32, 128)
        {
            MaxClipDistances = 8, MaxCullDistances = 8, MaxCombinedClipAndCullDistances = 8,
        };
        guest.Host.MeshLimits = limit switch
        {
            "workgroup" => guest.Host.MeshLimits with { MaxWorkGroupSizeX = 31 },
            // The position and CullPrimitive locations of a program that exports nothing else.
            "components" => guest.Host.MeshLimits with { MaxOutputComponents = 7 },
            "exact-components" => guest.Host.MeshLimits with { MaxOutputComponents = 8 },
            // Seven interface locations: position, the point size, two clip and two cull distance elements (a float[2]
            // array takes two locations), and CullPrimitive.
            "auxiliary-components" => guest.Host.MeshLimits with { MaxOutputComponents = 27 },
            "exact-auxiliary-components" => guest.Host.MeshLimits with { MaxOutputComponents = 28 },
            // 32 vertices of position and 32 primitives of CullPrimitive; the program exports no layer.
            "output" => guest.Host.MeshLimits with { MaxOutputMemoryBytes = 1023 },
            "payload-output" => guest.Host.MeshLimits with { MaxPayloadAndOutputMemoryBytes = 1023 },
            "exact-output" => guest.Host.MeshLimits with { MaxOutputMemoryBytes = 1024, MaxPayloadAndOutputMemoryBytes = 1024 },
            "position-output" => guest.Host.MeshLimits with { MaxOutputMemoryBytes = 511 },
            "viewport-output" => guest.Host.MeshLimits with { MaxOutputMemoryBytes = 1535 },
            "exact-viewport-output" => guest.Host.MeshLimits with { MaxOutputMemoryBytes = 1536 },
            "viewport-position-output" => guest.Host.MeshLimits with { MaxOutputMemoryBytes = 1023 },
            // One layer word per vertex in workgroup memory, plus five workgroup dwords; the point size and the distances
            // stay private to their invocations.
            "shared" => guest.Host.MeshLimits with { MaxSharedMemoryBytes = 147 },
            "exact-shared" => guest.Host.MeshLimits with { MaxSharedMemoryBytes = 148 },
            "task-fallback" => guest.Host.MeshLimits with { MaxSharedMemoryBytes = 148, MaxPayloadAndSharedMemoryBytes = 163 },
            "exact-task" => guest.Host.MeshLimits with { MaxSharedMemoryBytes = 148, MaxPayloadAndSharedMemoryBytes = 164 },
            // Without a layer or viewport index nothing is staged per vertex: the five workgroup dwords and the payload.
            "private-auxiliary" => guest.Host.MeshLimits with { MaxSharedMemoryBytes = 20 },
            "private-auxiliary-task" => guest.Host.MeshLimits with { MaxSharedMemoryBytes = 20, MaxPayloadAndSharedMemoryBytes = 36 },
            "clip-limit" => guest.Host.MeshLimits with { MaxClipDistances = 1 },
            "cull-limit" => guest.Host.MeshLimits with { MaxCullDistances = 1 },
            "combined-limit" => guest.Host.MeshLimits with { MaxCombinedClipAndCullDistances = 3 },
            "unused-distances" => guest.Host.MeshLimits with { MaxSharedMemoryBytes = 20 },
            "distance-output" => guest.Host.MeshLimits with { MaxOutputMemoryBytes = 1535 },
            "exact-distance-output" => guest.Host.MeshLimits with { MaxOutputMemoryBytes = 1536 },
            "distance-position-output" => guest.Host.MeshLimits with { MaxOutputMemoryBytes = 1023 },
            _ => guest.Host.MeshLimits,
        };
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = Banks();
        banks.Shader.Vertex.ExportAddress = vertexAddress;
        banks.Shader.Vertex.GeometryAddress = 0;
        banks.Shader.Pixel.Address = pixelAddress;
        banks.Context.ShaderStages = triangleStrip ? 0x20u : 0x00400020u;
        banks.UserConfig.PrimitiveType = triangleStrip ? 6u : 4u;
        banks.Context.ShaderInterface.MaxOutputPerSubgroup = triangleStrip ? 192u : 32u;
        if (staged || limit == "unused-distances")
            banks.Context.ShaderInterface.VertexOutputControl = (1u << 21) | (1u << 16) | (1u << 22) | 0xC03u | (layered ? 1u << 18 : 0);
        if (distances) banks.Context.ShaderInterface.VertexOutputControl = (1u << 22) | 0xFu;
        if (viewport) banks.Context.ShaderInterface.VertexOutputControl = (1u << 21) | (1u << 19);
        banks.Context.ShaderInterface.GeometryMaxVerticesOut = 3;
        banks.Context.ShaderInterface.GeometryOutputPrimitiveType = 2;
        banks.UserConfig.GeometryEngineControl.PrimitiveGroupSize = 8;
        banks.UserConfig.GeometryEngineControl.VertexGroupSize = 24;
        var mapping = Enumerable.Repeat(ColorComponentMap.Identity, 8).ToArray();

        GraphicsPrograms Prepare() => cache.GetMeshGraphicsPrograms(banks, banks.UserConfig, mapping, pixelActive: true, depthBound,
            taskLaunch: taskLaunch);
        if (limit is "shared" or "clip-limit" or "cull-limit" or "combined-limit")
        {
            var error = Assert.Throws<SchedulerFatalException>(() => Prepare());
            Assert.Contains(limit == "shared" ? "shared memory" : "distance limit", error.Message);
            return;
        }
        if (limit is "components" or "auxiliary-components")
        {
            var error = Assert.Throws<SchedulerFatalException>(() => Prepare());
            Assert.Contains("device component limit", error.Message);
            return;
        }
        // These limits lie below the program's output even without the cull output (culled primitives made degenerate):
        // 512 bytes for the program that exports nothing, which takes 1024 with it. The program is rejected.
        if (limit is "position-output" or "viewport-position-output" or "distance-position-output")
        {
            var error = Assert.Throws<SchedulerFatalException>(() => Prepare());
            Assert.Contains("mesh output exceeds device memory limits", error.Message);
            return;
        }
        var programs = Prepare();
        if (limit == "workgroup")
        {
            Assert.False(programs.Available);
            Assert.Equal(0, guest.Compiler.Compilations);
            return;
        }

        Assert.True(programs.Available);
        Assert.NotNull(programs.MeshInput);
        Assert.Equal(limit is "exact-task" or "private-auxiliary-task", programs.MeshInput.Geometry.TaskLaunched);
        Assert.Equal(triangleStrip ? 192u : 32u, programs.MeshInput.Geometry.ThreadsPerGroup);
        Assert.Equal(triangleStrip ? 10u : 24u, programs.MeshInput.Geometry.InputVertexCountPerWorkgroup);
        Assert.Equal(triangleStrip, programs.MeshInput.Geometry.InputTriangleStrip);
        Assert.Equal(ShaderStageKind.Mesh, programs.VertexInput.Stage.Program!.Stage);
        Assert.Equal(ShaderStageKind.Pixel, programs.PixelInput.Stage.Program!.Stage);
        Assert.Equal(2, guest.Compiler.Compilations);
        Assert.Equal(depthBound ? 0 : 1, guest.Compiler.Requests[0].PixelOutputs.Count);
        Assert.Equal(degenerateCulling, guest.Compiler.Requests.Single(request => request.Mesh is not null).Mesh!.Value.CullsByDegenerateIndices);
        Assert.Null(programs.SolidClear);
    }

    // Forwards each pipeline request to the static builder and keeps the description.
    private sealed class DescribingProvider : IShaderPipelineProvider
    {
        public GraphicsPrograms Graphics { get; set; } = Programs();

        public List<GraphicsPipelineDescription> Descriptions { get; } = new();

        public GraphicsPrograms GetGraphicsPrograms(RegisterBanks banks, ReadOnlySpan<ColorComponentMap> targetExportMapping, bool pixelActive, bool depthBound, bool depthAspectBound, bool stencilAspectBound, bool triangleList, int startInstanceUserData) => Graphics;

        public PipelineHandle CreateGraphicsPipeline(ReadOnlySpan<ColorTargetState> colors, in DepthAttachmentState depth, VertexInputInfo vertexInput, PixelInputInfo? pixelInput, ContextRegisters context, in RenderingState rendering, GpuPrimitiveTopology topology, bool primitiveRestartEnabled, bool disableBlending, ShaderProgram vertexProgram, ShaderProgram pixelProgram)
        {
            Descriptions.Add(ShaderPipelineCache.BuildGraphicsDescription(
                colors, in depth, vertexInput, pixelInput, context, in rendering, topology, primitiveRestartEnabled, disableBlending,
                vertexProgram, pixelProgram, GpuSampleCount.Count1Bit | GpuSampleCount.Count4Bit));
            return new PipelineHandle(0xA1, 0xB1, false);
        }

        public ComputeProgram GetComputeProgram(ComputeStageRegisters compute, ShaderInterfaceRegisters shaderInterface, uint dispatchInitiator, uint dimensionX, uint dimensionY, uint dimensionZ) =>
            throw new InvalidOperationException("The describing provider has no compute program.");

        public PipelineHandle CreateComputePipeline(ComputeInputInfo input, ShaderProgram program) =>
            throw new InvalidOperationException("The describing provider has no compute pipeline.");
    }

    private static GraphicsPipelineDescription Describe(Action<RegisterBanks>? configure = null, GraphicsPrograms? programs = null, uint primitiveType = PrimitiveTriangleList, bool withDepth = false)
    {
        var host = new RecordingRenderHost { SupportsLastProvokingVertex = true };
        var provider = new DescribingProvider();
        if (programs is not null)
        {
            provider.Graphics = programs;
        }

        var banks = Banks(primitiveType, withDepth);
        configure?.Invoke(banks);
        new RenderExecutor(host, provider).DrawAuto(1, banks, Auto(3));
        return Assert.Single(provider.Descriptions);
    }

    private static GraphicsPipelineDescription With(GraphicsPipelineDescription description, PipelineStaticParameters parameters) => new()
    {
        Rendering = description.Rendering,
        VertexInput = description.VertexInput,
        VertexInfo = description.VertexInfo,
        VertexProgram = description.VertexProgram,
        VertexStage = description.VertexStage,
        PixelInfo = description.PixelInfo,
        PixelProgram = description.PixelProgram,
        PixelStage = description.PixelStage,
        StaticParameters = parameters,
    };

    [Theory]
    [InlineData(Format.R8Uint)]
    [InlineData(Format.R16G16Sint)]
    [InlineData(Format.A2B10G10R10UintPack32)]
    public void IntegerAttachmentsBypassBlendingIndependently(Format integerFormat)
    {
        var state = new PipelineStaticParameters();
        state.SetBlendEnable(0, true);
        state.SetBlendEnable(1, true);
        var replayed = PipelineStaticParameters.FromBytes(state.Bytes);
        Assert.False(replayed.BlendsAttachment(0, integerFormat.ToNeutral()));
        Assert.True(replayed.BlendsAttachment(1, GpuFormat.R8G8B8A8Unorm));
        replayed.SetBlendBypass(1, true);
        Assert.False(replayed.BlendsAttachment(1, GpuFormat.R8G8B8A8Unorm));
    }

    [Fact]
    public void StaticParameters_FoldTheBlendCullAndTopologyRegisters()
    {
        var description = Describe(banks =>
        {
            banks.Context.BlendControls[0] = new BlendRegisters
            {
                Enable = true, ColorSourceFactor = 4, ColorDestinationFactor = 5, ColorFunction = 1,
                AlphaSourceFactor = 2, AlphaDestinationFactor = 3, AlphaFunction = 2, SeparateAlpha = true,
            };
            banks.Context.RasterMode.CullBack = true;
            banks.Context.RasterMode.FrontFaceClockwise = true;
        });

        var parameters = description.StaticParameters;
        Assert.Equal(GpuPrimitiveTopology.TriangleList, parameters.Topology);
        Assert.False(parameters.PrimitiveRestartEnable);
        Assert.Equal(1u, parameters.Samples);
        Assert.False(parameters.SampleShadingEnable);
        Assert.Equal(1u, parameters.ColorCount);
        Assert.NotEqual(0u, parameters.GetColorMask(0));
        Assert.True(parameters.GetBlendEnable(0));
        Assert.False(parameters.GetBlendBypass(0));
        Assert.Equal((4, 5, 1), ((int)parameters.GetColorSourceBlend(0), (int)parameters.GetColorDestinationBlend(0), (int)parameters.GetColorBlendFunction(0)));
        Assert.Equal((2, 3, 2), ((int)parameters.GetAlphaSourceBlend(0), (int)parameters.GetAlphaDestinationBlend(0), (int)parameters.GetAlphaBlendFunction(0)));
        Assert.True(parameters.GetSeparateAlphaBlend(0));
        Assert.True(parameters.CullBack);
        Assert.False(parameters.CullFront);
        Assert.True(parameters.FrontFaceClockwise);
        Assert.False(parameters.WithDepth);
        Assert.False(parameters.StencilTestEnable);
        Assert.Equal(GpuFormat.Undefined, description.Rendering.DepthFormat);
        Assert.NotEqual(GpuFormat.Undefined, description.Rendering.ColorFormats[0]);
        Assert.Equal(1u, description.Rendering.ColorCount);
    }

    // An A8 mask: its alpha lies in the host's red channel, so the alpha half of the blend becomes the colour equation.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnAlphaOnlyTargetBlendsWithTheAlphaEquation(bool separate)
    {
        var parameters = Describe(banks =>
        {
            banks.Context.ColorTargets[0] = banks.Context.ColorTargets[0] with { Info = (1u << 2) | (3u << 11) };
            banks.Context.BlendControls[0] = new BlendRegisters
            {
                Enable = true, ColorSourceFactor = 13, ColorDestinationFactor = 6, ColorFunction = 1,
                AlphaSourceFactor = 4, AlphaDestinationFactor = 18, AlphaFunction = 2, SeparateAlpha = separate,
            };
        }).StaticParameters;

        Assert.False(parameters.GetSeparateAlphaBlend(0));
        Assert.Equal(separate ? (2, 16, 2) : (19, 8, 1),
            ((int)parameters.GetColorSourceBlend(0), (int)parameters.GetColorDestinationBlend(0), (int)parameters.GetColorBlendFunction(0)));
    }

    [Fact]
    public void DisableBlending_ClearsTheBlendEnableAndTheFactorsNoBackendReadsWithoutIt()
    {
        var programs = Programs();
        var description = Describe(
            banks => banks.Context.BlendControls[0] = new BlendRegisters { Enable = true, ColorSourceFactor = 4, ColorDestinationFactor = 5 },
            new GraphicsPrograms { Vertex = programs.Vertex, Pixel = programs.Pixel, VertexInput = programs.VertexInput, PixelInput = programs.PixelInput, DisableBlending = true });

        Assert.False(description.StaticParameters.GetBlendEnable(0));
        Assert.Equal(0, description.StaticParameters.GetColorSourceBlend(0));
        Assert.Equal(0, description.StaticParameters.GetColorDestinationBlend(0));
    }

    [Fact]
    public void RectangleList_DisablesCullingAndKeepsThePatchTopology()
    {
        var description = Describe(banks => banks.Context.RasterMode.CullBack = true, primitiveType: 7);

        Assert.Equal(GpuPrimitiveTopology.PatchList, description.StaticParameters.Topology);
        Assert.False(description.StaticParameters.CullBack);
    }

    [Theory]
    [InlineData(true, 15, 0, 1, 0, true)]
    [InlineData(true, 1, 16, 1, 0, true)]
    [InlineData(true, 1, 0, 17, 0, true)]
    [InlineData(true, 1, 0, 1, 18, true)]
    [InlineData(true, 4, 5, 1, 0, false)]
    [InlineData(false, 15, 16, 17, 18, false)]
    public void SecondBlendSource_IsUsedOnlyByEnabledSrc1Factors(bool enable, byte colorSource, byte colorDestination,
        byte alphaSource, byte alphaDestination, bool expected)
    {
        var blend = new BlendRegisters
        {
            Enable = enable, ColorSourceFactor = colorSource, ColorDestinationFactor = colorDestination,
            AlphaSourceFactor = alphaSource, AlphaDestinationFactor = alphaDestination, SeparateAlpha = true,
        };

        Assert.Equal(expected, blend.UsesSecondarySource);
    }

    [Fact]
    public void SecondBlendSourceIgnoresDormantAlphaFactors()
    {
        var blend = new BlendRegisters
        {
            Enable = true, ColorSourceFactor = 1, AlphaSourceFactor = 17, AlphaDestinationFactor = 18,
            SeparateAlpha = false,
        };
        Assert.False(blend.UsesSecondarySource);
    }

    [Fact]
    public void DepthTarget_FoldsTheDepthAndStencilState()
    {
        var description = Describe(withDepth: true);

        Assert.True(description.StaticParameters.WithDepth);
        Assert.NotEqual(GpuFormat.Undefined, description.Rendering.DepthFormat);
        Assert.Equal(StencilOperations.Default, description.StaticParameters.StencilFront);
    }

    [Fact]
    public void VertexInputState_FoldsEveryBindingAndAttribute()
    {
        var defaults = Programs();
        var vertexInput = new VertexInputInfo
        {
            Buffers = [new VertexInputBuffer(VertexBase, 32, 3), new VertexInputBuffer(VertexBase + 0x1000, 16, 3, PerInstance: true)],
            Attributes =
            [
                new VertexAttributeResource(new BufferDescriptorWords(unchecked((uint)VertexBase), (uint)(VertexBase >> 32) | (32u << 16), 3, Format32x4Float << 12), 0, 4, 0, 0, 0, 0),
                new VertexAttributeResource(new BufferDescriptorWords(unchecked((uint)VertexBase), (uint)(VertexBase >> 32) | (32u << 16), 3, Format32x4Float << 12), 4, 2, 1, 0, 0, 16),
                new VertexAttributeResource(new BufferDescriptorWords(unchecked((uint)VertexBase), (uint)(VertexBase >> 32) | (16u << 16), 3, Format32x4Float << 12), 6, 4, 2, 1, 1, 0),
            ],
            Stage = defaults.VertexInput.Stage,
        };
        var programs = new GraphicsPrograms { Vertex = defaults.Vertex, Pixel = defaults.Pixel, VertexInput = vertexInput, PixelInput = defaults.PixelInput };

        var state = Describe(programs: programs).VertexInput;

        Assert.Equal(2, state.BindingCount);
        Assert.Equal(3, state.AttributeCount);
        Assert.Equal(new PipelineVertexBinding(32, false), state.Bindings[0]);
        Assert.Equal(new PipelineVertexBinding(16, true), state.Bindings[1]);
        Assert.Equal(new PipelineVertexAttribute(16, 0), state.Attributes[1]);
        Assert.Equal(new PipelineVertexAttribute(0, 1), state.Attributes[2]);
    }

    [Fact]
    public void ProvokingVertexLast_ChangesThePipelineKeyAndRoundTrips()
    {
        var first = Describe();
        var last = Describe(banks => banks.Context.RasterMode = RasterModeRegisters.Decode(1u << 19));

        Assert.False(first.StaticParameters.ProvokingVertexLast);
        Assert.True(last.StaticParameters.ProvokingVertexLast);
        Assert.NotEqual(ShaderPipelineCache.KeyOf(first), ShaderPipelineCache.KeyOf(last));
        Assert.True(PipelineStaticParameters.FromBytes(last.StaticParameters.Bytes).ProvokingVertexLast);
    }

    [Fact]
    public void GraphicsPipelineKey_FoldsAll168StaticBytes()
    {
        var description = Describe();
        var key = ShaderPipelineCache.KeyOf(description);
        Assert.Equal(key, ShaderPipelineCache.KeyOf(With(description, PipelineStaticParameters.FromBytes(description.StaticParameters.Bytes))));
        Assert.Equal(168, description.StaticParameters.Bytes.Length);

        for (var index = 0; index < description.StaticParameters.Bytes.Length; index++)
        {
            var bytes = description.StaticParameters.Bytes.ToArray();
            bytes[index] ^= 0x01;
            var flipped = ShaderPipelineCache.KeyOf(With(description, PipelineStaticParameters.FromBytes(bytes)));
            Assert.False(key.Equals(flipped), $"byte {index} did not change the key");
        }
    }

    [Fact]
    public void GraphicsPipelineKey_FoldsTheProgramsTheRenderingAndTheVertexInput()
    {
        var description = Describe();
        var key = ShaderPipelineCache.KeyOf(description);

        var otherVertex = new GraphicsPipelineDescription
        {
            Rendering = description.Rendering, VertexInput = description.VertexInput, VertexInfo = description.VertexInfo,
            VertexProgram = new ShaderProgram(0x99), VertexStage = description.VertexStage, PixelInfo = description.PixelInfo,
            PixelProgram = description.PixelProgram, PixelStage = description.PixelStage, StaticParameters = description.StaticParameters,
        };
        Assert.NotEqual(key, ShaderPipelineCache.KeyOf(otherVertex));

        var otherRendering = new PipelineRenderingState { ColorCount = 1 };
        otherRendering.ColorFormats[0] = GpuFormat.R16G16B16A16Sfloat;
        var renderingChanged = new GraphicsPipelineDescription
        {
            Rendering = otherRendering, VertexInput = description.VertexInput, VertexInfo = description.VertexInfo,
            VertexProgram = description.VertexProgram, VertexStage = description.VertexStage, PixelInfo = description.PixelInfo,
            PixelProgram = description.PixelProgram, PixelStage = description.PixelStage, StaticParameters = description.StaticParameters,
        };
        Assert.NotEqual(key, ShaderPipelineCache.KeyOf(renderingChanged));
        Assert.Equal(key, ShaderPipelineCache.KeyOf(With(description, description.StaticParameters)));
    }

    [Fact]
    public void ComputePipelineKey_IsTheProgramId()
    {
        Assert.Equal(new ComputePipelineKey(5), new ComputePipelineKey(5));
        Assert.NotEqual(new ComputePipelineKey(5), new ComputePipelineKey(6));

        var guest = new PipelineTestGuest();
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var input = ComputeProgram().Input;
        var first = cache.CreateComputePipeline(input, new ShaderProgram(7, 1));
        var again = cache.CreateComputePipeline(input, new ShaderProgram(7, 1));
        var other = cache.CreateComputePipeline(input, new ShaderProgram(8, 2));

        Assert.Equal(first, again);
        Assert.NotEqual(first, other);
        Assert.Equal(2, guest.Host.ComputePipelines.Count);
        Assert.Equal(2, cache.ComputePipelineCount);
    }

    [Theory]
    [InlineData(0x0200210Du, true)]
    [InlineData(0x02C0210Du, true)]
    [InlineData(0x02002000u, false)]
    [InlineData(0x0200214Du, false)]
    public void MergedTessellationMask_DoesNotTakeOverOtherGraphicsPaths(uint mask, bool expected) =>
        Assert.Equal(expected, ShaderPipelineCache.IsMergedTessellationMask(mask));

    // A game can bind a complete hull binary as the local program and never
    // fuses two halves, so no continuation is registered and SPI_SHADER_PGM_LO_HS stays zero.
    [Fact]
    public void CombinedHull_BoundAsTheLocalProgramAloneCompilesWithItsOwnUserScalars()
    {
        var guest = new PipelineTestGuest();
        var hull = PipelineTestGuest.MemoryBase + 0x1000;
        var domain = PipelineTestGuest.MemoryBase + 0x2000;
        guest.RegisterProgram(hull, PipelineTestGuest.MemoryBase + 0x8000, SharpEmu.ShaderCompiler.Tests.Gen5TessellationTests.CombinedHullWords);
        guest.RegisterProgram(domain, PipelineTestGuest.MemoryBase + 0x8100, PipelineTestGuest.EndProgram);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = Banks(withPixel: false);
        banks.Shader.Vertex.ExportAddress = domain;
        banks.Shader.Vertex.LocalAddress = hull;
        banks.Shader.Vertex.HullAddress = 0;
        banks.Shader.Vertex.HullResource2 = HullResource2.Decode(0x00400090);
        banks.Shader.Vertex.HullUserScalars.Set(2, 256, UserScalarKind.Unknown);
        banks.Context.ShaderStages = 0x0200210D;
        banks.Context.ShaderInterface.TessellationFactorParameter = 2u | (3u << 5);
        banks.Context.ShaderInterface.LocalHullConfiguration = 32u | (2u << 8) | (4u << 14);

        var programs = cache.GetGraphicsPrograms(banks, [], pixelActive: false, depthBound: false);

        Assert.True(programs.Available);
        var entry = SharpEmu.ShaderCompiler.Tests.Gen5TessellationTests.CombinedHullEntry;
        Assert.Equal(new Gen5TessellationHullInfo(2, 4, 32, entry + 4), programs.Tessellation!.HullConfiguration);
        var hullInput = programs.Tessellation.Hull.Input;
        Assert.Equal((128u, 16u * 128), (hullInput.ThreadsX, hullInput.LocalDataShareDwords));
        var request = Assert.Single(guest.Compiler.Requests, request => request.TessellationHull is not null);
        Assert.Equal("SBarrier", request.Program.Instructions.Single(instruction => instruction.Pc == entry).Opcode);
        // Eight user scalars from RSRC2, none appended and none moved into s0:s1.
        Assert.Equal(8, hullInput.Stage.Resources.UserData.Length);
        Assert.Equal(256u, hullInput.Stage.Resources.UserData[2]);
        Assert.Equal("SMovB64", request.Program.Instructions[0].Opcode);
        Assert.Equal(Gen5Operand.Scalar(126), request.Program.Instructions[0].Destinations[0]);
    }

    [Fact]
    public void UnfusedLocalProgramWithoutAHullHalf_StopsTheTessellationDraw()
    {
        var guest = new PipelineTestGuest();
        var local = PipelineTestGuest.MemoryBase + 0x1000;
        var domain = PipelineTestGuest.MemoryBase + 0x2000;
        guest.RegisterProgram(local, PipelineTestGuest.MemoryBase + 0x8000, PipelineTestGuest.EndProgram);
        guest.RegisterProgram(domain, PipelineTestGuest.MemoryBase + 0x8100, PipelineTestGuest.EndProgram);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var banks = Banks(withPixel: false);
        banks.Shader.Vertex.ExportAddress = domain;
        banks.Shader.Vertex.LocalAddress = local;
        banks.Context.ShaderStages = 0x0200210D;
        banks.Context.ShaderInterface.TessellationFactorParameter = 2u | (3u << 5);
        banks.Context.ShaderInterface.LocalHullConfiguration = 32u | (2u << 8) | (4u << 14);

        var error = Assert.Throws<SchedulerFatalException>(() => cache.GetGraphicsPrograms(banks, [], pixelActive: false, depthBound: false));
        Assert.Contains("merged local/hull program", error.Message);
    }

    [Fact]
    public void GraphicsPipelineKey_SeparatesTessellationFromRectanglesAndIncludesBothStages()
    {
        var description = Describe();
        var rectangle = ShaderPipelineCache.KeyOf(description);
        rectangle.StaticParameters.Topology = GpuPrimitiveTopology.PatchList;
        var tessellated = ShaderPipelineCache.KeyOf(description);
        tessellated.Tessellation = new(new ShaderProgram(10), new ShaderProgram(11), 4);
        Assert.NotEqual(rectangle, tessellated);

        var other = ShaderPipelineCache.KeyOf(description);
        other.Tessellation = tessellated.Tessellation;
        Assert.Equal(tessellated, other);
        other.Tessellation = tessellated.Tessellation with { Control = new ShaderProgram(12) };
        Assert.NotEqual(tessellated, other);
        other.Tessellation = tessellated.Tessellation with { Evaluation = new ShaderProgram(12) };
        Assert.NotEqual(tessellated, other);
        other.Tessellation = tessellated.Tessellation with { InputControlPoints = 3 };
        Assert.NotEqual(tessellated, other);
    }

    [Fact]
    public void TryCreateComputePipeline_ReportsTheHostCompileAndCachesTheResult()
    {
        var guest = new PipelineTestGuest();
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var input = ComputeProgram().Input;
        var program = new ShaderProgram(7, 1);
        guest.Host.PendingComputeCompiles[program.Id] = 2;

        Assert.False(cache.TryCreateComputePipeline(input, program, out _));
        Assert.False(cache.TryCreateComputePipeline(input, program, out _));
        Assert.Empty(guest.Host.ComputePipelines);
        Assert.Equal(0, cache.ComputePipelineCount);

        Assert.True(cache.TryCreateComputePipeline(input, program, out var ready));
        Assert.Single(guest.Host.ComputePipelines);

        // The cached pipeline is served without asking the host again.
        Assert.True(cache.TryCreateComputePipeline(input, program, out var cached));
        Assert.Equal(ready, cached);
        Assert.Single(guest.Host.ComputePipelines);
        Assert.Equal(1, cache.ComputePipelineCount);
    }

    // A resolved dispatch's start: a host that starts compiles without taking them is asked to start (and nothing is
    // created or cached on the resolving thread), not again once the pipeline is cached; a host without such a start is
    // asked TryCreateComputePipeline as before; a host that compiles synchronously is asked nothing.
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, false)]
    public void StartComputePipeline_StartsTheHostCompileWithoutTakingIt(bool asynchronous, bool starts)
    {
        var guest = new PipelineTestGuest();
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var input = ComputeProgram().Input;
        var program = new ShaderProgram(7, 1);
        guest.Host.CompilesComputePipelinesAsynchronously = asynchronous;
        guest.Host.StartsComputePipelines = starts;
        guest.Host.PendingComputeCompiles[program.Id] = 1;

        cache.StartComputePipeline(input, program);
        Assert.Equal(starts ? 1 : 0, guest.Host.ComputePipelineStarts.Count);
        Assert.Equal(asynchronous && !starts ? 0 : 1, guest.Host.PendingComputeCompiles[program.Id]);
        Assert.Empty(guest.Host.ComputePipelines);
        Assert.Equal(0, cache.ComputePipelineCount);

        // The dispatch's own request takes the pipeline; a later start finds it cached and asks the host nothing.
        while (!cache.TryCreateComputePipeline(input, program, out _))
        {
        }

        cache.StartComputePipeline(input, program);
        Assert.Equal(starts ? 1 : 0, guest.Host.ComputePipelineStarts.Count);
        Assert.Single(guest.Host.ComputePipelines);
    }

    [Fact]
    public void GraphicsPipelines_AreCachedByTheirKey()
    {
        var guest = new PipelineTestGuest();
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var host = new RecordingRenderHost();
        var executor = new RenderExecutor(host, new CachingProvider(cache));

        executor.DrawAuto(1, Banks(), Auto(3));
        executor.DrawAuto(2, Banks(), Auto(3));
        executor.DrawAuto(3, Banks(PrimitiveTriangleStrip), Auto(4));
        // The lookup key is reused across draws: after another pipeline, the first is found again.
        executor.DrawAuto(4, Banks(), Auto(3));
        executor.DrawAuto(5, Banks(PrimitiveTriangleStrip), Auto(4));

        Assert.Equal(2, guest.Host.GraphicsPipelines.Count);
        Assert.Equal(2, cache.GraphicsPipelineCount);
    }

    [Fact]
    public void TryCreateGraphicsPipeline_CachesNothingWhileTheHostCompiles()
    {
        var guest = new PipelineTestGuest();
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var host = new RecordingRenderHost { LeavesOutDrawsWhileCompiling = true };
        var executor = new RenderExecutor(host, new CachingProvider(cache));
        guest.Host.PendingGraphicsCompiles = 2;

        executor.DrawAuto(1, Banks(), Auto(3));
        executor.DrawAuto(2, Banks(), Auto(3));
        // Left out twice, and nothing kept that a later draw could take for the pipeline.
        Assert.DoesNotContain(host.Calls, call => call.StartsWith("draw ", StringComparison.Ordinal));
        Assert.Empty(guest.Host.GraphicsPipelines);
        Assert.Equal(0, cache.GraphicsPipelineCount);

        executor.DrawAuto(3, Banks(), Auto(3));
        executor.DrawAuto(4, Banks(), Auto(3));
        Assert.Equal(2, host.Calls.Count(call => call.StartsWith("draw ", StringComparison.Ordinal)));
        Assert.Single(guest.Host.GraphicsPipelines);
        Assert.Equal(1, cache.GraphicsPipelineCount);
        // The cached pipeline is served without asking the host again.
        Assert.Equal(3, guest.Host.GraphicsCompileRequests);
    }

    [Fact]
    public void ComputeRetry_TakesTheKeptProgramBackOnlyWhileWhatItReadHolds()
    {
        const ulong code = PipelineTestGuest.MemoryBase + 0x1000;
        const ulong header = PipelineTestGuest.MemoryBase + 0x8000;
        const ulong table = PipelineTestGuest.MemoryBase + 0x9000;
        var guest = new PipelineTestGuest();
        guest.Host.ResidentReadsEnabled = true;
        guest.RegisterProgram(code, header, PipelineTestGuest.EndProgram);
        guest.WriteWords(table, 0x1234);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var registers = new ComputeStageRegisters { Address = code, ThreadsX = 1, ThreadsY = 1, ThreadsZ = 1, UserScalarCount = 8 };
        var retry = new ComputeProgramRetry();

        var first = cache.GetComputeProgram(registers, new ShaderInterfaceRegisters(), 0x8001, 1, 1, 1, retry);
        Assert.False(retry.Reused);
        Assert.True(retry.Reads.Complete);
        // What a materialisation reading the table would have logged.
        retry.Reads.Word(table, read: true, 0x1234);

        Assert.Same(first, cache.GetComputeProgram(registers, new ShaderInterfaceRegisters(), 0x8001, 1, 1, 1, retry));
        Assert.True(retry.Reused);

        // Other dimensions are another dispatch.
        Assert.NotSame(first, cache.GetComputeProgram(registers, new ShaderInterfaceRegisters(), 0x8001, 2, 1, 1, retry));
        Assert.False(retry.Reused);

        // A word the preparation read changed since: it is prepared again.
        var again = cache.GetComputeProgram(registers, new ShaderInterfaceRegisters(), 0x8001, 1, 1, 1, retry);
        retry.Reads.Word(table, read: true, 0x1234);
        guest.WriteWords(table, 0x5678);
        Assert.NotSame(again, cache.GetComputeProgram(registers, new ShaderInterfaceRegisters(), 0x8001, 1, 1, 1, retry));
        Assert.False(retry.Reused);

        // So is one whose read the host cannot answer without waiting.
        var kept = cache.GetComputeProgram(registers, new ShaderInterfaceRegisters(), 0x8001, 1, 1, 1, retry);
        Assert.True(retry.Reused);
        retry.Reads.Word(table, read: true, 0x5678);
        guest.Host.ResidentReadsEnabled = false;
        Assert.NotSame(kept, cache.GetComputeProgram(registers, new ShaderInterfaceRegisters(), 0x8001, 1, 1, 1, retry));
        Assert.False(retry.Reused);
    }

    [Fact]
    public void GuestReadLog_HoldsOnlyWhatStillReadsTheSame()
    {
        var bytes = new Dictionary<ulong, byte>();
        bool Read(ulong address, Span<byte> destination, bool clean)
        {
            for (var index = 0; index < destination.Length; index++)
            {
                if (!bytes.TryGetValue(address + (ulong)index, out destination[index]))
                {
                    return false;
                }
            }

            return true;
        }

        for (var address = 0x100UL; address < 0x110; address++)
        {
            bytes[address] = (byte)address;
        }

        var log = new GuestReadLog();
        Assert.True(log.Holds(Read));
        log.Word(0x100, read: true, 0x03020100);
        log.Bytes(0x104, read: true, [4, 5, 6, 7, 8]);
        Assert.True(log.Holds(Read));
        bytes[0x106] = 0xFF;
        Assert.False(log.Holds(Read));
        bytes[0x106] = 6;
        Assert.True(log.Holds(Read));

        // A read that failed, or more than the bound, is never taken as holding.
        log.Word(0x200, read: false, 0);
        Assert.False(log.Complete);
        Assert.False(log.Holds(Read));
        log.Clear();
        log.Bytes(0x100, read: true, new byte[64 * 1024 + 1]);
        Assert.False(log.Holds(Read));
    }

    [Fact]
    public void GraphicsPipelines_StillCompiling_AreWaitedForOutsideTheCacheLock()
    {
        var guest = new PipelineTestGuest();
        guest.Host.PendingGraphicsCompiles = 2;
        guest.Host.WaitsForGraphicsPipelines = true;
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);
        var host = new RecordingRenderHost();
        var executor = new RenderExecutor(host, new CachingProvider(cache));

        executor.DrawAuto(1, Banks(), Auto(3));

        // The draw is not left out: it waited twice for the compile it started, then took the pipeline.
        Assert.Single(host.Calls, call => call.StartsWith("draw ", StringComparison.Ordinal));
        Assert.Single(guest.Host.GraphicsPipelines);
        Assert.Equal(3, guest.Host.GraphicsPipelineRequests.Count);
        Assert.Equal(2, guest.Host.GraphicsPipelineWaits.Count);
        Assert.All(guest.Host.GraphicsPipelineWaits, wait => Assert.Same(guest.Host.GraphicsPipelineRequests[0], wait));
        Assert.Equal(1, cache.GraphicsPipelineCount);
    }

    // Programs from the fixtures, pipelines from the real cache over the fake host.
    private sealed class CachingProvider(ShaderPipelineCache cache) : IShaderPipelineProvider
    {
        private readonly GraphicsPrograms _programs = Programs();

        public GraphicsPrograms GetGraphicsPrograms(RegisterBanks banks, ReadOnlySpan<ColorComponentMap> targetExportMapping, bool pixelActive, bool depthBound, bool depthAspectBound, bool stencilAspectBound, bool triangleList, int startInstanceUserData) => _programs;

        public PipelineHandle CreateGraphicsPipeline(ReadOnlySpan<ColorTargetState> colors, in DepthAttachmentState depth, VertexInputInfo vertexInput, PixelInputInfo? pixelInput, ContextRegisters context, in RenderingState rendering, GpuPrimitiveTopology topology, bool primitiveRestartEnabled, bool disableBlending, ShaderProgram vertexProgram, ShaderProgram pixelProgram) =>
            cache.CreateGraphicsPipeline(colors, in depth, vertexInput, pixelInput, context, in rendering, topology, primitiveRestartEnabled, disableBlending, vertexProgram, pixelProgram);

        public bool TryCreateGraphicsPipeline(ReadOnlySpan<ColorTargetState> colors, in DepthAttachmentState depth, VertexInputInfo vertexInput, PixelInputInfo? pixelInput, ContextRegisters context, in RenderingState rendering, GpuPrimitiveTopology topology, bool primitiveRestartEnabled, bool disableBlending, ShaderProgram vertexProgram, ShaderProgram pixelProgram, out PipelineHandle handle) =>
            cache.TryCreateGraphicsPipeline(colors, in depth, vertexInput, pixelInput, context, in rendering, topology, primitiveRestartEnabled, disableBlending, vertexProgram, pixelProgram, out handle);

        public ComputeProgram GetComputeProgram(ComputeStageRegisters compute, ShaderInterfaceRegisters shaderInterface, uint dispatchInitiator, uint dimensionX, uint dimensionY, uint dimensionZ) =>
            throw new InvalidOperationException("The caching provider has no compute program.");

        public PipelineHandle CreateComputePipeline(ComputeInputInfo input, ShaderProgram program) => cache.CreateComputePipeline(input, program);
    }

    [Fact]
    public void NoAttachments_TakeTheSampleCountFromTheAntialiasingConfig()
    {
        var banks = Banks();
        banks.Context.AntialiasingConfig.SampleCountLog2 = 2;
        var programs = Programs();
        var rendering = new RenderingState { Samples = 1 };

        var description = ShaderPipelineCache.BuildGraphicsDescription(
            [], default, programs.VertexInput, programs.PixelInput, banks.Context, in rendering, GpuPrimitiveTopology.TriangleList, false, false,
            programs.Vertex, programs.Pixel, GpuSampleCount.Count1Bit | GpuSampleCount.Count4Bit);

        Assert.Equal(4u, description.StaticParameters.Samples);
        Assert.Equal(0u, description.StaticParameters.ColorCount);
    }

    [Theory]
    [InlineData(0x0u, 0x0u)]
    [InlineData(0xFu, 0xFu)]
    [InlineData(0xFu, 0xFu, true, false)]
    [InlineData(0xF000u, 0x0u, true, false)]
    [InlineData(0xFu, 0x0u, true, true)]
    [InlineData(0xF000u, 0xFu, true, true)]
    public void ColorTarget_TheProgramNeverExports_IsNotWritten(uint exportMasks, uint expectedMask,
        bool dualSource = false, bool bypass = false)
    {
        // Astro Bot's depth-only pattern pass keeps a color target bound but exports only to
        // the null target; writing the undefined host output drew a rectangle over the movie.
        var banks = Banks();
        banks.Context.RenderTargetMask = 0xF;
        if (dualSource)
        {
            Array.Clear(banks.Context.ShaderInterface.TargetOutputModes);
            banks.Context.ShaderInterface.TargetOutputModes[3] = 1;
            banks.Context.ShaderInterface.ColorShaderMask = 15;
            banks.Context.BlendControls[0] = new BlendRegisters { Enable = true, ColorSourceFactor = 15 };
            if (bypass)
            {
                banks.Context.ColorTargets[0] = banks.Context.ColorTargets[0] with
                {
                    Info = banks.Context.ColorTargets[0].Info | (1u << 16),
                };
            }
        }
        var programs = Programs(pixelStage: Stage(new ShaderProgramInfo { Stage = ShaderStageKind.Pixel, PixelColorExportMasks = exportMasks }));
        var resolution = new ColorTargetResolution(
            default, 0x1000, 0x10000, new GpuExtent2D(64, 64), 0, 0, 1, ColorComponentMap.Identity, false, false, default);
        ColorTargetState[] colors = [new(in resolution, 0, new SharpEmu.Libs.Gpu.Buffers.ResourceSlotIdentifier(1, 1))];
        var rendering = new RenderingState { Samples = 1, ColorAttachmentCount = 1 };
        rendering.ColorAttachments[0] = new RenderingAttachment(
            default, GpuFormat.R8G8B8A8Unorm, 0, 0, 0, 0, false, false, false, false, false);

        var description = ShaderPipelineCache.BuildGraphicsDescription(
            colors, default, programs.VertexInput, programs.PixelInput, banks.Context, in rendering, GpuPrimitiveTopology.TriangleList, false, false,
            programs.Vertex, programs.Pixel, GpuSampleCount.Count1Bit);

        Assert.Equal(expectedMask, description.StaticParameters.GetColorMask(0));
    }

    private static PipelineStaticParameters NormalizableParameters(uint colorCount = 1)
    {
        var parameters = new PipelineStaticParameters { ColorCount = colorCount };
        for (var index = 0; index < colorCount; index++)
        {
            parameters.SetColorMask(index, 0xF);
        }

        return parameters;
    }

    [Theory]
    [InlineData(true, false, 0.25f, 0.75f, false, 0f, 0f)]
    [InlineData(true, true, 0.25f, 0.75f, true, 0.25f, 0.75f)]
    [InlineData(false, true, 0.25f, 0.75f, false, 0f, 0f)]
    [InlineData(false, false, 0.25f, 0.75f, false, 0f, 0f)]
    public void DepthBounds_AreKeyedOnlyWhileTheHostPipelineReadsThem(
        bool inPipelineState, bool enabled, float min, float max, bool expectedEnable, float expectedMin, float expectedMax)
    {
        // Vulkan with the feature (inPipelineState) bakes the bounds into the pipeline; Metal
        // sets them on the encoder, so a draw's bounds never split its pipeline.
        var parameters = NormalizableParameters();
        parameters.DepthBoundsTestEnable = enabled;
        parameters.DepthMinBounds = min;
        parameters.DepthMaxBounds = max;

        ShaderPipelineCache.NormalizeStaticParameters(parameters, inPipelineState);

        Assert.Equal(expectedEnable, parameters.DepthBoundsTestEnable);
        Assert.Equal(expectedMin, parameters.DepthMinBounds);
        Assert.Equal(expectedMax, parameters.DepthMaxBounds);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void StencilOperations_AreKeyedOnlyWhileTheStencilTestIsOn(bool enabled)
    {
        var operations = new StencilOperations(GpuStencilOp.Replace, GpuStencilOp.IncrementAndClamp, GpuStencilOp.Invert, GpuCompareOp.Less);
        var parameters = NormalizableParameters();
        parameters.StencilTestEnable = enabled;
        parameters.StencilFront = operations;
        parameters.StencilBack = operations;

        ShaderPipelineCache.NormalizeStaticParameters(parameters, true);

        var expected = enabled ? operations : StencilOperations.Default;
        Assert.Equal(expected, parameters.StencilFront);
        Assert.Equal(expected, parameters.StencilBack);
    }

    [Theory]
    [InlineData(true, false, 0xFu, false)]
    [InlineData(false, false, 0xFu, true)]
    [InlineData(true, true, 0xFu, true)]
    [InlineData(true, false, 0x0u, true)]
    public void BlendState_IsKeyedOnlyForAnAttachmentThatBlends(bool enable, bool bypass, uint mask, bool zeroed)
    {
        var parameters = NormalizableParameters(2);
        for (var index = 0; index < 2; index++)
        {
            parameters.SetBlendEnable(index, enable);
            parameters.SetBlendBypass(index, bypass);
            parameters.SetColorMask(index, mask);
            parameters.SetSeparateAlphaBlend(index, true);
            parameters.SetColorSourceBlend(index, 5);
            parameters.SetColorDestinationBlend(index, 6);
            parameters.SetColorBlendFunction(index, 1);
            parameters.SetAlphaSourceBlend(index, 7);
            parameters.SetAlphaDestinationBlend(index, 8);
            parameters.SetAlphaBlendFunction(index, 2);
        }

        ShaderPipelineCache.NormalizeStaticParameters(parameters, true);

        for (var index = 0; index < 2; index++)
        {
            Assert.Equal(mask, parameters.GetColorMask(index));
            Assert.Equal(zeroed ? (byte)0 : (byte)5, parameters.GetColorSourceBlend(index));
            Assert.Equal(zeroed ? (byte)0 : (byte)6, parameters.GetColorDestinationBlend(index));
            Assert.Equal(zeroed ? (byte)0 : (byte)1, parameters.GetColorBlendFunction(index));
            Assert.Equal(zeroed ? (byte)0 : (byte)7, parameters.GetAlphaSourceBlend(index));
            Assert.Equal(zeroed ? (byte)0 : (byte)8, parameters.GetAlphaDestinationBlend(index));
            Assert.Equal(zeroed ? (byte)0 : (byte)2, parameters.GetAlphaBlendFunction(index));
            Assert.Equal(!zeroed, parameters.GetBlendEnable(index));
            Assert.Equal(!zeroed, parameters.GetSeparateAlphaBlend(index));
            Assert.Equal(bypass && !zeroed, parameters.GetBlendBypass(index));
        }
    }

    [Fact]
    public void BlendState_TheAlphaFactorsOfAColorOnlyBlendAreNotKeyed()
    {
        var parameters = NormalizableParameters();
        parameters.SetBlendEnable(0, true);
        parameters.SetSeparateAlphaBlend(0, false);
        parameters.SetColorSourceBlend(0, 5);
        parameters.SetAlphaSourceBlend(0, 7);
        parameters.SetAlphaDestinationBlend(0, 8);
        parameters.SetAlphaBlendFunction(0, 2);

        ShaderPipelineCache.NormalizeStaticParameters(parameters, true);

        Assert.Equal((byte)5, parameters.GetColorSourceBlend(0));
        Assert.Equal((byte)0, parameters.GetAlphaSourceBlend(0));
        Assert.Equal((byte)0, parameters.GetAlphaDestinationBlend(0));
        Assert.Equal((byte)0, parameters.GetAlphaBlendFunction(0));
    }

    [Fact]
    public void NormalizedParameters_ThatDifferOnlyInIgnoredStateShareAKey()
    {
        PipelineStaticParameters Draw(float min, byte factor, GpuStencilOp stencil, bool depthBounds = false, bool blend = false)
        {
            var parameters = NormalizableParameters();
            parameters.DepthBoundsTestEnable = depthBounds;
            parameters.DepthMinBounds = min;
            parameters.DepthMaxBounds = min + 0.5f;
            parameters.SetBlendEnable(0, blend);
            parameters.SetColorSourceBlend(0, factor);
            parameters.StencilFront = StencilOperations.Default with { FailOperation = stencil };
            ShaderPipelineCache.NormalizeStaticParameters(parameters, true);
            return parameters;
        }

        Assert.Equal(Draw(0.1f, 4, GpuStencilOp.Keep), Draw(0.3f, 9, GpuStencilOp.Replace));
        // What is switched on still tells draws apart.
        Assert.NotEqual(Draw(0.1f, 4, GpuStencilOp.Keep, depthBounds: true), Draw(0.3f, 4, GpuStencilOp.Keep, depthBounds: true));
        Assert.NotEqual(Draw(0.1f, 4, GpuStencilOp.Keep, blend: true), Draw(0.1f, 9, GpuStencilOp.Keep, blend: true));
    }

    [Fact]
    public void GraphicsDescription_OfDrawsThatDifferOnlyInDisabledBlendFactors_IsOneKey()
    {
        PipelineStaticParameters Parameters(bool enable, byte sourceFactor)
        {
            var banks = Banks();
            banks.Context.RenderTargetMask = 0xF;
            banks.Context.BlendControls[0] = new BlendRegisters { Enable = enable, ColorSourceFactor = sourceFactor };
            var programs = Programs(pixelStage: Stage(new ShaderProgramInfo { Stage = ShaderStageKind.Pixel, PixelColorExportMasks = 0xF }));
            var resolution = new ColorTargetResolution(
                default, 0x1000, 0x10000, new GpuExtent2D(64, 64), 0, 0, 1, ColorComponentMap.Identity, false, false, default);
            ColorTargetState[] colors = [new(in resolution, 0, new SharpEmu.Libs.Gpu.Buffers.ResourceSlotIdentifier(1, 1))];
            var rendering = new RenderingState { Samples = 1, ColorAttachmentCount = 1 };
            rendering.ColorAttachments[0] = new RenderingAttachment(
                default, GpuFormat.R8G8B8A8Unorm, 0, 0, 0, 0, false, false, false, false, false);
            return ShaderPipelineCache.BuildGraphicsDescription(
                colors, default, programs.VertexInput, programs.PixelInput, banks.Context, in rendering, GpuPrimitiveTopology.TriangleList, false, false,
                programs.Vertex, programs.Pixel, GpuSampleCount.Count1Bit).StaticParameters;
        }

        Assert.Equal(Parameters(false, 5), Parameters(false, 9));
        Assert.NotEqual(Parameters(true, 5), Parameters(true, 9));
        Assert.NotEqual(Parameters(true, 5), Parameters(false, 5));
    }

    // Ghost of Tsushima's G-buffer: CB_SHADER_MASK enables the slots the exports reach and not slot 7, where the hardware
    // writes the object id; only CB_TARGET_MASK can hold that write back.
    [Theory]
    [InlineData(1u, 0xF000_000Fu, 0xFu)]
    [InlineData(1u, 0x1000_000Fu, 0x1u)]
    [InlineData(0u, 0xF000_000Fu, 0x0u)]
    public void ObjectIdTarget_IsWrittenUnderTheTargetMaskAlone(uint drawPayload, uint targetMask, uint expectedMask)
    {
        var banks = Banks();
        banks.Context.RenderTargetMask = targetMask;
        banks.Context.ShaderInterface.ColorShaderMask = 0xF;
        banks.Context.ShaderInterface.TargetOutputModes[0] = 4;
        banks.Context.ShaderInterface.DrawPayloadControl = drawPayload;
        banks.Context.ColorTargets[7] = RegisterWords.Color(0x20000, 64, 64, layout: ChannelLayout.Bits32, type: ChannelType.UInt);
        var programs = Programs(pixelStage: Stage(new ShaderProgramInfo { Stage = ShaderStageKind.Pixel, PixelColorExportMasks = 0xF }));
        var resolution = new ColorTargetResolution(
            default, 0x20000, 0x10000, new GpuExtent2D(64, 64), 0, 0, 1, ColorComponentMap.Identity, false, false, default);
        ColorTargetState[] colors = [new(in resolution, 7, new SharpEmu.Libs.Gpu.Buffers.ResourceSlotIdentifier(1, 1))];
        var rendering = new RenderingState { Samples = 1, ColorAttachmentCount = 1 };
        rendering.ColorAttachments[0] = new RenderingAttachment(
            default, GpuFormat.R32Uint, 0, 0, 0, 0, false, false, false, false, false);

        var description = ShaderPipelineCache.BuildGraphicsDescription(
            colors, default, programs.VertexInput, programs.PixelInput, banks.Context, in rendering, GpuPrimitiveTopology.TriangleList, false, false,
            programs.Vertex, programs.Pixel, GpuSampleCount.Count1Bit);

        Assert.Equal(expectedMask, description.StaticParameters.GetColorMask(0));
    }

    [Fact]
    public void ColorTarget_WithoutAPixelStage_IsNotWritten()
    {
        var banks = Banks();
        banks.Context.RenderTargetMask = 0xF;
        var programs = Programs();
        var resolution = new ColorTargetResolution(
            default, 0x1000, 0x10000, new GpuExtent2D(64, 64), 0, 0, 1, ColorComponentMap.Identity, false, false, default);
        ColorTargetState[] colors = [new(in resolution, 0, new SharpEmu.Libs.Gpu.Buffers.ResourceSlotIdentifier(1, 1))];
        var rendering = new RenderingState { Samples = 1, ColorAttachmentCount = 1 };
        rendering.ColorAttachments[0] = new RenderingAttachment(
            default, GpuFormat.R8G8B8A8Unorm, 0, 0, 0, 0, false, false, false, false, false);

        var description = ShaderPipelineCache.BuildGraphicsDescription(
            colors, default, programs.VertexInput, null, banks.Context, in rendering, GpuPrimitiveTopology.TriangleList, false, false,
            programs.Vertex, programs.Pixel, GpuSampleCount.Count1Bit);

        Assert.Equal(0u, description.StaticParameters.GetColorMask(0));
    }

    [Fact]
    public void NoAttachments_AtAnUnsupportedSampleCount_AreFatal()
    {
        var banks = Banks();
        banks.Context.AntialiasingConfig.SampleCountLog2 = 3;
        var programs = Programs();
        var rendering = new RenderingState { Samples = 1 };

        var fatal = Assert.Throws<SchedulerFatalException>(() => ShaderPipelineCache.BuildGraphicsDescription(
            [], default, programs.VertexInput, programs.PixelInput, banks.Context, in rendering, GpuPrimitiveTopology.TriangleList, false, false,
            programs.Vertex, programs.Pixel, GpuSampleCount.Count1Bit | GpuSampleCount.Count4Bit));

        Assert.Contains("samples=8", fatal.Message);
    }

    [Theory]
    [InlineData(true, 2, true)]
    [InlineData(false, 2, false)]
    [InlineData(true, 0, false)]
    public void SampleShading_IsDerivedFromThePixelInputsAndTheSampleCount(bool pixelSampleShading, byte sampleCountLog2, bool expected)
    {
        var banks = Banks();
        banks.Context.AntialiasingConfig.SampleCountLog2 = sampleCountLog2;
        var programs = Programs();
        var pixelInput = new PixelInputInfo { InputCount = 1, SampleShading = pixelSampleShading, Stage = programs.PixelInput.Stage };
        var rendering = new RenderingState { Samples = 1 };

        var description = ShaderPipelineCache.BuildGraphicsDescription(
            [], default, programs.VertexInput, pixelInput, banks.Context, in rendering, GpuPrimitiveTopology.TriangleList, false, false,
            programs.Vertex, programs.Pixel, GpuSampleCount.Count1Bit | GpuSampleCount.Count4Bit);

        Assert.Equal(expected, description.StaticParameters.SampleShadingEnable);
    }

    // A geometry-stage draw on a backend with mesh pipelines: the merged program at the
    // export address, the GS program address register and the GS user-data address written.
    private static RegisterBanks GeometryStageBanks(ulong exportAddress, ulong geometryUserDataAddress)
    {
        var banks = Banks();
        banks.Context.ShaderStages = 0x00C02030;
        banks.Context.ShaderInterface.MaxOutputPerSubgroup = 0x40;
        banks.Context.ShaderInterface.GeometryMaxVerticesOut = 3;
        banks.Context.ShaderInterface.GeometryOutputPrimitiveType = 2;
        banks.Shader.Vertex.ExportAddress = exportAddress;
        banks.Shader.Vertex.GeometryAddress = exportAddress;
        banks.Shader.Vertex.GeometryUserDataAddress = geometryUserDataAddress;
        return banks;
    }

    private static GraphicsPrograms PrepareVertexOnly(ShaderPipelineCache cache, RegisterBanks banks) =>
        cache.GetGraphicsPrograms(banks.Shader.Vertex, banks.Shader.Pixel, banks.Context.ShaderInterface, banks.Context,
            Enumerable.Repeat(ColorComponentMap.Identity, 8).ToArray(), pixelActive: false, depthBound: false, depthAspectBound: false);

    [Fact]
    public void FusedGeometryProgram_ReadsItsUserDataThroughTheGeometryUserDataAddress()
    {
        var guest = new PipelineTestGuest();
        guest.Compiler.SupportsPrimitiveShaderMeshPipelines = true;
        var entry = PipelineTestGuest.MemoryBase + 0x1000;
        var continuation = PipelineTestGuest.MemoryBase + 0x1100;
        var userDataTable = PipelineTestGuest.MemoryBase + 0x9000;
        var data = PipelineTestGuest.MemoryBase + 0xA000;

        // The front half jumps to the back half; the back half loads its V# through s[0:1],
        // fetches with it and synchronizes the subgroup, so it is a workgroup program.
        guest.RegisterFusedProgram(
            entry, PipelineTestGuest.MemoryBase + 0x8000, [0xBF800000, 0xBE802000],
            continuation, PipelineTestGuest.MemoryBase + 0x8100,
            [0xF4080200, 0xFA000000, 0xE00C2000, 0x80020401, 0xBF8A0000, 0xBF810000],
            entryUserDataAddress: PipelineTestGuest.MemoryBase + 0xB000);
        guest.WriteWords(userDataTable, PipelineTestGuest.BufferDescriptor(data, 16, 4, Format32x4Float));
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);

        var programs = PrepareVertexOnly(cache, GeometryStageBanks(entry, userDataTable));

        Assert.True(programs.Available);
        var request = Assert.Single(guest.Compiler.Requests);
        Assert.NotNull(request.PrimitiveShader);

        // The user data starts at s0 with the pointer, and s2..s7 stay system scalars.
        Assert.Equal(0u, request.UserDataBase);
        Assert.Equal(0xFCUL, request.ExcludedUserDataRegisters);
        var userData = programs.VertexInput.Stage.Resources.UserData;
        Assert.Equal((uint)userDataTable, userData[0]);
        Assert.Equal((uint)(userDataTable >> 32), userData[1]);

        // The V# behind the pointer was planned, so the fetch has a buffer binding.
        Assert.NotEmpty(request.Resources.Info.Buffers);
    }

    [Fact]
    public void UnfusedPrimitiveShader_KeepsItsUserDataAtS8()
    {
        var guest = new PipelineTestGuest();
        guest.Compiler.SupportsPrimitiveShaderMeshPipelines = true;
        var program = PipelineTestGuest.MemoryBase + 0x1000;
        guest.RegisterProgram(program, PipelineTestGuest.MemoryBase + 0x8000, [0xBF8A0000, 0xBF810000],
            userDataAddress: PipelineTestGuest.MemoryBase + 0xB000);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);

        Assert.True(PrepareVertexOnly(cache, GeometryStageBanks(program, PipelineTestGuest.MemoryBase + 0x9000)).Available);

        // The geometry program address no longer keeps the draw off the merged stage.
        var request = Assert.Single(guest.Compiler.Requests);
        Assert.NotNull(request.PrimitiveShader);
        Assert.Equal(8u, request.UserDataBase);
        Assert.Equal(0UL, request.ExcludedUserDataRegisters);
    }

    [Fact]
    public void GeometryStageProgram_KeepsThePerVertexStateWithoutMeshPipelines()
    {
        var guest = new PipelineTestGuest();
        var program = PipelineTestGuest.MemoryBase + 0x1000;
        guest.RegisterProgram(program, PipelineTestGuest.MemoryBase + 0x8000, [0xBF8A0000, 0xBF810000],
            userDataAddress: PipelineTestGuest.MemoryBase + 0xB000);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry);

        Assert.True(PrepareVertexOnly(cache, GeometryStageBanks(program, PipelineTestGuest.MemoryBase + 0x9000)).Available);

        var request = Assert.Single(guest.Compiler.Requests);
        Assert.Null(request.PrimitiveShader);
        Assert.Equal(8u, request.UserDataBase);
    }

    // DB_ALPHA_TO_MASK reaches the pipeline as alpha to coverage while the pixel stage runs; ALPHA_TO_MASK_DISABLE turns it off.
    [Theory]
    [InlineData(true, false, true, true)]
    [InlineData(true, true, true, false)]
    [InlineData(false, false, true, false)]
    [InlineData(true, false, false, false)]
    public void AlphaToCoverage_FollowsAlphaToMaskWhileThePixelStageRuns(bool alphaToMask, bool shaderDisable, bool pixelActive, bool expected)
    {
        var banks = Banks();
        banks.Context.ShaderInterface.AlphaToMaskEnable = alphaToMask;
        banks.Context.ShaderInterface.DepthShaderControl = new DepthShaderControlRegisters { AlphaToMaskDisable = shaderDisable };
        var programs = Programs();
        var rendering = new RenderingState { Samples = 1 };

        var description = ShaderPipelineCache.BuildGraphicsDescription(
            [], default, programs.VertexInput, pixelActive ? programs.PixelInput : null, banks.Context, in rendering, GpuPrimitiveTopology.TriangleList,
            false, false, programs.Vertex, programs.Pixel, GpuSampleCount.Count1Bit | GpuSampleCount.Count4Bit);

        Assert.Equal(expected, description.StaticParameters.AlphaToCoverageEnable);
        Assert.Equal(expected, PipelineStaticParameters.FromBytes(description.StaticParameters.Bytes).AlphaToCoverageEnable);
    }

    [Fact]
    public void MissingPrograms_AreFatal()
    {
        var banks = Banks();
        var programs = Programs();
        var rendering = new RenderingState { Samples = 1 };

        var noVertex = Assert.Throws<SchedulerFatalException>(() => ShaderPipelineCache.BuildGraphicsDescription(
            [], default, programs.VertexInput, programs.PixelInput, banks.Context, in rendering, GpuPrimitiveTopology.TriangleList, false, false,
            default, programs.Pixel, GpuSampleCount.Count1Bit));
        Assert.Contains("no vertex program", noVertex.Message);

        var noPixel = Assert.Throws<SchedulerFatalException>(() => ShaderPipelineCache.BuildGraphicsDescription(
            [], default, programs.VertexInput, programs.PixelInput, banks.Context, in rendering, GpuPrimitiveTopology.TriangleList, false, false,
            programs.Vertex, default, GpuSampleCount.Count1Bit));
        Assert.Contains("without a pixel program", noPixel.Message);
    }
}
