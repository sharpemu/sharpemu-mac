// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Tests.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using Xunit.Abstractions;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// What a draw whose programs are cached allocates to resolve them: the per-draw results it hands
// on (GraphicsPrograms and its vertex and pixel inputs, which carry the draw's stage resources),
// and nothing a previous draw that resolved alike already made.
[Collection(SchedulingStateCollection.Name)]
public sealed class ShaderPipelineCacheAllocationTests(ITestOutputHelper output) : IDisposable
{
    private readonly FatalScope _fatal = new();

    public void Dispose() => _fatal.Dispose();

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ACachedDrawAllocatesOnlyItsResults(bool pixelActive)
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
        long Draw() => AllocationMeasurement.LeastOnCurrentThread(() =>
            Assert.True(cache.GetGraphicsPrograms(banks.Shader.Vertex, banks.Shader.Pixel, banks.Context.ShaderInterface,
                banks.Context, mappings, pixelActive, depthBound: false, depthAspectBound: false).Available));

        var perDraw = Enumerable.Range(0, 4).Select(_ => Draw()).ToArray();
        output.WriteLine($"pixel_active={pixelActive} per draw (bytes): {string.Join(' ', perDraw)}");
        // GraphicsPrograms, VertexInputInfo and, with a pixel stage, PixelInputInfo: about 130 bytes each, and 32 more for each
        // input's stage, whose shader-call fields (ShaderStageResources.CallArguments and the rest) stay null for a draw.
        // The upstream merge (tessellation, frontend and kept-pipeline fields) grew these to 520 and 880 bytes, and the binding
        // packet slot on each stage's resource snapshot (ResourceSnapshot.BindingPacket) to 528 and 896, and the draw's own
        // user data, shader base and compute state on each fast snapshot's origin (ResourceMaterializer.FastOrigin) to 576 and 992,
        // and the specialization that origin keeps (whether a resolve memo rebuild keeps the program) to 584 and 1008, and the
        // read proof comparer on each stage's runtime inputs (ResourceRuntimeInputs.CompareGuestWords) to 592 and 1024, and the
        // read-proof back-off counters on each fast snapshot's origin (FastOrigin.ProofChanges, ProofSkips) to 600 and 1040.
        // The upstream merge f1af467a6 adds 48 bytes per stage, in fields only: the stage's compile fallback and thread-limit
        // flags (ShaderStageResources.CompileFallback, GpuThreadLimits: 16), the heap V#s on its snapshot
        // (ResourceSnapshot.Heaps: 8) and the mapped-range probe and device-count proof on its runtime inputs
        // (ResourceRuntimeInputs.IsRangeMapped, DeviceCountProof, DeviceCountProofRevision: 24), to 648 and 1136.
        // The upstream merge ae261989d adds 16 bytes per stage, in fields only (16 is two references; a new object is at least
        // 24): of the references it adds to the per-stage objects (ShaderStageResources.TessellationBuffers,
        // ResourceSnapshot.CompactImageSpecialization, ResourceRuntimeInputs.PrepareWordReads and OriginPlan, 3b5896ee4),
        // to 664 and 1168.
        // The upstream merge 5cbb9a34e adds 8 bytes per stage, in fields only: the packed instance count and the local data pool
        // of the stage's mesh draw parameters (MeshDrawParameters.PackedInstanceCount, LocalDataPool), to 672 and 1184.
        // The draw's quad mask adds 8 bytes per stage, in one field (ShaderStageResources.QuadCoverage: 4 pixels of up to 8 samples
        // need all of its 32 bits, and the padding beside ObjectId holds 3 bytes), to 680 and 1200.
        Assert.True(perDraw[^1] <= (pixelActive ? 1200 : 680), $"bytes={perDraw[^1]}");
        var first = cache.GetGraphicsPrograms(banks.Shader.Vertex, banks.Shader.Pixel, banks.Context.ShaderInterface,
            banks.Context, mappings, pixelActive, depthBound: false, depthAspectBound: false);
        var second = cache.GetGraphicsPrograms(banks.Shader.Vertex, banks.Shader.Pixel, banks.Context.ShaderInterface,
            banks.Context, mappings, pixelActive, depthBound: false, depthAspectBound: false);
        // Equal arrays are shared; a resolved pixel input is the draw's own, an inactive stage's is shared.
        Assert.Equal(!pixelActive, ReferenceEquals(first.PixelInput, second.PixelInput));
        Assert.NotSame(first.VertexInput, second.VertexInput);
        Assert.Same(first.PixelInput.InterpolatorSettings, second.PixelInput.InterpolatorSettings);
        Assert.Same(first.PixelInput.TargetOutputModes, second.PixelInput.TargetOutputModes);
        Assert.Same(first.PixelInput.TargetExportMappings, second.PixelInput.TargetExportMappings);
    }
}
