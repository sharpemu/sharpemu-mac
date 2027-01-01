// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Where sample 0 lies in the pixel (PixelSampleZero), as state of the draw. A checkerboard renderer moves the sample a quarter
/// pixel to the other side every frame. With the offset written into the program, each pixel program that reads at the sample was
/// two, in sources of up to 1.2 MB that differ in one line, and an object coming into view held up two frames in a row: in a
/// first walk through an area 363 of 1,693 pixel programs were such second copies. The numbers and what is done with them are
/// the same; only their way into the shader differs.
/// SHARPEMU_METAL_V2_SAMPLE_LOCATIONS_PER_DRAW=0 writes them into the programs again.
/// </summary>
internal sealed unsafe partial class MetalRenderHost
{
    internal static readonly bool SampleLocationsPerDrawDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_SAMPLE_LOCATIONS_PER_DRAW") != "0";

    /// <summary>Per host, so tests can draw both forms in one process.</summary>
    internal bool SampleLocationsPerDraw { get; set; } = SampleLocationsPerDrawDefault;

    bool IRenderHost.TakesSampleLocationsPerDraw => SampleLocationsPerDraw;

    // The block a fragment function with Gen5MslShader.ReadsSampleOffsets reads. The encoder keeps it until the locations move.
    private void BindSampleOffsets(uint locations)
    {
        var block = stackalloc float[8];
        for (var quad = 0; quad < 4; quad++)
        {
            (block[quad * 2], block[(quad * 2) + 1]) = PixelSampleZero.Offset(locations, quad & 1, quad >> 1);
        }

        _renderEncoder.SetBytes(MetalStage.Fragment, (nint)block, Gen5MslTranslator.SampleOffsetsByteSize,
            Gen5MslTranslator.SampleOffsetsBufferIndex);
        _boundSampleLocations = locations;
    }
}
