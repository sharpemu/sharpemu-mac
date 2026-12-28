// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

// The primitive index of the ObjPrimID write on mesh pipelines (Gen5MslPrimitiveId): the mesh function writes it. (A
// rectangle list's pixel function halves its triangles' index instead: RequireRemappedPixelFunction.)
internal sealed partial class MetalRenderHost
{
    private static long _geometryPrimitiveIdPipelines;

    /// <summary>Mesh pipelines whose pixel program reads the primitive index behind a GS half or an amplified point: the
    /// index is that of the input primitive, whatever number of primitives the program made of it.</summary>
    internal static long GeometryPrimitiveIdPipelines => Interlocked.Read(ref _geometryPrimitiveIdPipelines);

    private sealed record PrimitiveIdForm(nint Library, nint Function, UInt128 ArchiveKey, UInt128 SourceKey);

    private static bool UsesPrimitiveIdForm(Gen5MslMeshInfo? mesh, MetalShaderModule? pixelModule)
    {
        return mesh is not null && pixelModule is not null && ReadsPrimitiveId(pixelModule);
    }

    private static bool ReadsPrimitiveId(MetalShaderModule pixelModule)
    {
        lock (pixelModule)
        {
            return pixelModule.ReadsPrimitiveId ??= Gen5MslPrimitiveId.IsRead(pixelModule.Compiled.AcquireShader());
        }
    }

    // As RequireRectangleForm makes the rectangle-list form.
    private PrimitiveIdForm RequirePrimitiveIdForm(MetalShaderModule module, Gen5MslMeshInfo mesh)
    {
        if (mesh.HasGeometryHalf || mesh.Amplified)
        {
            Interlocked.Increment(ref _geometryPrimitiveIdPipelines);
            MetalV2Diagnostics.WarnOnce(
                "geometry-primitive-id",
                $"A pixel program writes the primitive index behind a geometry program (vs=0x{module.Hash:X16}): it is the " +
                "index of the input primitive (counted in geometry_primitive_id_pipelines).");
        }

        lock (module)
        {
            if (module.PrimitiveIdForm is { } existing)
            {
                return existing;
            }

            var shader = module.Compiled.AcquireShader();
            var library = CompileLibrary(
                Gen5MslPrimitiveId.BuildMeshSource(shader), module.Hash, usesPerVertexInputs: false, prewarmable: true,
                out var archiveKey, out var sourceKey, out _);
            var function = NewTranslatedFunction(library, shader.EntryPoint, null, BufferWordConstantsOf(shader), [], out var error);
            if (function == 0)
            {
                ReleaseLibrary(library);
                throw Fatal(
                    $"The primitive-id MSL library has no entry point: entry={shader.EntryPoint} hash=0x{module.Hash:X16}" +
                    (error != 0 ? $" {MetalNative.DescribeError(error)}." : "."));
            }

            return module.PrimitiveIdForm = new PrimitiveIdForm(library, function, archiveKey, sourceKey);
        }
    }

    private void ReleasePrimitiveIdForm(MetalShaderModule module)
    {
        if (module.PrimitiveIdForm is not { } form)
        {
            return;
        }

        MetalNative.SendVoid(form.Function, SelRelease);
        ReleaseLibrary(form.Library);
        module.PrimitiveIdForm = null;
    }
}
