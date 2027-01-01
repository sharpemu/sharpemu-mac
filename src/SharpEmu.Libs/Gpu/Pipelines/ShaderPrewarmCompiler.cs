// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Pipelines;

/// <summary>Where a recorded compute program's translation is, for a caller that keeps it or already has it.</summary>
public sealed class PrewarmTranslation
{
    /// <summary>The translation's key in the translations folder; null when it has none (the cache is off, a linked record).</summary>
    public string? Key { get; internal set; }

    /// <summary>
    /// Ends at the key when the folder has the translation: the program is only decoded and planned (for
    /// <see cref="ShaderPrewarmList.Prepared"/>), and the compiled shader comes back null.
    /// </summary>
    public bool PlanOnly { get; init; }
}

/// <summary>Compiles a recorded shader through the same shared resource plan as live submissions.</summary>
public static class ShaderPrewarmCompiler
{
    public static bool TryCompilePrewarm(ComputePrewarmRecord record, ShaderCodeCapture code, IGuestGpuBackend compiler,
        bool sharedInt64Atomics, bool execGuardElision, bool signedZeroInfNanPreserve, out IGuestCompiledShader? compiled, out BindingLayout? layout, out string error,
        bool hostWave64Supported = false, bool hostComputeSubgroup32 = false, bool imageInt64Atomics = false, bool tableBlocks = false,
        Func<ulong, IShaderFrontend?>? frontendOf = null, bool runtimeImageSwizzles = false,
        StableImageDescriptorLimits stableImageLimits = default, bool bindlessHeap = false,
        bool nonUniformSampledImageIndexing = false,
        // As the live request carries them (IShaderPipelineHost): every request field is part of the translation cache key,
        // so a prewarmed program built under other values misses the live one's translation.
        uint maxComputeSharedMemoryBytes = ShaderCompileRequest.OfflineComputeSharedMemoryBytes, bool subgroupVotesAsBallots = false,
        bool roundingModeRteFloat32 = false,
        // Where the session takes the decoded program and its plan from at first use (ShaderPrewarmList.Prepared).
        PreparedComputePrograms? prepared = null, PrewarmTranslation? translation = null) =>
        ShaderProgramCache.TryCompilePrewarm(record, code, compiler, sharedInt64Atomics, execGuardElision, signedZeroInfNanPreserve, out compiled, out layout, out error,
            hostWave64Supported, hostComputeSubgroup32, imageInt64Atomics, bindlessHeap: bindlessHeap, stableImageLimits: stableImageLimits,
            tableBlocks: tableBlocks, frontendOf: frontendOf, runtimeImageSwizzles: runtimeImageSwizzles,
            nonUniformSampledImageIndexing: nonUniformSampledImageIndexing, maxComputeSharedMemoryBytes: maxComputeSharedMemoryBytes,
            subgroupVotesAsBallots: subgroupVotesAsBallots, roundingModeRteFloat32: roundingModeRteFloat32, prepared: prepared,
            translation: translation);

    /// <summary>
    /// Translates a recorded graphics program through the shared plan, layout and request builders
    /// of live draws, over the recorded guest code; the backend turns the request into a module.
    /// </summary>
    public static bool TryCompileGraphicsPrewarm(in GraphicsPrewarmList.Item item, IGuestGpuBackend compiler,
        out IGuestCompiledShader? compiled, out string error) =>
        TryCompileGraphicsPrewarm(item, compiler, null, out compiled, out error, out _);

    /// <summary>Makes a decoded record's program one that reads sample 0's location as draw state.</summary>
    public static void TakeSampleLocationsPerDraw(ShaderCorpusRecord record)
    {
        if (record.Options is { } options)
        {
            options.PixelSampleZeroState = PixelSampleZero.WithLocationsPerDraw(options.PixelSampleZeroState);
        }
    }

    // How a storage image table may be indexed is not part of the budget a graphics record is planned under: it only
    // picks the translator's form, so a record made before the host answered it is current and is translated with it. How
    // compute samplers bind does not touch a graphics program.
    private static StableImageDescriptorLimits Budget(StableImageDescriptorLimits limits) =>
        limits with { DynamicStorageImageIndexing = false, NonUniformStorageImageIndexing = false, IndependentComputeSamplers = false };

    /// <summary>
    /// As above; with <paramref name="imageLimits"/> (the stable image budget the host answers now), a record whose
    /// session answered another budget is not translated (<paramref name="stale"/>): its specialization follows the
    /// other image binding policy, which this host's sessions no longer ask for. A record whose specialization the plan
    /// refuses for its image binding policy under the same budget is stale too (an admission rule that changed).
    /// <paramref name="bindlessHeap"/> is what the live host answers (IShaderPipelineHost.SupportsBindlessHeap): the list
    /// does not keep it, and a program planned without the heap is another one than the draw asks for.
    /// <paramref name="sampleLocationsPerDraw"/> is IRenderHost.TakesSampleLocationsPerDraw: a record of a session that baked
    /// the locations in gives the one program the draws ask for now.
    /// </summary>
    public static bool TryCompileGraphicsPrewarm(in GraphicsPrewarmList.Item item, IGuestGpuBackend compiler,
        StableImageDescriptorLimits? imageLimits, out IGuestCompiledShader? compiled, out string error, out bool stale,
        bool bindlessHeap = false, bool sampleLocationsPerDraw = false)
    {
        compiled = null;
        stale = false;
        try
        {
            var record = GraphicsPrewarmList.Decode(item);
            if (imageLimits is { } limits)
            {
                if (Budget(record.Host.GraphicsImageLimits) != Budget(limits) || Budget(record.Host.ComputeImageLimits) != Budget(limits))
                {
                    stale = true;
                    error = $"recorded under another stable image budget ({record.Host.GraphicsImageLimits}, now {limits})";
                    return false;
                }

                record = record with { Host = record.Host with { ComputeImageLimits = limits, GraphicsImageLimits = limits } };
            }

            record = record with { Host = record.Host with { BindlessHeap = bindlessHeap } };
            if (sampleLocationsPerDraw)
            {
                TakeSampleLocationsPerDraw(record);
            }

            if (!ShaderCorpus.TryBuildRequest(record, out var request, out error))
            {
                // Same budget, but the plan's admission (StableImageDescriptorLimits.Fits) decides the other policy now:
                // stale as well, as the compute prewarm counts it (MetalShaderPrewarm.NoteComputeRefusal).
                stale = error == ResourceMaterializer.ImageBindingPolicyMismatch;
                return false;
            }

            if (request is null)
            {
                error = "the record has no specialization";
                return false;
            }

            return compiler.TryCompileProgram(request, out compiled, out error) && compiled is not null;
        }
        catch (Exception exception)
        {
            error = exception.Message;
            return false;
        }
    }
}
