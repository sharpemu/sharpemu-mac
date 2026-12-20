// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using SharpEmu.HLE;

namespace SharpEmu.Libs.Acm;

public static class AcmExports
{
    private const int AcmBatchErrorBytes = 32;
    private static readonly ConcurrentDictionary<uint, byte> Contexts = new();
    private static int _nextContextHandle;
    private static int _nextBatchHandle;
    private static int _invalidReverbSpectrumReported;

    // SHARPEMU_ACM_FAST_REVERB=0 runs the convolution reverb as first ported (AcmConvReverbReference): same output,
    // scalar kernels, for comparing cost or ruling the optimised job out.
    private static readonly bool FastReverb = !string.Equals(
        Environment.GetEnvironmentVariable("SHARPEMU_ACM_FAST_REVERB"), "0", StringComparison.Ordinal);

    // SHARPEMU_ACM_REVERB_CACHE=0 reads and widens every history ring and filter on each reverb call instead of
    // keeping them widened between calls (AcmSpectrumCache); the output is the same either way.
    private static readonly bool ReverbCache = !string.Equals(
        Environment.GetEnvironmentVariable("SHARPEMU_ACM_REVERB_CACHE"), "0", StringComparison.Ordinal);

    private static readonly bool TraceEnabled = string.Equals(
        Environment.GetEnvironmentVariable("SHARPEMU_LOG_ACM"), "1", StringComparison.Ordinal);

    private static readonly ConcurrentDictionary<string, byte> TracedReverbShapes = new();

    [SysAbiExport(
        Nid = "ZIXln2K3XMk",
        ExportName = "sceAcmContextCreate",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmContextCreate(CpuContext ctx)
    {
        var outContextAddress = ctx[CpuRegister.Rdi];
        if (outContextAddress == 0)
        {
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT);
        }

        var handle = unchecked((uint)Interlocked.Increment(ref _nextContextHandle));
        Span<byte> handleBytes = stackalloc byte[sizeof(uint)];
        BinaryPrimitives.WriteUInt32LittleEndian(handleBytes, handle);
        if (!ctx.Memory.TryWrite(outContextAddress, handleBytes))
        {
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        Contexts[handle] = 0;
        Trace($"context_create context={handle}");
        return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);
    }

    [SysAbiExport(
        Nid = "jBgBjAj02R8",
        ExportName = "sceAcmContextDestroy",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmContextDestroy(CpuContext ctx)
    {
        var context = unchecked((uint)ctx[CpuRegister.Rdi]);
        Contexts.TryRemove(context, out _);
        Trace($"context_destroy context={context}");
        return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);
    }

    [SysAbiExport(
        Nid = "tW9W+CAG4FE",
        ExportName = "sceAcmBatchStartBuffer",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchStartBuffer(CpuContext ctx)
    {
        var context = unchecked((uint)ctx[CpuRegister.Rdi]);
        var commandsAddress = ctx[CpuRegister.Rsi];
        var commandsSize = ctx[CpuRegister.Rdx];
        var errorAddress = ctx[CpuRegister.Rcx];
        var batchAddress = ctx[CpuRegister.R8];

        if (!Contexts.ContainsKey(context) ||
            batchAddress == 0 ||
            (commandsSize != 0 && commandsAddress == 0))
        {
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT);
        }

        return CompleteBatchStart(ctx, context, 1, errorAddress, batchAddress);
    }

    [SysAbiExport(
        Nid = "8fe55ktlNVo",
        ExportName = "sceAcmBatchStartBuffers",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchStartBuffers(CpuContext ctx)
    {
        var context = unchecked((uint)ctx[CpuRegister.Rdi]);
        var infoCount = unchecked((uint)ctx[CpuRegister.Rsi]);
        var infoArrayAddress = ctx[CpuRegister.Rdx];
        var errorAddress = ctx[CpuRegister.Rcx];
        var batchAddress = ctx[CpuRegister.R8];

        if (!Contexts.ContainsKey(context) ||
            batchAddress == 0 ||
            (infoCount != 0 && infoArrayAddress == 0))
        {
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT);
        }

        return CompleteBatchStart(ctx, context, infoCount, errorAddress, batchAddress);
    }

    // DSP batch submission and synchronization. The emulator runs no ACM DSP
    // jobs (FFT/panner/reverb output stays silent), but Scream's workers trap
    // with int 0x41/0x42 asserts whenever a submission call reports failure,
    // so the whole batch surface must report success.
    [SysAbiExport(
        Nid = "WeZOIm8+8WI",
        ExportName = "sceAcmBatchInitialize",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchInitialize(CpuContext ctx) =>
        ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);

    [SysAbiExport(
        Nid = "Mk1xvQXIdkk",
        ExportName = "sceAcmBatchInitializeLite",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchInitializeLite(CpuContext ctx) =>
        ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);

    [SysAbiExport(
        Nid = "A5NXCXK5Gfc",
        ExportName = "sceAcmBatchStart",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchStart(CpuContext ctx) =>
        ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);

    [SysAbiExport(
        Nid = "S3BPrjCfZ90",
        ExportName = "sceAcmBatchStartMultiple",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchStartMultiple(CpuContext ctx) =>
        ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);

    [SysAbiExport(
        Nid = "uqDIauipRbo",
        ExportName = "sceAcmBatchProcess",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchProcess(CpuContext ctx) =>
        ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);

    [SysAbiExport(
        Nid = "RLN3gRlXJLE",
        ExportName = "sceAcmBatchWait",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchWait(CpuContext ctx)
    {
        // Only a started batch completes a wait. A title may wait on a batch it never started (FMOD's convolution
        // reverb waits on its "no batch" value before its first one) and reads the batch's outputs only when the
        // wait succeeds, so a success here would hand it output memory no job has written. Batches run when they
        // start and handles count up from 1, so every handle given out so far names a completed batch, and it stays
        // completed for a later wait or poll on it.
        var context = unchecked((uint)ctx[CpuRegister.Rdi]);
        var batch = unchecked((uint)ctx[CpuRegister.Rsi]);
        if (!Contexts.ContainsKey(context) || batch == 0 || batch > unchecked((uint)Volatile.Read(ref _nextBatchHandle)))
        {
            Trace($"batch_wait context={context} batch={batch} not-started");
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT);
        }

        return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);
    }

    [SysAbiExport(
        Nid = "r7z5YQFZo+U",
        ExportName = "sceAcmBatchJobNotification",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchJobNotification(CpuContext ctx) =>
        AdvanceBatchInfo(ctx, 32);

    // Sets the priority of the batch being built. No ACM DSP job runs here, so
    // there is no queue to order: the request succeeds and the batch is left
    // as built.
    [SysAbiExport(
        Nid = "GTfJ64qFCPw",
        ExportName = "sceAcmBatchJobPriority",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchJobPriority(CpuContext ctx)
    {
        Trace($"batch_job_priority info=0x{ctx[CpuRegister.Rdi]:X16} priority={unchecked((uint)ctx[CpuRegister.Rsi])}");
        return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);
    }

    [SysAbiExport(
        Nid = "u70oWo92SYQ",
        ExportName = "sceAcm_ConvReverb_SharedInput",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmConvReverbSharedInput(CpuContext ctx) =>
        ConvReverbSharedInput(ctx, FastReverb, ReverbCache ? AcmSpectrumCache.Shared : null);

    /// <summary>The export with the implementation chosen by the caller: the optimised job, or the reference.</summary>
    internal static int ConvReverbSharedInput(CpuContext ctx, bool fast) =>
        ConvReverbSharedInput(ctx, fast, ReverbCache ? AcmSpectrumCache.Shared : null);

    /// <summary>
    /// The export with the implementation chosen by the caller: the optimised job with or without the spectrum cache,
    /// or the reference.
    /// </summary>
    internal static int ConvReverbSharedInput(CpuContext ctx, bool fast, AcmSpectrumCache? cache)
    {
        var startTicks = AcmReverbStats.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        var startCpu = AcmReverbStats.Enabled ? AcmReverbStats.ThreadCpuNanoseconds() : 0;
        // rdi: batch info, rdx: input descriptor shared by every output, ecx: output count,
        // r8: impulse response descriptors, r9: output gains, stack arg 0: output descriptors.
        var inputAddress = ctx[CpuRegister.Rdx];
        var outputCount = unchecked((uint)ctx[CpuRegister.Rcx]);
        var impulseDescriptors = ctx[CpuRegister.R8];
        var gains = ctx[CpuRegister.R9];
        var outputDescriptors = ReadStackArg64(ctx, 0);
        if (TraceEnabled)
        {
            TraceReverbShape(ctx, inputAddress, outputCount, impulseDescriptors, gains, outputDescriptors);
        }

        var result = fast
            ? RunConvReverbSharedInput(ctx, inputAddress, outputCount, impulseDescriptors, gains, outputDescriptors, cache)
            : AcmConvReverbReference.Run(ctx, inputAddress, outputCount, impulseDescriptors, gains, outputDescriptors);
        if (AcmReverbStats.Enabled)
        {
            AcmReverbStats.Call(fast, startTicks, startCpu);
        }

        return result != OrbisGen2Result.ORBIS_GEN2_OK
            ? ctx.SetReturn(result)
            : AdvanceBatchInfo(ctx, 1024);
    }

    [SysAbiExport(
        Nid = "9nLbWmRDpa8",
        ExportName = "sceAcm_ConvReverb_SharedIr",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmConvReverbSharedIr(CpuContext ctx) =>
        AdvanceBatchInfo(ctx, 1024);

    [SysAbiExport(
        Nid = "KovqaFbmtsM",
        ExportName = "sceAcm_FFT",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmFft(CpuContext ctx) =>
        AdvanceBatchInfo(ctx, 256);

    [SysAbiExport(
        Nid = "DR-ZCmvVR9Q",
        ExportName = "sceAcm_IFFT",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmIfft(CpuContext ctx) =>
        AdvanceBatchInfo(ctx, 256);

    [SysAbiExport(
        Nid = "LA4RCNKnFjg",
        ExportName = "sceAcm_Panner",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmPanner(CpuContext ctx) =>
        AdvanceBatchInfo(ctx, 512);

    // The input descriptor owns the ring position and the number of valid history partitions for all its channels.
    // Each history entry points to its spectra and block metadata. Callers can rebuild that entry for every batch.
    private static OrbisGen2Result RunConvReverbSharedInput(
        CpuContext ctx,
        ulong inputAddress,
        uint outputCount,
        ulong impulseDescriptors,
        ulong gains,
        ulong outputDescriptors,
        AcmSpectrumCache? cache)
    {
        var scratch = t_convScratch ??= new ConvolutionScratch();
        try
        {
            return RunConvReverbSharedInput(
                ctx, inputAddress, outputCount, impulseDescriptors, gains, outputDescriptors, cache, scratch);
        }
        finally
        {
            // Cache entries stay locked for the whole job: its spectra are read until the last output is written.
            foreach (var entry in scratch.Held)
            {
                cache!.Release(entry);
            }

            scratch.Held.Clear();
            Array.Clear(scratch.HistoryEntries);
        }
    }

    private static OrbisGen2Result RunConvReverbSharedInput(
        CpuContext ctx,
        ulong inputAddress,
        uint outputCount,
        ulong impulseDescriptors,
        ulong gains,
        ulong outputDescriptors,
        AcmSpectrumCache? cache,
        ConvolutionScratch scratch)
    {
        Span<byte> input = stackalloc byte[0x28];
        if (inputAddress == 0 || outputCount == 0 || impulseDescriptors == 0 || outputDescriptors == 0)
        {
            return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!ctx.Memory.TryRead(inputAddress, input))
        {
            return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var blockSize = BinaryPrimitives.ReadUInt32LittleEndian(input);
        var partitions = BinaryPrimitives.ReadUInt32LittleEndian(input[4..]);
        var channels = BinaryPrimitives.ReadUInt32LittleEndian(input[8..]);
        var format = BinaryPrimitives.ReadUInt32LittleEndian(input[12..]);
        var currentBlock = BinaryPrimitives.ReadUInt32LittleEndian(input[0x10..]);
        var availableBlocks = BinaryPrimitives.ReadUInt32LittleEndian(input[0x14..]);
        var historyEntries = BinaryPrimitives.ReadUInt64LittleEndian(input[0x18..]);
        var inputBlocks = BinaryPrimitives.ReadUInt64LittleEndian(input[0x20..]);
        if (blockSize is < 16 or > 4096 || (blockSize & (blockSize - 1)) != 0 ||
            partitions is 0 or > 65536 || channels is 0 or > 64 ||
            (availableBlocks != 0 && currentBlock > partitions) || availableBlocks > partitions ||
            !AcmConvolution.IsSupportedFormat(format) || historyEntries == 0 || inputBlocks == 0)
        {
            return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var n = (int)blockSize;
        var spectrumBytes = n * AcmConvolution.BinBytes(format);
        var historyBytes = (ulong)partitions * (uint)spectrumBytes;
        if (historyBytes * channels > (ulong)Array.MaxLength)
        {
            return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var channelHistoryBytes = (int)historyBytes;
        var newestBlock = (availableBlocks == 0 || currentBlock == 0 ? partitions : currentBlock) - 1;
        var validBlocks = Math.Min(availableBlocks + 1, partitions);
        // A long impulse response moves megabytes per block, so the job reuses its working buffers on each thread.
        var histories = cache is not null ? Array.Empty<byte>() : ConvolutionScratch.Fit(ref scratch.Histories, (int)channels * channelHistoryBytes);
        var historyLayout = cache is not null
            ? ConvolutionScratch.Layout(ref scratch.HistoryLayout, (int)partitions, spectrumBytes)
            : default;
        var mixedBlocks = cache is not null
            ? MixedBlocks(ctx, outputCount, impulseDescriptors, validBlocks)
            : (int)validBlocks;
        var block = ConvolutionScratch.Fit(ref scratch.Block, n).AsSpan(0, n);
        var real = ConvolutionScratch.Fit(ref scratch.Real, n).AsSpan(0, n);
        var imaginary = ConvolutionScratch.Fit(ref scratch.Imaginary, n).AsSpan(0, n);

        // Record this block's spectrum as the newest history partition of each input channel.
        for (var channel = 0u; channel < channels; channel++)
        {
            if (!ctx.TryReadUInt64(historyEntries + (channel * sizeof(ulong)), out var entryAddress) ||
                !ctx.TryReadUInt64(inputBlocks + (channel * sizeof(ulong)), out var blockAddress) ||
                entryAddress == 0 || blockAddress == 0 ||
                !ctx.TryReadUInt64(entryAddress, out var historyBase))
            {
                return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            if (historyBase == 0 ||
                !ctx.Memory.TryRead(blockAddress, System.Runtime.InteropServices.MemoryMarshal.AsBytes(block)))
            {
                return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            if (AcmReverbStats.Enabled && AcmConvolution.IsZero(block))
            {
                AcmReverbStats.SilentInput();
            }

            AcmConvolution.ForwardBlock(block, real, imaginary);
            var entry = cache is not null
                ? cache.TryAcquire(
                    AcmSpectrumCache.Kind.History, historyBase, channelHistoryBytes, format)
                : null;
            if (entry is not null && Array.IndexOf(scratch.HistoryEntries, entry, 0, (int)channel) >= 0)
            {
                // Two channels name the same ring: each must see the ring as it was before its own write, as the
                // private copies do.
                cache!.Release(entry);
                entry = null;
            }

            if (entry is not null)
            {
                scratch.Held.Add(entry);
                scratch.HistoryEntries[channel] = entry;
                // Only the partitions some filter mixes are read, and not the newest, which this job writes.
                if (!cache!.RefreshRing(
                        ctx.Memory, entry, historyLayout, (int)((newestBlock + 1) % partitions), mixedBlocks - 1, out var hit))
                {
                    return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                AcmReverbStats.HistoryLookup(hit);
                var newestOffset = (int)newestBlock * spectrumBytes;
                var newest = entry.Raw.AsSpan(newestOffset, spectrumBytes);
                AcmConvolution.WriteBins(real, imaginary, format, newest);
                entry.UpdatePartition((int)newestBlock, newestOffset);
                if (!ctx.Memory.TryWrite(historyBase + (ulong)newestOffset, newest))
                {
                    // The next job's compare finds the guest bytes differ and reads them again.
                    return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                continue;
            }

            if (histories.Length < (int)channels * channelHistoryBytes)
            {
                // This ring's cache entry is busy with another job: work on a private copy.
                histories = ConvolutionScratch.Fit(ref scratch.Histories, (int)channels * channelHistoryBytes);
            }

            var history = histories.AsSpan((int)channel * channelHistoryBytes, channelHistoryBytes);
            if (!ctx.Memory.TryRead(historyBase, history))
            {
                return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            var newestSpectrum = history.Slice((int)newestBlock * spectrumBytes, spectrumBytes);
            AcmConvolution.WriteBins(real, imaginary, format, newestSpectrum);
            if (!ctx.Memory.TryWrite(historyBase + (newestBlock * (ulong)spectrumBytes), newestSpectrum))
            {
                return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        Span<byte> impulse = stackalloc byte[0x20];
        Span<byte> output = stackalloc byte[0x18];
        Span<byte> impulseEntry = stackalloc byte[0x10];
        Span<byte> gainBytes = stackalloc byte[sizeof(float)];
        var accumulator = ConvolutionScratch.Fit(ref scratch.Accumulator, n * 2).AsSpan(0, n * 2);
        var samples = ConvolutionScratch.Fit(ref scratch.Samples, n * 2).AsSpan(0, n * 2);
        var tail = ConvolutionScratch.Fit(ref scratch.Tail, n).AsSpan(0, n);
        var widened = 0UL;
        for (var index = 0u; index < Math.Min(outputCount, 64u); index++)
        {
            if (!ctx.TryReadUInt64(impulseDescriptors + (index * sizeof(ulong)), out var impulseAddress) ||
                !ctx.TryReadUInt64(outputDescriptors + (index * sizeof(ulong)), out var outputAddress) ||
                impulseAddress == 0 || outputAddress == 0 ||
                !ctx.Memory.TryRead(impulseAddress, impulse) ||
                !ctx.Memory.TryRead(outputAddress, output))
            {
                return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            var gain = 1f;
            if (gains != 0)
            {
                if (!ctx.Memory.TryRead(gains + (index * sizeof(float)), gainBytes))
                {
                    return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                gain = BinaryPrimitives.ReadSingleLittleEndian(gainBytes);
            }

            var impulsePartitions = BinaryPrimitives.ReadUInt32LittleEndian(impulse[4..]);
            var impulseChannels = BinaryPrimitives.ReadUInt32LittleEndian(impulse[8..]);
            var impulseFormat = BinaryPrimitives.ReadUInt32LittleEndian(impulse[12..]);
            var impulseGains = BinaryPrimitives.ReadUInt64LittleEndian(impulse[0x10..]);
            var impulseEntries = BinaryPrimitives.ReadUInt64LittleEndian(impulse[0x18..]);
            var outputChannels = BinaryPrimitives.ReadUInt32LittleEndian(output[4..]);
            var tails = BinaryPrimitives.ReadUInt64LittleEndian(output[8..]);
            var outputs = BinaryPrimitives.ReadUInt64LittleEndian(output[0x10..]);
            if (BinaryPrimitives.ReadUInt32LittleEndian(impulse) != blockSize ||
                BinaryPrimitives.ReadUInt32LittleEndian(output) != blockSize ||
                impulsePartitions == 0 || impulseChannels is 0 or > 64 ||
                (impulseChannels != channels && impulseChannels != 1 && channels != 1) ||
                !AcmConvolution.IsSupportedFormat(impulseFormat) || impulseEntries == 0 ||
                outputChannels != Math.Max(channels, impulseChannels) || tails == 0 || outputs == 0)
            {
                return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
            }

            var impulseBinBytes = AcmConvolution.BinBytes(impulseFormat);
            var partitionsToMix = (int)Math.Min(impulsePartitions, validBlocks);
            var partitionGains = ConvolutionScratch.Fit(ref scratch.PartitionGains, partitionsToMix)
                .AsSpan(0, partitionsToMix);
            if (impulseGains == 0)
            {
                partitionGains.Fill(1f);
            }
            else if (!ctx.Memory.TryRead(
                         impulseGains, System.Runtime.InteropServices.MemoryMarshal.AsBytes(partitionGains)))
            {
                return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            var partitionBytes = ConvolutionScratch.Fit(ref scratch.PartitionBytes, partitionsToMix)
                .AsSpan(0, partitionsToMix);
            var sizeRecords = ConvolutionScratch.Fit(ref scratch.PartitionSizeRecords, partitionsToMix * sizeof(uint))
                .AsSpan(0, partitionsToMix * sizeof(uint));
            for (var channel = 0u; channel < outputChannels; channel++)
            {
                // A mono input or filter is shared across the other side's channels.
                var inputChannel = channels == 1 ? 0u : channel;
                var impulseChannel = impulseChannels == 1 ? 0u : channel;
                if (!ctx.TryReadUInt64(impulseEntries + (impulseChannel * sizeof(ulong)), out var impulseEntryAddress) ||
                    impulseEntryAddress == 0 ||
                    !ctx.Memory.TryRead(impulseEntryAddress, impulseEntry) ||
                    !ctx.TryReadUInt64(tails + (channel * sizeof(ulong)), out var tailAddress) ||
                    !ctx.TryReadUInt64(outputs + (channel * sizeof(ulong)), out var outputBlock) ||
                    tailAddress == 0 || outputBlock == 0 ||
                    !ctx.Memory.TryRead(tailAddress, System.Runtime.InteropServices.MemoryMarshal.AsBytes(tail)))
                {
                    return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                var impulseBase = BinaryPrimitives.ReadUInt64LittleEndian(impulseEntry);
                var partitionSizes = BinaryPrimitives.ReadUInt64LittleEndian(impulseEntry[8..]);
                if (impulseBase == 0 || (partitionSizes != 0 && !ctx.Memory.TryRead(partitionSizes, sizeRecords)))
                {
                    return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                var filterByteCount = 0L;
                for (var partition = 0; partition < partitionsToMix; partition++)
                {
                    partitionBytes[partition] = partitionSizes == 0
                        ? n * impulseBinBytes
                        : BinaryPrimitives.ReadUInt16LittleEndian(sizeRecords[(partition * sizeof(uint))..]);
                    if (partitionBytes[partition] % impulseBinBytes != 0 ||
                        partitionBytes[partition] > n * impulseBinBytes)
                    {
                        return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
                    }

                    filterByteCount += partitionBytes[partition];
                }

                if (filterByteCount > Array.MaxLength)
                {
                    return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
                }

                var filterEntry = cache is not null && filterByteCount > 0
                    ? cache.TryAcquire(
                        AcmSpectrumCache.Kind.Filter, impulseBase, (int)filterByteCount, impulseFormat)
                    : null;
                ReadOnlySpan<byte> filterBytes;
                var filterFormat = impulseFormat;
                if (filterEntry is not null)
                {
                    scratch.Held.Add(filterEntry);
                    if (!cache!.Refresh(ctx.Memory, filterEntry, partitionBytes, out var filterHit))
                    {
                        return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                    }

                    AcmReverbStats.FilterLookup(filterHit);
                    // The guest bytes, for a mix without a cached history; the planar mix reads the widened values.
                    filterBytes = filterEntry.Raw;
                }
                else
                {
                    var bytes = ConvolutionScratch.Fit(ref scratch.Impulse, (int)filterByteCount)
                        .AsSpan(0, (int)filterByteCount);
                    if (!ctx.Memory.TryRead(impulseBase, bytes))
                    {
                        return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                    }

                    filterBytes = bytes;
                }

                accumulator.Clear();
                // Known to hold no -0 (it starts as +0 everywhere); null when a mix may have changed that.
                bool? accumulatorHasNegativeZero = false;
                var historyEntry = scratch.HistoryEntries[inputChannel];
                // Both spectra cached: mix the widened, split values. Otherwise the guest bytes (a cached ring's raw
                // bytes hold every partition this job mixes, checked or written this call).
                var planar = historyEntry is not null && filterEntry is not null;
                var accumulatorReal = accumulator[..n];
                var accumulatorImaginary = accumulator[n..];
                var history = historyEntry is not null
                    ? historyEntry.Raw.AsSpan()
                    : histories.AsSpan((int)inputChannel * channelHistoryBytes, channelHistoryBytes);
                var historyFormat = format;
                if (!planar && format == AcmConvolution.FormatHalf &&
                    (outputChannels > channels || outputCount > 1))
                {
                    // Several filters read this input channel's history: widen it to floats once (exactly) instead
                    // of converting every half again in each multiply-accumulate.
                    var wide = ConvolutionScratch.Fit(ref scratch.WideHistories, (int)channels * channelHistoryBytes / 2);
                    var wideHistory = MemoryMarshal.AsBytes(
                        wide.AsSpan((int)inputChannel * channelHistoryBytes / 2, channelHistoryBytes / 2));
                    if (historyEntry is not null)
                    {
                        // Contended filter beside a cached ring: widen from the ring's bytes, every time.
                        AcmConvolution.HalfToSingle(history, MemoryMarshal.Cast<byte, float>(wideHistory));
                    }
                    else if ((widened & (1UL << (int)inputChannel)) == 0)
                    {
                        AcmConvolution.HalfToSingle(history, MemoryMarshal.Cast<byte, float>(wideHistory));
                        widened |= 1UL << (int)inputChannel;
                    }

                    history = wideHistory;
                    historyFormat = AcmConvolution.FormatFloat;
                }

                var historyBinBytes = AcmConvolution.BinBytes(historyFormat);
                var historySpectrumBytes = n * historyBinBytes;
                var filterBinBytes = AcmConvolution.BinBytes(filterFormat);
                var filterOffset = 0;
                for (var partition = 0; partition < partitionsToMix; partition++)
                {
                    // In guest bytes: bins * impulseBinBytes. The cached filter holds the same bins as singles.
                    var bins = partitionBytes[partition] / impulseBinBytes;
                    var filter = filterBytes.Slice(filterOffset, bins * filterBinBytes);
                    filterOffset += filter.Length;
                    var partitionGain = partitionGains[partition];
                    var finite = filterEntry is not null
                        ? filterEntry.Finite[partition]
                        : partitionGain == 0 || AcmConvolution.IsFiniteSpectrum(filter, impulseFormat);
                    if (!float.IsFinite(partitionGain) || (partitionGain != 0 && !finite))
                    {
                        // Keep the valid prefix of the filter. Data beyond a malformed partition cannot be
                        // trusted, and a NaN in the accumulator would also persist in the next block's tail.
                        if (ClaimInvalidSpectrumReport())
                        {
                            Console.Error.WriteLine(
                                $"[LOADER][WARN] ACM reverb filter 0x{impulseAddress:X16}, channel {impulseChannel}, " +
                                $"partition {partition + 1}/{impulsePartitions} has a non-finite gain or coefficients. " +
                                "Using the preceding partitions.");
                        }

                        break;
                    }

                    if (partitionGain == 0 || filter.IsEmpty)
                    {
                        continue;
                    }

                    var slot = (int)((newestBlock + (uint)partition) % partitions);
                    if (planar)
                    {
                        if (historyEntry!.Zero[slot] &&
                            CanSkipZeroHistory(partitionGain, filterEntry!.MaxMagnitude[partition], accumulator,
                                ref accumulatorHasNegativeZero))
                        {
                            cache!.CountZeroPartitionSkipped();
                            continue;
                        }

                        AcmConvolution.MultiplyAccumulatePlanar(
                            historyEntry.Real(slot, bins),
                            historyEntry.Imaginary(slot, bins),
                            filterEntry!.Real(partition, bins),
                            filterEntry.Imaginary(partition, bins),
                            partitionGain,
                            accumulatorReal[..bins],
                            accumulatorImaginary[..bins]);
                        accumulatorHasNegativeZero = null;
                        AcmReverbStats.Mixed();
                        continue;
                    }

                    AcmConvolution.MultiplyAccumulate(
                        history.Slice(slot * historySpectrumBytes, bins * historyBinBytes),
                        historyFormat,
                        filter,
                        filterFormat,
                        partitionGain,
                        accumulator[..(bins * 2)]);
                    accumulatorHasNegativeZero = null;
                    AcmReverbStats.Mixed();
                }

                if (planar)
                {
                    AcmConvolution.InverseBlockPlanar(accumulatorReal, accumulatorImaginary, samples);
                }
                else
                {
                    AcmConvolution.InverseBlock(accumulator, samples);
                }

                ScaleAndOverlap(gain, samples, block, tail);

                if (!ctx.Memory.TryWrite(outputBlock, System.Runtime.InteropServices.MemoryMarshal.AsBytes(block)) ||
                    !ctx.Memory.TryWrite(tailAddress, System.Runtime.InteropServices.MemoryMarshal.AsBytes(tail)))
                {
                    return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }
            }
        }

        BinaryPrimitives.WriteUInt32LittleEndian(input[0x10..], newestBlock);
        BinaryPrimitives.WriteUInt32LittleEndian(input[0x14..], validBlocks);
        return ctx.Memory.TryWrite(inputAddress + 0x10, input[0x10..0x18])
            ? OrbisGen2Result.ORBIS_GEN2_OK
            : OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
    }

    /// <summary>
    /// How many history partitions, newest first, the job's filters mix: the most partitions of any filter, at most
    /// the valid blocks. A descriptor that cannot be read counts as all of them (the job then reports it).
    /// </summary>
    private static int MixedBlocks(CpuContext ctx, uint outputCount, ulong impulseDescriptors, uint validBlocks)
    {
        var mixed = 1u;
        for (var index = 0u; index < Math.Min(outputCount, 64u); index++)
        {
            if (!ctx.TryReadUInt64(impulseDescriptors + (index * sizeof(ulong)), out var impulseAddress) ||
                !ctx.TryReadUInt32(impulseAddress + 4, out var impulsePartitions))
            {
                return (int)validBlocks;
            }

            mixed = Math.Max(mixed, Math.Min(impulsePartitions, validBlocks));
        }

        return (int)mixed;
    }

    /// <summary>
    /// Whether mixing a history partition of zeros would leave the accumulator bit for bit as it is, so the mix can be
    /// skipped. Each product is then x * (gain * h) with x = +-0 and gain * h finite (the filter partition is finite
    /// and the bound keeps the scaled value from overflowing), so it is +-0, and so is each bin's sum of two products.
    /// Adding +-0 leaves every accumulator value unchanged except -0, which +0 turns into +0; the accumulator starts as
    /// +0 and only reaches -0 through a negative result flushed to zero, which the scan finds.
    /// </summary>
    internal static bool CanSkipZeroHistory(
        float partitionGain, float filterMagnitude, ReadOnlySpan<float> accumulator, ref bool? hasNegativeZero)
    {
        if (!((double)Math.Abs(partitionGain) * filterMagnitude < float.MaxValue / 2.0))
        {
            return false;
        }

        hasNegativeZero ??= AcmConvolution.ContainsNegativeZero(accumulator);
        return hasNegativeZero == false;
    }

    // block = gain * samples[..n] + tail; tail = gain * samples[n..], element by element.
    private static void ScaleAndOverlap(float gain, ReadOnlySpan<float> samples, Span<float> block, Span<float> tail)
    {
        var n = block.Length;
        var i = 0;
        if (Vector128.IsHardwareAccelerated)
        {
            var gains = Vector128.Create(gain);
            for (; i <= n - Vector128<float>.Count; i += Vector128<float>.Count)
            {
                var current = Vector128.Create(samples.Slice(i, Vector128<float>.Count));
                var next = Vector128.Create(samples.Slice(n + i, Vector128<float>.Count));
                ((gains * current) + Vector128.Create(tail.Slice(i, Vector128<float>.Count)))
                    .CopyTo(block.Slice(i, Vector128<float>.Count));
                (gains * next).CopyTo(tail.Slice(i, Vector128<float>.Count));
            }
        }

        for (; i < n; i++)
        {
            block[i] = (gain * samples[i]) + tail[i];
            tail[i] = gain * samples[n + i];
        }
    }

    // SHARPEMU_LOG_ACM=1: each distinct job shape once, with the thread that first ran it. Best effort: a field that
    // cannot be read shows as '?', and the job itself still validates everything.
    private static void TraceReverbShape(
        CpuContext ctx, ulong inputAddress, uint outputCount, ulong impulseDescriptors, ulong gains, ulong outputDescriptors)
    {
        Span<byte> input = stackalloc byte[0x10];
        Span<byte> impulse = stackalloc byte[0x20];
        Span<byte> impulseEntry = stackalloc byte[0x10];
        var shape = new System.Text.StringBuilder();
        if (inputAddress == 0 || !ctx.Memory.TryRead(inputAddress, input))
        {
            shape.Append("input=?");
        }
        else
        {
            shape.Append($"block={BinaryPrimitives.ReadUInt32LittleEndian(input)} " +
                $"partitions={BinaryPrimitives.ReadUInt32LittleEndian(input[4..])} " +
                $"channels={BinaryPrimitives.ReadUInt32LittleEndian(input[8..])} " +
                $"format={BinaryPrimitives.ReadUInt32LittleEndian(input[12..])}");
        }

        shape.Append($" outputs={outputCount} output_gains={(gains != 0 ? "table" : "none")}");
        for (var index = 0u; index < Math.Min(outputCount, 64u); index++)
        {
            if (impulseDescriptors == 0 ||
                !ctx.TryReadUInt64(impulseDescriptors + (index * sizeof(ulong)), out var impulseAddress) ||
                impulseAddress == 0 || !ctx.Memory.TryRead(impulseAddress, impulse))
            {
                shape.Append($" [{index}: ?]");
                continue;
            }

            var entries = BinaryPrimitives.ReadUInt64LittleEndian(impulse[0x18..]);
            var sizes = entries != 0 && ctx.TryReadUInt64(entries, out var entryAddress) && entryAddress != 0 &&
                ctx.Memory.TryRead(entryAddress, impulseEntry)
                    ? BinaryPrimitives.ReadUInt64LittleEndian(impulseEntry[8..]) != 0 ? "packed" : "full"
                    : "?";
            shape.Append($" [{index}: partitions={BinaryPrimitives.ReadUInt32LittleEndian(impulse[4..])} " +
                $"channels={BinaryPrimitives.ReadUInt32LittleEndian(impulse[8..])} " +
                $"format={BinaryPrimitives.ReadUInt32LittleEndian(impulse[12..])} " +
                $"partition_gains={(BinaryPrimitives.ReadUInt64LittleEndian(impulse[0x10..]) != 0 ? "table" : "none")} " +
                $"sizes={sizes}]");
        }

        var key = shape.ToString();
        if (TracedReverbShapes.Count < 256 && TracedReverbShapes.TryAdd(key, 0))
        {
            Trace($"conv_reverb_shape thread={Environment.CurrentManagedThreadId}:{Thread.CurrentThread.Name ?? "?"} " +
                $"fast={(FastReverb ? 1 : 0)} {key}");
        }
    }

    internal static bool ClaimInvalidSpectrumReport() =>
        Interlocked.Exchange(ref _invalidReverbSpectrumReported, 1) == 0;

    [ThreadStatic]
    private static ConvolutionScratch? t_convScratch;

    private sealed class ConvolutionScratch
    {
        public byte[] Histories = [];
        public byte[] Impulse = [];
        public float[] Block = [];
        public float[] Real = [];
        public float[] Imaginary = [];
        public float[] Accumulator = [];
        public float[] PartitionGains = [];
        public int[] PartitionBytes = [];
        public byte[] PartitionSizeRecords = [];
        public float[] Samples = [];
        public float[] Tail = [];
        public float[] WideHistories = [];
        public int[] HistoryLayout = [];
        public readonly List<AcmSpectrumCache.Entry> Held = [];
        public readonly AcmSpectrumCache.Entry?[] HistoryEntries = new AcmSpectrumCache.Entry?[64];

        /// <summary>A history ring's partition sizes: <paramref name="partitions"/> spectra of the same size.</summary>
        public static ReadOnlySpan<int> Layout(ref int[] buffer, int partitions, int spectrumBytes)
        {
            if (buffer.Length != partitions || (partitions > 0 && buffer[0] != spectrumBytes))
            {
                buffer = new int[partitions];
                buffer.AsSpan().Fill(spectrumBytes);
            }

            return buffer;
        }

        public static T[] Fit<T>(ref T[] buffer, int length)
        {
            if (buffer.Length < length)
            {
                buffer = new T[length];
            }

            return buffer;
        }
    }

    internal static void ResetForTests()
    {
        Contexts.Clear();
        AcmSpectrumCache.Shared.Clear();
        Interlocked.Exchange(ref _nextContextHandle, 0);
        Interlocked.Exchange(ref _nextBatchHandle, 0);
    }

    private static int CompleteBatchStart(
        CpuContext ctx,
        uint context,
        uint infoCount,
        ulong errorAddress,
        ulong batchAddress)
    {
        if (errorAddress != 0)
        {
            Span<byte> error = stackalloc byte[AcmBatchErrorBytes];
            error.Clear();
            if (!ctx.Memory.TryWrite(errorAddress, error))
            {
                return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            }
        }

        var batch = unchecked((uint)Interlocked.Increment(ref _nextBatchHandle));
        Span<byte> batchBytes = stackalloc byte[sizeof(uint)];
        BinaryPrimitives.WriteUInt32LittleEndian(batchBytes, batch);
        if (!ctx.Memory.TryWrite(batchAddress, batchBytes))
        {
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        Trace($"batch_start context={context} count={infoCount} batch={batch}");
        return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);
    }

    private static int AdvanceBatchInfo(CpuContext ctx, ulong byteCount)
    {
        var infoAddress = ctx[CpuRegister.Rdi];
        if (infoAddress == 0)
        {
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);
        }

        Span<byte> info = stackalloc byte[24];
        if (!ctx.Memory.TryRead(infoAddress, info))
        {
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        var buffer = BinaryPrimitives.ReadUInt64LittleEndian(info);
        var offset = BinaryPrimitives.ReadUInt64LittleEndian(info[8..]);
        var size = BinaryPrimitives.ReadUInt64LittleEndian(info[16..]);
        if (buffer != 0 && size != 0)
        {
            var nextOffset = offset > ulong.MaxValue - byteCount
                ? ulong.MaxValue
                : offset + byteCount;
            BinaryPrimitives.WriteUInt64LittleEndian(info[8..], Math.Min(size, nextOffset));
            if (!ctx.Memory.TryWrite(infoAddress, info))
            {
                return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            }
        }

        return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);
    }

    private static ulong ReadStackArg64(CpuContext ctx, int index)
    {
        var address = ctx[CpuRegister.Rsp] + sizeof(ulong) + ((ulong)index * sizeof(ulong));
        return ctx.TryReadUInt64(address, out var value) ? value : 0;
    }

    private static void Trace(string message)
    {
        if (TraceEnabled)
        {
            Console.Error.WriteLine($"[LOADER][TRACE] acm.{message}");
        }
    }
}
