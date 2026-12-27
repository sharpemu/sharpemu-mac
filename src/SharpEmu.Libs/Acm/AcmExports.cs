// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;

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

    // SHARPEMU_ACM_REVERB_SHARED_MIX=0 mixes each filter channel on its own even when several read one cached history
    // ring; with it on (the default) they are mixed in one pass that loads each history partition once.
    // SHARPEMU_ACM_REVERB_ZERO_FFT=0 transforms every block, including blocks of +0 (silent input, or a channel that
    // mixed nothing), whose transforms are +0 by construction. Output is bit-identical either way.
    internal static readonly ReverbPaths DefaultReverbPaths = new(
        SharedMix: !string.Equals(
            Environment.GetEnvironmentVariable("SHARPEMU_ACM_REVERB_SHARED_MIX"), "0", StringComparison.Ordinal),
        ZeroFft: !string.Equals(
            Environment.GetEnvironmentVariable("SHARPEMU_ACM_REVERB_ZERO_FFT"), "0", StringComparison.Ordinal));

    /// <summary>
    /// The optional exact shortcuts of the optimised reverb (each has an off-switch), and over how many jobs the check of
    /// its cached spectra is spread (<see cref="AcmSpectrumCache.StillHolds"/>; 1 is exact).
    /// </summary>
    internal readonly record struct ReverbPaths(bool SharedMix, bool ZeroFft, int CheckBlocks = 1);

    private static ReverbPaths CurrentReverbPaths =>
        DefaultReverbPaths with { CheckBlocks = LiveSwitches.AcmReverbCheckBlocks.Value };

    private static readonly bool TraceEnabled = string.Equals(
        Environment.GetEnvironmentVariable("SHARPEMU_LOG_ACM"), "1", StringComparison.Ordinal);

    private static readonly ConcurrentDictionary<string, byte> TracedReverbShapes = new();

    // SHARPEMU_ACM_FFT=0 leaves the output of sceAcm_FFT unwritten, as before it was implemented: a title that builds its
    // reverb filters with it then convolves whatever the memory held.
    private static readonly bool ForwardFft = !string.Equals(
        Environment.GetEnvironmentVariable("SHARPEMU_ACM_FFT"), "0", StringComparison.Ordinal);

    // More blocks than any known call builds into one job (10), few enough for the stack.
    private const uint MaxFftBlocks = 256;

    private static readonly ConcurrentDictionary<(uint Points, uint Input, uint Output, uint Flag), byte> ReportedFftForms = new();

    private static readonly AcmReverbBatches ReverbBatches = new(static (ctx, request) =>
        RunReverb(ctx, request, FastReverb, ReverbCache ? AcmSpectrumCache.Shared : null, CurrentReverbPaths));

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
        ReverbBatches.CompleteContext(context);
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

        return CompleteBatchStart(
            ctx, context, 1, errorAddress, batchAddress, [(commandsAddress, SaturatingEnd(commandsAddress, commandsSize))]);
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

        // One title starts every batch it builds with a count of 0 and the address of its one info, and mixes what the
        // batch wrote: such a call starts that batch. Taken as none, its staged jobs would never run.
        if (infoCount == 0 && infoArrayAddress != 0)
        {
            infoCount = 1;
        }

        // rdx: pointers to batch infos, each a command buffer, the bytes built into it and its size.
        var commands = new List<(ulong Start, ulong End)>();
        for (var index = 0u; index < infoCount && ReverbBatches.HasStaged; index++)
        {
            if (!ctx.TryReadUInt64(infoArrayAddress + ((ulong)index * sizeof(ulong)), out var infoAddress))
            {
                break;
            }

            if (TryReadBatchInfo(ctx, infoAddress, out var buffer, out var built, out _))
            {
                commands.Add((buffer, SaturatingEnd(buffer, built)));
            }
        }

        return CompleteBatchStart(ctx, context, infoCount, errorAddress, batchAddress, commands);
    }

    // DSP batch submission and synchronization. Of the ACM jobs only the shared-input
    // reverb and the forward FFT run (inverse FFT and panner output stays silent), but Scream's workers trap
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
        StartUnnamedBatch(ctx);

    [SysAbiExport(
        Nid = "S3BPrjCfZ90",
        ExportName = "sceAcmBatchStartMultiple",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchStartMultiple(CpuContext ctx) =>
        StartUnnamedBatch(ctx);

    [SysAbiExport(
        Nid = "uqDIauipRbo",
        ExportName = "sceAcmBatchProcess",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchProcess(CpuContext ctx) =>
        StartUnnamedBatch(ctx);

    [SysAbiExport(
        Nid = "RLN3gRlXJLE",
        ExportName = "sceAcmBatchWait",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchWait(CpuContext ctx)
    {
        // Only a started batch completes a wait. A title may wait on a batch it never started (FMOD's convolution
        // reverb waits on its "no batch" value before its first one) and reads the batch's outputs only when the
        // wait succeeds, so a success here would hand it output memory no job has written. Handles count up from 1, so
        // every handle given out so far names a started batch; the wait completes it, and it stays completed for a
        // later wait or poll on it.
        var context = unchecked((uint)ctx[CpuRegister.Rdi]);
        var batch = unchecked((uint)ctx[CpuRegister.Rsi]);
        if (!Contexts.ContainsKey(context) || batch == 0 || batch > unchecked((uint)Volatile.Read(ref _nextBatchHandle)))
        {
            Trace($"batch_wait context={context} batch={batch} not-started");
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT);
        }

        return ctx.SetReturn(ReverbBatches.Wait(batch));
    }

    [SysAbiExport(
        Nid = "r7z5YQFZo+U",
        ExportName = "sceAcmBatchJobNotification",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceAcm")]
    public static int AcmBatchJobNotification(CpuContext ctx) =>
        AdvanceBatchInfo(ctx, 32);

    // Sets the priority of the batch being built. The reverb jobs run in the order
    // their batches start: the request succeeds and the batch is left as built.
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
    public static int AcmConvReverbSharedInput(CpuContext ctx)
    {
        if (LiveSwitches.AcmReverbThread.Value == 0 || !HostFloatingPointControl.IsSupported ||
            !TryReadBatchInfo(ctx, ctx[CpuRegister.Rdi], out var buffer, out var built, out var size) ||
            built >= size)
        {
            // No packet a start call could name the job by: it runs here, after the ones before it whose memory it shares.
            return ConvReverbSharedInput(ctx, FastReverb, ReverbCache ? AcmSpectrumCache.Shared : null);
        }

        var request = ReadReverbRequest(ctx);
        // What the job call reports about its arguments, it still does; what only the job finds, the wait reports.
        var result = request is null
            ? OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT
            : CheckReverb(ctx.Memory, request);
        if (result == OrbisGen2Result.ORBIS_GEN2_OK &&
            !ReverbBatches.TryStage(buffer + built, request!, Math.Min(AcmReverbBatches.PacketBytes, size - built)))
        {
            ReverbBatches.CompleteBefore(ctx, request!);
            result = RunReverb(ctx, request!, FastReverb, ReverbCache ? AcmSpectrumCache.Shared : null, CurrentReverbPaths);
        }

        return result != OrbisGen2Result.ORBIS_GEN2_OK
            ? ctx.SetReturn(result)
            : AdvanceBatchInfo(ctx, AcmReverbBatches.PacketBytes);
    }

    /// <summary>The export with the implementation chosen by the caller: the optimised job, or the reference.</summary>
    internal static int ConvReverbSharedInput(CpuContext ctx, bool fast) =>
        ConvReverbSharedInput(ctx, fast, ReverbCache ? AcmSpectrumCache.Shared : null);

    /// <summary>
    /// The export with the implementation chosen by the caller: the optimised job with or without the spectrum cache,
    /// or the reference.
    /// </summary>
    internal static int ConvReverbSharedInput(CpuContext ctx, bool fast, AcmSpectrumCache? cache) =>
        ConvReverbSharedInput(ctx, fast, cache, CurrentReverbPaths);

    internal static int ConvReverbSharedInput(CpuContext ctx, bool fast, AcmSpectrumCache? cache, ReverbPaths paths)
    {
        var request = ReadReverbRequest(ctx);
        if (request is not null)
        {
            ReverbBatches.CompleteBefore(ctx, request);
        }

        var result = request is null
            ? OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT
            : RunReverb(ctx, request, fast, cache, paths);
        return result != OrbisGen2Result.ORBIS_GEN2_OK
            ? ctx.SetReturn(result)
            : AdvanceBatchInfo(ctx, AcmReverbBatches.PacketBytes);
    }

    private static AcmReverbRequest? ReadReverbRequest(CpuContext ctx)
    {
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

        return AcmReverbRequest.Read(ctx, inputAddress, outputCount, impulseDescriptors, gains, outputDescriptors);
    }

    private static OrbisGen2Result RunReverb(
        CpuContext ctx, AcmReverbRequest request, bool fast, AcmSpectrumCache? cache, ReverbPaths paths)
    {
        var startTicks = AcmReverbStats.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        var startCpu = AcmReverbStats.Enabled ? AcmReverbStats.ThreadCpuNanoseconds() : 0;
        var result = fast
            ? RunConvReverbSharedInput(ctx, request, cache, paths)
            : AcmConvReverbReference.Run(ctx, request);
        if (AcmReverbStats.Enabled)
        {
            AcmReverbStats.Call(fast, startTicks, startCpu);
        }

        return result;
    }

    /// <summary>Drops or finishes every started reverb batch, so that guest memory can be unmapped.</summary>
    internal static void AbandonReverbBatches() => ReverbBatches.Abandon();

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
    public static int AcmFft(CpuContext ctx)
    {
        if (ForwardFft)
        {
            RunForwardFft(ctx);
        }

        return AdvanceBatchInfo(ctx, 256);
    }

    /// <summary>
    /// The forward FFT in the one form a title is known to build: the spectra of an impulse response for the reverb.
    /// rdi: batch info, esi: points (2N), edx: blocks, ecx: input format, r8: input pointers, r9d: output format,
    /// stack: output pointers, then a flag. The title passes 2N points for blocks that lie N samples apart, asks for N
    /// bins of output and hands them to the reverb as they are, so a block is N samples, zero-padded, and the output is
    /// the reverb's own: N bins, unscaled, e^(-i) (<see cref="AcmConvolution.ForwardBlock"/>). The flag is 1 there;
    /// another flag or an input that is not single precision has a meaning nobody has seen, and is refused. The call
    /// succeeds and takes its packet either way (see the note at the batch exports), and also when a block lies in memory
    /// that is not there: the other blocks run, and what was left out is said and counted.
    /// </summary>
    /// <remarks>
    /// It runs in the call: the title starts the batch right after, its input is ready, and there are only a few blocks,
    /// once for each impulse response loaded.
    /// </remarks>
    private static void RunForwardFft(CpuContext ctx)
    {
        var points = unchecked((uint)ctx[CpuRegister.Rsi]);
        var blocks = unchecked((uint)ctx[CpuRegister.Rdx]);
        var inputFormat = unchecked((uint)ctx[CpuRegister.Rcx]);
        var inputs = ctx[CpuRegister.R8];
        var outputFormat = unchecked((uint)ctx[CpuRegister.R9]);
        var outputs = ReadStackArg64(ctx, 0);
        var flag = unchecked((uint)ReadStackArg64(ctx, 1));
        if (points is < 32 or > 8192 || !System.Numerics.BitOperations.IsPow2(points) || blocks is 0 or > MaxFftBlocks ||
            inputFormat != AcmConvolution.FormatFloat || !AcmConvolution.IsSupportedFormat(outputFormat) || flag != 1)
        {
            ReportFftRefused(points, blocks, inputFormat, outputFormat, flag);
            return;
        }

        Span<ulong> pointers = stackalloc ulong[(int)blocks * 2];
        var from = pointers[..(int)blocks];
        var to = pointers[(int)blocks..];
        if (inputs == 0 || outputs == 0 ||
            !ctx.Memory.TryRead(inputs, MemoryMarshal.AsBytes(from)) ||
            !ctx.Memory.TryRead(outputs, MemoryMarshal.AsBytes(to)))
        {
            ReportFftUnreachable("the pointers of its blocks", inputs, outputs, blocks);
            return;
        }

        var n = (int)points / 2;
        var spectrumBytes = n * AcmConvolution.BinBytes(outputFormat);
        if (!ReverbBatches.IsIdle)
        {
            // An earlier reverb may still have to read what this writes, or write what this reads.
            var ranges = new List<AcmReverbRange>((int)blocks * 2);
            for (var block = 0; block < (int)blocks; block++)
            {
                ranges.Add(new AcmReverbRange(from[block], SaturatingEnd(from[block], (ulong)n * sizeof(float)), Written: false));
                ranges.Add(new AcmReverbRange(to[block], SaturatingEnd(to[block], (ulong)spectrumBytes), Written: true));
            }

            ReverbBatches.CompleteBefore(ctx, ranges);
        }

        var scratch = t_convScratch ??= new ConvolutionScratch();
        var samples = ConvolutionScratch.Fit(ref scratch.Block, n).AsSpan(0, n);
        var real = ConvolutionScratch.Fit(ref scratch.Real, n).AsSpan(0, n);
        var imaginary = ConvolutionScratch.Fit(ref scratch.Imaginary, n).AsSpan(0, n);
        var spectrum = ConvolutionScratch.Fit(ref scratch.Impulse, spectrumBytes).AsSpan(0, spectrumBytes);
        var transformed = 0;
        for (var block = 0; block < (int)blocks; block++)
        {
            if (from[block] == 0 || to[block] == 0 || !ctx.Memory.TryRead(from[block], MemoryMarshal.AsBytes(samples)))
            {
                ReportFftUnreachable($"block {block}", from[block], to[block], blocks);
                continue;
            }

            AcmConvolution.ForwardBlock(samples, real, imaginary);
            AcmConvolution.WriteBins(real, imaginary, outputFormat, spectrum);
            if (!ctx.Memory.TryWrite(to[block], spectrum))
            {
                ReportFftUnreachable($"block {block}", from[block], to[block], blocks);
                continue;
            }

            AcmSpectrumCache.Shared.Rewritten(to[block], spectrumBytes);
            transformed++;
        }

        AcmReverbStats.TransformedFilter(transformed);
        if (TraceEnabled)
        {
            Trace($"fft points={points} blocks={blocks} output_format={outputFormat} input=0x{from[0]:X} output=0x{to[0]:X}");
        }
    }

    // The job still succeeds, as it did when every FFT was left out (see the note at the batch exports), but the output
    // stays as it was, so it is said once for each form and counted (fft_refused in acm.reverb_stats).
    private static void ReportFftRefused(uint points, uint blocks, uint inputFormat, uint outputFormat, uint flag)
    {
        AcmReverbStats.RefusedTransform();
        if (ReportedFftForms.Count < 16 && ReportedFftForms.TryAdd((points, inputFormat, outputFormat, flag), 0))
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] acm.fft: a form that is not known was not run: points={points} blocks={blocks} " +
                $"input_format={inputFormat} output_format={outputFormat} flag={flag}; its output is left as it was.");
        }
    }

    private static int _unreachableFftReports;

    // Counted with the forms that are not known (fft_refused in acm.reverb_stats).
    private static void ReportFftUnreachable(string what, ulong input, ulong output, uint blocks)
    {
        AcmReverbStats.RefusedTransform();
        if (Interlocked.Increment(ref _unreachableFftReports) <= 16)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] acm.fft: {what} of {blocks} cannot be read or written: input=0x{input:X} output=0x{output:X}; " +
                "its output is left as it was.");
        }
    }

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
        CpuContext ctx, AcmReverbRequest request, AcmSpectrumCache? cache, ReverbPaths paths)
    {
        var scratch = t_convScratch ??= new ConvolutionScratch();
        try
        {
            return RunConvReverbSharedInput(ctx, request, cache, paths, scratch);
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
        AcmReverbRequest request,
        AcmSpectrumCache? cache,
        ReverbPaths paths,
        ConvolutionScratch scratch)
    {
        Span<byte> input = stackalloc byte[0x28];
        var checkedInput = ReadReverbInput(ctx.Memory, request.InputAddress, input);
        if (checkedInput != OrbisGen2Result.ORBIS_GEN2_OK)
        {
            return checkedInput;
        }

        var blockSize = BinaryPrimitives.ReadUInt32LittleEndian(input);
        var partitions = BinaryPrimitives.ReadUInt32LittleEndian(input[4..]);
        var channels = BinaryPrimitives.ReadUInt32LittleEndian(input[8..]);
        var format = BinaryPrimitives.ReadUInt32LittleEndian(input[12..]);
        var currentBlock = BinaryPrimitives.ReadUInt32LittleEndian(input[0x10..]);
        var availableBlocks = BinaryPrimitives.ReadUInt32LittleEndian(input[0x14..]);
        var historyEntries = BinaryPrimitives.ReadUInt64LittleEndian(input[0x18..]);
        var inputBlocks = BinaryPrimitives.ReadUInt64LittleEndian(input[0x20..]);
        var n = (int)blockSize;
        var spectrumBytes = n * AcmConvolution.BinBytes(format);
        var historyBytes = (ulong)partitions * (uint)spectrumBytes;
        var channelHistoryBytes = (int)historyBytes;
        var newestBlock = (availableBlocks == 0 || currentBlock == 0 ? partitions : currentBlock) - 1;
        var validBlocks = Math.Min(availableBlocks + 1, partitions);
        // A long impulse response moves megabytes per block, so the job reuses its working buffers on each thread.
        var histories = cache is not null ? Array.Empty<byte>() : ConvolutionScratch.Fit(ref scratch.Histories, (int)channels * channelHistoryBytes);
        var historyLayout = cache is not null
            ? ConvolutionScratch.Layout(ref scratch.HistoryLayout, (int)partitions, spectrumBytes)
            : default;
        var mixedBlocks = cache is not null
            ? MixedBlocks(ctx, request, validBlocks)
            : (int)validBlocks;
        var block = ConvolutionScratch.Fit(ref scratch.Block, n).AsSpan(0, n);
        var real = ConvolutionScratch.Fit(ref scratch.Real, n).AsSpan(0, n);
        var imaginary = ConvolutionScratch.Fit(ref scratch.Imaginary, n).AsSpan(0, n);

        var mark = AcmReverbStats.Mark();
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

            AcmReverbStats.Lap(AcmReverbStats.Phase.Other, ref mark);
            if (paths.ZeroFft && AcmConvolution.IsPositiveZero(block) && AcmConvolution.ZeroTransformsToZero())
            {
                real.Clear();
                imaginary.Clear();
                AcmReverbStats.ZeroTransformSkipped();
            }
            else
            {
                AcmConvolution.ForwardBlock(block, real, imaginary);
            }

            AcmReverbStats.Lap(AcmReverbStats.Phase.Fft, ref mark);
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
                        ctx.Memory, entry, historyLayout, (int)((newestBlock + 1) % partitions), mixedBlocks - 1, out var hit,
                        paths.CheckBlocks))
                {
                    return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                AcmReverbStats.HistoryLookup(hit);
                AcmReverbStats.Lap(AcmReverbStats.Phase.Lookup, ref mark);
                var newestOffset = (int)newestBlock * spectrumBytes;
                var newest = entry.Raw.AsSpan(newestOffset, spectrumBytes);
                AcmConvolution.WriteBins(real, imaginary, format, newest);
                entry.UpdatePartition((int)newestBlock, newestOffset);
                AcmReverbStats.Lap(AcmReverbStats.Phase.Convert, ref mark);
                if (!ctx.Memory.TryWrite(historyBase + (ulong)newestOffset, newest))
                {
                    // The next job's compare finds the guest bytes differ and reads them again.
                    entry.Known[(int)newestBlock] = false;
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
            var newestAddress = historyBase + (newestBlock * (ulong)spectrumBytes);
            var written = ctx.Memory.TryWrite(newestAddress, newestSpectrum);
            // The ring's cache entry, which this job could not use, still holds the partition of the lap before.
            cache?.Rewritten(newestAddress, spectrumBytes);
            if (!written)
            {
                return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        Span<byte> impulse = stackalloc byte[0x20];
        Span<byte> output = stackalloc byte[0x18];
        Span<byte> gainBytes = stackalloc byte[sizeof(float)];
        var accumulator = ConvolutionScratch.Fit(ref scratch.Accumulator, n * 2).AsSpan(0, n * 2);
        var samples = ConvolutionScratch.Fit(ref scratch.Samples, n * 2).AsSpan(0, n * 2);
        var tail = ConvolutionScratch.Fit(ref scratch.Tail, n).AsSpan(0, n);
        var widened = 0UL;
        for (var index = 0; index < request.OutputCount; index++)
        {
            var checkedOutput = ReadReverbOutput(ctx.Memory, request, index, blockSize, channels, impulse, output);
            if (checkedOutput != OrbisGen2Result.ORBIS_GEN2_OK)
            {
                return checkedOutput;
            }

            _ = request.TryGetGain(index, out var gain);
            var impulseAddress = request.Impulse(index);
            var impulsePartitions = BinaryPrimitives.ReadUInt32LittleEndian(impulse[4..]);
            var impulseChannels = BinaryPrimitives.ReadUInt32LittleEndian(impulse[8..]);
            var impulseFormat = BinaryPrimitives.ReadUInt32LittleEndian(impulse[12..]);
            var impulseGains = BinaryPrimitives.ReadUInt64LittleEndian(impulse[0x10..]);
            var impulseEntries = BinaryPrimitives.ReadUInt64LittleEndian(impulse[0x18..]);
            var outputChannels = BinaryPrimitives.ReadUInt32LittleEndian(output[4..]);
            var tails = BinaryPrimitives.ReadUInt64LittleEndian(output[8..]);
            var outputs = BinaryPrimitives.ReadUInt64LittleEndian(output[0x10..]);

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
            var job = new OutputJob(
                impulseAddress, impulsePartitions, impulseChannels, impulseFormat, impulseEntries, tails, outputs,
                outputChannels, partitionsToMix, gain, paths.CheckBlocks);
            if (paths.SharedMix && cache is not null && channels == 1 && outputChannels > 1 &&
                scratch.HistoryEntries[0] is { } sharedRing)
            {
                var shared = TryMixSharedRing(
                    ctx, cache, scratch, sharedRing, job, n, partitions, newestBlock, partitionGains, sizeRecords, paths,
                    block, samples, tail, ref mark);
                if (shared == SharedMixOutcome.Fault)
                {
                    return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                if (shared == SharedMixOutcome.Done)
                {
                    continue;
                }
            }

            for (var channel = 0u; channel < outputChannels; channel++)
            {
                // A mono input or filter is shared across the other side's channels.
                var inputChannel = channels == 1 ? 0u : channel;
                var read = ReadChannel(
                    ctx, cache, scratch, job, channel, n, partitionBytes, sizeRecords, tail, readUncached: true, ref mark,
                    out var plan);
                if (read != OrbisGen2Result.ORBIS_GEN2_OK)
                {
                    return read;
                }

                var impulseChannel = plan.ImpulseChannel;
                var filterEntry = plan.FilterEntry;
                ReadOnlySpan<byte> filterBytes = filterEntry is not null
                    // The guest bytes, for a mix without a cached history; the planar mix reads the widened values.
                    ? filterEntry.Raw
                    : scratch.Impulse.AsSpan(0, plan.FilterByteCount);
                var filterFormat = impulseFormat;
                accumulator.Clear();
                // Known to hold no -0 (it starts as +0 everywhere); null when a mix may have changed that.
                bool? accumulatorHasNegativeZero = false;
                // Whether anything was mixed: if not, the accumulator still holds +0 everywhere.
                var mixedAny = false;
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
                    (outputChannels > channels || request.OutputCount > 1))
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

                AcmReverbStats.Lap(AcmReverbStats.Phase.Convert, ref mark);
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
                        ReportInvalidSpectrum(job, impulseChannel, partition);
                        break;
                    }

                    if (partitionGain == 0 || filter.IsEmpty)
                    {
                        continue;
                    }

                    var slot = (int)((newestBlock + (uint)partition) % partitions);
                    if (planar)
                    {
                        if (CanSkipPartition(historyEntry!, slot, filterEntry!, partition, partitionGain, accumulator,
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
                        mixedAny = true;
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
                    mixedAny = true;
                    AcmReverbStats.Mixed();
                }

                AcmReverbStats.Lap(AcmReverbStats.Phase.Mix, ref mark);
                if (!mixedAny && paths.ZeroFft && AcmConvolution.ZeroTransformsToZero())
                {
                    samples.Clear();
                    AcmReverbStats.ZeroTransformSkipped();
                }
                else if (planar)
                {
                    AcmConvolution.InverseBlockPlanar(accumulatorReal, accumulatorImaginary, samples);
                }
                else
                {
                    AcmConvolution.InverseBlock(accumulator, samples);
                }

                AcmReverbStats.Lap(AcmReverbStats.Phase.Fft, ref mark);
                ScaleAndOverlap(gain, samples, block, tail);

                if (!ctx.Memory.TryWrite(plan.OutputBlock, MemoryMarshal.AsBytes(block)) ||
                    !ctx.Memory.TryWrite(plan.TailAddress, MemoryMarshal.AsBytes(tail)))
                {
                    return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }
            }
        }

        AcmReverbStats.Lap(AcmReverbStats.Phase.Other, ref mark);
        BinaryPrimitives.WriteUInt32LittleEndian(input[0x10..], newestBlock);
        BinaryPrimitives.WriteUInt32LittleEndian(input[0x14..], validBlocks);
        return ctx.Memory.TryWrite(request.InputAddress + 0x10, input[0x10..0x18])
            ? OrbisGen2Result.ORBIS_GEN2_OK
            : OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
    }

    /// <summary>Reads a job's input descriptor and checks what it says about the block, the ring and the format.</summary>
    internal static OrbisGen2Result ReadReverbInput(ICpuMemory memory, ulong address, Span<byte> input)
    {
        if (!memory.TryRead(address, input))
        {
            return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var blockSize = BinaryPrimitives.ReadUInt32LittleEndian(input);
        var partitions = BinaryPrimitives.ReadUInt32LittleEndian(input[4..]);
        var channels = BinaryPrimitives.ReadUInt32LittleEndian(input[8..]);
        var format = BinaryPrimitives.ReadUInt32LittleEndian(input[12..]);
        var currentBlock = BinaryPrimitives.ReadUInt32LittleEndian(input[0x10..]);
        var availableBlocks = BinaryPrimitives.ReadUInt32LittleEndian(input[0x14..]);
        if (blockSize is < 16 or > 4096 || (blockSize & (blockSize - 1)) != 0 ||
            partitions is 0 or > 65536 || channels is 0 or > 64 ||
            (availableBlocks != 0 && currentBlock > partitions) || availableBlocks > partitions ||
            !AcmConvolution.IsSupportedFormat(format) ||
            BinaryPrimitives.ReadUInt64LittleEndian(input[0x18..]) == 0 ||
            BinaryPrimitives.ReadUInt64LittleEndian(input[0x20..]) == 0 ||
            (ulong)partitions * blockSize * (uint)AcmConvolution.BinBytes(format) * channels > (ulong)Array.MaxLength)
        {
            return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        return OrbisGen2Result.ORBIS_GEN2_OK;
    }

    /// <summary>Reads the descriptors of a job's output and checks that they fit its input.</summary>
    internal static OrbisGen2Result ReadReverbOutput(
        ICpuMemory memory, AcmReverbRequest request, int index, uint blockSize, uint channels, Span<byte> impulse, Span<byte> output)
    {
        if (!request.TryReadOutput(memory, index, impulse, output) || !request.TryGetGain(index, out _))
        {
            return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var impulseChannels = BinaryPrimitives.ReadUInt32LittleEndian(impulse[8..]);
        return BinaryPrimitives.ReadUInt32LittleEndian(impulse) != blockSize ||
            BinaryPrimitives.ReadUInt32LittleEndian(output) != blockSize ||
            BinaryPrimitives.ReadUInt32LittleEndian(impulse[4..]) == 0 || impulseChannels is 0 or > 64 ||
            (impulseChannels != channels && impulseChannels != 1 && channels != 1) ||
            !AcmConvolution.IsSupportedFormat(BinaryPrimitives.ReadUInt32LittleEndian(impulse[12..])) ||
            BinaryPrimitives.ReadUInt64LittleEndian(impulse[0x18..]) == 0 ||
            BinaryPrimitives.ReadUInt32LittleEndian(output[4..]) != Math.Max(channels, impulseChannels) ||
            BinaryPrimitives.ReadUInt64LittleEndian(output[8..]) == 0 ||
            BinaryPrimitives.ReadUInt64LittleEndian(output[0x10..]) == 0
                ? OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT
                : OrbisGen2Result.ORBIS_GEN2_OK;
    }

    // The checks a job makes of its descriptors, for a call that does not run it.
    private static OrbisGen2Result CheckReverb(ICpuMemory memory, AcmReverbRequest request)
    {
        Span<byte> input = stackalloc byte[0x28];
        Span<byte> impulse = stackalloc byte[0x20];
        Span<byte> output = stackalloc byte[0x18];
        var result = ReadReverbInput(memory, request.InputAddress, input);
        for (var index = 0; result == OrbisGen2Result.ORBIS_GEN2_OK && index < request.OutputCount; index++)
        {
            result = ReadReverbOutput(
                memory, request, index, BinaryPrimitives.ReadUInt32LittleEndian(input),
                BinaryPrimitives.ReadUInt32LittleEndian(input[8..]), impulse, output);
        }

        return result;
    }

    /// <summary>One output of a reverb job: its impulse (filter) descriptor and its output descriptor, decoded.</summary>
    private readonly record struct OutputJob(
        ulong ImpulseAddress,
        uint ImpulsePartitions,
        uint ImpulseChannels,
        uint ImpulseFormat,
        ulong ImpulseEntries,
        ulong Tails,
        ulong Outputs,
        uint OutputChannels,
        int PartitionsToMix,
        float Gain,
        int CheckBlocks);

    /// <summary>What <see cref="ReadChannel"/> read for one output channel.</summary>
    private struct ChannelPlan
    {
        public uint ImpulseChannel;
        public ulong ImpulseEntryAddress;
        public ulong TailAddress;
        public ulong OutputBlock;
        public ulong ImpulseBase;
        public ulong PartitionSizes;
        public int FilterByteCount;

        /// <summary>The cached filter (held by the job), or null: then its guest bytes are in the scratch's Impulse.</summary>
        public AcmSpectrumCache.Entry? FilterEntry;

        /// <summary>Whether the cached filter already held the guest bytes (no rebuild).</summary>
        public bool FilterHit;
    }

    /// <summary>
    /// Reads an output channel's filter entry, tail and output pointers, its tail (unless <paramref name="tail"/> is
    /// empty), its partition sizes into <paramref name="partitionBytes"/>, and looks its filter up in the cache (or, when
    /// <paramref name="readUncached"/>, reads it into the scratch). The checks and the reads in the order the job has
    /// always made them, with the same results.
    /// </summary>
    private static OrbisGen2Result ReadChannel(
        CpuContext ctx,
        AcmSpectrumCache? cache,
        ConvolutionScratch scratch,
        in OutputJob job,
        uint channel,
        int n,
        Span<int> partitionBytes,
        Span<byte> sizeRecords,
        Span<float> tail,
        bool readUncached,
        ref long mark,
        out ChannelPlan plan)
    {
        plan = default;
        Span<byte> impulseEntry = stackalloc byte[0x10];
        var impulseChannel = job.ImpulseChannels == 1 ? 0u : channel;
        plan.ImpulseChannel = impulseChannel;
        if (!ctx.TryReadUInt64(job.ImpulseEntries + (impulseChannel * sizeof(ulong)), out var impulseEntryAddress) ||
            impulseEntryAddress == 0 ||
            !ctx.Memory.TryRead(impulseEntryAddress, impulseEntry) ||
            !ctx.TryReadUInt64(job.Tails + (channel * sizeof(ulong)), out var tailAddress) ||
            !ctx.TryReadUInt64(job.Outputs + (channel * sizeof(ulong)), out var outputBlock) ||
            tailAddress == 0 || outputBlock == 0 ||
            (!tail.IsEmpty && !ctx.Memory.TryRead(tailAddress, MemoryMarshal.AsBytes(tail))))
        {
            return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        plan.ImpulseEntryAddress = impulseEntryAddress;
        plan.TailAddress = tailAddress;
        plan.OutputBlock = outputBlock;
        var impulseBase = BinaryPrimitives.ReadUInt64LittleEndian(impulseEntry);
        var partitionSizes = BinaryPrimitives.ReadUInt64LittleEndian(impulseEntry[8..]);
        plan.ImpulseBase = impulseBase;
        plan.PartitionSizes = partitionSizes;
        if (impulseBase == 0 || (partitionSizes != 0 && !ctx.Memory.TryRead(partitionSizes, sizeRecords)))
        {
            return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var impulseBinBytes = AcmConvolution.BinBytes(job.ImpulseFormat);
        var filterByteCount = 0L;
        for (var partition = 0; partition < job.PartitionsToMix; partition++)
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

        plan.FilterByteCount = (int)filterByteCount;
        AcmReverbStats.Lap(AcmReverbStats.Phase.Other, ref mark);
        var filterEntry = cache is not null && filterByteCount > 0
            ? cache.TryAcquire(AcmSpectrumCache.Kind.Filter, impulseBase, (int)filterByteCount, job.ImpulseFormat)
            : null;
        if (filterEntry is not null)
        {
            scratch.Held.Add(filterEntry);
            if (!cache!.Refresh(ctx.Memory, filterEntry, partitionBytes, out var filterHit, job.CheckBlocks))
            {
                return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            AcmReverbStats.FilterLookup(filterHit);
            plan.FilterEntry = filterEntry;
            plan.FilterHit = filterHit;
        }
        else if (readUncached)
        {
            var bytes = ConvolutionScratch.Fit(ref scratch.Impulse, (int)filterByteCount)
                .AsSpan(0, (int)filterByteCount);
            if (!ctx.Memory.TryRead(impulseBase, bytes))
            {
                return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        AcmReverbStats.Lap(AcmReverbStats.Phase.Lookup, ref mark);
        return OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static void ReportInvalidSpectrum(in OutputJob job, uint impulseChannel, int partition)
    {
        if (ClaimInvalidSpectrumReport())
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] ACM reverb filter 0x{job.ImpulseAddress:X16}, channel {impulseChannel}, " +
                $"partition {partition + 1}/{job.ImpulsePartitions} has a non-finite gain or coefficients. " +
                "Using the preceding partitions.");
        }
    }

    private enum SharedMixOutcome
    {
        /// <summary>Nothing was written; the caller mixes the channels one by one.</summary>
        NotTaken,

        /// <summary>Every channel of the output was mixed and written.</summary>
        Done,

        /// <summary>A guest access failed after the channels before it were written, as the one-by-one mix would.</summary>
        Fault,
    }

    /// <summary>
    /// Mixes every channel of one output whose filter channels all read the same cached mono history ring in one pass
    /// over the partitions, loading each history partition once for up to four channels
    /// (<see cref="AcmConvolution.MultiplyAccumulatePlanar(ReadOnlySpan{float}, ReadOnlySpan{float}, in AcmConvolution.PlanarMix, in AcmConvolution.PlanarMix)"/>).
    /// Each channel's accumulator sees exactly the operations, in the same order, that the one-by-one mix gives it, so
    /// the output is the same bits.
    /// </summary>
    /// <remarks>
    /// The one-by-one mix reads a channel's descriptors and filter only after it wrote the previous channel's output and
    /// tail; here every channel's are read first. That is only taken when no output or tail write of a channel overlaps
    /// what a later channel reads (otherwise the order would matter), and when every read succeeded and every filter is
    /// cached: in any other case nothing has been written yet, and the caller runs the one-by-one mix, which repeats the
    /// reads in its own order and so meets the same faults and checks. Each refusal is counted by reason.
    /// </remarks>
    private static SharedMixOutcome TryMixSharedRing(
        CpuContext ctx,
        AcmSpectrumCache cache,
        ConvolutionScratch scratch,
        AcmSpectrumCache.Entry ring,
        in OutputJob job,
        int n,
        uint partitions,
        uint newestBlock,
        ReadOnlySpan<float> partitionGains,
        Span<byte> sizeRecords,
        ReverbPaths paths,
        Span<float> block,
        Span<float> samples,
        Span<float> tail,
        ref long mark)
    {
        var channels = (int)job.OutputChannels;
        var count = job.PartitionsToMix;
        var plans = ConvolutionScratch.Fit(ref scratch.SharedPlans, channels);
        var allBytes = ConvolutionScratch.Fit(ref scratch.SharedPartitionBytes, channels * count);
        for (var channel = 0; channel < channels; channel++)
        {
            var partitionBytes = allBytes.AsSpan(channel * count, count);
            if (ReadChannel(
                    ctx, cache, scratch, job, (uint)channel, n, partitionBytes, sizeRecords, tail: default,
                    readUncached: false, ref mark, out plans[channel]) != OrbisGen2Result.ORBIS_GEN2_OK)
            {
                AcmReverbStats.SharedMixRefused(AcmReverbStats.SharedMixRefusal.Read);
                return SharedMixOutcome.NotTaken;
            }

            // An empty filter (every partition size zero) mixes nothing and needs no entry.
            if (plans[channel].FilterEntry is null && plans[channel].FilterByteCount > 0)
            {
                AcmReverbStats.SharedMixRefused(AcmReverbStats.SharedMixRefusal.Uncached);
                return SharedMixOutcome.NotTaken;
            }

            for (var earlier = 0; earlier < channel; earlier++)
            {
                // A channel that looked up an earlier channel's filter entry again must have found it as that channel
                // left it, or the earlier channel's spectra changed under its plan.
                if (plans[channel].FilterEntry is not null &&
                    ReferenceEquals(plans[earlier].FilterEntry, plans[channel].FilterEntry) &&
                    (!plans[channel].FilterHit ||
                     !partitionBytes.SequenceEqual(allBytes.AsSpan(earlier * count, count))))
                {
                    AcmReverbStats.SharedMixRefused(AcmReverbStats.SharedMixRefusal.FilterChanged);
                    return SharedMixOutcome.NotTaken;
                }
            }
        }

        var blockBytes = (ulong)n * sizeof(float);
        for (var channel = 1; channel < channels; channel++)
        {
            ref var reader = ref plans[channel];
            for (var earlier = 0; earlier < channel; earlier++)
            {
                ref var writer = ref plans[earlier];
                if (WritesOverlapReads(writer.OutputBlock, blockBytes, in reader, in job, channel, count) ||
                    WritesOverlapReads(writer.TailAddress, blockBytes, in reader, in job, channel, count))
                {
                    AcmReverbStats.SharedMixRefused(AcmReverbStats.SharedMixRefusal.Overlap);
                    return SharedMixOutcome.NotTaken;
                }
            }
        }

        AcmReverbStats.Lap(AcmReverbStats.Phase.Other, ref mark);
        var accumulators = ConvolutionScratch.Fit(ref scratch.SharedAccumulators, channels * n * 2)
            .AsSpan(0, channels * n * 2);
        accumulators.Clear();
        var limits = ConvolutionScratch.Fit(ref scratch.SharedLimits, channels);
        var negativeZero = ConvolutionScratch.Fit(ref scratch.SharedNegativeZero, channels);
        var mixedAny = ConvolutionScratch.Fit(ref scratch.SharedMixedAny, channels);
        var impulseBinBytes = AcmConvolution.BinBytes(job.ImpulseFormat);
        var longest = 0;
        for (var channel = 0; channel < channels; channel++)
        {
            // Known to hold no -0 (it starts as +0 everywhere); null when a mix may have changed that.
            negativeZero[channel] = false;
            mixedAny[channel] = false;
            limits[channel] = count;
            var filter = plans[channel].FilterEntry;
            for (var partition = 0; partition < count; partition++)
            {
                var partitionGain = partitionGains[partition];
                if (!float.IsFinite(partitionGain) || (partitionGain != 0 && filter is not null && !filter.Finite[partition]))
                {
                    ReportInvalidSpectrum(job, plans[channel].ImpulseChannel, partition);
                    limits[channel] = partition;
                    break;
                }
            }

            longest = Math.Max(longest, limits[channel]);
        }

        Span<int> mixers = stackalloc int[64];
        for (var partition = 0; partition < longest; partition++)
        {
            var partitionGain = partitionGains[partition];
            if (partitionGain == 0)
            {
                continue;
            }

            var slot = (int)((newestBlock + (uint)partition) % partitions);
            var mixing = 0;
            for (var channel = 0; channel < channels; channel++)
            {
                var bins = allBytes[(channel * count) + partition] / impulseBinBytes;
                if (partition >= limits[channel] || bins == 0)
                {
                    continue;
                }

                var accumulator = accumulators.Slice(channel * n * 2, n * 2);
                if (CanSkipPartition(ring, slot, plans[channel].FilterEntry!, partition, partitionGain, accumulator,
                        ref negativeZero[channel]))
                {
                    cache.CountZeroPartitionSkipped();
                    continue;
                }

                mixers[mixing++] = channel;
            }

            for (var first = 0; first < mixing;)
            {
                var group = mixing - first >= 4 ? 4 : mixing - first >= 2 ? 2 : 1;
                MixShared(
                    ring, slot, partition, partitionGain, mixers.Slice(first, group), plans, allBytes, count,
                    impulseBinBytes, accumulators, n);
                first += group;
            }

            for (var index = 0; index < mixing; index++)
            {
                negativeZero[mixers[index]] = null;
                mixedAny[mixers[index]] = true;
                AcmReverbStats.Mixed();
            }
        }

        AcmReverbStats.Lap(AcmReverbStats.Phase.Mix, ref mark);
        for (var channel = 0; channel < channels; channel++)
        {
            ref var plan = ref plans[channel];
            if (!ctx.Memory.TryRead(plan.TailAddress, MemoryMarshal.AsBytes(tail)))
            {
                return SharedMixOutcome.Fault;
            }

            AcmReverbStats.Lap(AcmReverbStats.Phase.Other, ref mark);
            var accumulator = accumulators.Slice(channel * n * 2, n * 2);
            if (!mixedAny[channel] && paths.ZeroFft && AcmConvolution.ZeroTransformsToZero())
            {
                samples.Clear();
                AcmReverbStats.ZeroTransformSkipped();
            }
            else
            {
                AcmConvolution.InverseBlockPlanar(accumulator[..n], accumulator[n..], samples);
            }

            AcmReverbStats.Lap(AcmReverbStats.Phase.Fft, ref mark);
            ScaleAndOverlap(job.Gain, samples, block, tail);
            if (!ctx.Memory.TryWrite(plan.OutputBlock, MemoryMarshal.AsBytes(block)) ||
                !ctx.Memory.TryWrite(plan.TailAddress, MemoryMarshal.AsBytes(tail)))
            {
                return SharedMixOutcome.Fault;
            }
        }

        AcmReverbStats.SharedMixTaken();
        return SharedMixOutcome.Done;
    }

    // Mixes one history partition into one, two or four channels' accumulators: the bins all of them have together in
    // one pass, then each channel's own further bins.
    private static void MixShared(
        AcmSpectrumCache.Entry ring,
        int slot,
        int partition,
        float partitionGain,
        ReadOnlySpan<int> group,
        ChannelPlan[] plans,
        int[] allBytes,
        int count,
        int impulseBinBytes,
        Span<float> accumulators,
        int n)
    {
        var common = int.MaxValue;
        foreach (var channel in group)
        {
            common = Math.Min(common, allBytes[(channel * count) + partition] / impulseBinBytes);
        }

        var inputReal = ring.Real(slot, common);
        var inputImaginary = ring.Imaginary(slot, common);
        switch (group.Length)
        {
            case 4:
                AcmConvolution.MultiplyAccumulatePlanar(
                    inputReal,
                    inputImaginary,
                    SharedMixOf(plans, accumulators, n, partition, partitionGain, group[0], common),
                    SharedMixOf(plans, accumulators, n, partition, partitionGain, group[1], common),
                    SharedMixOf(plans, accumulators, n, partition, partitionGain, group[2], common),
                    SharedMixOf(plans, accumulators, n, partition, partitionGain, group[3], common));
                break;
            case 2:
                AcmConvolution.MultiplyAccumulatePlanar(
                    inputReal, inputImaginary, SharedMixOf(plans, accumulators, n, partition, partitionGain, group[0], common), SharedMixOf(plans, accumulators, n, partition, partitionGain, group[1], common));
                break;
            default:
                var single = SharedMixOf(plans, accumulators, n, partition, partitionGain, group[0], common);
                AcmConvolution.MultiplyAccumulatePlanar(
                    inputReal,
                    inputImaginary,
                    single.FilterReal,
                    single.FilterImaginary,
                    partitionGain,
                    single.AccumulatorReal,
                    single.AccumulatorImaginary);
                break;
        }

        foreach (var channel in group)
        {
            var bins = allBytes[(channel * count) + partition] / impulseBinBytes;
            if (bins == common)
            {
                continue;
            }

            // The same operations on the further bins as one call over all of them: each bin is mixed on its own.
            var filter = plans[channel].FilterEntry!;
            var accumulator = accumulators.Slice(channel * n * 2, n * 2);
            AcmConvolution.MultiplyAccumulatePlanar(
                ring.Real(slot, bins)[common..],
                ring.Imaginary(slot, bins)[common..],
                filter.Real(partition, bins)[common..],
                filter.Imaginary(partition, bins)[common..],
                partitionGain,
                accumulator[common..bins],
                accumulator.Slice(n + common, bins - common));
        }

    }

    private static AcmConvolution.PlanarMix SharedMixOf(
        ChannelPlan[] plans, Span<float> accumulators, int n, int partition, float partitionGain, int channel, int bins)
    {
        var filter = plans[channel].FilterEntry!;
        var accumulator = accumulators.Slice(channel * n * 2, n * 2);
        return new AcmConvolution.PlanarMix(
            filter.Real(partition, bins),
            filter.Imaginary(partition, bins),
            partitionGain,
            accumulator[..bins],
            accumulator.Slice(n, bins));
    }

    // Whether a write of [address, address + length) by an earlier channel overlaps anything the shared mix read for
    // a later channel before that write would have happened in the one-by-one mix.
    private static bool WritesOverlapReads(
        ulong address, ulong length, in ChannelPlan reader, in OutputJob job, int channel, int count) =>
        Overlaps(address, length, job.ImpulseEntries + (reader.ImpulseChannel * sizeof(ulong)), sizeof(ulong)) ||
        Overlaps(address, length, reader.ImpulseEntryAddress, 0x10) ||
        Overlaps(address, length, job.Tails + ((ulong)channel * sizeof(ulong)), sizeof(ulong)) ||
        Overlaps(address, length, job.Outputs + ((ulong)channel * sizeof(ulong)), sizeof(ulong)) ||
        (reader.PartitionSizes != 0 &&
         Overlaps(address, length, reader.PartitionSizes, (ulong)count * sizeof(uint))) ||
        Overlaps(address, length, reader.ImpulseBase, (ulong)reader.FilterByteCount);

    internal static bool Overlaps(ulong first, ulong firstLength, ulong second, ulong secondLength) =>
        firstLength != 0 && secondLength != 0 &&
        first < SaturatingEnd(second, secondLength) && second < SaturatingEnd(first, firstLength);

    private static ulong SaturatingEnd(ulong address, ulong length) =>
        address > ulong.MaxValue - length ? ulong.MaxValue : address + length;

    /// <summary>
    /// How many history partitions, newest first, the job's filters mix: the most partitions of any filter, at most
    /// the valid blocks. A descriptor that cannot be read counts as all of them (the job then reports it).
    /// </summary>
    private static int MixedBlocks(CpuContext ctx, AcmReverbRequest request, uint validBlocks)
    {
        var mixed = 1u;
        for (var index = 0; index < request.OutputCount; index++)
        {
            if (request.Impulse(index) == 0 || !ctx.TryReadUInt32(request.Impulse(index) + 4, out var impulsePartitions))
            {
                return (int)validBlocks;
            }

            mixed = Math.Max(mixed, Math.Min(impulsePartitions, validBlocks));
        }

        return (int)mixed;
    }

    // A partition of zeros on either side, silence in the ring or in the impulse response: every product is a zero then,
    // as long as the other side is finite.
    private static bool CanSkipPartition(
        AcmSpectrumCache.Entry ring, int slot, AcmSpectrumCache.Entry filter, int partition, float gain,
        ReadOnlySpan<float> accumulator, ref bool? hasNegativeZero) =>
        (ring.Zero[slot] && CanSkipZeroHistory(gain, filter.MaxMagnitude[partition], accumulator, ref hasNegativeZero)) ||
        (filter.Zero[partition] && CanSkipZeroHistory(gain, ring.MaxMagnitude[slot], accumulator, ref hasNegativeZero));

    /// <summary>
    /// Whether mixing a history partition of zeros would leave the accumulator bit for bit as it is, so the mix can be
    /// skipped. Each product is then x * (gain * h) with x = +-0 and gain * h finite (the filter partition is finite
    /// and the bound keeps the scaled value from overflowing), so it is +-0, and so is each bin's sum of two products.
    /// Adding +-0 leaves every accumulator value unchanged except -0, which +0 turns into +0; the accumulator starts as
    /// +0 and only reaches -0 through a negative result flushed to zero, which the scan finds. All of this holds in
    /// every rounding mode except round-down, where +0 + -0 is -0: then nothing is skipped.
    /// </summary>
    internal static bool CanSkipZeroHistory(
        float partitionGain, float filterMagnitude, ReadOnlySpan<float> accumulator, ref bool? hasNegativeZero)
    {
        // Rounding down, +0 + -0 is -0 (and so is +0 - +0, which the bin's sum of two products can be): a mix of zeros
        // can then turn a +0 accumulator value into -0, so it cannot be skipped.
        if (!((double)Math.Abs(partitionGain) * filterMagnitude < float.MaxValue / 2.0) ||
            !AcmConvolution.ZeroTransformsToZero())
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
        public ChannelPlan[] SharedPlans = [];
        public int[] SharedPartitionBytes = [];
        public float[] SharedAccumulators = [];
        public int[] SharedLimits = [];
        public bool?[] SharedNegativeZero = [];
        public bool[] SharedMixedAny = [];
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
        ReverbBatches.Abandon();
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
        ulong batchAddress,
        List<(ulong Start, ulong End)> commands)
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
        if (ReverbBatches.HasStaged)
        {
            ReverbBatches.Start(ctx, batch, context, ReverbBatches.Take(CollectionsMarshal.AsSpan(commands)));
        }

        Span<byte> batchBytes = stackalloc byte[sizeof(uint)];
        BinaryPrimitives.WriteUInt32LittleEndian(batchBytes, batch);
        if (!ctx.Memory.TryWrite(batchAddress, batchBytes))
        {
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        Trace($"batch_start context={context} count={infoCount} batch={batch}");
        return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);
    }

    // The start calls whose arguments are not known: they give out no handle to wait for, so what was built has to have
    // run when they return.
    private static int StartUnnamedBatch(CpuContext ctx)
    {
        ReverbBatches.RunStaged(ctx);
        return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_OK);
    }

    private static bool TryReadBatchInfo(CpuContext ctx, ulong infoAddress, out ulong buffer, out ulong built, out ulong size)
    {
        Span<byte> info = stackalloc byte[24];
        buffer = built = size = 0;
        if (infoAddress == 0 || !ctx.Memory.TryRead(infoAddress, info))
        {
            return false;
        }

        buffer = BinaryPrimitives.ReadUInt64LittleEndian(info);
        built = BinaryPrimitives.ReadUInt64LittleEndian(info[8..]);
        size = BinaryPrimitives.ReadUInt64LittleEndian(info[16..]);
        return buffer != 0 && size != 0;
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
