// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Collections.Concurrent;
using SharpEmu.HLE;

namespace SharpEmu.Libs.Acm;

/// <summary>
/// The shared-input convolution reverb job as first ported (upstream sync 2026-12-17), kept unchanged as the
/// reference the optimised job in <see cref="AcmExports"/> is tested against, and run in its place when
/// SHARPEMU_ACM_FAST_REVERB=0. Its kernels are the scalar ones that build ran on Apple silicon: Vector256 is not
/// hardware accelerated on arm64 nor in the x64 process under Rosetta 2, so its Vector256 branches never ran there
/// and are left out here.
/// </summary>
internal static class AcmConvReverbReference
{
    private static readonly ConcurrentDictionary<int, (float[] Cos, float[] Sin)> TwiddleTables = new();

    [ThreadStatic]
    private static ConvolutionScratch? t_scratch;

    // The input descriptor owns the ring position and the number of valid history partitions for all its channels.
    // Each history entry points to its spectra and block metadata. Callers can rebuild that entry for every batch.
    internal static OrbisGen2Result Run(
        CpuContext ctx,
        ulong inputAddress,
        uint outputCount,
        ulong impulseDescriptors,
        ulong gains,
        ulong outputDescriptors)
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
        var scratch = t_scratch ??= new ConvolutionScratch();
        var histories = Fit(ref scratch.Histories, (int)channels * channelHistoryBytes);
        var block = Fit(ref scratch.Block, n).AsSpan(0, n);
        var real = Fit(ref scratch.Real, n).AsSpan(0, n);
        var imaginary = Fit(ref scratch.Imaginary, n).AsSpan(0, n);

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

            ForwardBlock(block, real, imaginary);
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
        var inputBinBytes = AcmConvolution.BinBytes(format);
        var accumulator = Fit(ref scratch.Accumulator, n * 2).AsSpan(0, n * 2);
        var accReal = Fit(ref scratch.AccumulatorReal, n).AsSpan(0, n);
        var accImaginary = Fit(ref scratch.AccumulatorImaginary, n).AsSpan(0, n);
        var samples = Fit(ref scratch.Samples, n * 2).AsSpan(0, n * 2);
        var tail = Fit(ref scratch.Tail, n).AsSpan(0, n);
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
            var partitionGains = Fit(ref scratch.PartitionGains, partitionsToMix)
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

            var partitionBytes = Fit(ref scratch.PartitionBytes, partitionsToMix)
                .AsSpan(0, partitionsToMix);
            var sizeRecords = Fit(ref scratch.PartitionSizeRecords, partitionsToMix * sizeof(uint))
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

                var filterBytes = Fit(ref scratch.Impulse, (int)filterByteCount)
                    .AsSpan(0, (int)filterByteCount);
                if (!ctx.Memory.TryRead(impulseBase, filterBytes))
                {
                    return OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
                }

                accumulator.Clear();
                var history = histories.AsSpan((int)inputChannel * channelHistoryBytes, channelHistoryBytes);
                var filterOffset = 0;
                for (var partition = 0; partition < partitionsToMix; partition++)
                {
                    var filter = filterBytes.Slice(filterOffset, partitionBytes[partition]);
                    filterOffset += filter.Length;
                    var partitionGain = partitionGains[partition];
                    if (!float.IsFinite(partitionGain) ||
                        (partitionGain != 0 && !IsFiniteSpectrum(filter, impulseFormat)))
                    {
                        // Keep the valid prefix of the filter. Data beyond a malformed partition cannot be
                        // trusted, and a NaN in the accumulator would also persist in the next block's tail.
                        if (AcmExports.ClaimInvalidSpectrumReport())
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

                    var bins = filter.Length / impulseBinBytes;
                    var slot = (int)((newestBlock + (uint)partition) % partitions);
                    MultiplyAccumulate(
                        history.Slice(slot * spectrumBytes, bins * inputBinBytes),
                        format,
                        filter,
                        impulseFormat,
                        partitionGain,
                        accumulator[..(bins * 2)]);
                }

                for (var bin = 0; bin < n; bin++)
                {
                    accReal[bin] = accumulator[bin * 2];
                    accImaginary[bin] = accumulator[(bin * 2) + 1];
                }

                InverseBlock(accReal, accImaginary, samples);
                for (var i = 0; i < n; i++)
                {
                    block[i] = (gain * samples[i]) + tail[i];
                    tail[i] = gain * samples[n + i];
                }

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

    internal static bool IsFiniteSpectrum(ReadOnlySpan<byte> spectrum, uint format)
    {
        if (format == AcmConvolution.FormatFloat)
        {
            foreach (var value in System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(spectrum))
            {
                if ((value & 0x7F80_0000u) == 0x7F80_0000u)
                {
                    return false;
                }
            }

            return true;
        }

        foreach (var value in System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(spectrum))
        {
            if ((value & 0x7C00) == 0x7C00)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>Transforms a block of N samples into its N stored bins.</summary>
    internal static void ForwardBlock(ReadOnlySpan<float> block, Span<float> real, Span<float> imaginary)
    {
        var n = block.Length;
        var size = n * 2;
        Span<float> re = size <= 4096 ? stackalloc float[size] : new float[size];
        Span<float> im = size <= 4096 ? stackalloc float[size] : new float[size];
        block.CopyTo(re);
        re[n..].Clear();
        im.Clear();
        Transform(re, im, inverse: false);
        re[..n].CopyTo(real);
        im[..n].CopyTo(imaginary);
        imaginary[0] = 0;
    }

    /// <summary>
    /// Turns N accumulated bins into 2N time samples: the first N are this block's output, the last N its tail.
    /// </summary>
    internal static void InverseBlock(ReadOnlySpan<float> real, ReadOnlySpan<float> imaginary, Span<float> samples)
    {
        var n = real.Length;
        var size = n * 2;
        Span<float> im = size <= 4096 ? stackalloc float[size] : new float[size];
        samples[0] = real[0];
        im[0] = 0;
        samples[n] = 0;
        im[n] = 0;
        for (var k = 1; k < n; k++)
        {
            samples[k] = real[k];
            im[k] = imaginary[k];
            samples[size - k] = real[k];
            im[size - k] = -imaginary[k];
        }

        Transform(samples, im, inverse: true);
        var scale = 1f / size;
        for (var i = 0; i < size; i++)
        {
            samples[i] *= scale;
        }
    }

    internal static void MultiplyAccumulate(
        ReadOnlySpan<byte> input,
        uint inputFormat,
        ReadOnlySpan<byte> filter,
        uint filterFormat,
        float gain,
        Span<float> accumulator)
    {
        var values = accumulator.Length;
        if (input.Length != values * AcmConvolution.BinBytes(inputFormat) / 2 || filter.Length != values * AcmConvolution.BinBytes(filterFormat) / 2)
        {
            throw new ArgumentException("The spectra and the accumulator must hold the same number of bins.");
        }

        var index = 0;
        for (; index < values; index += 2)
        {
            var xReal = ReadValue(input, inputFormat, index);
            var xImaginary = ReadValue(input, inputFormat, index + 1);
            var hReal = gain * ReadValue(filter, filterFormat, index);
            var hImaginary = gain * ReadValue(filter, filterFormat, index + 1);
            accumulator[index] += (xReal * hReal) - (xImaginary * hImaginary);
            accumulator[index + 1] += (xImaginary * hReal) + (xReal * hImaginary);
        }
    }

    private static float ReadValue(ReadOnlySpan<byte> source, uint format, int index) =>
        format == AcmConvolution.FormatFloat
            ? BinaryPrimitives.ReadSingleLittleEndian(source[(index * sizeof(float))..])
            : (float)BinaryPrimitives.ReadHalfLittleEndian(source[(index * 2)..]);

    /// <summary>In-place radix-2 complex FFT; the forward direction uses e^(-2*pi*i*k*n/size), unscaled.</summary>
    internal static void Transform(Span<float> re, Span<float> im, bool inverse)
    {
        var size = re.Length;
        for (int i = 1, j = 0; i < size; i++)
        {
            var bit = size >> 1;
            for (; (j & bit) != 0; bit >>= 1)
            {
                j ^= bit;
            }

            j ^= bit;
            if (i < j)
            {
                (re[i], re[j]) = (re[j], re[i]);
                (im[i], im[j]) = (im[j], im[i]);
            }
        }

        var (cos, sin) = TwiddleTables.GetOrAdd(size, static s =>
        {
            var c = new float[s / 2];
            var si = new float[s / 2];
            for (var k = 0; k < s / 2; k++)
            {
                var angle = -2.0 * Math.PI * k / s;
                c[k] = (float)Math.Cos(angle);
                si[k] = (float)Math.Sin(angle);
            }

            return (c, si);
        });

        var direction = inverse ? -1f : 1f;
        for (var length = 2; length <= size; length <<= 1)
        {
            var half = length >> 1;
            var step = size / length;
            for (var start = 0; start < size; start += length)
            {
                for (var k = 0; k < half; k++)
                {
                    var wr = cos[k * step];
                    var wi = direction * sin[k * step];
                    var a = start + k;
                    var b = a + half;
                    var tr = (re[b] * wr) - (im[b] * wi);
                    var ti = (re[b] * wi) + (im[b] * wr);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
        }
    }

    private static T[] Fit<T>(ref T[] buffer, int length)
    {
        if (buffer.Length < length)
        {
            buffer = new T[length];
        }

        return buffer;
    }

    private sealed class ConvolutionScratch
    {
        public byte[] Histories = [];
        public byte[] Impulse = [];
        public float[] Block = [];
        public float[] Real = [];
        public float[] Imaginary = [];
        public float[] Accumulator = [];
        public float[] AccumulatorReal = [];
        public float[] AccumulatorImaginary = [];
        public float[] PartitionGains = [];
        public int[] PartitionBytes = [];
        public byte[] PartitionSizeRecords = [];
        public float[] Samples = [];
        public float[] Tail = [];
    }
}
