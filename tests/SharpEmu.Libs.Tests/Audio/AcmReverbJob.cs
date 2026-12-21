// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.Libs.Acm;

namespace SharpEmu.Libs.Tests.Audio;

/// <summary>One contiguous guest range backed by a byte array, with a bump allocator for job structures.</summary>
internal sealed class AcmArrayMemory : ICpuMemory
{
    private readonly ulong _base;
    private ulong _next;

    public AcmArrayMemory(ulong baseAddress, int size)
    {
        _base = baseAddress;
        _next = baseAddress;
        Storage = new byte[size];
    }

    public byte[] Storage { get; }

    private readonly List<(long Start, long End)> _halfRegions = [];

    /// <summary>Records that a range holds half-precision values (a spectrum in the half format).</summary>
    public void MarkHalves(ulong address, int size) =>
        _halfRegions.Add(((long)(address - _base), (long)(address - _base) + size));

    /// <summary>Whether the storage offset lies in a range of half-precision values.</summary>
    public bool HoldsHalves(int offset) => _halfRegions.Any(region => offset >= region.Start && offset < region.End);

    public ulong Allocate(int size)
    {
        var address = _next;
        _next += (ulong)((size + 0xFF) & ~0xFF);
        if (_next - _base > (ulong)Storage.Length)
        {
            throw new InvalidOperationException("The job does not fit its memory.");
        }

        return address;
    }

    public bool TryRead(ulong virtualAddress, Span<byte> destination)
    {
        if (!TryResolve(virtualAddress, destination.Length, out var offset))
        {
            return false;
        }

        Storage.AsSpan(offset, destination.Length).CopyTo(destination);
        return true;
    }

    public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source)
    {
        if (!TryResolve(virtualAddress, source.Length, out var offset))
        {
            return false;
        }

        source.CopyTo(Storage.AsSpan(offset, source.Length));
        return true;
    }

    /// <summary>When false, compares fail as on memory that cannot compare in place (the job must read instead).</summary>
    public bool SupportsCompare { get; set; } = true;

    public int Compares { get; private set; }

    public bool TryCompare(ulong virtualAddress, ReadOnlySpan<byte> expected, out bool equal)
    {
        equal = false;
        if (!SupportsCompare || !TryResolve(virtualAddress, expected.Length, out var offset))
        {
            return false;
        }

        Compares++;
        equal = XorCompare
            ? XorEqual(Storage.AsSpan(offset, expected.Length), expected)
            : Storage.AsSpan(offset, expected.Length).SequenceEqual(expected);
        return true;
    }

    /// <summary>
    /// Benches only: compare by OR-ing the XOR of 64-byte runs and testing once per 4 KiB, instead of SequenceEqual
    /// (whose per-vector mask test Rosetta 2 translates poorly), to estimate what a faster TryCompare in the guest
    /// memory layer would save the reverb.
    /// </summary>
    public bool XorCompare { get; set; }

    private static bool XorEqual(ReadOnlySpan<byte> left, ReadOnlySpan<byte> right)
    {
        ref var x = ref MemoryMarshal.GetReference(left);
        ref var y = ref MemoryMarshal.GetReference(right);
        var length = (nuint)left.Length;
        nuint index = 0;
        while (index + 64 <= length)
        {
            var end = Math.Min(length & ~(nuint)63, index + 4096);
            var difference = System.Runtime.Intrinsics.Vector128<byte>.Zero;
            for (; index < end; index += 64)
            {
                difference |= (System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref x, index) ^
                               System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref y, index)) |
                              (System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref x, index + 16) ^
                               System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref y, index + 16)) |
                              (System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref x, index + 32) ^
                               System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref y, index + 32)) |
                              (System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref x, index + 48) ^
                               System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref y, index + 48));
            }

            if (difference != System.Runtime.Intrinsics.Vector128<byte>.Zero)
            {
                return false;
            }
        }

        return left[(int)index..].SequenceEqual(right[(int)index..]);
    }

    public bool CanRead(ulong address, ulong size) =>
        size != 0 && size <= int.MaxValue && TryResolve(address, (int)size, out _);

    private bool TryResolve(ulong virtualAddress, int length, out int offset)
    {
        offset = 0;
        if (virtualAddress < _base || length < 0 || virtualAddress - _base > (ulong)(Storage.Length - length))
        {
            return false;
        }

        offset = (int)(virtualAddress - _base);
        return true;
    }
}

/// <summary>Guest addresses of one output's structures.</summary>
internal sealed record OutputLayout(ulong[] ImpulseEntries, ulong[] FilterBases, int[] FilterBytes)
{
    /// <summary>The output's array of tail pointers, one per output channel.</summary>
    public ulong Tails { get; set; }

    /// <summary>The output's array of output block pointers, one per output channel.</summary>
    public ulong OutputBlocks { get; set; }
}

/// <summary>The shape of one output of a shared-input convolution reverb job.</summary>
internal sealed record AcmReverbOutputSpec(
    int ImpulseChannels,
    int Partitions,
    uint Format,
    float Gain = 1f,
    bool GainTable = false,
    bool PartitionSizes = false,
    float[]? FixedPartitionGains = null,
    int NonFinitePartition = -1,
    bool FullPartitionSizes = false);

/// <summary>
/// Builds a sceAcm_ConvReverb_SharedInput job in guest memory, deterministic for a seed, and runs it block by
/// block: the same seed builds byte-identical memory, so two implementations can be compared on twin memories.
/// </summary>
internal sealed class AcmReverbJob
{
    private const ulong DefaultBase = 0x2_0000_0000;
    private readonly ulong _base;
    private readonly System.Random _random;
    private readonly ulong[] _inputBlocks;
    private readonly ulong _inputDescriptor;
    private readonly ulong _impulseDescriptors;
    private readonly ulong _outputDescriptors;
    private readonly ulong _gains;
    private readonly ulong _stack;
    private readonly int _outputCount;

    public AcmReverbJob(
        int seed,
        int blockSize,
        int partitions,
        int channels,
        uint format,
        IReadOnlyList<AcmReverbOutputSpec> outputs,
        bool outputGains = true,
        ulong baseAddress = DefaultBase)
    {
        _base = baseAddress;
        _random = new System.Random(seed);
        BlockSize = blockSize;
        _outputCount = outputs.Count;
        var binBytes = AcmConvolution.BinBytes(format);
        var bytes = 0L;
        bytes += (long)channels * ((partitions * blockSize * binBytes) + (blockSize * 4) + 0x400);
        foreach (var output in outputs)
        {
            var outputChannels = Math.Max(channels, output.ImpulseChannels);
            bytes += (long)output.ImpulseChannels *
                ((output.Partitions * blockSize * AcmConvolution.BinBytes(output.Format)) + (output.Partitions * 4) + 0x400);
            bytes += (long)outputChannels * ((blockSize * 8) + 0x400) + 0x1000;
        }

        Memory = new AcmArrayMemory(_base, (int)Math.Min(int.MaxValue - 64, bytes + 0x10000));

        // Input: history spectra start as stale memory, as a title's ring does.
        var historyChannels = Memory.Allocate(channels * 8);
        var inputBlocks = Memory.Allocate(channels * 8);
        _inputBlocks = new ulong[channels];
        for (var channel = 0; channel < channels; channel++)
        {
            var history = Memory.Allocate(partitions * blockSize * binBytes);
            FillSpectrum(history, partitions * blockSize, format, -1);
            Spectra.Add((history, partitions * blockSize * 2, format));
            if (format == AcmConvolution.FormatHalf)
            {
                Memory.MarkHalves(history, partitions * blockSize * binBytes);
            }

            var entry = Memory.Allocate(16);
            WriteUInt64(entry, history);
            WriteUInt64(historyChannels + (ulong)(channel * 8), entry);
            _inputBlocks[channel] = Memory.Allocate(blockSize * 4);
            WriteUInt64(inputBlocks + (ulong)(channel * 8), _inputBlocks[channel]);
        }

        _inputDescriptor = Memory.Allocate(0x28);
        WriteUInt32(_inputDescriptor, (uint)blockSize);
        WriteUInt32(_inputDescriptor + 4, (uint)partitions);
        WriteUInt32(_inputDescriptor + 8, (uint)channels);
        WriteUInt32(_inputDescriptor + 12, format);
        WriteUInt64(_inputDescriptor + 0x18, historyChannels);
        WriteUInt64(_inputDescriptor + 0x20, inputBlocks);

        _impulseDescriptors = Memory.Allocate(outputs.Count * 8);
        _outputDescriptors = Memory.Allocate(outputs.Count * 8);
        _gains = outputGains ? Memory.Allocate(outputs.Count * 4) : 0;
        for (var index = 0; index < outputs.Count; index++)
        {
            var spec = outputs[index];
            var impulseBinBytes = AcmConvolution.BinBytes(spec.Format);
            var impulseEntries = Memory.Allocate(spec.ImpulseChannels * 8);
            var layout = new OutputLayout(new ulong[spec.ImpulseChannels], new ulong[spec.ImpulseChannels],
                new int[spec.ImpulseChannels]);
            Outputs.Add(layout);
            for (var channel = 0; channel < spec.ImpulseChannels; channel++)
            {
                var sizes = new int[spec.Partitions];
                for (var partition = 0; partition < spec.Partitions; partition++)
                {
                    sizes[partition] = !spec.PartitionSizes || spec.FullPartitionSizes
                        ? blockSize
                        : _random.Next(4) switch
                        {
                            0 => 0,
                            1 => blockSize,
                            _ => _random.Next(1, blockSize + 1),
                        };
                }

                var total = sizes.Sum();
                var spectra = Memory.Allocate(Math.Max(1, total * impulseBinBytes));
                FillSpectrum(spectra, total, spec.Format, 0);
                if (total > 0)
                {
                    Spectra.Add((spectra, total * 2, spec.Format));
                }

                if (spec.NonFinitePartition >= 0 && spec.NonFinitePartition < spec.Partitions &&
                    sizes[spec.NonFinitePartition] > 0)
                {
                    var bin = sizes.Take(spec.NonFinitePartition).Sum() + _random.Next(sizes[spec.NonFinitePartition]);
                    var value = (_random.Next(3)) switch
                    {
                        0 => float.NaN,
                        1 => float.PositiveInfinity,
                        _ => float.NegativeInfinity,
                    };
                    var address = spectra + (ulong)(bin * impulseBinBytes) + (ulong)(_random.Next(2) * impulseBinBytes / 2);
                    if (spec.Format == AcmConvolution.FormatFloat)
                    {
                        WriteUInt32(address, BitConverter.SingleToUInt32Bits(value));
                    }
                    else
                    {
                        var half = new byte[2];
                        BinaryPrimitives.WriteHalfLittleEndian(half, (Half)value);
                        Write(address, half);
                    }
                }

                var entry = Memory.Allocate(16);
                WriteUInt64(entry, spectra);
                layout.ImpulseEntries[channel] = entry;
                layout.FilterBases[channel] = spectra;
                layout.FilterBytes[channel] = total * impulseBinBytes;
                if (spec.PartitionSizes)
                {
                    var records = Memory.Allocate(spec.Partitions * 4);
                    for (var partition = 0; partition < spec.Partitions; partition++)
                    {
                        var partitionBytes = (ushort)(sizes[partition] * impulseBinBytes);
                        WriteUInt16(records + (ulong)(partition * 4), partitionBytes);
                        WriteUInt16(records + (ulong)(partition * 4) + 2, partitionBytes);
                    }

                    WriteUInt64(entry + 8, records);
                }

                WriteUInt64(impulseEntries + (ulong)(channel * 8), entry);
            }

            var impulseDescriptor = Memory.Allocate(0x20);
            WriteUInt32(impulseDescriptor, (uint)blockSize);
            WriteUInt32(impulseDescriptor + 4, (uint)spec.Partitions);
            WriteUInt32(impulseDescriptor + 8, (uint)spec.ImpulseChannels);
            WriteUInt32(impulseDescriptor + 12, spec.Format);
            if (spec.GainTable || spec.FixedPartitionGains is not null)
            {
                var table = Memory.Allocate(spec.Partitions * 4);
                for (var partition = 0; partition < spec.Partitions; partition++)
                {
                    var gain = spec.FixedPartitionGains is { } fixedGains
                        ? fixedGains[partition % fixedGains.Length]
                        : _random.Next(6) switch
                        {
                            0 => 0f,
                            1 => 1f,
                            _ => (float)_random.NextDouble() * 2,
                        };
                    WriteUInt32(table + (ulong)(partition * 4), BitConverter.SingleToUInt32Bits(gain));
                }

                WriteUInt64(impulseDescriptor + 0x10, table);
            }

            WriteUInt64(impulseDescriptor + 0x18, impulseEntries);
            WriteUInt64(_impulseDescriptors + (ulong)(index * 8), impulseDescriptor);

            var outputChannels = Math.Max(channels, spec.ImpulseChannels);
            var tails = Memory.Allocate(outputChannels * 8);
            var outputBlocks = Memory.Allocate(outputChannels * 8);
            layout.Tails = tails;
            layout.OutputBlocks = outputBlocks;
            for (var channel = 0; channel < outputChannels; channel++)
            {
                var tail = Memory.Allocate(blockSize * 4);
                for (var i = 0; i < blockSize; i++)
                {
                    WriteUInt32(tail + (ulong)(i * 4), BitConverter.SingleToUInt32Bits(NextSample()));
                }

                WriteUInt64(tails + (ulong)(channel * 8), tail);
                WriteUInt64(outputBlocks + (ulong)(channel * 8), Memory.Allocate(blockSize * 4));
            }

            var outputDescriptor = Memory.Allocate(0x18);
            WriteUInt32(outputDescriptor, (uint)blockSize);
            WriteUInt32(outputDescriptor + 4, (uint)outputChannels);
            WriteUInt64(outputDescriptor + 8, tails);
            WriteUInt64(outputDescriptor + 0x10, outputBlocks);
            WriteUInt64(_outputDescriptors + (ulong)(index * 8), outputDescriptor);
            if (_gains != 0)
            {
                WriteUInt32(_gains + (ulong)(index * 4), BitConverter.SingleToUInt32Bits(spec.Gain));
            }
        }

        _stack = Memory.Allocate(0x40);
        WriteUInt64(_stack + 8, _outputDescriptors);
        Context = new CpuContext(Memory, Generation.Gen5);
    }

    public AcmArrayMemory Memory { get; }

    /// <summary>Where each output's structures live, in the order of the outputs.</summary>
    public List<OutputLayout> Outputs { get; } = [];

    /// <summary>Points an output channel's output block (or, with <paramref name="tail"/>, its tail) elsewhere.</summary>
    public void Redirect(int output, int channel, ulong address, bool tail = false) =>
        WriteUInt64((tail ? Outputs[output].Tails : Outputs[output].OutputBlocks) + (ulong)(channel * 8), address);

    /// <summary>Makes a filter channel read another channel's spectra (its impulse entry points there).</summary>
    public void ShareFilter(int output, int from, int to)
    {
        var layout = Outputs[output];
        layout.FilterBases[to] = layout.FilterBases[from];
        layout.FilterBytes[to] = layout.FilterBytes[from];
        WriteUInt64(layout.ImpulseEntries[to], layout.FilterBases[from]);
    }

    /// <summary>
    /// Moves a filter channel to a fresh copy (its impulse entry then points there) and changes one value of the copy,
    /// as a title that rebuilds a filter somewhere else would.
    /// </summary>
    public void MoveFilter(int output, int channel, float sample)
    {
        var layout = Outputs[output];
        var bytes = layout.FilterBytes[channel];
        var copy = new byte[bytes];
        if (bytes == 0 || !Memory.TryRead(layout.FilterBases[channel], copy))
        {
            throw new InvalidOperationException("The filter cannot be moved.");
        }

        var moved = Memory.Allocate(bytes);
        Write(moved, copy);
        var format = Spectra.First(spectrum => spectrum.Address == layout.FilterBases[channel]).Format;
        if (Memory.HoldsHalves((int)(layout.FilterBases[channel] - _base)))
        {
            Memory.MarkHalves(moved, bytes);
        }

        Spectra.Add((moved, bytes / (format == AcmConvolution.FormatFloat ? 4 : 2), format));
        Poke(Spectra.Count - 1, 0, sample);
        layout.FilterBases[channel] = moved;
        WriteUInt64(layout.ImpulseEntries[channel], moved);
    }

    public CpuContext Context { get; }

    public int BlockSize { get; }

    /// <summary>Every history ring and filter channel: address, value count (two per bin) and format.</summary>
    public List<(ulong Address, int Values, uint Format)> Spectra { get; } = [];

    /// <summary>Overwrites one value of a spectrum, as a title rewriting a filter or a ring between blocks would.</summary>
    public void Poke(int spectrum, int value, float sample)
    {
        var (address, values, format) = Spectra[spectrum % Spectra.Count];
        var index = value % values;
        if (format == AcmConvolution.FormatFloat)
        {
            WriteUInt32(address + (ulong)(index * 4), BitConverter.SingleToUInt32Bits(sample));
        }
        else
        {
            var half = new byte[2];
            BinaryPrimitives.WriteHalfLittleEndian(half, (Half)sample);
            Write(address + (ulong)(index * 2), half);
        }
    }

    /// <summary>Writes the next block of each input channel; a NaN or infinity now and then when asked, or silence.</summary>
    public void NextInput(bool nonFinite = false, bool silent = false)
    {
        foreach (var block in _inputBlocks)
        {
            for (var i = 0; i < BlockSize; i++)
            {
                var sample = silent ? 0f : nonFinite && _random.Next(BlockSize * 2) == 0 ? float.NaN : NextSample();
                WriteUInt32(block + (ulong)(i * 4), BitConverter.SingleToUInt32Bits(sample));
            }
        }
    }

    /// <summary>Runs one block through the export, or through the given implementation.</summary>
    public int Run(Func<CpuContext, int>? export = null)
    {
        Context[CpuRegister.Rdi] = 0;
        Context[CpuRegister.Rsi] = 1;
        Context[CpuRegister.Rdx] = _inputDescriptor;
        Context[CpuRegister.Rcx] = (ulong)_outputCount;
        Context[CpuRegister.R8] = _impulseDescriptors;
        Context[CpuRegister.R9] = _gains;
        Context[CpuRegister.Rsp] = _stack;
        return (export ?? AcmExports.AcmConvReverbSharedInput)(Context);
    }

    private float NextSample() => (float)((_random.NextDouble() * 2) - 1);

    private void FillSpectrum(ulong address, int bins, uint format, int seedShift)
    {
        var values = new float[bins * 2];
        for (var i = 0; i < values.Length; i++)
        {
            values[i] = (float)((_random.NextDouble() * 2) - 1) * (seedShift < 0 ? 8 : 0.05f);
        }

        if (format == AcmConvolution.FormatFloat)
        {
            Write(address, MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
            return;
        }

        var halves = new Half[values.Length];
        for (var i = 0; i < values.Length; i++)
        {
            halves[i] = (Half)values[i];
        }

        Write(address, MemoryMarshal.AsBytes(halves.AsSpan()).ToArray());
    }

    private void Write(ulong address, byte[] bytes)
    {
        if (!Memory.TryWrite(address, bytes))
        {
            throw new InvalidOperationException("Job write outside its memory.");
        }
    }

    private void WriteUInt16(ulong address, ushort value)
    {
        var bytes = new byte[2];
        BinaryPrimitives.WriteUInt16LittleEndian(bytes, value);
        Write(address, bytes);
    }

    private void WriteUInt32(ulong address, uint value)
    {
        var bytes = new byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, value);
        Write(address, bytes);
    }

    private void WriteUInt64(ulong address, ulong value)
    {
        var bytes = new byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(bytes, value);
        Write(address, bytes);
    }
}
