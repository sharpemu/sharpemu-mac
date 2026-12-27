// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Acm;
using Xunit;

namespace SharpEmu.Libs.Tests.Audio;

/// <summary>
/// sceAcm_FFT in the form a title builds its reverb filters with, against a plain discrete Fourier transform and, with
/// the reverb that reads the filters, against a plain convolution in double precision.
/// </summary>
[Collection(AcmStateCollection.Name)]
public sealed class AcmForwardFftTests : IDisposable
{
    private readonly int _switch = LiveSwitches.AcmReverbThread.Value;

    public AcmForwardFftTests() => AcmExports.ResetForTests();

    public void Dispose()
    {
        LiveSwitches.AcmReverbThread.SetNow(_switch);
        AcmExports.ResetForTests();
    }

    /// <summary>The call's arguments and structures in a guest memory.</summary>
    private sealed class FftCall(AcmArrayMemory memory, uint points, ulong[] inputs, uint outputFormat, ulong[] outputs)
    {
        public uint Points { get; set; } = points;
        public uint InputFormat { get; set; } = AcmConvolution.FormatFloat;
        public uint OutputFormat { get; set; } = outputFormat;
        public uint Flag { get; set; } = 1;
        public ulong Built { get; private set; }

        // Another address for the table of input pointers than the one that holds them.
        public ulong? InputTable { get; set; }

        public int Run()
        {
            var info = memory.Allocate(24);
            Write(memory, info, memory.Allocate(0x240));
            Write(memory, info + 8, 0);
            Write(memory, info + 16, 0x240);
            var from = memory.Allocate(inputs.Length * 8);
            var to = memory.Allocate(outputs.Length * 8);
            for (var block = 0; block < inputs.Length; block++)
            {
                Write(memory, from + (ulong)(block * 8), inputs[block]);
                Write(memory, to + (ulong)(block * 8), outputs[block]);
            }

            var stack = memory.Allocate(0x40);
            Write(memory, stack + 8, to);
            Write(memory, stack + 16, Flag);
            var ctx = new CpuContext(memory, Generation.Gen5);
            ctx[CpuRegister.Rdi] = info;
            ctx[CpuRegister.Rsi] = Points;
            ctx[CpuRegister.Rdx] = (ulong)inputs.Length;
            ctx[CpuRegister.Rcx] = InputFormat;
            ctx[CpuRegister.R8] = InputTable ?? from;
            ctx[CpuRegister.R9] = OutputFormat;
            ctx[CpuRegister.Rsp] = stack;
            var result = AcmExports.AcmFft(ctx);
            Built = Read(memory, info + 8);
            return result;
        }
    }

    [Theory]
    [InlineData(32, AcmConvolution.FormatFloat)]
    [InlineData(512, AcmConvolution.FormatFloat)]
    [InlineData(512, AcmConvolution.FormatHalf)]
    [InlineData(2048, AcmConvolution.FormatHalf)]
    public void WritesTheSpectraOfTheZeroPaddedBlocks(int points, uint format)
    {
        const int Blocks = 3;
        const byte Untouched = 0xA5;
        var n = points / 2;
        var spectrumBytes = n * AcmConvolution.BinBytes(format);
        var memory = new AcmArrayMemory(0x2_0000_0000, 0x40000);
        var samples = memory.Allocate(Blocks * n * sizeof(float));
        // A gap after each spectrum shows a write past its N bins.
        var spectra = memory.Allocate(Blocks * (spectrumBytes + 64));
        Range(memory, spectra, Blocks * (spectrumBytes + 64)).Fill(Untouched);
        var values = Noise(points, Blocks * n);
        MemoryMarshal.AsBytes(values.AsSpan()).CopyTo(Range(memory, samples, Blocks * n * sizeof(float)));

        var call = new FftCall(
            memory, (uint)points,
            [.. Enumerable.Range(0, Blocks).Select(block => samples + (ulong)(block * n * sizeof(float)))], format,
            [.. Enumerable.Range(0, Blocks).Select(block => spectra + (ulong)(block * (spectrumBytes + 64)))]);
        Assert.Equal(0, call.Run());
        Assert.Equal(256UL, call.Built);

        for (var block = 0; block < Blocks; block++)
        {
            var input = values.AsSpan(block * n, n);
            var bytes = Range(memory, spectra + (ulong)(block * (spectrumBytes + 64)), spectrumBytes + 64);
            var scale = 0.0;
            foreach (var value in input)
            {
                scale += Math.Abs(value);
            }

            for (var bin = 0; bin < n; bin++)
            {
                var (real, imaginary) = PlainBin(input, bin, points);
                AssertNear(real, ReadValue(bytes, format, 2 * bin), scale, format, $"block {block}, bin {bin}, real");
                AssertNear(
                    bin == 0 ? 0 : imaginary, ReadValue(bytes, format, (2 * bin) + 1), scale, format,
                    $"block {block}, bin {bin}, imaginary");
            }

            Assert.Equal(-1, bytes[spectrumBytes..].IndexOfAnyExcept(Untouched));
        }
    }

    public static TheoryData<uint, uint, uint, uint> UnknownForms() => new()
    {
        // points, input format, output format, flag
        { 512, 1, 0, 1 },
        { 512, 0, 2, 1 },
        { 512, 0, 0, 0 },
        { 500, 0, 0, 1 },
        { 16, 0, 0, 1 },
        { 16384, 0, 0, 1 },
    };

    [Theory]
    [MemberData(nameof(UnknownForms))]
    public void AnUnknownFormIsCountedAndWritesNothing(uint points, uint inputFormat, uint outputFormat, uint flag)
    {
        var memory = new AcmArrayMemory(0x2_0000_0000, 0x40000);
        var samples = memory.Allocate(0x8000);
        var spectrum = memory.Allocate(0x8000);
        MemoryMarshal.AsBytes(Noise(1, 0x2000).AsSpan()).CopyTo(Range(memory, samples, 0x8000));
        var refused = AcmReverbStats.RefusedTransforms;
        var call = new FftCall(memory, points, [samples], outputFormat, [spectrum]) { InputFormat = inputFormat, Flag = flag };

        // The submission still succeeds and takes its packet: titles stop on a submission that fails.
        Assert.Equal(0, call.Run());
        Assert.Equal(256UL, call.Built);
        Assert.Equal(-1, Range(memory, spectrum, 0x8000).IndexOfAnyExcept((byte)0));
        Assert.Equal(refused + 1, AcmReverbStats.RefusedTransforms);
    }

    /// <summary>
    /// A block without memory is left out and counted; the call still succeeds and takes its packet, as titles stop on a
    /// submission that fails, and the blocks around it are transformed.
    /// </summary>
    [Theory]
    [InlineData(0UL, false)]
    [InlineData(0x10UL, false)]
    [InlineData(0UL, true)]
    [InlineData(0x10UL, true)]
    public void ABlockThatCannotBeReadOrWrittenIsLeftOutAndCounted(ulong missing, bool isOutput)
    {
        var memory = new AcmArrayMemory(0x2_0000_0000, 0x10000);
        var samples = memory.Allocate(0x400);
        MemoryMarshal.AsBytes(Noise(2, 0x100).AsSpan()).CopyTo(Range(memory, samples, 0x400));
        ulong[] spectra = [memory.Allocate(0x800), memory.Allocate(0x800), memory.Allocate(0x800)];
        ulong[] inputs = [samples, isOutput ? samples : missing, samples];
        ulong[] outputs = [spectra[0], isOutput ? missing : spectra[1], spectra[2]];
        var refused = AcmReverbStats.RefusedTransforms;

        var call = new FftCall(memory, 512, inputs, AcmConvolution.FormatFloat, outputs);
        Assert.Equal(0, call.Run());
        Assert.Equal(256UL, call.Built);
        Assert.Equal(refused + 1, AcmReverbStats.RefusedTransforms);
        Assert.NotEqual(-1, Range(memory, spectra[0], 0x800).IndexOfAnyExcept((byte)0));
        Assert.Equal(-1, Range(memory, spectra[1], 0x800).IndexOfAnyExcept((byte)0));
        Assert.True(Range(memory, spectra[0], 0x800).SequenceEqual(Range(memory, spectra[2], 0x800)));
    }

    /// <summary>The same for a call whose pointer tables are not there: nothing is written.</summary>
    [Fact]
    public void MissingBlockPointersAreCountedAndTheCallSucceeds()
    {
        var memory = new AcmArrayMemory(0x2_0000_0000, 0x10000);
        var samples = memory.Allocate(0x400);
        var spectrum = memory.Allocate(0x800);
        var refused = AcmReverbStats.RefusedTransforms;
        var call = new FftCall(memory, 512, [samples], AcmConvolution.FormatFloat, [spectrum]) { InputTable = 0 };
        Assert.Equal(0, call.Run());
        Assert.Equal(256UL, call.Built);
        Assert.Equal(refused + 1, AcmReverbStats.RefusedTransforms);
    }

    /// <summary>
    /// An impulse response through sceAcm_FFT and then the reverb is the convolution with that impulse response. The
    /// expected output is summed sample by sample in double precision, less the one term the stored spectra do not have:
    /// the bin at the Nyquist frequency. The error allowed is relative to the output's energy.
    /// </summary>
    [Theory]
    [InlineData(AcmConvolution.FormatFloat, 1e-6)]
    [InlineData(AcmConvolution.FormatHalf, 5e-4)]
    public void TheReverbConvolvesWithTheTransformedImpulseResponse(uint format, double bound)
    {
        const int N = 256;
        const int Partitions = 5;
        const int Blocks = 9;
        const int Frames = (Partitions * N) - 100;
        LiveSwitches.AcmReverbThread.SetNow(0);
        var job = new AcmReverbJob(21, N, Partitions, 1, format, [new AcmReverbOutputSpec(1, Partitions, format)]);
        var memory = job.Memory;
        var spectrumBytes = N * AcmConvolution.BinBytes(format);

        // The impulse response decays, and ends inside its last block: the title leaves zeros behind it.
        var response = Noise(4, Partitions * N);
        for (var i = 0; i < response.Length; i++)
        {
            response[i] = i < Frames ? response[i] * MathF.Exp(-i / 400f) : 0f;
        }

        var samples = memory.Allocate(response.Length * sizeof(float));
        MemoryMarshal.AsBytes(response.AsSpan()).CopyTo(Range(memory, samples, response.Length * sizeof(float)));
        var call = new FftCall(
            memory, 2 * N,
            [.. Enumerable.Range(0, Partitions).Select(partition => samples + (ulong)(partition * N * sizeof(float)))], format,
            [.. Enumerable.Range(0, Partitions).Select(partition => job.Outputs[0].FilterBases[0] + (ulong)(partition * spectrumBytes))]);
        Assert.Equal(0, call.Run());

        var outputAddress = Read(memory, job.Outputs[0].OutputBlocks);
        var tailAddress = Read(memory, job.Outputs[0].Tails);
        Range(memory, tailAddress, N * sizeof(float)).Clear();
        var inputs = new List<float[]>();
        var error = 0.0;
        var energy = 0.0;
        for (var block = 0; block < Blocks; block++)
        {
            job.NextInput();
            inputs.Add(MemoryMarshal.Cast<byte, float>(Range(memory, job.InputBlock(0), N * sizeof(float))).ToArray());
            Assert.Equal(0, job.Run());
            var expected = new double[N];
            for (var partition = 0; partition < Partitions; partition++)
            {
                var filter = response.AsSpan(partition * N, N);
                if (block - partition >= 0)
                {
                    AddPlainConvolution(inputs[block - partition], filter, 0, expected);
                }

                if (block - 1 - partition >= 0)
                {
                    AddPlainConvolution(inputs[block - 1 - partition], filter, N, expected);
                }
            }

            var actual = MemoryMarshal.Cast<byte, float>(Range(memory, outputAddress, N * sizeof(float)));
            for (var i = 0; i < N; i++)
            {
                error += (actual[i] - expected[i]) * (actual[i] - expected[i]);
                energy += expected[i] * expected[i];
            }
        }

        var relative = Math.Sqrt(error / energy);
        Assert.True(relative < bound, $"relative error {relative:E2}");
    }

    /// <summary>
    /// A reverb staged before the call still reads the filter the call overwrites, as it did when it ran in its own call.
    /// </summary>
    [Fact]
    public void AnEarlierReverbReadsTheFilterBeforeItIsOverwritten()
    {
        const int N = 64;
        const int Partitions = 4;
        var stagedJobs = new List<byte[]>();
        foreach (var worker in new[] { 0, 1 })
        {
            AcmExports.ResetForTests();
            LiveSwitches.AcmReverbThread.SetNow(worker);
            var job = new AcmReverbJob(
                31, N, Partitions, 1, AcmConvolution.FormatHalf,
                [new AcmReverbOutputSpec(2, Partitions, AcmConvolution.FormatHalf)]);
            var info = job.Memory.Allocate(24);
            Write(job.Memory, info, job.Memory.Allocate(0x1000));
            Write(job.Memory, info + 8, 0);
            Write(job.Memory, info + 16, 0x1000);
            job.NextInput();
            Assert.Equal(0, job.Run(batchInfo: info));

            var samples = job.Memory.Allocate(N * sizeof(float));
            MemoryMarshal.AsBytes(Noise(6, N).AsSpan()).CopyTo(Range(job.Memory, samples, N * sizeof(float)));
            Assert.Equal(0, new FftCall(
                job.Memory, 2 * N, [samples], AcmConvolution.FormatHalf, [job.Outputs[0].FilterBases[0]]).Run());
            stagedJobs.Add((byte[])job.Memory.Storage.Clone());
        }

        Assert.Equal(stagedJobs[0], stagedJobs[1]);
    }

    // output[i] += (input * filter)[from + i], both N samples long, less the convolution's Nyquist bin.
    private static void AddPlainConvolution(ReadOnlySpan<float> input, ReadOnlySpan<float> filter, int from, Span<double> output)
    {
        var n = input.Length;
        double inputNyquist = 0;
        double filterNyquist = 0;
        for (var i = 0; i < n; i++)
        {
            var sign = (i & 1) == 0 ? 1 : -1;
            inputNyquist += sign * (double)input[i];
            filterNyquist += sign * (double)filter[i];
        }

        for (var i = 0; i < output.Length; i++)
        {
            var at = from + i;
            var sum = 0.0;
            for (var j = Math.Max(0, at - n + 1); j <= Math.Min(at, n - 1); j++)
            {
                sum += (double)input[j] * filter[at - j];
            }

            output[i] += sum - (((at & 1) == 0 ? 1 : -1) * inputNyquist * filterNyquist / (2 * n));
        }
    }

    private static (double Real, double Imaginary) PlainBin(ReadOnlySpan<float> block, int bin, int points)
    {
        double real = 0;
        double imaginary = 0;
        for (var i = 0; i < block.Length; i++)
        {
            var angle = -2 * Math.PI * ((long)i * bin % points) / points;
            real += block[i] * Math.Cos(angle);
            imaginary += block[i] * Math.Sin(angle);
        }

        return (real, imaginary);
    }

    // The transform's rounding is relative to the block's magnitude; a half adds half a step of its own.
    private static void AssertNear(double expected, double actual, double scale, uint format, string what)
    {
        var bound = 1e-6 * scale;
        if (format == AcmConvolution.FormatHalf)
        {
            bound += (Math.Abs(expected) / 2048) + (1.0 / (1 << 25));
        }

        Assert.True(Math.Abs(expected - actual) <= bound, $"{what}: expected {expected}, got {actual}");
    }

    private static double ReadValue(ReadOnlySpan<byte> spectrum, uint format, int index) =>
        format == AcmConvolution.FormatFloat
            ? BinaryPrimitives.ReadSingleLittleEndian(spectrum[(index * 4)..])
            : (double)BinaryPrimitives.ReadHalfLittleEndian(spectrum[(index * 2)..]);

    private static float[] Noise(int seed, int count)
    {
        var random = new System.Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ => (float)((random.NextDouble() * 2) - 1))];
    }

    private static Span<byte> Range(AcmArrayMemory memory, ulong address, int length) =>
        memory.Storage.AsSpan((int)(address - memory.Base), length);

    private static ulong Read(AcmArrayMemory memory, ulong address) =>
        BinaryPrimitives.ReadUInt64LittleEndian(Range(memory, address, 8));

    private static void Write(AcmArrayMemory memory, ulong address, ulong value) =>
        BinaryPrimitives.WriteUInt64LittleEndian(Range(memory, address, 8), value);
}
