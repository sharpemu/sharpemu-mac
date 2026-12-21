// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace SharpEmu.Libs.Acm;

/// <summary>
/// Uniformly partitioned overlap-add convolution as the ACM convolution reverb runs it. A block of N samples is
/// transformed with a 2N-point FFT (the block zero-padded), and N bins are kept: bin 0 holds the DC term with a zero
/// imaginary part and the Nyquist term is dropped, as the title prepares its impulse response the same way. Impulse
/// response partitions hold the e^(-i) transform (FMOD transforms with e^(+i) and stores the conjugate), so a block's
/// output spectrum is the sum over partitions p of X[now - p] * H[p]. The 2N-point inverse gives N output samples plus
/// N tail samples carried to the next block.
/// </summary>
/// <remarks>
/// The kernels are vectorised for the widths the host accelerates. The x64 process runs under Rosetta 2 without AVX
/// (Vector256 is not accelerated there, nor on arm64), so Vector128 is the width that matters. Every vector path
/// performs the scalar path's operations in the scalar path's order, one lane per element, so all paths give the same
/// bits for finite data; <see cref="AcmConvReverbReference"/> holds the scalar originals the tests compare against.
/// </remarks>
internal static class AcmConvolution
{
    internal const uint FormatFloat = 0;
    internal const uint FormatHalf = 1;

    private static readonly ConcurrentDictionary<int, FftPlan> Plans = new();

    internal static int BinBytes(uint format) => format == FormatFloat ? 8 : 4;

    internal static bool IsSupportedFormat(uint format) => format is FormatFloat or FormatHalf;

    internal static bool IsFiniteSpectrum(ReadOnlySpan<byte> spectrum, uint format) =>
        format == FormatFloat
            ? !AnyHasAllBitsSet(MemoryMarshal.Cast<byte, uint>(spectrum), 0x7F80_0000u)
            : !AnyHasAllBitsSet(MemoryMarshal.Cast<byte, ushort>(spectrum), (ushort)0x7C00);

    private static bool AnyHasAllBitsSet<T>(ReadOnlySpan<T> values, T mask)
        where T : unmanaged, IBinaryInteger<T>
    {
        var index = 0;
        ref var start = ref MemoryMarshal.GetReference(values);
        if (Vector256.IsHardwareAccelerated)
        {
            var masks = Vector256.Create(mask);
            for (; index <= values.Length - Vector256<T>.Count; index += Vector256<T>.Count)
            {
                if (Vector256.EqualsAny(Vector256.LoadUnsafe(ref start, (nuint)index) & masks, masks))
                {
                    return true;
                }
            }
        }
        else if (Vector128.IsHardwareAccelerated)
        {
            var masks = Vector128.Create(mask);
            var count = Vector128<T>.Count;
            for (; index <= values.Length - (4 * count); index += 4 * count)
            {
                var hits =
                    Vector128.Equals(Vector128.LoadUnsafe(ref start, (nuint)index) & masks, masks) |
                    Vector128.Equals(Vector128.LoadUnsafe(ref start, (nuint)(index + count)) & masks, masks) |
                    Vector128.Equals(Vector128.LoadUnsafe(ref start, (nuint)(index + (2 * count))) & masks, masks) |
                    Vector128.Equals(Vector128.LoadUnsafe(ref start, (nuint)(index + (3 * count))) & masks, masks);
                if (hits != Vector128<T>.Zero)
                {
                    return true;
                }
            }

            for (; index <= values.Length - count; index += count)
            {
                if (Vector128.EqualsAny(Vector128.LoadUnsafe(ref start, (nuint)index) & masks, masks))
                {
                    return true;
                }
            }
        }

        for (; index < values.Length; index++)
        {
            if ((Unsafe.Add(ref start, index) & mask) == mask)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Whether every value is a zero of either sign.</summary>
    internal static bool IsZero(ReadOnlySpan<float> values) =>
        !AnyNonZeroBits(MemoryMarshal.Cast<float, uint>(values), 0x7FFF_FFFFu);

    /// <summary>Whether any value is -0 (only the sign bit set).</summary>
    internal static bool ContainsNegativeZero(ReadOnlySpan<float> values)
    {
        var bits = MemoryMarshal.Cast<float, uint>(values);
        ref var start = ref MemoryMarshal.GetReference(bits);
        var index = 0;
        if (Vector128.IsHardwareAccelerated)
        {
            var negativeZero = Vector128.Create(0x8000_0000u);
            for (; index <= bits.Length - Vector128<uint>.Count; index += Vector128<uint>.Count)
            {
                if (Vector128.EqualsAny(Vector128.LoadUnsafe(ref start, (nuint)index), negativeZero))
                {
                    return true;
                }
            }
        }

        for (; index < bits.Length; index++)
        {
            if (Unsafe.Add(ref start, index) == 0x8000_0000u)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>The largest magnitude among finite values (NaN lanes are ignored by the caller's finite check).</summary>
    internal static float MaxMagnitude(ReadOnlySpan<float> values)
    {
        var bits = MemoryMarshal.Cast<float, uint>(values);
        ref var start = ref MemoryMarshal.GetReference(bits);
        var index = 0;
        // A finite magnitude orders like its bit pattern, so the largest one is an integer maximum.
        var largest = 0u;
        if (Vector128.IsHardwareAccelerated)
        {
            var mask = Vector128.Create(0x7FFF_FFFFu);
            var lanes = Vector128<uint>.Zero;
            for (; index <= bits.Length - Vector128<uint>.Count; index += Vector128<uint>.Count)
            {
                lanes = Vector128.Max(lanes, Vector128.LoadUnsafe(ref start, (nuint)index) & mask);
            }

            for (var lane = 0; lane < Vector128<uint>.Count; lane++)
            {
                largest = Math.Max(largest, lanes.GetElement(lane));
            }
        }

        for (; index < bits.Length; index++)
        {
            largest = Math.Max(largest, Unsafe.Add(ref start, index) & 0x7FFF_FFFFu);
        }

        return BitConverter.UInt32BitsToSingle(largest);
    }

    private static bool AnyNonZeroBits(ReadOnlySpan<uint> values, uint mask)
    {
        ref var start = ref MemoryMarshal.GetReference(values);
        var index = 0;
        if (Vector128.IsHardwareAccelerated)
        {
            var masks = Vector128.Create(mask);
            var any = Vector128<uint>.Zero;
            for (; index <= values.Length - Vector128<uint>.Count; index += Vector128<uint>.Count)
            {
                any |= Vector128.LoadUnsafe(ref start, (nuint)index) & masks;
            }

            if (any != Vector128<uint>.Zero)
            {
                return true;
            }
        }

        for (; index < values.Length; index++)
        {
            if ((Unsafe.Add(ref start, index) & mask) != 0)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Widens a spectrum of interleaved (real, imaginary) bins stored in <paramref name="format"/> into its real parts
    /// followed by its imaginary parts, exactly.
    /// </summary>
    internal static void Deinterleave(ReadOnlySpan<byte> spectrum, uint format, Span<float> destination)
    {
        var values = spectrum.Length / (format == FormatFloat ? sizeof(float) : sizeof(ushort));
        var bins = values / 2;
        if (destination.Length != values)
        {
            throw new ArgumentException("The destination must hold every value.", nameof(destination));
        }

        Span<float> interleaved = values <= 8192 ? stackalloc float[values] : new float[values];
        if (format == FormatFloat)
        {
            MemoryMarshal.Cast<byte, float>(spectrum).CopyTo(interleaved);
        }
        else
        {
            HalfToSingle(spectrum, interleaved);
        }

        for (var bin = 0; bin < bins; bin++)
        {
            destination[bin] = interleaved[2 * bin];
            destination[bins + bin] = interleaved[(2 * bin) + 1];
        }
    }

    /// <summary>
    /// <see cref="MultiplyAccumulate(ReadOnlySpan{byte}, uint, ReadOnlySpan{byte}, uint, float, Span{float})"/> on
    /// split real and imaginary parts: the same operations on each bin in the same order, so the same bits, without
    /// the lane shuffles interleaved bins need.
    /// </summary>
    internal static void MultiplyAccumulatePlanar(
        ReadOnlySpan<float> inputReal,
        ReadOnlySpan<float> inputImaginary,
        ReadOnlySpan<float> filterReal,
        ReadOnlySpan<float> filterImaginary,
        float gain,
        Span<float> accumulatorReal,
        Span<float> accumulatorImaginary)
    {
        var bins = accumulatorReal.Length;
        if (inputReal.Length != bins || inputImaginary.Length != bins || filterReal.Length != bins ||
            filterImaginary.Length != bins || accumulatorImaginary.Length != bins)
        {
            throw new ArgumentException("The spectra and the accumulator must hold the same number of bins.");
        }

        ref var xr = ref MemoryMarshal.GetReference(inputReal);
        ref var xi = ref MemoryMarshal.GetReference(inputImaginary);
        ref var hr = ref MemoryMarshal.GetReference(filterReal);
        ref var hi = ref MemoryMarshal.GetReference(filterImaginary);
        ref var ar = ref MemoryMarshal.GetReference(accumulatorReal);
        ref var ai = ref MemoryMarshal.GetReference(accumulatorImaginary);
        var index = 0;
        if (Vector128.IsHardwareAccelerated)
        {
            var scale = Vector128.Create(gain);
            for (; index <= bins - Vector128<float>.Count; index += Vector128<float>.Count)
            {
                var offset = (nuint)index;
                var xReal = Vector128.LoadUnsafe(ref xr, offset);
                var xImaginary = Vector128.LoadUnsafe(ref xi, offset);
                var hReal = Vector128.LoadUnsafe(ref hr, offset) * scale;
                var hImaginary = Vector128.LoadUnsafe(ref hi, offset) * scale;
                (Vector128.LoadUnsafe(ref ar, offset) + ((xReal * hReal) - (xImaginary * hImaginary)))
                    .StoreUnsafe(ref ar, offset);
                (Vector128.LoadUnsafe(ref ai, offset) + ((xImaginary * hReal) + (xReal * hImaginary)))
                    .StoreUnsafe(ref ai, offset);
            }
        }

        for (; index < bins; index++)
        {
            var xReal = Unsafe.Add(ref xr, index);
            var xImaginary = Unsafe.Add(ref xi, index);
            var hReal = gain * Unsafe.Add(ref hr, index);
            var hImaginary = gain * Unsafe.Add(ref hi, index);
            Unsafe.Add(ref ar, index) += (xReal * hReal) - (xImaginary * hImaginary);
            Unsafe.Add(ref ai, index) += (xImaginary * hReal) + (xReal * hImaginary);
        }
    }

    /// <summary>
    /// One filter channel of a shared mix: its split spectrum for a partition, the partition gain, and its accumulator.
    /// </summary>
    internal readonly ref struct PlanarMix(
        ReadOnlySpan<float> filterReal,
        ReadOnlySpan<float> filterImaginary,
        float gain,
        Span<float> accumulatorReal,
        Span<float> accumulatorImaginary)
    {
        internal readonly ReadOnlySpan<float> FilterReal = filterReal;
        internal readonly ReadOnlySpan<float> FilterImaginary = filterImaginary;
        internal readonly float Gain = gain;
        internal readonly Span<float> AccumulatorReal = accumulatorReal;
        internal readonly Span<float> AccumulatorImaginary = accumulatorImaginary;

        internal void Check(int bins)
        {
            if (FilterReal.Length != bins || FilterImaginary.Length != bins || AccumulatorReal.Length != bins ||
                AccumulatorImaginary.Length != bins)
            {
                throw new ArgumentException("The spectra and the accumulators must hold the same number of bins.");
            }
        }
    }

    /// <summary>
    /// <see cref="MultiplyAccumulatePlanar"/> for two filter channels that read the same input spectrum, which is loaded
    /// once for both. Each channel gets exactly the operations, in the same order, that its own call would do.
    /// </summary>
    internal static void MultiplyAccumulatePlanar(
        ReadOnlySpan<float> inputReal, ReadOnlySpan<float> inputImaginary, in PlanarMix first, in PlanarMix second)
    {
        var bins = inputReal.Length;
        if (inputImaginary.Length != bins)
        {
            throw new ArgumentException("The input spectrum's parts must hold the same number of bins.");
        }

        first.Check(bins);
        second.Check(bins);
        ref var xr = ref MemoryMarshal.GetReference(inputReal);
        ref var xi = ref MemoryMarshal.GetReference(inputImaginary);
        ref var ar0 = ref MemoryMarshal.GetReference(first.AccumulatorReal);
        ref var ai0 = ref MemoryMarshal.GetReference(first.AccumulatorImaginary);
        ref var hr0 = ref MemoryMarshal.GetReference(first.FilterReal);
        ref var hi0 = ref MemoryMarshal.GetReference(first.FilterImaginary);
        ref var ar1 = ref MemoryMarshal.GetReference(second.AccumulatorReal);
        ref var ai1 = ref MemoryMarshal.GetReference(second.AccumulatorImaginary);
        ref var hr1 = ref MemoryMarshal.GetReference(second.FilterReal);
        ref var hi1 = ref MemoryMarshal.GetReference(second.FilterImaginary);
        var index = 0;
        if (Vector128.IsHardwareAccelerated)
        {
            var scale0 = Vector128.Create(first.Gain);
            var scale1 = Vector128.Create(second.Gain);
            for (; index <= bins - Vector128<float>.Count; index += Vector128<float>.Count)
            {
                var offset = (nuint)index;
                var xReal = Vector128.LoadUnsafe(ref xr, offset);
                var xImaginary = Vector128.LoadUnsafe(ref xi, offset);
                MixLanes(xReal, xImaginary, scale0, ref hr0, ref hi0, ref ar0, ref ai0, offset);
                MixLanes(xReal, xImaginary, scale1, ref hr1, ref hi1, ref ar1, ref ai1, offset);
            }
        }

        for (; index < bins; index++)
        {
            MixScalar(Unsafe.Add(ref xr, index), Unsafe.Add(ref xi, index), first.Gain, ref hr0, ref hi0, ref ar0, ref ai0, index);
            MixScalar(Unsafe.Add(ref xr, index), Unsafe.Add(ref xi, index), second.Gain, ref hr1, ref hi1, ref ar1, ref ai1, index);
        }
    }

    /// <summary>The four-channel form of the shared <see cref="MultiplyAccumulatePlanar"/>.</summary>
    internal static void MultiplyAccumulatePlanar(
        ReadOnlySpan<float> inputReal,
        ReadOnlySpan<float> inputImaginary,
        in PlanarMix first,
        in PlanarMix second,
        in PlanarMix third,
        in PlanarMix fourth)
    {
        var bins = inputReal.Length;
        if (inputImaginary.Length != bins)
        {
            throw new ArgumentException("The input spectrum's parts must hold the same number of bins.");
        }

        first.Check(bins);
        second.Check(bins);
        third.Check(bins);
        fourth.Check(bins);
        ref var xr = ref MemoryMarshal.GetReference(inputReal);
        ref var xi = ref MemoryMarshal.GetReference(inputImaginary);
        ref var ar0 = ref MemoryMarshal.GetReference(first.AccumulatorReal);
        ref var ai0 = ref MemoryMarshal.GetReference(first.AccumulatorImaginary);
        ref var hr0 = ref MemoryMarshal.GetReference(first.FilterReal);
        ref var hi0 = ref MemoryMarshal.GetReference(first.FilterImaginary);
        ref var ar1 = ref MemoryMarshal.GetReference(second.AccumulatorReal);
        ref var ai1 = ref MemoryMarshal.GetReference(second.AccumulatorImaginary);
        ref var hr1 = ref MemoryMarshal.GetReference(second.FilterReal);
        ref var hi1 = ref MemoryMarshal.GetReference(second.FilterImaginary);
        ref var ar2 = ref MemoryMarshal.GetReference(third.AccumulatorReal);
        ref var ai2 = ref MemoryMarshal.GetReference(third.AccumulatorImaginary);
        ref var hr2 = ref MemoryMarshal.GetReference(third.FilterReal);
        ref var hi2 = ref MemoryMarshal.GetReference(third.FilterImaginary);
        ref var ar3 = ref MemoryMarshal.GetReference(fourth.AccumulatorReal);
        ref var ai3 = ref MemoryMarshal.GetReference(fourth.AccumulatorImaginary);
        ref var hr3 = ref MemoryMarshal.GetReference(fourth.FilterReal);
        ref var hi3 = ref MemoryMarshal.GetReference(fourth.FilterImaginary);
        var index = 0;
        if (Vector128.IsHardwareAccelerated)
        {
            var scale0 = Vector128.Create(first.Gain);
            var scale1 = Vector128.Create(second.Gain);
            var scale2 = Vector128.Create(third.Gain);
            var scale3 = Vector128.Create(fourth.Gain);
            for (; index <= bins - Vector128<float>.Count; index += Vector128<float>.Count)
            {
                var offset = (nuint)index;
                var xReal = Vector128.LoadUnsafe(ref xr, offset);
                var xImaginary = Vector128.LoadUnsafe(ref xi, offset);
                MixLanes(xReal, xImaginary, scale0, ref hr0, ref hi0, ref ar0, ref ai0, offset);
                MixLanes(xReal, xImaginary, scale1, ref hr1, ref hi1, ref ar1, ref ai1, offset);
                MixLanes(xReal, xImaginary, scale2, ref hr2, ref hi2, ref ar2, ref ai2, offset);
                MixLanes(xReal, xImaginary, scale3, ref hr3, ref hi3, ref ar3, ref ai3, offset);
            }
        }

        for (; index < bins; index++)
        {
            var xReal = Unsafe.Add(ref xr, index);
            var xImaginary = Unsafe.Add(ref xi, index);
            MixScalar(xReal, xImaginary, first.Gain, ref hr0, ref hi0, ref ar0, ref ai0, index);
            MixScalar(xReal, xImaginary, second.Gain, ref hr1, ref hi1, ref ar1, ref ai1, index);
            MixScalar(xReal, xImaginary, third.Gain, ref hr2, ref hi2, ref ar2, ref ai2, index);
            MixScalar(xReal, xImaginary, fourth.Gain, ref hr3, ref hi3, ref ar3, ref ai3, index);
        }
    }

    // One vector of MultiplyAccumulatePlanar: the same operations in the same order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void MixLanes(
        Vector128<float> xReal,
        Vector128<float> xImaginary,
        Vector128<float> scale,
        ref float hr,
        ref float hi,
        ref float ar,
        ref float ai,
        nuint offset)
    {
        var hReal = Vector128.LoadUnsafe(ref hr, offset) * scale;
        var hImaginary = Vector128.LoadUnsafe(ref hi, offset) * scale;
        (Vector128.LoadUnsafe(ref ar, offset) + ((xReal * hReal) - (xImaginary * hImaginary))).StoreUnsafe(ref ar, offset);
        (Vector128.LoadUnsafe(ref ai, offset) + ((xImaginary * hReal) + (xReal * hImaginary))).StoreUnsafe(ref ai, offset);
    }

    // One bin of MultiplyAccumulatePlanar's scalar tail.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void MixScalar(
        float xReal, float xImaginary, float gain, ref float hr, ref float hi, ref float ar, ref float ai, int index)
    {
        var hReal = gain * Unsafe.Add(ref hr, index);
        var hImaginary = gain * Unsafe.Add(ref hi, index);
        Unsafe.Add(ref ar, index) += (xReal * hReal) - (xImaginary * hImaginary);
        Unsafe.Add(ref ai, index) += (xImaginary * hReal) + (xReal * hImaginary);
    }

    /// <summary>
    /// Whether the transforms of all-zero data may be skipped under the current floating-point control. A forward
    /// <see cref="ForwardBlock"/> of a block of +0 gives +0 in every bin, and an inverse
    /// (<see cref="InverseBlockPlanar"/>, <see cref="InverseBlock"/>) of bins of +0 gives +0 in every sample: every
    /// butterfly computes a + t and a - t where a is +0 (the real parts, and for the forward transform the imaginary
    /// parts too, stay +0 from stage to stage) and t is a sum or difference of products of zeros, so a zero of either
    /// sign; +0 + +-0 and +0 - +-0 are +0 in every rounding mode except round-down, where +0 - +0 is -0. Flush-to-zero
    /// and denormals-are-zero do not touch zeros. So this is true unless the thread rounds down; it is read on each
    /// call, so a guest that changes its rounding mode is followed.
    /// </summary>
    internal static bool ZeroTransformsToZero() =>
        BitConverter.SingleToUInt32Bits(s_zeroProbe - s_zeroProbe) == 0;

    // Not readonly, so the JIT cannot fold the probe's subtraction.
    private static float s_zeroProbe;

    /// <summary>Whether every value's bits are zero (+0 only; -0 does not count).</summary>
    internal static bool IsPositiveZero(ReadOnlySpan<float> values) =>
        MemoryMarshal.Cast<float, uint>(values).IndexOfAnyExcept(0u) < 0;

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
    /// Turns N accumulated bins, interleaved (real, imaginary), into 2N time samples: the first N are this block's
    /// output, the last N its tail.
    /// </summary>
    internal static void InverseBlock(ReadOnlySpan<float> bins, Span<float> samples)
    {
        var n = bins.Length / 2;
        var size = n * 2;
        if (samples.Length < size)
        {
            throw new ArgumentException("The sample buffer must hold 2N samples.", nameof(samples));
        }

        Span<float> im = size <= 4096 ? stackalloc float[size] : new float[size];
        samples[0] = bins[0];
        im[0] = 0;
        samples[n] = 0;
        im[n] = 0;
        for (var k = 1; k < n; k++)
        {
            var real = bins[2 * k];
            var imaginary = bins[(2 * k) + 1];
            samples[k] = real;
            im[k] = imaginary;
            samples[size - k] = real;
            im[size - k] = -imaginary;
        }

        InverseTransform(samples, im, size);
    }

    /// <summary><see cref="InverseBlock"/> for N accumulated bins held as split real and imaginary parts.</summary>
    internal static void InverseBlockPlanar(ReadOnlySpan<float> real, ReadOnlySpan<float> imaginary, Span<float> samples)
    {
        var n = real.Length;
        var size = n * 2;
        if (samples.Length < size || imaginary.Length != n)
        {
            throw new ArgumentException("The sample buffer must hold 2N samples.", nameof(samples));
        }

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

        InverseTransform(samples, im, size);
    }

    private static void InverseTransform(Span<float> samples, Span<float> im, int size)
    {
        Transform(samples[..size], im, inverse: true);
        var scale = 1f / size;
        var index = 0;
        ref var sample = ref MemoryMarshal.GetReference(samples);
        if (Vector128.IsHardwareAccelerated)
        {
            var scales = Vector128.Create(scale);
            for (; index <= size - Vector128<float>.Count; index += Vector128<float>.Count)
            {
                (Vector128.LoadUnsafe(ref sample, (nuint)index) * scales).StoreUnsafe(ref sample, (nuint)index);
            }
        }

        for (; index < size; index++)
        {
            Unsafe.Add(ref sample, index) *= scale;
        }
    }

    /// <summary>
    /// accumulator += input * (gain * filter), bin by bin, as complex products of interleaved (real, imaginary) bins.
    /// Per element the order is the scalar one: re += (xr * hr) - (xi * hi), im += (xi * hr) + (xr * hi), with h
    /// scaled by the gain first.
    /// </summary>
    internal static void MultiplyAccumulate(
        ReadOnlySpan<byte> input,
        uint inputFormat,
        ReadOnlySpan<byte> filter,
        uint filterFormat,
        float gain,
        Span<float> accumulator)
    {
        var values = accumulator.Length;
        if (input.Length != values * BinBytes(inputFormat) / 2 || filter.Length != values * BinBytes(filterFormat) / 2)
        {
            throw new ArgumentException("The spectra and the accumulator must hold the same number of bins.");
        }

        if (inputFormat == FormatFloat)
        {
            if (filterFormat == FormatFloat)
            {
                MultiplyAccumulate<FloatBins, FloatBins>(input, filter, gain, accumulator);
            }
            else
            {
                MultiplyAccumulate<FloatBins, HalfBins>(input, filter, gain, accumulator);
            }
        }
        else if (filterFormat == FormatFloat)
        {
            MultiplyAccumulate<HalfBins, FloatBins>(input, filter, gain, accumulator);
        }
        else
        {
            MultiplyAccumulate<HalfBins, HalfBins>(input, filter, gain, accumulator);
        }
    }

    private static void MultiplyAccumulate<TInput, TFilter>(
        ReadOnlySpan<byte> input,
        ReadOnlySpan<byte> filter,
        float gain,
        Span<float> accumulator)
        where TInput : struct, IBinFormat
        where TFilter : struct, IBinFormat
    {
        var values = accumulator.Length;
        ref var x = ref MemoryMarshal.GetReference(input);
        ref var h = ref MemoryMarshal.GetReference(filter);
        ref var acc = ref MemoryMarshal.GetReference(accumulator);
        var index = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var scale = Vector256.Create(gain);
            // -0 in the real lanes flips the sign of xi * hi there: re = (xr * hr) + -(xi * hi) == (xr * hr) - (xi * hi).
            var realSign = Vector256.Create(-0f, 0f, -0f, 0f, -0f, 0f, -0f, 0f);
            var realLanes = Vector256.Create(0, 0, 2, 2, 4, 4, 6, 6);
            var imaginaryLanes = Vector256.Create(1, 1, 3, 3, 5, 5, 7, 7);
            var swappedLanes = Vector256.Create(1, 0, 3, 2, 5, 4, 7, 6);
            for (; index <= values - Vector256<float>.Count; index += Vector256<float>.Count)
            {
                var xv = TInput.Load256(ref x, index);
                var hv = TFilter.Load256(ref h, index) * scale;
                var product = (xv * Vector256.Shuffle(hv, realLanes)) +
                    ((Vector256.Shuffle(xv, swappedLanes) * Vector256.Shuffle(hv, imaginaryLanes)) ^ realSign);
                (Vector256.LoadUnsafe(ref acc, (nuint)index) + product).StoreUnsafe(ref acc, (nuint)index);
            }
        }
        else if (Vector128.IsHardwareAccelerated)
        {
            var scale = Vector128.Create(gain);
            var realSign = Vector128.Create(-0f, 0f, -0f, 0f);
            var realLanes = Vector128.Create(0, 0, 2, 2);
            var imaginaryLanes = Vector128.Create(1, 1, 3, 3);
            var swappedLanes = Vector128.Create(1, 0, 3, 2);
            for (; index <= values - (2 * Vector128<float>.Count); index += 2 * Vector128<float>.Count)
            {
                var x0 = TInput.Load128(ref x, index);
                var x1 = TInput.Load128(ref x, index + Vector128<float>.Count);
                var h0 = TFilter.Load128(ref h, index) * scale;
                var h1 = TFilter.Load128(ref h, index + Vector128<float>.Count) * scale;
                var p0 = (x0 * Vector128.Shuffle(h0, realLanes)) +
                    ((Vector128.Shuffle(x0, swappedLanes) * Vector128.Shuffle(h0, imaginaryLanes)) ^ realSign);
                var p1 = (x1 * Vector128.Shuffle(h1, realLanes)) +
                    ((Vector128.Shuffle(x1, swappedLanes) * Vector128.Shuffle(h1, imaginaryLanes)) ^ realSign);
                (Vector128.LoadUnsafe(ref acc, (nuint)index) + p0).StoreUnsafe(ref acc, (nuint)index);
                (Vector128.LoadUnsafe(ref acc, (nuint)(index + Vector128<float>.Count)) + p1)
                    .StoreUnsafe(ref acc, (nuint)(index + Vector128<float>.Count));
            }

            for (; index <= values - Vector128<float>.Count; index += Vector128<float>.Count)
            {
                var xv = TInput.Load128(ref x, index);
                var hv = TFilter.Load128(ref h, index) * scale;
                var product = (xv * Vector128.Shuffle(hv, realLanes)) +
                    ((Vector128.Shuffle(xv, swappedLanes) * Vector128.Shuffle(hv, imaginaryLanes)) ^ realSign);
                (Vector128.LoadUnsafe(ref acc, (nuint)index) + product).StoreUnsafe(ref acc, (nuint)index);
            }
        }

        for (; index < values; index += 2)
        {
            var xReal = TInput.Read(ref x, index);
            var xImaginary = TInput.Read(ref x, index + 1);
            var hReal = gain * TFilter.Read(ref h, index);
            var hImaginary = gain * TFilter.Read(ref h, index + 1);
            Unsafe.Add(ref acc, index) += (xReal * hReal) - (xImaginary * hImaginary);
            Unsafe.Add(ref acc, index + 1) += (xImaginary * hReal) + (xReal * hImaginary);
        }
    }

    private interface IBinFormat
    {
        static abstract float Read(ref byte source, int index);

        static abstract Vector128<float> Load128(ref byte source, int index);

        static abstract Vector256<float> Load256(ref byte source, int index);
    }

    private readonly struct FloatBins : IBinFormat
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Read(ref byte source, int index) =>
            Unsafe.ReadUnaligned<float>(ref Unsafe.Add(ref source, index * sizeof(float)));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Load128(ref byte source, int index) =>
            Vector128.LoadUnsafe(ref Unsafe.As<byte, float>(ref source), (nuint)index);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Load256(ref byte source, int index) =>
            Vector256.LoadUnsafe(ref Unsafe.As<byte, float>(ref source), (nuint)index);
    }

    private readonly struct HalfBins : IBinFormat
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Read(ref byte source, int index) =>
            (float)Unsafe.ReadUnaligned<Half>(ref Unsafe.Add(ref source, index * 2));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Load128(ref byte source, int index)
        {
            var halves = Vector128.CreateScalarUnsafe(Unsafe.ReadUnaligned<ulong>(ref Unsafe.Add(ref source, index * 2)));
            return HalfToSingle(Vector128.WidenLower(halves.AsUInt16()));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Load256(ref byte source, int index)
        {
            var halves = Vector128.LoadUnsafe(ref Unsafe.As<byte, ushort>(ref source), (nuint)index);
            return HalfToSingle(Vector256.WidenLower(halves.ToVector256Unsafe()));
        }
    }

    // A normal half becomes a single by moving its magnitude bits into place and re-biasing the exponent
    // (15 -> 127), an integer add.
    private const uint HalfExponentRebias = 0x3800_0000u;

    // 2^-14, the weight of a subnormal half's hidden zero bit. A subnormal half m * 2^-24 is
    // (2^-14 * (1 + m / 1024)) - 2^-14: both operands and every non-zero result are normal singles, so the
    // subtraction is exact whatever the thread's floating-point control says. That matters because an HLE export
    // runs under the guest's MXCSR, which flushes subnormals to zero (FTZ and DAZ); a conversion that builds a
    // subnormal single and scales it up reads that single as zero there.
    private const uint HalfSubnormalBiasBits = 0x3880_0000u;

    // A half magnitude shifted into place is below this when its exponent is zero (zero or subnormal).
    private const int HalfNormalMagnitudeStart = 0x0080_0000;

    // A half magnitude shifted into place is above this when its exponent is all ones (infinity or NaN).
    private const int HalfFiniteMagnitudeLimit = 0x0F7F_FFFF;

    /// <summary>
    /// Exact half to single conversion, four lanes; the same result as <c>(float)Half</c> under any rounding mode and
    /// with flush-to-zero or denormals-are-zero set.
    /// </summary>
    internal static Vector128<float> HalfToSingle(Vector128<uint> half)
    {
        var magnitude = (half & Vector128.Create(0x7FFFu)) << 13;
        var normal = magnitude + Vector128.Create(HalfExponentRebias);
        // x - x is -0 when rounding down, so the sign bit of the difference is dropped.
        var subnormal = ((magnitude + Vector128.Create(HalfSubnormalBiasBits)).AsSingle() -
            Vector128.Create(BitConverter.UInt32BitsToSingle(HalfSubnormalBiasBits))).AsUInt32() &
            Vector128.Create(0x7FFF_FFFFu);
        var isSubnormal = Vector128.LessThan(magnitude.AsInt32(), Vector128.Create(HalfNormalMagnitudeStart)).AsUInt32();
        var value = Vector128.ConditionalSelect(isSubnormal, subnormal, normal);
        // Infinity and NaN keep an all-ones exponent and their payload.
        var special = Vector128.GreaterThan(magnitude.AsInt32(), Vector128.Create(HalfFiniteMagnitudeLimit)).AsUInt32() &
            Vector128.Create(0x7F80_0000u);
        return (value | special | ((half & Vector128.Create(0x8000u)) << 16)).AsSingle();
    }

    /// <summary>Exact half to single conversion, eight lanes; see the four-lane overload.</summary>
    internal static Vector256<float> HalfToSingle(Vector256<uint> half)
    {
        var magnitude = (half & Vector256.Create(0x7FFFu)) << 13;
        var normal = magnitude + Vector256.Create(HalfExponentRebias);
        var subnormal = ((magnitude + Vector256.Create(HalfSubnormalBiasBits)).AsSingle() -
            Vector256.Create(BitConverter.UInt32BitsToSingle(HalfSubnormalBiasBits))).AsUInt32() &
            Vector256.Create(0x7FFF_FFFFu);
        var isSubnormal = Vector256.LessThan(magnitude.AsInt32(), Vector256.Create(HalfNormalMagnitudeStart)).AsUInt32();
        var value = Vector256.ConditionalSelect(isSubnormal, subnormal, normal);
        var special = Vector256.GreaterThan(magnitude.AsInt32(), Vector256.Create(HalfFiniteMagnitudeLimit)).AsUInt32() &
            Vector256.Create(0x7F80_0000u);
        return (value | special | ((half & Vector256.Create(0x8000u)) << 16)).AsSingle();
    }

    /// <summary>Widens half values to singles, exactly (the same values as <c>(float)Half</c>).</summary>
    internal static void HalfToSingle(ReadOnlySpan<byte> halves, Span<float> destination)
    {
        var count = halves.Length / 2;
        if (destination.Length < count)
        {
            throw new ArgumentException("The destination must hold every value.", nameof(destination));
        }

        ref var source = ref MemoryMarshal.GetReference(halves);
        ref var target = ref MemoryMarshal.GetReference(destination);
        var index = 0;
        if (Vector128.IsHardwareAccelerated)
        {
            for (; index <= count - (2 * Vector128<float>.Count); index += 2 * Vector128<float>.Count)
            {
                var packed = Vector128.LoadUnsafe(ref Unsafe.As<byte, ushort>(ref source), (nuint)index);
                HalfToSingle(Vector128.WidenLower(packed)).StoreUnsafe(ref target, (nuint)index);
                HalfToSingle(Vector128.WidenUpper(packed)).StoreUnsafe(ref target, (nuint)(index + Vector128<float>.Count));
            }
        }

        for (; index < count; index++)
        {
            Unsafe.Add(ref target, index) = HalfBins.Read(ref source, index);
        }
    }

    /// <summary>Writes N interleaved (real, imaginary) bins in the given storage format.</summary>
    internal static void WriteBins(ReadOnlySpan<float> real, ReadOnlySpan<float> imaginary, uint format, Span<byte> destination)
    {
        if (format == FormatFloat)
        {
            var values = MemoryMarshal.Cast<byte, float>(destination);
            for (var k = 0; k < real.Length; k++)
            {
                values[2 * k] = real[k];
                values[(2 * k) + 1] = imaginary[k];
            }

            return;
        }

        var halves = MemoryMarshal.Cast<byte, Half>(destination);
        for (var k = 0; k < real.Length; k++)
        {
            halves[2 * k] = (Half)real[k];
            halves[(2 * k) + 1] = (Half)imaginary[k];
        }
    }

    /// <summary>
    /// In-place radix-2 complex FFT; the forward direction uses e^(-2*pi*i*k*n/size), unscaled. Each butterfly does
    /// the operations of the textbook loop in its order; the plan only lays the twiddles of each stage out
    /// contiguously and keeps the bit-reversal swaps, so lanes can run four butterflies of a stage at once.
    /// </summary>
    internal static void Transform(Span<float> re, Span<float> im, bool inverse)
    {
        var size = re.Length;
        if (im.Length != size || size < 2 || (size & (size - 1)) != 0)
        {
            throw new ArgumentException("The FFT size must be a power of two and both parts the same length.");
        }

        var plan = Plans.GetOrAdd(size, static s => new FftPlan(s));
        ref var r = ref MemoryMarshal.GetReference(re);
        ref var i = ref MemoryMarshal.GetReference(im);
        var swaps = plan.Swaps;
        for (var index = 0; index < swaps.Length; index += 2)
        {
            var a = swaps[index];
            var b = swaps[index + 1];
            (Unsafe.Add(ref r, a), Unsafe.Add(ref r, b)) = (Unsafe.Add(ref r, b), Unsafe.Add(ref r, a));
            (Unsafe.Add(ref i, a), Unsafe.Add(ref i, b)) = (Unsafe.Add(ref i, b), Unsafe.Add(ref i, a));
        }

        ref var cos = ref MemoryMarshal.GetArrayDataReference(plan.Cos);
        ref var sin = ref MemoryMarshal.GetArrayDataReference(inverse ? plan.InverseSin : plan.Sin);
        for (var length = 2; length <= size; length <<= 1)
        {
            var half = length >> 1;
            // The twiddles of this stage, cos/sin[k * (size / length)] for k < half, start at half - 1.
            ref var wCos = ref Unsafe.Add(ref cos, half - 1);
            ref var wSin = ref Unsafe.Add(ref sin, half - 1);
            if (Vector128.IsHardwareAccelerated && half >= Vector128<float>.Count)
            {
                for (var start = 0; start < size; start += length)
                {
                    ref var ra = ref Unsafe.Add(ref r, start);
                    ref var ia = ref Unsafe.Add(ref i, start);
                    ref var rb = ref Unsafe.Add(ref r, start + half);
                    ref var ib = ref Unsafe.Add(ref i, start + half);
                    for (var k = 0; k < half; k += Vector128<float>.Count)
                    {
                        var wr = Vector128.LoadUnsafe(ref wCos, (nuint)k);
                        var wi = Vector128.LoadUnsafe(ref wSin, (nuint)k);
                        var reA = Vector128.LoadUnsafe(ref ra, (nuint)k);
                        var imA = Vector128.LoadUnsafe(ref ia, (nuint)k);
                        var reB = Vector128.LoadUnsafe(ref rb, (nuint)k);
                        var imB = Vector128.LoadUnsafe(ref ib, (nuint)k);
                        var tr = (reB * wr) - (imB * wi);
                        var ti = (reB * wi) + (imB * wr);
                        (reA - tr).StoreUnsafe(ref rb, (nuint)k);
                        (imA - ti).StoreUnsafe(ref ib, (nuint)k);
                        (reA + tr).StoreUnsafe(ref ra, (nuint)k);
                        (imA + ti).StoreUnsafe(ref ia, (nuint)k);
                    }
                }

                continue;
            }

            for (var start = 0; start < size; start += length)
            {
                for (var k = 0; k < half; k++)
                {
                    var wr = Unsafe.Add(ref wCos, k);
                    var wi = Unsafe.Add(ref wSin, k);
                    ref var reA = ref Unsafe.Add(ref r, start + k);
                    ref var imA = ref Unsafe.Add(ref i, start + k);
                    ref var reB = ref Unsafe.Add(ref r, start + k + half);
                    ref var imB = ref Unsafe.Add(ref i, start + k + half);
                    var tr = (reB * wr) - (imB * wi);
                    var ti = (reB * wi) + (imB * wr);
                    reB = reA - tr;
                    imB = imA - ti;
                    reA += tr;
                    imA += ti;
                }
            }
        }
    }

    private sealed class FftPlan
    {
        public FftPlan(int size)
        {
            // The same table and the same bit-reversal walk as the textbook loop, so every value matches it.
            var cos = new float[size / 2];
            var sin = new float[size / 2];
            for (var k = 0; k < size / 2; k++)
            {
                var angle = -2.0 * Math.PI * k / size;
                cos[k] = (float)Math.Cos(angle);
                sin[k] = (float)Math.Sin(angle);
            }

            Cos = new float[Math.Max(1, size - 1)];
            Sin = new float[Cos.Length];
            InverseSin = new float[Cos.Length];
            for (var length = 2; length <= size; length <<= 1)
            {
                var half = length >> 1;
                var step = size / length;
                for (var k = 0; k < half; k++)
                {
                    Cos[half - 1 + k] = cos[k * step];
                    Sin[half - 1 + k] = sin[k * step];
                    // The inverse direction multiplies by -1, which only flips the sign.
                    InverseSin[half - 1 + k] = -1f * sin[k * step];
                }
            }

            var swaps = new List<int>();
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
                    swaps.Add(i);
                    swaps.Add(j);
                }
            }

            Swaps = swaps.ToArray();
        }

        public float[] Cos { get; }

        public float[] Sin { get; }

        public float[] InverseSin { get; }

        public int[] Swaps { get; }
    }
}
