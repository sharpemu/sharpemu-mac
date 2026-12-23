// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Numerics;

namespace SharpEmu.Libs.Kernel;

public static partial class KernelMemoryCompatExports
{
    // The text of a printf %f, %e or %g conversion without its sign, as the console's libc prints it: six digits by
    // default, an exponent of at least two, and a half always rounded up (0.125 to two places is 0.13).
    private static string FormatFloat(double magnitude, char specifier, int precision, bool alternateForm)
    {
        string text;
        if (!double.IsFinite(magnitude))
        {
            text = double.IsNaN(magnitude) ? "nan" : "inf";
        }
        else
        {
            precision = precision < 0 ? 6 : precision;
            switch (specifier)
            {
                case 'f' or 'F':
                    text = FormatFixed(magnitude, precision, alternateForm);
                    break;

                case 'e' or 'E':
                    text = FormatExponent(RoundToDigits(magnitude, precision + 1, out var power), power, alternateForm);
                    break;

                default:
                    precision = Math.Max(1, precision);
                    var digits = RoundToDigits(magnitude, precision, out var exponent);
                    if (exponent < -4 || exponent >= precision)
                    {
                        text = FormatExponent(alternateForm ? digits : digits[0] + digits[1..].TrimEnd('0'), exponent, alternateForm);
                    }
                    else
                    {
                        text = FormatFixed(magnitude, precision - 1 - exponent, alternateForm);
                        if (!alternateForm && text.Contains('.'))
                        {
                            text = text.TrimEnd('0').TrimEnd('.');
                        }
                    }

                    break;
            }
        }

        return char.IsAsciiLetterUpper(specifier) ? text.ToUpperInvariant() : text;
    }

    private static string FormatFixed(double magnitude, int precision, bool alternateForm)
    {
        var digits = ScaleToInteger(magnitude, precision).ToString(CultureInfo.InvariantCulture);
        if (precision == 0)
        {
            return alternateForm ? digits + "." : digits;
        }

        return digits.PadLeft(precision + 1, '0').Insert(Math.Max(1, digits.Length - precision), ".");
    }

    private static string FormatExponent(string digits, int exponent, bool alternateForm)
    {
        var point = digits.Length > 1 || alternateForm ? "." : "";
        return $"{digits[0]}{point}{digits.AsSpan(1)}e{(exponent < 0 ? '-' : '+')}{Math.Abs(exponent):D2}";
    }

    // The first count significant digits, rounded, and the power of ten of the first one.
    private static string RoundToDigits(double magnitude, int count, out int exponent)
    {
        exponent = 0;
        if (magnitude == 0)
        {
            return new string('0', count);
        }

        exponent = (int)Math.Floor(Math.Log10(magnitude));
        while (true)
        {
            var digits = ScaleToInteger(magnitude, count - 1 - exponent).ToString(CultureInfo.InvariantCulture);
            if (digits.Length == count)
            {
                return digits;
            }

            // The logarithm was off by one, or rounding carried into a new digit.
            exponent += digits.Length - count;
        }
    }

    // magnitude * 10^power, exact until the final rounding of a half up.
    private static BigInteger ScaleToInteger(double magnitude, int power)
    {
        var bits = BitConverter.DoubleToInt64Bits(magnitude);
        var exponent = (int)(bits >> 52);
        BigInteger numerator = (bits & ((1L << 52) - 1)) | (exponent == 0 ? 0 : 1L << 52);
        exponent = Math.Max(exponent, 1) - 1075;
        var denominator = BigInteger.One;
        if (power >= 0)
        {
            numerator *= BigInteger.Pow(10, power);
        }
        else
        {
            denominator = BigInteger.Pow(10, -power);
        }

        if (exponent >= 0)
        {
            numerator <<= exponent;
        }
        else
        {
            denominator <<= -exponent;
        }

        return ((numerator << 1) + denominator) / (denominator << 1);
    }
}
