// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.HLE.FileSystem.Pkg;
using Xunit;

namespace SharpEmu.Libs.Tests.FileSystem;

// The Kraken decoder's fast paths against plain ones. Synthetic data only.
public sealed class KrakenTests
{
    // ---- Huffman -------------------------------------------------------------------------------

    [Theory]
    [InlineData(1, 2)]
    [InlineData(2, 5)]
    [InlineData(3, 60)]
    [InlineData(4, 255)]
    public void HuffmanArraysOfEveryLengthDecode(int seed, int symbols)
    {
        var random = new System.Random(seed);
        foreach (var length in new[] { 60, 61, 62, 63, 64, 100, 777, 5000, 70_001 })
        {
            var code = RandomCode(random, symbols);
            var data = new byte[length];
            for (var i = 0; i < length; i++)
            {
                // Mostly short codes, as real arrays have them.
                data[i] = code[Math.Min(random.Next(code.Count), random.Next(code.Count))].Symbol;
            }

            foreach (var split in new[] { false, true })
            {
                if (HuffmanArray(code, data, split) is not { } encoded)
                {
                    continue;
                }

                var (used, output) = Kraken.DecodeBytes(encoded, length);
                Assert.Equal(encoded.Length, used);
                Assert.True(data.AsSpan().SequenceEqual(output), $"{symbols} symbols, {length} bytes, split {split}");
            }
        }
    }

    // The word-wise rounds must leave the positions and bits the byte-wise loop would have, and stop where it could see
    // another stream's end: on broken input too, or a corrupt block would decode to something else than before.
    [Fact]
    public void BrokenHuffmanStreamsEndAsTheByteWiseLoopEndsThem()
    {
        var random = new System.Random(9);
        var accepted = 0;
        for (var round = 0; round < 3000; round++)
        {
            var code = RandomCode(random, random.Next(2, 200));
            var lut = Lut(code);
            var data = new byte[random.Next(1, 400)];
            for (var i = 0; i < data.Length; i++)
            {
                data[i] = code[random.Next(code.Count)].Symbol;
            }

            var (source, middle) = Streams(code, data);
            if (round % 4 != 0)
            {
                // Moved boundaries, flipped bits, a shorter or longer output.
                middle = Math.Clamp(middle + random.Next(-3, 4), 0, source.Length);
                source[random.Next(source.Length)] ^= (byte)(1 << random.Next(8));
            }

            var length = round % 4 == 3 ? Math.Max(1, data.Length + random.Next(-20, 20)) : data.Length;
            byte[] output = new byte[length], expected = new byte[length];
            var ok = Kraken.DecodeBytesCore(source, output, 0, length, 0, source.Length, middle, lut);
            Assert.Equal(ByteWise(source, expected, source.Length, middle, lut), ok);
            Assert.Equal(expected, output);
            accepted += ok ? 1 : 0;
            if (round % 4 == 0)
            {
                Assert.True(ok);
                Assert.Equal(data, output);
            }
        }

        Assert.InRange(accepted, 750, 2999);
    }

    private readonly record struct Code(byte Symbol, int Length, uint Bits);

    // A complete code of the given number of symbols, none longer than 11 bits, shortest first. Bits is read first bit highest.
    private static List<Code> RandomCode(System.Random random, int symbols)
    {
        var lengths = new List<int> { 1, 1 };
        while (lengths.Count < symbols)
        {
            var at = random.Next(lengths.Count);
            if (lengths[at] == 11)
            {
                continue;
            }

            lengths[at]++;
            lengths.Add(lengths[at]);
        }

        lengths.Sort();
        var names = Enumerable.Range(0, 256).Select(i => (byte)i).ToArray();
        random.Shuffle(names);
        var codes = new List<Code>();
        uint next = 0;
        for (var i = 0; i < lengths.Count; i++)
        {
            codes.Add(new Code(names[i], lengths[i], next >> (11 - lengths[i])));
            next += 1u << (11 - lengths[i]);
        }

        Assert.Equal(2048u, next);
        return codes;
    }

    private static ushort[] Lut(List<Code> codes)
    {
        var lut = new ushort[Kraken.HuffLutSize];
        for (var value = 0; value < lut.Length; value++)
        {
            foreach (var code in codes)
            {
                uint bits = 0;
                for (var i = 0; i < code.Length; i++)
                {
                    bits = (bits << 1) | (uint)((value >> i) & 1);
                }

                if (bits == code.Bits)
                {
                    lut[value] = (ushort)(code.Length | (code.Symbol << 8));
                    break;
                }
            }
        }

        return lut;
    }

    // Every third symbol in a stream read forwards, one read backwards from the end, one forwards from the middle.
    private static (byte[] Bytes, int Middle) Streams(List<Code> codes, ReadOnlySpan<byte> data)
    {
        var bySymbol = codes.ToDictionary(code => code.Symbol);
        var streams = new[] { new List<bool>(), new List<bool>(), new List<bool>() };
        for (var i = 0; i < data.Length; i++)
        {
            var code = bySymbol[data[i]];
            for (var bit = code.Length - 1; bit >= 0; bit--)
            {
                streams[i % 3].Add(((code.Bits >> bit) & 1) != 0);
            }
        }

        var packed = streams.Select(bits =>
        {
            var bytes = new byte[(bits.Count + 7) / 8];
            for (var i = 0; i < bits.Count; i++)
            {
                bytes[i / 8] |= (byte)((bits[i] ? 1 : 0) << (i % 8));
            }

            return bytes;
        }).ToArray();
        return ([.. packed[0], .. packed[2], .. packed[1].Reverse()], packed[0].Length);
    }

    // A whole entropy array: header, code lengths (each symbol with its own), then three streams or two times three. Null
    // when it would not be shorter than its output, which the format cannot say.
    private static byte[]? HuffmanArray(List<Code> codes, byte[] data, bool split)
    {
        var bits = new List<bool>();
        void Put(uint value, int count)
        {
            for (var i = count - 1; i >= 0; i--)
            {
                bits.Add(((value >> i) & 1) != 0);
            }
        }

        Put(0, 1); // the old kind of code lengths
        Put(0, 1); // listed one by one
        Put((uint)codes.Count, 8);
        Put(4, 3);
        foreach (var code in codes)
        {
            Put(code.Symbol, 8);
            Put((uint)(code.Length - 1), 4);
        }

        var body = new List<byte>();
        for (var i = 0; i < bits.Count; i += 8)
        {
            body.Add((byte)Enumerable.Range(0, 8).Sum(b => i + b < bits.Count && bits[i + b] ? 0x80 >> b : 0));
        }

        if (split)
        {
            var half = (data.Length + 1) / 2;
            var (left, leftMiddle) = Streams(codes, data.AsSpan(0, half));
            var (right, rightMiddle) = Streams(codes, data.AsSpan(half));
            var size = left.Length + 2;
            body.AddRange([(byte)size, (byte)(size >> 8), (byte)(size >> 16), (byte)leftMiddle, (byte)(leftMiddle >> 8)]);
            body.AddRange(left);
            body.AddRange([(byte)rightMiddle, (byte)(rightMiddle >> 8)]);
            body.AddRange(right);
        }
        else
        {
            var (streams, middle) = Streams(codes, data);
            if (middle > 0xFFFF)
            {
                return null;
            }

            body.AddRange([(byte)middle, (byte)(middle >> 8)]);
            body.AddRange(streams);
        }

        if (body.Count >= data.Length)
        {
            return null;
        }

        var header = new byte[5];
        var output = (uint)(data.Length - 1);
        header[0] = (byte)(((split ? 4 : 2) << 4) | (int)(output >> 14));
        BinaryPrimitives.WriteUInt32BigEndian(header.AsSpan(1), (output << 18) | (uint)body.Count);
        return [.. header, .. body];
    }

    // One symbol at a time from 16-bit reads.
    private static bool ByteWise(byte[] src, byte[] output, int srcEnd, int srcMid, ushort[] lut)
    {
        int front = 0, middleStart = srcMid;
        uint frontBits = 0, midBits = 0, endBits = 0;
        int frontPos = 0, midPos = 0, endPos = 0, dst = 0;
        uint Take(ref uint bits, ref int pos, out int advance)
        {
            var entry = lut[bits & 0x7FF];
            var n = entry & 0xFF;
            pos -= n;
            bits >>= n;
            advance = (7 - pos) >> 3;
            pos &= 7;
            return (uint)entry >> 8;
        }

        while (dst < output.Length)
        {
            if (srcMid - front > 0)
            {
                frontBits |= (uint)(src[front] | (srcMid - front > 1 ? src[front + 1] << 8 : 0)) << frontPos;
            }

            output[dst++] = (byte)Take(ref frontBits, ref frontPos, out var step);
            front += step;
            if (dst < output.Length)
            {
                if (srcEnd - srcMid == 1)
                {
                    endBits |= (uint)src[srcMid] << endPos;
                    midBits |= (uint)src[srcMid] << midPos;
                }
                else if (srcEnd - srcMid > 1)
                {
                    endBits |= (uint)(src[srcEnd - 1] | (src[srcEnd - 2] << 8)) << endPos;
                    midBits |= (uint)(src[srcMid] | (src[srcMid + 1] << 8)) << midPos;
                }

                output[dst++] = (byte)Take(ref endBits, ref endPos, out step);
                srcEnd -= step;
                if (dst < output.Length)
                {
                    output[dst++] = (byte)Take(ref midBits, ref midPos, out step);
                    srcMid += step;
                }
            }

            if (front > srcMid || srcMid > srcEnd)
            {
                return false;
            }
        }

        return front == middleStart && srcEnd == srcMid;
    }

    // ---- LZ commands ---------------------------------------------------------------------------

    // Offsets from one byte back to the block's start, runs of every length and copies that end at the block's last byte: the
    // same bytes as one command and one byte at a time, and nothing outside the block.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CommandsWriteWhatTheyWriteByteByByte(bool delta)
    {
        var random = new System.Random(delta ? 3 : 4);
        for (var round = 0; round < 400; round++)
        {
            var length = random.Next(9, 3000);
            // The table's arrays are as long as the decoder makes them: 16 bytes past the literals can be read.
            var literals = new byte[length + 16];
            random.NextBytes(literals);
            var expected = new byte[length];
            random.NextBytes(expected.AsSpan(0, 8));
            var block = new byte[length];
            expected.AsSpan(0, 8).CopyTo(block);
            List<byte> commands = [];
            List<int> offsets = [], lengths = [];
            int[] recent = [-8, -8, -8];
            int at = 8, literal = 0;
            var last = -8;
            void Literals(int count)
            {
                for (var i = 0; i < count; i++, at++)
                {
                    expected[at] = (byte)(literals[literal++] + (delta ? expected[at + last] : 0));
                }
            }

            while (true)
            {
                var run = random.Next(4) == 0 ? random.Next(3, 60) : random.Next(3);
                var match = random.Next(4) == 0 ? random.Next(17, 300) : random.Next(2, 17);
                if (at + run + match > length)
                {
                    if (length - at < 2 || random.Next(2) == 0)
                    {
                        break;
                    }

                    (run, match) = (0, Math.Min(length - at, 16));
                }

                if (run > 2)
                {
                    lengths.Add(run);
                }

                Literals(run);
                var kind = random.Next(4);
                var offset = kind < 3 ? recent[kind] : -(random.Next(3) == 0 ? random.Next(1, 9) : random.Next(1, at + 1));
                if (-offset > at)
                {
                    (kind, offset) = (3, -at);
                }

                if (kind == 3)
                {
                    offsets.Add(offset);
                }

                recent = kind switch { 0 => recent, 1 => [offset, recent[0], recent[2]], _ => [offset, recent[0], recent[1]] };
                last = offset;
                commands.Add((byte)(Math.Min(run, 3) | (Math.Min(match - 2, 15) << 2) | (kind << 6)));
                if (match > 16)
                {
                    lengths.Add(match - 14);
                }

                for (var i = 0; i < match; i++, at++)
                {
                    expected[at] = expected[at + offset];
                }
            }

            Literals(length - at);
            var table = new Kraken.LzTable
            {
                Lit = literals,
                LitLength = literal,
                Cmd = [.. commands],
                CmdLength = commands.Count,
                Offs = [.. offsets],
                OffsLength = offsets.Count,
                Lens = [.. lengths],
                LensLength = lengths.Count,
            };
            Assert.True(Kraken.RunCommands(table, block, 8, length, delta));
            Assert.Equal(expected, block);

            // The same commands for a chunk with more of the block behind it: only a few bytes there may change.
            var longer = new byte[length + 100];
            expected.AsSpan(0, 8).CopyTo(longer);
            Assert.True(Kraken.RunCommands(table, longer, 8, length, delta));
            Assert.True(expected.AsSpan().SequenceEqual(longer.AsSpan(0, length)));
            Assert.True(longer.AsSpan(length + 16).IndexOfAnyExcept((byte)0) < 0);

            // One byte less than the commands write.
            Assert.False(Kraken.RunCommands(table, longer, 8, length - 1, delta));
        }
    }
}
