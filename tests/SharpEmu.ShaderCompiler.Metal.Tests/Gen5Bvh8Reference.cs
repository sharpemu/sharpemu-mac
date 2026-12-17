// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// A CPU model of IMAGE_BVH8_INTERSECT_RAY and DS_BVH_STACK_PUSH8_POP1_RTN_B32 that mirrors
// upstream's SPIR-V lowering (3b5896ee4: Gen5SpirvTranslator.Bvh8.cs, .Bvh8Boxes.cs,
// .BvhStack.cs) operation for operation, written from those sources rather than from
// Templates/bvh_prelude.msl. The triangle test is the BVH4 one (Gen5BvhReference.Triangle):
// the hardware has one triangle unit, and the BVH8 lowering calls the BVH4 triangle test.
internal static class Gen5Bvh8Reference
{
    public const uint Invalid = 0xFFFF_FFFF;

    public sealed record Result(uint[] Values, float[]? Origin, float[]? Direction);

    private static bool Bit(uint value, int bit) => ((value >> bit) & 1) != 0;

    private static float F(uint bits) => BitConverter.UInt32BitsToSingle(bits);

    private static uint U(float value) => BitConverter.SingleToUInt32Bits(value);

    // registers: the ten destination dwords before the instruction.
    public static Result Intersect(Func<ulong, uint> readDword, Func<ulong, bool> isMapped, uint[] d,
        uint laneLo, uint laneHi, float extent, uint mask, float[] origin, float[] direction, uint node, uint[] registers)
    {
        var kind = node & 7;
        var triangle = kind < 2;
        var instance = kind == 6;
        var full = kind is 2 or 5;
        var twoBlocks = kind is 2 or 3;
        var flags = Bit(d[3], 23) ? laneHi >> 22 : 0;
        flags = Bit(flags, 2) ? flags & ~0x30u : flags;
        flags |= (flags & 0x30) == 0x30 ? 0x100u : 0;
        var invalid = (d[3] >> 28) != 8 || Bit(laneLo, 0) || (laneLo & 6) != 0 || kind == 7 || (instance && !Bit(d[3], 22)) ||
            float.IsNaN(extent) || (Bit(flags, 0) && Bit(flags, 6)) || (Bit(flags, 1) && Bit(flags, 7)) || (Bit(flags, 6) && Bit(flags, 7));
        for (var axis = 0; axis < 3; axis++)
            invalid |= float.IsInfinity(origin[axis]) || float.IsNaN(origin[axis]) || float.IsNaN(direction[axis]);

        var baseAddress = (((ulong)(d[1] & 255) << 32) | d[0]) << 8;
        var laneOffset = (((ulong)(laneHi & 0x3FFFFF) << 32) | laneLo) << 3;
        var offset = laneOffset + ((ulong)(node >> 3) << 6);
        var capacity = ((((ulong)(d[3] & 1023) << 32) | d[2]) + 1) << 6;
        var stride = full ? 128ul : 64ul;

        var results = new uint[10];
        var keys = new uint[8];
        for (var i = 0; i < 10; i++)
        {
            var miss = i switch { 0 or 4 => 0x7F80_0000u, 1 or 5 => 0x3F80_0000u, 3 or 7 => 0u, _ => Invalid };
            results[i] = triangle ? miss : Invalid;
        }
        Array.Fill(keys, 0x7F80_0000u);
        float[]? newOrigin = null;
        float[]? newDirection = null;

        uint[]? Block(ulong start, bool enabled)
        {
            var end = start + stride;
            if (!enabled || end > capacity || baseAddress + end > 1UL << 48) return null;
            var address = baseAddress + start;
            var tail = full ? address + 64 : address;
            if (!isMapped(address) || !isMapped(tail)) return null;
            var words = new uint[32];
            for (var i = 0; i < 32; i++)
                words[i] = readDword((i < 16 ? address : tail) + (ulong)(i % 16) * 4);
            return words;
        }

        var valid = !invalid;
        if (Block(offset, valid) is { } block)
        {
            if (instance)
            {
                foreach (var i in new[] { 0, 1, 4, 5, 8, 9 })
                    results[i] = registers[i];
                (newOrigin, newDirection) = InstanceNode(block, flags, mask, origin, direction, results);
            }
            else if (triangle)
            {
                Triangles(block, kind, flags, d[3], origin, direction, results);
            }
            else
            {
                BoxBlock(block, 0, full, flags, d[1], d[3], extent, origin, direction, results, keys);
            }
        }
        if (Block(offset + stride, valid && twoBlocks) is { } second)
            BoxBlock(second, 4, full, flags, d[1], d[3], extent, origin, direction, results, keys);
        if (Bit(d[1], 31) && !instance && !triangle)
            Sort(results, keys, Bit(d[1], 20), Bit(d[3], 21));
        return new Result(results, newOrigin, newDirection);
    }

    private static (float[] Origin, float[] Direction) InstanceNode(uint[] block, uint flags, uint mask, float[] origin,
        float[] direction, uint[] results)
    {
        var high = block[13];
        var local = high >> 22;
        var combined = ((flags | local) & 0x3F0) | (local & 4) | ((local ^ flags) & 8);
        for (var bit = 0; bit < 2; bit++)
        {
            var enabled = Bit(flags, bit) || (Bit(local, bit) && !Bit(flags, 1 - bit));
            combined |= enabled ? 1u << bit : 0;
        }
        var user = block[15];
        results[2] = block[12];
        results[3] = (high & 0x3FFFFF) | (combined << 22);
        results[6] = user & 0xFFFFFF;
        results[7] = (mask & (user >> 24)) != 0 ? block[14] : Invalid;
        var newOrigin = new float[3];
        var newDirection = new float[3];
        for (var axis = 0; axis < 3; axis++)
        {
            var row = axis * 4;
            float x = F(block[row]), y = F(block[row + 1]), z = F(block[row + 2]);
            float Dot(float[] v)
            {
                var sum = x * v[0];
                sum += y * v[1];
                return sum + z * v[2];
            }
            newOrigin[axis] = Dot(origin) + F(block[row + 3]);
            newDirection[axis] = Dot(direction);
        }
        return (newOrigin, newDirection);
    }

    private static void Triangles(uint[] block, uint kind, uint flags, uint d3, float[] origin, float[] direction, uint[] results)
    {
        var bary = Bit(d3, 24);
        var pointerFlags = bary && Bit(d3, 23);
        float[] inverse = [1f / direction[0], 1f / direction[1], 1f / direction[2]];
        results[6] = bary ? 0 : Invalid;
        for (var slot = 0; slot < 2; slot++)
        {
            if (slot == 1 && kind != 1) break;
            var local = pointerFlags ? block[15] >> (slot * 8) : 0;
            var procedural = Bit(local, 6);
            var hit = Gen5BvhReference.Triangle(block[..16], (uint)slot, bary, origin, direction, inverse);
            if (procedural)
                hit = [0, 0x3F80_0000, 0x3F80_0000, 0x3F80_0000];
            var miss = hit[0] == 0x7F80_0000;
            var flip = !(miss || procedural) && Bit(flags, 3) != Bit(local, 5);
            for (var i = 0; i < 4; i++)
                hit[i] ^= (i < 2 ? flip : flip && bary) ? 0x8000_0000u : 0;
            var front = F(hit[1]) > 0f;
            var opaque = (Bit(local, 7) || Bit(flags, 0)) && !Bit(flags, 1);
            miss = miss || (opaque && Bit(flags, 6)) || (!opaque && Bit(flags, 7)) ||
                (!(Bit(local, 4) || procedural) && (front ? Bit(flags, 5) : Bit(flags, 4))) ||
                (procedural ? Bit(flags, 9) : Bit(flags, 8));
            for (var i = 2; i < 4; i++)
            {
                var negative = i == 2 ? !opaque || procedural : !opaque;
                if (pointerFlags)
                    hit[i] = (hit[i] & 0x7FFF_FFFF) | (negative ? 0x8000_0000u : 0);
            }
            uint[] missed = [0x7F80_0000, 0x3F80_0000, bary ? 0 : Invalid, 0];
            for (var i = 0; i < 4; i++)
                results[slot * 4 + i] = miss ? missed[i] : hit[i];
            results[8 + slot] = block[14];
        }
    }

    private static uint Bits(uint[] block, int position, int width)
    {
        var word = position / 32;
        var shift = position % 32;
        var value = block[word] >> shift;
        if (shift + width > 32)
            value |= block[word + 1] << (32 - shift);
        return value & ((1u << width) - 1);
    }

    public static float DecodeBound(uint exponent, uint packed, bool minimum)
    {
        var negative = Bit(packed, 17);
        var away = minimum ? negative : !negative;
        var magnitude = packed & 0x1FFFF;
        var nonzero = magnitude != 0;
        var top = magnitude == 0 ? uint.MaxValue : (uint)(31 - System.Numerics.BitOperations.LeadingZeroCount(magnitude));
        var shift = Math.Min(unchecked(16u - top), exponent);
        var zeroExponent = away && exponent > 17 ? exponent - 17 : 0;
        var decoded = nonzero ? exponent - shift : zeroExponent;
        var amount = 7 + (nonzero ? shift : 0);
        var lowBits = away && decoded != 255 ? (1u << (int)amount) - 1 : 0;
        var fraction = nonzero ? ((magnitude << (int)amount) | lowBits) & 0x7FFFFF : away ? 0x7FFFFFu : 0;
        return F((decoded << 23) | fraction | (negative ? 0x8000_0000u : 0));
    }

    // IEEE maxNum/minNum, as the reductions over the axes take them.
    private static float MaxNum(float a, float b) => float.IsNaN(b) ? a : float.IsNaN(a) ? b : b > a ? b : a;

    private static float MinNum(float a, float b) => float.IsNaN(b) ? a : float.IsNaN(a) ? b : b < a ? b : a;

    private static void BoxBlock(uint[] block, int firstChild, bool full, uint flags, uint d1, uint d3, float extent,
        float[] origin, float[] direction, uint[] results, uint[] keys)
    {
        var compressed = !full && Bit(d3, 20);
        var index = Bits(block, 0, 29);
        uint[] exponents = [Bits(block, 56, 8), Bits(block, 64, 8), Bits(block, 72, 8)];
        float[] inverse = [1f / direction[0], 1f / direction[1], 1f / direction[2]];
        var grow = (d1 >> 23) & 255;
        var heuristic = (d1 >> 21) & 3;
        for (var child = 0; child < 4; child++)
        {
            var kind = Bits(block, 29 + 3 * child, 3);
            var pointer = compressed ? (index << 3) | kind : block[child];
            index += kind == 2 ? 4u : kind is 3 or 5 or 6 ? 2u : 1u;
            var local = compressed ? Bits(block, 41 + 4 * child, child == 3 ? 3 : 4) : 0;
            var opaque = (Bit(local, 0) || Bit(flags, 0)) && !Bit(flags, 1);
            var nonopaque = (Bit(local, 1) || Bit(flags, 1)) && !Bit(flags, 0);
            var culled = (local & 3) == 3 || (opaque && Bit(flags, 6)) || (nonopaque && Bit(flags, 7)) ||
                (Bit(local, 2) && Bit(flags, 8)) || (Bit(local, 3) && Bit(flags, 9));
            float Bound(int component)
            {
                if (compressed)
                    return DecodeBound(exponents[component % 3], Bits(block, 80 + 108 * child + 18 * component, 18), component < 3);
                var slot = child * 6 + component;
                return full
                    ? F(block[4 + slot])
                    : Gen5BvhReference.Half((block[4 + slot / 2] >> (slot % 2 * 16)) & 0xFFFF);
            }
            var valid = !culled;
            float enter = 0, leave = 0;
            for (var axis = 0; axis < 3; axis++)
            {
                var lower = Bound(axis);
                var upper = Bound(axis + 3);
                valid &= lower <= upper;
                var a = (lower - origin[axis]) * inverse[axis];
                var b = (upper - origin[axis]) * inverse[axis];
                var forward = inverse[axis] >= 0f;
                var near = forward ? a : b;
                var far = forward ? b : a;
                enter = axis == 0 ? near : MaxNum(enter, near);
                leave = axis == 0 ? far : MinNum(leave, far);
            }
            var exitBits = leave == 0f ? 0u : U(leave);
            var grown = F(Math.Min(unchecked(exitBits + grow), 0x7F80_0000u));
            valid &= leave >= 0f && enter < extent && enter <= grown;
            var key = heuristic == 1 ? enter - leave : heuristic == 2 ? enter + leave : MaxNum(enter, 0f);
            results[firstChild + child] = valid ? pointer : Invalid;
            keys[firstChild + child] = valid ? U(key) : 0x7F80_0000;
        }
    }

    private static void Sort(uint[] results, uint[] keys, bool trianglesFirst, bool acrossBlocks)
    {
        void Compare(int left, int right, bool merge)
        {
            var a = (results[left] & 7) < 2;
            var b = (results[right] & 7) < 2;
            var swap = trianglesFirst && a != b ? b : F(keys[left]) > F(keys[right]);
            if (merge) swap &= acrossBlocks;
            if (!swap) return;
            (results[left], results[right]) = (results[right], results[left]);
            (keys[left], keys[right]) = (keys[right], keys[left]);
        }
        for (var start = 0; start <= 4; start += 4)
        {
            Compare(start, start + 1, false);
            Compare(start + 2, start + 3, false);
            Compare(start, start + 2, false);
            Compare(start + 1, start + 3, false);
            Compare(start + 1, start + 2, false);
        }
        foreach (var (left, right) in new[] { (0, 4), (1, 5), (1, 4), (2, 6), (3, 7), (3, 6), (2, 4), (3, 5), (3, 4) })
            Compare(left, right, true);
    }

    // DS_BVH_STACK_PUSH8_POP1_RTN_B32 on one lane; lds is the workgroup's LDS (its length the
    // array the program declares). Returns (vdst, new stack word).
    public static (uint Node, uint Stack) Stack(uint[] lds, uint control, uint previous, uint[] nodes, uint capacity)
    {
        static uint Field(uint word, int offset, int width) => (word >> offset) & ((1u << width) - 1);
        static uint SetField(uint word, uint field, int offset, int width)
        {
            var mask = ((1u << width) - 1) << offset;
            return (word & ~mask) | ((field << offset) & mask);
        }
        static bool Sentinel(uint value) => value >> 3 == 0x1FFF_FFFF;
        uint Index(uint word, uint cursor) => Field(word, 15, 14) + (cursor << 5);
        bool Fits(uint index) => index < lds.Length;

        var walkback = !Sentinel(previous);
        var scanning = !walkback || nodes.Any(node => node == previous);
        bool skipLow = false, skipHigh = false;
        for (var i = 7; i >= 0; i--)
        {
            var node = nodes[i];
            var marker = Sentinel(node) && !(i >= 4 ? skipHigh : skipLow);
            skipLow |= marker && !Bit(node, 1);
            if (i >= 4) skipHigh |= marker && !Bit(node, 2);
            scanning &= !(walkback && node == previous);
            var push = scanning && !(Sentinel(node) || (i >= 4 ? skipHigh : skipLow));
            var count = Field(control, 0, 5);
            var parent = Field(control, 5, 5);
            var cursor = Field(control, 10, 5);
            var index = Index(control, cursor);
            if (push && Fits(index)) lds[index] = node;
            var next = control | (count == capacity ? 1u << 30 : 0);
            next = parent == capacity ? next & ~(1u << 29) : next;
            next = SetField(next, Math.Min(count + 1, capacity), 0, 5);
            next = SetField(next, Math.Min(parent + 1, capacity), 5, 5);
            var advance = cursor + 1;
            next = SetField(next, advance == capacity ? 0 : advance, 10, 5);
            control = push ? next : control;
        }

        var remaining = Field(control, 0, 5);
        var parentDepth = Field(control, 5, 5);
        var ring = Field(control, 10, 5);
        var returning = Bit(control, 29) && parentDepth == 0;
        control = SetField(control, returning ? 1u : 0, 31, 1);
        control = returning ? control & ~(1u << 29) : control;
        if (remaining == 0)
            return (Bit(control, 30) ? 0xFFFF_FFFF : 0xFFFF_FFFE, control & 0x5FFF_FFFF);
        var previousSlot = ring == 0 ? capacity - 1 : ring - 1;
        var popIndex = Index(control, previousSlot);
        var popped = SetField(control, remaining - 1, 0, 5);
        popped = SetField(popped, unchecked(parentDepth - 1), 5, 5);
        popped = SetField(popped, previousSlot, 10, 5);
        var top = Fits(popIndex) ? lds[popIndex] : 0;
        var nested = Bit(popped, 29);
        var discarded = SetField(popped, Field(popped, 5, 5), 0, 5) | (1u << 30);
        var instanceWord = SetField(nested ? discarded : popped, 0, 5, 5) | (1u << 29);
        return (top, (top & 7) == 6 ? instanceWord : popped);
    }
}
