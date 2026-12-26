// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Where the GPU writes when an encoder started and ended: a run of slots in a <see cref="MetalTimestampBuffer"/>, two for
/// a compute or blit encoder and four for a render encoder (its vertex stages' start and end, then the fragment stage's).
/// The default writes nothing.
/// </summary>
internal readonly record struct MetalTimestamps(nint Buffer, int First)
{
    public bool IsNone => Buffer == 0;
}

/// <summary>
/// Slots for GPU timestamps: an MTLCounterSampleBuffer of the classic API, or an MTL4CounterHeap for a Metal 4 queue.
/// Diagnostics only (the pass profile).
/// </summary>
internal static class MetalTimestampBuffer
{
    /// <summary>A slot the GPU could not sample. One it never wrote holds zero.</summary>
    public const ulong ErrorValue = ulong.MaxValue;

    /// <summary>Whether timestamps can be taken for encoders of the queue, or why not.</summary>
    public static bool IsSupportedBy(nint device, bool metal4, out string reason)
    {
        reason = string.Empty;
        if (metal4)
        {
            var entry = MetalV2Native.SendValueOf(device, Sel.SizeOfHeapEntry, Metal4HeapTypeTimestamp);
            if (entry != sizeof(ulong))
            {
                reason = $"a Metal 4 timestamp takes {entry} bytes, not {sizeof(ulong)}";
                return false;
            }

            return true;
        }

        // MTLCounterSamplingPointAtStageBoundary = 0.
        if (!MetalNative.SendBool(device, Sel.SupportsCounterSampling, 0))
        {
            reason = "stage-boundary counter sampling is not supported";
            return false;
        }

        if (TimestampSet(device) == 0)
        {
            reason = "the device has no timestamp counter set";
            return false;
        }

        return true;
    }

    /// <summary>
    /// A buffer of <paramref name="count"/> slots, owned by the caller, or zero and why. The classic API allows only a few
    /// dozen per process.
    /// </summary>
    public static nint Create(nint device, bool metal4, int count, out string error)
    {
        nint failure = 0;
        nint descriptor;
        nint buffer;
        if (metal4)
        {
            descriptor = MetalNative.Send(MetalNative.Class("MTL4CounterHeapDescriptor"), Sel.New);
            MetalV2Native.SendVoidValue(descriptor, Sel.SetType, Metal4HeapTypeTimestamp);
            MetalV2Native.SendVoidValue(descriptor, Sel.SetCount, (nuint)count);
            buffer = MetalNative.Send(device, Sel.NewCounterHeap, descriptor, ref failure);
        }
        else
        {
            descriptor = MetalNative.Send(MetalNative.Class("MTLCounterSampleBufferDescriptor"), Sel.New);
            MetalNative.SendVoid(descriptor, Sel.SetCounterSet, TimestampSet(device));
            // MTLStorageModeShared = 0.
            MetalV2Native.SendVoidValue(descriptor, Sel.SetStorageMode, 0);
            MetalV2Native.SendVoidValue(descriptor, Sel.SetSampleCount, (nuint)count);
            buffer = MetalNative.Send(device, Sel.NewCounterSampleBuffer, descriptor, ref failure);
        }

        MetalNative.SendVoid(descriptor, Sel.Release);
        error = buffer != 0 ? string.Empty : failure == 0 ? "no error" : MetalNative.DescribeError(failure);
        return buffer;
    }

    /// <summary>
    /// Reads slots whose encoders have completed. A Metal 4 heap keeps them until they are cleared, so these are: a slot
    /// used again and not written reads zero.
    /// </summary>
    public static void Read(nint buffer, bool metal4, int first, Span<ulong> values)
    {
        values.Clear();
        var data = MetalV2Native.SendRange(buffer, Sel.Resolve, (nuint)first, (nuint)values.Length);
        if (data != 0)
        {
            var bytes = MetalNative.Send(data, Sel.Bytes);
            var length = Math.Min((int)(MetalV2Native.SendValue(data, Sel.Length) / sizeof(ulong)), values.Length);
            for (var index = 0; index < length; index++)
            {
                values[index] = (ulong)Marshal.ReadInt64(bytes, index * sizeof(ulong));
            }
        }

        if (metal4)
        {
            MetalV2Native.SendVoidRange(buffer, Sel.Invalidate, (nuint)first, (nuint)values.Length);
        }
    }

    /// <summary>The nanoseconds of a tick of a Metal 4 timestamp.</summary>
    public static double Metal4NanosecondsPerTick(nint device) =>
        1e9 / MetalV2Native.SendValue64(device, Sel.TimestampFrequency);

    // An element of the device's own array.
    private static nint TimestampSet(nint device)
    {
        var sets = MetalNative.Send(device, Sel.CounterSets);
        var count = sets == 0 ? 0 : MetalV2Native.SendValue(sets, Sel.Count);
        for (nuint index = 0; index < count; index++)
        {
            var set = MetalNative.SendAtIndex(sets, Sel.ObjectAtIndex, index);
            var name = MetalNative.Send(MetalNative.Send(set, Sel.Name), Sel.Utf8);
            if (string.Equals(Marshal.PtrToStringUTF8(name), "timestamp", StringComparison.Ordinal))
            {
                return set;
            }
        }

        return 0;
    }

    /// <summary>Has a classic pass descriptor's encoder write its times.</summary>
    public static void Attach(nint descriptor, bool render, MetalTimestamps times)
    {
        var slot = MetalNative.SendAtIndex(MetalNative.Send(descriptor, Sel.SampleBufferAttachments), Sel.ObjectAtIndex, 0);
        MetalNative.SendVoid(slot, Sel.SetSampleBuffer, times.Buffer);
        var first = (nuint)times.First;
        if (render)
        {
            MetalV2Native.SendVoidValue(slot, Sel.SetStartOfVertex, first);
            MetalV2Native.SendVoidValue(slot, Sel.SetEndOfVertex, first + 1);
            MetalV2Native.SendVoidValue(slot, Sel.SetStartOfFragment, first + 2);
            MetalV2Native.SendVoidValue(slot, Sel.SetEndOfFragment, first + 3);
            return;
        }

        MetalV2Native.SendVoidValue(slot, Sel.SetStartOfEncoder, first);
        MetalV2Native.SendVoidValue(slot, Sel.SetEndOfEncoder, first + 1);
    }

    // MTL4CounterHeapTypeTimestamp.
    private const nuint Metal4HeapTypeTimestamp = 1;

    private static class Sel
    {
        public static readonly nint New = MetalNative.Selector("new");
        public static readonly nint Release = MetalNative.Selector("release");
        public static readonly nint SupportsCounterSampling = MetalNative.Selector("supportsCounterSampling:");
        public static readonly nint SizeOfHeapEntry = MetalNative.Selector("sizeOfCounterHeapEntry:");
        public static readonly nint TimestampFrequency = MetalNative.Selector("queryTimestampFrequency");
        public static readonly nint CounterSets = MetalNative.Selector("counterSets");
        public static readonly nint Count = MetalNative.Selector("count");
        public static readonly nint Name = MetalNative.Selector("name");
        public static readonly nint Utf8 = MetalNative.Selector("UTF8String");
        public static readonly nint ObjectAtIndex = MetalNative.Selector("objectAtIndexedSubscript:");
        public static readonly nint SetType = MetalNative.Selector("setType:");
        public static readonly nint SetCount = MetalNative.Selector("setCount:");
        public static readonly nint NewCounterHeap = MetalNative.Selector("newCounterHeapWithDescriptor:error:");
        public static readonly nint SetCounterSet = MetalNative.Selector("setCounterSet:");
        public static readonly nint SetStorageMode = MetalNative.Selector("setStorageMode:");
        public static readonly nint SetSampleCount = MetalNative.Selector("setSampleCount:");
        public static readonly nint NewCounterSampleBuffer = MetalNative.Selector("newCounterSampleBufferWithDescriptor:error:");
        public static readonly nint Resolve = MetalNative.Selector("resolveCounterRange:");
        public static readonly nint Invalidate = MetalNative.Selector("invalidateCounterRange:");
        public static readonly nint Bytes = MetalNative.Selector("bytes");
        public static readonly nint Length = MetalNative.Selector("length");
        public static readonly nint SampleBufferAttachments = MetalNative.Selector("sampleBufferAttachments");
        public static readonly nint SetSampleBuffer = MetalNative.Selector("setSampleBuffer:");
        public static readonly nint SetStartOfVertex = MetalNative.Selector("setStartOfVertexSampleIndex:");
        public static readonly nint SetEndOfVertex = MetalNative.Selector("setEndOfVertexSampleIndex:");
        public static readonly nint SetStartOfFragment = MetalNative.Selector("setStartOfFragmentSampleIndex:");
        public static readonly nint SetEndOfFragment = MetalNative.Selector("setEndOfFragmentSampleIndex:");
        public static readonly nint SetStartOfEncoder = MetalNative.Selector("setStartOfEncoderSampleIndex:");
        public static readonly nint SetEndOfEncoder = MetalNative.Selector("setEndOfEncoderSampleIndex:");
    }
}
