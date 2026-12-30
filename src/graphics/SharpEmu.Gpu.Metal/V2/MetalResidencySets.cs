// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>Makes MTLResidencySets.</summary>
internal static class MetalResidencySets
{
    private static readonly nint SelNewSet = MetalNative.Selector("newResidencySetWithDescriptor:error:");

    /// <summary>
    /// Held around a change of a set and around the calls in which a command buffer looks at the ones it was given. A
    /// set's methods are not thread safe, and the encoder ring makes those calls while the worker fills the next sets.
    /// </summary>
    public static readonly Lock Gate = new();

    private static long _waits;
    private static long _waitTicks;

    // The gate, with the time another thread kept it counted: a commit holds it for as long as Metal takes.
    private static Lock.Scope Enter()
    {
        if (Gate.TryEnter())
        {
            try
            {
                return Gate.EnterScope();
            }
            finally
            {
                Gate.Exit();
            }
        }

        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var scope = Gate.EnterScope();
        Interlocked.Add(ref _waitTicks, System.Diagnostics.Stopwatch.GetTimestamp() - started);
        Interlocked.Increment(ref _waits);
        return scope;
    }

    /// <summary>How often a change of a set waited for another thread, and for how long, reset.</summary>
    internal static string TakeWaits() => string.Create(System.Globalization.CultureInfo.InvariantCulture,
        $"residency_waits={Interlocked.Exchange(ref _waits, 0)} residency_wait_ms={Interlocked.Exchange(ref _waitTicks, 0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F2}");

    /// <summary>Sends a set one of its own methods.</summary>
    public static void Change(nint set, nint selector)
    {
        using (Enter())
        {
            MetalNative.SendVoid(set, selector);
        }
    }

    public static void Change(nint set, nint selector, nint allocation)
    {
        using (Enter())
        {
            MetalNative.SendVoid(set, selector, allocation);
        }
    }

    public static void Change(nint set, nint selector, nint allocations, nint count)
    {
        using (Enter())
        {
            MetalNative.SendVoid(set, selector, allocations, count);
        }
    }

    /// <summary>macOS before 15 has none.</summary>
    public static bool AreSupportedBy(nint device) =>
        device != 0 && MetalNative.SendBool(device, MetalNative.Selector("respondsToSelector:"), SelNewSet);

    /// <summary>An empty set, owned by the caller.</summary>
    public static nint Create(nint device, string purpose)
    {
        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            var descriptor = MetalNative.Send(MetalNative.Class("MTLResidencySetDescriptor"), MetalNative.Selector("new"));
            nint error = 0;
            var set = MetalNative.Send(device, SelNewSet, descriptor, ref error);
            MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
            return set != 0
                ? set
                : throw GpuFatal.Fatal($"A residency set could not be made ({purpose}): {MetalNative.DescribeError(error)}.");
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }
}
