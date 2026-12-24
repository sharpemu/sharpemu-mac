// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Gpu.Vulkan;
using SharpEmu.Gpu.Vulkan.Buffers;
using SharpEmu.Gpu.Vulkan.Images;
using SharpEmu.Gpu.Vulkan.Pipelines;

namespace SharpEmu.Gpu.Vulkan.Scheduling;

internal sealed class HandleReaders
{
    private const int Maximum = 64;
    private const int Stride = 16;

    private readonly long[] _sections = new long[(Maximum + 1) * Stride];
    private long _clock;
    private int _count;

    internal long Stamp => Interlocked.CompareExchange(ref _clock, 0, 0);

    internal int Register()
    {
        var reader = Interlocked.Increment(ref _count);
        if (reader > Maximum) throw SubmissionScheduler.Fatal("Too many recording threads read resource handles.");
        return reader * Stride;
    }

    internal void Enter(int reader) => Interlocked.Exchange(ref _sections[reader], Interlocked.Increment(ref _clock));

    internal void Exit(int reader) => Volatile.Write(ref _sections[reader], 0);

    internal void AwaitBefore(long stamp)
    {
        var count = stamp == 0 ? 0 : Volatile.Read(ref _count);
        for (var reader = 1; reader <= count; reader++)
        {
            ref var section = ref _sections[reader * Stride];
            var spinner = new SpinWait();
            while (Volatile.Read(ref section) is var entered && entered != 0 && entered <= stamp) spinner.SpinOnce();
        }
    }
}
