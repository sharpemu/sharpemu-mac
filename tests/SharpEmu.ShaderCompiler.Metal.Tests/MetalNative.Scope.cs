// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal.Tests;

internal static partial class MetalNative
{
    /// <summary>The bytes of GPU memory the device has allocated for this process.</summary>
    internal static ulong CurrentAllocatedSize => SendULong(Device.Value, Selector("currentAllocatedSize"));

    /// <summary>
    /// The objects one harness call makes: every object it owns (+1 from new.../alloc-init) is
    /// released when the call ends, after its command buffer completed, and the autoreleased ones
    /// (strings, descriptors, command buffers, encoders) drain with its pool. A test runs a draw or
    /// a kernel thousands of times, and one leaked render target, pipeline or queue per call kept
    /// gigabytes of GPU memory alive for the whole test run.
    /// </summary>
    /// <remarks>Dispose on the thread that made it (the pool is per thread); objects the caller
    /// supplied are never added.</remarks>
    internal sealed class ObjCScope : IDisposable
    {
        private readonly nint pool = objc_autoreleasePoolPush();
        private readonly List<nint> owned = [];

        /// <summary>Takes ownership of <paramref name="created"/> (0 is ignored) and returns it.</summary>
        public nint Own(nint created)
        {
            if (created != 0)
            {
                owned.Add(created);
            }

            return created;
        }

        public void Dispose()
        {
            for (var index = owned.Count - 1; index >= 0; index--)
            {
                SendVoid(owned[index], Selector("release"));
            }

            owned.Clear();
            objc_autoreleasePoolPop(pool);
        }
    }
}
