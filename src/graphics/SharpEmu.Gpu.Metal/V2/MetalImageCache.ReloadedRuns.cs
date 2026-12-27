// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

// A GPU-written image that gives a run up to a newer writer stays GPU-modified for the rest of its bytes and reloads the
// run from guest memory when it is next used. From then on it is no longer stale there, and a sync that only asks for that
// takes it for the run's owner: a reader of the run marks itself stale to take the bytes, and the newer writer marks this
// image stale again, which reloads again at its next use. Images of several shapes over one piece of memory that sit in
// one table of textures then hand the run round at every draw. One title keeps each light's shadow map as one 1024x1024
// map, three 512x512 ones and six 256x256 ones over the same 2 MiB: up to a thousand round trips of 1.5 MiB a frame.
//
// So a run reloaded this way is remembered as guest memory's (MetalCachedImage.NoteReloadedRun) until the GPU writes the
// image again, and a read settles nothing over it. A write through another image still takes the run, reloaded or not: this
// image's texture has to go stale over it.
//
// SHARPEMU_METAL_V2_ALIAS_RELOADED_RUNS=0 settles such a run at every sync, as before.
internal sealed partial class MetalImageCache
{
    private bool? _reloadedRunsOverride;
    private long _reloadedRunsKept;

    /// <summary>The live switch, or what a test set for this cache.</summary>
    internal bool ReloadedRunsEnabled
    {
        get => _reloadedRunsOverride ?? LiveSwitches.AliasReloadedRuns.Value != 0;
        set => _reloadedRunsOverride = value;
    }

    /// <summary>Alias pairs of a read left alone because the other image only holds what it reloaded, since the last read.</summary>
    internal long TakeReloadedRunsKept() => Interlocked.Exchange(ref _reloadedRunsKept, 0);
}
