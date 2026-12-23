// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// A write of an image over part of another one whose texels are laid out differently.
//
// Unreal and Demon's Souls place their transient targets in one heap: a target of one frame's pass lies over parts of
// several others with another element size, tile mode or row stride. On the console the new target then starts out with
// the old one's bytes scrambled through its own layout, so nothing can be read from it before it is written: a game
// that read such texels would show noise. Here every such pair went through guest memory all the same, the old image
// retiled out and the new one detiled back in, about 56 MiB of write-backs a frame in Demon's Souls.
//
// Such a run is given up instead: the old image goes stale over it, as if the new one stored every byte, and the new
// image keeps the texels it had. An image written over whole was already dropped like this (AliasWriteSkipLayout), and
// a read through a layout that does not fit already keeps the texture as it is (AliasReadSkipMismatchEnabled).
//
// One thing reads the same through every layout: a clear. A heap zeroed through one large target is zero for whatever
// is placed in it next, so an image that holds nothing but a clear is published as before.
//
// SHARPEMU_METAL_V2_ALIAS_NOISE_RUNS=0 publishes the runs again.
internal sealed partial class MetalImageCache
{
    private bool? _aliasNoiseOverride;
    private long _aliasNoiseRuns, _aliasNoiseBytes, _aliasNoiseKept;

    /// <summary>The live switch, or what a test set for this cache. Decided per writer: a change needs no reset.</summary>
    internal bool AliasNoiseRunsEnabled
    {
        get => _aliasNoiseOverride ?? LiveSwitches.AliasNoiseRuns.Value != 0;
        set => _aliasNoiseOverride = value;
    }

    /// <summary>Test hook: runs of other images dropped as noise, and runs a written image kept its own texels over.</summary>
    internal (long Runs, long Kept) AliasNoise => (_aliasNoiseRuns, _aliasNoiseKept);

    private string TakeAliasNoiseText() =>
        $"alias_noise=[runs:{Interlocked.Exchange(ref _aliasNoiseRuns, 0)}," +
        $"mib:{Interlocked.Exchange(ref _aliasNoiseBytes, 0) / 1048576.0:F1},kept:{Interlocked.Exchange(ref _aliasNoiseKept, 0)}]";

    // Whether what the other image's texture holds is noise to a write of this one. Only for a single surface: a pass
    // names one layer or level, and the other image may lie under a layer this write leaves alone. And only for a tiled
    // one: a linear texture can be a kernel's plain view of memory it changes a few bytes of.
    internal bool IsNoiseToWriter(in ImageDescription written, MetalCachedImage other) =>
        AliasNoiseRunsEnabled && AliasWriteSkipLayout && !other.HoldsClear && !other.Description.HasStencil &&
        written.TileMode != GuestTileMode.Linear && written.Resources.Levels == 1 &&
        (written.IsVolume || written.TransferLayers == 1) && !SameTexelLayout(in written, in other.Description);

    // The written image was stale over the run because the other one owned it. What it would reload is not even that
    // noise but guest memory from before it, so it keeps its own texels - once it has some: a texture no pass has
    // written yet still takes the upload that defines it.
    private void KeepTexelsOverNoise(MetalCachedImage image, ulong start, ulong end, bool otherOwnsRun)
    {
        if (otherOwnsRun && image.IsCpuDirty && image.GpuWriteSequence != 0 && image.CanCutStale(start, end))
        {
            image.RefreshComplete(start, end);
            _aliasNoiseKept++;
        }
    }
}
