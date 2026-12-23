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
// The old image remembers such a run (MetalCachedImage.NoiseRuns). Guest memory never got its texels there, only older
// bytes, so a read of the image keeps what its texture holds: the write may have left the bytes alone (a scissored draw),
// and where it did not, the console reads its bytes scrambled. The memory of it ends with the next bytes that are this
// image's to read: a store by the CPU, a buffer or a copy, or an alias of its own layout.
//
// One thing reads the same through every layout: a clear. A heap zeroed through one large target is zero for whatever
// is placed in it next, so an image that holds nothing but a clear is published as before. And a linear image can be
// plain memory: a kernel's view of a buffer it changes a few bytes of, or texels the CPU reads.
//
// SHARPEMU_METAL_V2_ALIAS_NOISE_RUNS=0 publishes the runs again.
internal sealed partial class MetalImageCache
{
    private bool? _aliasNoiseOverride;
    private long _aliasNoiseRuns, _aliasNoiseBytes, _aliasNoiseKept, _aliasNoiseReads, _aliasNoiseRowOnly;

    /// <summary>The live switch, or what a test set for this cache. Decided per writer: a change needs no reset.</summary>
    internal bool AliasNoiseRunsEnabled
    {
        get => _aliasNoiseOverride ?? LiveSwitches.AliasNoiseRuns.Value != 0;
        set => _aliasNoiseOverride = value;
    }

    /// <summary>Test hook: runs of other images dropped as noise, and runs a written image kept its own texels over.</summary>
    internal (long Runs, long Kept) AliasNoise => (_aliasNoiseRuns, _aliasNoiseKept);

    /// <summary>Test hook: reads of an image that kept the texels it had given up as noise.</summary>
    internal long AliasNoiseReads => _aliasNoiseReads;

    private string TakeAliasNoiseText() =>
        $"alias_noise=[runs:{Interlocked.Exchange(ref _aliasNoiseRuns, 0)}," +
        $"mib:{Interlocked.Exchange(ref _aliasNoiseBytes, 0) / 1048576.0:F1},kept:{Interlocked.Exchange(ref _aliasNoiseKept, 0)}," +
        $"reads:{Interlocked.Exchange(ref _aliasNoiseReads, 0)},row_only:{Interlocked.Exchange(ref _aliasNoiseRowOnly, 0)}]";

    // Whether what the other image's texture holds is noise to a write of this one. Only for a single surface: a pass
    // names one layer or level (of a volume, one slice), and the other image may lie under one this write leaves alone.
    internal bool IsNoiseToWriter(in ImageDescription written, MetalCachedImage other) =>
        AliasNoiseRunsEnabled && !other.Description.HasStencil && written.Resources.Levels == 1 &&
        written.TransferLayers == 1 && DropsTexels(in written, other);

    // Whether a write gives up what the other image's texture holds because it is laid out differently, also where the
    // write cannot be asked for its layers or levels (over all of the other image, or most of it). The switch off keeps
    // to the layouts alone, as before.
    private bool DropsTexels(in ImageDescription written, MetalCachedImage other) =>
        AliasWriteSkipLayout &&
        (AliasNoiseRunsEnabled
            ? !other.HoldsClear && written.TileMode != GuestTileMode.Linear &&
              other.Description.TileMode != GuestTileMode.Linear && !FitsTexels(in written, in other.Description)
            : !SameTexelLayout(in written, in other.Description));

    // Whether a texel of the one is a texel of the other. The row length says nothing about an image of one row of tiles.
    private bool FitsTexels(in ImageDescription written, in ImageDescription other) =>
        SameTexelLayout(in written, in other) ||
        (DiffersInRowLengthOnly(in written, in other) && _transfer.IsOneBlockRow(in written));

    private static bool DiffersInRowLengthOnly(in ImageDescription a, in ImageDescription b) =>
        a.SameTiling(in b) && a.BytesPerBlock == b.BytesPerBlock && !SameTexelLayout(in a, in b);

    // [start, end) of the other image given up unpublished for its layout: stale, and noise to it.
    private void MarkDropped(MetalCachedImage other, ulong start, ulong end)
    {
        if (AliasNoiseRunsEnabled)
        {
            other.MarkUnderNoise(MetalImageDirtyCause.AliasWrite, start, end, givesUp: true);
        }
        else
        {
            other.MarkCpuDirty(MetalImageDirtyCause.AliasWrite, start, end);
        }
    }

    // Before a refresh for a use that only reads the image. True when all it is stale over is noise: the texture keeps
    // its texels, and the image stays stale, so that nothing publishes them over the bytes of the image that took the run.
    // Otherwise the refresh leaves out what is noise (StaleRunsToRead), but for what shares a row of tiles with a stale
    // run: a reload carries whole rows.
    private bool KeepsNoiseForRead(MetalCachedImage image)
    {
        if (image.NoiseRuns.Length == 0)
        {
            return false;
        }

        _aliasNoiseReads++;
        if (!image.NoiseReadReported)
        {
            image.NoiseReadReported = true;
            ReportNoiseRead(image);
        }

        Span<(ulong Start, ulong End)> left = stackalloc (ulong, ulong)[(2 * MetalCachedImage.MaxRuns) + 1];
        return image.StaleRunsToRead(left) == 0;
    }

    private static void ReportNoiseRead(MetalCachedImage image)
    {
        ref readonly var description = ref image.Description;
        MetalV2Diagnostics.WarnOnce(
            $"alias-noise-read:{description.PixelFormat}:{description.Extent.Width}x{description.Extent.Height}",
            "An image is read where another one with a different texel layout was written over it since. The console " +
            "reads scrambled bytes there; the image keeps its own texels: " +
            $"{description.PixelFormat} {description.Extent.Width}x{description.Extent.Height} " +
            $"0x{description.Data.Address:X16}+0x{description.Data.Size:X} " +
            $"first=0x{image.NoiseRuns[0].Start:X}..0x{image.NoiseRuns[0].End:X} runs={image.NoiseRuns.Length}.");
    }

    // The written image was stale over the run because the other one owned it. What it would reload is not even that
    // noise but guest memory from before it, so it keeps its own texels - once it has some: a texture no pass has
    // written yet still takes the upload that defines it.
    private void KeepTexelsOverNoise(MetalCachedImage image, ulong start, ulong end, bool otherOwnsRun)
    {
        if (otherOwnsRun && image.IsCpuDirty && image.GpuWriteSequence != 0 && image.CanCutStale(start, end))
        {
            image.RefreshComplete(start, end);
            image.ForgetPublished(start, end);
            _aliasNoiseKept++;
        }
    }
}
