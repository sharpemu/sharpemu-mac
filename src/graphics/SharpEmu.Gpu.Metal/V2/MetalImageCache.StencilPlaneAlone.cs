// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

// A depth-stencil image's stencil plane moved through guest memory alone, without its depth plane. A GPU write into the
// plane (a compute storage buffer over it, a fill, a copy) needs the stencil a pass wrote published first and the plane
// reloaded before the next bind that claims it; the depth plane is not part of either. Moving the whole image (both
// planes) cost Demon's Souls a 8.4 MiB depth writeback and a 10.5 MiB reload of both planes every frame (~0.75 ms of GPU)
// for a 2 MiB stencil plane. The ownership model is unchanged: a GPU-modified image still owes guest memory its depth
// plane (IsGpuModified), the published stencil is guest memory's (the plane goes stale when the write is recorded, so no
// later writeback carries it, MarkStencilPlaneOverwrittenLocked), and a stale plane reloaded alone is no longer stale.
internal sealed partial class MetalImageCache
{
    /// <summary>
    /// SHARPEMU_METAL_V2_STENCIL_PLANE_ALONE=0 publishes and reloads both planes of a depth-stencil image whenever only its
    /// stencil plane has to move, as before. Tests switch it.
    /// </summary>
    internal bool StencilPlaneAlone { get; set; } = StencilPlaneAloneDefault;

    private static readonly bool StencilPlaneAloneDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_STENCIL_PLANE_ALONE") != "0";

    internal enum StencilAloneRefusal
    {
        Off,
        Read,
        Shape,
        CpuDirty,
        Window,
        Encode,
        Count,
    }

    private static readonly string[] StencilAloneRefusalNames = ["off", "read", "shape", "cpu_dirty", "window", "encode"];

    private long _stencilAlonePublishes;
    private long _stencilAloneReloads;
    private readonly long[] _stencilAloneRefused = new long[(int)StencilAloneRefusal.Count];

    /// <summary>The 2 s line's field: stencil planes published and reloaded alone, and refusals by reason.</summary>
    public string TakeStencilAloneCounters()
    {
        var published = Interlocked.Exchange(ref _stencilAlonePublishes, 0);
        var reloaded = Interlocked.Exchange(ref _stencilAloneReloads, 0);
        var refused = new System.Text.StringBuilder();
        for (var index = 0; index < (int)StencilAloneRefusal.Count; index++)
        {
            var count = Interlocked.Exchange(ref _stencilAloneRefused[index], 0);
            if (count != 0)
            {
                refused.Append(refused.Length == 0 ? "" : ",").Append(StencilAloneRefusalNames[index]).Append(':').Append(count);
            }
        }

        return $" stencil_alone=[wb:{published},up:{reloaded},refused:{(refused.Length == 0 ? "0" : refused.ToString())}]";
    }

    internal long StencilAlonePublishesForTest => Interlocked.Read(ref _stencilAlonePublishes);

    internal long StencilAloneReloadsForTest => Interlocked.Read(ref _stencilAloneReloads);

    internal long StencilAloneRefusedForTest(StencilAloneRefusal reason) => Interlocked.Read(ref _stencilAloneRefused[(int)reason]);

    private void RefuseStencilAlone(StencilAloneRefusal reason) =>
        Interlocked.Increment(ref _stencilAloneRefused[(int)reason]);

    // Whether the texture's planes can be moved one at a time at all.
    private static bool StencilPlaneMovesAlone(MetalCachedImage depth) =>
        depth.Texture != 0 && !depth.IsWindowLinearView && depth.FirstLevel == 0 && depth.SingleCopyRecord is null &&
        depth.Description.HasStencil && depth.Description.Samples == 1 && depth.Description.Resources.Levels == 1;

    // The stencil a pass wrote, published ahead of a GPU write recorded over the plane: only the stencil plane goes out,
    // the depth plane stays owed by the texture. Only for a written access (the plane goes stale right after, so the
    // image owes guest memory no stencil any more); a read leaves the image owing its stencil, so it takes the whole
    // writeback as before. False leaves it to the whole writeback. Caller holds the lock.
    private bool TryPublishStencilPlaneAloneLocked(MetalCachedImage depth, bool written, MetalWritebackCause cause)
    {
        if (!StencilPlaneAlone)
        {
            RefuseStencilAlone(StencilAloneRefusal.Off);
            return false;
        }

        if (!written)
        {
            RefuseStencilAlone(StencilAloneRefusal.Read);
            return false;
        }

        if (!StencilPlaneMovesAlone(depth))
        {
            RefuseStencilAlone(StencilAloneRefusal.Shape);
            return false;
        }

        if (RefuseWritebackForTest?.Invoke(depth) == true)
        {
            // A writeback that records nothing (tests): the whole writeback below says so the way it always has.
            RefuseStencilAlone(StencilAloneRefusal.Encode);
            return false;
        }

        ref readonly var description = ref depth.Description;
        _owner.LandHeldCopies(description.Stencil.Address, description.Stencil.Size);
        var destination = description.Stencil.Size <= TransferPieceBytes
            ? _guestMemory.ResolveWritable(description.Stencil.Address, description.Stencil.Size)
            : default;
        if (!destination.IsValid || destination.Size < description.Stencil.Size)
        {
            RefuseStencilAlone(StencilAloneRefusal.Window);
            return false;
        }

        var context = _owner.BeginTransfer(MetalTransferCause.Writeback, depth.Texture);
        if (!_transfer.EncodeStencilPlaneToGuest(context, in description, depth.Texture, destination))
        {
            RefuseStencilAlone(StencilAloneRefusal.Encode);
            return false;
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded(ProfileLabel("stencil-plane-out", in description));
        }

        _writebackBytes += (long)description.Stencil.Size;
        // As WriteBackToGuest does for the plane: a read of it waits for the retile, and so does a guest store into it.
        NoteOwnGuestWrite(description.Stencil.Address, description.Stencil.Size);
        FenceWriteback(description.Stencil.Address, description.Stencil.Size, context.SubmissionSerial, cause);
        Interlocked.Increment(ref _stencilAlonePublishes);
        TraceTransfer("stencil-out", depth, 0, description.Stencil.Size, $"cause={cause} stencil=0x{description.Stencil.Address:X}");
        if (TracedImageAddress != 0 && description.Data.Address == TracedImageAddress && _tracedWritebacks++ < 200)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][IMAGE-TRACE] stencil plane alone out cause={cause} serial={context.SubmissionSerial} " +
                $"gpuModified={depth.IsGpuModified}");
        }

        return true;
    }

    // A stale stencil plane reloaded from guest memory alone into a texture whose depth plane is current (owed to guest
    // memory or equal to it): the depth plane neither goes out nor comes back. False leaves the image to the whole reload
    // (depth plane written back first). leavesDepthStale: the depth plane is stale and stays so (TryLeaveDepthPlaneStale).
    // Caller holds the lock.
    private bool TryReloadStencilPlaneAloneLocked(MetalCachedImage image, bool leavesDepthStale = false)
    {
        if (!StencilPlaneAlone)
        {
            RefuseStencilAlone(StencilAloneRefusal.Off);
            return false;
        }

        if (!StencilPlaneMovesAlone(image) || image.PendingStencilSource is not null)
        {
            RefuseStencilAlone(StencilAloneRefusal.Shape);
            return false;
        }

        if (image.IsCpuDirty && !leavesDepthStale)
        {
            // Guest memory holds newer bytes of the depth plane too: the whole reload takes both.
            RefuseStencilAlone(StencilAloneRefusal.CpuDirty);
            return false;
        }

        ref readonly var description = ref image.Description;
        NoteUploadFromGuest(description.Stencil.Address, description.Stencil.Size);
        _owner.LandHeldCopies(description.Stencil.Address, description.Stencil.Size);
        var source = description.Stencil.Size <= TransferPieceBytes
            ? ResolveUploadSource(description.Stencil.Address, description.Stencil.Size)
            : default;
        if (!source.IsValid || source.Size < description.Stencil.Size)
        {
            RefuseStencilAlone(StencilAloneRefusal.Window);
            return false;
        }

        EnsureSparseBacked(image);
        var context = _owner.BeginTransfer(MetalTransferCause.Upload, image.Texture);
        if (!_transfer.EncodeStencilPlaneToTexture(context, in description, source, image.Texture))
        {
            RefuseStencilAlone(StencilAloneRefusal.Encode);
            return false;
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded(ProfileLabel("stencil-plane-in", in description));
        }

        // Only the stencil changed: views and copies keyed on the content version see it, the depth plane's version holds.
        image.NoteStencilReloaded();
        Interlocked.Increment(ref _stencilAloneReloads);
        TraceTransfer("stencil-in", image, 0, description.Stencil.Size, $"stencil=0x{description.Stencil.Address:X}");
        if (TracedImageAddress != 0 && description.Data.Address == TracedImageAddress && _tracedUploads++ < 200)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][IMAGE-TRACE] stencil plane alone in serial={_owner.CurrentSerial} gpuModified={image.IsGpuModified}");
        }

        return true;
    }
}
