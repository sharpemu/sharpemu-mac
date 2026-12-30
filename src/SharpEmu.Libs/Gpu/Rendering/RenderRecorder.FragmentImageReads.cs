// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Rendering;

// A draw that reads an image a deferred fragment store of the open pass wrote.
//
// A tile-based host leaves the render pass open after a draw whose fragment stage stores to an
// image (NoteFragmentWrites), because it cannot make fragment stores visible to later fragments
// inside a pass. A later draw in that pass that samples or loads the image then races the
// stores, and nothing ends the pass unless the guest's own sync packet does. Demon's Souls bakes
// each character-creation face by layering decals into a 2048x2048 colour image: every layer
// samples the face and stores the blended texel back, draw after draw. With the pass left open,
// most layers read what the layer before had not yet stored, and the baked albedo came out red
// with streaks of lost blocks, which the game then compressed to BC3 and drew on the head.
//
// Such a draw now ends the pass first (with the barrier the storing draw would have recorded),
// as it does for an indirect draw whose arguments a deferred store may have written.
//
// Covered: a sample, load or atomic, by the vertex or pixel stage, of an image the stage binds
// (ShaderProgramInfo.Images), against the storage images the deferred stores bound and against
// the buffer ranges NoteFragmentWrites recorded for them. An image whose guest bytes cannot be
// resolved on either side counts as overlapping: the pass end only orders, so assuming a hazard
// is never wrong, only slower. Atomics act on device memory, so an image only ever updated
// atomically (ImageResource.AtomicOnly) needs no pass end before another such update; a plain
// store before an atomic, or an atomic before a plain sample or load, still does.
//
// A pixel program's load of an image it only loads and stores at its own pixel (ImageResourceInfo.OwnPixel) needs no
// pass end after stores that were all own-pixel stores through the same image layout: a host that orders such
// accesses per pixel (IRenderHost.OrdersOwnPixelImageAccesses, Metal's raster order groups) makes the load wait for
// the earlier fragments of its pixel, and only a fragment at that pixel stored its bytes. In the Demon's Souls world
// the deferred decals read-modify-write the packed G-buffer this way, about 200 draws a frame, each of which ended
// the pass before. Loads and stores that are not provably own-pixel still end it.
// Equal layout means the same base address, format, extent, tiling and base level (BaseArray may differ: a layer of
// the same pixel is still that pixel's, and the analysis does not follow the slice coordinate anyway). A sample,
// gather or any address not proven to be the fragment's pixel ends the pass as before. Raster order groups order only
// fragments of the same render-target array index, so this holds only in a pass of one layer
// (IRenderHost.RenderPassLayers): in a layered pass two draws on different layers may read-modify-write one texel,
// and own-pixel accesses there count as plain ones.
//
// A buffer store whose bytes are unknown (a footprint that cannot be computed, or a draw's store past the 64th
// recorded range) may have written an image's bytes: every image read then overlaps, as for an unresolved image store.
//
// Not covered (each would end the pass before ordinary draws, or needs bytes no binding names):
// stores through device addresses or through the bindless heap (NoteFragmentWrites marks those
// untracked, which only indirect arguments consult); reads of the stored bytes through buffers,
// device addresses or the bindless heap; and the colour and depth attachments of the open pass.
// SHARPEMU_DEFERRED_STORE_IMAGE_READS=0 leaves the pass open as before.
internal sealed partial class RenderRecorder
{
    internal static bool ReleaseForImageReads { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_DEFERRED_STORE_IMAGE_READS") != "0";

    private const int MaxFragmentImageWriteRanges = 64;
    private const int MaxImageReadReleaseReports = 16;

    // The guest bytes of the storage images the deferred fragment stores of the open pass wrote,
    // each with whether it was only updated atomically, and whether a plain store or an atomic
    // update could not be resolved (then every read, or every read but an atomic, overlaps).
    private readonly List<(ulong Start, ulong End, bool AtomicOnly, PixelLayout? OwnPixel)> _fragmentImageWriteRanges = new();
    private bool _fragmentImageStoresUnresolved;
    private bool _fragmentImageAtomicsUnresolved;
    private ulong _fragmentImageWriter;

    private static readonly ThreadCounter _imageReadReleases = new();
    private static readonly ThreadCounter _ownPixelReads = new();

    /// <summary>Loads that read own-pixel stores of the open pass and left it open (ordered per pixel), since the last call.</summary>
    internal static long TakeOwnPixelReads() => _ownPixelReads.Take();

    // How an image's bytes map to pixels: two views with equal layouts put a pixel's texel at the same bytes.
    internal readonly record struct PixelLayout(ulong Address, GuestPixelFormat Format, uint Width, uint Height, uint Depth, GuestTileMode Tile, uint BaseLevel)
    {
        public static PixelLayout Of(uint[] words)
        {
            var descriptor = new TextureDescriptorWords(words);
            return new PixelLayout(descriptor.BaseAddress, descriptor.Format, descriptor.Width, descriptor.Height, descriptor.Depth,
                descriptor.TileMode, descriptor.BaseLevel);
        }
    }

    // The layout of an own-pixel image access the host orders per pixel, or null. Only in an open pass of one layer:
    // the writer's draw has drawn in it, and a reader reads in it while its serial is the writer's.
    private PixelLayout? OwnPixelLayout(ShaderProgramInfo program, uint[][] descriptors, int index) =>
        _host.OrdersOwnPixelImageAccesses && _host.RenderPassLayers == 1 &&
        program.Stage == ShaderStageKind.Pixel && program.Images[index].OwnPixel &&
        index < descriptors.Length && descriptors[index].Length >= 8
            ? PixelLayout.Of(descriptors[index])
            : null;
    private static int _imageReadReleaseReports;

    // SHARPEMU_TRACE_STORE_IMAGE_READS=1: names every pass end of this rule (reader and writer hashes, the read
    // binding and its bytes, what it met), grouped and printed every 2048 ends, at most 16 times.
    internal static bool TraceImageReadReleases { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_TRACE_STORE_IMAGE_READS") == "1";
    private static readonly Dictionary<string, long> _imageReadReleaseTrace = new();
    private static long _imageReadReleaseTraced;
    private static int _imageReadReleaseTraceDumps;
    private string? _imageReadHit;

    /// <summary>Passes ended because a draw read an image a deferred fragment store wrote, since the last call.</summary>
    internal static long TakeImageReadReleases() => _imageReadReleases.Take();

    // Forgets the image writes of a pass that has ended (NoteFragmentWrites starts a new set).
    private void ClearFragmentImageWrites()
    {
        _fragmentImageWriteRanges.Clear();
        _fragmentImageStoresUnresolved = false;
        _fragmentImageAtomicsUnresolved = false;
        _fragmentImageWriter = 0;
    }

    // Notes the guest bytes of the storage images a draw whose fragment stores are deferred writes.
    private void NoteFragmentImageWrites(in ShaderStageResources stage)
    {
        if (!ReleaseForImageReads || stage.Program is not { } program || !RenderExecutor.WritesStorageImage(program))
        {
            return;
        }

        _fragmentImageWriter = program.Hash;
        var descriptors = stage.Resources.Images;
        var shapes = program.Resources?.Info.Images;
        for (var index = 0; index < program.Images.Length; index++)
        {
            var image = program.Images[index];
            if (image.Class != ImageResourceClass.Storage || !image.Written)
            {
                continue;
            }

            var shape = shapes is not null && index < shapes.Count ? shapes[index] : null;
            var atomicOnly = shape is { AtomicOnly: true };
            switch (ResolveImageBytes(program, shape, descriptors, index, out var start, out var end))
            {
                case ImageBytes.Resolved:
                    NoteFragmentImageWrite(start, end, atomicOnly, atomicOnly ? null : OwnPixelLayout(program, descriptors, index));
                    break;
                case ImageBytes.Unknown:
                    NoteUnresolvedFragmentImageWrite(atomicOnly);
                    break;
                // A null descriptor, or one that describes no texture, binds as null and stores nowhere.
            }
        }
    }

    // Adds one written span, unless a recorded span of the same or a stronger kind already holds it: a plain store
    // that is not own-pixel holds anything; an own-pixel one holds only own-pixel stores of its layout, since an own-pixel
    // load passes over it and the host orders nothing else (an atomic in it is kept as its own span). A span
    // of the same kind it meets or touches grows to the union, so a draw after draw storing to one image keeps one
    // span instead of reaching the cap. Spans of different kinds may overlap; a read meets each.
    private void NoteFragmentImageWrite(ulong start, ulong end, bool atomicOnly, PixelLayout? ownPixel = null)
    {
        for (var i = 0; i < _fragmentImageWriteRanges.Count; i++)
        {
            var range = _fragmentImageWriteRanges[i];
            var holds = range.AtomicOnly ? atomicOnly : range.OwnPixel is null || (!atomicOnly && range.OwnPixel == ownPixel);
            if (holds && range.Start <= start && end <= range.End)
            {
                return;
            }

            if (range.AtomicOnly == atomicOnly && range.OwnPixel == ownPixel && start <= range.End && range.Start <= end)
            {
                _fragmentImageWriteRanges[i] = (Math.Min(start, range.Start), Math.Max(end, range.End), atomicOnly, ownPixel);
                return;
            }
        }

        if (_fragmentImageWriteRanges.Count >= MaxFragmentImageWriteRanges)
        {
            NoteUnresolvedFragmentImageWrite(atomicOnly);
            return;
        }

        _fragmentImageWriteRanges.Add((start, end, atomicOnly, ownPixel));
    }

    private void NoteUnresolvedFragmentImageWrite(bool atomicOnly)
    {
        if (atomicOnly)
        {
            _fragmentImageAtomicsUnresolved = true;
        }
        else
        {
            _fragmentImageStoresUnresolved = true;
        }
    }

    private enum ImageBytes
    {
        Resolved,
        Unknown,
        NoTexture,
    }

    // The guest bytes the stage's image descriptor at the index covers. A missing or short descriptor, or an
    // image the shader's resources do not describe, is unknown; a null one, or one that covers no bytes
    // (RenderExecutor.TryGetImageData: a descriptor the texture builder rejects binds as null), is no texture.
    private static ImageBytes ResolveImageBytes(
        ShaderProgramInfo program, ImageResource? shape, uint[][] descriptors, int index, out ulong start, out ulong end)
    {
        start = end = 0;
        if (index >= descriptors.Length || descriptors[index].Length < 4)
        {
            return ImageBytes.Unknown;
        }

        if (new TextureDescriptorWords(descriptors[index]).BaseAddress == 0)
        {
            return ImageBytes.NoTexture;
        }

        if (shape is null)
        {
            return ImageBytes.Unknown;
        }

        if (!RenderExecutor.TryGetImageData(program, shape, descriptors[index], index, out var data))
        {
            return ImageBytes.NoTexture;
        }

        if (data.Address > ulong.MaxValue - data.Size)
        {
            return ImageBytes.Unknown;
        }

        start = data.Address;
        end = data.Address + data.Size;
        return ImageBytes.Resolved;
    }

    // Ends the pass before a draw that reads an image the deferred fragment stores of the pass wrote. pixel: the empty stage
    // when the draw has no active pixel stage.
    private void ReleaseFragmentWritesForImageReads(in ShaderStageResources vertex, in ShaderStageResources pixel)
    {
        if (!ReleaseForImageReads || !_fragmentWritesPending || _host.RenderPassSerial != _fragmentWritesPass ||
            (_fragmentImageWriteRanges.Count == 0 && !_fragmentImageStoresUnresolved && !_fragmentImageAtomicsUnresolved &&
             _fragmentWriteRanges.Count == 0))
        {
            return;
        }

        ulong reader;
        _imageReadHit = null;
        if (ReadsFragmentWrites(in vertex))
        {
            reader = vertex.Program!.Hash;
        }
        else if (ReadsFragmentWrites(in pixel))
        {
            reader = pixel.Program!.Hash;
        }
        else
        {
            return;
        }

        _imageReadReleases.Increment();
        if (Interlocked.Increment(ref _imageReadReleaseReports) <= MaxImageReadReleaseReports)
        {
            Console.Error.WriteLine(
                $"[GPU][INFO] A draw reads an image a fragment store of the open pass wrote, so the pass ends first: " +
                $"reader=0x{reader:X16} writer=0x{_fragmentImageWriter:X16} unresolved={_fragmentImageStoresUnresolved || _fragmentImageAtomicsUnresolved}.");
        }

        if (TraceImageReadReleases)
        {
            TraceImageReadRelease(vertex.Program?.Hash ?? 0, pixel.Program?.Hash ?? 0);
        }

        ReleaseFragmentWrites();
    }

    private void TraceImageReadRelease(ulong vertexHash, ulong pixelHash)
    {
        var ranges = string.Join(",", _fragmentImageWriteRanges.Select(r => $"{r.Start:X}+{r.End - r.Start:X}{(r.AtomicOnly ? "a" : "")}{(r.OwnPixel is null ? "" : "p")}"));
        var key = $"vs=0x{vertexHash:X16} ps=0x{pixelHash:X16} writer=0x{_fragmentImageWriter:X16} hit=[{_imageReadHit}] " +
            $"stored=[{ranges}] buffers={_fragmentWriteRanges.Count} unresolved={_fragmentImageStoresUnresolved}/{_fragmentImageAtomicsUnresolved}";
        lock (_imageReadReleaseTrace)
        {
            _imageReadReleaseTrace[key] = _imageReadReleaseTrace.GetValueOrDefault(key) + 1;
            if (++_imageReadReleaseTraced % 2048 != 0 || _imageReadReleaseTraceDumps >= 16)
            {
                return;
            }

            _imageReadReleaseTraceDumps++;
            foreach (var (text, count) in _imageReadReleaseTrace.OrderByDescending(e => e.Value).Take(16))
            {
                Console.Error.WriteLine($"[GPU][TRACE] store_read_release x{count}: {text}");
            }

            Console.Error.WriteLine($"[GPU][TRACE] store_read_release total={_imageReadReleaseTraced} keys={_imageReadReleaseTrace.Count}");
            _imageReadReleaseTrace.Clear();
        }
    }

    private void NoteImageReadHit(ShaderProgramInfo program, ImageResource? shape, uint[][] descriptors, int index, string met, ulong start, ulong end)
    {
        if (!TraceImageReadReleases)
        {
            return;
        }

        var image = program.Images[index];
        var hasWords = index < descriptors.Length && descriptors[index].Length >= 8;
        var words = hasWords ? new TextureDescriptorWords(descriptors[index]) : default;
        var shapeText = shape is null ? "noshape" :
            $"{(shape.Read ? "r" : "")}{(shape.Written ? "w" : "")}{(shape.Atomic ? "a" : "")}{(shape.Gather ? "g" : "")}{(shape.RawLoad ? "raw" : "")} dim={shape.Dimension} mips={shape.MipCount}";
        var descText = !hasWords ? "nodesc" :
            $"{words.Format} {words.Width + 1}x{words.Height + 1} type={words.Type} mip={words.BaseLevel}-{words.LastLevel} arr={words.BaseArray} tile={words.TileMode}";
        _imageReadHit = $"#{index} {image.Class} {shapeText} {descText} read={start:X}+{end - start:X} met={met} selfwrites={(image.Written ? 1 : 0)}";
    }

    // Whether the stage samples, loads or atomically updates an image the deferred stores may have written.
    private bool ReadsFragmentWrites(in ShaderStageResources stage, bool count = true)
    {
        if (stage.Program is not { } program || program.Images.Length == 0)
        {
            return false;
        }

        var descriptors = stage.Resources.Images;
        var shapes = program.Resources?.Info.Images;
        for (var index = 0; index < program.Images.Length; index++)
        {
            var image = program.Images[index];
            var shape = shapes is not null && index < shapes.Count ? shapes[index] : null;
            var reads = image.Class == ImageResourceClass.Sampled ||
                (image.Class == ImageResourceClass.Storage && (shape is null || shape.Read || shape.Atomic));
            if (!reads)
            {
                continue;
            }

            // As on the write side, bytes that cannot be resolved overlap.
            var bytes = ResolveImageBytes(program, shape, descriptors, index, out var readStart, out var readEnd);
            if (bytes == ImageBytes.NoTexture)
            {
                continue;
            }

            var atomicOnly = image.Class == ImageResourceClass.Storage && shape is { AtomicOnly: true };
            if (bytes == ImageBytes.Unknown || _fragmentImageStoresUnresolved || (_fragmentImageAtomicsUnresolved && !atomicOnly))
            {
                NoteImageReadHit(program, shape, descriptors, index, bytes == ImageBytes.Unknown ? "read-unknown" : "store-unresolved", readStart, readEnd);
                return true;
            }

            var readLayout = atomicOnly ? null : OwnPixelLayout(program, descriptors, index);
            foreach (var (start, stop, writtenAtomically, ownPixel) in _fragmentImageWriteRanges)
            {
                if (start < readEnd && readStart < stop && ownPixel is not null && ownPixel == readLayout)
                {
                    // Ordered per pixel by the host: only this fragment's pixel stored these bytes.
                    if (count)
                    {
                        _ownPixelReads.Increment();
                    }

                    continue;
                }

                if (start < readEnd && readStart < stop && !(writtenAtomically && atomicOnly))
                {
                    NoteImageReadHit(program, shape, descriptors, index, $"image {start:X}+{stop - start:X}", readStart, readEnd);
                    return true;
                }
            }

            foreach (var (start, stop) in _fragmentWriteRanges)
            {
                if (start < readEnd && readStart < stop)
                {
                    NoteImageReadHit(program, shape, descriptors, index, $"buffer {start:X}+{stop - start:X}", readStart, readEnd);
                    return true;
                }
            }
        }

        return false;
    }
}
