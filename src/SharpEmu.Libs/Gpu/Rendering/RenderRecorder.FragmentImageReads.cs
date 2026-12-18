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
// Not covered (each would end the pass before ordinary draws, or needs bytes no binding names):
// stores through device addresses, through the bindless heap, or to a buffer whose footprint is
// unknown (NoteFragmentWrites marks those untracked, which only indirect arguments consult); the
// buffer stores of a draw past the 64th recorded range; reads of the stored bytes through buffers,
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
    private readonly List<(ulong Start, ulong End, bool AtomicOnly)> _fragmentImageWriteRanges = new();
    private bool _fragmentImageStoresUnresolved;
    private bool _fragmentImageAtomicsUnresolved;
    private ulong _fragmentImageWriter;

    private static readonly ThreadCounter _imageReadReleases = new();
    private static int _imageReadReleaseReports;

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
                    NoteFragmentImageWrite(start, end, atomicOnly);
                    break;
                case ImageBytes.Unknown:
                    NoteUnresolvedFragmentImageWrite(atomicOnly);
                    break;
                // A null descriptor, or one that describes no texture, binds as null and stores nowhere.
            }
        }
    }

    // Adds one written span, unless a recorded span of the same or a stronger kind (a plain store) already holds
    // it. A span of the same kind it meets or touches grows to the union, so a draw after draw storing to one
    // image keeps one span instead of reaching the cap.
    private void NoteFragmentImageWrite(ulong start, ulong end, bool atomicOnly)
    {
        for (var i = 0; i < _fragmentImageWriteRanges.Count; i++)
        {
            var range = _fragmentImageWriteRanges[i];
            if ((!range.AtomicOnly || atomicOnly) && range.Start <= start && end <= range.End)
            {
                return;
            }

            if (range.AtomicOnly == atomicOnly && start <= range.End && range.Start <= end)
            {
                _fragmentImageWriteRanges[i] = (Math.Min(start, range.Start), Math.Max(end, range.End), atomicOnly);
                return;
            }
        }

        if (_fragmentImageWriteRanges.Count >= MaxFragmentImageWriteRanges)
        {
            NoteUnresolvedFragmentImageWrite(atomicOnly);
            return;
        }

        _fragmentImageWriteRanges.Add((start, end, atomicOnly));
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

    // Ends the pass before a draw that reads an image the deferred fragment stores of the pass wrote.
    private void ReleaseFragmentWritesForImageReads(in ShaderStageResources vertex, in ShaderStageResources? pixel)
    {
        if (!ReleaseForImageReads || !_fragmentWritesPending || _host.RenderPassSerial != _fragmentWritesPass ||
            (_fragmentImageWriteRanges.Count == 0 && !_fragmentImageStoresUnresolved && !_fragmentImageAtomicsUnresolved &&
             _fragmentWriteRanges.Count == 0))
        {
            return;
        }

        ulong reader;
        if (ReadsFragmentWrites(in vertex))
        {
            reader = vertex.Program!.Hash;
        }
        else if (pixel is { } pixelStage && ReadsFragmentWrites(in pixelStage))
        {
            reader = pixelStage.Program!.Hash;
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

        ReleaseFragmentWrites();
    }

    // Whether the stage samples, loads or atomically updates an image the deferred stores may have written.
    private bool ReadsFragmentWrites(in ShaderStageResources stage)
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
                return true;
            }

            foreach (var (start, stop, writtenAtomically) in _fragmentImageWriteRanges)
            {
                if (start < readEnd && readStart < stop && !(writtenAtomically && atomicOnly))
                {
                    return true;
                }
            }

            foreach (var (start, stop) in _fragmentWriteRanges)
            {
                if (start < readEnd && readStart < stop)
                {
                    return true;
                }
            }
        }

        return false;
    }
}
