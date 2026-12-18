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
// as it does for an indirect draw whose arguments a deferred store may have written. An image
// whose guest bytes cannot be resolved on either side counts as overlapping: the pass end only
// orders, so assuming a hazard is never wrong, only slower.
// Only the images a stage binds (ShaderProgramInfo.Images) are checked: a read of the stored bytes through
// a buffer or a bindless heap record still races the deferred stores, as before this check.
// SHARPEMU_DEFERRED_STORE_IMAGE_READS=0 leaves the pass open as before.
internal sealed partial class RenderRecorder
{
    internal static readonly bool ReleaseForImageReads =
        Environment.GetEnvironmentVariable("SHARPEMU_DEFERRED_STORE_IMAGE_READS") != "0";

    private const int MaxFragmentImageWriteRanges = 64;
    private const int MaxImageReadReleaseReports = 16;

    // The guest bytes of the storage images the deferred fragment stores of the open pass wrote,
    // and whether one of them could not be resolved (then every image read overlaps).
    private readonly List<(ulong Start, ulong End)> _fragmentImageWriteRanges = new();
    private bool _fragmentImageWritesUnresolved;
    private ulong _fragmentImageWriter;

    private static readonly ThreadCounter _imageReadReleases = new();
    private static int _imageReadReleaseReports;

    /// <summary>Passes ended because a draw read an image a deferred fragment store wrote, since the last call.</summary>
    internal static long TakeImageReadReleases() => _imageReadReleases.Take();

    // Forgets the image writes of a pass that has ended (NoteFragmentWrites starts a new set).
    private void ClearFragmentImageWrites()
    {
        _fragmentImageWriteRanges.Clear();
        _fragmentImageWritesUnresolved = false;
        _fragmentImageWriter = 0;
    }

    // Notes the guest bytes of the storage images a draw whose fragment stores are deferred writes.
    private void NoteFragmentImageWrites(in ShaderStageResources stage)
    {
        if (stage.Program is not { } program || !RenderExecutor.WritesStorageImage(program))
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

            if (index >= descriptors.Length || descriptors[index].Length < 4)
            {
                _fragmentImageWritesUnresolved = true;
                continue;
            }

            if (new TextureDescriptorWords(descriptors[index]).BaseAddress == 0)
            {
                // A null descriptor stores nowhere.
                continue;
            }

            ulong start = 0, end = 0;
            var bytes = _fragmentImageWriteRanges.Count >= MaxFragmentImageWriteRanges ||
                shapes is null || index >= shapes.Count
                    ? ImageBytes.Unknown
                    : ResolveImageBytes(program, shapes[index], descriptors[index], index, out start, out end);
            switch (bytes)
            {
                case ImageBytes.Resolved:
                    _fragmentImageWriteRanges.Add((start, end));
                    break;
                case ImageBytes.Unknown:
                    _fragmentImageWritesUnresolved = true;
                    break;
                // A descriptor that describes no texture binds as null and stores nowhere.
            }
        }
    }

    private enum ImageBytes
    {
        Resolved,
        Unknown,
        NoTexture,
    }

    // The guest bytes a bound image descriptor covers. One that covers none (RenderExecutor.TryGetImageData: a
    // descriptor the texture builder rejects binds as null) neither reads nor stores.
    private static ImageBytes ResolveImageBytes(
        ShaderProgramInfo program, ImageResource shape, uint[] words, int index, out ulong start, out ulong end)
    {
        start = end = 0;
        if (!RenderExecutor.TryGetImageData(program, shape, words, index, out var data))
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
            (_fragmentImageWriteRanges.Count == 0 && !_fragmentImageWritesUnresolved))
        {
            return;
        }

        var reader = ReadsFragmentImageWrites(in vertex) ? vertex.Program!.Hash
            : pixel is { } pixelStage && ReadsFragmentImageWrites(in pixelStage) ? pixelStage.Program!.Hash
            : 0;
        if (reader == 0)
        {
            return;
        }

        _imageReadReleases.Increment();
        if (Interlocked.Increment(ref _imageReadReleaseReports) <= MaxImageReadReleaseReports)
        {
            Console.Error.WriteLine(
                $"[GPU][INFO] A draw reads an image a fragment store of the open pass wrote, so the pass ends first: " +
                $"reader=0x{reader:X16} writer=0x{_fragmentImageWriter:X16} unresolved={_fragmentImageWritesUnresolved}.");
        }

        ReleaseFragmentWrites();
    }

    // Whether the stage samples, loads or atomically updates an image the deferred stores may have written.
    private bool ReadsFragmentImageWrites(in ShaderStageResources stage)
    {
        if (stage.Program is not { } program || program.Images.Length == 0)
        {
            return false;
        }

        var descriptors = stage.Resources.Images;
        var shapes = program.Resources?.Info.Images;
        for (var index = 0; index < program.Images.Length && index < descriptors.Length; index++)
        {
            var image = program.Images[index];
            var shape = shapes is not null && index < shapes.Count ? shapes[index] : null;
            var reads = image.Class == ImageResourceClass.Sampled ||
                (image.Class == ImageResourceClass.Storage && (shape is null || shape.Read || shape.Atomic));
            if (!reads || descriptors[index].Length < 4 || new TextureDescriptorWords(descriptors[index]).BaseAddress == 0)
            {
                continue;
            }

            ulong readStart = 0, readEnd = 0;
            var bytes = shape is null
                ? ImageBytes.Unknown
                : ResolveImageBytes(program, shape, descriptors[index], index, out readStart, out readEnd);
            if (bytes == ImageBytes.NoTexture)
            {
                // A descriptor that describes no texture binds as null and reads nothing.
                continue;
            }

            if (_fragmentImageWritesUnresolved || bytes == ImageBytes.Unknown)
            {
                return true;
            }

            foreach (var (start, stop) in _fragmentImageWriteRanges)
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
